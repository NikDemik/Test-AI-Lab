"""Install official x64 releases side by side, without starting inference."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import http.client
from importlib.metadata import distributions
import json
import operator
import os
import platform_tools as native
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import tomllib
from urllib import request
from urllib.parse import urlsplit
import zipfile

from downloads import check, Cancelled
from engine_env import engine_env, missing_dlls, site_packages

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/jesdga95/basalt"
API = "https://api.github.com/repos/jesdga95/basalt/releases?per_page=100"
MARK = ".test-ai-lab.json"
REQUIRED = (native.BINARY, "serve", "tools", "data", "docs")
MIB = 1024**2
VERSION = r"\d{1,5}\.\d{1,5}\.\d{1,5}"


def version_key(text):
    return tuple(map(int, text.split("."))) if re.fullmatch(VERSION, text) else (0, 0, 0)


@dataclass(frozen=True)
class Release:
    version: str
    size: int
    digest: str

    @property
    def name(self):
        return "basalt-v" + self.version

    @property
    def url(self):
        return f"{REPO}/releases/download/v{self.version}/{self.name}-{native.ASSET}"


def catalog(rows):
    releases = {}
    for row in rows:
        tag = row.get("tag_name", "")
        if row.get("draft") or row.get("prerelease") or not re.fullmatch("v" + VERSION, tag):
            continue
        for asset in row.get("assets", []):
            digest = asset.get("digest") or ""
            if not re.fullmatch("sha256:[0-9a-f]{64}", digest):
                continue
            item = Release(tag[1:], asset["size"], digest[7:])
            if asset.get("browser_download_url") == item.url and 0 < item.size <= 2048*MIB:
                releases[item.version] = item
    if not releases:
        raise ValueError(f"Нет стабильных архивов {native.SYSTEM} с SHA-256.")
    return sorted(releases.values(), key=lambda r: version_key(r.version), reverse=True)


class GitHubRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        if url.scheme != "https" or url.hostname not in (
                "release-assets.githubusercontent.com", "objects.githubusercontent.com", "github.com"):
            raise ValueError("Неожиданный адрес загрузки GitHub.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def connect(url):
    req = request.Request(url, headers={"User-Agent": "Test-AI-Lab/1.0"})
    return request.build_opener(GitHubRedirect()).open(req, timeout=30)


def releases():
    with connect(API) as response:
        return catalog(json.loads(response.read(16*MIB)))


# Official GitHub asset metadata for manual import if the API is unreachable.
KNOWN_RELEASES = (
    Release("0.11.0", 111094181, "393250d0c20e77e64867fb1edc11b9703d5d31d4ea129343b500070515854fdc"),
    Release("0.10.0", 102612356, "9770620da927d1cb6e6d3e0a5235f04f3cd12d49457ae837060ded0833251392"),
    Release("0.8.0", 95759592, "f398fc998b1d54136c400684607c6e0ee2bb2c4169f179c700976c7da0da85bd"),
    Release("0.7.3", 84640150, "800395a6520157e02096d9397548e8da0f492077e13b4c8fbc409659132852a3"),
) if not native.WINDOWS else (
    Release("0.11.0", 106434979, "9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65"),
    Release("0.10.0", 98286673, "4b73a23ae413702caa71bf60c27fcbc089a5cdb1756b135b4dc9d1ab848a19b6"),
    Release("0.8.0", 91517185, "2fdcc6b2a0644152b075539fbabb11671398afb20a45163283024eed8b5a26bd"),
    Release("0.7.3", 81687865, "7da2e73c36262bec8d7d320eea5ac13eb8257989ff031332bd4975535ab11fbb"),
)


def missing_files(engine):
    files = [p for p in REQUIRED if not (engine / p).exists()]
    if not (engine / "requirements.txt").is_file() or (engine / "uv.lock").is_file():
        files.extend(p for p in ("pyproject.toml", "uv.lock") if not (engine / p).is_file())
    return files


def download(item, path, cancel, report, local=None):
    for attempt in range(3):
        check(cancel)
        try:
            return copy_checked(item, path, cancel, report, local)
        except (request.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            if local or attempt == 2:
                raise
            path.unlink(missing_ok=True)
            report(f"Повтор подключения к GitHub · {attempt+2}/3", 0)
            cancel.wait(2)


def copy_checked(item, path, cancel, report, local):
    digest = hashlib.sha256()
    done = 0
    with (local.open("rb") if local else connect(item.url)) as src, path.open("xb") as dst:
        while chunk := src.read(MIB):
            check(cancel)
            done += len(chunk)
            if done > item.size:
                raise ValueError("Архив больше заявленного размера.")
            digest.update(chunk)
            dst.write(chunk)
            report(f"Загрузка · {done/MIB:.1f} из {item.size/MIB:.1f} МиБ", 40*done/item.size)
    if done != item.size or digest.hexdigest() != item.digest:
        raise ValueError("Размер или SHA-256 архива не совпадает. Установка отменена.")


def unpack_zip(archive, target, cancel):
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        size = sum(e.file_size for e in entries)
        if len(entries) > 50000 or size > 4096*MIB or size > shutil.disk_usage(target).free:
            raise ValueError("Слишком большой архив или недостаточно места.")
        for entry in entries:
            check(cancel)
            name = entry.orig_filename
            parts = name.rstrip("/").split("/")
            if ("\\" in name or ":" in name or "\x00" in name or stat.S_ISLNK(entry.external_attr >> 16)
                    or any(not p or p.endswith((" ", ".")) or
                           (os.path.isreserved(p) if hasattr(os.path, "isreserved") else re.fullmatch(r"(?i)(aux|prn|con|nul|com[1-9]|lpt[1-9])", p.split(".")[0]))
                           for p in parts)):
                raise ValueError("Недопустимый путь в архиве.")
            path = target.joinpath(*parts)
            if not path.resolve().is_relative_to(target.resolve()):
                raise ValueError("Путь выходит за пределы распаковки.")
            if entry.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with z.open(entry) as src, path.open("xb") as out:
                while data := src.read(MIB):
                    check(cancel)
                    out.write(data)


def unpack_tar(archive, target, cancel):
    limit = min(4096*MIB, shutil.disk_usage(target).free)
    with tarfile.open(archive, "r|gz") as tar:
        for index, entry in enumerate(tar):
            check(cancel)
            limit -= entry.size
            if index >= 50000 or limit < 0:
                raise ValueError("Слишком большой архив или недостаточно места.")
            name = Path(entry.name)
            path = target / name
            if (not (entry.isdir() or entry.isreg()) or entry.size < 0 or name.is_absolute()
                    or ".." in name.parts or "\\" in entry.name or ":" in entry.name
                    or not path.resolve().is_relative_to(target.resolve())):
                raise ValueError("Недопустимый путь или ссылка в архиве.")
            if entry.isdir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(entry) as src, path.open("xb") as out:
                while data := src.read(MIB):
                    check(cancel)
                    out.write(data)
            if entry.mode & 0o111 or path.parent.name == "bin":
                path.chmod(0o755)


def unpack(archive, target, cancel):
    if zipfile.is_zipfile(archive):
        unpack_zip(archive, target, cancel)
    else:
        unpack_tar(archive, target, cancel)
    roots = [p for p in (target, *target.iterdir()) if (p / native.BINARY).is_file()]
    if len(roots) != 1 or missing_files(roots[0]):
        raise ValueError("Неполный архив Basalt.")
    if (roots[0] / ".venv").exists() or (roots[0] / MARK).exists():
        raise ValueError("Постороннее окружение в архиве.")
    return roots[0]


def locked_pins(engine):
    # Match Basalt doctor. Only the virtual project's runtime dependencies belong in .venv.
    with (engine / "uv.lock").open("rb") as stream:
        lock = tomllib.load(stream)
    try:
        packages = lock["package"]
        project, = [p for p in packages if p["source"].get("virtual") == "."]
        result = {}
        for dep in project["dependencies"]:
            name = dep["name"]
            version, = [p["version"] for p in packages if p["name"] == name]
            if not (re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name)
                    and re.fullmatch(r"[0-9][a-zA-Z0-9.+_-]*", version)):
                raise ValueError
            result[name.lower().replace("_", "-")] = version
        if not result:
            raise ValueError
        return result
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Не удалось определить версии зависимостей Basalt в uv.lock.") from exc


def pins(engine):
    if (engine / "uv.lock").is_file():
        return locked_pins(engine)
    result = {}
    for line in (engine / "requirements.txt").read_text(encoding="utf-8-sig").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        # Basalt 0.6.x pins a different NumPy for each Python range.
        if ";" in line:
            line, condition = line.split(";", 1)
            marker = re.fullmatch(r"""\s*python_version\s*(==|!=|>=|<=|<|>)\s*["'](\d+)\.(\d+)["']""", condition)
            if not marker:
                raise ValueError("Неизвестное условие версии Python в requirements.txt.")
            compare = {"==": operator.eq, "!=": operator.ne, ">=": operator.ge,
                       "<=": operator.le, "<": operator.lt, ">": operator.gt}
            if not compare[marker[1]](sys.version_info[:2], (int(marker[2]), int(marker[3]))):
                continue
            line = line.strip()
        match = re.fullmatch(r"([a-zA-Z0-9][a-zA-Z0-9._-]*)==([0-9][a-zA-Z0-9.+_-]*)", line)
        if not match:
            raise ValueError("Неизвестный формат requirements.txt. Проверьте инструкцию автора.")
        result[match[1].lower().replace("_", "-")] = match[2]
    if not result:
        raise ValueError("Пустой requirements.txt.")
    return result


def missing_packages(engine):
    site = site_packages(engine / ".venv")
    installed = {d.name.lower().replace("_", "-"): d.version for d in distributions(path=[str(site)]) if d.name}
    return [f"{k}=={v}" for k, v in pins(engine).items() if installed.get(k) != v]


def hardware():
    info = []
    ok = (platform.machine().lower() in ("amd64", "x86_64") and sys.maxsize > 2**32
          and (3, 12) <= sys.version_info[:2] <= (3, 14))
    if native.WINDOWS:
        ok = ok and sys.getwindowsversion().build >= 18362
    info.append((ok, f"{platform.system()} {platform.machine()} · Python {platform.python_version()}"))
    if not native.WINDOWS:
        libc, version = platform.libc_ver()
        info.append((libc == "glibc" and tuple(map(int, version.split(".")[:2])) >= (2, 38),
                     f"{libc} {version} · для готовой сборки нужна glibc 2.38+"))
        info.append(("avx2" in Path("/proc/cpuinfo").read_text().split(), "Процессор с AVX2"))
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        info.append((False, "Уберите CUDA_VISIBLE_DEVICES и перезапустите приложение."))
    try:
        data = subprocess.check_output(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
                                        "--format=csv,noheader"], text=True, timeout=12,
                                       stderr=subprocess.STDOUT, creationflags=native.NO_WINDOW)
        cards = [line.split(", ") for line in data.strip().splitlines()[:2]]
        compatible = any(cc == "12.0" for _, cc, _ in cards)
        info.append((compatible, "GPU · " + " / ".join(f"{n} (sm_{cc.replace('.', '')})" for n, cc, _ in cards)
                     + ("" if compatible else " · требуется Blackwell sm_120")))
        driver = cards[0][2]
        minimum = (580,) if native.WINDOWS else (580, 95, 5)
        info.append((tuple(map(int, driver.split("."))) >= minimum,
                     f"Драйвер NVIDIA {driver} · требуется " + ("R580+" if native.WINDOWS else "580.95.05+")))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        info.append((False, "Не удалось проверить GPU и драйвер через nvidia-smi."))
    return info


def inspect(engine):
    info = hardware()
    missing = missing_dlls(engine)
    info.append((not missing, "CUDA 13 и cuBLAS" if not missing else "Нет " + ", ".join(missing)))
    files = missing_files(engine)
    info.append((not files, "Файлы Basalt" if not files else "Нужна установка Basalt · нет " + ", ".join(files)))
    python = engine / ".venv" / native.ENV_PYTHON
    info.append((python.is_file(), "Отдельное окружение .venv"))
    if not files:
        if not native.WINDOWS and not os.access(engine / native.BINARY, os.X_OK):
            info.append((False, "Нет права запуска bin/basalt. Проверьте права и параметр noexec."))
        packages = missing_packages(engine)
        info.append((not packages, "Зависимости Python" if not packages else "Нужны " + ", ".join(packages)))
    return info


def run(cmd, engine, cancel, report, timeout=1200):
    """Stream output and kill only this command's job, including any pip children."""
    from basalt_host import isolated_process
    check(cancel)
    lines = []
    with isolated_process(cmd, engine, engine_env(engine), subprocess.PIPE, installer=True) as proc:
        def read():
            for data in proc.stdout:
                line = data.decode("utf-8", "replace").strip()
                if line:
                    lines.append(line)
                    report(line, None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        deadline = time.monotonic() + timeout
        while proc.poll() is None:
            if cancel.wait(.15):
                raise Cancelled()
            if time.monotonic() > deadline:
                raise TimeoutError("Истекло время установки.")
        reader.join()
        if proc.returncode:
            raise RuntimeError(f"Ошибка {proc.returncode} · " + (lines[-1] if lines else str(cmd[0])))
        return "\n".join(lines)


def setup(engine, cancel, report, expected=None):
    if missing_files(engine):
        raise ValueError("Выберите полную распакованную сборку Basalt.")
    packages = pins(engine)
    venv = engine / ".venv"
    if venv.is_symlink() or venv.is_junction():
        raise ValueError("Окружение не должно быть ссылкой.")
    python = venv / native.ENV_PYTHON
    if not python.is_file() or not (site_packages(venv) / "pip/__main__.py").is_file():
        report("Создание окружения Python", 53)
        run([native.PYTHON, "-I", "-m", "venv", venv], engine, cancel, report)
    pip = [python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "--no-input"]
    install = [*pip, "install", "--only-binary=:all:", "--index-url", "https://pypi.org/simple"]
    report("Установка зависимостей Basalt", 65)
    run([*install, *[f"{k}=={v}" for k, v in packages.items()]], engine, cancel, report)
    dlls = missing_dlls(engine)
    if dlls:
        report("Установка локальных библиотек NVIDIA", 78)
        libs = ["nvidia-cublas>=13,<14"]
        if "cudart64_13.dll" in dlls or "libcudart.so.13" in dlls:
            libs.append("nvidia-cuda-runtime>=13,<14")
        run([*install, *libs], engine, cancel, report)
    report("Проверка компонентов", 94)
    run([*pip, "check"], engine, cancel, report)
    missing = missing_dlls(engine) + missing_packages(engine)
    if missing:
        raise RuntimeError("Не найдены " + ", ".join(missing))
    output = run([engine / native.BINARY, "--version"], engine, cancel, report, 20)
    if expected and not re.search(rf"(?<![\d.]){re.escape(expected)}(?![\d.])", output):
        raise RuntimeError("Версия программы не совпала с релизом.")
    report("Компоненты проверены", 100)
    return engine


@contextmanager
def exclusive():
    with (ROOT / ".lab.lock").open("a+b") as lock:
        try:
            native.lock_file(lock)
        except OSError as exc:
            raise RuntimeError("Идёт запуск или установка. Повторите после завершения.") from exc
        yield


def install(item, parent, cancel, report, local=None):
    if not re.fullmatch(VERSION, item.version):
        raise ValueError("Некорректная версия.")
    parent = parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    target = parent / item.name
    if os.path.lexists(target):
        raise FileExistsError("Папка уже существует. Выберите её и проверьте компоненты.")
    if shutil.disk_usage(parent).free < item.size + 1024*MIB:
        raise OSError("Недостаточно места для архива и окружения.")
    with tempfile.TemporaryDirectory(dir=parent, prefix=".basalt-") as work:
        archive = Path(work) / ("release" + native.ARCHIVE)
        download(item, archive, cancel, report, local)
        report("SHA-256 совпадает · распаковка", 45)
        extracted = Path(work) / "files"
        extracted.mkdir()
        root = unpack(archive, extracted, cancel)
        check(cancel)
        pins(root)
        (root / MARK).write_text(json.dumps({"version": item.version, "digest": item.digest,
                                              "path": str(target)}), encoding="utf-8")
        # venv scripts embed absolute paths, so create it only in its final location.
        root.rename(target)
    return setup(target, cancel, report, item.version)


def managed(engine):
    try:
        marker = json.loads((engine / MARK).read_text(encoding="utf-8"))
        return (not engine.is_symlink() and not engine.is_junction()
                and engine.resolve() == Path(marker["path"]) == engine.absolute()
                and bool(re.fullmatch(VERSION, marker["version"]))
                and engine.name == "basalt-v" + marker["version"]
                and bool(re.fullmatch("[a-f0-9]{64}", marker["digest"])))
    except (KeyError, OSError, TypeError, ValueError):
        return False


def remove(engine, protected):
    if not managed(engine) or any(Path(p).resolve().is_relative_to(engine.resolve()) for p in protected if p):
        raise ValueError("Удаление запрещено. Проверьте активную версию и профили моделей.")
    if any(engine.rglob("*.basalt")):
        raise ValueError("Сначала перенесите модели из папки движка.")
    # Recycle the directory so locally added files can be recovered.
    if not native.WINDOWS:
        result = subprocess.run(["gio", "trash", str(engine.resolve())], capture_output=True, text=True)
        if result.returncode:
            raise OSError(result.stderr.strip() or "Не удалось переместить папку в корзину.")
        return
    import ctypes as ct
    from ctypes import wintypes as wt

    class Operation(ct.Structure):
        _fields_ = [("hwnd", wt.HWND), ("wFunc", wt.UINT), ("pFrom", wt.LPCWSTR), ("pTo", wt.LPCWSTR),
                    ("flags", wt.WORD), ("aborted", wt.BOOL), ("maps", wt.LPVOID), ("title", wt.LPCWSTR)]
    op = Operation(None, 3, str(engine.resolve()) + "\0", None, 0x40)
    if ct.windll.shell32.SHFileOperationW(ct.byref(op)) or op.aborted:
        raise OSError("Удаление отменено или файлы заняты.")
