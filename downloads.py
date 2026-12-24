"""Download public Basalt packs from a pinned Hugging Face revision on Windows."""
import hashlib
import msvcrt
import os
from pathlib import Path
import shutil
import http.client
import urllib.error
import urllib.request
import time
from dataclasses import dataclass

AUTHOR = "https://huggingface.co/jesdga"
GIB = 1024**3


@dataclass(frozen=True)
class Pack:
    quant: str
    name: str
    size: int
    sha256: str
    repo: str
    revision: str

    @property
    def variant(self):
        if self.repo == "Gemma-4-Basalt":
            size = self.name.removeprefix("Gemma-4-").split("-it-")[0].replace("-", " ")
            return f"{size} · {self.quant}"
        return self.quant

    @property
    def source(self):
        return f"{AUTHOR}/{self.repo}"

    def page(self, filename):
        if filename == "LICENSE":
            if self.repo == "Muse-Glimmer-1.5-Basalt":
                return "https://www.apache.org/licenses/LICENSE-2.0"
            if self.repo == "Mistral-5-Nano-Basalt":
                return "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md"
        return f"{self.source}/blob/{self.revision}/{filename}"

    @property
    def url(self):
        return f"{self.source}/resolve/{self.revision}/{self.name}"

    def partial(self, folder):
        return folder / f"{self.name}.{self.sha256[:12]}.part"


def packs(repo, revision, files):
    return tuple(Pack(*file, repo, revision) for file in files)


# Public .basalt files only, sorted by size within each pinned revision.
CATALOG = {
    "Qwen4 35B A3B": packs("Qwen4-35B-A3B-Basalt", "fde27ca96fb02865c677d689a453ae23e826ddfb", (
        ("NVFP4", "Qwen4-35B-A3B-NVFP4.basalt", 34384266513,
         "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"),
        ("MXFP8", "Qwen4-35B-A3B-MXFP8.basalt", 61871688510,
         "70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6"),
    )),
    "Qwen3.8 27B": packs("Qwen3.8-27B-Basalt", "d89106229ea784e484389b2ee17b1b174d32a271", (
        ("QUASAR-NVFP4", "Qwen3.8-27B-QUASAR-NVFP4.basalt", 21149505930,
         "5ec89e71b4bd461a5abf607825d3cd99e74d2476b8ba087fd690f09a067919ba"),
    )),
    "Qwen3.8 Flash Next": packs("Qwen3.8-Flash-Next-Basalt", "04e6599c57eb043058f1514ce4491f0b730601f3", (
        ("UD-IQ1_S", "Qwen3.8-FN-UD-IQ1_S.basalt", 70405386113,
         "7ff1ff8aad98cb3f5a8373081ccecf06d5dea7e920e0d461b009d65fce1cdc46"),
        ("UD-IQ1_M", "Qwen3.8-FN-UD-IQ1_M.basalt", 72032776054,
         "0294ab379c96aa64c89b2c304e4c2069d3804976a30344d17549fdf1520debf9"),
        ("UD-IQ2_XS", "Qwen3.8-FN-UD-IQ2_XS.basalt", 79859347594,
         "ae1b92ab1380088be37f2c0b9a436b4249fe93dce4a7978529d59da549bd8a8e"),
        ("UD-IQ3_XXS", "Qwen3.8-FN-UD-IQ3_XXS.basalt", 87602085467,
         "b59b35000409e7a0f1ecaaae2d6c1cbbd4a933697183cffa4724f5dcf1dd9a11"),
        ("UD-IQ4_XS", "Qwen3.8-FN-UD-IQ4_XS.basalt", 97645345884,
         "e277c4326319f578b4095aecef2eb3c18efa58e01d7249af63570835ba8a9850"),
        ("UD-Q4_K_XL", "Qwen3.8-FN-UD-Q4_K_XL.basalt", 115307561176,
         "1e33bd4837ec26f5771509e3f8e2ab911af4562264e6fb8e0993d6711da00c01"),
        ("NVFP4-DQ6_K", "Qwen3.8-FN-NVFP4-DQ6_K.basalt", 131681979197,
         "177f9b70c63ecd7efd17fc705ad85a8c8253d59e4f04dd10a001b556d15fad33"),
        ("NVFP4-DQ8", "Qwen3.8-FN-NVFP4-DQ8.basalt", 132367747589,
         "c96e8f301df7156d0ee7cf6158dd210bbeec4ef8a80418a427826955d0e3fe69"),
        ("UD-Q5_K_XL", "Qwen3.8-FN-UD-Q5_K_XL.basalt", 162260697835,
         "16e353d1d1b96b8d8d9e3cef7bb6f05d890f3802d2c1b3226562cd360033f127"),
        ("UD-Q6_K_XL", "Qwen3.8-FN-UD-Q6_K_XL.basalt", 173138625260,
         "a5da0dbc3ecc4924ec8452e9f3b00a99271fb06c458caddf1c9fadc97d16f550"),
        ("Q8_0", "Qwen3.8-FN-Q8_0.basalt", 192197543485,
         "6cf670388626b714934c977a65fd3b3dff53f124f3695f3eb361e032301e51df"),
    )),
    "Inkling 2 Mini": packs("Inkling-2-Mini-Basalt", "c6ce792ccd1c7a6e7732e08e346189699e5dd4c9", (
        ("NVFP4-MX8", "Inkling-2-Mini-NVFP4-MX8.basalt", 19606374189,
         "28ec70723feaa037942a02f55b9d5e898276f3e62a3b1fa083745f932a041b99"),
    )),
    "Muse Glimmer 1.5 30B": packs("Muse-Glimmer-1.5-Basalt", "cc9927ff66a17699b784c3840ca2537e61a841d3", (
        ("NVFP4", "Muse-Glimmer-1.5-30B-NVFP4.basalt", 19307681408,
         "81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e"),
    )),
    "Mistral 5 Nano": packs("Mistral-5-Nano-Basalt", "3a5683425369909fd2b9cb48fb8793567c6e156b", (
        ("MXFP4", "Mistral-5-Nano-Preview-MXFP4.basalt", 59214119810,
         "a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200"),
    )),
    "Gemma 4": packs("Gemma-4-Basalt", "cb6c5e5d400c0a0640bc64974449ac3cb367bb8e", (
        ("F8", "Gemma-4-12B-it-F8.basalt", 14386134288,
         "d6d9f4bcf403670d2de631fb151ddc48d4d4dc3308c34c98248938675188d2b8"),
        ("NVFP4-F8", "Gemma-4-26B-A4B-it-NVFP4-F8.basalt", 18425226881,
         "47b5c5a4fcabee663544a4a6b1f7551bfe780b4925b02b6f1cd0ff5ae8e2db9d"),
        ("NVFP4-F8", "Gemma-4-31B-it-NVFP4-F8.basalt", 26128119876,
         "acafc6548e0ce2ca604c5940c961d114fa126100c2a74376312ced42b0040e2c"),
    )),
}


class Cancelled(Exception):
    pass


def check(cancel):
    if cancel.is_set():
        raise Cancelled()


def verify(path, pack, cancel, progress):
    if path.stat().st_size != pack.size:
        return False
    digest = hashlib.sha256()
    done = 0
    last = 0
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024**2):
            check(cancel)
            digest.update(chunk)
            done += len(chunk)
            if time.monotonic() - last >= .2 or done == pack.size:
                progress("Проверка SHA-256", done, 0)
                last = time.monotonic()
    return digest.hexdigest() == pack.sha256


def unused(path):
    candidate = path
    i = 1
    while os.path.lexists(candidate):
        i += 1
        candidate = path.with_name(f"{path.stem}-{i}{path.suffix}")
    return candidate


class SecureRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise RuntimeError("Hugging Face вернул перенаправление без HTTPS.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def receive(pack, part, offset, cancel, progress, open_url):
    headers = {"User-Agent": "Test-AI-Lab/1.2", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(pack.url, headers=headers)
    with open_url(request, timeout=10) as response:
        check(cancel)
        if response.status == 206:
            expected = f"bytes {offset}-{pack.size - 1}/{pack.size}"
            if response.headers.get("Content-Range") != expected:
                raise RuntimeError("Сервер прислал неверный диапазон. Частичный файл сохранён.")
        elif offset or response.status != 200:
            raise RuntimeError("Сервер не подтвердил докачку. Частичный файл сохранён.")
        length = response.headers.get("Content-Length")
        if length is not None and int(length) != pack.size - offset:
            raise RuntimeError("Размер ответа не соответствует каталогу.")
        done = offset
        start = time.monotonic()
        last = 0
        with part.open("ab") as out:
            if out.tell() != offset:
                raise RuntimeError("Временный файл изменился. Повторите попытку.")
            while done < pack.size:
                check(cancel)
                try:
                    chunk = response.read1(min(1024**2, pack.size - done))
                except OSError as exc:
                    raise ConnectionError("Ошибка чтения из сети") from exc
                if not chunk:
                    raise ConnectionError("Соединение прервано")
                out.write(chunk)
                done += len(chunk)
                now = time.monotonic()
                if now - last >= .25 or done == pack.size:
                    progress("Загрузка", done, (done - offset) / max(.001, now - start))
                    last = now


def transfer(pack, part, cancel, progress):
    opener = urllib.request.build_opener(SecureRedirect())
    for attempt in range(5):
        check(cancel)
        offset = part.stat().st_size if part.exists() else 0
        progress("Подключение к Hugging Face" if not attempt else f"Повтор подключения · {attempt+1}/5", offset, 0)
        try:
            receive(pack, part, offset, cancel, progress, opener.open)
            return
        except urllib.error.HTTPError as exc:
            exc.close()
            reason = f"Hugging Face вернул HTTP {exc.code}"
            if exc.code < 500 and exc.code not in (408, 429):
                raise RuntimeError(reason + ". Проверьте доступ к файлу.") from exc
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException) as exc:
            detail = getattr(exc, "reason", exc)
            reason = "Hugging Face не ответил вовремя" if isinstance(detail, TimeoutError) else "Ошибка соединения с Hugging Face"
        if attempt < 4 and cancel.wait(min(4, 2**attempt)):
            raise Cancelled()
    check(cancel)
    raise RuntimeError(reason + ". Проверьте подключение и повторите попытку.")


def acquire(pack, folder, cancel, progress):
    folder = folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    part = pack.partial(folder)
    if part.is_symlink() or (part.exists() and (not part.is_file() or part.stat().st_nlink > 1)):
        raise ValueError("Вместо временного файла найдена ссылка или папка.")
    # Lock only this download. Windows releases the lock even after a crash.
    lock_path = part.with_suffix(".lock")
    with lock_path.open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Эта модель уже загружается в другом окне.") from exc
        try:
            return acquire_locked(pack, folder, part, cancel, progress)
        finally:
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            lock.close()
            try:
                lock_path.unlink()
            except OSError:
                pass


def acquire_locked(pack, folder, part, cancel, progress):
    progress("Поиск модели на диске", 0, 0)
    for path in folder.rglob("*.basalt"):
        check(cancel)
        if path.is_file() and verify(path, pack, cancel, progress):
            return path, True
    check(cancel)
    offset = part.stat().st_size if part.exists() else 0
    if offset < pack.size:
        free = shutil.disk_usage(folder).free
        if free < pack.size - offset:
            raise RuntimeError(f"Недостаточно места. Нужно {(pack.size-offset)/GIB:.2f} ГиБ, свободно {free/GIB:.2f} ГиБ.")
        transfer(pack, part, cancel, progress)
    check(cancel)
    if not part.exists() or part.stat().st_size < pack.size:
        raise RuntimeError("Файл получен не полностью. Нажмите «Скачать» для продолжения.")
    if not verify(part, pack, cancel, progress):
        bad = unused(part.with_suffix(".bad"))
        part.rename(bad)
        raise RuntimeError(f"Ошибка SHA-256. Повреждённая копия сохранена как {bad.name}.")
    check(cancel)
    dest = unused(folder / pack.name)
    # On Windows rename fails if another process created dest in the meantime.
    part.rename(dest)
    return dest, False
