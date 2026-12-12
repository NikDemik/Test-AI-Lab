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

REPO = "https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt"
REVISION = "fde27ca96fb02865c677d689a453ae23e826ddfb"
GIB = 1024**3


@dataclass(frozen=True)
class Pack:
    name: str
    size: int
    sha256: str

    @property
    def url(self):
        return f"{REPO}/resolve/{REVISION}/{self.name}"

    def partial(self, folder):
        return folder / f"{self.name}.{self.sha256[:12]}.part"


CATALOG = (
    Pack("Qwen4-35B-A3B-NVFP4.basalt", 34384266513,
         "09bc931b1a7b8e2544fcc2b9d8c567f72e778fd4b4cbad0d7c21f7a74e3d07c0"),
    Pack("Qwen4-35B-A3B-MXFP8.basalt", 61871688510,
         "70435cdeaa6df633b8244d4b0ae115926338e8c713f7007f22d8def74e6b73c6"),
)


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
    headers = {"User-Agent": "Test-AI-Lab/1.1", "Accept-Encoding": "identity"}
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
