"""Native paths, advisory locks and desktop integration for Windows and Linux x64."""
import os
from pathlib import Path
import subprocess
import sys

WINDOWS = sys.platform == "win32"
SYSTEM = "Windows x64" if WINDOWS else "Linux x64"
BINARY = "bin/basalt.exe" if WINDOWS else "bin/basalt"
ARCHIVE = ".zip" if WINDOWS else ".tar.gz"
ASSET = ("windows" if WINDOWS else "linux") + "-x64" + ARCHIVE
PYTHON = Path(sys.executable).with_name("python.exe") if WINDOWS else Path(sys.executable)
ENV_PYTHON = "Scripts/python.exe" if WINDOWS else "bin/python"
NO_WINDOW = subprocess.CREATE_NO_WINDOW if WINDOWS else 0


def lock_file(stream):
    # Closing the descriptor releases the lock, including after a crash.
    if WINDOWS:
        import msvcrt
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def publish(source, target):
    """Publish a verified file without replacing a concurrent download."""
    if WINDOWS:
        source.rename(target)
    else:
        os.link(source, target)
        source.unlink()


def open_folder(path):
    if WINDOWS:
        os.startfile(path)
    else:
        subprocess.Popen(["xdg-open", str(path.resolve())])
