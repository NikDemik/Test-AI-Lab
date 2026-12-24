"""Build the Linux x64 source distribution on either supported platform."""
import hashlib
from pathlib import Path
import tarfile
import tempfile

from distribution import FILES
from distribution import publish
from launcher import VERSION

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"


def build():
    DIST.mkdir(exist_ok=True)
    output = DIST / f"Test-AI-Lab-Linux-x64-v{VERSION}.tar.gz"
    with tempfile.TemporaryDirectory(dir=DIST) as temp:
        archive = Path(temp) / output.name
        with tarfile.open(archive, "w:gz") as tar:
            for name in (*FILES, "install.sh", "start.sh"):
                path = ROOT / name
                info = tar.gettarinfo(str(path), arcname="Test AI Lab/" + name)
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                info.mode = 0o755 if name.endswith(".sh") else 0o644
                with path.open("rb") as stream:
                    tar.addfile(info, stream)
        publish(archive, output)
    print(output, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
