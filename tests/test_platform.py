"""Exercise native OS integration using temporary files and harmless Python workers."""
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch

import basalt_host
import engine_manager as em
import platform_tools as native


class PlatformTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cancel = threading.Event()

    def test_release_matches_host(self):
        release = em.KNOWN_RELEASES[0]
        self.assertEqual(release.version, "0.11.0")
        expected = "windows-x64.zip" if os.name == "nt" else "linux-x64.tar.gz"
        self.assertTrue(release.url.endswith("-" + expected))
        self.assertEqual(native.BINARY, "bin/basalt.exe" if os.name == "nt" else "bin/basalt")

    def test_lock_released_after_exception(self):
        with patch.object(em, "ROOT", self.base):
            with self.assertRaises(RuntimeError), em.exclusive(), em.exclusive():
                self.fail("Duplicate lock")
            with em.exclusive():
                pass

    def test_publish_never_overwrites(self):
        part, target = self.base / "part", self.base / "target"
        part.write_text("new")
        target.write_text("old")
        with self.assertRaises(FileExistsError):
            native.publish(part, target)
        self.assertEqual(target.read_text(), "old")
        self.assertEqual(part.read_text(), "new")

    def test_worker_and_cancellation(self):
        def run(script):
            return em.run([native.PYTHON, "-c", script], self.base, self.cancel,
                          lambda text, _: self.cancel.set() if text == "ready" else None, timeout=8)
        self.assertEqual(run('print("worker")'), "worker")
        with self.assertRaises(em.Cancelled):
            run('import time; print("ready", flush=True); time.sleep(20)')

    def test_native_ram(self):
        mem = basalt_host.memory()
        self.assertGreater(mem["total_mib"], 0)
        self.assertLessEqual(mem["free_mib"], mem["total_mib"])

    def archive(self, bad=None):
        path = self.base / "engine.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            for name in (*em.REQUIRED, "requirements.txt"):
                item = tarfile.TarInfo("engine/" + name)
                if name in em.REQUIRED[1:]:
                    item.type = tarfile.DIRTYPE
                data = b"example==1.0" if name == "requirements.txt" else b""
                item.size = len(data)
                tar.addfile(item, io.BytesIO(data))
            if bad:
                tar.addfile(bad)
        return path

    def test_tar_safety(self):
        for name, kind in (("../outside", tarfile.REGTYPE), ("/absolute", tarfile.REGTYPE),
                           ("link", tarfile.SYMTYPE), ("device", tarfile.CHRTYPE),
                           ("hard", tarfile.LNKTYPE)):
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir=self.base) as tmp:
                bad = tarfile.TarInfo(name)
                bad.type = kind
                bad.linkname = "engine/" + native.BINARY
                with self.assertRaises(ValueError):
                    em.unpack_tar(self.archive(bad), Path(tmp), self.cancel)
                self.assertFalse((self.base / "outside").exists())

    @unittest.skipIf(native.WINDOWS, "Linux release")
    def test_install_linux_tar_without_executing_payload(self):
        path = self.archive()
        release = em.Release("0.11.0", path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())
        with patch.object(em, "setup", side_effect=lambda path, *_: path):
            engine = em.install(release, self.base, self.cancel, lambda *_: None, path)
        self.assertTrue(em.managed(engine))
        self.assertTrue(os.access(engine / "bin/basalt", os.X_OK))

    @unittest.skipIf(native.WINDOWS, "POSIX session")
    def test_group_exit_reaches_grandchild(self):
        script = ("import subprocess, sys; "
                  "child = subprocess.Popen([sys.executable, '-c', "
                  "'import time; print(123, flush=True); time.sleep(30)']); "
                  "child.wait()")
        with basalt_host.isolated_process([native.PYTHON, "-c", script], self.base, os.environ.copy(),
                                          subprocess.PIPE) as proc:
            self.assertEqual(proc.stdout.readline().strip(), b"123")
            self.assertEqual(os.getpgid(proc.pid), proc.pid)
        self.assertIsNotNone(proc.returncode)
        with self.assertRaises(ProcessLookupError):
            os.killpg(proc.pid, 0)
