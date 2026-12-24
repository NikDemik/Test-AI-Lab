"""Offline release, installation, cancellation, profile and wizard tests."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import threading
import time
import tkinter as tk
import unittest
import platform_tools as native
from unittest.mock import patch, Mock
import zipfile

import engine_manager as em
import engine_env
import launcher
import lab
from engine_dialog import EngineDialog


def release(version):
    r = em.Release(version, 30, "b"*64)
    return {"tag_name": "v"+version, "assets": [
        {"browser_download_url": r.url, "size": r.size, "digest": "sha256:"+r.digest}]}


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.base / "engines"
        self.archive = self.base / "test.zip"
        self.cancel = threading.Event()
        self.report = Mock()

    def pack(self, prefix="basalt-v0.7.3/", extra=None):
        with zipfile.ZipFile(self.archive, "w") as z:
            for name in (*em.REQUIRED, "requirements.txt"):
                data = "example==1.0" if name == "requirements.txt" else ""
                z.writestr(prefix + name + ("/" if name in em.REQUIRED[1:] else ""), data)
            if extra:
                z.writestr(extra, "bad")
        data = self.archive.read_bytes()
        if extra == "a\\b":
            # zipfile normalises backslashes on write. Preserve the raw fixture.
            data = data.replace(b"a/b", b"a\\b")
            self.archive.write_bytes(data)
        return em.Release("0.7.3", len(data), hashlib.sha256(data).hexdigest())

    def test_only_verified_stable_x64_releases_in_version_order(self):
        wrong = release("0.9.9")
        wrong["assets"][0]["browser_download_url"] += "?override"
        empty = release("0.9.8")
        empty["assets"][0]["digest"] = None
        rows = [release("0.7.3"), release("0.7.10"), release("0.9.0"), release("0.10.0"), wrong, empty,
                dict(release("1.0.0"), draft=True), dict(release("1.1.0"), prerelease=True)]
        self.assertEqual([r.version for r in em.catalog(rows)], ["0.10.0", "0.9.0", "0.7.10", "0.7.3"])
        with self.assertRaises(ValueError):
            em.GitHubRedirect().redirect_request(None, None, None, None, None, "http://example.org/a")

    def test_install_new_version_preserves_old_and_rejects_overwrite(self):
        old = self.folder/"basalt-v0.7.2"
        old.mkdir(parents=True)
        (old/"notes").write_text("unchanged")
        item = self.pack()
        with patch.object(em, "setup", side_effect=lambda path, *_: path) as setup:
            result = em.install(item, self.folder, self.cancel, self.report, self.archive)
            self.assertTrue(em.managed(result))
            self.assertEqual(em.missing_packages(result), ["example==1.0"])
            with self.assertRaises(FileExistsError):
                em.install(item, self.folder, self.cancel, self.report, self.archive)
            setup.assert_called_once()
        self.assertEqual((old/"notes").read_text(), "unchanged")
        for path, protected in [(old, []), (result, [result])]:
            with self.assertRaises(ValueError):
                em.remove(path, protected)
        (result/"weights.basalt").touch()
        with self.assertRaises(ValueError):
            em.remove(result, [])

    def test_cancel_corrupt_and_unsafe_archives_never_run(self):
        setup = self.enterContext(patch.object(em, "setup"))
        item = self.pack()
        self.cancel.set()
        with self.assertRaises(em.Cancelled):
            em.install(item, self.folder, self.cancel, self.report, self.archive)
        self.cancel.clear()
        self.archive.write_bytes(b"X"*item.size)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            em.install(item, self.folder, self.cancel, self.report, self.archive)
        for bad in ("../escape", "C:/bad", "sub/file:stream", "aux.txt", "a\\b", "/absolute"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                em.install(self.pack(extra=bad), self.folder, self.cancel, self.report, self.archive)
        self.assertFalse(any(self.folder.iterdir()))
        setup.assert_not_called()

    def test_retry_and_repair_after_pip_failure(self):
        item = self.pack(prefix="")
        with patch.object(em, "connect", side_effect=[TimeoutError(), io.BytesIO(self.archive.read_bytes())]), \
                patch.object(self.cancel, "wait"), patch.object(em, "setup", side_effect=RuntimeError("pip")):
            with self.assertRaisesRegex(RuntimeError, "pip"):
                em.install(item, self.folder, self.cancel, self.report)
        path = self.folder/item.name
        self.assertTrue(em.managed(path))
        (path/"requirements.txt").write_text("--extra-index-url https://example.org")
        with patch.object(em, "run") as run, self.assertRaises(ValueError):
            em.setup(path, self.cancel, self.report)
        run.assert_not_called()

    def test_setup_uses_private_python_and_only_missing_cuda(self):
        self.pack()
        path = em.unpack(self.archive, self.base, self.cancel)
        for missing in ([], ["cudart64_13.dll"]):
            with patch.object(em, "run", return_value="v0.7.3") as run, \
                    patch.object(em, "missing_dlls", side_effect=[missing, []]), \
                    patch.object(em, "missing_packages", return_value=[]):
                em.setup(path, self.cancel, self.report, "0.7.3")
                commands = [c.args[0] for c in run.call_args_list]
                self.assertEqual(commands[1][0], path / ".venv" / native.ENV_PYTHON)
                self.assertIn("example==1.0", commands[1])
                self.assertEqual(any("nvidia-cublas>=13,<14" in c for c in commands), bool(missing))
                self.assertEqual(commands[-1], [path/native.BINARY, "--version"])
                self.assertFalse(any("serve" in c for c in commands))

    def test_legacy_numpy_markers(self):
        req = self.base / "requirements.txt"
        req.write_text('numpy==2.5.3; python_version >= "3.12"\n'
                       'numpy==2.4.6; python_version == "3.11"\n'
                       'numpy==2.2.6; python_version < "3.11"\n')
        self.assertEqual(em.pins(self.base), {"numpy": "2.5.3"})
        req.write_text("test==3; unsupported")
        with self.assertRaises(ValueError):
            em.pins(self.base)

    def test_locked_release_import_and_repair(self):
        lock = """[[package]]
name = "basalt"
source = { virtual = "." }
dependencies = [{ name = "numpy" }]
[package.dev-dependencies]
test = [{ name = "pytest" }]
[[package]]
name = "numpy"
version = "2.5.3"
source = { registry = "https://pypi.org/simple" }
[[package]]
name = "pytest"
version = "9.1.1"
source = { registry = "https://pypi.org/simple" }
"""
        with zipfile.ZipFile(self.archive, "w") as z:
            for name in em.REQUIRED:
                z.writestr(name + "/" if name in em.REQUIRED[1:] else name, "")
            z.writestr("pyproject.toml", '[project]\nname = "basalt"')
            z.writestr("uv.lock", lock)
        data = self.archive.read_bytes()
        item = em.Release("0.8.0", len(data), hashlib.sha256(data).hexdigest())
        with patch.object(em, "run", return_value="v0.8.0") as run, \
                patch.object(em, "missing_dlls", side_effect=[["cublas64_13.dll"], []]), \
                patch.object(em, "missing_packages", return_value=[]):
            path = em.install(item, self.folder, self.cancel, self.report, self.archive)
            commands = [c.args[0] for c in run.call_args_list]
            self.assertIn("numpy==2.5.3", commands[1])
            self.assertIn("nvidia-cublas>=13,<14", commands[2])
            self.assertNotIn("nvidia-cuda-runtime>=13,<14", commands[2])
        self.assertEqual(em.pins(path), {"numpy": "2.5.3"})
        with patch.dict(os.environ, {engine_env.LIB_PATH: ""}), patch.object(engine_env, "cached_libraries", return_value=set()):
            self.assertEqual(engine_env.missing_dlls(path), list(engine_env.DLLS[1:]))
        with patch.object(em, "hardware", return_value=[]):
            self.assertIn((False, "Нужны numpy==2.5.3"), em.inspect(path))
        with patch.object(em, "run") as run:
            for invalid in ("", lock.replace("2.5.3", "2.5.3 --pre"), lock.replace("numpy", "--index-url")):
                (path/"uv.lock").write_text(invalid)
                with self.assertRaises(ValueError):
                    em.setup(path, self.cancel, self.report)
            (path/"uv.lock").unlink()
            self.assertIn("uv.lock", em.missing_files(path))
            with self.assertRaises(ValueError):
                em.setup(path, self.cancel, self.report)
            run.assert_not_called()

    def test_local_dll_path_for_version_and_server(self):
        dlls = engine_env.site_packages(self.base/".venv") / "nvidia/cu13/bin/x64"
        dlls.mkdir(parents=True)
        for name in engine_env.DLLS:
            (dlls/name).touch()
        with patch.dict(os.environ, PATH="unmodified"), patch.object(lab.subprocess, "check_output",
                                                                   return_value="v0.7.3") as version:
            self.assertEqual(engine_env.missing_dlls(self.base), [])
            self.assertEqual(lab.engine_version(self.base), "0.7.3")
            self.assertIn(str(dlls), version.call_args.kwargs["env"][engine_env.LIB_PATH])
            self.assertEqual(os.environ["PATH"], "unmodified")

    def test_wizard_update_and_explicit_switch_preserve_profiles(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        for key in ("PREFS", "PROFILES", "ENGINE_SETTINGS"):
            self.enterContext(patch.object(launcher, key, self.base/(key+".json")))
        self.enterContext(patch.object(lab, "gpu_list", return_value=[]))
        self.enterContext(patch.object(em, "inspect", return_value=[(True, "Test GPU")]))
        app = launcher.Launcher(root)
        for version in ("0.7.2", "0.7.3"):
            engine = self.folder/("basalt-v"+version)
            (engine/"bin").mkdir(parents=True)
            (engine/native.BINARY).touch()
        old = self.folder/"basalt-v0.7.2"
        app.activate_engine(old)
        app.profiles["saved"] = {"engine":str(old)}
        dialog = EngineDialog(app, True)
        self.assertEqual(dialog.release.get(), "0.11.0")
        self.assertIn("0.10.0", dialog.items)
        self.assertIn("0.8.0", dialog.items)
        self.assertIn("0.7.3", dialog.items)

        def wait():
            deadline = time.monotonic()+3
            while dialog.busy and time.monotonic()<deadline:
                root.update()
                time.sleep(.01)
            self.assertFalse(dialog.busy)
        wait()
        with patch.object(em, "releases", return_value=em.catalog([release("0.7.3")])):
            dialog.fetch()
            wait()
        self.assertIn("Есть обновление", dialog.update.cget("text"))
        dialog.installed(engine)
        self.assertEqual(app.engine.get(), str(old))
        dialog.use()
        wait()
        self.assertEqual(app.engine.get(), str(engine))
        self.assertEqual(app.profiles["saved"]["engine"], str(old))
        self.assertEqual(launcher.preferences(launcher.ENGINE_SETTINGS)["active"], str(engine))
        dialog.close()
        for callback in root.tk.splitlist(root.tk.call("after", "info")):
            root.after_cancel(callback)
