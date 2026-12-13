"""Offline checks with empty packs, temporary settings and simulated GPUs."""
import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import lab
import launcher
import manual_args


INK = "Inkling-2-Mini-NVFP4-MX8.basalt"
QWEN = "Qwen4-35B-A3B-MXFP8.basalt"


class ConfigurationTests(unittest.TestCase):
    def test_vision_targets(self):
        for model, mode, target in [(INK, "gpu0", "dynamic"), (INK, "peer", "dynamic"),
                                    (QWEN, "gpu0", "0"), (QWEN, "gpu1", "1"), (QWEN, "peer", "1")]:
            for enabled in ("off", "on"):
                with self.subTest(model=model, mode=mode, vision=enabled):
                    cfg = lab.configuration(Path(model), mode, enabled, 32, 8080, version="0.7.3")
                    self.assertEqual(cfg["models"][0]["vision"], target if enabled == "on" else "off")
                    self.assertNotIn("resident-budget-gib", cfg["engine"])

    def test_protected_flags(self):
        for flag in ("--api-key", "--api-key-file"):
            profile = launcher.profile_settings({"manual": True, "flags": f"--gpu 0 {flag}=example"})
            self.assertEqual(profile, {"manual": False, "flags": ""})


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("ink", "other", "qwen"):
            folder = self.base / name
            folder.mkdir()
            (folder / (QWEN if name == "qwen" else INK)).touch()
        self.enterContext(patch.object(launcher, "PREFS", self.base / "launcher.json"))
        self.enterContext(patch.object(launcher, "PROFILES", self.base / "model_profiles.json"))
        cards = [{"index": str(i), "name": f"Test {i}", "memory.total": "16384"} for i in range(2)]
        self.enterContext(patch.object(lab, "gpu_list", return_value=cards))
        self.enterContext(patch.object(lab, "memory", return_value={"total_mib": 65536}))
        self.enterContext(patch.object(lab, "benchmark_ready", return_value=True))
        lab.save(launcher.PREFS, dict(models=str(self.base / "ink"), file=INK, engine="basalt-v0.7.3",
                                     gpu=[0], kv="nvfp4", context="32K", vision=True, manual=False,
                                     flags="--gpu 0,1 --gpu-mode peer --vision 1 --resident-budget-gib 10"))
        self.root = tk.Tk()
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.app = launcher.Launcher(self.root)

    def select(self, path):
        app = self.app
        app.model.set(next(k for k, v in app.model_paths.items() if Path(v) == path))
        app.select_model()

    def test_switch_save_and_reload(self):
        app = self.app
        self.assertEqual(app.options()["flags"], "")
        app.manual.set(True)
        app.switch_editor()
        self.assertEqual(manual_args.parse(app.options()["flags"]).vision, "dynamic")
        app.save_button.invoke()
        app.models.set(str(self.base))
        app.scan()
        self.select(Path("qwen") / QWEN)
        self.assertFalse(app.manual.get())
        self.assertEqual(app.options()["flags"], "")
        app.gpu[1].set(True)
        app.mode.set("Peer")
        app.context.set("64K")
        app.engine.set("basalt-v0.7.2")
        app.benchmark.set(True)
        app.suite.set("Быстрая проверка запуска")
        app.vision.set(True)
        app.manual.set(True)
        app.switch_editor()
        app.flags.insert("end", " --resident-budget-gib 10")
        self.assertEqual(manual_args.parse(app.options()["flags"]).vision, "1")
        app.save_button.invoke()
        self.select(Path("ink") / INK)
        ink = app.options()
        self.assertIn("--vision dynamic", ink["flags"])
        self.assertNotIn("resident-budget", ink["flags"])
        self.assertNotIn("ple-io", ink["flags"])
        self.assertEqual((ink["gpu"], ink["context"], ink["kv"]), ([0], "32K", "nvfp4"))
        self.assertEqual(ink["engine"], "basalt-v0.7.3")
        self.assertFalse(ink["benchmark"])
        window = tk.Toplevel(self.root)
        window.withdraw()
        self.app = launcher.Launcher(window)
        qwen = self.app.options()
        self.assertEqual((qwen["gpu"], qwen["mode"]), ([0, 1], "Peer"))
        self.assertEqual(qwen["engine"], "basalt-v0.7.2")
        self.assertTrue(qwen["benchmark"])
        self.assertEqual(qwen["suite"], "Быстрая проверка запуска")
        self.assertIn("--resident-budget-gib 10", qwen["flags"])
        self.assertNotIn("dynamic", qwen["flags"])
        self.select(Path("ink") / INK)
        self.assertEqual(self.app.options(), ink)

    def test_invalid_manual_vision_is_flagged(self):
        app = self.app
        app.manual.set(True)
        app.flags.insert("end", "--gpu 0 --vision 0")
        app.switch_editor()
        self.assertTrue(app.action.instate(["disabled"]))
        self.assertIn("--vision dynamic", app.summary.get())
        app.fill_flags()
        app.sync()
        self.assertFalse(app.action.instate(["disabled"]))

    def test_same_name_files_and_refresh(self):
        app = self.app
        app.context.set("128K")
        app.models.set(str(self.base / "other"))
        app.scan()
        self.assertEqual(app.context.get(), "8K")
        app.context.set("16K")
        app.scan()
        self.assertEqual(app.context.get(), "16K")
        app.models.set(str(self.base))
        app.scan()
        self.assertEqual(app.context.get(), "16K")
        app.models.set(str(self.base / "ink"))
        app.scan()
        self.assertEqual(app.context.get(), "128K")
