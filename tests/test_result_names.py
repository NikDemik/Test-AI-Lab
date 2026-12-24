"""Exercise launcher and CLI paths with an empty pack and no Basalt process."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import platform_tools as native
from unittest.mock import patch

import lab
import launcher


class ResultNameTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = self.root / "Qwen4-35B-A3B-MXFP8.basalt"
        self.model.touch()
        self.cards = [{"index": str(i), "name": f"Test {i}", "memory.total": "16384"} for i in range(2)]
        self.args = SimpleNamespace(out=self.root, engine=self.root, version="0.7.3",
                                    manual=None, kv="int8", ple_io="ram")

    def run_launcher(self, **overrides):
        (self.root / "bin").mkdir()
        (self.root / native.BINARY).touch()
        self.enterContext(patch.object(lab, "ROOT", self.root))
        self.enterContext(patch.object(lab, "gpu_list", return_value=self.cards))
        self.enterContext(patch.object(lab, "memory", return_value={"total_mib": 65536, "free_mib": 32768}))
        self.enterContext(patch.object(lab, "engine_version", return_value="0.7.3"))
        self.enterContext(patch.object(lab, "available_port", return_value=8080))
        self.enterContext(patch.object(lab, "server", side_effect=OSError("offline")))
        self.enterContext(patch.dict(os.environ, TEST_AI_LAB_GUI="1"))
        settings = dict(models=str(self.root), file=self.model.name, engine=str(self.root),
                        gpu=[0, 1], mode="Peer", context="32K", kv="int8", ple_io="ram",
                        vision=True, benchmark=True, suite="Быстрая проверка запуска")
        out = self.root / "manual"
        settings.update(overrides)
        cmd = launcher.command(settings, out)
        with patch.object(sys, "argv", cmd[cmd.index("-u") + 1:]), patch("builtins.print"):
            self.assertEqual(lab.main(), 1)
        folder, = out.iterdir()
        return folder

    def test_launcher_folder_and_report(self):
        folder = self.run_launcher()
        self.assertRegex(folder.name, r"^Qwen4-35B-A3B-MXFP8_32K_peer_\d{8}-\d{6}$")
        self.assertTrue((folder / "summary.csv").is_file())
        result, = folder.rglob("result.json")
        row = json.loads(result.read_text(encoding="utf-8"))
        self.assertEqual(folder / row["folder"], result.parent)
        self.assertTrue((result.parent / "config.json").is_file())

    def test_manual_uses_effective_values_and_excludes_secrets(self):
        folder = self.run_launcher(manual=True, benchmark=False,
                                   flags="--gpu 1 --max-context 33000 --kv fp16 --api-key=secret --alias custom")
        self.assertRegex(folder.name, r"^Qwen4-35B-A3B-MXFP8_33000tok_gpu1_\d{8}-\d{6}$")

    def test_same_second(self):
        spec = (Path("Inkling 2 Mini.basalt"), "split", "on", 64)
        with patch.object(lab, "datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 13, 15, 43, 0, 123456)
            path = lab.new_run_path(self.root, spec)
            self.assertEqual(path.name, "Inkling-2-Mini_64K_split_20261213-154300")
            path.mkdir()
            self.assertEqual(lab.new_run_path(self.root, spec).name, path.name + ".123456")

    def test_series_reuses_existing_directory(self):
        spec = (self.model, "gpu0", "off", 32)
        path = lab.run_id(self.args, spec, self.cards, 64)
        self.assertRegex(path.name, r"^Qwen4-35B-A3B-MXFP8_32K_gpu0_\d{8}-\d{6}$")
        self.assertEqual(lab.run_id(self.args, spec, self.cards, 64, create=False), path)
        self.assertNotEqual(lab.run_id(self.args, spec, self.cards, 64, original=True), path)
        self.assertNotEqual(lab.run_id(self.args, spec, self.cards, 32), path)
        suffix = (path / ".run-id").read_text(encoding="utf-8")
        legacy = path.with_name(f"{self.model.stem}-64-gpu0-off-32K-{suffix}")
        legacy.mkdir(parents=True)
        self.assertEqual(lab.run_id(self.args, spec, self.cards, 64), legacy)
