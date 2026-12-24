"""Offline pack metadata, launcher and command-line preflight."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import compatibility as c
from downloads import CATALOG
import lab
import launcher
import manual_args


def write_pack(path, meta, projector=False, sections=()):
    payload = json.dumps(meta).encode()
    header = bytearray(65536)
    struct.pack_into("<8sIIQ", header, 0, b"BASALTMF", 2, 1 + projector + len(sections), len(header) + len(payload))
    for i, section in enumerate(sections, 1 + projector):
        struct.pack_into("<64s", header, 64 + i*128, section)
    if projector:
        struct.pack_into("<64s", header, 192, b"vision/mmproj")
    struct.pack_into("<64sQQ32s", header, 64, b"meta", len(header), len(payload),
                     hashlib.sha256(payload).digest())
    path.write_bytes(header + payload)


class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.base / "renamed.basalt"
        self.cards = [{"index": str(i)} for i in range(2)]

    def test_metadata_precedence_and_replacement(self):
        path = self.base / "Qwen3.8-FN-NVFP4-DQ8.basalt"
        write_pack(path, {"name": "ckpt", "gguf_kv": {"general.architecture": "qwen4exp",
                          "qwen4exp.block_count": 40, "qwen4exp.embedding_length": 2048},
                          "checkpoint": {"experts": {"format": "mxfp8"}}})
        self.assertEqual(c.identify(path), c.Model(c.Q4, "MXFP8", True))
        self.assertTrue(launcher.ple_available(path))
        write_pack(path, {"arch": "inkling2"})
        self.assertFalse(launcher.ple_available(path))
        self.assertEqual(lab.vision_target(path, "1", True), "dynamic")
        path.write_bytes(path.read_bytes()[:-1])
        self.assertEqual(c.identify(path), c.Model(c.FN, "NVFP4-DQ8", False))

    def test_flash_next_projection_metadata(self):
        for projection, quant in (("Q8_0", "NVFP4-DQ8"), ("Q6_K", "NVFP4-DQ6_K")):
            write_pack(self.path, {"gguf_kv": {"general.architecture": "qwen4exp",
                        "qwen4exp.block_count": 48, "qwen4exp.embedding_length": 2560},
                        "checkpoint": {"experts": {"format": "nvfp4"}, "dense": {"projections": projection}}})
            self.assertEqual(c.identify(self.path), c.Model(c.FN, quant, True))

    def test_basalt_080_packs_and_kv(self):
        for family in (c.Q4, c.FN):
            model = c.Model(family, "NVFP4", True)
            self.assertFalse(c.check(model, "0.7.3", 2, "split", "q4_0").error)
            result = c.check(model, "0.8.0", 2, "split", "q4_0")
            self.assertNotIn("q4_0", result.formats)
            self.assertIn("nvfp4", result.error)
            self.assertFalse(c.check(model, "0.8.0", 2, "split", "nvfp4").error)
        mx = c.Model(c.Q4, "MXFP8", True)
        self.assertIn("0.8.0", c.check(mx, "0.8.0", 2, "split").error)
        self.assertFalse(c.check(mx, "0.8.0", 2, "peer", "nvfp4").error)
        path = self.base / "Qwen4-35B-A3B-MXFP8.basalt"
        write_pack(path, {"name": "Qwen4-35B-A3B", "checkpoint": {"experts": {"format": "mxfp8"}}})
        flags = "--gpu 0,1 --gpu-mode peer --kv nvfp4 --vision 1 --resident-budget-gib 10"
        for version in ("0.7.3", "0.8.0", "0.10.0", "0.11.0"):
            self.assertTrue(c.check(mx, version, 2, "split").error)
            args = SimpleNamespace(manual=manual_args.parse(flags), version=version)
            spec = (path, "peer", "on", 8)
            self.assertEqual(lab.compatible_specs(args, [spec], self.cards), [spec])
            self.assertEqual(args.manual.extra, ["--resident-budget-gib", "10"])
            cfg = lab.config_for(args, spec, 8080, "0,1")
            self.assertEqual("peer-exclusive" in cfg.get("engine", {}), version == "0.7.3")
        write_pack(self.path, {"name": "Qwen4-35B-A3B-STQ", "stq": {"n_layers": 40},
                               "checkpoint": {"experts": {"format": "nvfp4"}}})
        stq = c.identify(self.path)
        self.assertEqual(stq.quant, "STQ")
        self.assertFalse(c.check(stq, "0.8.0", 1, "gpu0").error)
        for mode in ("peer", "split"):
            self.assertTrue(c.check(stq, "0.8.0", 2, mode).error)
            self.assertTrue(c.check(c.Model(c.DENSE, "", True), "0.8.0", 2, mode, "nvfp4").error)
            self.assertFalse(c.check(c.Model(c.INK, "", True), "0.8.0", 2, mode, "nvfp4").error)
        for family, limit in (("DeepSeek", 5), ("Hy4", 4), ("ERNIE", 4)):
            model = c.Model(family, "", True)
            self.assertFalse(c.check(model, "0.8.0", limit, "peer", "fp8").error)
            self.assertTrue(c.check(model, "0.8.0", limit + 1, "peer", "fp8").error)
            self.assertTrue(c.check(model, "0.8.0", 3, "split", "fp8").error)

    def test_unknown_model_and_engine(self):
        self.path.write_bytes(b"bad")
        result = c.check(c.identify(self.path), "0.7.3", 1, "gpu0")
        self.assertTrue(result.warning)
        self.assertFalse(result.error)
        self.assertEqual(result.formats, c.KV_FORMATS)
        self.assertTrue(c.check(c.Model(c.Q4, "MXFP8", True), "0.9.0", 2, "split").warning)
        docs = self.base / "docs/changelog"
        docs.mkdir(parents=True)
        (docs / "index.md").write_text("# Changelog\n| [0.7.2](0.7.2.md) |", encoding="utf-8")
        self.assertEqual(c.folder_version(self.base), "0.7.2")

    def test_version_and_modes(self):
        mx = c.Model(c.Q4, "MXFP8", True)
        self.assertTrue(c.check(mx, "0.7.1", 1, "gpu1").error)
        self.assertFalse(c.check(mx, "0.7.2", 1, "gpu1").error)
        self.assertTrue(c.check(mx, "0.7.2", 2, "peer").error)
        self.assertTrue(c.check(mx, "0.7.3", 2, "split").error)
        self.assertFalse(c.check(mx, "0.7.3", 2, "peer", "fp16").error)
        self.assertFalse(c.check(c.Model(c.Q4, "NVFP4", True), "0.7.3", 2, "split").error)
        ink = c.Model(c.INK, "NVFP4", True)
        self.assertEqual(c.check(ink, "0.6.0", 1, "gpu1").formats, ("fp16", "fp8"))
        self.assertFalse(c.check(ink, "0.7.3", 2, "split", "nvfp4").error)
        self.assertTrue(c.check(ink, "0.7.3", 2, "peer", "q4_0").error)
        self.assertTrue(c.check(c.Model(c.Q36, "", True), "0.7.3", 2, "peer").error)
        dense = c.Model(c.DENSE, "QUASAR-NVFP4", True)
        self.assertTrue(c.check(dense, "0.7.3", 3, "peer", "int8", 32768).error)
        self.assertFalse(c.check(dense, "0.7.3", 3, "split", "int8", 32768).error)

    def test_catalog_configuration(self):
        for label, packs in CATALOG.items():
            for pack in packs:
                path = self.base / pack.name
                path.touch()
                model = c.identify(path)
                self.assertTrue(model.family, label)
                self.assertEqual(model.quant, pack.quant)
                if model.family in (c.MUSE, c.MISTRAL):
                    self.assertTrue(c.check(model, "0.8.0", 1, None).error)
                    for mode, devices in lab.MODES.items():
                        result = c.check(model, "0.10.0", len(devices.split(",")), mode, model.default_kv)
                        self.assertEqual(bool(result.error), mode in ("tensor", "peer" if model.family == c.MUSE else "split"))
                        cfg = lab.configuration(path, mode, "on", 32, 8080, version="0.10.0")
                        self.assertEqual(cfg["models"][0]["vision"], "dynamic")
                        self.assertEqual(cfg["models"][0]["kv"], "fp16" if model.family == c.MUSE else "fp8")
                        self.assertEqual(cfg["engine"], {"ram-reserve-mib": 1024})
                    continue
                if label == "Gemma 4":
                    self.assertEqual(model.family, c.GEMMA)
                    self.assertEqual(model.text_only, "12B" in pack.name)
                    self.assertFalse(launcher.ple_available(path))
                    for mode in ("gpu0", "gpu1", "split", "peer"):
                        with self.subTest(pack=pack.name, mode=mode):
                            gpu = lab.MODES[mode]
                            result = c.check(model, "0.7.3", len(gpu.split(",")), mode, "fp8", 32768)
                            self.assertEqual(result.formats, ("fp16", "fp8"))
                            self.assertEqual(bool(result.error), mode in ("peer", "split"))
                            if result.error:
                                continue
                            cfg = lab.configuration(path, mode, "off" if model.text_only else "on", 32, 8080)
                            entry = cfg["models"][0]
                            self.assertEqual((entry["kv"], entry["gpu"]), ("fp16", gpu))
                            self.assertEqual(entry["vision"], "off" if model.text_only else "dynamic")
                            self.assertNotIn("ple-io", cfg["engine"])
                    continue
                for mode in ("gpu1", "split", "peer"):
                    with self.subTest(pack=pack.name, mode=mode):
                        gpu = lab.MODES[mode]
                        result = c.check(model, "0.7.3", len(gpu.split(",")), mode, "int8", 32768)
                        self.assertEqual(bool(result.error), pack.quant == "MXFP8" and mode == "split")
                        cfg = lab.configuration(path, mode, "on", 32, 8080, version="0.7.3")
                        entry = cfg["models"][0]
                        self.assertEqual(entry["kv"], "int8")
                        self.assertEqual(entry["gpu"], gpu)
                        self.assertEqual(entry["vision"], "dynamic" if model.family == c.INK else "1")
                        self.assertEqual(launcher.ple_available(path), model.family == c.Q4)
                        self.assertNotIn("resident-budget-gib", cfg["engine"])
                if model.family == c.FN:
                    self.assertTrue(c.check(model, "0.6.2", 1, "gpu0", "nvfp4").error)
                    self.assertFalse(c.check(model, "0.7.3", 2, "split", "nvfp4").error)

    def test_0100_embedded_vision_and_manual_config(self):
        for arch, family, quant, mode, kv, spec in (
                ("museglimmer", c.MUSE, "NVFP4", "split", "nvfp4", "16"),
                ("mistral5", c.MISTRAL, "MXFP4", "peer", "int8", "4")):
            meta = {"general.architecture": arch}
            write_pack(self.path, {"gguf_kv": meta}, projector=True)
            self.assertTrue(c.identify(self.path).text_only)
            self.assertIn("текст", c.check(c.identify(self.path), "0.10.0", 1, None, vision="dynamic").error)
            meta[arch + ".vision.block_count"] = 50
            write_pack(self.path, {"gguf_kv": meta})
            model = c.identify(self.path)
            self.assertEqual(model, c.Model(family, quant, True))
            self.assertFalse(launcher.ple_available(self.path))
            for flag, problem in (("--vision 1", "dynamic"), ("--ple-io ram", "PLE"),
                                  ("--kv q4_0", "q4_0"), ("--max-context 1048577", "1M"),
                                  ("--resident-experts", "resident-experts"), ("--suffix-draft 0", "suffix-draft")):
                args = SimpleNamespace(manual=manual_args.parse("--gpu 0 " + flag), version="0.10.0")
                with self.assertRaisesRegex(ValueError, problem):
                    lab.compatible_specs(args, [(self.path, "gpu0", "on", 32)], self.cards)
            flags = f"--gpu 1,0 --gpu-mode {mode} --kv {kv} --vision dynamic --max-context 1048576 --spec {spec}"
            args = SimpleNamespace(manual=manual_args.parse(flags), version="0.10.0")
            run = (self.path, mode, "on", 1024)
            self.assertEqual(lab.compatible_specs(args, [run], self.cards), [run])
            entry = lab.config_for(args, run, 8080, "1,0")["models"][0]
            self.assertEqual((entry["gpu"], entry["gpu-mode"], entry["vision"], entry["kv"]),
                             ("1,0", mode, "dynamic", kv))
            self.assertEqual(args.manual.extra, ["--spec", spec])

    def test_0100_limits_and_regressions(self):
        for family, mode, limit in ((c.MUSE, "split", 8), (c.MISTRAL, "peer", 6),
                                    ("DeepSeek", "peer", 5), ("Hy4", "peer", 4), ("ERNIE", "peer", 6)):
            model = c.Model(family, "", True)
            self.assertFalse(c.check(model, "0.10.0", limit, mode, "fp8").error)
            self.assertTrue(c.check(model, "0.10.0", limit+1, mode, "fp8").error)
        self.assertIn("0.10.0", c.check(c.Model(c.MUSE, "", True), "0.9.0", 1, None).error)
        for family in (c.Q4, c.FN):
            model = c.Model(family, "NVFP4", True)
            self.assertNotIn("q4_0", c.check(model, "0.10.0", 2, "split").formats)
            self.assertFalse(c.check(model, "0.10.0", 2, "split", "nvfp4").error)
        for quant in ("STQ", "EXL3"):
            for mode in ("peer", "split"):
                self.assertTrue(c.check(c.Model(c.Q4, quant, True), "0.10.0", 2, mode).error)
        self.assertTrue(c.check(c.Model(c.DENSE, "", True), "0.10.0", 2, "peer", "nvfp4", 32768).error)
        self.assertTrue(c.check(c.Model(c.Q36, "", True), "0.10.0", 2, "peer").error)
        self.assertTrue(c.check(c.Model(c.GEMMA, "", True), "0.10.0", 2, "split").error)
        self.assertFalse(c.check(c.Model("Hy4", "", True), "0.10.0", 2, "split", "f32").error)
        dense = c.Model(c.DENSE, "", True)
        self.assertIn("yarn", c.check(dense, "0.10.0", 1, None, "int8", 524288).error)
        flags = ("--rope-scaling", "yarn", "--rope-scale", "2")
        self.assertFalse(c.check(dense, "0.10.0", 1, None, "int8", 524288, flags).error)
        ernie = lab.configuration(Path("ERNIE-5.5-Flash-Preview-MXFP4.basalt"), "peer", "off", 32, 8080,
                                  version="0.10.0")
        self.assertNotIn("max-running", ernie["models"][0])
        self.assertEqual(ernie["models"][0]["kv"], "fp8")

    def test_0110_tensor_pack_sections_and_order(self):
        meta = {"name": "Qwen4-35B-A3B", "checkpoint": {"experts": {"format": "nvfp4"}}}
        for sections in ((), (b"dense_i8",), (b"hc_fp8",), (b"dense_i8", b"hc_fp8")):
            path = self.base / f"model-{len(sections)}-{sections[:1]}.basalt"
            write_pack(path, meta, sections=sections)
            pack = c.identify(path)
            self.assertEqual(pack.tensor_rows, len(sections) == 2)
            self.assertEqual(bool(c.check(pack, "0.11.0", 2, "tensor").error), len(sections) != 2)
            self.assertFalse(c.check(pack, "0.11.0", 2, "peer").error)
        flags = "--gpu 1,0 --gpu-mode tensor --kv int8 --diag-tensor-link=host --drafter mtp"
        args = SimpleNamespace(manual=manual_args.parse(flags), version="0.11.0")
        spec = (path, "tensor", "off", 8)
        self.assertEqual(lab.compatible_specs(args, [spec], self.cards), [spec])
        self.assertEqual(lab.config_for(args, spec, 8080, "1,0")["models"][0]["gpu"], "1,0")
        self.assertIn("--diag-tensor-link=host", args.manual.extra)
        for arg in ("--drafter dmtp", "--diag-tensor-link bad", "--kv-pool full --vision-cache-mib -1"):
            args.manual = manual_args.parse(flags + " " + arg)
            with self.assertRaises(ValueError):
                lab.compatible_specs(args, [spec], self.cards)
        for quant in ("MXFP8", "STQ", "EXL3"):
            self.assertTrue(c.check(c.Model(c.Q4, quant, True), "0.11.0", 2, "tensor").error)
        for family in c.FORMATS:
            if family not in (c.MISTRAL, c.Q4):
                self.assertTrue(c.check(c.Model(family, "", True), "0.11.0", 2, "tensor").error, family)
            self.assertFalse(c.check(c.Model(family, "", True), "0.11.0", 1, "gpu0").error, family)

    def test_0110_mistral_tensor(self):
        m = c.Model(c.MISTRAL, "MXFP4", True)
        for count in (1, 3):
            self.assertTrue(c.check(m, "0.11.0", count, "tensor").error)
        self.assertTrue(c.check(m, "0.10.0", 2, "tensor").error)
        self.assertTrue(c.check(m, "0.11.0", 2, "tensor", vision="dynamic").error)
        self.assertFalse(c.check(m, "0.11.0", 2, "peer", vision="dynamic").error)
        self.assertFalse(c.check(m, "0.11.0", 2, "tensor", "fp8", extra=("--spec=0", "--draft-vocab=none")).error)
        for flag in ("--kv-pool full", "--max-running=2", "--draft-vocab none", "--ple-io direct",
                     "--resident-experts", "--kv-disk x", "--suffix-draft 0"):
            opts = manual_args.parse("--gpu 0,1 --gpu-mode tensor " + flag)
            self.assertTrue(c.check(m, "0.11.0", 2, "tensor", extra=opts.extra, ple_io=opts.ple_io).error, flag)

    def test_0110_disk_cache(self):
        flags = '--kv int8 --kv-resident 20480 --kv-disk "D:\\Cache dir" --max-context 131072'
        for family in (c.Q4, c.FN):
            pack = c.Model(family, "NVFP4", True)
            def problem(text, mode="gpu0", version="0.11.0"):
                opts = manual_args.parse(text)
                return c.check(pack, version, 1 if mode == "gpu0" else 2, mode,
                               opts.kv, opts.max_context, opts.extra).error
            self.assertFalse(problem(flags))
            self.assertFalse(problem(flags + " --no-prompt-split", "peer"))
            self.assertTrue(problem(flags, "peer"))
            self.assertTrue(problem(flags, "split"))
            self.assertTrue(problem(flags, version="0.10.0"))
            self.assertIn("32896", problem(flags + " --spec 16"))
            self.assertFalse(problem(flags.replace("20480", "32896") + " --spec 16"))
            for bad in ("--kv-disk x", "--kv int8 --kv-disk x", flags.replace("int8", "nvfp4"),
                        flags.replace("20480", "20479"), flags + " --max-running 2", flags + " --listen-fd 3",
                        flags + " --conversation-cache-disk-mib=1024", flags + " --conversation-cache-mib 64",
                        flags + " --conversation-cache-park-mode wrong", flags + " --conversation-cache-page-lock 1"):
                self.assertTrue(problem(bad), bad)
            self.assertFalse(problem(flags + " --conversation-cache-page-lock off --conversation-cache-park-mode auto"
                                     " --vision-cache-mib=0 --prompt-cache-every 16384"))

    def test_0110_muse_quantization(self):
        for quant, file_type in (("STQ", 46), ("MXFP8", 46), ("NVFP4", 0)):
            path = self.base / (quant + ".basalt")
            data = {"arch": "museglimmer", "gguf_kv": {"general.file_type": file_type,
                                                      "museglimmer.vision.block_count": 50}}
            if quant == "STQ":
                data["stq"] = {"layout": "PAIR1"}
            write_pack(path, data)
            model = c.identify(path)
            self.assertEqual(model.quant, quant)
            self.assertEqual(bool(c.check(model, "0.10.0", 1, None).error), quant != "NVFP4")
            self.assertFalse(c.check(model, "0.11.0", 8, "split", "nvfp4", vision="dynamic").error)
            self.assertTrue(c.check(model, "0.11.0", 2, "peer").error)

    def test_gemma_projector_and_cli(self):
        args = SimpleNamespace(manual=None, version="0.7.3", kv=None)
        specs = [(self.path, "gpu1", vision, 32) for vision in ("off", "on")]
        write_pack(self.path, {"arch": "gemma4_unified"})
        with patch("builtins.print"):
            self.assertEqual(lab.compatible_specs(args, specs, self.cards), specs[:1])
        write_pack(self.path, {"arch": "gemma4"}, projector=True)
        self.assertEqual(lab.compatible_specs(args, specs, self.cards), specs)
        for flags, problem in (("--kv int8", "int8"), ("--max-context 262145", "256K"),
                               ("--vision 1", "dynamic"), ("--ple-io ram", "PLE")):
            args.manual = manual_args.parse("--gpu 1 " + flags)
            with self.assertRaisesRegex(ValueError, problem):
                lab.compatible_specs(args, specs[:1], self.cards)
        args.manual = manual_args.parse("--gpu 1 --vision dynamic --kv fp8 --max-context 262144")
        spec = (self.path, "gpu1", "on", 256)
        self.assertEqual(lab.compatible_specs(args, [spec], self.cards), [spec])
        entry = lab.config_for(args, spec, 8080, "1")["models"][0]
        self.assertEqual((entry["kv"], entry["gpu"], entry["vision"]), ("fp8", "1", "dynamic"))

    def test_series_and_manual_flags(self):
        write_pack(self.path, {"name": "Qwen3.8-27B QUASAR NVFP4"})
        args = SimpleNamespace(manual=None, version="0.7.3", kv="nvfp4")
        specs = [(self.path, mode, "off", 32) for mode in ("gpu0", "split", "peer")]
        with patch("builtins.print"):
            self.assertEqual(lab.compatible_specs(args, specs, self.cards), specs[:1])
        for flags, error in (("--gpu all --gpu-mode split --kv nvfp4", "nvfp4"),
                             ("--gpu 1,0 --gpu-mode peer --kv fp16", "8K"),
                             ("--gpu 0 --kv k8v5 --kv-resident=2048", "kv-resident")):
            args.manual = manual_args.parse(flags)
            with self.assertRaisesRegex(ValueError, error):
                lab.compatible_specs(args, [(self.path, args.manual.gpu_mode or "gpu0", "on", 8)], self.cards)
        args.manual = manual_args.parse("--gpu 1,0 --gpu-mode peer --max-context 32768 --kv fp16 --resident-budget-gib 10")
        self.assertEqual(lab.compatible_specs(args, specs[2:], self.cards), specs[2:])
        cfg = lab.config_for(args, specs[2], 8080, "1,0")
        self.assertEqual(cfg["models"][0]["gpu"], "1,0")
        self.assertEqual(cfg["models"][0]["kv"], "fp16")
        self.assertEqual(args.manual.extra, ["--resident-budget-gib", "10"])
