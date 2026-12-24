"""Offline end-to-end Decode tests. No GPU, engine process or network."""
from contextlib import contextmanager, redirect_stdout
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import platform_tools as native
from unittest.mock import patch

import decode_benchmark as db
import decode_ui
import lab
import launcher


QWEN = Path("Qwen4-35B-A3B-MXFP8.basalt")
INK = Path("Inkling-2-Mini-NVFP4-MX8.basalt")


class DecodeTests(unittest.TestCase):
    def test_tensor_schedule_and_gpu_capability(self):
        for path in (Path("Qwen4-35B-A3B-NVFP4-U.basalt"), Path("Mistral-5-Nano-Preview-MXFP4.basalt")):
            settings = dict(modes="tensor")
            self.assertFalse(db.plan(settings, path, "0.11.0", 1).groups)
            self.assertFalse(db.plan(settings, path, "0.10.0", 2).groups)
            cards = [dict(index="0", compute_cap="12.0"), dict(index="1", compute_cap="8.9")]
            self.assertFalse(db.plan(settings, path, "0.11.0", 2, devices=cards).groups)
            cards[1]["compute_cap"] = "12.0"
            config, = db.plan(settings, path, "0.11.0", 2, devices=cards).groups
            cfg = lab.configuration(path, config.mode, "off", 8, 8080, config.kv, "0.11.0")
            config.apply(cfg)
            self.assertEqual(cfg["models"][0]["gpu-mode"], "tensor")
            self.assertNotIn("resident-experts", cfg["engine"])
        self.assertFalse(db.plan(settings, QWEN, "0.11.0", 2).groups)

    def test_basalt_0100(self):
        for name, mode, kv in (("Muse-Glimmer-1.5-30B-NVFP4", "split", "nvfp4"),
                               ("Mistral-5-Nano-Preview-MXFP4", "peer", "fp8")):
            path = Path(name + ".basalt")
            plan = db.plan(dict(kv=kv, modes="peer,split"), path, "0.10.0", 2)
            config, = plan.groups
            self.assertEqual(config.mode, mode)
            self.assertIn("low", " ".join(plan.warnings))
            cfg = lab.configuration(path, mode, "off", 8, 8080, kv, "0.10.0")
            config.apply(cfg)
            self.assertEqual(cfg["engine"], {"spec": 0, "ram-reserve-mib": 1024})
            self.assertFalse(db.plan(dict(ple="direct"), path, "0.10.0", 2).groups)
        self.assertFalse(db.plan(dict(budget="10"), "Muse-Glimmer-1.5.basalt", "0.10.0", 2).groups)

    def test_group_by_load_and_skip(self):
        plan = db.plan(dict(windows="8K, 8192, 16K", inputs="4K 8K", outputs="2K",
                            modes="gpu0,peer,split", tasks="story,code", repeats="3"), QWEN, "0.7.3", 2)
        self.assertEqual(len(plan.groups), 4)
        self.assertEqual(plan.measurements, 36)
        self.assertEqual(len(plan.skipped), 12)
        self.assertIn("Split", "\n".join(plan.skipped))
        self.assertIn("не помещаются", "\n".join(plan.skipped))

    def test_model_restrictions_and_values(self):
        for model, version, settings in [
            (QWEN, "0.7.2", dict(modes="peer")), (QWEN, "0.8.0", dict(kv="q4_0")),
            (INK, "0.8.0", dict(ple="direct")), (INK, "0.8.0", dict(modes="gpu1")),
            ("Gemma-4-12B-it-F8.basalt", "0.8.0", dict(windows="512K")),
            ("Qwen3.8-27B-QUASAR-NVFP4.basalt", "0.8.0", dict(budget="10"))]:
            with self.subTest(settings=settings):
                self.assertFalse(db.plan(settings, model, version, 1 if model == INK else 2).groups)
        for settings in [dict(outputs="0"), dict(modes=""), dict(kv="--api-key"),
                         dict(windows="4097"), dict(repeats="-1"), dict(budget="2.5"), dict(warmup="a")]:
            with self.assertRaises(ValueError):
                db.plan(settings, INK, "0.8.0", 2)
        self.assertEqual(db.plan(dict(windows="1M"), INK, "0.8.0", 1).measurements, 5)

    def test_sample_and_delta(self):
        case = db.Case(4096, 2048, "story")
        reply = dict(choices=[dict(finish_reason="length", message=dict(content="ответ"))],
                     usage=dict(prompt_tokens=4095, completion_tokens=2048,
                                completion_tokens_details=dict(reasoning_tokens=500)),
                     timings=dict(predicted_per_second=46))
        sample = db.measure(reply, dict(output_tokens=9, decode_tok_s=700), case, 70)
        self.assertEqual((sample["status"], sample["decode"], sample["reasoning"]), ("ok", 46, 500))
        reply["usage"]["completion_tokens"] = 100
        short = db.measure(reply, dict(decode_tok_s=888), case, 0.1)
        result = db.aggregate([short, sample, dict(sample, decode=54)], 3)
        self.assertEqual((result["valid"], result["decode"], result["maximum"]), (2, 50, 54))
        self.assertEqual(result["status"], "partial")
        self.assertIsNone(db.aggregate([short], 1)["decode"])
        self.assertEqual(decode_ui.difference(result, dict(result, decode=40)), "+25.0")
        self.assertEqual(decode_ui.difference(result, dict(result, task="code")), "—")
        reply["usage"].update(completion_tokens=2048, prompt_tokens=3000)
        self.assertEqual(db.measure(reply, {}, case, 5)["status"], "input_mismatch")

    def test_prompt_fit(self):
        for target in (512, 4096, 65536, 1046528):
            def count(s):
                return len(s)//3 + 50
            text = db.prompt(db.Case(target, 2048, "code"), count)
            self.assertTrue(target - 8 <= count(text) <= target)
            self.assertTrue(text.endswith(db.TASKS["code"]))

    def test_repeated_prefix_and_interrupted_file(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan = db.plan(dict(prefix="repeat", warmup="0", repeats="2"), INK, "0.8.0", 1)
        series = db.Series(base, plan, lambda *args, **kwargs: None)
        requests = []

        def fake_api(url, endpoint, body=None, timeout=None):
            if endpoint == "/metrics":
                return {"requests": requests[:]}
            text = body["messages"][0]["content"]
            if endpoint.endswith("count_tokens"):
                return dict(input_tokens=len(text))
            requests.append(dict(id=len(requests), output_tokens=body["max_tokens"],
                                 prompt_tokens=len(text), reused=len(text)-1, decode_tok_s=37))
            return dict(choices=[dict(finish_reason="length")])

        with patch.object(db, "api", fake_api), redirect_stdout(io.StringIO()):
            series.begin(1, *next(iter(plan.groups.items())))
            series.run("", dict(alias="test", kv="int8"), base, {}, {}, 5)
        self.assertEqual([r["output_tokens"] for r in requests], [1, 2048, 2048])
        report = base / "decode.jsonl"
        with report.open("a", encoding="utf-8") as file:
            file.write('{"format":')
        row, = db.read_rows(report)
        self.assertEqual(row["valid"], 2)
        self.assertGreater(row["cached"], 4000)
        report.write_text('{"format":"decode-v1"}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            db.read_rows(report)

    def test_run_through_cli(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        model = base / QWEN
        model.touch()
        (base / "bin").mkdir()
        (base / native.BINARY).touch()
        cards = [dict(index=str(i), name=f"GPU {i}", **{"memory.total": "16384"}) for i in range(2)]
        mem = dict(total_mib=96*1024, free_mib=60000)
        options = dict(file=model.name, models=str(base), engine=str(base), gpu=[], manual=True,
                       flags="--api-key not-saved", benchmark=True, suite="ignore",
                       decode=dict(modes="gpu0,peer", kv="nvfp4", windows="16K", inputs="512,1K",
                                   outputs="64", repeats="2", warmup="16", budget="10", effort="high", ple="ram"))
        self.enterContext(patch.object(lab, "memory", return_value=mem))
        cmd = launcher.command(options, base, decode=True)
        self.assertNotIn("not-saved", " ".join(cmd))
        self.enterContext(patch.object(sys, "argv", cmd[cmd.index("decode")-1:]))
        self.enterContext(patch.object(lab, "ROOT", base))
        self.enterContext(patch.object(lab, "engine_version", return_value="0.7.3"))
        self.enterContext(patch.object(lab, "gpu_list", return_value=cards))
        self.enterContext(patch.object(lab, "available_port", return_value=5000))
        self.enterContext(patch.object(lab, "wait_ready", return_value={"loaded": True}))
        self.enterContext(patch.object(lab, "benchmark_ready", return_value=False))
        events = []
        self.enterContext(patch.object(lab, "gui_event", side_effect=lambda event, **kw: events.append((event, kw))))
        configs, requests = [], []

        @contextmanager
        def server(engine, folder, extra):
            configs.append(json.loads((folder / "config.json").read_text(encoding="utf-8")))
            if len(configs) == 1:
                raise RuntimeError("Simulated OOM")
            yield object()

        def mock_api(url, endpoint, body=None, timeout=None):
            if endpoint == "/metrics":
                return dict(engine=dict(kv="nvfp4", spec=0), requests=requests[:])
            text = body["messages"][0]["content"]
            if endpoint == "/v1/messages/count_tokens":
                return {"input_tokens": len(text)}
            self.assertEqual(endpoint, "/v1/chat/completions")
            n = body["max_tokens"]
            requests.append(dict(id=len(requests), output_tokens=n, prompt_tokens=len(text),
                                 decode_tok_s=40+len(requests), ttft_s=1.5))
            return dict(choices=[dict(finish_reason="length")], usage=dict(prompt_tokens=len(text), completion_tokens=n))

        self.enterContext(patch.object(lab, "server", server))
        self.enterContext(patch.object(lab, "api", mock_api))
        self.enterContext(patch.object(db, "api", mock_api))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(lab.main(), 1)
        self.assertEqual(len(configs), 2)
        cfg = configs[-1]
        entry = cfg["models"][0]
        self.assertEqual((entry["gpu"], entry["gpu-mode"], entry["reasoning-effort"]), ("0,1", "peer", "high"))
        for key, value in [("resident-budget-gib", 10), ("peer-exclusive", True), ("spec", 0),
                           ("suffix-draft", 0), ("ple-io", "ram")]:
            self.assertEqual(cfg["engine"][key], value)
        self.assertEqual([r["output_tokens"] for r in requests], [16, 64, 64, 64, 64])
        folder, = base.glob("Decode_*")
        rows = db.read_rows(folder / "decode.jsonl")
        self.assertEqual([r["decode"] for r in rows], [None, None, 41.5, 43.5])
        self.assertIn("Simulated OOM", rows[0]["error"])
        self.assertEqual(rows[2]["ram"], 96)
        self.assertEqual(len([1 for name, _ in events if name == "decode_row"]), 4)
        with (folder / "decode.csv").open(encoding="utf-8-sig", newline="") as file:
            self.assertEqual(len(list(csv.DictReader(file, delimiter=";"))), 4)
        samples = (folder / "run-0002/samples.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len({json.loads(s)["sha256"] for s in samples}), 4)

