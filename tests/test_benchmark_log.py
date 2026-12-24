"""Replay benchmark errors without a running model or benchmark installation."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import lab
import placement
from benchmark_log import context_error, progress_line


ERROR = ('HTTP 400: {"error": {"message": "request exceeds the context window: '
         'prompt (287718 tokens) leaves no room to answer in the context (262144); '
         'requests are never truncated"}}')
LINE = "[01/12] NIAH-01 ERR  | prompt=207289 (cached=None) out=0 | ttft=Nones decode=None tok/s"


class BenchmarkLogTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_live_output_uses_engine_counts_and_restores_runner(self):
        level = self.folder / "256K"
        level.mkdir()
        (self.folder / "answers.json").write_text("{}", encoding="utf-8")
        results = self.folder / level.name.lower() / "results.jsonl"
        results.parent.mkdir(exist_ok=True)
        results.write_text(json.dumps({"case_id": "NIAH-01", "error": ERROR}) + "\n", encoding="utf-8")
        runner = SimpleNamespace(discover_levels=lambda path: [level], load_level_cases=lambda *a: [],
                                 find_new_basalt_request=lambda: None,
                                 run_benchmark=lambda *a: runner.print(LINE, flush=True))
        with patch.dict(sys.modules, run_context_benchmark=runner), redirect_stdout(io.StringIO()) as output:
            placement.run_with_metrics(self.folder, self.folder, self.folder, "unused", 1, {})
        self.assertFalse(hasattr(runner, "print"))
        message = output.getvalue()
        for expected in ("[01/12] NIAH-01", "287 718 токенов", "262 144 токена", "25 574 токена"):
            self.assertIn(expected, message)
        self.assertNotIn("None", message)
        self.assertNotIn("207289", message)
        self.assertEqual(json.loads(results.read_text(encoding="utf-8"))["error"], ERROR)

    def test_summary_counts_only_context_errors(self):
        cases = [{"error": ERROR}, {"error": "HTTP 503"}, {"error": None}]
        level = dict(cases_total=3, cases=cases, errors=2, truncated=0, passed=1, performance={})
        lab.save(self.folder / "overall_summary.json", {"levels": [level]})
        args = SimpleNamespace(cases=None, adapt_prompts=False, timeout=1)
        row = dict(k=256, model="test", temperature=0, max_tokens=4096)
        with patch("prompts.prepare", return_value={}), patch("lab.run_with_metrics"):
            with self.assertRaisesRegex(RuntimeError, "1 из 3.*Адаптация"):
                lab.benchmark(args, "unused", row, self.folder, {})
        self.assertEqual(row["context_errors"], 1)

    def test_other_progress_and_errors(self):
        path = self.folder / "results.jsonl"
        for status in ("PASS", "FAIL"):
            line = f"[02/12] IF-02   {status} | prompt=120 out=4"
            self.assertEqual(progress_line(line, path), line)
        self.assertIn("results.csv", progress_line(LINE, path))
        path.write_text(json.dumps({"case_id": "NIAH-01", "error": "HTTP 503"}), encoding="utf-8")
        self.assertIn("HTTP 503", progress_line(LINE, path))
        self.assertIsNone(context_error("HTTP 503"))

    def test_response_budget_is_not_prompt_overflow(self):
        error = "request exceeds the context window: prompt (8000 tokens) + max tokens (512) exceeds the context (8192)"
        message = context_error(error)
        self.assertIn("--max-tokens", message)
        self.assertNotIn("Превышение на", message)
