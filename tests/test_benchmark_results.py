"""Replay launcher events with local benchmark summaries, without starting Basalt."""
from pathlib import Path
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import lab
import launcher
from benchmark_results import BenchmarkResults, read_summary


class BenchmarkResultsTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.folder / "overall_summary.json"
        self.level = dict(level="32K", cases_total=3, cases_scored=2, passed=1,
                          by_group={"MH": {"passed": 1, "total": 2}},
                          performance={"decode_tok_s": {"median": 125.5}},
                          cases=[
                              dict(case_id="MH-01", exact_match=True, prompt_tokens=31000, ttft_s=0,
                                   expected_answer="Да", actual_answer="Да"),
                              dict(case_id="MH-02", exact_match=False, expected_answer="Нет",
                                   actual_answer="Ответ\nв две строки"),
                              dict(case_id="MH-03", exact_match=None, actual_answer="Без оценки"),
                          ])
        lab.save(self.path, {"model": "Test", "levels": [self.level]})

    def launcher(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        for key in ("PREFS", "PROFILES", "ENGINE_SETTINGS"):
            self.enterContext(patch.object(launcher, key, self.folder / (key + ".json")))
        self.enterContext(patch.object(lab, "gpu_list", return_value=[]))
        self.enterContext(patch.object(lab, "memory", return_value={"total_mib": 65536}))
        # Feed events directly. No child process or polling timer is needed.
        with patch.object(root, "after"):
            app = launcher.Launcher(root)
        app.event(dict(event="starting", folder=str(self.folder)))
        return app

    def test_opens_only_on_finish_and_shows_selected_answers(self):
        app = self.launcher()
        app.event(dict(event="result", stage="bench", passed=1, cases=3))
        self.assertFalse(any(isinstance(w, BenchmarkResults) for w in app.root.winfo_children()))
        app.finished(0)
        window, = [w for w in app.root.winfo_children() if isinstance(w, BenchmarkResults)]
        window.withdraw()
        self.assertIn("1 из 2", window.score["text"])
        self.assertIn("MH  1/2", window.score["text"])
        self.assertIn("125,5", window.speed["text"])
        self.assertEqual(len(window.table.get_children()), 3)
        self.assertEqual(window.table.set("0", "prompt_tokens"), "31 000")
        self.assertEqual(window.table.set("0", "ttft_s"), "0,00")
        self.assertEqual(window.table.set("1", "ttft_s"), "—")
        self.assertEqual(window.table.set("1", "result"), "Неверно")
        self.assertEqual(window.table.set("2", "result"), "Без эталона")
        window.table.selection_set("1")
        app.root.update()
        self.assertIn("Нет", window.detail.get("1.0", "end"))
        self.assertIn("Ответ\nв две строки", window.detail.get("1.0", "end"))

    def test_report_with_errors_and_multiple_levels(self):
        second = dict(level="64K", cases=[dict(error="HTTP 503"), dict(finish_reason="length")])
        lab.save(self.path, {"levels": [self.level, second]})
        app = self.launcher()
        app.event(dict(event="result", stage="bench", passed=0, cases=2, context_errors=1))
        app.finished(1)
        window, = [w for w in app.root.winfo_children() if isinstance(w, BenchmarkResults)]
        window.withdraw()
        window.level.current(1)
        window.show_level()
        self.assertEqual(len(window.table.get_children()), 2)
        self.assertEqual(window.table.set("0", "result"), "Ошибка")
        self.assertEqual(window.table.set("1", "result"), "Обрезан")
        self.assertIn("HTTP 503", window.detail.get("1.0", "end"))
        self.assertIn("Нет оценённых", window.score["text"])

    def test_no_popup_for_other_stages_stop_or_unreadable_report(self):
        app = self.launcher()
        with patch.object(launcher, "BenchmarkResults") as show:
            for stage in ("probe", "serve"):
                app.event(dict(event="result", stage=stage, cases=None))
                app.finished(0)
            app.event(dict(event="result", stage="bench", passed=1, cases=3))
            app.stopping = True
            app.finished(1)
            app.stopping = False
            app.closing = True
            app.finished(0)
            app.closing = False
            self.path.write_text("{", encoding="utf-8")
            app.finished(1)
            self.assertIn("overall_summary.json", app.log.get("1.0", "end"))
            self.path.unlink()
            app.finished(0)
            show.assert_not_called()

    def test_invalid_structure(self):
        for value in (None, {}, {"levels": []}, {"levels": [None]}, {"levels": [{"cases": [1]}]}):
            lab.save(self.path, value)
            with self.assertRaises(ValueError):
                read_summary(self.path)
