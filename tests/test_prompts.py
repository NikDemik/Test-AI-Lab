"""Use synthetic prompts and token counts. Never contact Basalt."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prompts


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.base / "prepared"
        self.api = self.enterContext(patch.object(prompts, "api"))
        (self.base / "answers.json").write_text("{}", encoding="utf-8")
        (self.base / "manifest.csv").write_text(
            "file,case_id,record_offsets_percent\nprompts/256K/A.txt,A,50\n"
            "prompts/8K/A.txt,A,50\n", encoding="utf-8")
        for level, body in (("short", "факт"), ("256K", "фон\nфакт\nфон"), ("8K", "фон\nфакт")):
            path = self.base / "prompts" / level / "A.txt"
            path.parent.mkdir(parents=True)
            path.write_text(f"Вопрос\n<материалы>\n{body}\n</материалы>\n", encoding="utf-8")
        self.source = self.base / "prompts/8K/A.txt"

    def prepare(self, **kwargs):
        return prompts.prepare(self.base, self.dest, 8, None, "unused", "model", **kwargs)["A"]

    def test_original_is_byte_identical_without_token_counting(self):
        data = ("Я" * 10000 + "\r\n  \r\n").encode()
        self.source.write_bytes(data)
        prompts.check_originals(self.base, 8, None)
        info = self.prepare(adapt=False)
        self.assertEqual((self.dest / "prompts/8K/A.txt").read_bytes(), data)
        self.assertEqual(info["sha256"], hashlib.sha256(data).hexdigest())
        self.assertIsNone(info["filler_lines"])
        self.api.assert_not_called()

    def test_missing_original_fails_instead_of_using_another_level(self):
        with self.assertRaisesRegex(ValueError, "16K"):
            prompts.check_originals(self.base, 16, ["A"])
        self.api.assert_not_called()

    def test_default_adapts_long_input(self):
        self.api.side_effect = [{"input_tokens": 9000}, {"input_tokens": 7680}]
        info = self.prepare()
        self.assertGreater(info["filler_lines"], 0)
        self.assertEqual(info["tokens_estimated"], 7680)
        text = (self.dest / "prompts/8K/A.txt").read_text(encoding="utf-8")
        self.assertEqual(text.count("факт"), 1)

    def test_default_keeps_fitting_prompt(self):
        self.api.return_value = {"input_tokens": 7680}
        self.assertIsNone(self.prepare()["filler_lines"])
        self.assertEqual((self.dest / "prompts/8K/A.txt").read_bytes(), self.source.read_bytes())
