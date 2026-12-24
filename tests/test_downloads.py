"""Exercise the actual Tk picker and download handoff without a network call."""
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import threading
import tkinter as tk
import unittest
from unittest.mock import patch

from download_dialog import DownloadDialog
from downloads import CATALOG, acquire


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_picker_and_links(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.withdraw()
        with patch.object(tk.Toplevel, "deiconify"), patch.object(tk.Toplevel, "grab_set"):
            dialog = DownloadDialog(root, self.base, None)
        self.assertEqual(len(CATALOG), 7)
        self.assertEqual(CATALOG["Muse Glimmer 1.5 30B"][0].size, 19307681408)
        self.assertEqual(CATALOG["Mistral 5 Nano"][0].size, 59214119810)
        self.assertEqual([p.variant for p in CATALOG["Gemma 4"]],
                         ["12B · F8", "26B A4B · NVFP4-F8", "31B · NVFP4-F8"])
        self.assertEqual(len(CATALOG["Qwen3.8 Flash Next"]), 11)
        urls = set()
        for i, packs in enumerate(CATALOG.values()):
            dialog.family.current(i)
            dialog.select_family()
            self.assertEqual(len(dialog.variant["values"]), len(packs))
            for j, pack in enumerate(packs):
                dialog.variant.current(j)
                dialog.refresh()
                self.assertEqual(dialog.pack, pack)
                self.assertIn(pack.variant, dialog.variant.get())
                if dialog.family.get() == "Gemma 4":
                    self.assertIn(("Только текст", "Текст и изображения", "16 ГБ")[j], dialog.note["text"])
                    self.assertEqual(pack.repo, "Gemma-4-Basalt")
                self.assertEqual(dialog.info.get(), pack.name)
                self.assertRegex(pack.url, r"^https://huggingface.co/jesdga/[^/]+/resolve/[a-f0-9]{40}/[^/]+\.basalt$")
                self.assertRegex(pack.sha256, "^[a-f0-9]{64}$")
                with patch("download_dialog.webbrowser.open") as show:
                    dialog.open_source()
                    show.assert_called_once_with(pack.page(pack.name))
                urls.add(pack.url)
        self.assertEqual(len(urls), 20)
        dialog.pack.partial(self.base).write_bytes(b"partial")
        dialog.refresh()
        self.assertEqual(dialog.action["text"], "Продолжить")
        dialog.family.current(0)
        dialog.select_family()
        self.assertEqual(dialog.action["text"], "Скачать")
        dialog.busy = True
        dialog.queue.put(("cancel", "Остановлено"))
        dialog.poll()
        self.assertTrue(dialog.variant.instate(["readonly"]))
        self.assertTrue(dialog.family.instate(["readonly"]))
        dialog.close()

    def test_resume_and_existing_file(self):
        data = b"small offline fixture"
        pack = replace(CATALOG["Qwen3.8 Flash Next"][3], size=len(data),
                       sha256=hashlib.sha256(data).hexdigest())
        part = pack.partial(self.base)
        part.write_bytes(data[:6])

        def receive(pack, path, offset, *_):
            self.assertEqual(offset, 6)
            with path.open("ab") as stream:
                stream.write(data[offset:])

        with patch("downloads.receive", side_effect=receive) as fetch:
            args = (pack, self.base, threading.Event(), lambda *args: None)
            path, existing = acquire(*args)
            self.assertFalse(existing)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(acquire(*args), (path, True))
            fetch.assert_called_once()
