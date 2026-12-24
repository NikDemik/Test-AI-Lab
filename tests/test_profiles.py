"""Offline checks with empty packs, temporary settings and simulated GPUs."""
import tempfile
import tkinter as tk
import unittest
import platform_tools as native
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
                    for version in ("0.7.3", "0.8.0", "0.10.0", "0.11.0"):
                        cfg = lab.configuration(Path(model), mode, enabled, 32, 8080, version=version)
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
        self.enterContext(patch.object(launcher, "ENGINE_SETTINGS", self.base / "engine_settings.json"))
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

    def tearDown(self):
        # Each Toplevel removes its own Tcl commands on destroy.
        for callback in self.root.tk.splitlist(self.root.tk.call("after", "info")):
            self.root.tk.call("after", "cancel", callback)

    def select(self, path):
        app = self.app
        app.model.set(next(k for k, v in app.model_paths.items() if Path(v) == path))
        app.select_model()

    def test_navigation_and_empty_setup(self):
        app = self.app
        app.models.set(str(self.base / "empty"))
        app.engine.set("")
        app.scan()
        self.assertFalse(app.action.instate(["disabled"]))
        with patch.object(app, "manage_engine") as manage:
            app.action.invoke()
            manage.assert_called_once_with(True)
        app.paths_button.invoke()
        self.assertEqual(app.paths.winfo_manager(), "pack")
        app.log_button.invoke()
        self.assertEqual(app.panel.winfo_manager(), "pack")
        app.log_button.invoke()
        self.assertFalse(app.panel.winfo_manager())
        for index in (2, 1, 0):
            app.nav.items[index].invoke()
            self.root.update()
            self.assertEqual(app.tabs.index("current"), index)
            self.assertEqual(bool(app.source.winfo_manager()), index != 2)

    def test_tasks_map_to_cli_and_keep_profile(self):
        app = self.app
        engine = self.base / "basalt-v0.11.0"
        (engine / "bin").mkdir(parents=True)
        (engine / native.BINARY).touch()
        app.engine.set(str(engine))
        for task, stage in (("serve", "serve"), ("probe", "probe"), ("bench", "test"), ("serve", "serve")):
            app.task_buttons[task].invoke()
            cmd = launcher.command(app.options(), self.base)
            self.assertEqual(cmd[cmd.index("-u") + 2], stage)
            self.assertEqual(app.task.get(), task)
            self.assertEqual(bool(app.test_options.winfo_manager()), task != "serve")

    def test_direct_open_restores_profile(self):
        app = self.app
        app.context.set("64K")
        app.save_profile()
        for folder, name in (("qwen", QWEN), ("ink", INK)):
            with patch("launcher.filedialog.askopenfilename", return_value=str(self.base / folder / name)):
                app.pick_model()
            self.assertEqual(app.options()["file"], name)
        self.assertEqual(app.context.get(), "64K")

    def test_decode_tab_and_comparison(self):
        app = self.app
        app.tabs.select(app.decode)
        app.decode.entries["inputs"].set("1K, 4K")
        app.decode.checks["modes"]["peer"].set(True)
        app.sync()
        self.assertEqual(app.decode.schedule().measurements, 20)
        app.save_profile()
        app.models.set(str(self.base))
        app.scan()
        self.select(Path("qwen") / QWEN)
        self.assertEqual(app.decode.settings()["modes"], "gpu0")
        self.select(Path("ink") / INK)
        self.assertEqual(app.decode.settings()["modes"], "gpu0,peer")
        window = tk.Toplevel(self.root)
        window.withdraw()
        other = launcher.Launcher(window)
        self.assertEqual(other.decode.settings(), app.decode.settings())
        result = dict(valid=2, repeats=2, window=8192, decode=40, status="ok", task="story", output=512,
                      model=INK, cards="GPU 0", ram=64, version="0.8.0", series="a", group=1, error="")
        app.event(dict(event="decode_start", folder=str(self.base), total=4))
        for i, speed in enumerate((40, 60), 1):
            app.event(dict(event="decode_row", row=dict(result, decode=speed), done=i*2, total=4))
        self.assertEqual(app.compare.tree.set("1", "delta"), "+50.0")
        app.compare.choose()
        self.assertEqual(app.compare.tree.set("0", "delta"), "-33.3")
        app.running_decode = True
        app.finished(0)
        self.assertEqual(app.tabs.select(), str(app.compare))
        app.compare.clear()
        self.assertFalse(app.compare.tree.get_children())
        app.tabs.select(app.decode)
        app.decode.entries["inputs"].set("8K")
        app.sync()
        self.assertTrue(app.action.instate(["disabled"]))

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
        app.adapt_prompts.set(False)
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
        self.assertTrue(ink["adapt_prompts"])
        window = tk.Toplevel(self.root)
        window.withdraw()
        self.app = launcher.Launcher(window)
        qwen = self.app.options()
        self.assertEqual((qwen["gpu"], qwen["mode"]), ([0, 1], "Peer"))
        self.assertEqual(qwen["engine"], "basalt-v0.7.2")
        self.assertTrue(qwen["benchmark"])
        self.assertFalse(qwen["adapt_prompts"])
        self.assertEqual(qwen["suite"], "Быстрая проверка запуска")
        self.assertIn("--resident-budget-gib 10", qwen["flags"])
        self.assertNotIn("dynamic", qwen["flags"])
        self.select(Path("ink") / INK)
        self.assertEqual(self.app.options(), ink)

    def test_kv_selection_and_manual_validation(self):
        app = self.app
        path = self.base / "Qwen3.8-27B-QUASAR-NVFP4.basalt"
        path.touch()
        app.models.set(str(self.base))
        app.scan()
        self.select(Path(path.name))
        app.context.set("32K")
        app.kv.set("nvfp4")
        app.gpu[1].set(True)
        app.sync()
        self.assertEqual(tuple(app.kv_box["values"]), ("int8", "fp16"))
        self.assertEqual(app.kv.get(), "nvfp4")
        self.assertTrue(app.action.instate(["disabled"]))
        self.assertIn("nvfp4", app.compat_label["text"])
        app.kv.set("int8")
        app.kv_box.event_generate("<<ComboboxSelected>>")
        self.assertFalse(app.action.instate(["disabled"]))
        app.manual.set(True)
        app.switch_editor()
        self.assertIn("--kv int8", app.options()["flags"])
        self.assertNotIn("--ple-io", app.options()["flags"])
        app.flags.delete("1.0", "end")
        app.flags.insert("end", "--gpu all --gpu-mode peer --kv nvfp4 --max-context 32768")
        app.sync()
        self.assertTrue(app.action.instate(["disabled"]))
        self.assertIn("--kv nvfp4", app.options()["flags"])
        self.select(Path("qwen") / QWEN)
        app.gpu[1].set(True)
        app.sync()
        self.assertIn("Split", app.compat_label["text"])
        app.mode.set("Peer")
        app.sync()
        self.assertFalse(app.action.instate(["disabled"]))
        app.engine.set("basalt-v0.7.2")
        self.assertTrue(app.action.instate(["disabled"]))
        self.assertIn("0.7.2", app.compat_label["text"])

    def test_gemma_download_selection_and_profile(self):
        app = self.app
        text = self.base / "Gemma-4-12B-it-F8.basalt"
        image = self.base / "Gemma-4-26B-A4B-it-NVFP4-F8.basalt"
        text.touch()
        image.touch()
        app.use_download(self.base, text, False)
        self.assertEqual(app.options()["file"], text.name)
        self.assertTrue(app.vision_box.instate(["disabled"]))
        self.assertEqual(app.kv.get(), "fp16")
        self.assertEqual(tuple(app.kv_box["values"]), ("fp16", "fp8"))
        app.use_download(self.base, image, True)
        self.assertFalse(app.vision_box.instate(["disabled"]))
        app.vision_box.invoke()
        app.kv.set("fp8")
        app.manual.set(True)
        app.switch_editor()
        flags = app.options()["flags"]
        self.assertIn("--vision dynamic", flags)
        self.assertIn("--kv fp8", flags)
        self.assertNotIn("--ple-io", flags)
        app.save_button.invoke()
        self.select(Path(text.name))
        self.assertFalse(app.vision.get())
        self.assertEqual(app.kv.get(), "fp16")
        self.select(Path(image.name))
        self.assertEqual(app.options()["flags"], flags)

    def test_0100_profiles_flags_and_restore(self):
        app = self.app
        muse = self.base / "Muse-Glimmer-1.5-30B-NVFP4.basalt"
        mistral = self.base / "Mistral-5-Nano-Preview-MXFP4.basalt"
        muse.touch()
        mistral.touch()
        app.engine.set("basalt-v0.10.0")
        app.use_download(self.base, muse, False)
        self.assertEqual(tuple(app.kv_box["values"]), ("fp16", "int8", "fp8", "nvfp4"))
        app.gpu[1].set(True)
        app.kv.set("nvfp4")
        app.vision_box.invoke()
        app.manual.set(True)
        app.switch_editor()
        app.flags.insert("end", " --spec 16")
        app.sync()
        flags = app.options()["flags"]
        self.assertIn("--gpu 0,1 --gpu-mode split", flags)
        self.assertIn("--kv nvfp4 --vision dynamic", flags)
        self.assertNotIn("--resident-experts", flags)
        self.assertNotIn("--ple-io", flags)
        app.save_profile()
        self.select(Path(mistral.name))
        self.assertEqual(app.options()["gpu"], [0])
        self.assertEqual(app.options()["flags"], "")
        self.assertEqual(app.kv.get(), "fp8")
        app.gpu[1].set(True)
        app.sync()
        self.assertEqual(app.mode.get(), "Peer")
        app.mode.set("Split")
        app.sync()
        self.assertTrue(app.action.instate(["disabled"]))
        self.assertIn("Peer", app.compat_label["text"])
        self.select(Path(muse.name))
        self.assertEqual(app.options()["flags"], flags)
        window = tk.Toplevel(self.root)
        window.withdraw()
        restored = launcher.Launcher(window)
        self.assertEqual(restored.options()["flags"], flags)
        self.assertEqual(restored.options()["engine"], "basalt-v0.10.0")

    def test_0110_tensor_and_disk_profile(self):
        app = self.app
        engine = self.base / "basalt-v0.11.0"
        (engine / "bin").mkdir(parents=True)
        (engine / native.BINARY).touch()
        model = self.base / "Qwen4-35B-A3B-NVFP4-U.basalt"
        model.touch()
        app.engine.set(str(engine))
        app.use_download(self.base, model, False)
        app.gpu[1].set(True)
        app.mode.set("Tensor")
        app.vision.set(True)
        app.context.set("128K")
        app.sync()
        self.assertIn("Tensor", app.mode_box["values"])
        self.assertFalse(app.action.instate(["disabled"]))
        app.fill_flags()
        self.assertIn("--gpu-mode tensor", app.options()["flags"])
        self.assertIn("--vision 1", app.options()["flags"])
        self.assertNotIn("--resident-experts", app.options()["flags"])
        app.kv_disk.set(str(self.base / "Cache dir"))
        self.assertTrue(app.action.instate(["disabled"]))
        app.kv_resident.set("32768")
        self.assertFalse(app.action.instate(["disabled"]))
        app.mode.set("Peer")
        app.sync()
        app.fill_flags()
        opts = manual_args.parse(app.options()["flags"])
        self.assertIn(str(self.base / "Cache dir"), opts.extra)
        self.assertIn("--no-prompt-split", opts.extra)
        cmd = launcher.command(app.options(), self.base)
        with patch.object(lab.sys, "argv", cmd[cmd.index("-u")+1:]):
            args = lab.parse_args()
        args.version = "0.11.0"
        spec = (model, "peer", "on", 128)
        self.assertEqual(lab.compatible_specs(args, [spec], app.cards), [spec])
        cfg = lab.config_for(args, spec, 8080, "0,1")
        self.assertEqual(cfg["engine"]["kv-disk"], str(self.base / "Cache dir"))
        self.assertEqual(cfg["engine"]["kv-resident"], 32768)
        self.assertTrue(cfg["engine"]["no-prompt-split"])
        app.mode.set("Tensor")
        app.sync()
        app.fill_flags()
        app.save_profile()
        self.select(Path("ink") / INK)
        self.assertEqual(app.options()["kv_disk"], "")
        self.assertNotIn("Tensor", app.mode_box["values"])
        self.select(Path(model.name))
        self.assertEqual(app.mode.get(), "Tensor")
        self.assertEqual(app.kv_resident.get(), "32768")
        window = tk.Toplevel(self.root)
        window.withdraw()
        other = launcher.Launcher(window)
        self.assertEqual(other.options()["mode"], "Tensor")
        self.assertEqual(other.kv_disk.get(), str(self.base / "Cache dir"))
        other.engine.set("basalt-v0.10.0")
        self.assertTrue(other.action.instate(["disabled"]))
        self.assertEqual(other.mode.get(), "Tensor")

    def test_adaptation_control(self):
        app = self.app
        engine = self.base / "engine"
        (engine / "bin").mkdir(parents=True)
        (engine / native.BINARY).touch()
        app.engine.set(str(engine))
        self.assertTrue(app.adapt_box.instate(["disabled"]))
        app.benchmark.set(True)
        app.sync()
        self.assertTrue(app.adapt_box.instate(["selected", "!disabled"]))
        self.assertNotIn("--no-adapt", launcher.command(app.options(), self.base))
        app.adapt_box.invoke()
        for manual in (False, True):
            app.manual.set(manual)
            app.switch_editor()
            cmd = launcher.command(app.options(), self.base)
            self.assertIn("--no-adapt", cmd)
            self.assertFalse(any("--no-adapt" in s for s in cmd if s.startswith("--manual-args=")))
        app.suite.set("Быстрая проверка запуска")
        app.sync()
        self.assertTrue(app.adapt_box.instate(["disabled"]))
        self.assertNotIn("--no-adapt", launcher.command(app.options(), self.base))
        # Tk dispatches pointer events only to mapped widgets.
        self.root.attributes("-alpha", 0.0)
        self.root.deiconify()
        self.root.update()
        with patch.object(tk.Toplevel, "deiconify"):
            app.adapt_help.event_generate("<Enter>")
            self.assertIsNotNone(app.adapt_help.tip)
            app.adapt_help.event_generate("<Leave>")
            self.assertIsNone(app.adapt_help.tip)

    def test_manual_help_matches_selected_engine(self):
        from tkinter.scrolledtext import ScrolledText
        guides = {v: (lab.ROOT / f"manual-parameters-{v}.txt").read_text(encoding="utf-8")
                  for v in ("0.8.0", "0.10.0", "0.11.0")}
        for version in (*guides, "0.7.3"):
            engine = self.base / ("basalt-v" + version)
            docs = engine / "docs/configuration"
            docs.mkdir(parents=True)
            (docs / "index.md").write_text("Reference " + version)
            self.app.engine.set(str(engine))
            self.app.manual.set(True)
            self.app.switch_editor()
            before = self.app.options()["flags"]
            self.app.help_button.invoke()
            dialog = next(w for w in self.root.winfo_children() if isinstance(w, tk.Toplevel)
                          and w.title().startswith("Параметры Basalt "))
            suffix = ""
            if version in guides:
                revision = next(line for line in guides[version].splitlines() if line.startswith("Версия справки "))
                self.assertRegex(revision, r"^Версия справки \d+\.\d+(?:\.\d+)? · \d{2}\.\d{2}\.\d{4}$")
                suffix = " · " + revision
            self.assertEqual(dialog.title(), "Параметры Basalt " + version + suffix)
            box = next(w for frame in dialog.winfo_children() for w in frame.winfo_children()
                       if isinstance(w, ScrolledText))
            content = box.get("1.0", "end")
            self.assertIn("Reference " + version, content)
            for v, guide in guides.items():
                self.assertEqual(guide in content, version == v)
            self.assertEqual(self.app.options()["flags"], before)
            dialog.destroy()

    def test_help_search_includes_docs_and_wraps(self):
        engine = self.base / "basalt-v0.8.0"
        docs = engine / "docs/configuration"
        docs.mkdir(parents=True)
        (docs / "sampling.md").write_text("--KV-POOL [a.b] ПрИмЕрПоИсКа", encoding="utf-8")
        (docs / "diagnostics.md").write_text("--kv-pool [axb]", encoding="utf-8")
        self.app.engine.set(str(engine))
        self.app.show_help()
        search = next(w for dialog in self.root.winfo_children() if isinstance(dialog, tk.Toplevel)
                      for w in dialog.winfo_children() if isinstance(w, launcher.HelpSearch))
        box = search.box
        original = box.get("1.0", "end")
        search.entry.insert(0, "--kv-pool")
        total = original.lower().count("--kv-pool")
        self.assertGreater(total, 2)
        self.assertEqual(len(box.tag_ranges("match")), 2 * total)
        self.assertEqual(search.counter["text"], f"1 из {total}")
        search.previous.invoke()
        self.assertEqual(search.counter["text"], f"{total} из {total}")
        self.assertEqual(box.get(*box.tag_ranges("current_match")), "--kv-pool")
        search.previous.invoke()
        self.assertEqual(box.get(*box.tag_ranges("current_match")), "--KV-POOL")
        search.next.invoke()
        search.next.invoke()
        self.assertEqual(search.counter["text"], f"1 из {total}")
        for term, expected in (("примерпоиска", "ПрИмЕрПоИсКа"), ("[a.b]", "[a.b]")):
            search.query.set(term)
            self.assertEqual(box.get(*box.tag_ranges("current_match")), expected)
            self.assertEqual(search.counter["text"], "1 из 1")
        search.query.set("нет такого параметра")
        self.assertEqual(search.counter["text"], "Не найдено")
        self.assertTrue(search.next.instate(["disabled"]))
        search.query.set("--gpu")
        search.clear.invoke()
        self.assertEqual(search.entry.get(), "")
        self.assertFalse(box.tag_ranges("match"))
        self.assertFalse(box.tag_ranges("current_match"))
        self.assertEqual(box.get("1.0", "end"), original)
        self.assertEqual(box["state"], "disabled")
        search.winfo_toplevel().destroy()

    def test_manual_help_reloads_revision_on_open(self):
        self.app.engine.set(str(self.base / "basalt-v0.8.0"))
        with patch.object(lab, "ROOT", self.base):
            path = self.base / "manual-parameters-0.8.0.txt"
            for revision in ("Версия справки 1.0 · 15.12.2026", "Версия справки 1.1 · 16.12.2026", ""):
                path.write_text("Ручные параметры\n" + revision, encoding="utf-8-sig")
                self.app.show_help()
                dialog = next(w for w in self.root.winfo_children() if isinstance(w, tk.Toplevel)
                              and w.title().startswith("Параметры Basalt "))
                suffix = " · " + revision if revision else ""
                self.assertEqual(dialog.title(), "Параметры Basalt 0.8.0" + suffix)
                dialog.destroy()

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
