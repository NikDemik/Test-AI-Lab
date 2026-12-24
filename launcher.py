"""Интерфейс для одиночных запусков Test AI Lab."""
import ctypes
import json
import os
import platform_tools as native
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

import lab
import compatibility
import manual_args
from decode_ui import Comparison, DecodeTab
from benchmark_results import BenchmarkResults, read_summary
from download_dialog import DownloadDialog
from engine_dialog import EngineDialog
from ui import ACCENT, INK, SOFT, EDGE, FONT, MONO, SIZE, Navigation, Viewport, style_window
import engine_manager as em

VERSION = "1.5"
APP_ID = "TestAILab.Launcher"
ICON = lab.ROOT / "test-ai-lab.ico"

# Keep each system's paths independent if the source tree is shared with WSL.
SUFFIX = ".json" if native.WINDOWS else ".linux.json"
PREFS = lab.ROOT / ("launcher" + SUFFIX)
PROFILES = lab.ROOT / ("model_profiles" + SUFFIX)
ENGINE_SETTINGS = lab.ROOT / ("engine_settings" + SUFFIX)
OUTPUT = lab.ROOT / "manual"
SUITES = {
    "Контекст · все 12 заданий": "all",
    "Поиск факта · NIAH · 4 задания": "NIAH",
    "Связи между фактами · MH · 4 задания": "MH",
    "Выполнение инструкций · IF · 4 задания": "IF",
    "Быстрая проверка запуска": "probe",
}
SIZES = ("8K", "16K", "32K", "64K", "128K", "256K", "512K", "640K", "768K", "896K", "1024K")
DUAL_MODES = ("Split", "Peer", "Tensor")


def ple_available(model):
    family = compatibility.identify(model).family
    return bool(model) and (not family or family in compatibility.PLE_FAMILIES)


def sibling_engines(path):
    try:
        return sorted((str(d) for d in Path(path).parent.glob("basalt-v*")
                       if (d / native.BINARY).is_file()), reverse=True)
    except OSError:
        return []


def context_size(text):
    match = re.fullmatch(r"(\d+)\s*[KК]?", text.strip().upper())
    if not match or not 1 <= int(match[1]) <= 2_097_151:
        raise ValueError("Введите размер в тысячах токенов, например 16K или 256.")
    return int(match[1])


def command(options, output, *, decode=False):
    models = Path(options["models"])
    model = models / options["file"]
    engine = Path(options["engine"])
    if not (engine / native.BINARY).is_file():
        raise ValueError(f"Выберите папку Basalt, в которой есть {native.BINARY}.")
    if not options["models"] or model.suffix.lower() != ".basalt" or not model.is_file():
        raise ValueError("Выберите файл .basalt из списка моделей.")
    gpu = options["gpu"]
    manual = options.get("manual", False)
    if not decode and not manual and gpu not in ([0], [1], [0, 1]):
        raise ValueError("Выберите хотя бы одну видеокарту.")
    suite = SUITES[options["suite"]] if not decode and options["benchmark"] else None
    stage = "decode" if decode else "serve" if not suite else "probe" if suite == "probe" else "test"
    cmd = [str(native.PYTHON), "-B", "-X", "utf8", "-u",
           str(lab.ROOT / "lab.py"), stage, "--models", str(models), "--model", options["file"],
           "--engine", str(engine), "--out", str(output),
           "--ram", str(round(lab.memory()["total_mib"] / 1024))]
    if decode:
        return cmd + ["--decode-settings", json.dumps(options["decode"], separators=(",", ":"))]
    if manual:
        flags = options["flags"]
        parsed = manual_args.parse(flags)
        if parsed.protected and suite:
            raise ValueError("Для тестов нужен локальный сервер без ключа API.")
        cmd.append("--manual-args=" + flags)
    else:
        mode = "gpu" + str(gpu[0]) if len(gpu) == 1 else options["mode"].lower()
        cmd += ["--mode", mode, "--kv", options.get("kv") or compatibility.identify(model).default_kv,
                "--contexts", str(context_size(options["context"])),
                "--vision", "on" if options["vision"] else "off"]
        if ple_available(model):
            cmd += ["--ple-io", options.get("ple_io", "direct")]
        for key in ("kv_resident", "kv_disk"):
            if options.get(key):
                cmd += ["--" + key.replace("_", "-"), options[key]]
    if suite in ("NIAH", "MH", "IF"):
        cmd += ["--cases", *(f"{suite}-{i:02}" for i in range(1, 5))]
    if stage == "test" and not options.get("adapt_prompts", True):
        cmd.append("--no-adapt")
    return cmd


def preferences(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def model_key(folder, filename):
    # The same pack can be selected from its own folder or any parent.
    return os.path.normcase(os.path.abspath(os.path.join(folder, filename)))


def profile_settings(settings):
    profile = {k: v for k, v in settings.items() if k not in ("models", "file")}
    if "--api-key" in profile.get("flags", ""):
        profile.update(flags="", manual=False)
    if "--api-key" in str(profile.get("decode", {})):
        profile.pop("decode")
    return profile


class HelpSearch(ttk.Frame):
    """Search the rendered guide and engine documentation in one window."""
    def __init__(self, dialog, box):
        super().__init__(dialog, padding=(12, 9))
        self.box = box
        self.query = tk.StringVar(self)
        self.matches = []
        self.current = 0
        ttk.Label(self, text="Поиск  (Ctrl+F)").pack(side="left")
        self.entry = ttk.Entry(self, textvariable=self.query, width=20)
        self.entry.pack(side="left", fill="x", expand=True, padx=(10, 4))
        self.counter = ttk.Label(self, width=15, anchor="center")
        self.counter.pack(side="left")
        self.previous = ttk.Button(self, text="Назад", width=6, command=lambda: self.move(-1))
        self.next = ttk.Button(self, text="Далее", width=6, command=lambda: self.move(1))
        self.clear = ttk.Button(self, text="Очистить", width=9, command=self.reset)
        for button in (self.previous, self.next, self.clear):
            button.pack(side="left", padx=(4, 0))
        box.tag_configure("match", background="#ffedac", foreground=INK)
        box.tag_configure("current_match", background=ACCENT, foreground="white")
        box.tag_raise("sel")
        self.query.trace_add("write", self.search)
        self.entry.bind("<Return>", lambda event: self.move(1))
        self.entry.bind("<Shift-Return>", lambda event: self.move(-1))
        dialog.bind("<Escape>", self.reset)
        for widget in (dialog, self.entry, box):
            widget.bind("<Control-KeyPress>", self.shortcut)
        self.search()
        self.entry.focus_set()

    def shortcut(self, event):
        # Windows reports VK_F even when Tk cannot name the key on a Russian layout.
        if event.keysym.lower() == "f" or (sys.platform == "win32" and event.keycode == 0x46):
            return self.focus_search()

    def focus_search(self):
        self.entry.focus_set()
        self.entry.selection_range(0, "end")
        return "break"

    def reset(self, event=None):
        self.query.set("")
        return self.focus_search()

    def search(self, *_):
        text = self.query.get()
        box = self.box
        box.tag_remove("match", "1.0", "end")
        box.tag_remove("current_match", "1.0", "end")
        self.matches = []
        self.current = 0
        if text:
            # Use Tk indices directly, including for flags beginning with "--".
            starts = box.tk.call(box._w, "search", "-all", "-exact", "-nocase", "--", text, "1.0", "end-1c")
            self.matches = [(str(i), f"{i}+{len(text)}c") for i in box.tk.splitlist(starts)]
        for button in (self.previous, self.next):
            button.configure(state="normal" if len(self.matches) > 1 else "disabled")
        self.clear.configure(state="normal" if text else "disabled")
        if self.matches:
            box.tag_add("match", *(i for pair in self.matches for i in pair))
            self.move(0)
        else:
            self.counter.configure(text="Не найдено" if text else "")

    def move(self, step):
        if self.matches:
            self.current = (self.current + step) % len(self.matches)
            start, end = self.matches[self.current]
            self.box.tag_remove("current_match", "1.0", "end")
            self.box.tag_add("current_match", start, end)
            self.box.see(start)
            self.counter.configure(text=f"{self.current + 1} из {len(self.matches)}")
        return "break"


class AdaptationHelp(tk.Label):
    """Keep the explanation available even when the checkbox is disabled."""
    def __init__(self, parent):
        super().__init__(parent, text="ⓘ", font=("Segoe UI Symbol" if native.WINDOWS else FONT, 13), fg=ACCENT,
                         bg="white", cursor="question_arrow", takefocus=True)
        self.tip = None
        for event in ("<Enter>", "<FocusIn>", "<Button-1>"):
            self.bind(event, self.show)
        for event in ("<Leave>", "<FocusOut>", "<Escape>", "<Unmap>"):
            self.bind(event, self.hide)

    def show(self, event):
        if self.tip is not None:
            return
        self.tip = tip = tk.Toplevel(self)
        tip.withdraw()
        tip.overrideredirect(True)
        tip.attributes("-topmost", True)
        scale = self.winfo_fpixels("1i") / 96
        tk.Label(tip, text="Для тестов контекста\n\n"
                 "Включено — если промпт не помещается или файла нет, программа подгоняет "
                 "количество нейтрального текста. Задание и факты сохраняются.\n\n"
                 "Выключено — используется исходный TXT выбранного размера. "
                 "Если файла нет или запрос не помещается, возможна ошибка.",
                 bg=INK, fg="white", justify="left", wraplength=round(330 * scale),
                 padx=14, pady=10, font=(FONT, SIZE)).pack()
        tip.update_idletasks()
        x = self.winfo_rootx() + self.winfo_width() - tip.winfo_reqwidth()
        y = self.winfo_rooty() + self.winfo_height() + 5
        if y + tip.winfo_reqheight() > self.winfo_screenheight():
            y = self.winfo_rooty() - tip.winfo_reqheight() - 5
        tip.geometry(f"+{x}+{y}")
        tip.deiconify()

    def hide(self, event):
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


class Launcher:
    def __init__(self, root):
        self.root = root
        self.proc = None
        self.running_decode = False
        self.folder = OUTPUT
        self.pending = queue.Queue()
        self.stopping = self.closing = False
        self.result = None
        self.scan_timer = None
        self.model_paths = {}
        self.inputs = []
        prefs = preferences(PREFS)
        self.profiles = preferences(PROFILES)
        self.drafts = {}
        self.current_key = None
        self.restoring = False
        if prefs.get("file") and prefs.get("models") and "gpu" in prefs:
            # Old versions shared a single editor. Hidden flags may belong to another model.
            legacy = profile_settings(prefs)
            if not legacy.get("manual"):
                legacy["flags"] = ""
            self.profiles.setdefault(model_key(prefs["models"], prefs["file"]), legacy)
        self.engine_settings = preferences(ENGINE_SETTINGS)
        self.models = tk.StringVar(value=prefs.get("models", str(lab.ROOT / "models")))
        self.engine = tk.StringVar(value=self.engine_settings.get("active", prefs.get("engine", "")))
        self.model = tk.StringVar()
        self.preferred = prefs.get("file", lab.DEFAULT_MODEL + ".basalt")
        self.dual = "Split"
        self.mode = tk.StringVar(value=self.dual)
        self.kv = tk.StringVar(value="int8")
        self.kv_resident = tk.StringVar()
        self.kv_disk = tk.StringVar()
        self.ple_io = tk.StringVar(value="direct")
        self.context = tk.StringVar(value="8K")
        self.vision = tk.BooleanVar()
        self.benchmark = tk.BooleanVar()
        self.task = tk.StringVar()
        self.adapt_prompts = tk.BooleanVar(value=True)
        self.suite = tk.StringVar(value=next(iter(SUITES)))
        self.manual = tk.BooleanVar()
        self.server_url = ""
        self.gpu = []
        self.status = tk.StringVar(value="Выберите модель")
        self.summary = tk.StringVar()
        self.setup_window()
        self.build()
        self.models.trace_add("write", self.schedule_scan)
        self.context.trace_add("write", self.sync)
        self.kv_resident.trace_add("write", self.sync)
        self.kv_disk.trace_add("write", self.sync)
        self.ple_io.trace_add("write", self.sync)
        self.engine.trace_add("write", self.sync)
        self.scan()
        self.sync()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def setup_window(self):
        r = self.root
        r.title(f"Test AI Lab {VERSION}")
        if native.WINDOWS and ICON.is_file():
            r.iconbitmap(default=str(ICON))
            r.iconbitmap(str(ICON))
        style_window(r)

    def field(self, widget, state="normal"):
        self.inputs.append((widget, state))
        widget.configure(state=state)
        return widget

    def build(self):
        r = self.root
        self.nav = Navigation(self, VERSION, round(lab.memory()["total_mib"] / 1024))
        self.nav.pack(side="left", fill="y")
        workspace = ttk.Frame(r, style="Page.TFrame")
        workspace.pack(fill="both", expand=True)
        self.footer = ttk.Frame(workspace, padding=(20, 10))
        self.footer.pack(side="bottom", fill="x")
        rail = ttk.Frame(workspace, height=4)
        rail.pack(side="bottom", fill="x")
        self.progress = ttk.Progressbar(rail, style="Run.Horizontal.TProgressbar")
        self.progress.place(relwidth=1, relheight=1)
        self.viewport = Viewport(workspace)
        self.viewport.pack(fill="both", expand=True)
        body = self.viewport.page
        header = ttk.Frame(body, style="Page.TFrame")
        header.pack(fill="x", pady=(0, 12))
        self.heading = ttk.Label(header, style="Title.TLabel")
        self.heading.pack(side="left")
        self.state_label = ttk.Label(header, textvariable=self.status, style="Caption.TLabel")
        self.state_label.pack(side="right")
        self.source = ttk.Frame(body, padding=(16, 12))
        self.source.pack(fill="x", pady=(0, 12))
        selector = ttk.Frame(self.source)
        selector.pack(fill="x")
        ttk.Label(selector, text="Модель", style="Bold.TLabel").pack(side="left", padx=(0, 12))
        self.files = self.field(ttk.Combobox(selector, textvariable=self.model, width=20), "readonly")
        self.files.bind("<<ComboboxSelected>>", self.select_model)
        self.files.pack(side="left", fill="x", expand=True)
        self.field(ttk.Button(selector, text="Открыть файл…", command=self.pick_model)).pack(side="left", padx=(8, 0))
        self.field(ttk.Button(selector, text="Обновить", command=self.scan)).pack(side="left", padx=(8, 0))
        location = ttk.Frame(self.source)
        location.pack(fill="x", pady=(8, 0))
        self.location_text = ttk.Label(location, style="Hint.TLabel", width=1)
        self.location_text.pack(side="left", expand=True, fill="x")
        self.paths_button = ttk.Button(location, text="Папки и движок  +", command=self.toggle_paths)
        self.paths_button.pack(side="right")
        paths = self.paths = ttk.Frame(self.source)
        paths.columnconfigure(1, weight=1)
        for i, (name, var) in enumerate((("Папка моделей", self.models), ("Движок Basalt", self.engine))):
            ttk.Label(paths, text=name).grid(row=i, column=0, sticky="w", padx=(0, 16))
            if var is self.engine:
                self.engine_box = ttk.Combobox(paths, textvariable=var,
                    postcommand=lambda: self.engine_box.configure(values=self.engine_paths()))
                entry = self.engine_box
            else:
                entry = ttk.Entry(paths, textvariable=var)
            self.field(entry).grid(row=i, column=1, sticky="ew", pady=4)
            self.field(ttk.Button(paths, text="Обзор…", command=lambda v=var: self.browse(v))).grid(
                row=i, column=2, padx=(8, 0), sticky="ew")
        self.tabs = ttk.Notebook(body, style="Workspace.TNotebook")
        self.tabs.pack(fill="both", expand=True)
        body = ttk.Frame(self.tabs, padding=(16, 12))
        self.tabs.add(body, text="Запуск")
        cards = ttk.Frame(body)
        ttk.Label(cards, text="Параметры запуска", style="Bold.TLabel").pack(side="left", padx=(0, 22))
        cards.pack(fill="x")
        self.manual_check = self.field(ttk.Checkbutton(cards, text="Указать параметры вручную",
                                                      variable=self.manual, command=self.switch_editor))
        self.manual_check.pack(side="left")
        self.preset = self.field(ttk.Button(cards, text="Из формы", command=self.fill_flags))
        self.help_button = self.field(ttk.Button(cards, text="Справка", command=self.show_help))

        choices = self.choices = ttk.Frame(body)
        choices.pack(fill="x", pady=(3, 10))
        try:
            available = lab.gpu_list()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            available = []
            self.gpu_error = str(exc)
            ttk.Label(choices, text="Не удалось опросить GPU. Проверьте драйвер в «Управление Basalt…».", foreground="#ac393e").pack(side="left")
        self.cards = available
        for i, card in enumerate(available[:2]):
            enabled = tk.BooleanVar(value=i == 0)
            self.gpu.append(enabled)
            label = f"GPU {i}   {card['name'].removeprefix('NVIDIA ')}   ·   {float(card['memory.total'])/1024:.0f} ГБ"
            self.field(ttk.Checkbutton(choices, text=label, variable=enabled, command=self.sync)).pack(
                side="left", expand=True, fill="x")
        settings = self.settings = ttk.Frame(body)
        settings.pack(fill="x")
        self.mode_box = self.field(ttk.Combobox(settings, textvariable=self.mode, values=DUAL_MODES,
                                               width=12), "readonly")
        self.mode_box.bind("<<ComboboxSelected>>", self.sync)
        self.size_box = self.field(ttk.Combobox(settings, textvariable=self.context, values=SIZES, width=7))
        self.kv_box = self.field(ttk.Combobox(settings, textvariable=self.kv, values=lab.KV_FORMATS,
                                               width=7), "readonly")
        self.kv_box.bind("<<ComboboxSelected>>", self.sync)
        self.ple_box = self.field(ttk.Combobox(settings, textvariable=self.ple_io, values=manual_args.PLE_MODES,
                                                width=6), "readonly")
        for column, (name, box) in enumerate((("Режим GPU", self.mode_box), ("Контекст", self.size_box),
                                                ("KV-кэш", self.kv_box), ("PLE-IO", self.ple_box))):
            ttk.Label(settings, text=name, style="Hint.TLabel").grid(row=0, column=column, sticky="w", pady=(0, 4))
            box.grid(row=1, column=column, padx=(0, 14), sticky="ew")
            settings.columnconfigure(column, weight=1)
        self.vision_box = self.field(ttk.Checkbutton(settings, text="Зрение", variable=self.vision,
                                                     command=self.sync))
        self.vision_box.grid(row=1, column=4)
        cache = self.cache_row = ttk.Frame(settings)
        cache.grid(row=2, column=0, columnspan=5, sticky="ew", pady=(12, 0))
        ttk.Label(cache, text="KV в VRAM, ячеек").pack(side="left")
        self.field(ttk.Entry(cache, textvariable=self.kv_resident, width=9)).pack(side="left", padx=(6, 16))
        ttk.Label(cache, text="Папка KV на диске (INT8)").pack(side="left")
        self.field(ttk.Entry(cache, textvariable=self.kv_disk, width=16)).pack(
            side="left", padx=6, fill="x", expand=True)
        self.field(ttk.Button(cache, text="Обзор…", command=lambda: self.browse(self.kv_disk))).pack(side="left")
        self.editor = ttk.Frame(body)
        self.flags = self.field(tk.Text(self.editor, height=4, wrap="word", undo=True,
                                        font=(MONO, SIZE), bg="#f5f9fa", fg=INK, relief="flat",
                                        highlightthickness=1, highlightbackground=EDGE,
                                        highlightcolor=ACCENT, padx=8, pady=5))
        bar = ttk.Scrollbar(self.editor, command=self.flags.yview)
        bar.pack(side="right", fill="y")
        self.flags.configure(yscrollcommand=bar.set)
        self.flags.pack(side="left", fill="both", expand=True)
        self.flags.bind("<<Modified>>", self.on_edit)
        self.flags.edit_modified(False)
        tests = self.tests = ttk.Frame(body)
        tests.pack(fill="x", pady=(18, 12))
        tasks = ttk.Frame(tests)
        tasks.pack(fill="x")
        ttk.Label(tasks, text="Сценарий", style="Bold.TLabel").pack(side="left", padx=(0, 16))
        self.task_buttons = {}
        for key, label in (("serve", "Локальный сервер"), ("probe", "Быстрая проверка"),
                           ("bench", "Тест контекста")):
            button = self.field(ttk.Radiobutton(tasks, text=label, value=key, variable=self.task,
                                                command=self.select_task, style="Task.Toolbutton"))
            button.pack(side="left", padx=(0, 3), expand=True, fill="x")
            self.task_buttons[key] = button
        tests = self.test_options = ttk.Frame(tests)
        self.adapt_help = AdaptationHelp(tests)
        self.adapt_help.pack(side="right", padx=(3, 0))
        self.adapt_box = self.field(ttk.Checkbutton(tests, text="Адаптация", variable=self.adapt_prompts))
        self.adapt_box.pack(side="right", padx=(12, 0))
        self.suites = self.field(ttk.Combobox(tests, textvariable=self.suite,
                                 values=[k for k, v in SUITES.items() if v != "probe"], width=12), "readonly")
        self.probe_text = ttk.Label(tests, text="Короткий запрос и проверка изображения при включённом зрении.",
                                    style="Hint.TLabel")
        self.suites.bind("<<ComboboxSelected>>", self.sync)
        self.bench_help = self.field(ttk.Button(tests, text="Как установить…", command=self.show_benchmark_help))
        self.bench_link = self.field(ttk.Button(tests, text="GitHub ↗", command=lambda: webbrowser.open(lab.BENCH_URL)))
        ttk.Separator(body).pack(fill="x", pady=(0, 10))
        ttk.Label(body, textvariable=self.summary, wraplength=round(650 * body.winfo_fpixels("1i") / 96)).pack(anchor="w")
        self.compat_label = ttk.Label(body, style="Hint.TLabel", wraplength=round(664 * body.winfo_fpixels("1i") / 96))
        self.compat_label.pack(anchor="w", pady=(1, 8))

        self.decode = DecodeTab(self.tabs, self)
        self.compare = Comparison(self.tabs, OUTPUT)
        self.tabs.add(self.decode, text="Decode Benchmark")
        self.tabs.add(self.compare, text="Сравнение")
        self.tabs.bind("<<NotebookTabChanged>>", self.change_page)
        self.change_page()
        footer = self.footer
        self.log_button = ttk.Button(footer, text="Журнал  +", command=self.toggle_log)
        self.log_button.pack(side="left")
        self.browser = ttk.Button(footer, text="Открыть Basalt", state="disabled",
                                  command=lambda: webbrowser.open(self.server_url))
        self.browser.pack(side="left", padx=8)
        self.save_button = self.field(ttk.Button(footer, text="Сохранить профиль", command=self.save_profile))
        self.save_button.pack(side="left")
        self.action = ttk.Button(footer, style="Run.TButton", command=self.toggle)
        self.action.pack(side="right")
        panel = self.panel = tk.Frame(workspace, bg="#14262e", padx=12, pady=9)
        self.log = tk.Text(panel, height=5, width=1, wrap="word", font=(MONO, SIZE), bg="#14262e",
                           fg="#d0e6e2", relief="flat", highlightthickness=0, state="disabled")
        scroll = ttk.Scrollbar(panel, command=self.log.yview)
        scroll.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(fill="both", expand=True)
        if hasattr(self, "gpu_error"):
            self.write("nvidia-smi · " + self.gpu_error)
        r.bind("<Control-o>", lambda _: self.pick_model() if not self.proc else None)
        r.bind("<Control-s>", lambda _: self.save_button.invoke())
        r.bind("<F5>", lambda _: self.scan() if not self.proc else None)
        r.bind("<Control-l>", lambda _: self.toggle_log())


    def change_page(self, *_):
        index = self.tabs.index("current")
        self.nav.select(index)
        self.heading.configure(text=("Запуск модели", "Скорость генерации", "Сравнение серий")[index])
        if index == 2:
            self.source.pack_forget()
        else:
            self.source.pack(fill="x", pady=(0, 12), before=self.tabs)
        self.viewport.yview_moveto(0)
        if hasattr(self, "action"):
            self.sync()

    def toggle_paths(self):
        if self.paths.winfo_manager():
            self.paths.pack_forget()
            self.paths_button.configure(text="Папки и движок  +")
        else:
            self.paths.pack(fill="x", pady=(8, 0))
            self.paths_button.configure(text="Папки и движок  −")

    def toggle_log(self):
        if self.panel.winfo_manager():
            self.panel.pack_forget()
            self.log_button.configure(text="Журнал  +")
        else:
            self.panel.pack(side="bottom", fill="x", before=self.viewport)
            self.log_button.configure(text="Журнал  −")
            self.log.see("end")

    def pick_model(self):
        path = filedialog.askopenfilename(parent=self.root, title="Открыть модель",
                                         filetypes=[("Basalt", "*.basalt")])
        if not path:
            return
        file = Path(path)
        base = Path(self.models.get())
        self.models.set(str(base if self.models.get() and file.is_relative_to(base) else file.parent))
        self.scan()
        for label, name in self.model_paths.items():
            if Path(self.models.get()) / name == file:
                self.model.set(label)
                self.select_model()
                break

    def write(self, text, clear=False):
        self.log.configure(state="normal")
        if clear:
            self.log.delete("1.0", "end")
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def browse(self, var):
        path = filedialog.askdirectory(parent=self.root, initialdir=var.get(), mustexist=True)
        if path:
            var.set(str(Path(path)))

    def engine_paths(self):
        folders = [lab.ROOT / "engines", *map(Path, self.engine_settings.get("folders", []))]
        candidates = set(sibling_engines(self.engine.get())) if self.engine.get() else set()
        for folder in folders:
            candidates.update(sibling_engines(folder / "basalt"))
        for path in [self.engine.get(), self.engine_settings.get("active")]:
            if path and (Path(path) / native.BINARY).is_file():
                candidates.add(path)
        return sorted(candidates, key=lambda p: (em.version_key(compatibility.folder_version(p)), p), reverse=True)

    def remember_parent(self, path, active=None):
        folders = list(dict.fromkeys([str(path), *self.engine_settings.get("folders", [])]))
        settings = dict(self.engine_settings, parent=str(path), folders=folders)
        if active:
            settings["active"] = str(active)
        lab.save(ENGINE_SETTINGS, settings)
        self.engine_settings = settings

    def activate_engine(self, path):
        self.remember_parent(path.parent, path)
        self.engine.set(str(path))
        self.write(f"Выбран движок · {path}. Для закрепления нажмите «Сохранить профиль».")

    def manage_engine(self, wizard=False):
        if self.proc or getattr(self, "dialog", None):
            return
        self.dialog = EngineDialog(self, wizard)
        self.root.wait_window(self.dialog.window)
        self.dialog = None
        self.sync()

    def download(self):
        self.dialog = DownloadDialog(self.root, self.models.get(), self.use_download)
        self.root.wait_window(self.dialog.window)
        self.dialog = None

    def use_download(self, folder, path, existing):
        self.models.set(str(folder))
        self.scan()
        relative = str(path.relative_to(folder))
        for label, name in self.model_paths.items():
            if name == relative:
                self.model.set(label)
                self.select_model()
                self.status.set("Модель найдена" if existing else "Модель скачана")
                self.write(f"{self.status.get()} · SHA-256 совпадает · {path}")
                return
        self.write(f"Обновите список моделей. Файл проверен · {path}")

    def schedule_scan(self, *_):
        if self.scan_timer:
            self.root.after_cancel(self.scan_timer)
        self.scan_timer = self.root.after(500, self.scan)
        self.action.configure(state="disabled")
        self.save_button.configure(state="disabled")

    def scan(self):
        if self.scan_timer:
            self.root.after_cancel(self.scan_timer)
            self.scan_timer = None
        base = Path(self.models.get())
        previous = self.model_paths.get(self.model.get(), self.preferred)
        self.model_paths = {}
        try:
            files = lab.find_models(base) if self.models.get() and base.is_dir() else []
            for f in files:
                label = f"{f.name}    ·    {f.stat().st_size/1024**3:.1f} ГиБ"
                if label in self.model_paths:
                    label = str(f.relative_to(base))
                self.model_paths[label] = str(f.relative_to(base))
        except OSError as exc:
            self.write(str(exc))
        self.files.configure(values=list(self.model_paths))
        selected = next((name for name, path in self.model_paths.items()
                         if model_key(base, path) == self.current_key), None)
        if not selected:
            selected = next((name for name, path in self.model_paths.items() if path == previous), None)
        if not selected:
            selected = next((name for name, path in self.model_paths.items()
                             if Path(path).name == Path(previous).name), None)
        self.model.set(selected or next(iter(self.model_paths), "Файлы .basalt не найдены"))
        self.write(f"Моделей в папке и подпапках · {len(self.model_paths)}")
        self.select_model()

    def select_model(self, *_):
        filename = self.model_paths.get(self.model.get())
        key = model_key(self.models.get(), filename) if filename else None
        if key == self.current_key:
            self.sync()
            return
        if self.current_key:
            self.drafts[self.current_key] = profile_settings(self.options())
        self.current_key = key
        profile = self.drafts.get(key, self.profiles.get(key, {}))
        self.restoring = True
        try:
            self.engine.set(profile.get("engine", self.engine.get()))
            for i, var in enumerate(self.gpu):
                var.set(i in profile.get("gpu", [0]))
            model = compatibility.identify(Path(self.models.get()) / (filename or ""))
            self.dual = profile.get("mode", "Peer" if model.family == compatibility.MISTRAL else "Split")
            self.mode.set(self.dual)
            self.context.set(profile.get("context", "8K"))
            version = compatibility.folder_version(self.engine.get())
            defaults = compatibility.check(model, version, sum(v.get() for v in self.gpu), self.dual.lower())
            self.kv.set(profile.get("kv", defaults.formats[0]))
            self.kv_resident.set(profile.get("kv_resident", ""))
            self.kv_disk.set(profile.get("kv_disk", ""))
            self.decode.restore(profile.get("decode"), defaults.formats[0])
            ple = profile.get("ple_io")
            self.ple_io.set(ple if ple in manual_args.PLE_MODES else "direct")
            self.vision.set(profile.get("vision", False))
            self.benchmark.set(profile.get("benchmark", False))
            self.adapt_prompts.set(profile.get("adapt_prompts", True))
            suite = profile.get("suite")
            self.suite.set(suite if suite in SUITES else next(iter(SUITES)))
            self.manual.set(profile.get("manual", False))
            self.flags.delete("1.0", "end")
            self.flags.insert("1.0", profile.get("flags", ""))
            self.switch_editor()
            self.flags.edit_reset()
        finally:
            self.restoring = False
        self.status.set("Профиль загружен" if key in self.profiles else "Новый профиль" if key else "Выберите модель")
        self.sync()

    def save_profile(self):
        if not self.current_key or self.scan_timer:
            return
        settings = self.options()
        if "--api-key" in settings["flags"]:
            self.write("Строка с ключом API не сохранена в профиле.")
        try:
            profiles = {**self.profiles, self.current_key: profile_settings(settings)}
            lab.save(PROFILES, profiles)
            self.profiles = profiles
            lab.save(PREFS, {k: settings[k] for k in ("models", "engine", "file")})
        except OSError as exc:
            self.write(f"Не удалось сохранить настройки · {exc}")
            return
        self.status.set("Профиль сохранён")

    def on_edit(self, *_):
        if self.flags.edit_modified():
            self.flags.edit_modified(False)
            self.sync()

    def fill_flags(self):
        gpu = [str(i) for i, var in enumerate(self.gpu) if var.get()] or ["0"]
        selected = self.dual.lower() if len(gpu) == 2 else None
        mode = " --gpu-mode " + selected if selected else ""
        model = Path(self.models.get()) / self.model_paths.get(self.model.get(), "")
        ple = f" --ple-io {self.ple_io.get()}" if ple_available(model) else ""
        vision = lab.vision_target(model, ",".join(gpu), self.vision.get())
        try:
            window = context_size(self.context.get()) * 1024
        except ValueError:
            window = 8192
        defaults = lab.launch_defaults(compatibility.identify(model), compatibility.folder_version(self.engine.get()),
                                       selected)
        defaults[1].update(self.form_cache(selected))
        lines = [" ".join(f'"{arg}"' if re.search(r"\s|'", arg) else arg for arg in lab.engine_args(group))
                 for group in defaults]
        text = (f"--gpu {','.join(gpu)}{mode} --max-context {window} --kv {self.kv.get()}{ple} --vision {vision}\n"
                + "\n".join(lines))
        self.flags.delete("1.0", "end")
        self.flags.insert("1.0", text)
        self.flags.focus_set()

    def select_task(self):
        task = self.task.get()
        self.benchmark.set(task != "serve")
        if task == "probe":
            self.suite.set("Быстрая проверка запуска")
        elif task == "bench" and SUITES[self.suite.get()] == "probe":
            self.suite.set(next(iter(SUITES)))
        self.sync()

    def switch_editor(self):
        if self.manual.get():
            self.choices.pack_forget()
            self.settings.pack_forget()
            self.editor.pack(fill="x", before=self.tests, pady=(4, 0))
            self.preset.pack(side="left", padx=(12, 6))
            self.help_button.pack(side="left")
            if not self.flags.get("1.0", "end").strip():
                self.fill_flags()
        else:
            self.editor.pack_forget()
            self.preset.pack_forget()
            self.help_button.pack_forget()
            self.choices.pack(fill="x", before=self.tests, pady=(3, 10))
            self.settings.pack(fill="x", before=self.tests)
        self.sync()

    def show_help(self):
        from tkinter.scrolledtext import ScrolledText
        dialog = tk.Toplevel(self.root)
        engine = Path(self.engine.get())
        version = compatibility.folder_version(engine)
        title = "Параметры Basalt" + (f" {version}" if version != "unknown" else "")
        guide = ""
        if version != "unknown":
            path = lab.ROOT / f"manual-parameters-{version}.txt"
            if path.is_file():
                guide = path.read_text(encoding="utf-8-sig")
                revision = next((line for line in guide.splitlines() if line.startswith("Версия справки ")), "")
                if revision:
                    title += " · " + revision
        dialog.title(title)
        box = ScrolledText(dialog, width=92, height=32, wrap="word", font=(MONO, SIZE), padx=12, pady=12)
        box.pack(expand=True, fill="both")
        box.insert("end", "Введите параметры после basalt serve. Модель и конфигурацию подставляет окно.\n"
                   "Кнопка «Из формы» заменяет текст текущими настройками обычного режима.\n"
                   "Профиль сохраняется для выбранного файла модели. Для зрения Inkling используйте --vision dynamic.\n"
                   "--max-context 32768 задаёт окно в токенах. --max-tokens 512 ограничивает ответ в тестах.\n"
                   "--ple-io direct читает таблицу PLE с SSD, --ple-io ram загружает её целиком в ОЗУ.\n"
                   "Для обычного сервера лимит ответа задаётся клиентом.\n\n"
                   "Пример для Qwen4 NVFP4 на двух картах\n--gpu 0,1 --gpu-mode peer --kv int8 --max-context 32768 --vision 1\n\n")
        if guide:
            box.insert("end", guide + "\n\n")
        directory = engine / "docs/configuration"
        for name in ("index.md", "gpus.md", "placement.md", "sampling.md", "diagnostics.md"):
            path = directory / name
            if path.is_file():
                box.insert("end", path.read_text(encoding="utf-8", errors="replace") + "\n")
        box.configure(state="disabled")
        search = HelpSearch(dialog, box)
        search.pack(fill="x", before=box.frame)
        dialog.update_idletasks()
        dialog.minsize(search.winfo_reqwidth(), 240)

    def show_benchmark_help(self):
        messagebox.showinfo("LLM Context Benchmark RU", lab.benchmark_help() +
                            "\n\nПосле установки нажмите «Обновить» в строке модели.", parent=self.root)
        self.sync()

    def is_decode(self):
        return self.tabs.select() == str(self.decode)

    def form_cache(self, mode):
        return lab.cache_settings(mode, self.kv_resident.get().strip() or None, self.kv_disk.get().strip() or None)

    def sync(self, *_):
        if self.proc or self.restoring:
            return
        count = sum(x.get() for x in self.gpu)
        if self.mode.get() in DUAL_MODES:
            self.dual = self.mode.get()
        self.mode.set(self.dual if count == 2 else "Одна карта" if count else "—")
        filename = self.model_paths.get(self.model.get(), "")
        model_path = Path(self.models.get()) / filename if filename else ""
        model = compatibility.identify(model_path)
        version = compatibility.folder_version(self.engine.get())
        engine_ok = bool(self.engine.get()) and (Path(self.engine.get()) / native.BINARY).is_file()
        engine_name = f"Basalt {version}" if engine_ok else "Движок не выбран"
        if engine_ok and version == "unknown":
            engine_name = Path(self.engine.get()).name
        self.location_text.configure(text=f"{engine_name}     /     Моделей в папке: {len(self.model_paths)}     /     {self.models.get()}")
        tensor = version == "0.11.0" and model.family in (compatibility.Q4, compatibility.MISTRAL)
        self.mode_box.configure(state="readonly" if count == 2 else "disabled",
                                values=DUAL_MODES if tensor else DUAL_MODES[:2])
        cache = self.form_cache(self.mode.get().lower())
        if cache or (version == "0.11.0" and model.family in (compatibility.Q4, compatibility.FN)):
            self.cache_row.grid()
        else:
            self.cache_row.grid_remove()
        has_ple = ple_available(model_path)
        self.ple_box.configure(state="readonly" if has_ple else "disabled")
        peer = count == 2 and self.mode.get() == "Peer"
        testing = self.benchmark.get()
        probe = testing and SUITES[self.suite.get()] == "probe"
        self.task.set("probe" if probe else "bench" if testing else "serve")
        if testing:
            if probe:
                self.suites.pack_forget()
                self.probe_text.pack(side="left", fill="x", expand=True)
            else:
                self.probe_text.pack_forget()
                self.suites.pack(side="left", fill="x", expand=True)
            self.test_options.pack(fill="x", pady=(8, 0))
        else:
            self.test_options.pack_forget()
        self.suites.configure(state="readonly" if testing and not probe else "disabled")
        good = bool(self.model_paths and count and not self.scan_timer)
        try:
            window = context_size(self.context.get()) * 1024
            selected = [card for card, enabled in zip(self.cards, self.gpu) if enabled.get()]
            target = lab.vision_target(model_path, ",".join(c["index"] for c in selected), self.vision.get())
            self.vision_box.configure(state="disabled" if model.text_only and not self.vision.get() else "normal")
            check = compatibility.check(model, version, count, self.mode.get().lower(), self.kv.get(), window,
                                        lab.engine_args(cache), vision=target, cards=selected)
            self.kv_box.configure(values=check.formats)
            tokens = f"{window:,}".replace(",", " ")
            hint = "После теста сервер остановится" if testing else "Локальный сервер  ·  http://127.0.0.1:8080"
            if has_ple:
                hint += "   ·   " + ("PLE целиком в ОЗУ" if self.ple_io.get() == "ram" else "PLE с SSD")
            if model.text_only:
                hint += "   ·   Только текст"
            elif target == "dynamic":
                hint += "   ·   Зрение: dynamic"
            if "no-prompt-split" in cache:
                hint += "   ·   --no-prompt-split"
            self.summary.set(f"{tokens} токенов     /     {hint}" if count else "Выберите видеокарту.")
        except ValueError as exc:
            self.summary.set(str(exc))
            good = False
        if self.manual.get():
            peer = False
            good = bool(self.model_paths and not self.scan_timer)
            try:
                opts = manual_args.parse(self.flags.get("1.0", "end-1c"))
                devices = manual_args.devices(opts, self.cards)
                check = compatibility.check(model, version, len(devices.split(",")), opts.gpu_mode,
                                            opts.kv, opts.max_context, opts.extra, vision=opts.vision, ple_io=opts.ple_io,
                                            cards=[self.cards[int(i)] for i in devices.split(",")])
                if opts.vision not in ("off", "dynamic") and model.family == compatibility.INK:
                    raise ValueError("Для Inkling укажите --vision dynamic или --vision off.")
                peer = opts.gpu_mode == "peer" and devices.count(",") == 1
                details = f"GPU {opts.gpu}   ·   {opts.max_context} токенов"
                if testing:
                    limit = opts.max_tokens
                    if limit is None:
                        limit = 128 if SUITES[self.suite.get()] == "probe" else 4096
                    details += f"   ·   max_tokens {limit}"
                elif opts.max_tokens is not None:
                    details += "   ·   --max-tokens только для тестов. Лимит сервера задаёт клиент."
                else:
                    details += f"   ·   порт {opts.port if opts.port is not None else 8080}"
                self.summary.set(details)
            except ValueError as exc:
                self.summary.set(str(exc)[:92])
                good = False
        if good:
            description = " · ".join(x for x in (model.family, model.quant, f"Basalt {version}") if x)
            self.compat_label.configure(text=check.error or check.warning or description + " · Правила KV-кэша по документации",
                                        foreground="#ac393e" if check.error else "#955408" if check.warning else SOFT)
            good = not check.error
        else:
            self.compat_label.configure(text="")
        if peer and good and version == "0.7.3":
            self.summary.set(self.summary.get() + "   ·   Peer-exclusive")
        needs_pack = testing and SUITES[self.suite.get()] != "probe"
        self.adapt_box.configure(state="normal" if needs_pack else "disabled")
        missing = needs_pack and not lab.benchmark_ready()
        if missing:
            self.summary.set("Для этого теста установите LLM Context Benchmark RU.")
            good = False
        for button, visible in ((self.bench_help, missing), (self.bench_link, needs_pack and lab.BENCH_URL)):
            if visible:
                button.pack(side="left", padx=(8, 0))
            else:
                button.pack_forget()
        action = "Запустить тест" if testing else "Запустить модель"
        if self.is_decode():
            good = self.decode.refresh() and not self.scan_timer
            action = "Запустить серию"
        if not engine_ok:
            action = "Выбрать движок…"
            if not filename or not self.engine.get() or not self.cards:
                good = True
                self.summary.set("Сначала установите Basalt или выберите папку готовой сборки.")
        elif not filename:
            action, good = "Открыть модель…", True
            self.summary.set("Выберите файл .basalt или скачайте модель из библиотеки.")
        if self.tabs.select() == str(self.compare):
            action, good = "К настройкам Decode", True
        self.action.configure(text=action,
                              style="Run.TButton", state="normal" if good else "disabled")
        self.save_button.configure(state="normal" if self.current_key and not self.scan_timer else "disabled")
        self.output.configure(state="normal" if self.folder.is_dir() else "disabled")

    def options(self):
        return dict(models=self.models.get(), engine=self.engine.get(), file=self.model_paths.get(self.model.get(), ""),
                    gpu=[i for i, v in enumerate(self.gpu) if v.get()],
                    mode=self.mode.get() if self.mode.get() in DUAL_MODES else self.dual,
                    kv_resident=self.kv_resident.get().strip(), kv_disk=self.kv_disk.get().strip(),
                    context=self.context.get(), kv=self.kv.get(), ple_io=self.ple_io.get(), vision=self.vision.get(),
                    benchmark=self.benchmark.get(), suite=self.suite.get(), adapt_prompts=self.adapt_prompts.get(),
                    manual=self.manual.get(), flags=self.flags.get("1.0", "end-1c").strip(),
                    decode=self.decode.settings())

    def open_folder(self):
        try:
            native.open_folder(self.folder)
        except OSError as exc:
            messagebox.showerror("Результаты", str(exc), parent=self.root)

    def toggle(self):
        if self.proc:
            self.stop()
            return
        if self.tabs.select() == str(self.compare):
            self.tabs.select(self.decode)
            return
        if not (Path(self.engine.get()) / native.BINARY).is_file():
            self.manage_engine(True)
            return
        if not self.current_key:
            self.pick_model()
            return
        settings = self.options()
        try:
            if self.is_decode() and not self.decode.refresh():
                return
            cmd = command(settings, OUTPUT, decode=self.is_decode())
            self.proc = subprocess.Popen(cmd, cwd=lab.ROOT, env=dict(os.environ, TEST_AI_LAB_GUI="1"),
                                         creationflags=native.NO_WINDOW,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        except (ValueError, OSError) as exc:
            if not self.panel.winfo_manager():
                self.toggle_log()
            self.write(f"Ошибка запуска · {exc}")
            self.status.set("Проверьте параметры")
            return
        self.running_decode = self.is_decode()
        if not self.panel.winfo_manager():
            self.toggle_log()
        self.write("Запуск Basalt…", clear=True)
        self.save_profile()
        self.folder = OUTPUT
        self.result = None
        self.stopping = False
        self.status.set("Загрузка модели…")
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)
        for widget, _ in self.inputs:
            widget.configure(state="disabled")
        self.action.configure(text="Остановить", style="Stop.TButton")
        self.output.configure(state="disabled")
        threading.Thread(target=self.read_log, args=(self.proc,), daemon=True).start()

    def read_log(self, proc):
        with proc.stdout:
            for line in proc.stdout:
                self.pending.put(line)
        self.pending.put(proc.wait())

    def poll(self):
        while not self.pending.empty():
            item = self.pending.get_nowait()
            if isinstance(item, int):
                self.finished(item)
                if self.closing:
                    self.root.destroy()
                    return
            elif item.startswith("@lab "):
                self.event(json.loads(item[5:]))
            else:
                self.write(item)
        self.root.after(100, self.poll)

    def event(self, data):
        if self.stopping:
            return
        if data["event"] == "decode_start":
            self.folder = Path(data["folder"])
            self.output.configure(state="normal")
            self.progress.stop()
            self.progress.configure(mode="determinate", value=0)
        elif data["event"] in ("decode_row", "decode_progress"):
            self.progress.configure(value=100 * data["done"] / data["total"])
            self.status.set(f"Decode  {data['done']} / {data['total']}")
            if "row" in data:
                self.compare.add(data["row"])
        elif data["event"] == "starting":
            self.status.set("Загрузка модели…")
            self.folder = Path(data["folder"])
            self.output.configure(state="normal")
        elif data["event"] == "ready":
            self.server_url = data["url"]
            self.progress.stop()
            self.progress.configure(mode="determinate", value=100)
            self.browser.configure(state="normal")
            self.status.set("Сервер работает")
        elif data["event"] == "testing":
            self.status.set("Выполняется тест…")
        elif data["event"] == "result":
            self.result = data

    def finished(self, code):
        self.proc = None
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self.browser.configure(state="disabled")
        if self.stopping:
            text = "Остановлено"
        elif self.running_decode:
            text = "Серия завершена" if not code else "Есть ошибки или неполные замеры"
        elif self.result and self.result.get("context_errors"):
            text = f"Превышен контекст · {self.result['context_errors']} из {self.result['cases']}"
        elif code:
            text = "Ошибка запуска или теста"
        elif self.result and self.result["cases"]:
            text = f"Верно  {self.result['passed']} из {self.result['cases']}"
        elif self.result:
            text = "Проверка пройдена"
        else:
            text = "Сервер завершил работу"
        self.status.set(text)
        if code and not self.stopping and not self.panel.winfo_manager():
            self.toggle_log()
        self.write(text)
        for widget, state in self.inputs:
            widget.configure(state=state)
        if self.running_decode and self.compare.rows and not self.closing:
            self.tabs.select(self.compare)
        self.running_decode = False
        self.sync()
        if not (self.stopping or self.closing) and self.result and self.result.get("stage") == "bench":
            path = self.folder / "overall_summary.json"
            if code and not path.is_file():
                return
            try:
                report = read_summary(path)
            except (OSError, ValueError) as exc:
                self.write(f"Не удалось открыть таблицу из {path.name} · {exc}")
            else:
                BenchmarkResults(self.root, report, failed=bool(code))

    def stop(self):
        self.stopping = True
        self.action.configure(state="disabled")
        self.browser.configure(state="disabled")
        self.status.set("Остановка…")
        # The worker owns a Windows job or a Linux process group.
        if self.proc.poll() is None:
            self.proc.terminate()

    def close(self):
        if getattr(self, "dialog", None):
            self.dialog.close()
            return
        if self.proc:
            if not self.stopping and not messagebox.askyesno(
                    "Test AI Lab", "Остановить текущий запуск и закрыть окно?", parent=self.root):
                return
            self.closing = True
            self.stop()
        else:
            self.root.destroy()


def main():
    if native.WINDOWS:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    window = tk.Tk()
    app = Launcher(window)
    if not PREFS.exists() and not ENGINE_SETTINGS.exists():
        window.after(150, lambda: app.manage_engine(True))
    window.mainloop()


if __name__ == "__main__":
    main()
