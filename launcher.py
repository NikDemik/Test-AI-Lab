"""Небольшой Windows-интерфейс для одиночных запусков Test AI Lab."""
import ctypes
import json
import os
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
import engine_manager as em

VERSION = "1.4"
APP_ID = "TestAILab.Launcher"
ICON = lab.ROOT / "test-ai-lab.ico"

PREFS = lab.ROOT / "launcher.json"
PROFILES = lab.ROOT / "model_profiles.json"
ENGINE_SETTINGS = lab.ROOT / "engine_settings.json"
OUTPUT = lab.ROOT / "manual"
SUITES = {
    "Контекст · все 12 заданий": "all",
    "Поиск факта · NIAH · 4 задания": "NIAH",
    "Связи между фактами · MH · 4 задания": "MH",
    "Выполнение инструкций · IF · 4 задания": "IF",
    "Быстрая проверка запуска": "probe",
}
SIZES = ("8K", "16K", "32K", "64K", "128K", "256K", "512K", "640K", "768K", "896K", "1024K")
ACCENT, INK, SOFT, EDGE = "#086454", "#172b34", "#526773", "#d9e2e4"


def ple_available(model):
    family = compatibility.identify(model).family
    return bool(model) and (not family or family in compatibility.PLE_FAMILIES)


def sibling_engines(path):
    try:
        return sorted((str(d) for d in Path(path).parent.glob("basalt-v*")
                       if (d / "bin/basalt.exe").is_file()), reverse=True)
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
    if not (engine / "bin/basalt.exe").is_file():
        raise ValueError(r"Выберите папку Basalt, в которой есть bin\basalt.exe.")
    if not options["models"] or model.suffix.lower() != ".basalt" or not model.is_file():
        raise ValueError("Выберите файл .basalt из списка моделей.")
    gpu = options["gpu"]
    manual = options.get("manual", False)
    if not decode and not manual and gpu not in ([0], [1], [0, 1]):
        raise ValueError("Выберите хотя бы одну видеокарту.")
    suite = SUITES[options["suite"]] if not decode and options["benchmark"] else None
    stage = "decode" if decode else "serve" if not suite else "probe" if suite == "probe" else "test"
    cmd = [str(Path(sys.executable).with_name("python.exe")), "-B", "-X", "utf8", "-u",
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
        super().__init__(parent, text="ⓘ", font=("Segoe UI Symbol", 13), fg=ACCENT,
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
                 padx=14, pady=10, font=("Segoe UI", 10)).pack()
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
        self.ple_io = tk.StringVar(value="direct")
        self.context = tk.StringVar(value="8K")
        self.vision = tk.BooleanVar()
        self.benchmark = tk.BooleanVar()
        self.adapt_prompts = tk.BooleanVar(value=True)
        self.suite = tk.StringVar(value=next(iter(SUITES)))
        self.manual = tk.BooleanVar()
        self.server_url = ""
        self.gpu = []
        self.status = tk.StringVar(value="Готов к запуску")
        self.summary = tk.StringVar()
        self.setup_window()
        self.build()
        self.models.trace_add("write", self.schedule_scan)
        self.context.trace_add("write", self.sync)
        self.ple_io.trace_add("write", self.sync)
        self.engine.trace_add("write", self.sync)
        self.scan()
        self.sync()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def setup_window(self):
        r = self.root
        r.title(f"Test AI Lab {VERSION}")
        if ICON.is_file():
            r.iconbitmap(default=str(ICON))
            r.iconbitmap(str(ICON))
        r.configure(bg="white")
        scale = r.winfo_fpixels("1i") / 96
        r.minsize(round(840 * scale), round(680 * scale))
        r.geometry(f"{round(932 * scale)}x{round(724 * scale)}")
        font = ("Segoe UI", 10)
        r.option_add("*TCombobox*Listbox.font", font)
        style = ttk.Style(r)
        style.theme_use("clam")
        style.configure(".", font=font, foreground=INK, background="white", bordercolor=EDGE)
        style.configure("TLabel", background="white")
        style.configure("Hint.TLabel", foreground=SOFT, font=("Segoe UI", 9))
        style.configure("Bold.TLabel", font=("Segoe UI Semibold", 10))
        style.configure("TNotebook.Tab", padding=(16, 6), font=("Segoe UI Semibold", 10))
        style.map("TNotebook.Tab", background=[("selected", "#dcf4ea")], foreground=[("selected", ACCENT)])
        style.configure("Treeview", rowheight=round(26*scale))
        style.configure("TCheckbutton", padding=(0, 4), indicatorbackground="white", indicatormargin=6)
        style.configure("Decode.TCheckbutton", padding=(0, 1), indicatormargin=4)
        style.map("TCheckbutton", background=[("active", "white")],
                  indicatorbackground=[("selected", ACCENT)], indicatorforeground=[("selected", "white")])
        for kind in ("TCombobox", "TEntry"):
            style.configure(kind, padding=6, lightcolor="white", darkcolor="white", arrowsize=14,
                            fieldbackground="white", arrowcolor=SOFT)
            style.map(kind, fieldbackground=[("disabled", "#f3f6f7"), ("readonly", "white")],
                      foreground=[("disabled", "#7d8a94")], bordercolor=[("focus", ACCENT)])
        style.configure("TButton", font=("Segoe UI Semibold", 10), padding=(12, 6), borderwidth=1,
                        background="#f5f8f9", darkcolor=EDGE, lightcolor=EDGE, relief="flat")
        style.map("TButton", background=[("active", "#e7eff0")])
        for name, normal, hover in (("Run", ACCENT, "#064b41"), ("Stop", "#ac393e", "#8a242b")):
            style.configure(name + ".TButton", foreground="white", background=normal,
                            bordercolor=normal, darkcolor=normal, lightcolor=normal, padding=(17, 8))
            style.map(name + ".TButton", background=[("disabled", "#819897"), ("active", hover)])
        style.configure("Run.Horizontal.TProgressbar", background=ACCENT, troughcolor="#e5eeec",
                        borderwidth=0, darkcolor=ACCENT, lightcolor=ACCENT)

    def field(self, widget, state="normal"):
        self.inputs.append((widget, state))
        widget.configure(state=state)
        return widget

    def build(self):
        r = self.root
        body = ttk.Frame(r, padding=(24, 10, 24, 10))
        body.pack(fill="both", expand=True)
        head = ttk.Frame(body)
        head.pack(fill="x", pady=(0, 6))
        logo = tk.Canvas(head, width=36, height=36, highlightthickness=0, bg="white")
        logo.pack(side="left")
        for y, color in [(20, "#064b41"), (13, "#108274"), (6, "#29ad91")]:
            logo.create_polygon(2, y+5, 18, y-2, 34, y+5, 18, y+12, fill=color, outline="white")
        ttk.Label(head, text="Test AI Lab", font=("Segoe UI Semibold", 18)).pack(side="left", padx=8)
        ttk.Label(head, text=VERSION, style="Hint.TLabel").pack(side="left")
        self.get_model = self.field(ttk.Button(head, text="Скачать модель…", command=self.download))
        self.get_model.pack(side="left", padx=(18, 8))
        self.manage = self.field(ttk.Button(head, text="Управление Basalt…", command=self.manage_engine))
        self.manage.pack(side="left")
        self.state_label = ttk.Label(head, textvariable=self.status, foreground=ACCENT, style="Bold.TLabel")
        self.state_label.pack(side="right")
        rail = ttk.Frame(body, height=4)
        rail.pack(fill="x", pady=(0, 6))
        self.progress = ttk.Progressbar(rail, style="Run.Horizontal.TProgressbar")
        self.progress.place(relwidth=1, relheight=1)

        paths = ttk.Frame(body)
        paths.pack(fill="x")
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
        ttk.Label(paths, text="Модель").grid(row=2, column=0, sticky="w")
        self.files = self.field(ttk.Combobox(paths, textvariable=self.model), "readonly")
        self.files.bind("<<ComboboxSelected>>", self.select_model)
        self.files.grid(row=2, column=1, sticky="ew", pady=4)
        self.field(ttk.Button(paths, text="Обновить", command=self.scan)).grid(
            row=2, column=2, padx=(8, 0), sticky="ew")

        main = body
        self.tabs = ttk.Notebook(main)
        self.tabs.pack(fill="both", expand=True, pady=(6, 6))
        body = ttk.Frame(self.tabs, padding=(12, 8))
        self.tabs.add(body, text="Модель и контекст")
        cards = ttk.Frame(body)
        cards.pack(fill="x")
        self.manual_check = self.field(ttk.Checkbutton(cards, text="Указать параметры вручную",
                                                      variable=self.manual, command=self.switch_editor))
        self.manual_check.pack(side="left")
        self.preset = self.field(ttk.Button(cards, text="Из формы", command=self.fill_flags))
        self.help_button = self.field(ttk.Button(cards, text="Справка", command=self.show_help))
        total = round(lab.memory()["total_mib"] / 1024)
        ttk.Label(cards, text=f"ОЗУ   {total} ГБ", style="Hint.TLabel").pack(side="right")
        choices = self.choices = ttk.Frame(body)
        choices.pack(fill="x", pady=(3, 10))
        try:
            available = lab.gpu_list()
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            available = []
            ttk.Label(choices, text=f"Ошибка nvidia-smi · {exc}", foreground="#ac393e").pack(side="left")
        self.cards = available
        for i, card in enumerate(available[:2]):
            enabled = tk.BooleanVar(value=i == 0)
            self.gpu.append(enabled)
            label = f"{i}   {card['name'].removeprefix('NVIDIA ')}   ·   {float(card['memory.total'])/1024:.0f} ГБ"
            self.field(ttk.Checkbutton(choices, text=label, variable=enabled, command=self.sync)).pack(
                side="left", expand=True, fill="x")
        settings = self.settings = ttk.Frame(body)
        settings.pack(fill="x")
        self.mode_box = self.field(ttk.Combobox(settings, textvariable=self.mode, values=("Split", "Peer"),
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
            ttk.Label(settings, text=name).grid(row=0, column=2*column, padx=(0, 5))
            box.grid(row=0, column=2*column+1, padx=(0, 10), sticky="ew")
            settings.columnconfigure(2*column+1, weight=1)
        self.vision_box = self.field(ttk.Checkbutton(settings, text="Зрение", variable=self.vision,
                                                     command=self.sync))
        self.vision_box.grid(row=0, column=8)
        self.editor = ttk.Frame(body)
        self.flags = self.field(tk.Text(self.editor, height=4, wrap="word", undo=True,
                                        font=("Consolas", 10), bg="#f5f9fa", fg=INK, relief="flat",
                                        highlightthickness=1, highlightbackground=EDGE,
                                        highlightcolor=ACCENT, padx=8, pady=5))
        bar = ttk.Scrollbar(self.editor, command=self.flags.yview)
        bar.pack(side="right", fill="y")
        self.flags.configure(yscrollcommand=bar.set)
        self.flags.pack(side="left", fill="both", expand=True)
        self.flags.bind("<<Modified>>", self.on_edit)
        self.flags.edit_modified(False)
        tests = self.tests = ttk.Frame(body)
        tests.pack(fill="x", pady=(12, 5))
        self.field(ttk.Checkbutton(tests, text="Запускать бенчмарк", variable=self.benchmark,
                                   command=self.sync)).pack(side="left", padx=(0, 18))
        self.adapt_help = AdaptationHelp(tests)
        self.adapt_help.pack(side="right", padx=(3, 0))
        self.adapt_box = self.field(ttk.Checkbutton(tests, text="Адаптация", variable=self.adapt_prompts))
        self.adapt_box.pack(side="right", padx=(12, 0))
        self.suites = self.field(ttk.Combobox(tests, textvariable=self.suite, values=list(SUITES), width=12), "readonly")
        self.suites.pack(side="left", fill="x", expand=True)
        self.suites.bind("<<ComboboxSelected>>", self.sync)
        self.bench_help = self.field(ttk.Button(tests, text="Как установить…", command=self.show_benchmark_help))
        self.bench_link = self.field(ttk.Button(tests, text="GitHub ↗", command=lambda: webbrowser.open(lab.BENCH_URL)))
        ttk.Label(body, textvariable=self.summary, style="Hint.TLabel").pack(anchor="w")
        self.compat_label = ttk.Label(body, style="Hint.TLabel", wraplength=round(664 * body.winfo_fpixels("1i") / 96))
        self.compat_label.pack(anchor="w", pady=(1, 8))

        self.decode = DecodeTab(self.tabs, self)
        self.compare = Comparison(self.tabs, OUTPUT)
        self.tabs.add(self.decode, text="Decode Benchmark")
        self.tabs.add(self.compare, text="Сравнение")
        self.tabs.bind("<<NotebookTabChanged>>", self.sync)
        body = main
        footer = ttk.Frame(body)
        footer.pack(side="bottom", fill="x", pady=(0, 0))
        self.output = ttk.Button(footer, text="Результаты", command=self.open_folder)
        self.output.pack(side="left")
        self.browser = ttk.Button(footer, text="Открыть Basalt", state="disabled",
                                  command=lambda: webbrowser.open(self.server_url))
        self.browser.pack(side="left", padx=8)
        self.save_button = self.field(ttk.Button(footer, text="Сохранить профиль", command=self.save_profile))
        self.save_button.pack(side="left")
        self.action = ttk.Button(footer, style="Run.TButton", command=self.toggle)
        self.action.pack(side="right")
        panel = tk.Frame(body, bg="#14262e", padx=12, pady=9)
        panel.pack(fill="both", expand=True, pady=(0, 6))
        self.log = tk.Text(panel, height=2, wrap="word", font=("Consolas", 10), bg="#14262e",
                           fg="#d0e6e2", relief="flat", highlightthickness=0, state="disabled")
        scroll = ttk.Scrollbar(panel, command=self.log.yview)
        scroll.pack(side="right", fill="y")
        self.log.configure(yscrollcommand=scroll.set)
        self.log.pack(fill="both", expand=True)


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
            if path and (Path(path) / "bin/basalt.exe").is_file():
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
        mode = " --gpu-mode " + self.mode.get().lower() if len(gpu) == 2 else ""
        model = Path(self.models.get()) / self.model_paths.get(self.model.get(), "")
        ple = f" --ple-io {self.ple_io.get()}" if ple_available(model) else ""
        vision = lab.vision_target(model, ",".join(gpu), self.vision.get())
        try:
            window = context_size(self.context.get()) * 1024
        except ValueError:
            window = 8192
        defaults = lab.launch_defaults(compatibility.identify(model), compatibility.folder_version(self.engine.get()))
        lines = [" ".join(f"--{key}" if value is True else f"--{key} {value}" for key, value in group.items())
                 for group in defaults]
        text = (f"--gpu {','.join(gpu)}{mode} --max-context {window} --kv {self.kv.get()}{ple} --vision {vision}\n"
                + "\n".join(lines))
        self.flags.delete("1.0", "end")
        self.flags.insert("1.0", text)
        self.flags.focus_set()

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
        box = ScrolledText(dialog, width=92, height=32, wrap="word", font=("Consolas", 10), padx=12, pady=12)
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
        for name in ("index.md", "sampling.md", "diagnostics.md"):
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

    def sync(self, *_):
        if self.proc or self.restoring:
            return
        count = sum(x.get() for x in self.gpu)
        if self.mode.get() in ("Split", "Peer"):
            self.dual = self.mode.get()
        self.mode.set(self.dual if count == 2 else "Одна карта" if count else "—")
        self.mode_box.configure(state="readonly" if count == 2 else "disabled")
        filename = self.model_paths.get(self.model.get(), "")
        model_path = Path(self.models.get()) / filename if filename else ""
        model = compatibility.identify(model_path)
        version = compatibility.folder_version(self.engine.get())
        has_ple = ple_available(model_path)
        self.ple_box.configure(state="readonly" if has_ple else "disabled")
        peer = count == 2 and self.mode.get() == "Peer"
        testing = self.benchmark.get()
        self.suites.configure(state="readonly" if testing else "disabled")
        good = bool(self.model_paths and count and not self.scan_timer)
        try:
            window = context_size(self.context.get()) * 1024
            target = lab.vision_target(model_path, "0", self.vision.get())
            self.vision_box.configure(state="disabled" if model.text_only and not self.vision.get() else "normal")
            check = compatibility.check(model, version, count, self.mode.get().lower(), self.kv.get(), window,
                                        vision=target)
            self.kv_box.configure(values=check.formats)
            tokens = f"{window:,}".replace(",", " ")
            hint = "После теста сервер остановится" if testing else "Локальный сервер  ·  http://127.0.0.1:8080"
            if has_ple:
                hint += "   ·   " + ("PLE целиком в ОЗУ" if self.ple_io.get() == "ram" else "PLE с SSD")
            if model.text_only:
                hint += "   ·   Только текст"
            elif target == "dynamic":
                hint += "   ·   Зрение: dynamic"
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
                                            opts.kv, opts.max_context, opts.extra, vision=opts.vision, ple_io=opts.ple_io)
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
        if not (Path(self.engine.get()) / "bin/basalt.exe").is_file():
            action = "Выбрать движок…"
        if self.tabs.select() == str(self.compare):
            action, good = "К настройкам Decode", True
        self.action.configure(text=action,
                              style="Run.TButton", state="normal" if good else "disabled")
        self.save_button.configure(state="normal" if self.current_key and not self.scan_timer else "disabled")
        self.output.configure(state="normal" if self.folder.is_dir() else "disabled")

    def options(self):
        return dict(models=self.models.get(), engine=self.engine.get(), file=self.model_paths.get(self.model.get(), ""),
                    gpu=[i for i, v in enumerate(self.gpu) if v.get()],
                    mode=self.mode.get() if self.mode.get() in ("Split", "Peer") else self.dual,
                    context=self.context.get(), kv=self.kv.get(), ple_io=self.ple_io.get(), vision=self.vision.get(),
                    benchmark=self.benchmark.get(), suite=self.suite.get(), adapt_prompts=self.adapt_prompts.get(),
                    manual=self.manual.get(), flags=self.flags.get("1.0", "end-1c").strip(),
                    decode=self.decode.settings())

    def open_folder(self):
        try:
            os.startfile(self.folder)
        except OSError as exc:
            messagebox.showerror("Результаты", str(exc), parent=self.root)

    def toggle(self):
        if self.proc:
            self.stop()
            return
        if self.tabs.select() == str(self.compare):
            self.tabs.select(self.decode)
            return
        if not (Path(self.engine.get()) / "bin/basalt.exe").is_file():
            self.manage_engine(True)
            return
        settings = self.options()
        try:
            if self.is_decode() and not self.decode.refresh():
                return
            cmd = command(settings, OUTPUT, decode=self.is_decode())
            self.proc = subprocess.Popen(cmd, cwd=lab.ROOT, env=dict(os.environ, TEST_AI_LAB_GUI="1"),
                                         creationflags=subprocess.CREATE_NO_WINDOW,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
        except (ValueError, OSError) as exc:
            self.write(f"Ошибка запуска · {exc}")
            self.status.set("Проверьте параметры")
            return
        self.running_decode = self.is_decode()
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
        # Only the launcher we own. Closing its Windows job also tears down the GPU workers.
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
    # Give this launcher its own taskbar group before Tk creates any windows.
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    window = tk.Tk()
    app = Launcher(window)
    if not PREFS.exists() and not ENGINE_SETTINGS.exists():
        window.after(150, lambda: app.manage_engine(True))
    window.mainloop()


if __name__ == "__main__":
    main()
