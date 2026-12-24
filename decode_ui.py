"""Tk controls for Decode Benchmark and comparison of saved series."""
from pathlib import Path
import tkinter as tk
from ui import FONT, SIZE
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

import compatibility
import decode_benchmark as db

LABELS = {
    "modes": ("Видеокарты", ("GPU 0", "GPU 1", "Peer", "Split", "Tensor")),
    "kv": ("KV-кэш", db.CHOICES["kv"]),
    "effort": ("Размышление", db.CHOICES["effort"]),
    "spec": ("Спекуляция", ("Выкл.", "Авто")),
    "ple": ("PLE-IO", ("Авто", "SSD", "ОЗУ")),
    "tasks": ("Задания", ("Рассказ", "Python", "Логика", "JSON")),
    "prefix": ("Входной текст", ("Новый префикс", "Повтор после прогрева")),
}


class DecodeTab(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=(12, 6))
        self.app = app
        self.entries = {}
        self.checks = {}
        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Label(top, text="Значения через запятую  ·  1K = 1024 токена  ·  Бюджет ОЗУ только для экспертов",
                  style="Hint.TLabel").pack(side="left")
        app.field(ttk.Button(top, text="Очередь…", command=self.preview)).pack(side="right")
        fields = ttk.Frame(self)
        fields.pack(fill="x", pady=3)
        labels = (("windows", "Окно"), ("inputs", "Вход"), ("outputs", "Выход"),
                  ("budget", "ОЗУ, ГиБ"), ("warmup", "Прогрев"), ("repeats", "Повторы"))
        for index, (key, label) in enumerate(labels):
            row, col = divmod(index, 3)
            fields.columnconfigure(col * 2 + 1, weight=1)
            ttk.Label(fields, text=label).grid(row=row, column=col*2, sticky="w")
            var = self.entries[key] = tk.StringVar(self)
            app.field(ttk.Entry(fields, width=12, textvariable=var)).grid(
                row=row, column=col*2+1, sticky="ew", padx=(6, 14), pady=2)
            var.trace_add("write", self.changed)
        choices = ttk.Frame(self)
        choices.pack(fill="x")
        for key, (name, labels) in LABELS.items():
            if key != "ple":
                line = ttk.Frame(choices)
                line.pack(fill="x")
            ttk.Label(line, text=name, width=9 if key == "ple" else 16, style="Bold.TLabel").pack(
                side="left", padx=(18 if key == "ple" else 0, 0))
            self.checks[key] = {}
            for value, label in zip(db.CHOICES[key], labels):
                var = self.checks[key][value] = tk.BooleanVar(self)
                app.field(ttk.Checkbutton(line, text=label, variable=var, style="Decode.TCheckbutton",
                                          command=self.changed)).pack(side="left", padx=(0, 10))
        self.info = ttk.Label(self, style="Bold.TLabel")
        self.info.pack(anchor="w", pady=(5, 0))
        self.hint = ttk.Label(self, style="Hint.TLabel")
        self.hint.pack(anchor="w")
        self.restore({}, "int8")

    def changed(self, *_):
        if hasattr(self.app, "decode") and not self.app.restoring and self.app.is_decode():
            self.app.sync()

    def restore(self, settings, kv):
        values = db.defaults(kv)
        values.update(settings or {})
        for key, var in self.entries.items():
            var.set(values[key])
        for key, group in self.checks.items():
            for value, var in group.items():
                var.set(value in values[key].split(","))

    def settings(self):
        values = {k: v.get() for k, v in self.entries.items()}
        for key, group in self.checks.items():
            values[key] = ",".join(value for value, var in group.items() if var.get())
        return values

    def schedule(self):
        name = self.app.model_paths.get(self.app.model.get())
        if not name:
            raise ValueError("Выберите модель.")
        path = Path(self.app.models.get()) / name
        return db.plan(self.settings(), path, compatibility.folder_version(self.app.engine.get()),
                       len(self.app.cards), devices=self.app.cards)

    def refresh(self):
        try:
            plan = self.schedule()
        except ValueError as exc:
            self.info.configure(text=str(exc), foreground="#ac393e")
            self.hint.configure(text="Заполните поля и выберите хотя бы один вариант в каждой строке.")
            return False
        self.info.configure(text=plan.headline(), foreground="#086454" if plan.groups else "#ac393e")
        self.hint.configure(text="Причины пропусков и предупреждения доступны в «Очередь…»."
                            if plan.skipped or plan.warnings else
                            "Один запрос за раз  ·  Температура 0  ·  Seed 42  ·  Зрение выключено")
        return bool(plan.groups)

    def preview(self):
        try:
            plan = self.schedule()
        except ValueError as exc:
            messagebox.showerror("Decode Benchmark", str(exc), parent=self)
            return
        window = tk.Toplevel(self)
        window.title("Очередь Decode Benchmark")
        window.transient(self.winfo_toplevel())
        ttk.Label(window, text=plan.headline(), style="Bold.TLabel").pack(anchor="w", padx=12, pady=10)
        text = ScrolledText(window, width=94, height=22, wrap="word", font=(FONT, SIZE))
        text.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        lines = [*plan.warnings, f"Прогрев до {plan.warmup} токенов на загрузку. Повторов на задание · {plan.repeats}."]
        for i, (config, cases) in enumerate(plan.groups.items(), 1):
            lines.append(f"\n{i}. {config.label()}")
            lines.extend(f"      {c.task}    {c.target} → {c.output}    {c.prefix}" for c in cases)
        if plan.skipped:
            lines.extend(["\nПропуски", *plan.skipped])
        text.insert("1.0", "\n".join(lines))
        text.configure(state="disabled")


COLUMNS = [
    ("decode", "Ток/с", 76), ("delta", "Δ, %", 76), ("valid", "Замеры", 78),
    ("changes", "Отличия от базы", 240),
    ("task", "Задание", 80), ("mode", "GPU", 67), ("kv", "KV", 70),
    ("window", "Окно", 76), ("target", "Вход", 76), ("output", "Выход", 70),
    ("prefix", "Префикс", 86), ("effort", "Усилие", 82), ("spec", "Spec", 65), ("budget", "Бюджет", 78),
    ("ple", "PLE", 68), ("minimum", "Мин.", 68), ("maximum", "Макс.", 68),
    ("ttft", "TTFT, с", 84), ("reasoning", "Мысль, ток.", 106), ("actual", "Факт. вход", 100),
    ("cached", "Из кэша", 86), ("actual_spec", "Факт. spec", 100), ("acceptance", "Доля принятых", 126),
    ("prefill", "Ввод, ток/с", 106), ("wall_s", "Всего, с", 90),
    ("ram", "ОЗУ, ГиБ", 90), ("system_ram_used_gib", "Занято ОЗУ", 104),
    ("gpu0_used_gib", "GPU 0, ГиБ", 106), ("gpu1_used_gib", "GPU 1, ГиБ", 106),
    ("model", "Модель", 250), ("cards", "Видеокарты", 270),
    ("version", "Basalt", 75), ("series", "Серия", 240), ("error", "Примечание", 320),
]


def difference(row, base):
    if not base or not base.get("decode") or not row.get("decode"):
        return "—"
    if any(row.get(k) != base.get(k) for k in ("task", "output")):
        return "—"
    return f"{100 * (row['decode'] / base['decode'] - 1):+.1f}"


def changes(row, base):
    if base is None:
        return "—"
    if row is base:
        return "База"
    labels = {"model": "Модель", "mode": "GPU", "kv": "KV", "window": "Окно", "target": "Вход",
              "output": "Выход", "task": "Задание", "effort": "Усилие", "spec": "Spec", "budget": "Бюджет",
              "ple": "PLE", "prefix": "Префикс", "ram": "ОЗУ", "cards": "Карты", "version": "Basalt"}
    return " · ".join(f"{label} {row.get(k)}" for k, label in labels.items()
                      if row.get(k) != base.get(k)) or "Те же параметры"


class Comparison(ttk.Frame):
    def __init__(self, parent, output):
        super().__init__(parent, padding=8)
        self.output = output
        self.rows = []
        self.base = None
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(0, 6))
        for label, fn in (("Добавить серию…", self.load), ("Выбрать за базу", self.choose), ("Очистить таблицу", self.clear)):
            ttk.Button(bar, text=label, command=fn).pack(side="left", padx=(0, 6))
        self.info = ttk.Label(bar, style="Hint.TLabel")
        self.info.pack(side="right")
        self.details = ttk.Label(self, style="Hint.TLabel", wraplength=round(740*self.winfo_fpixels("1i")/96))
        self.details.pack(side="bottom", anchor="w", pady=(5, 0))
        frame = ttk.Frame(self)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        self.tree = tree = ttk.Treeview(frame, show="headings", selectmode="browse", height=7,
                                        columns=[key for key, *_ in COLUMNS])
        for key, label, width in COLUMNS:
            tree.heading(key, text=label, command=lambda k=key: self.sort(k))
            tree.column(key, width=round(width*self.winfo_fpixels("1i")/96), anchor="center", stretch=False)
        tree.tag_configure("base", background="#dcf4ea", foreground="#086454")
        tree.tag_configure("partial", foreground="#a14a15")
        tree.grid(row=0, column=0, sticky="nsew")
        for axis, pos in (("x", (1, 0)), ("y", (0, 1))):
            bar = ttk.Scrollbar(frame, orient="horizontal" if axis == "x" else "vertical",
                                command=getattr(tree, axis+"view"))
            tree.configure(**{axis+"scrollcommand": bar.set})
            bar.grid(row=pos[0], column=pos[1], sticky="nsew")
        tree.bind("<<TreeviewSelect>>", self.detail)
        tree.bind("<Double-1>", self.choose)
        self.clear()

    def clear(self):
        self.rows.clear()
        self.base = self.order = None
        self.tree.delete(*self.tree.get_children())
        self.info.configure(text="Нет замеров")
        self.details.configure(text="Здесь появятся результаты Decode. Добавьте сохранённые файлы decode.jsonl для сравнения.")

    def load(self):
        for path in filedialog.askopenfilenames(parent=self, title="Добавить результаты Decode",
                initialdir=self.output, filetypes=[("Серия Decode", "decode.jsonl")]):
            try:
                for row in db.read_rows(Path(path)):
                    if row not in self.rows:
                        self.add(row)
            except (OSError, ValueError) as exc:
                messagebox.showerror("Сравнение", str(exc), parent=self)

    def add(self, row):
        index = str(len(self.rows))
        self.rows.append(row)
        if self.base is None and row.get("decode"):
            self.base = row
        values = dict(row, delta=difference(row, self.base), changes=changes(row, self.base),
                      valid=f"{row['valid']}/{row['repeats']}",
                      window=f"{row['window']//1024}K")
        self.tree.insert("", "end", iid=index, values=["—" if values.get(k) is None else values[k] for k, *_ in COLUMNS],
                         tags=self.tags(row))
        self.info.configure(text=f"Строк  {len(self.rows)}  ·  Δ для одного задания и выхода")
        self.tree.selection_set(index)
        self.tree.see(index)

    def tags(self, row):
        return ("base",) if row is self.base else ("partial",) if row["status"] != "ok" else ()

    def choose(self, event=None):
        if self.tree.selection():
            row = self.rows[int(self.tree.selection()[0])]
            if row.get("decode"):
                self.base = row
                for i, item in enumerate(self.rows):
                    self.tree.set(str(i), "delta", difference(item, row))
                    self.tree.set(str(i), "changes", changes(item, row))
                    self.tree.item(str(i), tags=self.tags(item))
                self.detail(None)

    def detail(self, event):
        if self.tree.selection():
            r = self.rows[int(self.tree.selection()[0])]
            message = (f"{r['model']}  ·  {r['cards']}  ·  ОЗУ {r['ram']} ГиБ  ·  Basalt {r['version']}  ·  "
                       f"{r['series']} / {r['group']}  ·  {r['error'] or changes(r, self.base)}")
            self.details.configure(text=" ".join(message.split())[:220])

    def sort(self, key):
        reverse = self.order != (key, True)
        self.order = (key, reverse)
        def value(i):
            v = self.tree.set(i, key)
            try:
                return (0, float(v.removesuffix("K").split("/")[0]))
            except ValueError:
                return (1, v)
        for pos, index in enumerate(sorted(self.tree.get_children(), key=value, reverse=reverse)):
            self.tree.move(index, "", pos)

