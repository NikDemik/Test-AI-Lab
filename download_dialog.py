"""Modal model chooser. Only the Tk thread touches widgets."""
from pathlib import Path
import queue
import threading
import tkinter as tk
from ui import FONT
from tkinter import filedialog, ttk
import webbrowser

from downloads import CATALOG, GIB, Cancelled, acquire


class DownloadDialog:
    def __init__(self, parent, directory, selected):
        self.selected = selected
        self.queue = queue.Queue()
        self.cancel = threading.Event()
        self.busy = self.closing = False
        w = self.window = tk.Toplevel(parent)
        w.withdraw()
        w.title("Скачать модель  ·  Test AI Lab")
        w.transient(parent)
        w.resizable(False, False)
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.bind("<Escape>", lambda _: self.close())
        base = Path(directory) if directory and Path(directory).is_absolute() else Path.home() / "Downloads"
        self.folder = tk.StringVar(value=str(base))
        self.info = tk.StringVar()
        self.amount = tk.StringVar()
        box = ttk.Frame(w, padding=(22, 18))
        box.pack(fill="both", expand=True)
        box.columnconfigure(0, weight=1)
        ttk.Label(box, text="Скачать модель", font=(FONT, 16, "bold")).grid(row=0, column=0, sticky="w")
        links = ttk.Frame(box)
        links.grid(row=1, column=0, sticky="w", pady=(3, 14))
        for title, url in (("jesdga  /  Hugging Face ↗", lambda: self.pack.source),
                           ("Лицензия ↗", lambda: self.pack.page("LICENSE"))):
            link = ttk.Label(links, text=title, cursor="hand2", foreground="#086454", style="Bold.TLabel")
            link.bind("<Button-1>", lambda _, address=url: webbrowser.open(address()))
            link.pack(side="left", padx=(0, 20))

        options = ttk.Frame(box)
        options.grid(row=2, column=0, sticky="ew")
        options.columnconfigure((0, 1), weight=1)
        self.family = ttk.Combobox(options, values=tuple(CATALOG), state="readonly", width=22)
        self.variant = ttk.Combobox(options, state="readonly", width=34, height=12)
        for i, (title, widget) in enumerate((("Модель", self.family), ("Сборка и квантизация", self.variant))):
            pad = (0, 12) if not i else 0
            ttk.Label(options, text=title, style="Bold.TLabel").grid(row=0, column=i, sticky="w", padx=pad)
            widget.grid(row=1, column=i, sticky="ew", padx=pad, pady=(5, 0))
        self.inputs = [self.family, self.variant]
        self.family.bind("<<ComboboxSelected>>", self.select_family)
        self.variant.bind("<<ComboboxSelected>>", self.refresh)
        self.family.current(0)
        self.note = ttk.Label(box, style="Hint.TLabel")
        self.note.grid(row=3, column=0, sticky="w", pady=(5, 0))
        ttk.Label(box, text="Папка для моделей", style="Bold.TLabel").grid(row=4, column=0, sticky="w", pady=(15, 5))
        path = ttk.Frame(box)
        path.grid(row=5, column=0, sticky="ew")
        entry = ttk.Entry(path, textvariable=self.folder, width=49)
        entry.pack(side="left", fill="x", expand=True)
        browse = ttk.Button(path, text="Обзор…", command=self.browse)
        browse.pack(side="left", padx=(8, 0))
        self.inputs.extend((entry, browse))
        ttk.Label(box, text="Сначала проверим файлы на диске. Существующие модели сохранятся.",
                  style="Hint.TLabel").grid(row=6, column=0, sticky="w", pady=(6, 16))
        self.bar = ttk.Progressbar(box, style="Run.Horizontal.TProgressbar", maximum=100)
        self.bar.grid(row=7, column=0, sticky="ew")
        self.label = ttk.Label(box, textvariable=self.info, wraplength=500, style="Bold.TLabel")
        self.label.grid(row=8, column=0, sticky="w", pady=(8, 2))
        ttk.Label(box, textvariable=self.amount, style="Hint.TLabel").grid(row=9, column=0, sticky="w")
        actions = ttk.Frame(box)
        actions.grid(row=10, column=0, sticky="ew", pady=(14, 0))
        self.dismiss = ttk.Button(actions, text="Закрыть", command=self.close)
        self.dismiss.pack(side="left")
        self.source = ttk.Button(actions, text="Файл на сайте ↗", command=self.open_source)
        self.source.pack(side="left", padx=8)
        self.action = ttk.Button(actions, text="Скачать", style="Run.TButton", command=self.start)
        self.action.pack(side="right")
        self.folder.trace_add("write", self.refresh)
        self.select_family()
        w.update_idletasks()
        x = parent.winfo_rootx() + (parent.winfo_width()-w.winfo_reqwidth())//2
        y = parent.winfo_rooty() + (parent.winfo_height()-w.winfo_reqheight())//2
        w.geometry(f"+{max(0,x)}+{max(0,y)}")
        w.deiconify()
        w.grab_set()

    @property
    def pack(self):
        return CATALOG[self.family.get()][self.variant.current()]

    def select_family(self, *_):
        packs = CATALOG[self.family.get()]
        self.variant.configure(values=[f"{p.variant}   ·   {p.size/GIB:.2f} ГиБ" for p in packs])
        self.variant.current(next((i for i, p in enumerate(packs) if p.quant == "NVFP4-DQ6_K"), 0))
        self.refresh()

    def open_source(self):
        webbrowser.open(self.pack.page(self.pack.name))

    def browse(self):
        path = filedialog.askdirectory(parent=self.window, initialdir=self.folder.get())
        if path:
            self.folder.set(path)

    def refresh(self, *_):
        pack = self.pack
        if self.family.get() == "Gemma 4":
            hint = "Текст и изображения"
            if pack.name.startswith("Gemma-4-12B"):
                hint = "Только текст"
            elif pack.name.startswith("Gemma-4-31B"):
                hint += " · 16 ГБ видеопамяти недостаточно"
            self.note.configure(text=f"{hint} · одна видеокарта · Basalt 0.6.0+")
            self.note.grid()
        elif self.family.get() == "Muse Glimmer 1.5 30B":
            self.note.configure(text="Basalt 0.10.0+ · одна карта или Split · зрение dynamic")
            self.note.grid()
        elif self.family.get() == "Mistral 5 Nano":
            self.note.configure(text="Basalt 0.9.0+ · одна карта или Peer · зрение dynamic")
            self.note.grid()
        else:
            self.note.grid_remove()
        try:
            offset = pack.partial(Path(self.folder.get())).stat().st_size
        except (ValueError, OSError):
            offset = 0
        self.label.configure(foreground="#172b34")
        self.info.set(pack.name)
        self.show_amount(offset, 0)
        self.action.configure(text="Продолжить" if offset else "Скачать", state="normal")

    def show_amount(self, done, speed):
        size = self.pack.size
        percent = min(100, 100*done/size)
        self.bar.configure(value=percent)
        text = f"{done/GIB:.2f} из {size/GIB:.2f} ГиБ   ·   {percent:.1f}%"
        if speed:
            text += f"   ·   {speed/1024**2:.1f} МиБ/с"
        self.amount.set(text)

    def start(self):
        if self.busy:
            self.cancel.set()
            self.action.configure(state="disabled")
            self.info.set("Остановка…")
            return
        folder = Path(self.folder.get().strip())
        if not folder.is_absolute():
            self.label.configure(foreground="#ac393e")
            self.info.set("Выберите папку или введите полный путь.")
            return
        self.refresh()
        self.busy = True
        self.cancel.clear()
        for widget in self.inputs:
            widget.configure(state="disabled")
        self.action.configure(text="Остановить", style="Stop.TButton")
        threading.Thread(target=self.worker, args=(self.pack, folder), daemon=True).start()
        self.window.after(80, self.poll)

    def worker(self, pack, folder):
        def progress(*args):
            self.queue.put(("progress", args))
        try:
            path, existing = acquire(pack, folder, self.cancel, progress)
            self.queue.put(("ready", (folder.resolve(), path, existing)))
        except Cancelled:
            self.queue.put(("cancel", "Остановлено. Для продолжения выберите ту же папку."))
        except Exception as exc:
            self.queue.put(("error", str(exc)))

    def poll(self):
        while not self.queue.empty():
            kind, data = self.queue.get_nowait()
            if kind == "progress":
                if not self.cancel.is_set():
                    self.info.set(data[0])
                    self.show_amount(*data[1:])
                continue
            self.busy = False
            if kind == "ready" or self.closing:
                self.window.destroy()
                if kind == "ready":
                    self.selected(*data)
                return
            for widget in self.inputs:
                widget.configure(state="readonly" if isinstance(widget, ttk.Combobox) else "normal")
            self.action.configure(style="Run.TButton")
            self.dismiss.configure(state="normal")
            self.refresh()
            self.label.configure(foreground="#ac393e" if kind == "error" else "#526773")
            self.info.set(data)
            return
        self.window.after(80, self.poll)

    def close(self):
        if self.busy:
            self.closing = True
            self.dismiss.configure(state="disabled")
            self.start()
        else:
            self.window.destroy()
