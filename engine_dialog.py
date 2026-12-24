"""First-run wizard and engine maintenance. Only the Tk thread changes UI state."""
import os
import platform_tools as native
from pathlib import Path
import queue
import subprocess
import threading
import tkinter as tk
from ui import FONT, MONO, SIZE
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText
import webbrowser

import compatibility
import engine_manager as em
from download_dialog import DownloadDialog
import lab


def verify_driver(path):
    if path.suffix.lower() != ".exe" or not path.is_file():
        raise ValueError("Выберите установщик NVIDIA в формате EXE.")
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    script = ("$s=Get-AuthenticodeSignature -LiteralPath $env:LAB_DRIVER_FILE; "
              "if ($s.Status -ne 'Valid' -or $s.SignerCertificate.Subject -notmatch "
              "'(^|, )CN=NVIDIA Corporation(,|$)') {exit 1}")
    result = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", script],
                            env=dict(os.environ, LAB_DRIVER_FILE=str(path)), timeout=60,
                            creationflags=native.NO_WINDOW)
    if result.returncode:
        raise ValueError("Windows не подтвердила подпись NVIDIA Corporation.")
    return path


class EngineDialog:
    def __init__(self, app, wizard=False):
        self.app = app
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.closing = False
        self.items = {r.version: r for r in em.KNOWN_RELEASES}
        self.buttons = []
        self.child = None
        w = self.window = tk.Toplevel(app.root)
        w.withdraw()
        w.title("Test AI Lab · Управление Basalt")
        w.transient(app.root)
        w.protocol("WM_DELETE_WINDOW", self.close)
        w.bind("<Escape>", lambda _: self.close())
        box = ttk.Frame(w, padding=(18, 12))
        box.pack(expand=True, fill="both")
        header = ttk.Frame(box)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="Первая настройка" if wizard else "Управление Basalt",
                  font=(FONT, 16, "bold")).pack(side="left")
        self.current = ttk.Label(header, style="Bold.TLabel", foreground="#086454")
        self.current.pack(side="right")
        self.tabs = ttk.Notebook(box)
        self.tabs.pack(fill="both", expand=True)
        self.pc, self.online, self.local, self.model = [
            self.tab(title) for title in ("1   Компьютер", "2   Установка", "3   Версии", "4   Модель")]
        self.details = ttk.Frame(self.pc)
        self.details.pack(fill="x", expand=True, anchor="n")
        row = self.row(self.pc)
        self.button(row, "Повторить", self.inspect)
        self.button(row, "Драйвер NVIDIA ↗", lambda: webbrowser.open("https://www.nvidia.com/Download/index.aspx"))
        if native.WINDOWS:
            self.button(row, "Установить драйвер…", self.driver)
        self.button(row, "Далее →", self.fetch, True)

        self.hint(self.online, f"Стабильные выпуски {native.SYSTEM}  ·  github.com/jesdga95/basalt")
        row = self.row(self.online)
        self.release = self.combo(row, 14)
        self.release.configure(values=tuple(self.items))
        self.release.current(0)
        self.button(row, "Проверить обновления", self.fetch)
        self.button(row, "Описание ↗", self.notes)
        self.update = ttk.Label(self.online, text="Доступны " + ", ".join(self.items) + " · проверьте обновления для полного списка.",
                                style="Bold.TLabel")
        self.update.pack(anchor="w", pady=5)
        self.hint(self.online, "Папка для установки версий")
        row = self.row(self.online)
        self.parent = tk.StringVar(value=app.engine_settings.get("parent", str(lab.ROOT / "engines")))
        ttk.Entry(row, textvariable=self.parent, state="readonly").pack(side="left", expand=True, fill="x")
        self.button(row, "Обзор…", self.choose_parent)
        self.hint(self.online, "В каждой папке basalt-v… будет своё окружение Python. "
                  "Недостающие CUDA 13 и cuBLAS установятся локально из PyPI. Драйвер устанавливается отдельно.")
        row = self.row(self.online)
        self.button(row, "Скачать и установить", self.install, True)
        self.button(row, "Из архива этой версии…", lambda: self.install(True))

        self.hint(self.local, "Выберите установленный движок для проверки, восстановления или возврата к прежней версии.")
        row = self.row(self.local)
        self.paths = self.combo(row, 45)
        self.paths.bind("<<ComboboxSelected>>", self.inspect)
        self.button(row, "Обзор…", self.browse)
        row = self.row(self.local)
        self.button(row, "Проверить", self.inspect)
        self.button(row, "Установить компоненты", self.repair)
        self.button(row, "Удалить…", self.delete)
        self.button(row, "Использовать", self.use, True)
        self.local_info = ttk.Label(self.local, wraplength=560, style="Hint.TLabel")
        self.local_info.pack(anchor="w", pady=8)
        self.hint(self.local, "Чтобы закрепить движок за выбранной моделью, нажмите «Сохранить профиль» "
                  "в главном окне. Обновление сохраняет прежние версии.")

        self.model_info = ttk.Label(self.model, style="Bold.TLabel", wraplength=560)
        self.model_info.pack(anchor="w", pady=10)
        row = self.row(self.model)
        self.button(row, "Скачать модель…", self.get_model)
        self.button(row, "Выбрать файл…", self.pick_model)
        self.hint(self.model, "На следующем шаге выберите видеокарту, контекст и режим зрения в главном окне. "
                  "Для первой проверки начните с одной карты и 8K. Запуск выполняется вручную.")
        self.button(self.row(self.model), "Перейти к настройкам модели →", self.finish, True)

        self.bar = ttk.Progressbar(box, style="Run.Horizontal.TProgressbar")
        self.bar.pack(fill="x", pady=(12, 4))
        self.state = ttk.Label(box, style="Bold.TLabel", wraplength=570)
        self.state.pack(anchor="w")
        self.log = ScrolledText(box, width=74, height=5, background="#14262e", foreground="#e0efed",
                                relief="flat", font=(MONO, SIZE-1), state="disabled", wrap="word")
        self.log.pack(fill="both", pady=8)
        footer = self.row(box)
        self.button(footer, "Сохранить журнал…", self.save_log)
        self.dismiss = ttk.Button(footer, text="Закрыть", command=self.close)
        self.dismiss.pack(side="right")
        self.stop = ttk.Button(footer, text="Отменить", command=self.cancel.set, state="disabled")
        self.stop.pack(side="right", padx=8)
        self.refresh(app.engine.get())
        self.tabs.select(self.pc if wizard else self.local)
        w.update_idletasks()
        x = max(0, app.root.winfo_rootx() + (app.root.winfo_width()-w.winfo_reqwidth())//2)
        y = max(0, min(w.winfo_screenheight()-w.winfo_reqheight()-70, app.root.winfo_rooty()))
        w.geometry(f"+{x}+{y}")
        w.deiconify()
        w.grab_set()
        self.inspect()

    def tab(self, title):
        page = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(page, text=title)
        return page

    def row(self, parent):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=5)
        return frame

    def button(self, parent, text, action, accent=False):
        widget = ttk.Button(parent, text=text, command=action, style="Run.TButton" if accent else "TButton")
        widget.pack(side="left", padx=(0, 6))
        self.buttons.append((widget, "normal"))

    def combo(self, parent, width):
        box = ttk.Combobox(parent, width=width, state="readonly")
        box.pack(side="left", padx=(0, 6), fill="x", expand=True)
        self.buttons.append((box, "readonly"))
        return box

    def hint(self, parent, text):
        ttk.Label(parent, text=text, style="Hint.TLabel", wraplength=565).pack(anchor="w", pady=3)

    def write(self, text, error=False):
        self.state.configure(text=text[:180], foreground="#ac393e" if error else "#086454")
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def refresh(self, selected):
        active = self.app.engine.get()
        version = compatibility.folder_version(active) if (Path(active)/native.BINARY).is_file() else "не выбран"
        self.current.configure(text=f"Активный движок · {version}")
        paths = list(self.app.engine_paths())
        for path in (selected, active):
            if path and (Path(path)/native.BINARY).is_file() and str(path) not in paths:
                paths.insert(0, str(path))
        self.paths.configure(values=paths)
        self.paths.set(str(selected) if str(selected) in paths else next(iter(paths), ""))
        self.model_info.configure(text=self.app.model.get())

    def work(self, text, fn, done):
        if self.busy:
            return
        self.busy = True
        self.cancel.clear()
        self.done = done
        self.write(text)
        for widget, _ in self.buttons:
            widget.configure(state="disabled")
        self.stop.configure(state="normal")
        self.bar.configure(mode="indeterminate")
        self.bar.start(14)

        def worker():
            try:
                result = fn()
                self.events.put(("done", result))
            except Exception as exc:
                self.events.put(("error", "Операция отменена." if isinstance(exc, em.Cancelled) else str(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self.window.after(80, self.poll)

    def report(self, text, percent):
        self.events.put(("progress", (text, percent)))

    def poll(self):
        while not self.events.empty():
            kind, data = self.events.get_nowait()
            if kind == "progress":
                text, percent = data
                if percent is not None:
                    self.bar.stop()
                    self.bar.configure(mode="determinate", value=percent)
                self.write(text)
                continue
            self.busy = False
            self.bar.stop()
            self.bar.configure(mode="determinate", value=100 if kind == "done" else 0)
            for widget, mode in self.buttons:
                widget.configure(state=mode)
            self.stop.configure(state="disabled")
            if self.closing:
                self.window.destroy()
                return
            if self.cancel.is_set():
                self.refresh(self.paths.get())
                self.write("Операция отменена. Для продолжения проверьте вкладку «Версии».")
                return
            if kind == "error":
                self.refresh(self.paths.get())
                self.write(data, True)
                return
            try:
                self.done(data)
            except (ValueError, OSError) as exc:
                self.write(str(exc), True)
            return
        self.window.after(80, self.poll)

    def inspect(self, *_):
        engine = Path(self.paths.get() or self.app.engine.get() or lab.ROOT/"engines")
        self.work("Проверка компьютера и компонентов…", lambda: em.inspect(engine), self.show_info)

    def show_info(self, info):
        for widget in self.details.winfo_children():
            widget.destroy()
        for ok, text in info:
            ttk.Label(self.details, text=("✓   " if ok else "•   ") + text, wraplength=560,
                      foreground="#086454" if ok else "#955408").pack(anchor="w", pady=1)
        missing = [line for ok, line in info if not ok]
        self.local_info.configure(text=" · ".join(missing) or "Все компоненты найдены.")
        self.write("Проверка завершена. " + ("См. вкладку «Компьютер»." if missing else "Все компоненты найдены."))

    def fetch(self):
        self.tabs.select(self.online)
        self.work("Запрос релизов GitHub…", em.releases, self.show_releases)

    def show_releases(self, items):
        self.items = {r.version: r for r in items}
        self.release.configure(values=tuple(self.items))
        self.release.current(0)
        latest = items[0].version
        active = Path(self.app.engine.get())
        version = compatibility.folder_version(active) if (active / native.BINARY).is_file() else "unknown"
        label = "Доступна версия" if version == "unknown" else (
            "Есть обновление" if em.version_key(latest) > em.version_key(version) else "Обновление не требуется")
        self.update.configure(text=f"{label} · последний выпуск {latest}")
        self.write(f"Найдено версий {native.SYSTEM} с SHA-256 · {len(items)}")

    def notes(self):
        version = self.release.get()
        webbrowser.open(em.REPO + "/releases" + ("/tag/v" + version if version in self.items else ""))

    def choose_parent(self):
        path = filedialog.askdirectory(parent=self.window, title="Папка для версий Basalt")
        if path:
            self.parent.set(str(Path(path)))

    def browse(self):
        path = filedialog.askdirectory(parent=self.window, title=f"Папка с {native.BINARY}")
        if path:
            if not (Path(path) / native.BINARY).is_file():
                self.write(f"Нет {native.BINARY} в выбранной папке.", True)
                return
            self.refresh(Path(path))
            self.inspect()

    def install(self, from_file=False):
        item = self.items.get(self.release.get())
        if not item:
            self.fetch()
            return
        base = Path(self.parent.get()).resolve()
        target = base / item.name
        if target.exists():
            self.refresh(target)
            self.tabs.select(self.local)
            self.write("Папка уже существует. Проверьте её или нажмите «Установить компоненты».", True)
            return
        local = None
        if from_file:
            name = filedialog.askopenfilename(parent=self.window, filetypes=[("Архив Basalt", "*" + native.ARCHIVE)])
            if not name:
                return
            local = Path(name)
        source = str(local) if local else f"GitHub ({item.size/em.MIB:.1f} МиБ)"
        question = (f"Установить Basalt {item.version} из {source} в\n{target}\n\n"
                    "Установить пакеты из PyPI, включая CUDA 13 и cuBLAS, если их нет, и проверить версию?")
        if item.version not in compatibility.VERSIONS:
            question += "\n\nСовместимость этой версии с моделями в Test AI Lab ещё не проверена."
        if not messagebox.askyesno("Установка Basalt", question, parent=self.window):
            return
        try:
            self.app.remember_parent(base)
        except OSError as exc:
            self.write(str(exc), True)
            return

        def task():
            with em.exclusive():
                return em.install(item, base, self.cancel, self.report, local)
        self.work(f"Установка {item.name}…", task, self.installed)

    def selected(self):
        if not self.paths.get():
            self.write("Сначала выберите папку или установите движок.", True)
            return None
        return Path(self.paths.get()).resolve()

    def repair(self):
        path = self.selected()
        if not path or not messagebox.askyesno("Компоненты Basalt",
                f"Доверяете сборке в {path}?\n\nПрограмма запустит Python и {native.BINARY} --version, "
                "установит зависимости из PyPI в .venv и при необходимости добавит CUDA 13 и cuBLAS.",
                parent=self.window):
            return

        def task():
            with em.exclusive():
                expected = compatibility.folder_version(path) if em.managed(path) else None
                return em.setup(path, self.cancel, self.report, expected)
        self.work("Проверка и восстановление окружения…", task, self.installed)

    def installed(self, path):
        self.refresh(path)
        self.tabs.select(self.local)
        if not (Path(self.app.engine.get()) / native.BINARY).is_file():
            self.use()
        else:
            self.write("Установка завершена. Для переключения нажмите «Использовать».")

    def use(self):
        path = self.selected()
        if not path or not (path / native.BINARY).is_file():
            return
        try:
            self.app.activate_engine(path)
        except OSError as exc:
            self.write(str(exc), True)
            return
        self.refresh(path)
        self.tabs.select(self.model)
        self.write(f"Выбран {path.name}. Запуск модели вручную.")
        self.inspect()

    def delete(self):
        path = self.selected()
        if not path:
            return
        if not em.managed(path):
            self.write("Удалять можно только версии, установленные через Test AI Lab.", True)
            return
        if not messagebox.askyesno("Удалить Basalt", f"Удалить папку целиком со всеми файлами?\n{path}",
                                   parent=self.window, default="no"):
            return
        protected = [lab.ROOT, self.app.engine.get(), self.app.engine_settings.get("active"),
                     *(p.get("engine") for p in self.app.profiles.values()),
                     *(p.get("engine") for p in self.app.drafts.values())]
        try:
            with em.exclusive():
                em.remove(path, protected)
            self.refresh(self.app.engine.get())
            self.write("Версия удалена.")
        except (ValueError, OSError, RuntimeError) as exc:
            self.write(str(exc), True)

    def driver(self):
        name = filedialog.askopenfilename(parent=self.window, title="Официальный установщик драйвера NVIDIA",
                                          filetypes=[("Установщик NVIDIA", "*.exe")])
        if name and messagebox.askyesno("Драйвер NVIDIA", f"Проверить подпись и запустить установщик?\n{name}\n"
                                       "Windows может запросить права администратора и перезагрузку.",
                                       parent=self.window, default="no"):
            self.work("Проверка подписи NVIDIA…", lambda: verify_driver(Path(name)), self.start_driver)

    def start_driver(self, path):
        os.startfile(path)
        self.write("Завершите установку драйвера и перезапустите Test AI Lab.")

    def get_model(self):
        self.child = DownloadDialog(self.window, self.app.models.get(), self.app.use_download)
        self.window.wait_window(self.child.window)
        self.child = None
        self.window.grab_set()
        self.refresh(self.app.engine.get())

    def pick_model(self):
        name = filedialog.askopenfilename(parent=self.window, filetypes=[("Модели Basalt", "*.basalt")])
        if name:
            path = Path(name)
            self.app.models.set(str(path.parent))
            self.app.scan()
            for label, file in self.app.model_paths.items():
                if file == path.name:
                    self.app.model.set(label)
                    self.app.select_model()
                    break
            self.refresh(self.app.engine.get())

    def finish(self):
        if not (Path(self.app.engine.get()) / native.BINARY).is_file():
            self.tabs.select(self.online)
            self.write("Установите движок или выберите существующий на вкладке «Версии».", True)
        elif not self.app.current_key:
            self.write("Выберите или скачайте модель.", True)
        else:
            self.app.write("Проверьте параметры модели и нажмите «Запустить модель», когда будете готовы.")
            self.close()

    def save_log(self):
        name = filedialog.asksaveasfilename(parent=self.window, defaultextension=".log",
                                             initialfile="basalt-install.log")
        if name:
            try:
                Path(name).write_text(self.log.get("1.0", "end"), encoding="utf-8")
            except OSError as exc:
                self.write(str(exc), True)

    def close(self):
        if self.child:
            self.child.close()
        elif self.busy:
            self.cancel.set()
            self.closing = True
            self.write("Остановка…")
        else:
            self.window.destroy()
