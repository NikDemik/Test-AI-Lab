"""Shared typography, navigation, and scrolling for the desktop launcher."""
import tkinter as tk
from tkinter import ttk
from platform_tools import WINDOWS, SYSTEM

FONT = "Segoe UI" if WINDOWS else "DejaVu Sans"
MONO = "Consolas" if WINDOWS else "DejaVu Sans Mono"
SIZE = 10 if WINDOWS else 9
ACCENT, INK, SOFT, EDGE = "#087366", "#192c3c", "#53697a", "#d4dfe6"
NAV, CANVAS = "#142635", "#eff4f7"


def style_window(root):
    root.configure(bg=CANVAS)
    scale = root.winfo_fpixels("1i") / 96
    width = min(round(1130*scale), root.winfo_screenwidth()-32)
    height = min(round(800*scale), root.winfo_screenheight()-96)
    root.minsize(min(width, round(980*scale)), min(height, round(590*scale)))
    root.geometry(f"{width}x{height}")
    font = (FONT, SIZE)
    root.option_add("*TCombobox*Listbox.font", font)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", font=font, foreground=INK, background="white", bordercolor=EDGE)
    style.configure("TLabel", background="white")
    style.configure("Hint.TLabel", foreground=SOFT, font=(FONT, SIZE-1))
    style.configure("Bold.TLabel", font=(FONT, SIZE, "bold"))
    style.configure("Title.TLabel", font=(FONT, 18, "bold"), background=CANVAS)
    style.configure("Caption.TLabel", font=(FONT, SIZE), foreground=SOFT, background=CANVAS)
    style.configure("Page.TFrame", background=CANVAS)
    style.configure("TNotebook.Tab", padding=(12, 6), font=(FONT, SIZE, "bold"))
    style.map("TNotebook.Tab", background=[("selected", "#dcf4ea")], foreground=[("selected", ACCENT)])
    style.layout("Workspace.TNotebook.Tab", [])
    style.configure("Workspace.TNotebook", borderwidth=0, tabmargins=0, background="white")
    style.configure("Treeview", rowheight=round(29*scale))
    style.configure("Treeview.Heading", font=(FONT, SIZE, "bold"), background="#e5edf1")
    style.map("Treeview", background=[("selected", ACCENT)])
    style.configure("TCheckbutton", padding=(0, 4), indicatorbackground="white", indicatormargin=6)
    style.configure("Decode.TCheckbutton", padding=(0, 2), indicatormargin=4)
    style.map("TCheckbutton", background=[("active", "white")],
              indicatorbackground=[("selected", ACCENT)], indicatorforeground=[("selected", "white")])
    for kind in ("TCombobox", "TEntry"):
        style.configure(kind, padding=7, lightcolor="white", darkcolor="white", arrowsize=14,
                        fieldbackground="white", arrowcolor=SOFT)
        style.map(kind, fieldbackground=[("disabled", "#f3f6f7"), ("readonly", "white")],
                  foreground=[("disabled", "#687987")], bordercolor=[("focus", ACCENT)])
    style.configure("Task.Toolbutton", font=(FONT, SIZE), padding=(12, 8), anchor="center",
                    foreground=INK, background="#f1f5f8", borderwidth=0, relief="flat")
    style.map("Task.Toolbutton", background=[("selected", "#cff1e7"), ("active", "#e0e9f0")],
              foreground=[("selected", "#075c50")], relief=[("selected", "flat"), ("active", "flat")])
    style.configure("TButton", font=font, padding=(12, 6), borderwidth=1,
                    background="#f5f8fa", darkcolor=EDGE, lightcolor=EDGE, relief="flat")
    style.map("TButton", background=[("active", "#e7eff0")])
    for name, normal, hover in (("Run", ACCENT, "#064b41"), ("Stop", "#ac393e", "#8a242b")):
        style.configure(name + ".TButton", font=(FONT, SIZE, "bold"), foreground="white", background=normal,
                        bordercolor=normal, darkcolor=normal, lightcolor=normal, padding=(17, 9))
        style.map(name + ".TButton", background=[("disabled", "#617d80"), ("active", hover)],
                  foreground=[("disabled", "#ffffff")])
    style.configure("Run.Horizontal.TProgressbar", background=ACCENT, troughcolor="#e5eeec",
                    borderwidth=0, darkcolor=ACCENT, lightcolor=ACCENT)


class Navigation(tk.Frame):
    def __init__(self, app, version, ram):
        super().__init__(app.root, bg=NAV, padx=12, pady=20)
        brand = tk.Frame(self, bg=NAV)
        brand.pack(fill="x", padx=6, pady=(0, 24))
        logo = tk.Canvas(brand, width=34, height=36, highlightthickness=0, bg=NAV)
        logo.pack(side="left")
        for y, color in [(20, "#269184"), (13, "#41bcaa"), (6, "#83f2cf")]:
            logo.create_polygon(1, y+5, 17, y-2, 33, y+5, 17, y+12, fill=color, outline=NAV)
        tk.Label(brand, text="Test AI Lab", font=(FONT, 14, "bold"), bg=NAV,
                 fg="white").pack(side="left", padx=(6, 0))

        def caption(text):
            tk.Label(self, text=text, fg="#9eb7c6", bg=NAV, font=(FONT, SIZE-2, "bold")).pack(
                anchor="w", padx=10, pady=(14, 6))

        def button(text, fn):
            btn = tk.Button(self, text=text, command=fn, relief="flat", borderwidth=0,
                            font=(FONT, SIZE), bg=NAV, fg="#edf4f8", activebackground="#264355",
                            activeforeground="white", disabledforeground="#8499a8", cursor="hand2",
                            highlightthickness=0, anchor="w", padx=12, pady=10)
            btn.pack(fill="x", pady=2)
            btn.bind("<Enter>", lambda _: btn.configure(bg="#264355") if btn.cget("bg") == NAV else None)
            btn.bind("<Leave>", lambda _: btn.configure(bg=NAV) if btn.cget("bg") == "#264355" else None)
            return btn

        caption("РАБОТА")
        self.items = [button(label, lambda i=i: app.tabs.select(i))
                      for i, label in enumerate(("Запуск модели", "Тест Decode", "Сравнение"))]
        caption("БИБЛИОТЕКА")
        app.get_model = app.field(button("Скачать модель…", app.download))
        app.manage = app.field(button("Управление Basalt…", app.manage_engine))
        app.output = button("Результаты", app.open_folder)
        tk.Label(self, text=f"{SYSTEM}    /    v{version}", bg=NAV, fg="#abc2d0",
                 font=(FONT, SIZE-1)).pack(side="bottom", anchor="w", padx=10)
        tk.Label(self, text=f"ОЗУ   {ram} ГиБ", bg=NAV, fg="white",
                 font=(FONT, SIZE)).pack(side="bottom", anchor="w", padx=10, pady=4)

    def select(self, index):
        for i, btn in enumerate(self.items):
            btn.configure(bg="#22534f" if i == index else NAV,
                          fg="#9bffdf" if i == index else "#edf4f8")


class Viewport(tk.Canvas):
    """Keep the action bar reachable even when the form exceeds the screen."""
    def __init__(self, parent):
        super().__init__(parent, bg=CANVAS, highlightthickness=0, width=1, height=1)
        self.scroll = ttk.Scrollbar(parent, command=self.yview)
        self.configure(yscrollcommand=self.scroll.set)
        self.page = ttk.Frame(self, style="Page.TFrame", padding=(20, 14, 20, 12))
        self.item = self.create_window(0, 0, anchor="nw", window=self.page)
        self.bind("<Configure>", self.resize)
        self.page.bind("<Configure>", self.resize)
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.winfo_toplevel().bind(event, self.wheel, add="+")

    def resize(self, _):
        height = max(self.winfo_height(), self.page.winfo_reqheight())
        self.itemconfigure(self.item, width=self.winfo_width(), height=height)
        self.configure(scrollregion=(0, 0, self.winfo_width(), height))
        if height > self.winfo_height():
            self.scroll.pack(side="right", fill="y", before=self)
        else:
            self.scroll.pack_forget()

    def wheel(self, event):
        if not str(event.widget).startswith(str(self.page)) or isinstance(
                event.widget, (tk.Text, ttk.Combobox, ttk.Treeview)):
            return
        if self.yview() != (0.0, 1.0):
            self.yview_scroll(-1 if event.num == 4 or event.delta > 0 else 1, "units")
