"""Read a completed benchmark's overall_summary.json and show its individual cases."""
import json
import tkinter as tk
from ui import FONT, SIZE
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from benchmark_log import context_error


def read_summary(path):
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    levels = report.get("levels") if isinstance(report, dict) else None
    if not isinstance(levels, list) or not levels:
        raise ValueError("В отчёте нет уровней контекста.")
    for level in levels:
        cases = level.get("cases") if isinstance(level, dict) else None
        if not isinstance(cases, list) or not cases or not all(isinstance(c, dict) for c in cases):
            raise ValueError("В отчёте нет корректного списка заданий.")
    return report


def number(value, digits=0):
    if not isinstance(value, (int, float)):
        return "—"
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def outcome(case):
    if case.get("error"):
        return "Ошибка"
    if case.get("finish_reason") == "length":
        return "Обрезан"
    if case.get("exact_match") is None:
        return "Без эталона"
    return "Верно" if case["exact_match"] else "Неверно"


def summary_lines(level):
    cases = level["cases"]
    scored = level.get("cases_scored", sum(c.get("exact_match") is not None for c in cases))
    passed = level.get("passed", sum(c.get("exact_match") is True for c in cases))
    score = "Нет оценённых ответов"
    if isinstance(scored, int) and scored > 0 and isinstance(passed, int):
        score = f"Верно {passed} из {scored}  ·  {number(100 * passed / scored, 1)} %"
    groups = level.get("by_group")
    if isinstance(groups, dict):
        for name, result in groups.items():
            if isinstance(result, dict):
                score += f"     {name}  {number(result.get('passed'))}/{number(result.get('total'))}"
    errors = level.get("errors", sum(bool(c.get("error")) for c in cases))
    cut = level.get("truncated", sum(c.get("finish_reason") == "length" for c in cases))
    score += f"     Ошибок  {number(errors)}     Обрезано  {number(cut)}"
    perf = level.get("performance")

    def median(key, digits):
        stat = perf.get(key) if isinstance(perf, dict) else None
        return number(stat.get("median"), digits) if isinstance(stat, dict) else "—"

    speed = (f"Медианы     Ввод  {median('prefill_tok_s', 1)} ток/с     "
             f"Первый токен  {median('ttft_s', 2)} с     Генерация  {median('decode_tok_s', 1)} ток/с")
    return score, speed


class BenchmarkResults(tk.Toplevel):
    def __init__(self, parent, report, *, failed=False):
        super().__init__(parent)
        self.title("Результаты бенчмарка · Test AI Lab")
        self.bind("<Escape>", lambda event: self.destroy())
        self.levels = report["levels"]
        scale = self.winfo_fpixels("1i") / 96
        self.minsize(min(round(700 * scale), self.winfo_screenwidth()), round(420 * scale))
        body = ttk.Frame(self, padding=(18, 14))
        body.pack(fill="both", expand=True)
        header = ttk.Frame(body)
        header.pack(fill="x")
        engine = report.get("engine")
        engine = engine if isinstance(engine, dict) else {}
        model = report.get("model") or engine.get("model") or "Бенчмарк"
        names = [str(level.get("level") or "—") for level in self.levels]
        self.level = ttk.Combobox(header, values=names, width=9, state="readonly")
        self.level.current(0)
        self.level.bind("<<ComboboxSelected>>", self.show_level)
        if len(names) > 1:
            self.level.pack(side="right")
            ttk.Label(header, text="Контекст").pack(side="right", padx=8)
        else:
            ttk.Label(header, text=f"Контекст  {names[0]}", style="Bold.TLabel").pack(side="right")
        ttk.Label(header, text=model, font=(FONT, 14, "bold")).pack(side="left")
        meta = [f"Basalt {engine['version']}" if engine.get("version") else "", engine.get("quant"),
                f"KV {engine['kv']}" if engine.get("kv") else "", report.get("finished_at")]
        ttk.Label(body, text="  ·  ".join(str(s) for s in meta if s), style="Hint.TLabel").pack(anchor="w")
        if failed:
            ttk.Label(body, text="Прогон завершился с ошибкой. Подробности в журнале запуска.",
                      foreground="#ac393e").pack(anchor="w", pady=(6, 0))
        self.score = ttk.Label(body, style="Bold.TLabel", foreground="#086454")
        self.score.pack(anchor="w", pady=(12, 3))
        self.speed = ttk.Label(body, style="Hint.TLabel")
        self.speed.pack(anchor="w", pady=(0, 10))

        footer = ttk.Frame(body)
        footer.pack(side="bottom", fill="x", pady=(10, 0))
        ttk.Label(footer, text="Выберите задание для сравнения ответов", style="Hint.TLabel").pack(side="left")
        ttk.Button(footer, text="Закрыть", command=self.destroy).pack(side="right")
        self.detail = ScrolledText(body, wrap="word", height=5, width=1, padx=10, pady=6,
                                   font=(FONT, SIZE), relief="flat", bg="#f2f6f7", fg="#172b34",
                                   state="disabled")
        self.detail.pack(side="bottom", fill="x", pady=(10, 0))
        panel = ttk.Frame(body)
        panel.pack(fill="both", expand=True)
        columns = (("case_id", "Задание", 96), ("result", "Итог", 116),
                   ("prompt_tokens", "Вход, ток.", 98), ("completion_tokens", "Выход, ток.", 98),
                   ("prefill_tok_s", "Ввод, ток/с", 110), ("ttft_s", "TTFT, с", 84),
                   ("decode_tok_s", "Генерация, ток/с", 138), ("wall_duration_s", "Всего, с", 88))
        style = ttk.Style(self)
        style.configure("Results.Treeview", rowheight=round(27 * scale), background="white", fieldbackground="white")
        style.map("Results.Treeview", background=[("selected", "#086454")], foreground=[("selected", "white")])
        tree = self.table = ttk.Treeview(panel, show="headings", selectmode="browse", style="Results.Treeview",
                                         columns=[c[0] for c in columns], height=12)
        for key, label, width in columns:
            tree.heading(key, text=label)
            tree.column(key, width=round(width * scale), minwidth=round(width * scale), anchor="center")
        for tag, color in (("Верно", "#eaf7f1"), ("Неверно", "#fff1ea"), ("Обрезан", "#fff4d6"),
                           ("Ошибка", "#ffe4e4")):
            tree.tag_configure(tag, background=color)
        y = ttk.Scrollbar(panel, orient="vertical", command=tree.yview)
        x = ttk.Scrollbar(panel, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=y.set, xscrollcommand=x.set)
        x.pack(side="bottom", fill="x")
        y.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)
        tree.bind("<<TreeviewSelect>>", self.show_case)
        self.show_level()
        width = min(round(920 * scale), self.winfo_screenwidth() - 48)
        height = min(round(692 * scale), self.winfo_screenheight() - 96)
        self.geometry(f"{width}x{height}")

    def show_level(self, event=None):
        level = self.levels[self.level.current()]
        score, speed = summary_lines(level)
        self.score.configure(text=score)
        self.speed.configure(text=speed)
        self.cases = level["cases"]
        tree = self.table
        tree.delete(*tree.get_children())
        for i, case in enumerate(self.cases):
            result = outcome(case)
            tree.insert("", "end", iid=str(i), tags=(result,), values=(
                case.get("case_id") or str(i + 1), result, number(case.get("prompt_tokens")),
                number(case.get("completion_tokens")), number(case.get("prefill_tok_s"), 1),
                number(case.get("ttft_s"), 2), number(case.get("decode_tok_s"), 1),
                number(case.get("wall_duration_s"), 2)))
        tree.selection_set("0")
        tree.focus("0")
        tree.see("0")
        self.show_case()

    def show_case(self, event=None):
        selected = self.table.selection()
        if not selected:
            return
        case = self.cases[int(selected[0])]
        lines = []
        if case.get("error"):
            error = str(case["error"])
            lines.append(context_error(error) or error)
        for label, key in (("Эталон", "expected_answer"), ("Ответ модели", "actual_answer")):
            value = case.get(key)
            lines.append(f"{label}    {value if value is not None else '—'}")
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", "\n".join(lines))
        self.detail.configure(state="disabled")
        self.detail.yview_moveto(0)
