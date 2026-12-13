"""Translate rejected Basalt requests for the live Test AI Lab log."""
import json
import re


def _tokens(n):
    if 11 <= n % 100 <= 14:
        unit = "токенов"
    elif n % 10 == 1:
        unit = "токен"
    elif n % 10 in (2, 3, 4):
        unit = "токена"
    else:
        unit = "токенов"
    return f"{n:,} {unit}".replace(",", " ")


def context_error(error):
    # On a rejected request /metrics can hold a preliminary estimate. Only
    # the engine's rejection gives us the actual token count.
    if not error or "request exceeds the context window" not in error.lower():
        return None
    match = re.search(
        r"prompt \((\d+) tokens?\) (?:leaves no room to answer in the|"
        r"\+ max tokens \((\d+)\) exceeds the) context \((\d+)\)", error, re.I)
    if not match:
        return "Запрос не помещается в контекст. Подробности в results.csv."
    prompt, output, limit = match.groups()
    prompt, limit = int(prompt), int(limit)
    sizes = f"Промпт — {_tokens(prompt)}, лимит — {_tokens(limit)}."
    if prompt > limit:
        return f"Превышен размер контекста. {sizes} Превышение на {_tokens(prompt - limit)}."
    if output:
        return f"В контексте не хватает места для ответа. {sizes} Уменьшите --max-tokens (сейчас {int(output)})."
    return f"В контексте не осталось места для ответа. {sizes}"


def progress_line(line, results_path):
    """The benchmark flushes the case record before printing its progress."""
    match = re.match(r"^(\[\d+/\d+\]\s+(\S+))\s+ERR\s*\|", line)
    if not match:
        return line
    prefix, case = match.groups()
    try:
        with results_path.open(encoding="utf-8") as stream:
            row = next((r for r in map(json.loads, stream) if r.get("case_id") == case), {})
        error = row.get("error")
    except (OSError, ValueError):
        error = None
    detail = context_error(error) or error or "Ошибка запроса. Подробности в results.csv."
    return f"{prefix} ERR | {detail}"
