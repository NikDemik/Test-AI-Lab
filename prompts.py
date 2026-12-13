"""Build one level for the unmodified Russian benchmark. Only filler may change."""
import csv
import hashlib
import shutil
from basalt_host import api


def render(short, long, offsets, n):
    head, body = short.split("<материалы>\n")
    facts, tail = body.split("</материалы>")
    facts = facts.splitlines()
    source = long.split("<материалы>\n")[1].split("</материалы>")[0].splitlines()
    if [line for line in source if line in facts] != facts or len(offsets) != len(facts):
        raise ValueError("Разметка 256K не соответствует short")
    neutral = [line for line in source if line not in facts]
    lines = (neutral * (1 + n // len(neutral)))[:n]
    for i, (pos, fact) in enumerate(zip(offsets, facts)):
        lines.insert(round(pos * n / 100) + i, fact)
    return head + "<материалы>\n" + "\n".join(lines) + "\n</материалы>" + tail


def fit(short, long, offsets, window, count):
    target = window - 512
    # A first estimate for the bundled Russian filler, corrected by Basalt's tokenizer.
    n = max(1, round((target - 160) / 27))
    for _ in range(6):
        text = render(short, long, offsets, n)
        actual = count(text)
        if abs(actual - target) <= 64:
            return text, actual, n
        n = max(1, round(n * target / actual))
    raise RuntimeError(f"Длина промпта {actual} не соответствует цели {target}")


def check_originals(bench, k, cases):
    """Fail before loading the model if the requested original files are unavailable."""
    names = cases or [p.stem for p in (bench / "prompts/short").glob("*.txt")]
    for case in sorted(names):
        path = bench / "prompts" / f"{k}K" / (case + ".txt")
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Нет исходного промпта {path}. Выберите другое окно или включите «Адаптация».")


def prepare(bench, prepared, k, cases, url, model, *, adapt=True):
    def count(text):
        body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 128}
        return api(url, "/v1/messages/count_tokens", body, timeout=180)["input_tokens"]

    level = f"{k}K"
    dest = prepared / "prompts" / level
    dest.mkdir(parents=True)
    shutil.copyfile(bench / "answers.json", prepared / "answers.json")
    with (bench / "manifest.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    originals = []
    inputs = {}
    for row in rows:
        case = row["case_id"]
        if not row["file"].startswith("prompts/256K/") or (cases and case not in cases):
            continue
        path = bench / "prompts" / level / (case + ".txt")
        # Preserve source bytes unless a new prompt is actually needed.
        raw = path.read_bytes() if not adapt or path.is_file() else b""
        tokens = None
        n = None
        if adapt and raw:
            # Match the benchmark reader's universal newline handling.
            tokens = count(raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n"))
        if adapt and (not raw or tokens > k * 1024 - 128):
            short = (bench / "prompts/short" / path.name).read_text(encoding="utf-8")
            long = (bench / row["file"]).read_text(encoding="utf-8")
            offsets = [float(t) for t in row["record_offsets_percent"].split()]
            text, tokens, n = fit(short, long, offsets, k * 1024, count)
            raw = text.encode("utf-8")
        else:
            originals.extend(r for r in rows if r["file"] == f"prompts/{level}/{path.name}")
        (dest / path.name).write_bytes(raw)
        inputs[case] = {"tokens_estimated": tokens, "filler_lines": n,
                        "sha256": hashlib.sha256(raw).hexdigest()}
        detail = f"{tokens} токенов" if adapt else f"исходный файл {level}/{path.name}"
        print(f"  {case}: {detail}" + (" (адаптация)" if n else ""), flush=True)
    if not inputs or (cases and set(inputs) != set(cases)):
        raise ValueError("Проверьте manifest.csv и список заданий")
    with (prepared / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(originals)
    return inputs
