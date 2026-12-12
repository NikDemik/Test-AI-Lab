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


def prepare(bench, prepared, k, cases, url, model):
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
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        tokens = count(text) if text else 0
        n = None
        if not text or tokens > k * 1024 - 128:
            short = (bench / "prompts/short" / path.name).read_text(encoding="utf-8")
            long = (bench / row["file"]).read_text(encoding="utf-8")
            offsets = [float(t) for t in row["record_offsets_percent"].split()]
            text, tokens, n = fit(short, long, offsets, k * 1024, count)
        else:
            originals.extend(r for r in rows if r["file"] == f"prompts/{level}/{path.name}")
        (dest / path.name).write_text(text, encoding="utf-8", newline="\n")
        inputs[case] = {"tokens_estimated": tokens, "filler_lines": n,
                        "sha256": hashlib.sha256(text.encode()).hexdigest()}
        print(f"  {case}: {tokens} токенов" + (" (адаптация)" if n else ""), flush=True)
    if not inputs or (cases and set(inputs) != set(cases)):
        raise ValueError("Проверьте manifest.csv и список заданий")
    with (prepared / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(originals)
    return inputs
