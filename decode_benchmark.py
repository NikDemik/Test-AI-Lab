"""Decode series for one Basalt pack. Planning is offline and shared by Tk and CLI."""
import csv
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import json
import math
import re
from statistics import median
import time

import compatibility as compat
from basalt_host import api
from placement import record, snapshot

TASKS = {
    "story": "Напиши приключенческий роман о первой экспедиции к подлёдному океану Европы. "
             "Двадцать глав по 2000 слов, со сценами и диалогами. Начни с первой главы, без плана.",
    "code": "Реализуй на Python полноценную библиотеку для анализа временных рядов с CLI, "
            "проверкой данных, статистикой, экспортом, документацией и 50 тестами. "
            "Приведи все исходники целиком, начни с кода.",
    "logic": "Составь учебник из 100 разных задач по комбинаторике от простых до олимпиадных. "
             "Для каждой приведи подробное решение двумя способами и проверку результата.",
    "json": "Верни JSON-массив из 500 разных вымышленных городов. Для каждого укажи название, "
            "координаты, население, климат и пять достопримечательностей с описанием.",
}
CHOICES = {
    "modes": ("gpu0", "gpu1", "peer", "split", "tensor"),
    "kv": compat.KV_FORMATS,
    "effort": ("none", "low", "medium", "high", "max"),
    "spec": ("off", "auto"),
    "ple": ("auto", "direct", "ram"),
    "tasks": tuple(TASKS),
    "prefix": ("new", "repeat"),
}


def defaults(kv="int8"):
    return dict(windows="8K", inputs="4096", outputs="2048", repeats="5", warmup="256",
                budget="auto", modes="gpu0", kv=kv, effort="none", spec="off", ple="auto", tasks="story",
                prefix="new")


def number(value, label, low, high):
    if not re.fullmatch(r"[0-9]{1,9}", value) or not low <= int(value) <= high:
        raise ValueError(f"{label} · допустимо от {low} до {high}")
    return int(value)


def tokens(value, label, minimum):
    factor = {"k": 1024, "к": 1024, "m": 1048576, "м": 1048576}.get(value[-1], 1)
    return number(value[:-1] if factor > 1 else value, label, math.ceil(minimum / factor),
                  4194304 // factor) * factor


@dataclass(frozen=True)
class Config:
    mode: str
    window: int
    kv: str
    effort: str
    spec: str
    budget: str
    ple: str

    def apply(self, cfg):
        cfg["models"][0]["reasoning-effort"] = self.effort
        if self.spec == "off":
            cfg["engine"]["spec"] = 0
            if compat.identify(cfg["models"][0]["model"]).family not in (compat.MUSE, compat.MISTRAL):
                cfg["engine"]["suffix-draft"] = 0
        if self.budget != "auto":
            cfg["engine"]["resident-budget-gib"] = int(self.budget)
        if self.ple != "auto":
            cfg["engine"]["ple-io"] = self.ple

    def label(self):
        return (f"{self.mode} · {self.window // 1024}K · {self.kv} · {self.effort} · "
                f"spec {self.spec} · RAM {self.budget} · PLE {self.ple}")


@dataclass(frozen=True)
class Case:
    target: int
    output: int
    task: str
    prefix: str = "new"


@dataclass
class Plan:
    groups: dict
    repeats: int
    warmup: int
    skipped: list
    warnings: list

    @property
    def measurements(self):
        return sum(map(len, self.groups.values())) * self.repeats

    def headline(self):
        return (f"Загрузок модели  {len(self.groups)}     Замеров  {self.measurements}     "
                f"Пропущено сочетаний  {len(self.skipped)}")


def exclusion(config, model, version, cards, devices):
    c = config
    count = 2 if c.mode in ("peer", "split", "tensor") else 1
    if cards < count or (c.mode == "gpu1" and cards < 2):
        return "Выбранная GPU недоступна.", ""
    result = compat.check(model, version, count, c.mode, c.kv, c.window,
                          ple_io=None if c.ple == "auto" else c.ple, cards=devices[:count])
    if result.error:
        return result.error, ""
    family = model.family
    if family in (compat.Q36, compat.DENSE) and c.window > 262144:
        return "Свыше 256K нужна отдельная настройка RoPE.", ""
    if version == "0.8.0" and family in ("Hy4", "DeepSeek", "ERNIE") and c.mode == "split":
        return "Выберите Peer или одну GPU.", ""
    if c.ple != "auto" and family and family not in compat.PLE_FAMILIES:
        return "Для этой модели выберите PLE auto.", ""
    if c.budget != "auto" and family in (compat.DENSE, compat.GEMMA, compat.MUSE):
        return "Для этой модели управление бюджетом экспертов недоступно. Выберите auto.", ""
    warning = result.warning
    if family in (compat.MUSE, compat.MISTRAL) and c.effort == "none":
        warning += f" У {family} none соответствует low, размышление полностью не отключается."
    if family == compat.MISTRAL and c.effort == "medium":
        warning += " У Mistral 5 Nano medium соответствует high."
    if family == compat.MUSE and c.effort == "max":
        warning += " У Muse Glimmer max соответствует xhigh."
    if family == compat.GEMMA and c.effort != "none":
        warning += " У Gemma 4 уровни размышления означают включение одного режима."
    if family == compat.Q4 and c.effort in ("low", "medium", "high"):
        warning += " Qwen4 объединяет low, medium и high в один режим."
    return "", warning.strip()


def plan(settings, path, version, cards, *, devices=()):
    model = compat.identify(path)
    values = defaults(compat.check(model, version, 1, "gpu0").formats[0])
    if not isinstance(settings, dict) or settings.keys() - values.keys():
        raise ValueError("Проверьте имена полей Decode.")
    values.update(settings)
    parsed = {}
    for key, raw in values.items():
        if not isinstance(raw, str) or not raw.strip(" \t,;"):
            raise ValueError("Укажите хотя бы одно значение · " + key)
        items = re.split(r"[\s,;]+", raw.strip(" \t,;").lower())
        if key in CHOICES:
            if set(items) - set(CHOICES[key]):
                raise ValueError(f"{key} · выберите из {', '.join(CHOICES[key])}")
        elif key == "budget":
            items = ["auto" if s == "auto" else str(number(s, "ОЗУ экспертов, ГиБ", 1, 65536)) for s in items]
        elif key in ("repeats", "warmup"):
            parsed[key] = number(raw.strip(), "Повторы" if key == "repeats" else "Прогрев",
                                 1 if key == "repeats" else 0, 100 if key == "repeats" else 65536)
            continue
        else:
            label, low = {"windows": ("Окно", 1024), "inputs": ("Вход", 256), "outputs": ("Выход", 2)}[key]
            items = [tokens(s, label, low) for s in items]
            if key == "windows" and any(n % 1024 for n in items):
                raise ValueError("Окно должно быть кратно 1024. Например, 8K.")
        parsed[key] = list(dict.fromkeys(items))
    if math.prod(len(v) for v in parsed.values() if isinstance(v, list)) > 10000:
        raise ValueError("Больше 10 000 сочетаний. Разделите перебор на несколько серий.")
    result = Plan({}, parsed["repeats"], parsed["warmup"], [], [])
    axes = ("modes", "windows", "kv", "effort", "spec", "budget", "ple")
    for parts in product(*(parsed[k] for k in axes)):
        config = Config(*parts)
        error, warning = exclusion(config, model, version, cards, devices)
        if warning and warning not in result.warnings:
            result.warnings.append(warning)
        for case in product(parsed["inputs"], parsed["outputs"], parsed["tasks"], parsed["prefix"]):
            trial = Case(*case)
            reason = error
            if not reason and trial.target + trial.output > config.window:
                reason = "Вход и ответ не помещаются в окно."
            if not reason and result.warmup + 256 > config.window:
                reason = "Уменьшите прогрев."
            if reason:
                result.skipped.append(f"{config.label()} · {trial.target} → {trial.output} · "
                                      f"{trial.task} · {trial.prefix} · {reason}")
            else:
                result.groups.setdefault(config, []).append(trial)
    return result

def prompt(case, count, repeat=0):
    """Fit the rendered message to the requested input, leaving the full answer budget."""
    # Put the varying part first so only the chat template can share a long prefix.
    code = hashlib.sha256(f"{case}:{repeat}".encode()).hexdigest()[:12]
    head = f"{code} · Справочный архив (его содержание в ответе не пересказывай).\n"
    tail = "\nКонец архива. Новое задание.\n" + TASKS[case.task]
    base = count(head + tail)
    if base > case.target:
        raise ValueError(f"Для задания нужно не менее {base} токенов входа.")
    if case.target - base <= 8:
        return head + tail
    # Vary record identifiers so the padding is not a single repeated token sequence.
    data = ""
    size = (case.target - base) * 2
    block = "Запись {:08d}. Ветер умеренный, измерения приняты в архив.\n"
    width = len(block.format(0))
    for _ in range(10):
        if size > len(data):
            if size > case.target * 12:
                break
            start = len(data) // width
            data += "".join(block.format(i) for i in range(start, size // width + 1))
        text = head + data[:size] + tail
        actual = count(text)
        if 0 <= case.target - actual <= 8:
            return text
        diff = case.target - actual - 4
        size = max(0, size + round(diff * size / max(1, actual - base)))
    raise ValueError(f"Токенизатор не смог подобрать вход {case.target}.")


def messages(text):
    return [{"role": "user", "content": text}]


def request_metrics(url, before):
    seen = {r.get("id") for r in before.get("requests", [])}
    for attempt in range(4):
        if attempt:
            time.sleep(0.1)
        after = api(url, "/metrics", timeout=10)
        fresh = [r for r in after.get("requests", []) if r.get("id") is not None
                 and r["id"] not in seen and r.get("path", "/v1/chat/completions") == "/v1/chat/completions"]
        if fresh:
            # Never attribute an unrelated or ambiguous record to this response.
            return (fresh[0] if len(fresh) == 1 else {}), after
    return {}, after


def measure(reply, req, case, elapsed):
    usage = reply.get("usage") or {}
    timings = reply.get("timings") or {}
    choice = reply["choices"][0]
    n = usage.get("completion_tokens", req.get("output_tokens"))
    actual = usage.get("prompt_tokens", req.get("prompt_tokens"))
    if req.get("output_tokens", n) != n or req.get("prompt_tokens", actual) != actual:
        req = {}
    speed = req.get("decode_tok_s") or timings.get("predicted_per_second")
    finish = choice.get("finish_reason")
    status = "ok"
    if finish not in ("length", "stop"):
        status = "error"
    elif n != case.output:
        status = "short"
    elif not actual or abs(actual - case.target) > 32:
        status = "input_mismatch"
    elif not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0:
        status = "no_speed"
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", req.get("reused"))
    offered = req.get("drafts_offered")
    accepted = req.get("drafts_accepted")
    return dict(status=status, finish=finish, actual=actual, generated=n, cached=cached,
                reasoning=reasoning, visible_chars=len((choice.get("message") or {}).get("content") or ""),
                decode=speed, source="metrics" if req.get("decode_tok_s") else "timings",
                ttft=req.get("ttft_s"), prefill=timings.get("prompt_per_second"),
                wall_s=round(elapsed, 4), request_id=req.get("id"), hit_rate=req.get("hit_rate"),
                acceptance=accepted / offered if offered and accepted is not None else None)


def aggregate(samples, repeats):
    good = [s for s in samples if s["status"] == "ok"]
    row = dict(valid=len(good), repeats=repeats, status="ok" if len(good) == repeats else "partial",
               error=" | ".join(dict.fromkeys(s.get("error") or s["status"] for s in samples if s["status"] != "ok")))
    for name in ("decode", "ttft", "prefill", "reasoning", "actual", "cached", "acceptance", "wall_s",
                 "gpu0_used_gib", "gpu1_used_gib", "system_ram_used_gib", "visible_chars"):
        values = [s[name] for s in good if s.get(name) is not None]
        row[name] = round(median(values), 4) if values else None
        if name == "decode":
            row.update(minimum=min(values, default=None), maximum=max(values, default=None))
    return row


def append_json(path, row):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_rows(path):
    rows = []
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.endswith("\n"):  # process stopped in the middle of a write
                break
            row = json.loads(line)
            required = {"valid", "repeats", "window", "model", "cards", "ram", "version", "series",
                        "group", "error", "status", "task", "output", "decode"}
            if (not isinstance(row, dict) or row.get("format") != "decode-v1"
                    or not required.issubset(row) or not isinstance(row["window"], int)
                    or (row["decode"] is not None and (not isinstance(row["decode"], (int, float))
                        or not math.isfinite(row["decode"]) or row["decode"] <= 0))):
                raise ValueError("Выберите файл decode.jsonl из папки серии.")
            rows.append(row)
    if not rows:
        raise ValueError("В файле нет завершённых строк Decode.")
    return rows


class Series:
    """One append-only report per series, including failed launches."""
    def __init__(self, path, schedule, notify):
        self.path = path
        self.plan = schedule
        self.notify = notify
        self.done = self.failed = 0

    def begin(self, index, config, cases):
        self.index = index
        self.config = config
        self.cases = list(cases)
        print(f"[{index}/{len(self.plan.groups)}] {config.label()}", flush=True)

    def publish(self, row, samples):
        case = self.cases[0]
        summary = aggregate(samples, self.plan.repeats)
        result = dict(format="decode-v1", series=self.path.name, group=self.index,
                      **asdict(self.config), **asdict(case), **summary)
        for key in ("model", "version", "ram", "cards", "folder", "actual_spec", "actual_kv",
                    "live_ram_gib", "ssd_experts_gib", "expert_slots", "load_s"):
            result[key] = row.get(key)
        append_json(self.path / "decode.jsonl", result)
        with (self.path / "decode.csv").open("a", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, result.keys(), delimiter=";")
            if not file.tell():
                writer.writeheader()
            writer.writerow(result)
        self.cases.pop(0)
        self.failed += int(summary["status"] != "ok")
        self.done += self.plan.repeats
        self.notify("decode_row", row=result, done=self.done, total=self.plan.measurements)

    def run(self, url, row, folder, placement, initial, timeout):
        model = row["alias"]
        row["actual_spec"] = initial.get("engine", {}).get("spec")
        row["actual_kv"] = row["kv"]
        if row["kv"] != self.config.kv:
            raise RuntimeError(f"Движок выбрал другой KV-кэш · {row['kv']}")
        if self.config.spec == "off" and row["actual_spec"] not in (0, 1, None):
            raise RuntimeError("Движок не подтвердил отключение спекуляции.")

        def ask(text, limit):
            return api(url, "/v1/chat/completions", dict(model=model, messages=messages(text),
                       temperature=0, seed=42, max_tokens=limit, stream=False), timeout)

        def count(text):
            return api(url, "/v1/messages/count_tokens", dict(model=model, messages=messages(text),
                       max_tokens=1), timeout)["input_tokens"]

        if self.plan.warmup:
            print(f"Прогрев · до {self.plan.warmup} токенов", flush=True)
            ask("Напиши длинную статью об истории мореплавания.", self.plan.warmup)
        while self.cases:
            case = self.cases[0]
            print(f"{case.task} · {case.target} → {case.output}", flush=True)
            samples = []
            try:
                if case.prefix == "repeat":
                    text = prompt(case, count)
                    ask(text, 1)
                for repeat in range(1, self.plan.repeats + 1):
                    self.notify("decode_progress", done=self.done + repeat - 1, total=self.plan.measurements)
                    if case.prefix == "new":
                        text = prompt(case, count, repeat)
                    digest = hashlib.sha256(text.encode()).hexdigest()
                    before = api(url, "/metrics", timeout=10)
                    start = time.monotonic()
                    reply = ask(text, case.output)
                    elapsed = time.monotonic() - start
                    req, metrics = request_metrics(url, before)
                    sample = measure(reply, req, case, elapsed)
                    sample.update(snapshot(metrics), **asdict(case), repeat=repeat, sha256=digest)
                    append_json(folder / "samples.jsonl", sample)
                    samples.append(sample)
                    record(folder, f"{case.task}-{case.target}-{case.output}-{repeat}", metrics, placement)
                    print(f"  {repeat}/{self.plan.repeats} · {sample['generated']} ток. · "
                          f"{sample['decode']} ток/с · {sample['status']}", flush=True)
            except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
                sample = dict(**asdict(case), status="error", error=str(exc)[:500])
                append_json(folder / "samples.jsonl", sample)
                samples.append(sample)
                print(f"Ошибка замера · {exc}", flush=True)
            self.publish(row, samples)

