"""Перебор конфигураций Basalt на физически установленной памяти."""
import argparse
import base64
from datetime import datetime
import hashlib
from itertools import product
import json
import os
import platform_tools as native
import re
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import time
import zlib
import manual_args
import decode_benchmark as decode
from engine_env import engine_env
import compatibility
from compatibility import KV_FORMATS

from basalt_host import HOST, api, available_port, gpu_list, memory, server, wait_ready
from benchmark_log import context_error
from placement import load_map, record, run_with_metrics, snapshot

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent / "llm-context-benchmark-ru"
BENCH_URL = ""  # Ссылка на репозиторий после публикации LLM Context Benchmark RU.
BENCH_FILES = ("run_context_benchmark.py", "collect_basalt_stats.py", "save_environment.py",
               "summarize_basalt_stats.py", "answers.json", "manifest.csv")
DEFAULT_MODELS = Path(r"F:\AI\models") if native.WINDOWS else ROOT / "models"
DEFAULT_ENGINE = Path(r"G:\AI\App\basalt-v0.11.0") if native.WINDOWS else ROOT / "engines/basalt-v0.11.0"
DEFAULT_MODEL = "Qwen4-35B-A3B-NVFP4-U"
MODES = {"gpu0": "0", "gpu1": "1", "split": "0,1", "peer": "0,1", "tensor": "0,1"}


def benchmark_ready():
    return (all((BENCH / name).is_file() for name in BENCH_FILES)
            and all(any((BENCH / "prompts" / level).glob("*.txt")) for level in ("short", "256K")))


def benchmark_help():
    return (f"Распакуйте LLM Context Benchmark RU рядом с папкой {ROOT.name}. "
            f"Переименуйте папку из ZIP в {BENCH.name}.\n\n"
            f"Проверьте, что файл запуска находится по этому пути\n{BENCH / 'run_context_benchmark.py'}\n\n"
            "Для запуска модели и быстрой проверки этот пакет не нужен.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["plan", "probe", "bench", "all", "serve", "test", "decode"], nargs="?", default="plan",
                   help="test — один бенчмарк без предварительного probe")
    p.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    p.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--model", default=DEFAULT_MODEL, help="имя файла, с расширением или без, либо all")
    p.add_argument("--mode", nargs="+", choices=MODES)
    p.add_argument("--vision", choices=["off", "on"], nargs="+")
    p.add_argument("--kv", type=str.lower, choices=KV_FORMATS, help="формат KV-кэша (по умолчанию зависит от модели)")
    p.add_argument("--kv-resident", type=int, help="число ячеек KV в видеопамяти")
    p.add_argument("--kv-disk", help="папка для дискового KV-кэша INT8")
    p.add_argument("--ple-io", type=str.lower, choices=manual_args.PLE_MODES, help="чтение таблицы PLE с SSD или из ОЗУ")
    p.add_argument("--ram", type=int, help="проверить объём установленной ОЗУ в ГиБ")
    p.add_argument("--max-k", type=int, default=1024)
    p.add_argument("--contexts", type=int, nargs="+", help="размеры в K, например 8 16 32")
    p.add_argument("--cases", nargs="+", help="только эти задания, например NIAH-01 IF-03")
    p.add_argument("--no-adapt", dest="adapt_prompts", action="store_false",
                   help="брать исходные TXT выбранного размера без адаптации промптов")
    p.add_argument("--retry", action="store_true", help="повторить неудачные попытки")
    p.add_argument("--startup-timeout", type=int, default=600)
    p.add_argument("--timeout", type=int, default=3600, help="секунд на запрос")
    p.add_argument("--port", type=int, default=0, help="0 = свободный порт, для serve по умолчанию 8080")
    p.add_argument("--manual-args", help="флаги basalt serve для одной модели")
    p.add_argument("--decode-settings", help="параметры серии Decode в виде JSON")
    args = p.parse_args()
    if args.kv_disk is not None or args.kv_resident is not None:
        if args.manual_args is not None or args.stage == "decode":
            p.error("Укажите параметры KV в ручной строке. Для Decode эти параметры недоступны.")
    if args.stage == "decode":
        if (args.manual_args is not None or args.mode or args.contexts or args.kv or args.ple_io
                or args.cases or args.vision or not args.adapt_prompts or args.max_k != 1024):
            p.error("Для серии Decode используйте --decode-settings вместо параметров одиночного запуска.")
        args.decode_settings = json.loads(args.decode_settings or "{}")
    elif args.decode_settings:
        p.error("--decode-settings доступен только для decode.")
    args.vision = args.vision or ["off", "on"]
    args.manual = manual_args.parse(args.manual_args) if args.manual_args is not None else None
    if args.manual:
        if args.stage not in ("serve", "test", "probe"):
            p.error("Ручные параметры доступны для serve, test и probe.")
        if args.manual.protected and args.stage != "serve":
            p.error("Бенчмарк требует локального сервера без ключа API.")
    args.engine, args.models, args.out = (x.resolve() for x in (args.engine, args.models, args.out))
    if min(args.timeout, args.startup_timeout) <= 0 or not 0 <= args.port <= 65535:
        p.error("Проверьте таймауты и порт.")
    if args.stage in ("bench", "all", "test") and not benchmark_ready():
        p.error("Не найден полный пакет LLM Context Benchmark RU.\n" + benchmark_help()
                + ("\n" + BENCH_URL if BENCH_URL else ""))
    if args.cases:
        valid = {f.stem for f in (BENCH / "prompts/short").glob("*.txt")}
        args.cases = sorted(set(args.cases))
        if set(args.cases) - valid:
            p.error(f"Допустимые задания: {sorted(valid)}")
    return args


def sizes(args):
    if args.contexts:
        if min(args.contexts) < 1:
            raise ValueError("Размеры контекста должны быть положительными.")
        return sorted(set(args.contexts))
    if args.max_k < 8:
        raise ValueError("--max-k должен быть не меньше 8")
    return [k for k in (8, 16, 32, 64, 128, 256, 512) if k <= args.max_k] + list(range(640, args.max_k + 1, 128))


def find_models(directory):
    return sorted(f for f in directory.rglob("*") if f.suffix.lower() == ".basalt" and f.is_file())


def select_models(args):
    models = find_models(args.models)
    if args.stage == "plan":
        print("Найдены модели:", *(f.name for f in models), sep="\n  ")
    if args.model.lower() != "all":
        exact = [f for f in models if f.relative_to(args.models) == Path(args.model)]
        models = exact or [f for f in models if args.model.lower() in (f.stem.lower(), f.name.lower(),
                           str(f.relative_to(args.models)).lower())]
        if len(models) > 1:
            raise ValueError("Несколько файлов с этим именем. Уточните папку --models.")
    if not models:
        raise ValueError(f"Модель {args.model} не найдена в {args.models}")
    return models


def engine_version(directory):
    """Prefer the binary's own version even if the directory was renamed."""
    try:
        version = subprocess.check_output(
            [str(directory / native.BINARY), "--version"], cwd=directory, text=True, env=engine_env(directory),
            stderr=subprocess.STDOUT, timeout=8, creationflags=native.NO_WINDOW)
        match = re.search(r"\b[vV]?(\d+\.\d+\.\d+)\b", version)
        if match:
            return match[1]
    except (OSError, subprocess.SubprocessError):
        pass
    return compatibility.folder_version(directory)


def configure_peer(cfg, version, devices, extra=()):
    """Basalt 0.7.3 can exhaust the second GPU when it duplicates experts."""
    if version != "0.7.3" or cfg["models"][0].get("gpu-mode") != "peer" or len(devices.split(",")) != 2:
        return
    flags = {arg.partition("=")[0] for arg in extra}
    engine = cfg.setdefault("engine", {})
    for name in ("resident-experts", "peer-exclusive"):
        if "--" + name not in flags:
            engine[name] = True


def vision_target(model, gpu, enabled):
    """Use the embedded encoder where required, otherwise the last selected GPU."""
    if not enabled:
        return "off"
    if compatibility.identify(model).family in compatibility.DYNAMIC_VISION:
        return "dynamic"
    return gpu.split(",")[-1]


def launch_defaults(model, version, mode=None):
    entry = {"max-running": 1, "reasoning-effort": "none", "fit-max-tokens": True}
    if version in compatibility.V010_PLUS and model.family == "ERNIE":
        del entry["max-running"]
    settings = {"ram-reserve-mib": 1024}
    if mode != "tensor" and model.family not in (compatibility.MUSE, compatibility.MISTRAL) and (
            version not in compatibility.V010_PLUS or model.family in (compatibility.Q4, compatibility.FN)):
        settings["resident-experts"] = True
    return entry, settings


def cache_settings(mode, resident, disk):
    settings = {}
    if resident is not None:
        settings["kv-resident"] = resident
    if disk is not None:
        settings["kv-disk"] = disk
        if mode == "peer":
            settings["no-prompt-split"] = True
    return settings


def engine_args(settings):
    return [word for key, value in settings.items()
            for word in (["--" + key] if value is True else ["--" + key, str(value)])]


def configuration(model, mode, vision, k, port, kv=None, version=None, ple_io=None, kv_resident=None, kv_disk=None):
    gpu = MODES[mode]
    pack = compatibility.identify(model)
    if kv is None:
        kv = pack.default_kv
    defaults, settings = launch_defaults(pack, version, mode)
    settings.update(cache_settings(mode, kv_resident, kv_disk))
    entry = {"model": str(model), "alias": model.stem, "gpu": gpu, "kv": kv,
             "max-context": k * 1024, **defaults, "vision": vision_target(model, gpu, vision == "on")}
    if "," in gpu:
        entry["gpu-mode"] = mode
    cfg = {"version": 2, "models": [entry], "engine": settings,
            "server": {"host": HOST, "port": port, "open": False}}
    if ple_io:
        cfg["engine"]["ple-io"] = ple_io
    configure_peer(cfg, version, gpu)
    return cfg


def config_for(args, spec, port, devices):
    model, mode, vision, k = spec
    opts = getattr(args, "manual", None)
    if opts:
        cfg = manual_args.config(model, opts, port)
        configure_peer(cfg, args.version, devices, opts.extra)
        return cfg
    return configuration(model, mode, vision, k, port, getattr(args, "kv", None),
                         getattr(args, "version", None), getattr(args, "ple_io", None),
                         getattr(args, "kv_resident", None), getattr(args, "kv_disk", None))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def gui_event(event, **details):
    if os.environ.get("TEST_AI_LAB_GUI") == "1":
        print("@lab " + json.dumps(dict(event=event, **details)), flush=True)


def test_image():
    """Одноцветный PNG для проверки фактической обработки изображения."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress((b"\0" + b"\xff\0\0" * 224) * 224)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def probe(url, model, image, folder, timeout, temperature=0.0, max_tokens=128):
    content = "Сколько будет 2 + 2? Ответь одной цифрой."
    if image:
        content = [{"type": "text", "text": "Назови цвет картинки одним словом."},
                   {"type": "image_url", "image_url": {"url": test_image()}}]
    reply = api(url, "/v1/chat/completions",
                {"model": model, "messages": [{"role": "user", "content": content}],
                 "temperature": temperature, "max_tokens": max_tokens}, timeout)
    save(folder / ("image.json" if image else "text.json"), reply)
    choice = reply["choices"][0]
    if not (choice["message"].get("content") or "").strip() or choice["finish_reason"] == "error":
        raise RuntimeError("Пустой ответ или ошибка генерации")
    return choice["message"]["content"][:100]


def benchmark(args, url, row, folder, placement):
    from prompts import prepare
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        prepared = Path(temp)
        info = prepare(BENCH, prepared, row["k"], args.cases, url, row.get("alias") or row["model"],
                       adapt=args.adapt_prompts)
        save(folder / "inputs.json", info)
        run_with_metrics(BENCH, prepared, folder, url, args.timeout, placement,
                         row["temperature"], row["max_tokens"])
    report = json.loads((folder / "overall_summary.json").read_text(encoding="utf-8"))
    level, = report["levels"]
    stats = level["performance"]
    row.update(cases=level["cases_total"], passed=level["passed"], errors=level["errors"],
               truncated=level["truncated"], min_tokens=min(c.get("prompt_tokens") or 0 for c in level["cases"]),
               mean_tokens=stats.get("prompt_tokens", {}).get("mean"),
               prefill=stats.get("prefill_tok_s", {}).get("median"), decode=stats.get("decode_tok_s", {}).get("median"),
               ttft=stats.get("ttft_s", {}).get("median"))
    if row["errors"] or row["truncated"] or row["cases"] != len(info):
        row["context_errors"] = sum(bool(context_error(c.get("error"))) for c in level["cases"])
        if row["context_errors"]:
            count = row["context_errors"]
            detail = f"Превышен размер контекста в {count} из {row['cases']} заданий."
            if not args.adapt_prompts:
                detail += " Для подгонки длины промптов включите флажок «Адаптация»."
            raise RuntimeError(detail)
        raise RuntimeError(next((c["error"] for c in level["cases"] if c.get("error")),
                                "Усечённый ответ или неполный прогон"))
    if args.adapt_prompts and row["min_tokens"] < (row["k"] * 1024 - 512) * 0.90:
        raise RuntimeError("Фактический вход слишком короткий для этого окна. Проверьте results.csv.")


def serve_until_exit(proc, url):
    gui_event("ready", url=url)
    print(f"Сервер готов  {url}", flush=True)
    if proc.wait():
        raise RuntimeError("Сервер неожиданно завершился. Проверьте server.log.")


def execute(args, stage, run_dir, spec, cards, ram, *, single=False):
    model, mode, vision, k = spec
    opts = args.manual
    devices = manual_args.devices(opts, cards) if opts else MODES[mode]
    temperature = opts.temperature if opts and opts.temperature is not None else 0.0
    max_tokens = opts.max_tokens if opts and opts.max_tokens is not None else (128 if stage == "probe" else 4096)
    folder = run_dir if single else run_dir / stage / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    row = dict(stage=stage, model=model.stem, ram=ram, mode=mode, vision=vision, k=k,
               cards=" + ".join(cards[int(i)]["name"] for i in devices.split(",")),
               status="running", loaded=False, folder=str(folder.relative_to(args.out)),
               **memory())
    host = opts.host if opts else HOST
    desired = opts.port if opts and opts.port is not None else args.port or (8080 if stage == "serve" else 0)
    port = available_port(desired, host)
    cfg = config_for(args, spec, port, devices)
    if stage == "decode":
        args.series.config.apply(cfg)
        max_tokens = max(case.output for case in args.series.cases)
    row["version"] = args.version
    row["kv"] = cfg["models"][0].get("kv")
    row["ple_io"] = cfg.get("engine", {}).get("ple-io")
    row["peer_exclusive"] = bool(cfg.get("engine", {}).get("peer-exclusive")
                                 or (opts and "--peer-exclusive" in opts.extra))
    if row["peer_exclusive"]:
        print("Peer · peer-exclusive включён", flush=True)
    alias = cfg["models"][0]["alias"]
    if stage != "serve":
        row.update(temperature=temperature, max_tokens=max_tokens, alias=alias)
        print(f"Параметры запроса · max_tokens={max_tokens}  temperature={temperature}", flush=True)
    elif opts and opts.max_tokens is not None:
        print("--max-tokens относится к тестам. При работе с сервером лимит задаёт клиент.", flush=True)
    if opts and not opts.protected:
        save(folder / "arguments.json", {"serve": opts.extra, "max_tokens": opts.max_tokens})
    save(folder / "config.json", cfg)
    save(folder / "hardware.json", {"cards": cards, "memory": memory()})
    gui_event("starting", folder=str(args.out if stage == "decode" else folder))
    url = f"http://{HOST if host == '0.0.0.0' else host}:{port}"
    start = time.monotonic()
    step = "start"
    try:
        if stage == "bench":
            row["adapt_prompts"] = args.adapt_prompts
            print("Адаптация промптов · " + ("включена" if args.adapt_prompts else "выключена"), flush=True)
            if not args.adapt_prompts:
                from prompts import check_originals
                step = "prompts"
                check_originals(BENCH, k, args.cases)
                step = "start"
        with server(args.engine, folder, opts.extra if opts else ()) as proc:
            health = wait_ready(proc, url, cfg["models"][0], args.startup_timeout, folder / "server.log",
                                lazy=bool(opts and opts.lazy))
            if opts and stage == "serve" and (opts.protected or not health.get("loaded")):
                save(folder / "health.json", health)
                print("Метрики загрузки недоступны при отложенной загрузке или защите API.")
                return serve_until_exit(proc, url)
            if not health.get("loaded"):
                api(url, "/v1/chat/completions", {"model": alias, "max_tokens": 1,
                    "messages": [{"role": "user", "content": "OK"}]}, args.startup_timeout)
                health = wait_ready(proc, url, cfg["models"][0], args.startup_timeout, folder / "server.log")
            row.update(loaded=True, load_s=round(time.monotonic()-start, 2), free_loaded_mib=memory()["free_mib"])
            save(folder / "health.json", health)
            step = "metrics"
            placement = load_map(args.engine, folder, model, devices)
            placement["ple_io"] = row["ple_io"] or ("direct" if placement.get("ssd_ple_gib") else None)
            row.update(placement)
            initial = api(url, "/metrics", timeout=10)
            save(folder / "loaded.json", initial)
            info = initial.get("engine") or {}
            row["gpus"] = info.get("gpus")
            row["expert_slots"] = info.get("expert_slots")
            row["kv"] = info.get("kv") or row["kv"]
            row["version"] = info.get("version") or row["version"]
            print(f"Basalt {row['version']} · KV-кэш {row['kv']}", flush=True)
            row.update(snapshot(initial))
            record(folder, "loaded", initial, placement)
            keys = ("load_gpu0_gib", "load_gpu1_gib", "load_ram_gib", "ssd_experts_gib",
                    "ram_ple_gib", "ssd_ple_gib")
            amounts = ["—" if row.get(key) is None else str(row[key]) for key in keys]
            print("  ГиБ | загрузка GPU0/GPU1/RAM", "/".join(amounts[:3]),
                  "| Эксперты SSD", amounts[3], "| PLE ОЗУ/SSD", "/".join(amounts[4:]), flush=True)
            if stage == "serve":
                return serve_until_exit(proc, url)
            gui_event("testing")
            if stage == "decode":
                step = "decode"
                previous = args.series.failed
                args.series.run(url, row, folder, placement, initial, args.timeout)
                if args.series.failed != previous:
                    row["status"] = "partial"
            elif stage == "probe":
                step = "text"
                row["text"] = probe(url, alias, False, folder, args.timeout, temperature, max_tokens)
                record(folder, "text", api(url, "/metrics", timeout=10), placement)
                if vision == "on":
                    step = "image"
                    row["image"] = probe(url, alias, True, folder, args.timeout, temperature, max_tokens)
                    record(folder, "image", api(url, "/metrics", timeout=10), placement)
                step = "metrics"
                metrics = api(url, "/metrics", timeout=10)
                save(folder / "metrics.json", metrics)
                row["gpus"] = metrics["engine"].get("gpus")
                row["expert_slots"] = metrics["engine"].get("expert_slots")
            else:
                step = "benchmark"
                benchmark(args, url, row, folder, placement)
            step = "shutdown"
            if row["status"] == "running":
                row["status"] = "ok"
    except Exception as exc:
        row.update(status=step + "_error", error=f"{type(exc).__name__}: {exc}")
        print(row["error"][-900:], flush=True)
    row["duration_s"] = round(time.monotonic() - start, 2)
    save(folder / "result.json", row)
    save(run_dir / (stage + ".json"), row)
    gui_event("result", stage=stage, status=row["status"], passed=row.get("passed"), cases=row.get("cases"),
              context_errors=row.get("context_errors", 0))
    print(f"  {row['status']}  {row['duration_s']} с  {folder}", flush=True)
    return row


def run_prefix(spec):
    model, mode, _, k = spec
    tokens = int(k * 1024)
    context = f"{tokens // 1024}K" if tokens % 1024 == 0 else f"{tokens}tok"
    return re.sub(r"[^\w.+-]+", "-", f"{model.stem[:48]}_{context}_{mode}")


def new_run_path(parent, spec):
    now = datetime.now()
    path = parent / f"{run_prefix(spec)}_{now:%Y%m%d-%H%M%S}"
    if path.exists():
        path = path.with_name(f"{path.name}.{now:%f}")
    return path


def run_id(args, spec, cards, ram, *, original=False, create=True):
    model, mode, vision, k = spec
    stat = model.stat()
    cfg = config_for(args, spec, 0, MODES[mode])
    # Keep existing run IDs when discovery adds the GPU architecture for Tensor checks.
    identity_cards = [{k: v for k, v in card.items() if k != "compute_cap"} for card in cards]
    key = [cfg, stat.st_size, stat.st_mtime_ns, str(args.engine), identity_cards, ram]
    suffix = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:10]
    runs = args.out / "runs"
    # Continue series started with either of the older directory formats.
    ending = "-original" if original else ""
    legacy = runs / f"{model.stem[:36]}-{ram}-{mode}-{vision}-{k}K-{suffix}{ending}"
    if legacy.is_dir():
        return legacy
    for path in runs.glob(f"*_ram-{ram}GB_{suffix}{ending}"):
        if path.is_dir():
            return path

    # Keep the exact configuration key out of the visible folder name.
    identity = suffix + ending
    for marker in runs.glob(f"{run_prefix(spec)}_*/.run-id"):
        if marker.read_text(encoding="utf-8") == identity:
            return marker.parent
    if not create:
        return None
    path = new_run_path(runs, spec)
    path.mkdir(parents=True)
    (path / ".run-id").write_text(identity, encoding="utf-8")
    return path


def compatible_specs(args, specs, cards):
    """Keep runnable members of a CLI series and explain every omitted combination."""
    valid, notices = [], set()
    opts = args.manual
    for spec in specs:
        path, mode, vision, k = spec
        devices = manual_args.devices(opts, cards) if opts else MODES[mode]
        model = compatibility.identify(path)
        target = opts.vision if opts else vision_target(path, devices, vision == "on")
        extra = opts.extra if opts else engine_args(cache_settings(
            mode, getattr(args, "kv_resident", None), getattr(args, "kv_disk", None)))
        result = compatibility.check(model, args.version, len(devices.split(",")), mode,
                                     opts.kv if opts else args.kv or model.default_kv,
                                     opts.max_context if opts else int(k * 1024),
                                     extra, vision=target, cards=[cards[int(i)] for i in devices.split(",")],
                                     ple_io=opts.ple_io if opts else getattr(args, "ple_io", None))
        if opts and model.family == compatibility.INK and opts.vision not in ("off", "dynamic"):
            raise ValueError("Для Inkling укажите --vision dynamic или --vision off.")
        if result.error:
            if len(specs) == 1:
                raise ValueError(result.error)
            notices.add(f"Пропуск · {path.name} · {mode} · {k}K · vision {vision} · {result.error}")
        else:
            if result.warning:
                notices.add(f"Внимание · {path.name} · {result.warning}")
            valid.append(spec)
    for notice in sorted(notices):
        print(notice, flush=True)
    if not valid:
        raise ValueError("Нет совместимых комбинаций. Проверьте параметры запуска.")
    return valid


def main():
    args = parse_args()
    cards, mem = gpu_list(), memory()
    ram = round(mem["total_mib"] / 1024)
    print(f"ОЗУ {mem['total_mib']/1024:.2f} ГиБ, доступно {mem['free_mib']/1024:.2f} ГиБ")
    for c in cards:
        print(f"GPU {c['index']}  {c['name']}  {c['memory.total']} МиБ")
    if args.ram is not None and ram != args.ram:
        raise ValueError(f"Ожидалось {args.ram} ГБ, обнаружено {ram} ГБ. Запуск отменён.")
    if ram not in (32, 64) and args.ram is None and args.stage not in ("plan", "serve", "decode"):
        raise ValueError(f"Вне серии 32/64 ГБ. Для отдельной серии укажите --ram {ram}.")
    binary = args.engine / native.BINARY
    if not binary.is_file():
        raise FileNotFoundError(binary)
    args.version = engine_version(args.engine)
    requested_kv = args.manual.kv if args.manual else args.kv
    ple_io = args.manual.ple_io if args.manual else args.ple_io
    print(f"Basalt {args.version} · KV-кэш {requested_kv or 'по умолчанию'}" +
          (f" · PLE-IO {ple_io}" if ple_io else ""))
    supported = list(MODES) if len(cards) >= 2 else ["gpu0"]
    modes = list(dict.fromkeys(args.mode or [m for m in supported if m != "tensor"]))
    if set(modes) - set(supported):
        raise ValueError("Для выбранного режима нужна вторая карта.")
    models = select_models(args)
    contexts = sizes(args)
    if args.manual:
        opts = args.manual
        devices = manual_args.devices(opts, cards)
        modes = [opts.gpu_mode or "gpu" + devices]
        contexts = [opts.max_context / 1024 if opts.max_context % 1024 else opts.max_context // 1024]
        args.vision = ["off" if opts.vision == "off" else "on"]
        if len(models) != 1:
            raise ValueError("Для ручного запуска выберите одну модель.")
        print(f"GPU {devices} · окно {opts.max_context} · зрение {opts.vision}")
    specs = list(product(models, modes, dict.fromkeys(args.vision), contexts))
    if args.stage in ("serve", "test") and len(specs) != 1:
        raise ValueError("Укажите один --mode, --vision и --contexts для выбранного действия.")
    if args.stage == "decode":
        if len(models) != 1:
            raise ValueError("Для серии Decode выберите один файл модели.")
    else:
        specs = compatible_specs(args, specs, cards)
        print("Контекст, K:", *contexts, "\nМодели:", *(m.stem for m in models))
        print(f"{ram} ГБ | {', '.join(modes)} | vision {', '.join(args.vision)} | комбинаций: {len(specs)}")
    if args.stage == "plan":
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".lab.lock").open("a+b") as lock:
        try:
            native.lock_file(lock)
        except OSError as exc:
            raise ValueError("Уже идёт запуск Test AI Lab. Дождитесь его окончания.") from exc
        if args.stage == "decode":
            return run_decode(args, models[0], cards, ram)
        gui = os.environ.get("TEST_AI_LAB_GUI") == "1"
        if args.manual or (gui and len(specs) == 1 and args.stage in ("serve", "probe", "test")):
            stage = "bench" if args.stage == "test" else args.stage
            if gui:
                args.out = new_run_path(args.out, specs[0])
                directory = args.out / "runs" / stage
            else:
                directory = new_run_path(args.out / "runs", specs[0])
            row = execute(args, stage, directory, specs[0], cards, ram, single=True)
            if row and not args.cases:
                from reports import update
                update(args.out)
            return int(bool(row and row["status"] != "ok"))
        return run_stages(args, specs, cards, ram)


def run_decode(args, model, cards, ram):
    schedule = decode.plan(args.decode_settings, model, args.version, len(cards), devices=cards)
    print(schedule.headline(), flush=True)
    for msg in schedule.warnings + schedule.skipped:
        print(msg, flush=True)
    if not schedule.groups:
        raise ValueError("Нет совместимых сочетаний Decode.")
    args.out = args.out / datetime.now().strftime("Decode_%Y%m%d-%H%M%S-%f")
    args.out.mkdir(parents=True)
    save(args.out / "plan.json", dict(model=str(model), engine=str(args.engine), version=args.version,
         ram=ram, settings=args.decode_settings, skipped=schedule.skipped, warnings=schedule.warnings))
    series = args.series = decode.Series(args.out, schedule, gui_event)
    gui_event("decode_start", folder=str(args.out), total=schedule.measurements)
    failed = False
    for index, (config, cases) in enumerate(schedule.groups.items(), 1):
        series.begin(index, config, cases)
        args.kv = config.kv
        spec = (model, config.mode, "off", config.window // 1024)
        folder = args.out / f"run-{index:04}"
        row = execute(args, "decode", folder, spec, cards, ram, single=True)
        failed |= row["status"] != "ok"
        while series.cases:
            series.publish(row, [dict(status="error", error=row.get("error", row["status"]))])
    print(f"Неполных строк · {series.failed}. Результаты · {args.out}", flush=True)
    return int(failed)


def run_stages(args, specs, cards, ram):
    from reports import update
    stages = {"all": ("probe", "bench"), "test": ("bench",)}.get(args.stage, (args.stage,))
    failures = missing = skipped = 0
    for stage in stages:
        for i, spec in enumerate(specs, 1):
            model, mode, vision, k = spec
            if stage == "bench" and args.stage != "test":
                probe_dir = run_id(args, spec, cards, ram, create=False)
                if not probe_dir or not (probe_dir / "probe.json").exists():
                    missing += 1
                    continue
                prerequisite = probe_dir / "probe.json"
                if json.loads(prerequisite.read_text(encoding="utf-8"))["status"] != "ok":
                    skipped += 1
                    continue
            # Both modes share a probe but must not reuse each other's benchmark.
            run_dir = run_id(args, spec, cards, ram, original=stage == "bench" and not args.adapt_prompts)
            if stage == "bench" and args.cases:
                run_dir = run_dir / ("subset-" + hashlib.sha256(str(args.cases).encode()).hexdigest()[:10])
            result = run_dir / (stage + ".json")
            if args.stage not in ("serve", "test") and result.exists():
                old = json.loads(result.read_text(encoding="utf-8"))
                if old["status"] == "ok" or not args.retry:
                    skipped += 1
                    continue
            print(f"[{stage} {i}/{len(specs)}] {model.stem} | {mode} | vision {vision} | {k}K", flush=True)
            row = execute(args, stage, run_dir, spec, cards, ram)
            if stage == "serve":
                return int(bool(row))
            failures += row["status"] != "ok"
            update(args.out)
    if missing:
        print(f"Нет проверки запуска для {missing} конфигураций. Используйте probe или all.")
    update(args.out)
    print(f"Новых ошибок: {failures}. Пропущено: {skipped}.")
    if (args.out / 'limits.md').exists():
        print(f"Отчёт: {args.out / 'limits.md'}")
    return int(bool(failures or missing))


if __name__ == "__main__":
    try:
        if not native.WINDOWS:
            # Let the server context shut down its entire process group on Stop.
            signal.signal(signal.SIGTERM, signal.default_int_handler)
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nОстановлено. Для продолжения повторите команду.")
        sys.exit(130)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
