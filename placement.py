"""Keep load destinations, live cache allocation and disk-only weights distinct."""
import csv
import json
import re
import sys
from benchmark_log import progress_line

GIB = 1024**3


def gib(value):
    return round(value / GIB, 4) if isinstance(value, (int, float)) else None


def load_map(engine, folder, model, devices):
    logs = list((folder / ".cache/basalt").glob("*/engine.log"))
    log = logs[0].read_text(encoding="utf-8", errors="replace") if logs else ""
    shares = {}
    for part, done, total in re.findall(r"basalt load: share ([\w -]+) (\d+) (\d+)", log):
        if done == total:
            shares[part] = int(total)
    info = {"file_gib": gib(model.stat().st_size), "load_ram_gib": gib(shares.get("ram"))}
    for i, index in enumerate(devices.split(",")):
        info[f"load_gpu{index}_gib"] = gib(shares.get(f"cuda{i}"))
    # "share" counts transfers at startup. Peer experts can be filled from the RAM copy.
    live = re.findall(r"experts live in (.+)", log)
    if live:
        info["expert_placement_log"] = live[-1]
        match = re.search(r"\bRAM ([0-9.]+) GiB", live[-1])
        if match:
            info["live_ram_gib"] = float(match[1])
    if "n-gram table" in shares:
        info.update(ram_ple_gib=gib(shares["n-gram table"]), ssd_ple_gib=0.0)
    elif "PLE on, table" in log and "share n-gram table" not in log:
        sys.path.insert(0, str(engine / "tools"))
        try:
            from model_file import ModelFile
            pack = ModelFile(model)
            meta = json.loads(pack.read("meta"))
            tensor = meta["tensors"].get("per_layer_token_embd.weight", {})
            info.update(ssd_ple_gib=gib(tensor.get("bytes")), ram_ple_gib=0.0)
        except (ImportError, KeyError, ValueError, OSError) as exc:
            info["metadata_error"] = str(exc)
        finally:
            sys.path.pop(0)
    return info


def snapshot(metrics):
    engine = metrics.get("engine") or metrics.get("engine_dynamic") or {}
    hardware = metrics.get("hardware") or {}
    spill = engine.get("spill")
    ssd = spill.get("bytes") if spill else (0 if "spill" in engine else None)
    row = {"ssd_experts_gib": gib(ssd), "expert_ram_alloc_gib": gib(
        engine["ram_experts_mib"] * 2**20 if engine.get("ram_experts_mib") is not None else None),
        "system_ram_used_gib": gib(hardware.get("ram_used")), "disk_read_mb_s": hardware.get("disk_read_mb")}
    cache = []
    cards = {g["index"]: g for g in hardware.get("gpus", [])}
    for index in (0, 1):
        gpu = cards.get(index, {})
        key = f"gpu{index}_"
        parts = gpu.get("vram_parts") or {}
        row[key + "used_gib"] = gib(gpu.get("mem_used"))
        row[key + "kv_gib"] = gib(parts.get("kv"))
        row[key + "experts_gib"] = gib(parts.get("experts"))
        if parts.get("experts") is not None:
            cache.append(parts["experts"])
    row["expert_vram_alloc_gib"] = gib(sum(cache)) if cache else None
    return row


def record(folder, name, metrics, placement):
    path = folder / "memory.csv"
    row = {"test": name, **placement, **snapshot(metrics)}
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, row, delimiter=";")
        if not stream.tell():
            writer.writeheader()
        writer.writerow(row)
    return row


def run_with_metrics(bench, prepared, folder, url, timeout, placement, temperature=0.0, max_tokens=4096):
    """Reuse the benchmark's post-request /metrics read for each case."""
    sys.path.insert(0, str(bench))
    try:
        import run_context_benchmark as runner
        level, = runner.discover_levels(prepared / "prompts")
        answers = json.loads((prepared / "answers.json").read_text(encoding="utf-8"))
        order = {name: i for i, name in enumerate(answers)}
        cases = iter(runner.load_level_cases(level, {}, order))
        original = runner.find_new_basalt_request
        results_path = folder / level.name.lower() / "results.jsonl"

        def progress(*args, **kwargs):
            if len(args) == 1 and isinstance(args[0], str):
                args = (progress_line(args[0], results_path),)
            print(*args, **kwargs)

        def measured(*args, **kwargs):
            result, metrics = original(*args, **kwargs)
            record(folder, next(cases)["case_id"], metrics, placement)
            return result, metrics

        # Scope the output adapter to this module and this run only.
        original_print = vars(runner).get("print")
        runner.print = progress
        runner.find_new_basalt_request = measured
        try:
            runner.run_benchmark(url, prepared, folder, None, None, temperature, max_tokens, timeout, False)
        finally:
            runner.find_new_basalt_request = original
            if original_print is None:
                del runner.print
            else:
                runner.print = original_print
    finally:
        sys.path.pop(0)
