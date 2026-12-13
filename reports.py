"""Rebuild cross-boot reports from the latest completed attempts."""
import csv
from collections import defaultdict
import json
from pathlib import Path


def update(out):
    groups = defaultdict(list)
    rows = []
    for path in (out / "runs").glob("*/*.json"):
        if path.name not in ("probe.json", "bench.json"):
            continue
        row = json.loads(path.read_text(encoding="utf-8"))
        rows.append(row)
        # Reports created before the KV selector did not store engine settings.
        if not row.get("version") or not row.get("kv"):
            loaded = out / row["folder"] / "loaded.json"
            if loaded.is_file():
                engine = json.loads(loaded.read_text(encoding="utf-8")).get("engine") or {}
                for field in ("version", "kv"):
                    if not row.get(field):
                        row[field] = engine.get(field)
        row["version"] = row.get("version") or "—"
        row["kv"] = row.get("kv") or "—"
        row["ple_io"] = row.get("ple_io") or ("direct" if row.get("ssd_ple_gib") else "—")
        key = tuple(row[k] for k in ("model", "version", "ram", "cards", "mode", "kv", "ple_io", "vision"))
        groups[key].append(row)
    if not rows:
        return
    rows.sort(key=lambda r: (r["model"], r["version"], r["ram"], r["mode"], r["kv"], r["ple_io"], r["vision"], r["k"], r["stage"]))
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "summary.tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Результаты Test AI Lab", "",
             "Указаны максимальные проверенные окна в K (1024 токена). Прочерк означает отсутствие успешной проверки.",
             "Вход — минимальная фактическая длина среди заданий на самом большом пройденном окне. "
             "Верность ответов оценивается отдельно. Частичные наборы исключены.", "",
             "| Модель | Basalt | ГБ RAM | Карты | Режим | KV | PLE-IO | Vision | Адаптация | Загрузка K | Короткий тест K | Бенчмарк K | Вход | Верно | Ошибки (K) |",
             "|---|---|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    for key, group in sorted(groups.items()):
        probes = [r for r in group if r["stage"] == "probe"]
        loaded = max((r["k"] for r in probes if r["loaded"]), default="—")
        ok = max((r["k"] for r in probes if r["status"] == "ok"), default="—")
        by_adaptation = defaultdict(list)
        for r in group:
            if r["stage"] == "bench":
                by_adaptation["Да" if r.get("adapt_prompts", True) else "Нет"].append(r)
        for adaptation, runs in sorted((by_adaptation or {"—": []}).items()):
            best = max((r for r in runs if r["status"] == "ok"), key=lambda r: r["k"], default=None)
            result = ["—"] * 3 if not best else [best["k"], best["min_tokens"],
                        f"[{best['passed']}/{best['cases']}]({Path(best['folder']).as_posix()}/overall_report.md)"]
            errors = ", ".join(f"{r['k']} {r['status']}" for r in sorted(probes + runs, key=lambda x:x["k"])
                               if r["status"] != "ok")
            lines.append("| " + " | ".join(map(str, (*key, adaptation, loaded, ok, *result, errors or "—"))) + " |")
    lines += ["", "## Размещение по данным Basalt, ГиБ", "",
              "Загрузка показывает назначения весов при старте. В peer часть весов попадает на вторую карту через ОЗУ. "
              "Столбцы экспертов показывают отдельно занятые слоты GPU и распределение при старте. "
              "SSD разделён на выгруженных экспертов и штатную таблицу PLE. Значения из разных групп не суммируются. "
              "Прочерк означает отсутствие данных. Ссылки открывают замеры по заданиям.", "",
              "| Модель | Basalt | ГБ RAM | Режим | KV | PLE-IO | Vision | K | Тест | Загрузка GPU0 | Загрузка GPU1 | Загрузка RAM | "
              "Эксперты GPU0 | Эксперты GPU1 | Эксперты в RAM¹ | Эксперты SSD | PLE RAM | PLE SSD |",
              "|---|---|---:|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if not r["loaded"]:
            continue
        path = Path(r["folder"]).as_posix()
        label = "bench (оригинал)" if r.get("adapt_prompts") is False else r["stage"]
        test = f"[{label}]({path}/memory.csv)"
        values = [r.get(field) for field in ("load_gpu0_gib", "load_gpu1_gib", "load_ram_gib",
                  "gpu0_experts_gib", "gpu1_experts_gib", "live_ram_gib", "ssd_experts_gib", "ram_ple_gib", "ssd_ple_gib")]
        cells = [f"{value:.4f}" if value is not None else "—" for value in values]
        lines.append("| " + " | ".join(map(str, (r["model"], r["version"], r["ram"], r["mode"], r["kv"], r["ple_io"], r["vision"], r["k"], test, *cells))) + " |")
    lines += ["", "¹ ОЗУ из строки Basalt «experts live» с точностью 0,1 ГиБ. Резерв и дубликаты в кэше ОЗУ "
              "учтены отдельно в expert_ram_alloc_gib в summary.csv."]
    (out / "limits.tmp").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name in ("summary.csv", "limits.md"):
        try:
            (out / name).with_suffix(".tmp").replace(out / name)
        except PermissionError:
            print(f"Закройте {name} для обновления отчёта. Результаты сохранены в runs.")
