"""Offline Basalt pack identification and preflight checks shared by Tk and lab.py."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import struct

QWEN_KV = ("int8", "fp16", "nvfp4", "q4_0", "k8v4", "k8v5")
KV_FORMATS = QWEN_KV + ("fp8", "f32")
# docs/models/index.md, per-model guides and changelogs of these Windows releases.
VERSIONS = ("0.6.0", "0.6.2", "0.7.1", "0.7.2", "0.7.3", "0.8.0", "0.10.0")
Q4, FN, DENSE, Q36 = "Qwen4", "Qwen3.8 Flash Next", "Qwen3.8 27B", "Qwen3.6 35B"
INK = "Inkling 2 Mini"
GEMMA = "Gemma 4"
MUSE = "Muse Glimmer 1.5 30B"
MISTRAL = "Mistral 5 Nano"
DYNAMIC_VISION = (INK, GEMMA, MUSE, MISTRAL, "DeepSeek", "Hy4")
PLE_FAMILIES = (Q4, "DeepSeek", "Hy4")
FORMATS = {
    Q4: QWEN_KV, FN: QWEN_KV,
    DENSE: ("int8", "fp16", "nvfp4", "k8v5"), Q36: ("int8", "fp16", "nvfp4", "k8v5"),
    INK: ("int8", "fp16", "fp8", "nvfp4"),
    "DeepSeek": ("fp8", "fp16"), "Hy4": ("fp16", "fp8"),
    "ERNIE": ("fp8", "fp16"), GEMMA: ("fp16", "fp8"),
    MUSE: ("fp16", "int8", "fp8", "nvfp4"), MISTRAL: ("fp8", "int8"),
}


def folder_version(directory):
    """Preview without executing binaries when a directory is selected or edited."""
    try:
        with (Path(directory) / "docs/changelog/index.md").open(encoding="utf-8") as changelog:
            release = re.search(r"^\|\s*\[(\d+\.\d+\.\d+)\]\(", changelog.read(4096), re.M)
            if release:
                return release[1]
    except (OSError, ValueError):
        pass
    match = re.fullmatch(r"basalt-v?(\d+\.\d+\.\d+)", Path(directory).name, re.I)
    return match[1] if match else "unknown"


def family_name(name):
    key = re.sub(r"[-_. ]", "", name.lower())
    for prefix, family in (("qwen38fn", FN), ("qwen38flashnext", FN), ("qwen3827b", DENSE),
                           ("qwen3635b", Q36), ("qwen435ba3b", Q4), ("inkling2", INK),
                           ("deepseekv41flash", "DeepSeek"), ("hy4flash", "Hy4"),
                           ("ernie55", "ERNIE"), ("gemma4", GEMMA),
                           ("museglimmer15", MUSE), ("mistral5nano", MISTRAL)):
        if key.startswith(prefix):
            return family
    return ""


@dataclass(frozen=True)
class Model:
    family: str
    quant: str
    metadata: bool
    text_only: bool = False

    @property
    def default_kv(self):
        return FORMATS[self.family][0] if self.family else "int8"


def read_meta(path, size):
    # BASALTMF v2: 64-byte preamble, then 128-byte descriptors in a 64 KiB header.
    with path.open("rb") as stream:
        header = stream.read(65536)
        magic, version, count, length = struct.unpack_from("<8sIIQ", header)
        if magic != b"BASALTMF" or version != 2 or count > 511 or length != size:
            return {}
        for i in range(count):
            name, offset, n, digest = struct.unpack_from("<64sQQ32s", header, 64 + 128*i)
            if name.rstrip(b"\0") != b"meta":
                continue
            if offset < 65536 or n > 32*1024**2 or offset + n > size:
                return {}
            stream.seek(offset)
            data = stream.read(n)
            if hashlib.sha256(data).digest() == digest:
                meta = json.loads(data)
                meta["_has_projector"] = any(header[64+128*j:128+128*j].rstrip(b"\0") == b"vision/mmproj"
                                             for j in range(count))
                return meta
            break
    return {}


@lru_cache(maxsize=64)
def inspect_pack(path, size, modified_ns):
    try:
        meta = read_meta(path, size)
        gguf = meta.get("gguf_kv", {})
        arch = gguf.get("general.architecture", meta.get("arch"))
        # Flash Next and Qwen4 share an architecture. Some packs are simply named "ckpt".
        shape = (arch, gguf.get(f"{arch}.block_count"), gguf.get(f"{arch}.embedding_length"))
        family = {("qwen4exp", 40, 2048): Q4, ("qwen4exp", 48, 2560): FN,
                  ("qwen35", 64, 5120): DENSE}.get(shape)
        if arch in ("museglimmer", "mistral5"):
            # These towers are part of the tensor data, not separate vision/mmproj sections.
            family, quant = (MUSE, "NVFP4") if arch == "museglimmer" else (MISTRAL, "MXFP4")
            return family, quant, not gguf.get(f"{arch}.vision.block_count")
        if arch == "inkling2":
            family = INK
        elif arch in ("gemma4", "gemma4_unified"):
            family = GEMMA
        elif arch in ("deepseek41", "hy4flash", "hy_v4_flash", "ernie55"):
            family = {"deepseek41": "DeepSeek", "ernie55": "ERNIE"}.get(arch, "Hy4")
        family = family or family_name(meta.get("name", "")) or family_name(gguf.get("general.name", ""))
        if family == GEMMA:
            return family, "", not meta["_has_projector"]
        checkpoint = meta.get("checkpoint") or {}
        experts = checkpoint.get("experts")
        fmt = experts.get("format", "") if isinstance(experts, dict) else ""
        # Community STQ packs retain the base checkpoint's NVFP4 description.
        if family == Q4 and "stq" in meta:
            fmt = "STQ"
        if family == FN and fmt == "nvfp4":
            projections = (checkpoint.get("dense") or {}).get("projections", "")
            if projections.startswith("Q8_0"):
                fmt = "NVFP4-DQ8"
            elif projections.startswith("Q6_K"):
                fmt = "NVFP4-DQ6_K"
        if family:
            return family, fmt.upper() if isinstance(fmt, str) else "", False
    except (OSError, ValueError, struct.error, TypeError, AttributeError, RecursionError):
        pass
    return "", "", False


def identify(path):
    if not path:
        return Model("", "", False)
    path = Path(path)
    try:
        stat = path.stat()
        family, quant, text_only = inspect_pack(path, stat.st_size, stat.st_mtime_ns)
    except OSError:
        family, quant, text_only = "", "", False
    named = family_name(path.stem)
    if (family or named) == GEMMA:
        if not family:
            text_only = bool(re.search(r"\b12b\b", path.stem, re.I))
        variant = re.search(r"-(NVFP4-F8|F8)(?:-|$)", path.stem.upper()) if named == GEMMA else None
        return Model(GEMMA, variant[1] if variant else "", bool(family), text_only)
    if not quant and (not family or family == named):
        variant = re.search(r"(?:^|[-_])(MXFP[48]|EXL3|STQ|(?:QUASAR-)?NVFP4(?:-DQ6_K|-DQ8|-MX8)?|UD-[A-Z0-9_]+|Q8_0)(?:$|[-_])",
                            path.stem.upper())
        quant = variant[1] if variant else ""
    return Model(family or named, quant, bool(family), text_only or (family or named) == "ERNIE")


@dataclass(frozen=True)
class Check:
    formats: tuple
    error: str = ""
    warning: str = ""


def check_0100_flags(family, context, extra):
    """Model restrictions from data/flags.toml apply to explicit serve arguments."""
    flags = {}
    for i, word in enumerate(extra):
        if word.startswith("--"):
            key, sep, value = word.partition("=")
            flags[key] = value if sep else next(iter(extra[i+1:]), "")
    for flag in flags:
        if flag in ("--resident-experts", "--peer-exclusive", "--no-prompt-split", "--drafter"):
            if family not in (Q4, FN):
                return f"Для {family} уберите {flag}. Параметр доступен только у Qwen4 и Flash Next."
        if flag == "--suffix-draft" and family in (MUSE, MISTRAL):
            return f"Для {family} уберите {flag}. Для отключения спекуляции используйте --spec 0."
        if flag == "--kv-resident" and family not in (Q4, FN, DENSE, Q36):
            return f"Для {family} уберите {flag}. Выгрузка KV в ОЗУ недоступна."
        if flag == "--resident-budget-gib" and family == MUSE:
            return f"У Muse Glimmer нет экспертов. Уберите {flag}."
        if flag == "--max-running" and family == "ERNIE":
            return "Для ERNIE уберите --max-running. Модель обрабатывает один запрос за раз."
    if family in (DENSE, Q36) and context and context > 262144:
        if flags.get("--rope-scaling") != "yarn" or not flags.get("--rope-scale"):
            return f"Для {family} свыше 256K нужны --rope-scaling yarn и --rope-scale."
    return ""


def check(model, version, count, mode, kv=None, context=None, extra=(), *, vision="off", ple_io=None):
    """Validate the requested settings without rewriting profiles or manual flags."""
    family, quant = model.family, model.quant
    if not family:
        return Check(KV_FORMATS, warning="Модель не распознана. Совместимость KV-кэша не подтверждена.")
    if family == GEMMA and version != "unknown" and re.fullmatch(r"0\.[0-5]\.\d+", version):
        return Check(FORMATS[GEMMA], error="Для Gemma 4 нужен Basalt 0.6.0 или новее.")
    if family in (MUSE, MISTRAL) and re.fullmatch(r"\d+\.\d+\.\d+", version):
        minimum = (0, 10, 0) if family == MUSE else (0, 9, 0)
        if tuple(map(int, version.split("."))) < minimum:
            required = ".".join(map(str, minimum))
            return Check(FORMATS[family], error=f"Для {family} нужен Basalt {required} или новее.")
    if version not in VERSIONS and family not in (GEMMA, MUSE, MISTRAL):
        return Check(KV_FORMATS, warning="Версия Basalt не проверена. Совместимость KV-кэша не подтверждена.")
    formats = FORMATS[family]
    multiple = count > 1 and mode != "pool"
    error = ""
    warning = "" if model.metadata else "Модель определена по имени файла. Проверьте совместимость сборки."
    if version not in VERSIONS:
        warning = f"Версия Basalt не проверена. Показаны настройки {family} для Basalt {VERSIONS[-1]}."
    if version == "0.6.0":
        formats = {INK: ("fp16", "fp8"), DENSE: ("int8", "fp16", "nvfp4"),
                   FN: ("int8", "fp16", "q4_0", "k8v4")}.get(family, formats)
    elif version == "0.6.2" and family == FN:
        formats = ("int8", "fp16", "q4_0", "k8v4", "k8v5")
    elif version == "0.10.0" and family == "Hy4":
        formats += ("f32",)
    elif version in ("0.8.0", "0.10.0") and family in (Q4, FN):
        formats = tuple(f for f in formats if f != "q4_0")
        if kv == "q4_0":
            return Check(formats, error=f"В Basalt {version} нет --kv q4_0. Выберите --kv nvfp4.")

    if model.text_only and vision != "off":
        return Check(formats, error=f"Эта сборка {family} поддерживает только текст. Отключите зрение (--vision off).")
    if family in DYNAMIC_VISION and vision not in ("off", "dynamic"):
        return Check(formats, error=f"Для {family} укажите --vision dynamic или --vision off.")
    if ple_io and family not in PLE_FAMILIES and (version == "0.10.0" or family in (GEMMA, MUSE, MISTRAL)):
        return Check(formats, error=f"У {family} нет таблицы PLE. Уберите --ple-io.")
    if context and context > 1048576 and family in (MUSE, MISTRAL, Q4, INK, "DeepSeek", "Hy4", "ERNIE"):
        return Check(formats, error=f"Для {family} выберите контекст до 1M (1 048 576 токенов).")
    if version == "0.10.0":
        if multiple and mode not in ("peer", "split"):
            return Check(formats, error="Для нескольких GPU выберите поддерживаемый режим Peer, Split или Pool.")
        if problem := check_0100_flags(family, context, extra):
            return Check(formats, error=problem)
    if family == GEMMA:
        if multiple:
            error = "Gemma 4 не поддерживает Peer и Split. Выберите одну видеокарту."
        elif context and context > 262144:
            error = "Для Gemma 4 выберите контекст до 256K (262 144 токена)."
    elif family == MUSE:
        if multiple and mode != "split":
            error = "У Muse Glimmer нет экспертов для Peer. Выберите Split или одну GPU."
    elif family == MISTRAL:
        if multiple and mode != "peer":
            error = "Mistral 5 Nano не поддерживает Split. Выберите Peer или одну GPU."
    elif family == Q4:
        if version.startswith("0.6."):
            error = "Qwen4 требует Basalt 0.7.0 или новее."
        elif quant == "MXFP8":
            if version == "0.7.1":
                error = "Для Qwen4 MXFP8 нужен Basalt 0.7.2 или новее."
            elif multiple and version == "0.7.2":
                error = "Qwen4 MXFP8 в Basalt 0.7.2 работает на одной GPU. Для Peer выберите 0.7.3."
            elif multiple and mode == "split":
                error = f"Qwen4 MXFP8 в Basalt {version} не поддерживает Split. Выберите Peer или одну GPU."
        elif quant in ("EXL3", "STQ") and multiple and version in ("0.7.3", "0.8.0", "0.10.0"):
            error = f"Qwen4 {quant} работает только на одной GPU."
        elif quant not in ("NVFP4", "EXL3", "STQ"):
            warning = "Квантизация Qwen4 не подтверждена. Показаны форматы семейства."
    elif family == DENSE:
        if multiple:
            formats = ("int8", "fp16")
        if multiple and mode == "peer" and context and context <= 8192:
            error = "Для Peer у Qwen3.8 27B нужен контекст больше 8K. Выберите 16K или Split."
        for i, flag in enumerate(extra):
            name, _, value = flag.partition("=")
            if name == "--kv-resident":
                value = value or next(iter(extra[i+1:]), "")
                if value.isdecimal() and int(value):
                    if kv in ("nvfp4", "k8v5"):
                        error = f"У Qwen3.8 27B формат {kv} несовместим с --kv-resident."
                    elif mode == "peer" and context and int(value) < context:
                        error = "У Qwen3.8 27B Peer несовместим с выгрузкой KV-кэша в ОЗУ."
    elif family == Q36 and (multiple or version == "0.6.0"):
        error = "Для Qwen3.6 35B выберите одну GPU и Basalt 0.6.2 или новее."
    elif family == "DeepSeek" and mode == "peer" and version in ("0.7.2", "0.7.3"):
        error = "Для DeepSeek V4.1 Flash выберите Split или одну GPU."
    if multiple and not error and mode in ("peer", "split"):
        limits = {INK: 2, DENSE: 2 if mode == "peer" or version == "0.6.0" else 8,
                  FN: 4 if mode == "peer" else 8, Q4: 4 if mode == "peer" else 8}
        if version in ("0.8.0", "0.10.0"):
            limits.update({"DeepSeek": 5 if mode == "peer" else 2, "Hy4": 4 if mode == "peer" else 2,
                           "ERNIE": (6 if version == "0.10.0" else 4) if mode == "peer" else 2})
        limits.update({MUSE: 8, MISTRAL: 4 if version == "0.9.0" else 6})
        limit = limits.get(family)
        if limit and count > limit:
            error = f"{family} · {mode} поддерживает до {limit} GPU."
    if kv is not None and kv not in formats and not error:
        error = f"{family} · {count} GPU · --kv {kv} недоступен. Выберите {', '.join(formats)}."
    return Check(formats, error, warning)
