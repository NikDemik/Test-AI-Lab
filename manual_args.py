"""Translate launcher-managed fields. Leave other serve flags in their original order."""
import argparse
import math
import shlex


PLE_MODES = ("direct", "ram")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def parse(text):
    # Keep Windows backslashes. Quotes group words, no shell expansion or execution.
    lexer = shlex.shlex(text, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = lexer.escape = ""
    words = list(lexer)
    if not words or not words[0].startswith("--"):
        raise ValueError("Введите флаги без имени программы, например --gpu 0 --max-context 8192")
    for word in words:
        if word.partition("=")[0] in ("--model", "--config"):
            raise ValueError("Модель выбирается в окне. Уберите --model и --config из параметров.")
    parser = Parser(allow_abbrev=False, add_help=False)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--gpu-mode")
    parser.add_argument("--kv")
    parser.add_argument("--ple-io", type=str.lower, choices=PLE_MODES)
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument("--max-tokens", "--max_tokens", type=int)
    parser.add_argument("--vision", default="off")
    parser.add_argument("--alias")
    parser.add_argument("--port", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--lazy", action="store_true")
    opts, opts.extra = parser.parse_known_args(words)
    if opts.max_context < 1:
        raise ValueError("--max-context должен быть положительным числом токенов.")
    if opts.max_tokens is not None and opts.max_tokens < -1:
        raise ValueError("--max-tokens принимает целое число от -1.")
    if opts.temperature is not None and not math.isfinite(opts.temperature):
        raise ValueError("Проверьте --temperature.")
    if opts.port is not None and not 0 <= opts.port <= 65535:
        raise ValueError("Порт должен быть в диапазоне от 0 до 65535.")
    if opts.temperature is not None:
        opts.extra += ["--temperature", str(opts.temperature)]
    if opts.lazy:
        opts.extra.append("--lazy")
    opts.protected = any(word.partition("=")[0] in ("--api-key", "--api-key-file") for word in words)
    return opts


def devices(opts, cards):
    indices = [c["index"] for c in cards]
    selected = indices if opts.gpu == "all" else opts.gpu.split(",")
    if len(set(selected)) != len(selected) or not set(selected).issubset(indices):
        raise ValueError("Проверьте --gpu. Доступны " + ", ".join(indices))
    if len(selected) > 1 and not opts.gpu_mode:
        raise ValueError("Для нескольких GPU укажите --gpu-mode, например --gpu-mode peer.")
    if len(selected) == 1 and opts.gpu_mode:
        raise ValueError("Для одной карты уберите --gpu-mode.")
    return ",".join(selected)


def config(model, opts, port):
    entry = {"model": str(model), "alias": opts.alias or model.stem, "gpu": opts.gpu,
             "max-context": opts.max_context, "vision": opts.vision}
    if opts.kv:
        entry["kv"] = opts.kv
    if opts.gpu_mode:
        entry["gpu-mode"] = opts.gpu_mode
    cfg = {"version": 2, "models": [entry], "server": {"host": opts.host, "port": port}}
    if opts.ple_io:
        cfg["engine"] = {"ple-io": opts.ple_io}
    return cfg
