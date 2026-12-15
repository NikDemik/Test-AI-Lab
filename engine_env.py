"""Basalt's private Python and NVIDIA DLL search path, shared by CLI and GUI."""
import os
from pathlib import Path

DLLS = ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll")


def engine_env(engine):
    venv = Path(engine).absolute() / ".venv"
    paths = [venv / "Scripts"]
    nvidia = venv / "Lib/site-packages/nvidia"
    if nvidia.is_dir():
        for name in DLLS:
            for dll in nvidia.rglob(name):
                if dll.parent not in paths:
                    paths.append(dll.parent)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = os.pathsep.join([*map(str, paths), env.get("PATH", "")])
    return env


def missing_dlls(engine):
    paths = [Path(engine) / "bin"] + [Path(p.strip('"')) for p in engine_env(engine)["PATH"].split(os.pathsep) if p]
    # Basalt 0.8.0 switched to uv.lock and statically linked the CUDA runtime.
    required = DLLS[1:] if (Path(engine) / "uv.lock").is_file() else DLLS
    return [dll for dll in required if not any((p / dll).is_file() for p in paths)]
