"""Per-engine Python and CUDA search paths. Never modify the launcher environment."""
import os
from pathlib import Path
import subprocess
import sys
import platform_tools as native

DLLS = (("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll") if native.WINDOWS
        else ("libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"))
LIB_PATH = "PATH" if native.WINDOWS else "LD_LIBRARY_PATH"


def site_packages(venv):
    if native.WINDOWS:
        return venv / "Lib/site-packages"
    # A user-supplied environment may use a different Python minor version.
    cfg = venv / "pyvenv.cfg"
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip() in ("version", "version_info"):
                parts = value.strip().split(".")[:2]
                if len(parts) == 2 and all(p.isdigit() for p in parts):
                    version = ".".join(parts)
                    break
    return venv / f"lib/python{version}/site-packages"


def engine_env(engine):
    venv = Path(engine).absolute() / ".venv"
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env["PATH"] = os.pathsep.join([str((venv / native.ENV_PYTHON).parent), env.get("PATH", "")])
    nvidia = site_packages(venv) / "nvidia"
    paths = []
    if nvidia.is_dir():
        for name in DLLS:
            for lib in nvidia.rglob(name):
                if str(lib.parent) not in paths:
                    paths.append(str(lib.parent))
    if paths:
        env[LIB_PATH] = os.pathsep.join(paths + ([env[LIB_PATH]] if env.get(LIB_PATH) else []))
    return env


def cached_libraries():
    if native.WINDOWS:
        return set()
    try:
        output = subprocess.check_output(["/sbin/ldconfig", "-p"], text=True, timeout=5)
        return {line.split()[0] for line in output.splitlines() if "x86-64" in line}
    except (OSError, subprocess.SubprocessError):
        return set()


def missing_dlls(engine):
    paths = [Path(p.strip('"')) for p in engine_env(engine).get(LIB_PATH, "").split(os.pathsep) if p]
    if native.WINDOWS:
        paths.append(Path(engine) / "bin")
    cached = cached_libraries()
    required = DLLS[1:] if (Path(engine) / "uv.lock").is_file() else DLLS
    return [lib for lib in required if lib not in cached and not any((p / lib).is_file() for p in paths)]
