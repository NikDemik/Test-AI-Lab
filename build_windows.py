"""Build a portable Windows x64 distribution from a stock python.org installation."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

from launcher import VERSION

ROOT = Path(__file__).resolve().parent
BASE = Path(sys.base_prefix)
DIST = ROOT / "dist"
NAME = f"Test-AI-Lab-Windows-v{VERSION}"
FILES = ("launcher.py", "download_dialog.py", "downloads.py", "lab.py", "compatibility.py",
         "decode_benchmark.py", "decode_ui.py",
         "manual_args.py", "manual-parameters-0.8.0.txt", "manual-parameters-0.10.0.txt",
         "placement.py", "reports.py", "prompts.py", "benchmark_log.py",
         "basalt_host.py", "engine_env.py", "engine_manager.py", "engine_dialog.py", "benchmark_results.py",
         "test-ai-lab.ico", "README.md", "LICENSE", "Test AI Lab.cmd",
         "manual-tests/run.cmd", "manual-tests/32GB.cmd", "manual-tests/64GB.cmd")


def build():
    if sys.version_info < (3, 12) or sys.maxsize < 2**32:
        raise RuntimeError("Нужен Python x64 3.12+ с Tk и ensurepip.")
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as temp:
        app = Path(temp) / "Test AI Lab"
        runtime = app / "runtime"
        runtime.mkdir(parents=True)
        for file in FILES:
            target = app / file
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / file, target)
        for file in ("python.exe", "pythonw.exe", "python3.dll", f"python3{sys.version_info.minor}.dll",
                     "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"):
            shutil.copy2(BASE / file, runtime)
        for folder in ("DLLs", "Lib", "tcl"):
            shutil.copytree(BASE / folder, runtime / folder,
                            ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc", "test",
                                                          "tests", "idlelib", "turtledemo", "sitecustomize.py",
                                                          "usercustomize.py", "_test*.pyd"))
        compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        subprocess.run([compiler, "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                        "/reference:System.Windows.Forms.dll", "/win32icon:" + str(app/"test-ai-lab.ico"),
                        "/out:" + str(app / "Test AI Lab.exe"), ROOT / "portable.cs"], check=True)
        env = {**os.environ, "PATH": os.environ["SystemRoot"] + r"\System32"}
        subprocess.run([runtime/"python.exe", "-E", "-s", "-B", "-c",
                        "import launcher,engine_dialog,tkinter,ensurepip,ssl,sys;"
                        "assert sys.prefix.lower()==str(launcher.lab.ROOT/'runtime').lower();"
                        "w=tkinter.Tk();w.withdraw();w.destroy()"], cwd=app, env=env, check=True)
        subprocess.run([os.environ["COMSPEC"], "/d", "/c", r"manual-tests\run.cmd", "--help"],
                       cwd=app, env=env, stdout=subprocess.DEVNULL, check=True)
        subprocess.run([runtime/"python.exe", "-I", "-m", "venv", Path(temp)/"env"], env=env, check=True)
        subprocess.run([Path(temp)/"env/Scripts/python.exe", "-I", "-m", "pip", "--version"], env=env, check=True)
        archive = Path(temp) / (NAME + ".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for file in app.rglob("*"):
                if file.is_file() and "__pycache__" not in file.parts:
                    z.write(file, file.relative_to(temp))
        output = DIST / archive.name
        archive.replace(output)
        print(output, hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
