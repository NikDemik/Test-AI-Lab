"""Native host discovery and lifetime of a single private Basalt server."""
import csv
import ctypes as ct
from ctypes import wintypes as wt
import json
import os
import platform_tools as native
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from urllib import request, error
from engine_env import engine_env

HOST = "127.0.0.1"
HTTP = request.build_opener(request.ProxyHandler({}))


def memory():
    if not native.WINDOWS:
        values = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(value.split()[0]) // 1024
        return dict(total_mib=values["MemTotal"], free_mib=values["MemAvailable"])

    class MemoryStatus(ct.Structure):
        _fields_ = [("length", wt.DWORD), ("load", wt.DWORD)] + [
            (field, ct.c_uint64) for field in
            ("total", "free", "page", "free_page", "virtual", "free_virtual", "extended")
        ]

    info = MemoryStatus()
    info.length = ct.sizeof(info)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(info)):
        raise ct.WinError()
    return dict(total_mib=info.total >> 20, free_mib=info.free >> 20)


def gpu_list():
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        raise ValueError("Уберите CUDA_VISIBLE_DEVICES, чтобы номера совпадали с nvidia-smi.")
    fields = "index,name,uuid,memory.total,driver_version,compute_cap"
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True, timeout=15, creationflags=native.NO_WINDOW)
    cards = [dict(zip(fields.split(","), row)) for row in csv.reader(out.splitlines(), skipinitialspace=True)]
    if not cards or any(c["index"] != str(i) for i, c in enumerate(cards)):
        raise ValueError("Не удалось определить номера GPU через nvidia-smi.")
    return cards


def api(url, endpoint, body=None, timeout=3):
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    req = request.Request(url + endpoint, data, {"Content-Type": "application/json"})
    try:
        with HTTP.open(req, timeout=timeout) as response:
            return json.load(response)
    except error.HTTPError as exc:
        if endpoint == "/health" and exc.code == 503:
            return {}
        raise RuntimeError(f"{endpoint} HTTP {exc.code}: " + exc.read(700).decode(errors="replace")) from exc


def available_port(port, host=HOST):
    with socket.socket() as sock:
        sock.bind((host, port))
        return sock.getsockname()[1]


def create_job():
    """KILL_ON_JOB_CLOSE also covers the Python server, GPU worker and vision sidecar."""
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wt.HANDLE
    kernel.SetInformationJobObject.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    kernel.TerminateJobObject.argtypes = [wt.HANDLE, wt.UINT]
    kernel.QueryInformationJobObject.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.c_void_p]
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Windows x64, LimitFlags at byte 16.
    limits = (wt.DWORD * 36)()
    limits[4] = 0x2000
    if not kernel.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits)):
        code = ct.get_last_error()
        kernel.CloseHandle(job)
        raise ct.WinError(code)
    return kernel, job


def stop_job(kernel, job):
    # Killing the wrapper alone can leave CUDA allocations alive during the next start.
    try:
        if not kernel.TerminateJobObject(job, 1):
            raise ct.WinError(ct.get_last_error())
        deadline = time.monotonic() + 30
        # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION.ActiveProcesses is at byte 40.
        info = (wt.DWORD * 12)()
        while True:
            if not kernel.QueryInformationJobObject(job, 1, ct.byref(info), ct.sizeof(info), None):
                raise ct.WinError(ct.get_last_error())
            if info[10] == 0:
                return
            if time.monotonic() > deadline:
                raise TimeoutError("Не все процессы Basalt завершились за 30 с")
            time.sleep(0.25)
    finally:
        kernel.CloseHandle(job)


def stop_group(proc):
    """The group can still contain workers after the original process exits."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            proc.poll()
            os.killpg(proc.pid, 0)
            time.sleep(.05)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    finally:
        proc.wait(timeout=15)


@contextmanager
def isolated_process(cmd, engine, env, output, *, installer=False):
    """Own only our descendants, for both installations and inference."""
    kwargs = dict(cwd=engine, env=env, stdout=output, stderr=subprocess.STDOUT)
    if not native.WINDOWS:
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, start_new_session=True, **kwargs) as proc:
            try:
                yield proc
            finally:
                stop_group(proc)
        return

    # Wait for job assignment BEFORE creating descendants on Windows.
    wrapper = ("import subprocess,sys; "
               "sys.exit(subprocess.call(sys.argv[1:]) if sys.stdin.buffer.read(1) else 1)")
    kernel, job = create_job()
    proc = None
    try:
        flags = native.NO_WINDOW if installer else subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen([native.PYTHON, "-I", "-c", wrapper, *cmd],
                                stdin=subprocess.PIPE, creationflags=flags, **kwargs)
        if not kernel.AssignProcessToJobObject(job, int(proc._handle)):
            raise ct.WinError(ct.get_last_error())
        proc.stdin.write(b"1")
        proc.stdin.close()
        yield proc
    finally:
        if proc:
            proc.stdin.close()
        stop_job(kernel, job)
        if proc:
            proc.wait(timeout=15)
            if proc.stdout:
                proc.stdout.close()


@contextmanager
def server(engine: Path, folder: Path, extra=()):
    cmd = [engine / native.BINARY, "serve", "--config", str(folder / "config.json"), *extra]
    env = engine_env(engine)
    env["USERPROFILE" if native.WINDOWS else "HOME"] = str(folder)
    with (folder / "server.log").open("wb") as log, isolated_process(cmd, engine, env, log) as proc:
        yield proc


def wait_ready(proc, url, model, timeout, log, *, lazy=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log.read_bytes()[-900:].decode(errors="replace").strip()
            raise RuntimeError(f"Basalt завершился ({proc.returncode}): {tail}")
        try:
            info = api(url, "/health")
            if info.get("loaded") or (lazy and info.get("status") == "ok"):
                if info.get("service") != "basalt" or info.get("model") != model["alias"]:
                    raise RuntimeError(f"На порту другой сервер: {info}")
                if lazy and not info.get("loaded"):
                    return info
                if (info["max_context"] != model["max-context"]
                        or info["images"] != (model["vision"] != "off")):
                    raise RuntimeError(f"Запрошенные параметры не подтверждены: {info}")
                return info
            if info and not info.get("api_key"):
                for item in api(url, "/v1/models")["data"]:
                    status = item.get("status", {})
                    if status.get("value") == "failed":
                        raise RuntimeError(status.get("error") or "Ошибка загрузки модели")
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError(f"Basalt не подтвердил загрузку за {timeout} с")
