import csv
import ctypes
import hashlib
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from .config import JarvisError
from .runtime import make_runtime
from .server_key import new_key, server_env
from .suite import bench, not_run, write_skips


QUANTS = ("Q4_K_M", "IQ4_XS")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
GPU_QUERY = [
    "--query-gpu=index,name,driver_version,memory.total,memory.used", "--format=csv,noheader,nounits",
]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def command_output(command, timeout=10, env=None):
    return subprocess.run(command, capture_output=True, text=True, errors="replace", check=True,
                          timeout=timeout, creationflags=NO_WINDOW, env=env)


def gpu_snapshot():
    rows = {}
    try:
        result = command_output(["nvidia-smi", *GPU_QUERY], timeout=4)
        for index, name, driver, total, used in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            try:
                rows[index] = {"name": name, "driver": driver, "total_mib": int(total), "used_mib": int(used)}
            except ValueError:
                continue
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return rows


def power_scheme():
    try:
        return command_output(["powercfg", "/GETACTIVESCHEME"], timeout=4).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def peak_working_set(pid):
    if sys.platform != "win32":
        return None
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)

    class MemoryCounters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage",
            )
        ]

    handle = kernel.OpenProcess(0x0410, False, pid)
    if not handle:
        return None
    try:
        get_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if get_info(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024 * 1024), 2)
    finally:
        kernel.CloseHandle(handle)
    return None


def read_placement(log):
    offload = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", log, re.IGNORECASE)
    evidence = [line.strip() for line in log.splitlines() if re.search(
        r"buffer size\s*=|offload\w* .*layers|using device|n_ctx_slot\s*=|flash.att", line, re.IGNORECASE,
    )]
    return {"offloaded_layers": int(offload[1]) if offload else None,
            "total_layers": int(offload[2]) if offload else None, "log_evidence": evidence[:100]}


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_model(runtime, process):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise JarvisError(f"llama-server exited during startup with code {process.returncode}.")
        try:
            if runtime.health().get("status") == "ok" and process.poll() is None:
                return
        except JarvisError:
            pass
        time.sleep(0.25)
    raise JarvisError("llama-server was not ready within 180 seconds.")


def run_hardware(config, fixture, fixture_hash, sink, server, model_dir, repeats, warmups, quants=QUANTS):
    config.state_dir.mkdir(parents=True, exist_ok=True)
    server = Path(server or shutil.which("llama-server") or
                  Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "JarvisRuntime" / "b12977" / "llama-server.exe")
    server = server.resolve()
    model_dir = Path(model_dir or Path.home() / "JarvisModels").resolve()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LLAMA_ARG_") and key != "CUDA_VISIBLE_DEVICES"}
    release = config.hardware["runtime_release"]
    inventory = gpu_snapshot()
    sink.write({"kind": "host", "status": "observed", "gpu_inventory": inventory,
                "python": platform.python_version(), "platform": platform.platform(),
                "power_scheme": power_scheme(), "requested_release": release,
                "requested_context": config.context, "sample_interval_seconds": 0.5})
    version = None
    version_error = None
    if server.is_file():
        try:
            output = command_output([str(server), "--version"], env=env)
            version = (output.stdout + output.stderr).strip()
            pin = config.hardware["runtime_commit"]
            if not re.search(rf"\b{re.escape(release.removeprefix('b'))}\b|\b{re.escape(pin[:7])}", version):
                version_error = f"Expected the pinned llama.cpp release {release}. Observed: {version}"
        except (OSError, subprocess.SubprocessError) as exc:
            version_error = f"Cannot start llama-server to verify its version: {exc}"
    else:
        version_error = f"llama-server.exe unavailable at {server}"

    passed = True
    for quant in quants:
        profile = config.hardware[quant]
        model = model_dir / profile["file"]
        labels = {"backend": "llama", "observed_on": "target_hardware", "quant": quant,
                  "requested_context": config.context, "fixture_sha256": fixture_hash,
                  "model_file": model.name, "runtime_release": release,
                  "expected_model_sha256": profile["sha256"]}

        def write(row):
            return sink.write(labels | row)

        blockers = [version_error] if version_error else []
        if not model.is_file():
            blockers.append(f"GGUF unavailable at {model}")
        if config.context != 4096:
            blockers.append("This hardware baseline requires local.context = 4096.")
        if not inventory:
            blockers.append("No readable NVIDIA GPU inventory from nvidia-smi.")
        if not blockers:
            try:
                digest = sha256(model)
                if digest != profile["sha256"]:
                    blockers.append(f"GGUF SHA-256 mismatch. Found {digest}.")
            except OSError as exc:
                blockers.append(str(exc))
        if blockers:
            reason = " | ".join(blockers)
            write({"kind": "hardware"} | not_run(reason))
            write_skips(fixture, write, reason, repeats, warmups)
            print(f"{quant}: not run ({reason})")
            passed = False
            continue
        labels["model_sha256"] = digest
        passed &= run_profile(config, fixture, fixture_hash, sink, labels, server, model, version, env, repeats, warmups)
    return passed


def run_profile(config, fixture, fixture_hash, sink, labels, server, model, version, env, repeats, warmups):
    port = free_port()
    endpoint = replace(config.endpoints["llama"], url=f"http://127.0.0.1:{port}", model="jarvis")
    local = replace(config, endpoints=config.endpoints | {"llama": endpoint})
    runtime = make_runtime(local, "llama")
    key = new_key()
    runtime.api_key = lambda: key
    folder = config.state_dir / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = sink.run_id.replace(":", "_")
    log = folder / f"{stamp}-{labels['quant']}.log"
    command = [str(server), "--model", str(model), "--alias", endpoint.model,
               "--host", "127.0.0.1", "--port", str(port), "--ctx-size", str(config.context),
               "--parallel", "1", "--n-gpu-layers", str(config.hardware["gpu_layers"]), "--device", "CUDA0",
               "--jinja", "--no-mmproj", "--no-context-shift", "--cache-type-k", "f16", "--cache-type-v", "f16",
               "--flash-attn", "auto", "--reasoning-format", "deepseek", "--slots", "--no-webui"]
    baseline = gpu_snapshot()
    peaks = {}
    sample_count = 0
    stop = threading.Event()

    def sample():
        nonlocal sample_count
        while not stop.is_set():
            reading = gpu_snapshot()
            if reading:
                sample_count += 1
                for index, data in reading.items():
                    peaks[index] = max(data["used_mib"], peaks.get(index, 0))
            stop.wait(0.5)

    monitor = threading.Thread(target=sample, daemon=True)
    process = None
    working_set = None
    inference_pass = False
    error = None
    startup_ms = None
    try:
        with log.open("wb") as output:
            monitor.start()
            started = time.perf_counter()
            process = subprocess.Popen(command, cwd=server.parent, env=server_env(key, env), stdout=output, stderr=subprocess.STDOUT,
                                       creationflags=NO_WINDOW)
            wait_for_model(runtime, process)
            startup_ms = round((time.perf_counter() - started) * 1000, 2)
            inference_pass = bench(local, runtime, fixture, fixture_hash, "llama", sink, repeats, warmups, labels)
            if process.poll() is not None:
                raise JarvisError("The benchmark server exited before the final readiness check.")
    except (JarvisError, OSError, subprocess.SubprocessError) as exc:
        error = str(exc)
        if startup_ms is None:
            write_skips(fixture, lambda row: sink.write(labels | row), error, repeats, warmups)
    finally:
        try:
            if process is not None and process.poll() is None:
                working_set = peak_working_set(process.pid)
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
        finally:
            stop.set()
            if monitor.ident is not None:
                monitor.join(timeout=5)
    placement = read_placement(log.read_text(encoding="utf-8", errors="replace")) if log.is_file() else None
    layer_count = placement["offloaded_layers"] if placement else None
    full_offload = layer_count is not None and layer_count > 0 and layer_count == placement["total_layers"]
    status = "error" if error else "pass" if inference_pass and full_offload and peaks else "fail"
    sink.write(labels | {"kind": "hardware", "status": status, "reason": error,
                         "server_version": version, "server_pid": process.pid if process else None,
                         "server_log": str(log.relative_to(config.state_dir)), "launch_command": command,
                         "startup_to_ready_ms": startup_ms, "gpu_placement": placement, "full_offload": full_offload,
                         "memory": {"gpu_before": baseline, "gpu_sampled_peak_mib": peaks, "sample_count": sample_count,
                                    "server_peak_working_set_mib": working_set} if peaks or working_set else None})
    print(f"{labels['quant']}: {status}")
    return status == "pass"
