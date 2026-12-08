"""Runtime hardware probing for GPU VRAM, GPU backends, system RAM, and CPU topology.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
All hardware limits are probed dynamically at runtime with no hardcoded 8 GB assumptions.
"""

from __future__ import annotations

import csv
import ctypes
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


logger = logging.getLogger(__name__)


NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
NVIDIA_QUERY = (
    "--query-gpu=index,name,driver_version,memory.total,memory.free,memory.used",
    "--format=csv,noheader,nounits",
)


@dataclass(frozen=True)
class GpuDevice:
    index: int
    name: str
    backend: str
    total_mib: int
    free_mib: int
    used_mib: int
    driver: str = ""

    @property
    def usable(self) -> bool:
        return self.total_mib > 0 and self.backend != "cpu"


@dataclass(frozen=True)
class HardwareProfile:
    platform_name: str
    cpu_count: int
    ram_total_mib: int
    ram_available_mib: int
    gpus: tuple[GpuDevice, ...]
    available_backends: tuple[str, ...]
    preferred_backend: str
    llama_server_backends: tuple[str, ...] = ()
    probe_notes: tuple[str, ...] = ()

    @property
    def has_gpu(self) -> bool:
        return any(gpu.usable for gpu in self.gpus)

    @property
    def primary_gpu(self) -> GpuDevice | None:
        usable = [gpu for gpu in self.gpus if gpu.usable]
        if not usable:
            return None
        return max(usable, key=lambda gpu: (gpu.free_mib, gpu.total_mib))

    @property
    def total_vram_mib(self) -> int:
        gpu = self.primary_gpu
        return gpu.total_mib if gpu is not None else 0

    @property
    def free_vram_mib(self) -> int:
        gpu = self.primary_gpu
        return gpu.free_mib if gpu is not None else 0

    @property
    def used_vram_mib(self) -> int:
        gpu = self.primary_gpu
        return gpu.used_mib if gpu is not None else 0

    @property
    def hardware_tier(self) -> str:
        """Classify hardware dynamically from probed VRAM and RAM."""
        if not self.has_gpu or self.preferred_backend == "cpu":
            return "cpu_only"
        total = self.total_vram_mib
        if total >= 11_500:
            return "high_vram"
        if total >= 6_500:
            return "mid_vram"
        if total >= 3_500:
            return "low_vram"
        return "constrained_vram"

    def to_dict(self) -> dict:
        return {
            "platform_name": self.platform_name,
            "cpu_count": self.cpu_count,
            "ram_total_mib": self.ram_total_mib,
            "ram_available_mib": self.ram_available_mib,
            "gpus": [asdict(gpu) for gpu in self.gpus],
            "available_backends": list(self.available_backends),
            "preferred_backend": self.preferred_backend,
            "llama_server_backends": list(self.llama_server_backends),
            "has_gpu": self.has_gpu,
            "total_vram_mib": self.total_vram_mib,
            "free_vram_mib": self.free_vram_mib,
            "used_vram_mib": self.used_vram_mib,
            "hardware_tier": self.hardware_tier,
            "probe_notes": list(self.probe_notes),
        }


def _run_probe_cmd(command: list[str], timeout: float = 4.0) -> str | None:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=timeout,
            creationflags=NO_WINDOW,
        )
        return (result.stdout or "") + ("\n" + result.stderr if result.stderr else "")
    except (OSError, subprocess.SubprocessError):
        return None


def probe_system_ram(
    *,
    platform_override: str | None = None,
    proc_meminfo_path: Path | None = None,
    run_cmd: Callable[[list[str]], str | None] = _run_probe_cmd,
) -> tuple[int, int, str | None]:
    """Return (total_mib, available_mib, note) for host system RAM."""
    plat = platform_override or sys.platform
    if plat == "win32":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    int(stat.ullTotalPhys // (1024 * 1024)),
                    int(stat.ullAvailPhys // (1024 * 1024)),
                    None,
                )
        except Exception as exc:
            return 0, 0, f"Windows RAM probe failed: {exc}"
        return 0, 0, "Windows GlobalMemoryStatusEx returned false."

    if plat.startswith("linux"):
        path = proc_meminfo_path or Path("/proc/meminfo")
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            total_kib = None
            avail_kib = None
            free_kib = None
            for line in text.splitlines():
                if line.startswith("MemTotal:"):
                    total_kib = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kib = int(line.split()[1])
                elif line.startswith("MemFree:"):
                    free_kib = int(line.split()[1])
            if total_kib is not None:
                avail = avail_kib if avail_kib is not None else (free_kib or 0)
                return total_kib // 1024, avail // 1024, None
        except (OSError, ValueError) as exc:
            return 0, 0, f"Linux /proc/meminfo probe failed: {exc}"
        return 0, 0, "Linux /proc/meminfo missing MemTotal."

    if plat == "darwin":
        total_raw = run_cmd(["sysctl", "-n", "hw.memsize"])
        if total_raw and total_raw.strip().isdigit():
            total_mib = int(total_raw.strip()) // (1024 * 1024)
            avail_mib = total_mib // 2
            vm = run_cmd(["vm_stat"])
            if vm:
                page_match = re.search(r"page size of (\d+) bytes", vm)
                page_size = int(page_match.group(1)) if page_match else 4096
                free_pages = 0
                for label in ("Pages free", "Pages inactive", "Pages speculative"):
                    match = re.search(rf"{label}:\s+(\d+)", vm)
                    if match:
                        free_pages += int(match.group(1))
                if free_pages > 0:
                    avail_mib = min(total_mib, (free_pages * page_size) // (1024 * 1024))
            return total_mib, avail_mib, None
        return 0, 0, "macOS sysctl hw.memsize unavailable."

    return 0, 0, f"Unsupported platform for RAM probe: {plat}"


def parse_nvidia_smi(output: str) -> list[GpuDevice]:
    devices: list[GpuDevice] = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) < 6:
            continue
        try:
            idx = int(row[0].strip())
            name = row[1].strip()
            driver = row[2].strip()
            total_mib = int(float(row[3].strip()))
            free_mib = int(float(row[4].strip()))
            used_mib = int(float(row[5].strip()))
            devices.append(
                GpuDevice(
                    index=idx,
                    name=name,
                    backend="cuda",
                    total_mib=total_mib,
                    free_mib=free_mib,
                    used_mib=used_mib,
                    driver=driver,
                )
            )
        except ValueError:
            continue
    return devices


def parse_rocm_smi(output: str) -> list[GpuDevice]:
    """Parse basic VRAM totals from rocm-smi --showmeminfo vram output."""
    totals: dict[int, int] = {}
    used: dict[int, int] = {}
    for line in output.splitlines():
        total_match = re.search(r"GPU\[(\d+)\].*VRAM Total Memory \(B\):\s*(\d+)", line, re.I)
        if total_match:
            totals[int(total_match.group(1))] = int(total_match.group(2)) // (1024 * 1024)
        used_match = re.search(r"GPU\[(\d+)\].*VRAM Total Used Memory \(B\):\s*(\d+)", line, re.I)
        if used_match:
            used[int(used_match.group(1))] = int(used_match.group(2)) // (1024 * 1024)
    devices: list[GpuDevice] = []
    for idx in sorted(totals):
        t = totals[idx]
        u = min(t, used.get(idx, 0))
        devices.append(
            GpuDevice(
                index=idx,
                name=f"AMD ROCm GPU {idx}",
                backend="rocm",
                total_mib=t,
                free_mib=max(0, t - u),
                used_mib=u,
            )
        )
    return devices


def parse_llama_devices(output: str) -> tuple[str, ...]:
    """Extract backend families reported by `llama-server --list-devices`."""
    backends: list[str] = []
    for token, name in (
        (r"\bCUDA\d*\b", "cuda"),
        (r"\bVulkan\d*\b", "vulkan"),
        (r"\bROCm\d*\b|\bHIP\d*\b", "rocm"),
        (r"\bMetal\b", "metal"),
        (r"\bSYCL\d*\b", "sycl"),
    ):
        if re.search(token, output, re.I) and name not in backends:
            backends.append(name)
    return tuple(backends)


def probe_hardware(
    *,
    server: Path | None = None,
    run_cmd: Callable[[list[str]], str | None] = _run_probe_cmd,
    which: Callable[[str], str | None] = shutil.which,
    platform_override: str | None = None,
) -> HardwareProfile:
    """Probe actual host GPU VRAM, backend availability, system RAM, and CPU count."""
    plat = platform_override or sys.platform
    cpu_count = max(1, os.cpu_count() or 1)
    ram_total_mib, ram_available_mib, ram_note = probe_system_ram(
        platform_override=plat,
        run_cmd=run_cmd,
    )
    notes: list[str] = []
    if ram_note:
        notes.append(ram_note)

    gpus: list[GpuDevice] = []
    backends: list[str] = []

    # 1. NVIDIA CUDA via nvidia-smi
    if which("nvidia-smi"):
        nv_out = run_cmd(["nvidia-smi", *NVIDIA_QUERY])
        if nv_out:
            parsed = parse_nvidia_smi(nv_out)
            if parsed:
                gpus.extend(parsed)
                backends.append("cuda")
        else:
            notes.append("nvidia-smi present but returned no GPU data.")

    # 2. AMD ROCm via rocm-smi
    if which("rocm-smi"):
        rocm_out = run_cmd(["rocm-smi", "--showmeminfo", "vram"])
        if rocm_out:
            parsed = parse_rocm_smi(rocm_out)
            if parsed:
                gpus.extend(parsed)
                if "rocm" not in backends:
                    backends.append("rocm")

    # 3. Vulkan capability check (useful for non-NVIDIA GPUs or fallback)
    if which("vulkaninfo"):
        vk_out = run_cmd(["vulkaninfo", "--summary"])
        if vk_out and re.search(r"GPU\d+|deviceName", vk_out, re.I):
            if "vulkan" not in backends:
                backends.append("vulkan")

    # 4. Apple Metal on macOS Apple Silicon (unified memory)
    if plat == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        if "metal" not in backends:
            backends.append("metal")
        if not gpus and ram_total_mib > 0:
            # Apple Silicon unified memory budget (~75% GPU-accessible)
            unified_total = int(ram_total_mib * 0.75)
            unified_free = min(unified_total, ram_available_mib)
            gpus.append(
                GpuDevice(
                    index=0,
                    name="Apple Silicon Unified GPU",
                    backend="metal",
                    total_mib=unified_total,
                    free_mib=unified_free,
                    used_mib=max(0, unified_total - unified_free),
                )
            )

    # 5. Optional llama-server device backend inspection
    llama_backends: tuple[str, ...] = ()
    server_path = Path(server) if server is not None else None
    if server_path is None:
        found = which("llama-server")
        if found:
            server_path = Path(found)
    if server_path is not None and server_path.is_file():
        list_out = run_cmd([str(server_path), "--list-devices"])
        if list_out:
            llama_backends = parse_llama_devices(list_out)

    # CPU is always available as a portable fallback backend
    if "cpu" not in backends:
        backends.append("cpu")

    # Determine preferred backend (intersect with llama_server_backends if probed)
    priority = ("cuda", "rocm", "metal", "vulkan", "cpu")
    preferred = "cpu"
    for candidate in priority:
        if candidate not in backends:
            continue
        if candidate != "cpu" and llama_backends and candidate not in llama_backends:
            continue
        if candidate == "cpu" or any(g.backend == candidate and g.usable for g in gpus) or candidate == "vulkan":
            preferred = candidate
            break

    return HardwareProfile(
        platform_name=platform.platform(),
        cpu_count=cpu_count,
        ram_total_mib=ram_total_mib,
        ram_available_mib=ram_available_mib,
        gpus=tuple(gpus),
        available_backends=tuple(backends),
        preferred_backend=preferred,
        llama_server_backends=llama_backends,
        probe_notes=tuple(notes),
    )


def simulate_hardware(
    *,
    vram_total_mib: int,
    vram_free_mib: int | None = None,
    ram_total_mib: int = 16_384,
    ram_available_mib: int = 10_240,
    cpu_count: int = 16,
    gpu_name: str | None = None,
    backend: str | None = None,
    driver: str = "621.47",
) -> HardwareProfile:
    """Create a deterministic HardwareProfile for unit testing and simulation."""
    if vram_total_mib <= 0 or backend == "cpu":
        return HardwareProfile(
            platform_name="Simulated-CPU",
            cpu_count=cpu_count,
            ram_total_mib=ram_total_mib,
            ram_available_mib=ram_available_mib,
            gpus=(),
            available_backends=("cpu",),
            preferred_backend="cpu",
            probe_notes=("simulated_hardware",),
        )
    resolved_backend = backend or "cuda"
    free = vram_free_mib if vram_free_mib is not None else int(vram_total_mib * 0.80)
    free = max(0, min(vram_total_mib, free))
    used = vram_total_mib - free
    name = gpu_name or f"Simulated {resolved_backend.upper()} GPU ({vram_total_mib} MiB)"
    gpu = GpuDevice(
        index=0,
        name=name,
        backend=resolved_backend,
        total_mib=vram_total_mib,
        free_mib=free,
        used_mib=used,
        driver=driver,
    )
    return HardwareProfile(
        platform_name=f"Simulated-{resolved_backend.upper()}",
        cpu_count=cpu_count,
        ram_total_mib=ram_total_mib,
        ram_available_mib=ram_available_mib,
        gpus=(gpu,),
        available_backends=(resolved_backend, "cpu"),
        preferred_backend=resolved_backend,
        probe_notes=("simulated_hardware",),
    )


@dataclass(frozen=True)
class VramVerificationResult:
    """Post-startup VRAM verification report to catch silent f16 KV fallbacks or OOM risk."""

    ok: bool
    profile_id: str
    expected_kv_cache_k: str
    expected_kv_cache_v: str
    expected_flash_attn: str
    total_vram_mib: int
    used_vram_mib: int
    free_vram_mib: int
    max_allowed_used_mib: int
    min_required_free_mib: int
    silent_f16_fallback_suspected: bool = False
    reason: str = "ok"

    def to_dict(self) -> dict:
        return asdict(self)


_SILENT_F16_LOG_RE = re.compile(
    r"(?:cache_type_v\s*[:=]\s*f16|kv_cache.*fallback.*f16|flash[\s_-]*attn(?:ention)?\s*[:=]\s*(?:off|disabled|0|false))",
    re.IGNORECASE,
)


def verify_loaded_vram(
    *,
    profile_id: str,
    kv_cache_k: str,
    kv_cache_v: str,
    flash_attn: str,
    context_size: int,
    hardware: HardwareProfile | None = None,
    probe_fn: Callable[[], HardwareProfile] = probe_hardware,
    server_log: str | None = None,
    min_free_headroom_mib: int = 384,
    max_used_ratio: float = 0.95,
) -> VramVerificationResult:
    """Log and verify loaded GPU VRAM after model startup to detect silent f16 KV fallbacks."""
    hw = hardware if hardware is not None else probe_fn()
    total = hw.total_vram_mib
    used = hw.used_vram_mib
    free = hw.free_vram_mib

    if not hw.has_gpu or total <= 0:
        result = VramVerificationResult(
            ok=True,
            profile_id=profile_id,
            expected_kv_cache_k=kv_cache_k,
            expected_kv_cache_v=kv_cache_v,
            expected_flash_attn=flash_attn,
            total_vram_mib=total,
            used_vram_mib=used,
            free_vram_mib=free,
            max_allowed_used_mib=0,
            min_required_free_mib=0,
            silent_f16_fallback_suspected=False,
            reason="cpu_or_no_gpu_telemetry",
        )
        logger.info("VRAM verification skipped for %s (no GPU telemetry).", profile_id)
        return result

    max_allowed_used = int(total * max_used_ratio)
    quantized_kv = kv_cache_v.lower() != "f16" or kv_cache_k.lower() != "f16"
    log_suggests_f16 = bool(server_log and quantized_kv and _SILENT_F16_LOG_RE.search(server_log))
    headroom_breached = free < min_free_headroom_mib or used > max_allowed_used

    # On 8GB cards running 12K/16K Q8_0 KV, silent f16 fallback pushes VRAM usage past ceiling.
    silent_f16 = log_suggests_f16 or (quantized_kv and context_size >= 12288 and headroom_breached)

    if log_suggests_f16:
        ok = False
        reason = (
            f"Silent f16 KV cache or disabled flash-attn detected in server log for {profile_id} "
            f"(used={used} MiB, free={free} MiB, total={total} MiB)."
        )
    elif headroom_breached:
        ok = False
        reason = (
            f"Loaded VRAM exceeded safe ceiling for {profile_id}: "
            f"used={used}/{total} MiB (free={free} MiB < {min_free_headroom_mib} MiB)."
        )
    else:
        ok = True
        reason = "ok"

    result = VramVerificationResult(
        ok=ok,
        profile_id=profile_id,
        expected_kv_cache_k=kv_cache_k,
        expected_kv_cache_v=kv_cache_v,
        expected_flash_attn=flash_attn,
        total_vram_mib=total,
        used_vram_mib=used,
        free_vram_mib=free,
        max_allowed_used_mib=max_allowed_used,
        min_required_free_mib=min_free_headroom_mib,
        silent_f16_fallback_suspected=silent_f16,
        reason=reason,
    )
    if ok:
        logger.info(
            "Loaded VRAM verified for %s (ctx=%d, kv=%s/%s, fa=%s): %d/%d MiB used (%d MiB free).",
            profile_id, context_size, kv_cache_k, kv_cache_v, flash_attn, used, total, free,
        )
    else:
        logger.warning(
            "Loaded VRAM verification FAILED for %s (ctx=%d, kv=%s/%s, fa=%s, silent_f16=%s): %s",
            profile_id, context_size, kv_cache_k, kv_cache_v, flash_attn, silent_f16, reason,
        )
    return result
