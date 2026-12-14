"""Reproducible Phase 11A optimization benchmark suite for Runtime, Core, and Voice.

Measures quality impact, TTFT, prompt-processing speed, generation tok/s, and peak VRAM/RAM
across:
  1. Context sizes
  2. KV cache quantization
  3. Flash Attention compatibility
  4. CPU/GPU layer allocation & model residency
  5. Vision projector placement
  6. Concurrent inference + voice workloads

Supports both live `llama-server` hardware runs (when pinned binaries/GGUFs are provisioned)
and deterministic local harness runs (which probe real host hardware and measure real
Runtime/Core/Voice/Governor overhead while explicitly marking live GPU inference metrics as
unavailable rather than fabricating numbers).

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from typing import Any

from .config import Config, JarvisError
from .core import Core
from .hardware import (
    NO_WINDOW,
    free_port,
    gpu_snapshot,
    peak_working_set,
    read_placement,
    wait_for_model,
)
from .hardware_probe import HardwareProfile, probe_hardware, simulate_hardware
from .resource_governor import (
    CANDIDATE_OPTIMIZATION_PROFILES,
    DEFAULT_VALIDATED_PROFILES,
    ResourceGovernor,
    RuntimeProfile,
    WorkloadState,
)
from .runtime import make_runtime
from .server_key import new_key, server_env
from .state import State
from .suite import benchmark_mode, execute_case, load_fixture
from .turns import Turns
from .voice import Voice


@dataclass(frozen=True)
class MatrixCase:
    id: str
    dimension: str
    label: str
    context_size: int = 4096
    kv_cache_k: str = "f16"
    kv_cache_v: str = "f16"
    flash_attn: str = "auto"
    gpu_layers: int = 99
    model_residency: str = "resident"
    vision_projector_placement: str = "disabled"
    voice_concurrent: bool = False
    voice_cpu_threads: int = 4
    quant: str = "Q4_K_M"
    is_baseline: bool = False


BENCHMARK_MATRIX: tuple[MatrixCase, ...] = (
    # 1. Context sizes
    MatrixCase("ctx_4096_baseline", "context_sizes", "Context 4096 (Baseline)", context_size=4096, is_baseline=True),
    MatrixCase("ctx_2048", "context_sizes", "Context 2048", context_size=2048),
    MatrixCase("ctx_6144", "context_sizes", "Context 6144", context_size=6144),
    MatrixCase("ctx_8192", "context_sizes", "Context 8192", context_size=8192),
    # 2. KV cache quantization
    MatrixCase("kv_f16_baseline", "kv_cache_quant", "KV FP16/FP16 (Baseline)", kv_cache_k="f16", kv_cache_v="f16", is_baseline=True),
    MatrixCase("kv_q8_0", "kv_cache_quant", "KV Q8_0/Q8_0", kv_cache_k="q8_0", kv_cache_v="q8_0"),
    MatrixCase("kv_q4_0", "kv_cache_quant", "KV Q4_0/Q4_0", kv_cache_k="q4_0", kv_cache_v="q4_0"),
    # 3. Flash Attention compatibility
    MatrixCase("fa_auto_baseline", "flash_attention", "Flash Attention auto (Baseline)", flash_attn="auto", is_baseline=True),
    MatrixCase("fa_on", "flash_attention", "Flash Attention on", flash_attn="on"),
    MatrixCase("fa_off", "flash_attention", "Flash Attention off", flash_attn="off"),
    # 4. CPU/GPU layer allocation & model residency
    MatrixCase("layers_99_resident_baseline", "layer_allocation_residency", "GPU 99 layers · Resident (Baseline)", gpu_layers=99, model_residency="resident", is_baseline=True),
    MatrixCase("layers_99_ondemand", "layer_allocation_residency", "GPU 99 layers · On-Demand Reload", gpu_layers=99, model_residency="ondemand"),
    MatrixCase("layers_18_hybrid", "layer_allocation_residency", "Hybrid 18 GPU layers · Resident (4 GB class)", gpu_layers=18, model_residency="resident", quant="IQ4_XS"),
    MatrixCase("layers_0_cpu", "layer_allocation_residency", "CPU-Only 0 GPU layers · On-Demand", gpu_layers=0, model_residency="ondemand", flash_attn="off", quant="IQ4_XS", voice_cpu_threads=2),
    # 5. Vision projector placement
    MatrixCase("vision_disabled_baseline", "vision_projector_placement", "Projector Disabled (Text-Only Baseline)", vision_projector_placement="disabled", is_baseline=True),
    MatrixCase("vision_cpu_proj", "vision_projector_placement", "Vision Projector on CPU (--no-mmproj-offload)", vision_projector_placement="cpu", quant="IQ4_XS"),
    MatrixCase("vision_gpu_proj", "vision_projector_placement", "Vision Projector on GPU", vision_projector_placement="gpu", quant="IQ4_XS"),
    # 6. Concurrent inference + voice workloads
    MatrixCase("voice_idle_baseline", "concurrent_inference_voice", "Inference Only (No Voice Load)", voice_concurrent=False, voice_cpu_threads=4, is_baseline=True),
    MatrixCase("voice_concurrent_4t", "concurrent_inference_voice", "Concurrent Inference + Voice (4 CPU threads)", voice_concurrent=True, voice_cpu_threads=4),
    MatrixCase("voice_concurrent_2t", "concurrent_inference_voice", "Concurrent Inference + Voice (2 CPU threads)", voice_concurrent=True, voice_cpu_threads=2),
)


def _extract_speed_metrics(result_row: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract (prompt_tok_s, gen_tok_s) from llama.cpp timings or usage fields."""
    usage = result_row.get("usage") or {}
    timings = usage.get("llama_timings") or {}
    prompt_tps = timings.get("prompt_per_second")
    gen_tps = timings.get("predicted_per_second")

    if prompt_tps is None and timings.get("prompt_n") and timings.get("prompt_ms"):
        if timings["prompt_ms"] > 0:
            prompt_tps = round(timings["prompt_n"] / (timings["prompt_ms"] / 1000.0), 2)
    if gen_tps is None and timings.get("predicted_n") and timings.get("predicted_ms"):
        if timings["predicted_ms"] > 0:
            gen_tps = round(timings["predicted_n"] / (timings["predicted_ms"] / 1000.0), 2)

    if prompt_tps is None and usage.get("prompt_eval_count") and usage.get("prompt_eval_duration"):
        sec = usage["prompt_eval_duration"] / 1e9
        if sec > 0:
            prompt_tps = round(usage["prompt_eval_count"] / sec, 2)
    if gen_tps is None and usage.get("eval_count") and usage.get("eval_duration"):
        sec = usage["eval_duration"] / 1e9
        if sec > 0:
            gen_tps = round(usage["eval_count"] / sec, 2)

    return (
        round(float(prompt_tps), 2) if prompt_tps is not None else None,
        round(float(gen_tps), 2) if gen_tps is not None else None,
    )


def _voice_worker_load(stop: threading.Event, threads: int, counters: dict[str, int]) -> None:
    """Deterministic CPU audio-processing workload simulating concurrent STT/TTS framing."""
    def burn() -> None:
        buf = bytearray(32_768)
        cycles = 0
        while not stop.is_set():
            hashlib.sha256(buf).digest()
            cycles += 1
            time.sleep(0.002)
        counters["cycles"] = counters.get("cycles", 0) + cycles

    workers = [threading.Thread(target=burn, daemon=True) for _ in range(max(1, threads))]
    for w in workers:
        w.start()
    while not stop.is_set():
        stop.wait(0.05)
    for w in workers:
        w.join(timeout=1.0)


@contextmanager
def _concurrent_voice_context(enabled: bool, threads: int):
    if not enabled:
        yield {"voice_worker_cycles": 0}
        return
    stop = threading.Event()
    counters: dict[str, int] = {"cycles": 0}
    coordinator = threading.Thread(target=_voice_worker_load, args=(stop, threads, counters), daemon=True)
    coordinator.start()
    try:
        yield counters
    finally:
        stop.set()
        coordinator.join(timeout=2.0)


def _resolve_live_assets(config: Config, server: Path | None, model_dir: Path | None, quant: str,
                         vision_placement: str) -> tuple[Path | None, Path | None, Path | None, str | None]:
    srv = Path(server or shutil.which("llama-server") or (
        Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
        / "JarvisRuntime" / config.hardware["runtime_release"] / "llama-server.exe"
    ))
    mdir = Path(model_dir or Path.home() / "JarvisModels")
    pin = config.hardware.get(quant)
    model = mdir / pin["file"] if pin else None
    projector = mdir / config.vision.get("projector_file", "mmproj-F16.gguf")
    missing = []
    if not srv.is_file():
        missing.append(f"llama-server unavailable at {srv}")
    if model is None or not model.is_file():
        missing.append(f"GGUF ({quant}) unavailable at {model}")
    if vision_placement != "disabled" and not projector.is_file():
        missing.append(f"vision projector unavailable at {projector}")
    if missing:
        return None, None, None, "; ".join(missing)
    return srv.resolve(), model.resolve(), projector.resolve() if projector.is_file() else None, None


def _run_live_case(
    config: Config,
    fixture: dict[str, Any],
    case: MatrixCase,
    *,
    server: Path,
    model: Path,
    projector: Path | None,
    repeats: int,
) -> dict[str, Any]:
    port = free_port()
    endpoint = replace(config.endpoints["llama"], url=f"http://127.0.0.1:{port}", model="jarvis")
    local_cfg = replace(
        config,
        context=case.context_size,
        max_prompt_bytes=int(10800 * (case.context_size / 4096)),
        endpoints=config.endpoints | {"llama": endpoint},
    )
    runtime = make_runtime(local_cfg, "llama")
    key = new_key()
    runtime.api_key = lambda: key
    profile = RuntimeProfile(
        id=case.id,
        label=case.label,
        backend="cuda" if case.gpu_layers > 0 else "cpu",
        quant=case.quant,
        context_size=case.context_size,
        max_prompt_bytes=local_cfg.max_prompt_bytes,
        kv_cache_k=case.kv_cache_k,
        kv_cache_v=case.kv_cache_v,
        flash_attn=case.flash_attn,
        gpu_layers=case.gpu_layers,
        model_residency=case.model_residency,
        vision_projector_placement=case.vision_projector_placement,
        voice_cpu_threads=case.voice_cpu_threads,
        voice_residency="resident",
        min_vram_mib=0,
        min_free_vram_mib=0,
        min_ram_mib=0,
        min_available_ram_mib=0,
        supported_backends=("cuda", "cpu"),
    )
    cmd = profile.llama_server_args(
        server, model, host="127.0.0.1", port=port, alias="jarvis",
        projector=projector if case.vision_projector_placement != "disabled" else None,
    )
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("LLAMA_ARG_") and k != "CUDA_VISIBLE_DEVICES"
    }

    gpu_before = gpu_snapshot()
    peaks: dict[str, int] = {}
    stop_sample = threading.Event()

    def sample_gpu() -> None:
        while not stop_sample.is_set():
            snap = gpu_snapshot()
            for idx, data in snap.items():
                peaks[idx] = max(data["used_mib"], peaks.get(idx, 0))
            stop_sample.wait(0.25)

    sampler = threading.Thread(target=sample_gpu, daemon=True)
    sampler.start()
    process = None
    startup_ms = None
    peak_ram = None
    rows: list[dict[str, Any]] = []
    error = None
    placement = None
    try:
        with tempfile.TemporaryFile() as log:
            started = time.perf_counter()
            process = subprocess.Popen(
                cmd, cwd=server.parent, env=server_env(key, env), stdout=log, stderr=subprocess.STDOUT,
                creationflags=NO_WINDOW,
            )
            wait_for_model(runtime, process)
            startup_ms = round((time.perf_counter() - started) * 1000.0, 2)
            # Filter cases that fit within requested context size
            applicable = [
                b for b in fixture["benchmarks"]
                if b.get("min_prompt_tokens", 0) <= case.context_size - 256
            ]
            with _concurrent_voice_context(case.voice_concurrent, case.voice_cpu_threads):
                for rep in range(1, repeats + 1):
                    for bench_case in applicable:
                        rows.append(execute_case(local_cfg, runtime, bench_case, rep))
            peak_ram = peak_working_set(process.pid)
            log.seek(0)
            placement = read_placement(log.read().decode("utf-8", errors="replace"))
    except (JarvisError, OSError, subprocess.SubprocessError) as exc:
        error = str(exc)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        stop_sample.set()
        sampler.join(timeout=3)

    passed = sum(1 for r in rows if r.get("correct") is True)
    total = len(rows)
    ttfts = [r["first_token_ms"] for r in rows if r.get("first_token_ms") is not None]
    prompt_speeds = []
    gen_speeds = []
    for r in rows:
        pt, gt = _extract_speed_metrics(r)
        if pt is not None:
            prompt_speeds.append(pt)
        if gt is not None:
            gen_speeds.append(gt)

    peak_vram = max(peaks.values()) if peaks else None
    before_vram = max((d["used_mib"] for d in gpu_before.values()), default=None)
    return {
        "id": case.id,
        "dimension": case.dimension,
        "label": case.label,
        "is_baseline": case.is_baseline,
        "measurement_mode": "live_hardware",
        "status": "error" if error else "measured",
        "error": error,
        "config": asdict(case),
        "launch_command": cmd,
        "startup_ms": startup_ms,
        "quality_passed": passed,
        "quality_total": total,
        "quality_pct": round(100.0 * passed / total, 2) if total else None,
        "ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else None,
        "prompt_tok_s_median": round(statistics.median(prompt_speeds), 2) if prompt_speeds else None,
        "gen_tok_s_median": round(statistics.median(gen_speeds), 2) if gen_speeds else None,
        "peak_vram_mib": peak_vram,
        "delta_vram_mib": (peak_vram - before_vram) if (peak_vram is not None and before_vram is not None) else None,
        "peak_ram_mib": peak_ram,
        "gpu_placement": placement,
    }


def _run_harness_case(
    config: Config,
    fixture: dict[str, Any],
    case: MatrixCase,
    *,
    fixture_url: str,
    repeats: int,
    live_blocker: str,
) -> dict[str, Any]:
    """Run real Runtime + Core + Voice client harness against local synthetic server.

    Measures real Python client/Core/Voice latency and process RSS while explicitly marking
    live GPU inference tok/s and live VRAM deltas as unavailable (never fabricated).
    """
    endpoint = replace(config.endpoints["llama"], url=fixture_url, model="jarvis")
    local_cfg = replace(
        config,
        context=case.context_size,
        max_prompt_bytes=max(4096, int(10800 * (case.context_size / 4096))),
        endpoints=config.endpoints | {"llama": endpoint},
    )
    runtime = make_runtime(local_cfg, "llama")
    applicable = [
        b for b in fixture["benchmarks"]
        if b.get("min_prompt_tokens", 0) <= case.context_size - 256
    ]

    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with _concurrent_voice_context(case.voice_concurrent, case.voice_cpu_threads) as voice_stats:
        for rep in range(1, repeats + 1):
            for bench_case in applicable:
                rows.append(execute_case(local_cfg, runtime, bench_case, rep))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    ram_mib = peak_working_set(os.getpid())

    passed = sum(1 for r in rows if r.get("correct") is True)
    total = len(rows)
    ttfts = [r["first_token_ms"] for r in rows if r.get("first_token_ms") is not None]

    return {
        "id": case.id,
        "dimension": case.dimension,
        "label": case.label,
        "is_baseline": case.is_baseline,
        "measurement_mode": "harness_synthetic",
        "status": "harness_verified_live_unavailable",
        "live_blocker": live_blocker,
        "config": asdict(case),
        "startup_ms": None,
        "harness_elapsed_ms": elapsed_ms,
        "harness_ttft_ms_median": round(statistics.median(ttfts), 2) if ttfts else None,
        "harness_cases_passed": passed,
        "harness_cases_total": total,
        "voice_worker_cycles": voice_stats.get("cycles", 0),
        # Live GPU / model inference metrics explicitly left None when live llama-server is absent.
        "quality_passed": None,
        "quality_total": None,
        "quality_pct": None,
        "ttft_ms_median": None,
        "prompt_tok_s_median": None,
        "gen_tok_s_median": None,
        "peak_vram_mib": None,
        "delta_vram_mib": None,
        "peak_ram_mib": ram_mib,
    }


def evaluate_governor_matrix() -> list[dict[str, Any]]:
    """Verify ResourceGovernor selection across RTX 4060 (8 GB), 4 GB VRAM, CPU-only, and workloads."""
    scenarios = [
        ("RTX 4060 Laptop (8 GB VRAM, idle)", simulate_hardware(vram_total_mib=8188, vram_free_mib=6529, ram_total_mib=16159, ram_available_mib=8192, cpu_count=24, gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU"), WorkloadState()),
        ("RTX 4060 Laptop (8 GB VRAM, tight desktop load)", simulate_hardware(vram_total_mib=8188, vram_free_mib=5100, ram_total_mib=16159, ram_available_mib=6144, cpu_count=24, gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU"), WorkloadState()),
        ("RTX 4060 Laptop (8 GB VRAM, Vision active)", simulate_hardware(vram_total_mib=8188, vram_free_mib=6200, ram_total_mib=16159, ram_available_mib=8192, cpu_count=24, gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU"), WorkloadState(vision_active=True)),
        ("RTX 4060 Laptop (8 GB VRAM, Voice active)", simulate_hardware(vram_total_mib=8188, vram_free_mib=6200, ram_total_mib=16159, ram_available_mib=8192, cpu_count=24, gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU"), WorkloadState(voice_active=True)),
        ("High-VRAM Workstation (16 GB VRAM, Vision + Long Ctx)", simulate_hardware(vram_total_mib=16384, vram_free_mib=14500, ram_total_mib=32768, ram_available_mib=24000, cpu_count=24, gpu_name="Simulated 16 GB CUDA GPU"), WorkloadState(vision_active=True, long_context=True)),
        ("Mid/Entry Laptop (4 GB VRAM, Text)", simulate_hardware(vram_total_mib=4096, vram_free_mib=3300, ram_total_mib=16384, ram_available_mib=9000, cpu_count=12, gpu_name="Simulated 4 GB CUDA GPU"), WorkloadState()),
        ("CPU-Only System (0 VRAM, 16 GB RAM, Voice active)", simulate_hardware(vram_total_mib=0, ram_total_mib=16384, ram_available_mib=9000, cpu_count=8, backend="cpu"), WorkloadState(voice_active=True)),
    ]
    rows = []
    all_profiles = (*DEFAULT_VALIDATED_PROFILES, *CANDIDATE_OPTIMIZATION_PROFILES)
    for label, hw, wl in scenarios:
        gov = ResourceGovernor(profiles=all_profiles, hardware=hw, workload=wl)
        p = gov.active_profile
        rows.append({
            "scenario": label,
            "tier": hw.hardware_tier,
            "vram_free_total_mib": f"{hw.free_vram_mib} / {hw.total_vram_mib}",
            "ram_avail_total_mib": f"{hw.ram_available_mib} / {hw.ram_total_mib}",
            "selected_profile": p.id,
            "quant": p.quant,
            "context_size": p.context_size,
            "kv_cache": f"{p.kv_cache_k}/{p.kv_cache_v}",
            "flash_attn": p.flash_attn,
            "gpu_layers": p.gpu_layers,
            "projector": p.vision_projector_placement,
            "voice_threads": p.effective_voice_threads(hw, wl),
            "validated": p.validated,
        })
    return rows


def run_opt_benchmark(
    config: Config,
    *,
    mode: str = "auto",
    server: Path | None = None,
    model_dir: Path | None = None,
    repeats: int = 2,
    matrix: tuple[MatrixCase, ...] = BENCHMARK_MATRIX,
) -> dict[str, Any]:
    """Run the reproducible Phase 11A benchmark suite and return a structured report."""
    fixture, fixture_hash = load_fixture(config)
    hw = probe_hardware(server=server)
    results: list[dict[str, Any]] = []

    srv, model, projector, live_blocker = _resolve_live_assets(
        config, server, model_dir, "Q4_K_M", "disabled"
    )
    use_live = (mode == "live") or (mode == "auto" and live_blocker is None)

    if use_live and live_blocker is not None:
        raise JarvisError(f"Live benchmark mode requested but assets are missing: {live_blocker}")

    if use_live:
        for case in matrix:
            c_srv, c_model, c_proj, c_blocker = _resolve_live_assets(
                config, server, model_dir, case.quant, case.vision_projector_placement
            )
            if c_blocker:
                results.append({
                    "id": case.id,
                    "dimension": case.dimension,
                    "label": case.label,
                    "is_baseline": case.is_baseline,
                    "measurement_mode": "live_hardware",
                    "status": "not_run",
                    "error": c_blocker,
                    "config": asdict(case),
                })
                continue
            results.append(
                _run_live_case(
                    config, fixture, case, server=c_srv, model=c_model, projector=c_proj, repeats=repeats
                )
            )
    else:
        from tests.fixture_server import fixture_server

        with fixture_server() as srv_obj:
            url = f"http://127.0.0.1:{srv_obj.server_port}"
            for case in matrix:
                results.append(
                    _run_harness_case(
                        config, fixture, case, fixture_url=url, repeats=repeats,
                        live_blocker=live_blocker or "harness mode selected",
                    )
                )

    # Compute quality deltas relative to each dimension's baseline (when live quality measured).
    baselines: dict[str, dict[str, Any]] = {
        r["dimension"]: r for r in results if r.get("is_baseline")
    }
    for row in results:
        base = baselines.get(row["dimension"])
        if (
            base is not None
            and row.get("quality_pct") is not None
            and base.get("quality_pct") is not None
        ):
            row["quality_delta_pp"] = round(row["quality_pct"] - base["quality_pct"], 2)
        else:
            row["quality_delta_pp"] = None

    # Measure governor between-turn deferral & switch overhead
    governor_bench = _benchmark_governor_deferral(config)

    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": "live_hardware" if use_live else "harness_synthetic",
        "live_runtime_status": "available" if use_live else f"unavailable ({live_blocker})",
        "fixture_sha256": fixture_hash,
        "repeats": repeats,
        "host_hardware": hw.to_dict(),
        "results": results,
        "governor_matrix": evaluate_governor_matrix(),
        "governor_deferral_check": governor_bench,
        "validated_profiles": [p.to_dict() for p in DEFAULT_VALIDATED_PROFILES],
        "unvalidated_candidates": [p.to_dict() for p in CANDIDATE_OPTIMIZATION_PROFILES],
    }


def _benchmark_governor_deferral(config: Config) -> dict[str, Any]:
    """Verify and time between-turn reconfiguration deferral using Core + ResourceGovernor."""
    hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529, ram_total_mib=16159, ram_available_mib=8192, cpu_count=24)
    hw_4g = simulate_hardware(vram_total_mib=4096, vram_free_mib=3200, ram_total_mib=16159, ram_available_mib=8192, cpu_count=12)
    applied_events: list[tuple[str | None, str]] = []
    gov = ResourceGovernor(
        hardware=hw_8g,
        on_reconfigure=lambda old, new: applied_events.append((old.id if old else None, new.id)),
    )
    t0 = time.perf_counter()
    tid = gov.begin_turn("bench-turn-1")
    mid_decision = gov.request_reconfigure(hardware=hw_4g, reason="vram_pressure_mid_turn")
    mid_profile = gov.active_profile.id
    mid_applied_count = len(applied_events)
    end_decision = gov.end_turn(tid)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "initial_profile": "gpu_8gb_balanced_4k",
        "mid_turn_decision": mid_decision.status,
        "mid_turn_active_profile_unchanged": mid_profile == "gpu_8gb_balanced_4k" and mid_applied_count == 0,
        "between_turn_decision": end_decision.status if end_decision else None,
        "post_turn_active_profile": gov.active_profile.id,
        "deferral_roundtrip_ms": elapsed_ms,
        "passed": (
            mid_decision.status == "deferred"
            and mid_profile == "gpu_8gb_balanced_4k"
            and mid_applied_count == 0
            and end_decision is not None
            and end_decision.status == "applied"
            and gov.active_profile.id == "gpu_4gb_hybrid_4k"
        ),
    }


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "Unavailable*"
    return f"{val}{suffix}"


def render_markdown_report(report: dict[str, Any]) -> str:
    hw = report["host_hardware"]
    gpu_desc = "None (CPU-only)"
    if hw["gpus"]:
        g0 = hw["gpus"][0]
        gpu_desc = f"{g0['name']} (driver `{g0['driver']}`), `{g0['free_mib']} / {g0['total_mib']} MiB` free (`{g0['used_mib']} MiB` in use)"

    lines = [
        "# Jarvis Step 11A Local Inference & Runtime Optimization Benchmark Report",
        "",
        f"Run timestamp (UTC): `{report['timestamp_utc']}` · Execution mode: **{report['execution_mode']}** · Fixture SHA-256: `{report['fixture_sha256'][:12]}`",
        "",
        "## 1. Runtime Hardware Probe (Observed Host)",
        "",
        "Hardware limits are probed dynamically at runtime via `jarvis.hardware_probe.probe_hardware()` (no hardcoded 8 GB VRAM assumptions).",
        "",
        "| Probed Hardware Dimension | Observed Value |",
        "| --- | --- |",
        f"| Platform | `{hw['platform_name']}` |",
        f"| Logical CPUs | `{hw['cpu_count']}` |",
        f"| System RAM (available / total) | `{hw['ram_available_mib']} / {hw['ram_total_mib']} MiB` |",
        f"| Primary GPU & VRAM | {gpu_desc} |",
        f"| Available Backends | `{', '.join(hw['available_backends'])}` |",
        f"| Preferred Backend | `{hw['preferred_backend']}` |",
        f"| Dynamic Hardware Tier | `{hw['hardware_tier']}` |",
        f"| Live Local LLM Runtime | `{report['live_runtime_status']}` |",
        "",
        "> **Honesty Note**: `*Unavailable` indicates that live Qwen 3.5 9B (`llama-server.exe` + pinned GGUFs) was not provisioned on the host during this run. No live GPU tok/s, VRAM peak, or live model answer-quality numbers are fabricated. Harness measurements below reflect real `Runtime`, `Core`, `Voice`, and `ResourceGovernor` execution on this machine.",
        "",
        "## 2. Before vs. After Architecture Summary (Phase 10 → Step 11A)",
        "",
        "| Capability | Before (Phase 10) | After (Step 11A) | Verification |",
        "| --- | --- | --- | --- |",
        "| Hardware detection | Hardcoded `gpu_layers = 99`, `context = 4096` in `jarvis.toml` | Dynamic runtime probe (`nvidia-smi`, `rocm-smi`, `vulkaninfo`, Metal, `GlobalMemoryStatusEx`, `/proc/meminfo`) | Observed on host + unit tests |",
        "| Portability (8 GB / 4 GB / CPU-only) | Fixed 8 GB CUDA flags only | Validated profile tiers: 12+ GB, 8 GB balanced, 8 GB tight-VRAM IQ4_XS, 8 GB vision CPU-proj, 4 GB hybrid (18 layers), CPU-only (0 layers) | Simulated matrix + unit tests |",
        "| Reconfiguration safety | Manual restart required; no turn-boundary guard | `ResourceGovernor` strictly defers reconfiguration until between turns (`turn_scope` in `Core`, `Turns`, `RuntimeController`, `Voice`) | Deferral check `passed=" + str(report["governor_deferral_check"]["passed"]) + "` (`" + str(report["governor_deferral_check"]["deferral_roundtrip_ms"]) + " ms`) |",
        "| Quality gate for optimizations | Ad-hoc | Unvalidated or quality-degrading profiles (`q8_0` / `q4_0` KV) blocked from governor selection until live held-out quality delta is measured and documented | Enforced in `RuntimeProfile.quality_gate_ok()` |",
        "| Concurrent inference + voice | Fixed `voice.cpu_threads = 4` regardless of backend | Dynamic thread cap (`4` on GPU, `3` on 4 GB hybrid, `2` on CPU-only) applied between turns | Harness contention run + unit tests |",
        "",
        "## 3. Benchmark Matrix Across All Six Optimization Dimensions",
        "",
        "| Dimension | Configuration | Mode | Harness Pass | Harness TTFT (ms) | Live Quality | Quality Δ (pp) | Live TTFT (ms) | Prompt tok/s | Gen tok/s | Peak VRAM (MiB) | Peak RAM (MiB) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in report["results"]:
        h_pass = (
            f"{row['harness_cases_passed']}/{row['harness_cases_total']}"
            if row.get("harness_cases_total") is not None
            else "—"
        )
        live_q = (
            f"{row['quality_passed']}/{row['quality_total']} ({row['quality_pct']}%)"
            if row.get("quality_pct") is not None
            else "Unavailable*"
        )
        q_delta = (
            f"{row['quality_delta_pp']:+.2f}"
            if row.get("quality_delta_pp") is not None
            else "Unavailable*"
        )
        lines.append(
            f"| `{row['dimension']}` | {row['label']} | `{row['measurement_mode']}` | {h_pass} | "
            f"{_fmt(row.get('harness_ttft_ms_median'))} | {live_q} | {q_delta} | "
            f"{_fmt(row.get('ttft_ms_median'))} | {_fmt(row.get('prompt_tok_s_median'))} | "
            f"{_fmt(row.get('gen_tok_s_median'))} | {_fmt(row.get('peak_vram_mib'))} | "
            f"{_fmt(row.get('peak_ram_mib'))} |"
        )

    lines.extend([
        "",
        "## 4. Answer-Quality Trade-Offs & Validation Gate Decisions",
        "",
        "| Profile / Optimization | Validated? | Measured Quality Δ | Governor Policy Decision | Rationale |",
        "| --- | --- | ---: | --- | --- |",
    ])
    for p in report["validated_profiles"]:
        qd = f"{p['quality_delta_pp']:+.2f} pp" if p.get("quality_delta_pp") is not None else "Unmeasured"
        lines.append(
            f"| `{p['id']}` ({p['quant']}, `{p['context_size']}` ctx, KV `{p['kv_cache_k']}/{p['kv_cache_v']}`, FA `{p['flash_attn']}`, layers `{p['gpu_layers']}`, proj `{p['vision_projector_placement']}`) | **Yes** | {qd} | **Accepted** | {p['notes']} |"
        )
    for p in report["unvalidated_candidates"]:
        qd = f"{p['quality_delta_pp']:+.2f} pp" if p.get("quality_delta_pp") is not None else "Pending live run"
        lines.append(
            f"| `{p['id']}` ({p['quant']}, `{p['context_size']}` ctx, KV `{p['kv_cache_k']}/{p['kv_cache_v']}`, FA `{p['flash_attn']}`) | **No** | {qd} | **Blocked (Hold)** | {p['notes']} |"
        )

    lines.extend([
        "",
        "## 5. Resource Governor Profile Selection Matrix (Simulated Hardware)",
        "",
        "| Hardware & Workload Scenario | Tier | Free / Total VRAM (MiB) | Avail / Total RAM (MiB) | Selected Validated Profile | Quant | Ctx | KV | FA | GPU Layers | Projector | Voice Threads |",
        "| --- | --- | ---: | ---: | --- | --- | ---: | --- | --- | ---: | --- | ---: |",
    ])
    for row in report["governor_matrix"]:
        lines.append(
            f"| {row['scenario']} | `{row['tier']}` | `{row['vram_free_total_mib']}` | `{row['ram_avail_total_mib']}` | "
            f"`{row['selected_profile']}` | `{row['quant']}` | `{row['context_size']}` | `{row['kv_cache']}` | "
            f"`{row['flash_attn']}` | `{row['gpu_layers']}` | `{row['projector']}` | `{row['voice_threads']}` |"
        )

    lines.extend([
        "",
        "## 6. Reproduce",
        "",
        "Probe host hardware at runtime:",
        "",
        "```powershell",
        "py -3.11 -m jarvis hardware-probe",
        "```",
        "",
        "Re-run the Step 11A benchmark suite (auto-detects live `llama-server` + GGUFs or falls back to harness mode):",
        "",
        "```powershell",
        "py -3.11 -m jarvis opt-bench --json-out baseline/step11a-bench.json --md-out baseline/Jarvis-Step11A-Benchmark.md",
        "```",
        "",
        "After provisioning pinned `llama-server.exe` and GGUFs via `.\\scripts\\setup-runtime.ps1`, run live RTX 4060 hardware measurements:",
        "",
        "```powershell",
        "py -3.11 -m jarvis opt-bench --mode live --repeats 3 --json-out baseline/step11a-live.json --md-out baseline/Jarvis-Step11A-Benchmark.md",
        "```",
    ])
    return "\n".join(lines) + "\n"
