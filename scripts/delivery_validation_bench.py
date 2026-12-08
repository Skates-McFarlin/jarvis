"""Final end-to-end automated performance & stability benchmark for Jarvis delivery sign-off.

Measures on target Windows hardware and writes raw JSON + CSV artifacts:
1. Cold and warm UI startup time + single-process RSS (subprocess + in-process).
2. Window reopen latency (hide -> reopen standard & compact).
3. Qwen 3.5 9B readiness time, TTFT, and generation throughput (live probe + synthetic HTTP fixture).
4. Median and p95 composer typing latency during 60 tok/s streaming.
5. 5,500-item history load, scroll, and search filter performance.
6. Warm idle CPU, RAM (single-process RSS), and GPU VRAM consumption.
7. Voice response latency, barge-in cancellation latency, and concurrent
   inference + retrieval + voice stability under load.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import ctypes
from ctypes import wintypes
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _FileTime(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]


def process_rss_mib() -> tuple[float, float]:
    """Return (current_working_set_mib, peak_working_set_mib) for the current process."""
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(_ProcessMemoryCounters),
        wintypes.DWORD,
    )
    if not psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError()
    return (
        round(counters.WorkingSetSize / (1024**2), 2),
        round(counters.PeakWorkingSetSize / (1024**2), 2),
    )


def process_cpu_seconds() -> float:
    """Return total (kernel + user) CPU seconds consumed by the current process."""
    return time.process_time()


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * pct / 100.0) - 1))
    return round(ordered[idx], 3)


def query_nvidia_vram_mib() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"available": False, "error": proc.stderr.strip() or f"rc={proc.returncode}"}
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return {
            "available": True,
            "gpu_name": parts[0],
            "driver": parts[1],
            "total_mib": int(parts[2]),
            "used_mib": int(parts[3]),
            "free_mib": int(parts[4]),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _startup_child_mode(state_dir: Path) -> None:
    """Child process entrypoint: measure startup to first painted frame + single-process RSS."""
    t_import_start = time.perf_counter()
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from jarvis.config import Config
    from jarvis.ui.shell import JarvisShellWindow, ShellContext
    from jarvis.ui.theme import ThemeManager
    from jarvis.ui.tokens import ThemeMode

    t_imported = time.perf_counter()
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(["jarvis-bench"])
    app.setApplicationName("Jarvis")

    cfg = replace(Config.load(ROOT / "jarvis.toml"), state_dir=state_dir, project="bench_startup")
    theme = ThemeManager(app, initial_mode=ThemeMode.LIGHT)
    context = ShellContext.create(cfg)
    context.adapter.recover_on_startup()
    window = JarvisShellWindow(
        context,
        theme,
        enable_global_hotkey=False,
        enable_system_tray=False,
    )
    window.show()
    app.processEvents()
    window.repaint()
    app.processEvents()
    t_painted = time.perf_counter()
    rss_mib, peak_rss_mib = process_rss_mib()
    window.close()
    app.processEvents()

    print(
        json.dumps(
            {
                "import_ms": round((t_imported - t_import_start) * 1000.0, 2),
                "shell_init_to_paint_ms": round((t_painted - t_imported) * 1000.0, 2),
                "in_process_total_ms": round((t_painted - t_import_start) * 1000.0, 2),
                "rss_mib": rss_mib,
                "peak_rss_mib": peak_rss_mib,
            }
        )
    )


def measure_cold_and_warm_startup(runs: int = 3) -> dict[str, Any]:
    """Spawn fresh Python subprocesses to measure real process-to-first-paint startup + RSS."""
    all_runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="jarvis-startup-") as tmp:
        state_dir = Path(tmp)
        for idx in range(runs + 1):
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--startup-child", str(state_dir)],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            payload = json.loads(proc.stdout.strip().splitlines()[-1])
            payload["wall_spawn_to_exit_ms"] = wall_ms
            payload["run_index"] = idx
            payload["kind"] = "cold" if idx == 0 else "warm"
            all_runs.append(payload)

    cold = all_runs[0]
    warms = all_runs[1:]
    return {
        "cold_run": cold,
        "warm_runs": warms,
        "cold_startup_ms": cold["in_process_total_ms"],
        "cold_wall_ms": cold["wall_spawn_to_exit_ms"],
        "cold_rss_mib": cold["rss_mib"],
        "warm_startup_median_ms": round(statistics.median(r["in_process_total_ms"] for r in warms), 2),
        "warm_wall_median_ms": round(statistics.median(r["wall_spawn_to_exit_ms"] for r in warms), 2),
        "warm_rss_median_mib": round(statistics.median(r["rss_mib"] for r in warms), 2),
        "phase1_qt_prototype_targets": {"cold_ms": 430.6, "rss_mib": 77.6},
    }


def measure_qwen_and_fixture_inference() -> dict[str, Any]:
    """Probe live Qwen 3.5 9B runtime; if unavailable, record explicitly and run synthetic HTTP fixture."""
    from jarvis.config import Config, Endpoint
    from jarvis.core import Core
    from jarvis.hardware_probe import probe_hardware
    from jarvis.runtime import make_runtime
    from jarvis.state import State
    from tests.fixture_server import fixture_server, response_for

    cfg = Config.load(ROOT / "jarvis.toml")
    hw = probe_hardware()
    release = str(cfg.hardware.get("runtime_release", "b12977"))
    q4_file = str(cfg.hardware.get("Q4_K_M", {}).get("file", "Qwen3.5-9B-Q4_K_M.gguf"))
    llama_bin = Path(os.environ.get("LOCALAPPDATA", "")) / "JarvisRuntime" / release / "llama-server.exe"
    gguf_path = Path(os.environ.get("USERPROFILE", "")) / "JarvisModels" / q4_file

    live_probe: dict[str, Any] = {
        "live_status": "unavailable",
        "llama_server_bin_exists": llama_bin.is_file(),
        "gguf_q4_k_m_exists": gguf_path.is_file(),
        "llama_endpoint_reachable": False,
        "ollama_endpoint_reachable": False,
        "readiness_ms": None,
        "ttft_ms": None,
        "generation_tok_s": None,
    }
    for backend_name in ("llama", "ollama"):
        try:
            rt = make_runtime(replace(cfg, backend=backend_name, timeout_seconds=3), backend_name)
            t0 = time.perf_counter()
            rt.health()
            live_probe[f"{backend_name}_endpoint_reachable"] = True
            live_probe["live_status"] = f"reachable ({backend_name})"
            live_probe["readiness_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception as exc:
            live_probe[f"{backend_name}_error"] = str(exc)

    # Synthetic HTTP fixture measurement (real Runtime + Core + State over loopback HTTP)
    ttfts: list[float] = []
    totals: list[float] = []
    tokens_per_sec: list[float] = []
    with tempfile.TemporaryDirectory(prefix="jarvis-http-bench-") as tmp:
        with fixture_server(response_for) as server:
            f_cfg = replace(
                cfg,
                state_dir=Path(tmp),
                project="bench_http",
                backend="llama",
                endpoints={**cfg.endpoints, "llama": Endpoint(url=f"http://127.0.0.1:{server.server_port}", model="jarvis")},
            )
            state = State(f_cfg.state_dir / "jarvis.sqlite3", f_cfg.project)
            core = Core(f_cfg, state, make_runtime(f_cfg, "llama"))
            task_id = state.create("admin", "Benchmark HTTP client latency")
            for i in range(10):
                t0 = time.perf_counter()
                turn = core.ask(task_id, "Give a brief status summary.", mode="fast")
                dt_s = max(1e-6, time.perf_counter() - t0)
                if turn.first_text_ms is not None:
                    ttfts.append(float(turn.first_text_ms))
                totals.append(round(dt_s * 1000.0, 3))
                word_est = max(1, len((turn.text or "").split()))
                tokens_per_sec.append(round(word_est / dt_s, 2))

    return {
        "hardware_tier": hw.hardware_tier,
        "gpu": hw.gpus[0].name if hw.gpus else None,
        "live_qwen_35_9b": live_probe,
        "synthetic_http_fixture": {
            "mode": "synthetic_http_fixture",
            "n": len(totals),
            "ttft_p50_ms": percentile(ttfts, 50),
            "ttft_p95_ms": percentile(ttfts, 95),
            "turn_total_p50_ms": percentile(totals, 50),
            "turn_total_p95_ms": percentile(totals, 95),
            "client_effective_words_per_sec_median": round(statistics.median(tokens_per_sec), 2),
        },
    }


def measure_ui_interactive_suite(out_dir: Path) -> dict[str, Any]:
    """Run in-process Qt UI benchmarks: reopen, 60 tok/s typing, 5500-item history, warm idle."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QGuiApplication, QKeyEvent
    from PySide6.QtWidgets import QApplication

    from jarvis.config import Config
    from jarvis.runtime_events import RunCompletedEvent, RunStartedEvent, TokenDeltaEvent
    from jarvis.ui.history_model import HistoryItem
    from jarvis.ui.shell import JarvisShellWindow, ShellContext
    from jarvis.ui.theme import ThemeManager
    from jarvis.ui.tokens import ThemeMode

    app = QApplication.instance()
    if app is None:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication(["jarvis-ui-bench"])
    assert isinstance(app, QApplication)
    app.setApplicationName("Jarvis")

    with tempfile.TemporaryDirectory(prefix="jarvis-ui-bench-") as tmp:
        cfg = replace(Config.load(ROOT / "jarvis.toml"), state_dir=Path(tmp), project="ui_bench")
        theme = ThemeManager(app, initial_mode=ThemeMode.LIGHT)
        context = ShellContext.create(cfg)
        context.adapter.recover_on_startup()
        window = JarvisShellWindow(
            context,
            theme,
            enable_global_hotkey=False,
            enable_system_tray=False,
        )
        window.show()
        for _ in range(5):
            app.processEvents()

        # 1. Window reopen latency (20 iterations standard + 20 iterations compact)
        reopen_standard_ms: list[float] = []
        reopen_compact_ms: list[float] = []
        for _ in range(20):
            window.hide()
            app.processEvents()
            t0 = time.perf_counter()
            window.reopen_window(compact=False)
            app.processEvents()
            window.repaint()
            app.processEvents()
            reopen_standard_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))

        for _ in range(20):
            window.hide()
            app.processEvents()
            t0 = time.perf_counter()
            window.reopen_window(compact=True)
            app.processEvents()
            window.repaint()
            app.processEvents()
            reopen_compact_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))

        window.reopen_window(compact=False)
        app.processEvents()

        # 2. Composer typing latency during 60 tok/s streaming
        turn_id = "bench-stream-60tps"
        run_id = "bench-run-1"
        window.conversation_workspace.begin_user_turn(
            "Benchmark streaming markdown rendering while typing in composer.", turn_id
        )
        context.adapter.run_started.emit(
            RunStartedEvent(turn_id=turn_id, run_id=run_id, task_id=1, kind="ask", prompt="Benchmark")
        )
        app.processEvents()

        window.composer_input.clear()
        window.composer_input.setFocus()
        app.processEvents()

        sample_tokens = [
            "Jarvis ", "streams ", "**structured** ", "markdown ", "with ", "`code_blocks` ",
            "and ", "bounded ", "latency ", "at ", "sixty ", "tokens ", "per ", "second.\n",
        ]
        typing_latencies_ms: list[float] = []
        typed_chars = "The quick brown fox jumps over the lazy dog while Jarvis streams at 60 tokens per second smoothly."
        token_interval_s = 1.0 / 60.0  # 16.667 ms per token = 60 tok/s
        next_token_at = time.perf_counter()
        tokens_emitted = 0

        for idx, ch in enumerate(typed_chars):
            # Emit due streaming tokens at 60 tok/s cadence
            now = time.perf_counter()
            if now < next_token_at:
                time.sleep(max(0.0, next_token_at - now))
            tok = sample_tokens[tokens_emitted % len(sample_tokens)]
            context.adapter.token_delta.emit(
                TokenDeltaEvent(turn_id=turn_id, run_id=run_id, text=tok)
            )
            tokens_emitted += 1
            next_token_at = time.perf_counter() + token_interval_s

            # Measure real keystroke press + release + Qt event dispatch latency
            qt_key = Qt.Key.Key_Space if ch == " " else getattr(Qt.Key, f"Key_{ch.upper()}", Qt.Key.Key_A)
            t_key0 = time.perf_counter()
            press = QKeyEvent(QEvent.Type.KeyPress, qt_key, Qt.KeyboardModifier.NoModifier, ch)
            release = QKeyEvent(QEvent.Type.KeyRelease, qt_key, Qt.KeyboardModifier.NoModifier, ch)
            QApplication.sendEvent(window.composer_input, press)
            QApplication.sendEvent(window.composer_input, release)
            app.processEvents()
            typing_latencies_ms.append(round((time.perf_counter() - t_key0) * 1000.0, 3))

        context.adapter.run_completed.emit(
            RunCompletedEvent(
                turn_id=turn_id,
                run_id=run_id,
                status="completed",
                text="Stream complete.",
            )
        )
        app.processEvents()

        # Write typing latency raw CSV
        with (out_dir / "typing_latency_60tps.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["sample_index", "char", "latency_ms"])
            for i, (ch, lat) in enumerate(zip(typed_chars, typing_latencies_ms)):
                w.writerow([i, ch, lat])

        # 3. 5,500-item history load, scroll, and search filter performance
        history_count = 5500
        roles = ("admin", "marketing", "vision", "spec_prep")
        statuses = ("active", "waiting", "completed")
        items = [
            HistoryItem(
                task_id=i + 1,
                goal=f"Objective #{i + 1}: Quarterly roadmap and telemetry review",
                role=roles[i % len(roles)],
                status=statuses[i % len(statuses)],
                project="ui_bench",
                subtitle=f"{roles[i % len(roles)]} · {statuses[i % len(statuses)]}",
                search_text=f"objective #{i + 1} quarterly roadmap telemetry review {roles[i % len(roles)]} {statuses[i % len(statuses)]}",
            )
            for i in range(history_count)
        ]

        t_load0 = time.perf_counter()
        window.history_view.source_model.set_items(items)
        app.processEvents()
        history_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 3)

        # Programmatic scroll across 50 positions through the 5,500 items
        sb = window.history_view.verticalScrollBar()
        scroll_max = max(1, sb.maximum())
        scroll_frame_ms: list[float] = []
        for step in range(50):
            target_val = int((step / 49.0) * scroll_max)
            t_s0 = time.perf_counter()
            sb.setValue(target_val)
            app.processEvents()
            window.history_view.viewport().repaint()
            app.processEvents()
            scroll_frame_ms.append(round((time.perf_counter() - t_s0) * 1000.0, 3))

        # Filter search over 5,500 items
        t_filt0 = time.perf_counter()
        window.history_view.set_filter_query("Objective #499")
        app.processEvents()
        history_filter_ms = round((time.perf_counter() - t_filt0) * 1000.0, 3)
        filtered_visible = window.history_view.model().rowCount()
        window.history_view.set_filter_query("")
        app.processEvents()

        with (out_dir / "history_scroll_5500.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "frame_ms"])
            for i, ms in enumerate(scroll_frame_ms):
                w.writerow([i, ms])

        # 4. Warm idle CPU, RAM, and VRAM (5-second idle observation)
        # Clear heavy 5,500-item synthetic list back to realistic idle state
        window.history_view.source_model.set_items(items[:50])
        app.processEvents()
        vram_before = query_nvidia_vram_mib()
        cpu0 = process_cpu_seconds()
        wall0 = time.perf_counter()
        idle_rss_samples: list[float] = []
        for _ in range(10):
            time.sleep(0.5)
            app.processEvents()
            rss_now, _ = process_rss_mib()
            idle_rss_samples.append(rss_now)
        wall_idle_s = time.perf_counter() - wall0
        cpu_idle_s = process_cpu_seconds() - cpu0
        idle_cpu_pct = round((cpu_idle_s / max(1e-6, wall_idle_s)) * 100.0, 3)
        vram_after = query_nvidia_vram_mib()
        rss_final, peak_rss = process_rss_mib()

        window.close()
        app.processEvents()

    return {
        "reopen_latency": {
            "n_standard": len(reopen_standard_ms),
            "standard_p50_ms": percentile(reopen_standard_ms, 50),
            "standard_p95_ms": percentile(reopen_standard_ms, 95),
            "standard_max_ms": max(reopen_standard_ms),
            "n_compact": len(reopen_compact_ms),
            "compact_p50_ms": percentile(reopen_compact_ms, 50),
            "compact_p95_ms": percentile(reopen_compact_ms, 95),
            "tkinter_baseline_ms": 47.3,
        },
        "composer_typing_during_60tps": {
            "tokens_emitted": tokens_emitted,
            "target_rate_tok_s": 60.0,
            "keystrokes_measured": len(typing_latencies_ms),
            "p50_ms": percentile(typing_latencies_ms, 50),
            "p95_ms": percentile(typing_latencies_ms, 95),
            "p99_ms": percentile(typing_latencies_ms, 99),
            "max_ms": max(typing_latencies_ms),
            "tkinter_baseline": {"p50_ms": 5.9, "p95_ms": 9.5},
            "phase1_qt_prototype": {"p50_ms": 0.83, "p95_ms": 2.98},
        },
        "history_5500_items": {
            "item_count": history_count,
            "load_ms": history_load_ms,
            "scroll_steps": len(scroll_frame_ms),
            "scroll_frame_p50_ms": percentile(scroll_frame_ms, 50),
            "scroll_frame_p95_ms": percentile(scroll_frame_ms, 95),
            "scroll_frame_max_ms": max(scroll_frame_ms),
            "filter_ms": history_filter_ms,
            "filtered_matches": filtered_visible,
            "phase1_qt_prototype_load_ms": 6.6,
        },
        "warm_idle": {
            "observation_seconds": round(wall_idle_s, 2),
            "process_cpu_percent": idle_cpu_pct,
            "rss_median_mib": round(statistics.median(idle_rss_samples), 2),
            "rss_final_mib": rss_final,
            "peak_rss_mib": peak_rss,
            "vram_before": vram_before,
            "vram_after": vram_after,
            "vram_delta_mib": (
                vram_after["used_mib"] - vram_before["used_mib"]
                if vram_before.get("available") and vram_after.get("available")
                else None
            ),
        },
    }


def measure_concurrent_stability() -> dict[str, Any]:
    """Run concurrent inference + FTS5 retrieval + voice barge-in stability test."""
    from jarvis.config import Config
    from jarvis.knowledge import Knowledge
    from jarvis.runtime import make_runtime
    from jarvis.state import State
    from jarvis.turns import Turns
    from jarvis.voice import Voice
    from tests.fixture_server import fixture_server, response_for
    from tests.test_voice import FixtureMic, FixtureSpeaker, FixtureSpeech

    errors: list[str] = []
    inference_ms: list[float] = []
    retrieval_ms: list[float] = []
    voice_barge_in_ms: list[float] = []

    with tempfile.TemporaryDirectory(prefix="jarvis-concurrent-") as tmp:
        tmp_path = Path(tmp)
        docs_dir = tmp_path / "kb"
        docs_dir.mkdir()
        for i in range(15):
            (docs_dir / f"doc_{i}.md").write_text(
                f"# Operational Policy {i}\n\n"
                f"Section {i} specifies milestone alpha-{i} with target latency under 50ms.\n",
                encoding="utf-8",
            )

        with fixture_server(response_for) as server:
            from jarvis.config import Endpoint
            cfg = replace(
                Config.load(ROOT / "jarvis.toml"),
                state_dir=tmp_path / "state",
                project="concurrent_stability",
                backend="llama",
                endpoints={"llama": Endpoint(url=f"http://127.0.0.1:{server.server_port}", model="jarvis")},
            )
            state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
            kb = Knowledge(state)
            kb.sync(docs_dir, select=True)
            turns = Turns(cfg, state, make_runtime(cfg, "llama"))
            task_id = state.create("admin", "Concurrent stability verification")

            def _run_inference_worker() -> None:
                for i in range(12):
                    try:
                        t0 = time.perf_counter()
                        turns.ask(task_id, f"Summarize milestone alpha-{i % 5}.", mode="fast")
                        inference_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))
                    except Exception as exc:
                        errors.append(f"inference[{i}]: {exc}")

            def _run_retrieval_worker() -> None:
                for i in range(40):
                    try:
                        t0 = time.perf_counter()
                        with state.transaction() as db:
                            hits = kb.search(db, f"milestone alpha-{i % 15}", limit=5)
                        retrieval_ms.append(round((time.perf_counter() - t0) * 1000.0, 3))
                        if not hits:
                            errors.append(f"retrieval[{i}]: empty hits")
                    except Exception as exc:
                        errors.append(f"retrieval[{i}]: {exc}")

            def _run_voice_bargein_worker() -> None:
                prompt_text = "List the numbers from 1 to 500 in order, one number per line."
                for i in range(8):
                    speaker = FixtureSpeaker(hold=True)
                    speech = FixtureSpeech()
                    mic = FixtureMic()
                    voice = Voice(turns, speech, speech, mic, speaker)
                    try:
                        vturn = voice.submit_audio(task_id, [prompt_text], offline=False)
                        deadline = time.monotonic() + 10.0
                        while "first_audio" not in vturn.marks and not vturn.finished.is_set() and time.monotonic() < deadline:
                            time.sleep(0.005)
                        t_barge = time.perf_counter()
                        voice.stop()
                        barge_ms = round((time.perf_counter() - t_barge) * 1000.0, 3)
                        voice_barge_in_ms.append(barge_ms)
                        vturn.finished.wait(10.0)
                    except Exception as exc:
                        errors.append(f"voice[{i}]: {exc}")
                    finally:
                        voice.close()

            t_all0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=3) as pool:
                f1 = pool.submit(_run_inference_worker)
                f2 = pool.submit(_run_retrieval_worker)
                f3 = pool.submit(_run_voice_bargein_worker)
                f1.result()
                f2.result()
                f3.result()
            total_s = round(time.perf_counter() - t_all0, 3)

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors[:10],
        "wall_seconds": total_s,
        "inference_turns": len(inference_ms),
        "inference_p50_ms": percentile(inference_ms, 50),
        "inference_p95_ms": percentile(inference_ms, 95),
        "retrieval_queries": len(retrieval_ms),
        "retrieval_p50_ms": percentile(retrieval_ms, 50),
        "retrieval_p95_ms": percentile(retrieval_ms, 95),
        "voice_barge_in_turns": len(voice_barge_in_ms),
        "voice_barge_in_p50_ms": percentile(voice_barge_in_ms, 50),
        "voice_barge_in_p95_ms": percentile(voice_barge_in_ms, 95),
    }


def write_summary_csv(report: dict[str, Any], csv_path: Path) -> None:
    st = report["startup"]
    ui = report["ui_interactive"]
    inf = report["inference"]
    conc = report["concurrent_stability"]
    rows = [
        ("cold_ui_startup_ms", st["cold_startup_ms"], "ms", "430.6 ms (Phase 1 Qt prototype)"),
        ("warm_ui_startup_median_ms", st["warm_startup_median_ms"], "ms", "—"),
        ("cold_single_process_rss_mib", st["cold_rss_mib"], "MiB", "77.6 MiB (Phase 1 Qt prototype)"),
        ("warm_single_process_rss_mib", st["warm_rss_median_mib"], "MiB", "77.6 MiB (Phase 1 Qt prototype)"),
        ("window_reopen_standard_p50_ms", ui["reopen_latency"]["standard_p50_ms"], "ms", "47.3 ms (Tkinter baseline)"),
        ("window_reopen_standard_p95_ms", ui["reopen_latency"]["standard_p95_ms"], "ms", "47.3 ms (Tkinter baseline)"),
        ("window_reopen_compact_p50_ms", ui["reopen_latency"]["compact_p50_ms"], "ms", "47.3 ms (Tkinter baseline)"),
        ("composer_typing_60tps_p50_ms", ui["composer_typing_during_60tps"]["p50_ms"], "ms", "5.9 ms Tk / 0.83 ms Qt proto"),
        ("composer_typing_60tps_p95_ms", ui["composer_typing_during_60tps"]["p95_ms"], "ms", "9.5 ms Tk / 2.98 ms Qt proto"),
        ("history_5500_load_ms", ui["history_5500_items"]["load_ms"], "ms", "6.6 ms (Phase 1 Qt prototype)"),
        ("history_5500_scroll_p50_ms", ui["history_5500_items"]["scroll_frame_p50_ms"], "ms", "16.67 ms (60 fps budget)"),
        ("history_5500_scroll_p95_ms", ui["history_5500_items"]["scroll_frame_p95_ms"], "ms", "16.67 ms (60 fps budget)"),
        ("history_5500_filter_ms", ui["history_5500_items"]["filter_ms"], "ms", "—"),
        ("warm_idle_cpu_percent", ui["warm_idle"]["process_cpu_percent"], "%", "—"),
        ("warm_idle_rss_mib", ui["warm_idle"]["rss_median_mib"], "MiB", "—"),
        ("warm_idle_vram_delta_mib", ui["warm_idle"]["vram_delta_mib"], "MiB", "—"),
        ("qwen_live_status", inf["live_qwen_35_9b"]["live_status"], "status", "Requires provisioned GGUF + llama-server"),
        ("synthetic_http_ttft_p50_ms", inf["synthetic_http_fixture"]["ttft_p50_ms"], "ms", "synthetic_http_fixture"),
        ("concurrent_stability_passed", conc["passed"], "bool", "0 errors across inference+retrieval+voice"),
        ("concurrent_barge_in_p50_ms", conc["voice_barge_in_p50_ms"], "ms", "—"),
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "observed_value", "unit", "reference_target"])
        for row in rows:
            w.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "baseline" / "delivery-signoff")
    parser.add_argument("--startup-child", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.startup_child is not None:
        _startup_child_mode(args.startup_child)
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "startup": measure_cold_and_warm_startup(runs=3),
        "inference": measure_qwen_and_fixture_inference(),
        "ui_interactive": measure_ui_interactive_suite(args.out_dir),
        "concurrent_stability": measure_concurrent_stability(),
    }
    json_path = args.out_dir / "validation_metrics.json"
    csv_path = args.out_dir / "validation_metrics.csv"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_summary_csv(report, csv_path)
    print(json.dumps(report, indent=2))
    return 0 if report["concurrent_stability"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
