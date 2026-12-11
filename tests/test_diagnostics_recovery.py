"""Verification tests for Step 11B: graceful runtime failure recovery and Diagnostics & Tuning view.

Verifies:
- Simulated VRAM OOM recovery (safe fallback profile + structured error event + completion).
- Simulated RAM OOM recovery and unavailable GPU acceleration -> CPU fallback.
- Simulated inference backend crash recovery (bounded retry/fallback, never silent hang).
- Preset switching between turns (immediate when idle, strictly deferred mid-turn).
- One-click Restore Known-Good Defaults behavior.
- PySide6 Diagnostics & Tuning view:
  - Live hardware polling ONLY when view is open/visible (zero background polling when closed).
  - Default conversation UI completely free of hardware telemetry.
  - Phase 2B scrubbed diagnostic bundle export trigger.
  - Zero inline setStyleSheet() in diagnostics_tuning.py.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel

from jarvis.config import Config, Endpoint, JarvisError, Mode
from jarvis.context_budget import estimate_messages_tokens
from jarvis.core import Core
from jarvis.errors import RuntimeFailureError, classify_error, classify_runtime_failure, context_overflow_sizes
from jarvis.hardware_probe import simulate_hardware
from jarvis.resource_governor import (
    CANDIDATE_OPTIMIZATION_PROFILES,
    DEFAULT_VALIDATED_PROFILES,
    ResourceGovernor,
    WorkloadState,
)
from jarvis.runtime import Result, RuntimeRecoveryEvent
from jarvis.runtime_events import EventEmitter, PhaseChangedEvent, RunErrorEvent
from jarvis.state import State
from jarvis.ui.diagnostics_tuning import DiagnosticsTuningView
from jarvis.ui.layout_state import LayoutMode
from jarvis.ui.shell import JarvisShellWindow, ShellContext
from jarvis.ui.theme import ThemeManager
from jarvis.ui.tokens import ThemeMode


def _make_test_config(root: Path) -> Config:
    return Config(
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        backend="llama",
        project="step11b-test",
        context=4096,
        timeout_seconds=10.0,
        max_history_pairs=4,
        max_prompt_bytes=10800,
        endpoints={
            "llama": Endpoint(url="http://127.0.0.1:8080", model="qwen3.5-9b"),
            "ollama": Endpoint(url="http://127.0.0.1:11434", model="qwen3.5:9b"),
        },
        modes={
            "fast": Mode(max_tokens=512, temperature=0.7, top_p=0.8, top_k=20),
            "thinking": Mode(max_tokens=1024, temperature=0.6, top_p=0.95, top_k=20),
        },
        hardware={"gpu_layers": 99},
        config_dir=root,
    )


class _ScriptedRuntime:
    """Deterministic fake Runtime that replays scripted failures and recoveries."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[dict] = []
        self.context = 4096

    def generate(
        self,
        messages,
        mode_name,
        mode,
        on_text=None,
        cancel_after_first=False,
        *,
        tools=None,
        envelope=None,
        cancel=None,
        private_image=False,
    ):
        self.calls.append({"mode_name": mode_name, "context": self.context, "max_tokens": mode.max_tokens})
        if not self.script:
            raise AssertionError("ScriptedRuntime ran out of scripted responses.")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(on_text)
        if on_text is not None:
            on_text(step)
        return Result(text=step, finish_reason="stop", chunks=1)


class RuntimeFailureRecoveryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = _make_test_config(self.root)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self.task = self.state.create("admin", "Test runtime recovery")

    def tearDown(self):
        self._tmp.cleanup()

    def test_simulated_vram_oom_recovers_to_safer_profile_with_structured_event(self):
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        gov = ResourceGovernor(profiles=DEFAULT_VALIDATED_PROFILES, hardware=hw_8g, workload=WorkloadState())
        self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")

        runtime = _ScriptedRuntime([
            JarvisError("HTTP 500 Internal Server Error. CUDA out of memory: cudaMalloc failed"),
            "Recovered response on lighter profile.",
        ])
        recovery_events: list[RuntimeRecoveryEvent] = []
        emitted: list[object] = []
        emitter = EventEmitter(emitted.append)
        backend_restarts: list[tuple[str, str]] = []

        core = Core(
            self.config,
            self.state,
            runtime,
            governor=gov,
            on_recovery=recovery_events.append,
            backend_recover=lambda profile, code: (backend_restarts.append((profile.id, code)) or True),
        )
        reply = core.ask(self.task, "Summarize status", "fast", on_event=emitter)

        self.assertTrue(reply.usable)
        self.assertEqual(reply.text, "Recovered response on lighter profile.")
        self.assertEqual(len(runtime.calls), 2)
        # Stepped down from Q4_K_M balanced 8GB to lighter IQ4_XS or hybrid profile.
        self.assertNotEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")
        self.assertEqual(len(recovery_events), 1)
        self.assertEqual(recovery_events[0].failure_code, "vram_oom")
        self.assertTrue(recovery_events[0].recovered)
        self.assertEqual(recovery_events[0].previous_profile_id, "gpu_8gb_balanced_4k")
        self.assertEqual(recovery_events[0].fallback_profile_id, gov.active_profile.id)
        self.assertEqual(backend_restarts[0][1], "vram_oom")
        # Structured error logged in SQLite state for diagnostics.
        errors = self.state.error_events(limit=5)
        self.assertTrue(any(row["code"] == "vram_oom" for row in errors))
        # EventEmitter notified of recovery phase.
        self.assertTrue(any(isinstance(e, PhaseChangedEvent) and e.phase == "Recovering" for e in emitted))

    @staticmethod
    def _overflow(n_prompt: int, n_ctx: int) -> JarvisError:
        return JarvisError(
            'HTTP 400 Bad Request. {"error":{"code":400,"message":"the request exceeds the available context size, '
            f'try increasing it","type":"exceed_context_size_error","n_prompt_tokens":{n_prompt},"n_ctx":{n_ctx}}}}}'
        )

    def _overflowing_runtime(self, overflows: int, n_ctx: int = 4096):
        """A runtime whose real token count is 1.3x Jarvis's estimate, rejecting the first `overflows` prompts."""
        runtime = _ScriptedRuntime([])
        remaining = [overflows]
        estimates: list[int] = []
        plain = runtime.generate

        def generate(messages, *args, **kwargs):
            estimated = estimate_messages_tokens(messages)
            estimates.append(estimated)
            if remaining[0] > 0:
                remaining[0] -= 1
                runtime.calls.append({})
                raise RuntimeFailureRecoveryTests._overflow(int(estimated * 1.3), n_ctx)
            runtime.script.append("Answer after refit.")
            return plain(messages, *args, **kwargs)

        runtime.generate = generate
        return runtime, estimates

    def _fill_history(self):
        long_reply = "Status detail line with several words in it. " * 45
        core = Core(self.config, self.state, _ScriptedRuntime([long_reply] * 4))
        for i in range(4):
            core.ask(self.task, f"Question {i} " + "about the project status " * 40, "fast")

    def test_context_overflow_refits_prompt_without_touching_governor(self):
        runtime, estimates = self._overflowing_runtime(overflows=1)
        self._fill_history()
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        gov = ResourceGovernor(profiles=DEFAULT_VALIDATED_PROFILES, hardware=hw_8g, workload=WorkloadState())
        profile_before = gov.active_profile.id
        runtime_context = runtime.context
        recovery_events: list[RuntimeRecoveryEvent] = []
        backend_restarts: list = []
        plans: list = []
        core = Core(
            self.config, self.state, runtime, governor=gov, on_recovery=recovery_events.append,
            backend_recover=lambda profile, code: backend_restarts.append(code) or True,
        )

        reply = core.ask(self.task, "Summarize status", "fast", on_budget=plans.append)

        self.assertEqual(reply.text, "Answer after refit.")
        self.assertEqual(gov.active_profile.id, profile_before)
        self.assertEqual(backend_restarts, [])
        self.assertEqual(runtime.context, runtime_context)
        self.assertEqual([e.failure_code for e in recovery_events], ["context_overflow"])
        self.assertEqual(recovery_events[0].action, "prompt_refit")
        self.assertIsNone(recovery_events[0].fallback_profile_id)
        self.assertNotIn("fallback", recovery_events[0].user_message.lower())
        self.assertEqual(len(plans), 2)
        self.assertLess(plans[1].context_limit, plans[0].context_limit)
        self.assertGreater(estimates[0] * 1.3, 4096)
        # The retried prompt, at its real size, fits the server's window with the reply reserved.
        self.assertLess(estimates[1] * 1.3, 4096 - self.config.modes["fast"].max_tokens)

    def test_context_overflow_that_keeps_failing_raises_without_fallback(self):
        runtime, _ = self._overflowing_runtime(overflows=10)
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        gov = ResourceGovernor(profiles=DEFAULT_VALIDATED_PROFILES, hardware=hw_8g, workload=WorkloadState())
        profile_before = gov.active_profile.id
        core = Core(self.config, self.state, runtime, governor=gov)

        with self.assertRaises(RuntimeFailureError) as ctx:
            core.ask(self.task, "Summarize status", "fast")

        self.assertEqual(ctx.exception.code, "context_overflow")
        self.assertIsNone(ctx.exception.fallback_profile_id)
        self.assertEqual(gov.active_profile.id, profile_before)
        self.assertLessEqual(len(runtime.calls), core.max_recovery_attempts + 1)

    def test_unavailable_gpu_acceleration_falls_back_directly_to_cpu(self):
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        gov = ResourceGovernor(profiles=DEFAULT_VALIDATED_PROFILES, hardware=hw_8g, workload=WorkloadState())
        self.assertEqual(gov.active_profile.gpu_layers, 99)

        runtime = _ScriptedRuntime([
            JarvisError("CUDA driver version is insufficient for CUDA runtime version; no CUDA-capable device"),
            "Completed safely on CPU fallback.",
        ])
        recovery_events: list[RuntimeRecoveryEvent] = []
        core = Core(self.config, self.state, runtime, governor=gov, on_recovery=recovery_events.append)

        reply = core.ask(self.task, "Hello on CPU fallback", "fast")
        self.assertTrue(reply.usable)
        self.assertEqual(reply.text, "Completed safely on CPU fallback.")
        self.assertEqual(gov.active_profile.id, "cpu_only_portable_4k")
        self.assertEqual(gov.active_profile.gpu_layers, 0)
        self.assertEqual(gov.active_profile.backend, "cpu")
        self.assertEqual(recovery_events[0].failure_code, "gpu_unavailable")
        self.assertEqual(recovery_events[0].action, "cpu_fallback")
        self.assertTrue(recovery_events[0].recovered)

    def test_ram_oom_reduces_memory_footprint_and_recovers(self):
        hw_cpu = simulate_hardware(vram_total_mib=0, ram_total_mib=8192, ram_available_mib=2048, backend="cpu")
        gov = ResourceGovernor(profiles=DEFAULT_VALIDATED_PROFILES, hardware=hw_cpu, workload=WorkloadState())
        self.assertEqual(gov.active_profile.id, "cpu_only_portable_4k")
        self.assertEqual(gov.active_profile.context_size, 4096)

        runtime = _ScriptedRuntime([
            MemoryError("std::bad_alloc: cannot allocate memory"),
            "Recovered with reduced context.",
        ])
        recovery_events: list[RuntimeRecoveryEvent] = []
        core = Core(self.config, self.state, runtime, governor=gov, on_recovery=recovery_events.append)

        reply = core.ask(self.task, "Run under tight RAM", "fast")
        self.assertTrue(reply.usable)
        self.assertEqual(gov.active_profile.context_size, 2048)
        self.assertEqual(runtime.context, 2048)
        self.assertEqual(recovery_events[0].failure_code, "ram_oom")
        self.assertTrue(recovery_events[0].recovered)

    def test_backend_crash_recovers_on_pre_stream_crash_and_never_hangs_on_exhaustion(self):
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        gov = ResourceGovernor(profiles=DEFAULT_VALIDATED_PROFILES, hardware=hw_8g, workload=WorkloadState())

        # Case 1: Backend crashes once before streaming, restarts & falls back cleanly.
        restarts = []
        runtime_ok = _ScriptedRuntime([
            ConnectionRefusedError("Connection refused on 127.0.0.1:8080"),
            "Backend recovered cleanly.",
        ])
        core_ok = Core(
            self.config,
            self.state,
            runtime_ok,
            governor=gov,
            backend_recover=lambda prof, code: (restarts.append((prof.id, code)) or True),
        )
        reply = core_ok.ask(self.task, "Ping after crash", "fast")
        self.assertEqual(reply.text, "Backend recovered cleanly.")
        self.assertEqual(len(restarts), 1)
        self.assertEqual(restarts[0][1], "backend_crash")

        # Case 2: Repeated crashes exhaust bounded retries and raise structured RuntimeFailureError (no hang).
        emitted: list[object] = []
        emitter = EventEmitter(emitted.append)
        runtime_fail = _ScriptedRuntime([
            ConnectionResetError("Connection reset by peer"),
            ConnectionResetError("Connection reset by peer"),
            ConnectionResetError("Connection reset by peer"),
        ])
        core_fail = Core(
            self.config,
            self.state,
            runtime_fail,
            governor=gov,
            backend_recover=lambda _prof, _code: False,
            max_recovery_attempts=2,
        )
        with self.assertRaises(RuntimeFailureError) as ctx:
            core_fail.ask(self.task, "Crash repeatedly", "fast", on_event=emitter)
        self.assertEqual(ctx.exception.code, "backend_crash")
        self.assertFalse(ctx.exception.recoverable)
        self.assertTrue(any(isinstance(e, RunErrorEvent) and e.code == "backend_crash" for e in emitted))

    def test_classify_error_identifies_all_runtime_failure_codes(self):
        self.assertEqual(classify_runtime_failure(JarvisError("CUDA out of memory")), "vram_oom")
        self.assertEqual(classify_runtime_failure(MemoryError("oom")), "ram_oom")
        self.assertEqual(classify_runtime_failure(JarvisError("no CUDA-capable device")), "gpu_unavailable")
        self.assertEqual(classify_runtime_failure(ConnectionRefusedError("refused")), "backend_crash")
        self.assertEqual(classify_error(JarvisError("VK_ERROR_OUT_OF_DEVICE_MEMORY")).code, "vram_oom")
        overflow = RuntimeFailureRecoveryTests._overflow(5000, 4096)
        self.assertEqual(classify_runtime_failure(overflow), "context_overflow")
        self.assertEqual(context_overflow_sizes(overflow), (5000, 4096))
        self.assertEqual(context_overflow_sizes(JarvisError("exceeds the available context size")), (None, None))


class DiagnosticsTuningViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(sys.argv[:1])

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = _make_test_config(self.root)
        self.theme_manager = ThemeManager(self.app, initial_mode=ThemeMode.LIGHT)
        self.probe_calls = 0
        self.hw_8g = simulate_hardware(
            vram_total_mib=8188,
            vram_free_mib=6529,
            ram_total_mib=16384,
            ram_available_mib=10240,
            cpu_count=16,
            gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        )

        def fake_probe():
            self.probe_calls += 1
            return self.hw_8g

        self.fake_probe = fake_probe
        self.governor = ResourceGovernor(
            profiles=(*DEFAULT_VALIDATED_PROFILES, *CANDIDATE_OPTIMIZATION_PROFILES),
            hardware=self.hw_8g,
            workload=WorkloadState(),
            probe_fn=fake_probe,
        )
        self.context = ShellContext.create(
            self.config,
            governor=self.governor,
            create_runtime=False,
            auto_connect_quit=False,
        )
        self.window = JarvisShellWindow(
            self.context,
            self.theme_manager,
            restore_state=False,
        )
        # Configure deterministic synchronous probe & fast timer for view testing.
        self.view: DiagnosticsTuningView = self.window.diagnostics_view
        self.view._async_probe = False
        self.view._probe_fn = fake_probe
        self.view._poll_timer.setInterval(120)

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()
        self._tmp.cleanup()

    def test_default_conversation_ui_free_of_hardware_telemetry_and_no_background_polling(self):
        self.window.show()
        self.app.processEvents()

        # Default mode is Standard Conversation: workspace drawer is hidden.
        self.assertEqual(self.window.layout_mode, LayoutMode.STANDARD_CONVERSATION)
        self.assertFalse(self.window.workspace_drawer.isVisible())
        self.assertFalse(self.view.isVisible())
        self.assertFalse(self.view.is_polling_active)
        self.assertEqual(self.probe_calls, 0)

        # Verify default conversation UI (header + center conversation pane + sidebar) has zero hardware telemetry labels.
        telemetry_tokens = ("VRAM", "MiB", "GiB", "RTX 4060", "CUDA", "KV cache", "GPU layers")
        for container in (self.window.header_bar, self.window.center_panel, self.window.sidebar_panel):
            for label in container.findChildren(QLabel):
                text = label.text() or ""
                for token in telemetry_tokens:
                    self.assertNotIn(
                        token,
                        text,
                        f"Hardware telemetry token {token!r} leaked into default UI label: {text!r}",
                    )

        # Even if workspace drawer opens on another tab ("tasks"), Diagnostics polling MUST remain off.
        self.window.workspace_drawer.set_active_tab("tasks")
        self.window.set_workspace_visible(True, animate=False)
        self.app.processEvents()
        self.assertFalse(self.view.is_polling_active)
        self.assertEqual(self.probe_calls, 0)

        # Opening Diagnostics & Tuning view activates live polling and samples hardware immediately.
        self.window.open_settings_panel()
        self.app.processEvents()
        self.assertEqual(self.window.workspace_drawer.active_tab(), "diagnostics")
        self.assertTrue(self.view.isVisible())
        self.assertTrue(self.view.is_polling_active)
        self.assertGreaterEqual(self.probe_calls, 1)
        self.assertIn("RTX 4060", self.view.hw_gpu_label.text())
        self.assertIn("GiB", self.view.hw_vram_label.text())

        # Switching away or closing workspace drawer stops polling immediately.
        probes_when_open = self.probe_calls
        self.window.set_workspace_visible(False, animate=False)
        self.app.processEvents()
        self.assertFalse(self.view.is_polling_active)
        self.assertEqual(self.probe_calls, probes_when_open)

    def test_preset_switching_between_turns_and_restore_known_good_defaults(self):
        self.window.show()
        self.window.open_settings_panel()
        self.app.processEvents()

        # Only validated presets appear in the preset dropdown (no unvalidated candidates).
        combo_ids = [self.view.preset_combo.itemData(i) for i in range(self.view.preset_combo.count())]
        self.assertIn("gpu_8gb_balanced_4k", combo_ids)
        self.assertIn("cpu_only_portable_4k", combo_ids)
        for cand in CANDIDATE_OPTIMIZATION_PROFILES:
            self.assertNotIn(cand.id, combo_ids)

        # 1. Preset switch while idle applies immediately.
        idx_iq4 = self.view.preset_combo.findData("gpu_8gb_iq4xs_4k")
        self.assertGreaterEqual(idx_iq4, 0)
        self.view.preset_combo.setCurrentIndex(idx_iq4)
        dec_idle = self.view.apply_selected_preset()
        self.assertIsNotNone(dec_idle)
        self.assertEqual(dec_idle.status, "applied")
        self.assertEqual(self.governor.active_profile.id, "gpu_8gb_iq4xs_4k")

        # 2. Preset switch mid-turn is strictly deferred until between turns.
        turn_id = self.governor.begin_turn("active-turn-1")
        idx_cpu = self.view.preset_combo.findData("cpu_only_portable_4k")
        self.view.preset_combo.setCurrentIndex(idx_cpu)
        dec_mid = self.view.apply_selected_preset()
        self.assertIsNotNone(dec_mid)
        self.assertEqual(dec_mid.status, "deferred")
        self.assertEqual(self.governor.active_profile.id, "gpu_8gb_iq4xs_4k")
        self.assertEqual(self.governor.pending_profile.id, "cpu_only_portable_4k")
        self.assertTrue(self.view.pending_profile_label.isVisible())

        # Ending the turn applies the deferred preset automatically between turns.
        end_dec = self.governor.end_turn(turn_id)
        self.assertIsNotNone(end_dec)
        self.assertEqual(end_dec.status, "applied")
        self.assertEqual(self.governor.active_profile.id, "cpu_only_portable_4k")
        self.view.sync_from_governor()
        self.assertFalse(self.view.pending_profile_label.isVisible())

        # 3. Advanced engine overrides apply custom settings.
        self.view.context_spin.setValue(2048)
        self.view.gpu_layers_spin.setValue(12)
        self.view.kv_k_combo.setCurrentText("q8_0")
        adv_dec = self.view.apply_advanced_settings()
        self.assertIsNotNone(adv_dec)
        self.assertEqual(adv_dec.status, "applied")
        self.assertTrue(self.governor.is_custom_override)
        self.assertEqual(self.governor.active_profile.context_size, 2048)
        self.assertEqual(self.governor.active_profile.gpu_layers, 12)
        self.assertEqual(self.governor.active_profile.kv_cache_k, "q8_0")

        # 4. One-click Restore Known-Good Defaults resets everything to validated 8GB balanced default.
        restore_dec = self.view.restore_known_good_defaults()
        self.assertIsNotNone(restore_dec)
        self.assertEqual(restore_dec.status, "applied")
        self.assertFalse(self.governor.is_custom_override)
        self.assertEqual(self.governor.active_profile.id, "gpu_8gb_balanced_4k")
        self.assertEqual(self.view.context_spin.value(), 4096)
        self.assertEqual(self.view.gpu_layers_spin.value(), 99)
        self.assertEqual(self.view.kv_k_combo.currentText(), "f16")

    def test_diagnostic_bundle_export_trigger_produces_scrubbed_zip(self):
        # Record a sensitive-looking error to confirm scrubbing works through the UI trigger.
        self.context.state.log_error(
            "vram_oom",
            "CUDA out of memory with token sk-secret1234567890abcdef",
            detail="C:\\Users\\Alice\\secret\\model.gguf failed",
        )
        export_target = self.root / "exported-diagnostics.zip"
        self.view._export_path_provider = lambda _suggested: export_target

        report = self.view.export_scrubbed_bundle()
        self.assertIsNotNone(report)
        self.assertEqual(report.output_path, export_target)
        self.assertTrue(export_target.is_file())
        self.assertIn("governor.json", report.files)
        self.assertIn("errors.json", report.files)
        self.assertIn("manifest.json", report.files)

        with zipfile.ZipFile(export_target, "r") as zf:
            errors_text = zf.read("errors.json").decode("utf-8")
            governor_text = zf.read("governor.json").decode("utf-8")
        self.assertNotIn("sk-secret1234567890abcdef", errors_text)
        self.assertNotIn("C:\\Users\\Alice", errors_text)
        self.assertIn("gpu_8gb_balanced_4k", governor_text)

    def test_zero_inline_setstylesheet_in_diagnostics_view(self):
        source = Path("jarvis/ui/diagnostics_tuning.py").read_text(encoding="utf-8")
        self.assertNotIn("setStyleSheet(", source)


if __name__ == "__main__":
    unittest.main()
