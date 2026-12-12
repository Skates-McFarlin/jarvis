"""Recovery from runtime failures, and preset changes between turns.

Covers simulated VRAM and RAM exhaustion, missing GPU acceleration, context overflow and
backend crashes. Each must fall back or fail with a structured error, never hang.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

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


class PresetTests(unittest.TestCase):
    def test_preset_change_waits_for_the_running_turn(self):
        governor = ResourceGovernor(
            profiles=(*DEFAULT_VALIDATED_PROFILES, *CANDIDATE_OPTIMIZATION_PROFILES),
            hardware=simulate_hardware(vram_total_mib=8188, vram_free_mib=6529, ram_total_mib=16384,
                                       ram_available_mib=10240, cpu_count=16),
            workload=WorkloadState(),
        )
        validated = {profile.id for profile in governor.validated_profiles()}
        self.assertIn("gpu_8gb_balanced_4k", validated)
        self.assertFalse(validated & {profile.id for profile in CANDIDATE_OPTIMIZATION_PROFILES})
        self.assertEqual(governor.select_preset("gpu_8gb_iq4xs_4k").status, "applied")
        turn_id = governor.begin_turn("active-turn-1")
        self.assertEqual(governor.select_preset("cpu_only_portable_4k").status, "deferred")
        self.assertEqual(governor.active_profile.id, "gpu_8gb_iq4xs_4k")
        self.assertEqual(governor.pending_profile.id, "cpu_only_portable_4k")
        self.assertEqual(governor.end_turn(turn_id).status, "applied")
        self.assertEqual(governor.active_profile.id, "cpu_only_portable_4k")


if __name__ == "__main__":
    unittest.main()
