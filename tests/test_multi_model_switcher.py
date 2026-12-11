"""Automated verification tests for Multi-Model Switcher and per-model MoE performance tuner.

Verifies:
- Backend flag generation for dense vs. 100%-VRAM MoE vs. CPU-offloaded MoE + mmproj placement.
- Hardware-driven default profiles (no hardcoded 8 GB / 16 GB ceilings).
- Pre-load memory-fit estimator math and dynamic OOM/swap warnings.
- Strict sequential VRAM teardown before loading the target model.
- Mid-turn switch queuing/blocking and automatic drain when turn finishes or cancels.
- Conversation preservation, chat-template/capability updates (vision routing disabled on text-only),
  and Phase 10A context budget recalculation across model switches.
- Automatic rollback to last known-good model + structured error event on OOM/load failure.
- Per-model profile & active-model persistence across restarts.
- PySide6 UI: compact active-model selector in composer, Ctrl+K palette model entries,
  Diagnostics & Tuning per-model MoE controls, no auto-restart on tick, Apply & Reload,
  Reset to Known-Good Defaults, and zero inline setStyleSheet().
"""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jarvis.config import Config, Endpoint, JarvisError, Mode
from jarvis.core import Core
from jarvis.errors import RuntimeFailureError, StructuredError
from jarvis.hardware_probe import HardwareProfile, simulate_hardware
from jarvis.model_registry import (
    DEFAULT_MODEL_ID,
    MODEL_ID_ORNITH_9B,
    MODEL_ID_MINICPM_15B_MOE,
    MODEL_ID_QWEN_9B,
    ModelRegistry,
    ModelTuningConfig,
    build_default_model_profiles,
    discover_local_model_files,
    estimate_memory_fit,
)
from jarvis.model_switcher import ModelSwitcher
from jarvis.resource_governor import ResourceGovernor
from jarvis.runtime import Llama, Result
from jarvis.state import State
from jarvis.turns import Turns
from jarvis.ui.shell import JarvisShellWindow, ShellContext
from jarvis.ui.theme import ThemeManager
from jarvis.ui.tokens import ThemeMode


def _make_config(root: Path) -> Config:
    return Config(
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        backend="llama",
        project="multi-model-test",
        context=4096,
        timeout_seconds=10.0,
        max_history_pairs=4,
        max_prompt_bytes=10800,
        endpoints={
            "llama": Endpoint(url="http://127.0.0.1:8080", model="qwen-3.5-9b"),
            "ollama": Endpoint(url="http://127.0.0.1:11434", model="qwen3.5:9b"),
        },
        modes={
            "fast": Mode(max_tokens=512, temperature=0.7, top_p=0.8, top_k=20),
            "thinking": Mode(max_tokens=1024, temperature=1.0, top_p=0.95, top_k=20),
        },
        hardware={"gpu_layers": 99},
        config_dir=root,
    )


class _RecordingLifecycle:
    """Deterministic test lifecycle that records exact teardown/load ordering and simulates VRAM."""

    def __init__(
        self,
        *,
        fail_on_model_id: str | None = None,
        fail_exc: Exception | None = None,
        desktop_vram_used_mib: int = 500,
    ) -> None:
        self.events: list[tuple[str, str | None]] = []
        self.desktop_vram_used_mib = desktop_vram_used_mib
        self.vram_used_mib = 5800
        self.probe_calls = 0
        self._teardown_polls_remaining = 0
        self.fail_on_model_id = fail_on_model_id
        self.fail_exc = fail_exc
        self.loaded_commands: list[list[str]] = []

    def probe(self) -> HardwareProfile:
        self.probe_calls += 1
        if self._teardown_polls_remaining > 0:
            self._teardown_polls_remaining -= 1
            if self._teardown_polls_remaining == 0:
                self.vram_used_mib = self.desktop_vram_used_mib  # Desktop baseline once teardown finishes
        return simulate_hardware(
            vram_total_mib=8192,
            vram_free_mib=max(0, 8192 - self.vram_used_mib),
            ram_total_mib=16384,
            ram_available_mib=12288,
        )

    def unload_current(self, profile) -> None:
        self.events.append(("unload", profile.id if profile else None))
        # Simulate VRAM taking 2 probes to fully drain after process termination.
        self._teardown_polls_remaining = 2

    def load_model(self, profile, *, hardware: HardwareProfile, vision_active: bool = False) -> None:
        # Assert VRAM was actually freed before load_model is invoked!
        self.events.append(("load_attempt", f"{profile.id}:vram_used={hardware.used_vram_mib}"))
        if self.fail_on_model_id == profile.id:
            self.fail_on_model_id = None  # Fail once so rollback can succeed
            raise self.fail_exc or RuntimeFailureError("vram_oom", "CUDA out of memory during model load")
        self.vram_used_mib = min(hardware.total_vram_mib, max(1500, profile.estimated_weights_mib // 2))
        self.loaded_commands.append(
            profile.llama_server_args(
                Path("llama-server"),
                backend=hardware.preferred_backend,
                vision_active=vision_active,
            )
        )
        self.events.append(("loaded", profile.id))


class ModelRegistryAndFlagsTests(unittest.TestCase):
    def test_builtin_profiles_scale_dynamically_with_probed_hardware(self):
        # 8 GB VRAM + 16 GB RAM host
        hw_8g = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384, ram_available_mib=12288)
        p8 = {p.id: p for p in build_default_model_profiles(hw_8g)}
        self.assertEqual(
            set(p8.keys()),
            {
                MODEL_ID_MINICPM_15B_MOE,
                MODEL_ID_QWEN_9B,
                MODEL_ID_ORNITH_9B,
            },
        )
        # MiniCPM5 15B-A2.5B MoE: default 24K F16 KV + --n-cpu-moe 14
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].architecture, "moe")
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].tuning.gpu_layers, 99)
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].tuning.moe_cpu_offload_layers, 14)
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].tuning.context_length, 24576)
        # Qwen 3.5 9B: dense daily driver, 100% VRAM
        self.assertEqual(p8[MODEL_ID_QWEN_9B].architecture, "dense")
        self.assertEqual(p8[MODEL_ID_QWEN_9B].tuning.gpu_layers, 99)
        # Ornith 1.0 9B: dense, text-only
        self.assertEqual(p8[MODEL_ID_ORNITH_9B].architecture, "dense")
        self.assertFalse(p8[MODEL_ID_ORNITH_9B].capabilities.vision)

        # 24 GB VRAM host: MiniCPM5 fits 100% VRAM with no expert offload (not hardcoded to 8 GB!)
        hw_24g = simulate_hardware(vram_total_mib=24576, vram_free_mib=22000, ram_total_mib=32768, ram_available_mib=24000)
        p24 = {p.id: p for p in build_default_model_profiles(hw_24g)}
        self.assertFalse(p24[MODEL_ID_MINICPM_15B_MOE].tuning.moe_cpu_offload_all)
        self.assertEqual(p24[MODEL_ID_MINICPM_15B_MOE].tuning.moe_cpu_offload_layers, 0)
        self.assertEqual(p24[MODEL_ID_MINICPM_15B_MOE].tuning.context_length, 32768)
        self.assertEqual(p24[MODEL_ID_QWEN_9B].tuning.mmproj_placement, "gpu")

        # CPU-only host: 0 GPU layers, Flash Attention off
        hw_cpu = simulate_hardware(vram_total_mib=0, ram_total_mib=16384, ram_available_mib=10240, backend="cpu")
        p_cpu = {p.id: p for p in build_default_model_profiles(hw_cpu)}
        for prof in p_cpu.values():
            self.assertEqual(prof.tuning.gpu_layers, 0)
            self.assertEqual(prof.tuning.flash_attn, "off")

    def test_retired_model_is_removed_from_saved_registry(self):
        hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800)
        for retired in ("qwen-3.5-35b-a3b", "gemma-4-e4b", "lfm2.5-8b-a1b", "gemma-4-26b-a4b"):
            with self.subTest(retired=retired), tempfile.TemporaryDirectory() as tmp:
                state = State(Path(tmp) / "jarvis.sqlite3", "test")
                old = replace(build_default_model_profiles(hw)[0], id=retired, name="Retired")
                state.save_model_profile(retired, old.to_dict())
                state.save_model_registry_meta({"active_model_id": retired, "last_known_good_model_id": retired})
                registry = ModelRegistry(state=state, hardware=hw, auto_discover_local=False)
                self.assertIsNone(registry.get(retired))
                self.assertEqual(registry.active_model_id, DEFAULT_MODEL_ID)
                self.assertEqual(registry.last_known_good_model_id, DEFAULT_MODEL_ID)
                self.assertNotIn(retired, state.load_model_profiles())
                self.assertEqual(state.load_model_registry_meta()["active_model_id"], DEFAULT_MODEL_ID)
                self.assertEqual(registry.active_profile.sampling.min_p, 0.0)

    def test_backend_flag_generation_dense_vs_moe_and_mmproj_placement(self):
        hw_8g = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800)
        profiles = {p.id: p for p in build_default_model_profiles(hw_8g)}
        server = Path("llama-server")

        # 1. Dense model with GPU mmproj, mmap off, and thinking enabled
        qwen_tuned = replace(
            profiles[MODEL_ID_QWEN_9B],
            tuning=replace(
                profiles[MODEL_ID_QWEN_9B].tuning,
                gpu_layers=99,
                mmproj_placement="gpu",
                kv_cache_k="q8_0",
                kv_cache_v="q8_0",
                flash_attn="on",
                batch_size=1024,
                ubatch_size=256,
                cpu_threads=6,
                use_mmap=False,
                thinking_enabled=True,
            ),
        )
        cmd_dense = qwen_tuned.llama_server_args(server)
        self.assertIn("--n-gpu-layers", cmd_dense)
        self.assertEqual(cmd_dense[cmd_dense.index("--n-gpu-layers") + 1], "99")
        self.assertIn("--mmproj", cmd_dense)
        self.assertNotIn("--no-mmproj-offload", cmd_dense)
        self.assertNotIn("--cpu-moe", cmd_dense)
        self.assertNotIn("--n-cpu-moe", cmd_dense)
        self.assertEqual(cmd_dense[cmd_dense.index("--load-mode") + 1], "none")
        self.assertNotIn("--no-mmap", cmd_dense)
        self.assertNotIn("--min-p", cmd_dense)
        cmd_minicpm = profiles[MODEL_ID_MINICPM_15B_MOE].llama_server_args(server)
        self.assertEqual(cmd_minicpm[cmd_minicpm.index("--min-p") + 1], "0.0")
        self.assertIn("--reasoning-format", cmd_dense)
        self.assertEqual(cmd_dense[cmd_dense.index("--batch-size") + 1], "1024")
        self.assertEqual(cmd_dense[cmd_dense.index("--ubatch-size") + 1], "256")
        self.assertEqual(cmd_dense[cmd_dense.index("--threads") + 1], "6")

        # 2. 100%-VRAM MoE: no CPU expert offload flags, no mmproj
        minicpm = profiles[MODEL_ID_MINICPM_15B_MOE]
        minicpm_gpu = replace(minicpm, tuning=replace(minicpm.tuning, moe_cpu_offload_all=False,
                                                      moe_cpu_offload_layers=0))
        cmd_moe = minicpm_gpu.llama_server_args(server)
        self.assertEqual(cmd_moe[cmd_moe.index("--n-gpu-layers") + 1], "99")
        self.assertNotIn("--cpu-moe", cmd_moe)
        self.assertNotIn("--n-cpu-moe", cmd_moe)
        self.assertNotIn("-ot", cmd_moe)
        self.assertIn("--no-mmproj", cmd_moe)
        # A model without a reasoning format gets no --reasoning-format flag.
        self.assertNotIn("--reasoning-format", profiles[MODEL_ID_ORNITH_9B].llama_server_args(server))

        # 3. CPU-offloaded MoE with a vision projector: full --cpu-moe + CPU mmproj
        moe = replace(minicpm, mmproj_path="mmproj-F16.gguf",
                      capabilities=replace(minicpm.capabilities, vision=True))
        moe_full_cpu = replace(
            moe,
            tuning=replace(moe.tuning, moe_cpu_offload_all=True, moe_override_mode="flag", mmproj_placement="cpu"),
        )
        cmd_moe_all = moe_full_cpu.llama_server_args(server)
        self.assertIn("--cpu-moe", cmd_moe_all)
        self.assertIn("--mmproj", cmd_moe_all)
        self.assertIn("--no-mmproj-offload", cmd_moe_all)

        # 3b. Full CPU MoE using -ot tensor override syntax
        moe_ot_all = replace(moe_full_cpu, tuning=replace(moe_full_cpu.tuning, moe_override_mode="ot"))
        cmd_moe_ot_all = moe_ot_all.llama_server_args(server)
        self.assertIn("-ot", cmd_moe_ot_all)
        self.assertEqual(cmd_moe_ot_all[cmd_moe_ot_all.index("-ot") + 1], r"\.ffn_.*_exps\.=CPU")

        # 4. Granular --n-cpu-moe + on-demand mmproj (idle vs vision_active)
        moe_partial = replace(
            moe,
            tuning=replace(
                moe.tuning,
                moe_cpu_offload_all=False,
                moe_cpu_offload_layers=18,
                moe_override_mode="flag",
                mmproj_placement="ondemand",
            ),
        )
        cmd_idle = moe_partial.llama_server_args(server, vision_active=False)
        self.assertIn("--n-cpu-moe", cmd_idle)
        self.assertEqual(cmd_idle[cmd_idle.index("--n-cpu-moe") + 1], "18")
        self.assertIn("--no-mmproj", cmd_idle)

        cmd_vision = moe_partial.llama_server_args(server, vision_active=True)
        self.assertIn("--mmproj", cmd_vision)
        self.assertIn("--no-mmproj-offload", cmd_vision)

    def test_memory_fit_estimator_math_and_dynamic_warnings(self):
        hw_8g = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384, ram_available_mib=12288)
        profiles = {p.id: p for p in build_default_model_profiles(hw_8g)}
        moe = profiles[MODEL_ID_MINICPM_15B_MOE]

        # Full GPU placement of the 15B MoE on 8 GB VRAM -> OOM risk!
        full_gpu_tuning = replace(
            moe.tuning,
            gpu_layers=99,
            moe_cpu_offload_all=False,
            moe_cpu_offload_layers=0,
            mmproj_placement="gpu",
        )
        fit_oom = estimate_memory_fit(moe, hw_8g, tuning=full_gpu_tuning)
        self.assertEqual(fit_oom.vram_status, "oom_risk")
        self.assertEqual(fit_oom.overall_status, "oom_risk")
        self.assertTrue(fit_oom.warnings)

        # Offloading routed experts to CPU RAM (--cpu-moe) + CPU mmproj brings VRAM well under 8 GB!
        split_tuning = replace(
            moe.tuning,
            gpu_layers=99,
            moe_cpu_offload_all=True,
            mmproj_placement="cpu",
            kv_cache_k="q8_0",
            kv_cache_v="q8_0",
        )
        fit_split = estimate_memory_fit(moe, hw_8g, tuning=split_tuning)
        self.assertLess(fit_split.estimated_vram_mib, hw_8g.free_vram_mib)
        self.assertEqual(fit_split.vram_status, "ok")
        self.assertGreater(fit_split.estimated_ram_mib, fit_oom.estimated_ram_mib)

        # Same full-GPU tuning on a 24 GB VRAM + 32 GB RAM host fits cleanly (proves no 8 GB hardcoding).
        hw_24g = simulate_hardware(vram_total_mib=24576, vram_free_mib=22000, ram_total_mib=32768, ram_available_mib=24000)
        fit_24g = estimate_memory_fit(moe, hw_24g, tuning=full_gpu_tuning)
        self.assertEqual(fit_24g.vram_status, "ok")
        self.assertEqual(fit_24g.overall_status, "ok")

        # KV cache quantization monotonically reduces KV VRAM footprint: f16 > q8_0 > q4_0.
        qwen = profiles[MODEL_ID_QWEN_9B]
        kv_f16 = estimate_memory_fit(qwen, hw_8g, tuning=replace(qwen.tuning, kv_cache_k="f16", kv_cache_v="f16")).kv_vram_mib
        kv_q8 = estimate_memory_fit(qwen, hw_8g, tuning=replace(qwen.tuning, kv_cache_k="q8_0", kv_cache_v="q8_0")).kv_vram_mib
        kv_q4 = estimate_memory_fit(qwen, hw_8g, tuning=replace(qwen.tuning, kv_cache_k="q4_0", kv_cache_v="q4_0")).kv_vram_mib
        self.assertGreater(kv_f16, kv_q8)
        self.assertGreater(kv_q8, kv_q4)

    def test_memory_fit_estimate_tracks_measured_loads(self):
        # Measured on an 8 GB laptop GPU with llama.cpp b12977 (nvidia-smi before and after load):
        # Ornith 1.0 9B, all layers, 8K q8_0 cache: 5162 MiB (llama.cpp's own total: 5112).
        # MiniCPM5, --n-cpu-moe 14, 24K f16 cache: 5721 MiB (llama.cpp: 5694).
        hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=7000, ram_total_mib=16384, ram_available_mib=12288)
        profiles = {p.id: p for p in build_default_model_profiles(hw)}
        ornith = replace(profiles[MODEL_ID_ORNITH_9B], gguf_path="")
        moe = replace(profiles[MODEL_ID_MINICPM_15B_MOE], gguf_path="")
        ornith_fit = estimate_memory_fit(ornith, hw, tuning=replace(
            ornith.tuning, gpu_layers=99, context_length=8192, kv_cache_k="q8_0", kv_cache_v="q8_0",
            flash_attn="auto", ubatch_size=512))
        moe_fit = estimate_memory_fit(moe, hw, tuning=replace(
            moe.tuning, gpu_layers=99, moe_cpu_offload_all=False, moe_cpu_offload_layers=14, context_length=24576,
            kv_cache_k="f16", kv_cache_v="f16", flash_attn="auto", ubatch_size=256))

        # Within 250 MiB of each measurement, so the refusal check does not block loads that fit.
        self.assertLess(abs(ornith_fit.estimated_vram_mib - 5162), 250)
        self.assertLess(abs(moe_fit.estimated_vram_mib - 5721), 250)
        # llama.cpp reported exactly these cache sizes: 8 attention layers for Ornith, 28 for MiniCPM5.
        self.assertEqual(ornith_fit.kv_vram_mib - ornith.recurrent_state_mib, 136)
        self.assertEqual(moe_fit.kv_vram_mib, 672)
        # The token embedding table stays in RAM even with every layer on the GPU.
        self.assertGreaterEqual(ornith_fit.weights_ram_mib, ornith.cpu_resident_weights_mib)

    def test_saved_builtin_profiles_take_current_model_shape_and_keep_tuning(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = State(Path(tmp) / "jarvis.sqlite3", "shape-test")
            hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800)
            registry = ModelRegistry(state=state, hardware=hw)
            ornith = registry.require(MODEL_ID_ORNITH_9B)
            stale = replace(ornith, total_layers=36, kv_bytes_per_token_f16=131072, cpu_resident_weights_mib=0,
                            recurrent_state_mib=0, tuning=replace(ornith.tuning, context_length=12288))
            registry.upsert_profile(stale)

            reloaded = ModelRegistry(state=state, hardware=hw).require(MODEL_ID_ORNITH_9B)

            self.assertEqual(reloaded.total_layers, 32)
            self.assertEqual(reloaded.kv_bytes_per_token_f16, 32768)
            self.assertEqual(reloaded.cpu_resident_weights_mib, 546)
            self.assertEqual(reloaded.tuning.context_length, 12288)


class ModelSwitcherLifecycleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = _make_config(self.root)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self.task = self.state.create("admin", "Persistent multi-model thread")
        self.hw_8g = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384, ram_available_mib=12288)
        self.gov = ResourceGovernor(hardware=self.hw_8g)
        self.runtime = Llama(self.config.endpoints["llama"], self.config.timeout_seconds, self.config.context)
        self.core = Core(self.config, self.state, self.runtime, governor=self.gov)
        self.turns = Turns(self.config, self.state, self.runtime, governor=self.gov)

    def tearDown(self):
        self._tmp.cleanup()

    def test_sequential_vram_teardown_and_conversation_preservation(self):
        # Record a prior turn in the active conversation thread.
        task_record = self.state.status(self.task)
        self.state.save_turn(task_record, 1, "Remember constraint X", "Understood, constraint X noted.")
        lifecycle = _RecordingLifecycle()
        registry = ModelRegistry(state=self.state, hardware=self.hw_8g)
        switcher = ModelSwitcher(
            registry,
            config=self.config,
            state=self.state,
            runtime=self.runtime,
            core=self.core,
            turns=self.turns,
            governor=self.gov,
            lifecycle=lifecycle,
            probe_fn=lifecycle.probe,
            vram_teardown_timeout_s=1.0,
            vram_poll_interval_s=0.01,
        )

        # Switch from the default MiniCPM5 -> Ornith 1.0 9B (text-only, no thinking)
        decision = switcher.request_switch(MODEL_ID_ORNITH_9B, reason="test_switch")
        self.assertEqual(decision.status, "switched")
        self.assertEqual(decision.active_model_id, MODEL_ID_ORNITH_9B)
        self.assertEqual(decision.lifecycle_steps, ("teardown", "confirm_vram_freed", "load"))

        # Verify strict sequential teardown: unload happened before load_attempt, and VRAM was freed (500 MiB) before load!
        self.assertEqual(lifecycle.events[0], ("unload", DEFAULT_MODEL_ID))
        self.assertEqual(lifecycle.events[1], ("load_attempt", f"{MODEL_ID_ORNITH_9B}:vram_used=500"))
        self.assertEqual(lifecycle.events[2], ("loaded", MODEL_ID_ORNITH_9B))

        # Conversation thread is preserved untouched.
        history = self.state.history(self.task)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["user_text"], "Remember constraint X")

        # Chat template & thinking kwargs updated for Ornith (non-thinking model).
        _, req_body = self.runtime.request([{"role": "user", "content": "hi"}], "thinking", self.core.config.modes["fast"])
        self.assertEqual(req_body["model"], MODEL_ID_ORNITH_9B)
        self.assertNotIn("reasoning_format", req_body)
        self.assertEqual(req_body["chat_template_kwargs"], {"enable_thinking": False})

        # Vision capability disabled on Ornith -> Turns.review_screen forces ocr_only=True.
        seen_ocr_flags: list[bool] = []

        class _FakeScreen:
            def run(self, task_id, text, capture, *, audit=False, cancel=None, ocr_only=False, mode="fast"):
                seen_ocr_flags.append(bool(ocr_only))
                return Result(text="OCR-only summary", finish_reason="stop", chunks=1)

        self.turns.screen = _FakeScreen()
        self.turns.review_screen(self.task, "What is on screen?", capture=object(), ocr_only=False)
        self.assertEqual(seen_ocr_flags, [True])

        # Phase 10A context budget recalculated for Ornith's context length.
        self.assertIsNotNone(decision.budget_plan)
        self.assertEqual(decision.budget_plan.context_limit, registry.active_profile.tuning.context_length)
        self.assertEqual(self.core.last_budget_plan.context_limit, registry.active_profile.tuning.context_length)

    def test_mid_turn_switch_is_queued_and_applied_when_turn_ends(self):
        lifecycle = _RecordingLifecycle()
        registry = ModelRegistry(state=self.state, hardware=self.hw_8g)
        switcher = ModelSwitcher(
            registry,
            config=self.config,
            state=self.state,
            runtime=self.runtime,
            core=self.core,
            turns=self.turns,
            governor=self.gov,
            lifecycle=lifecycle,
            probe_fn=lifecycle.probe,
            vram_teardown_timeout_s=1.0,
            vram_poll_interval_s=0.01,
        )

        # Start an active turn via ResourceGovernor.
        tid = self.gov.begin_turn("active-turn-1")
        queued = switcher.request_switch(MODEL_ID_QWEN_9B, reason="mid_turn_user_click")
        self.assertEqual(queued.status, "queued")
        self.assertEqual(queued.active_model_id, DEFAULT_MODEL_ID)
        self.assertEqual(switcher.pending_model_id, MODEL_ID_QWEN_9B)
        # No unload or load may happen while the turn is active!
        self.assertEqual(lifecycle.events, [])

        # Ending (or canceling) the turn automatically drains the queued switch.
        self.gov.end_turn(tid)
        self.assertEqual(switcher.active_model_id, MODEL_ID_QWEN_9B)
        self.assertIsNone(switcher.pending_model_id)
        self.assertEqual(lifecycle.events[-1], ("loaded", MODEL_ID_QWEN_9B))

    def test_oom_on_load_rolls_back_to_last_known_good_and_emits_structured_error(self):
        lifecycle = _RecordingLifecycle(
            fail_on_model_id=MODEL_ID_QWEN_9B,
            fail_exc=RuntimeFailureError("vram_oom", "CUDA out of memory allocating Qwen 3.5 9B"),
        )
        registry = ModelRegistry(state=self.state, hardware=self.hw_8g)
        emitted_errors: list[tuple[StructuredError, str]] = []
        switcher = ModelSwitcher(
            registry,
            config=self.config,
            state=self.state,
            runtime=self.runtime,
            core=self.core,
            turns=self.turns,
            governor=self.gov,
            lifecycle=lifecycle,
            probe_fn=lifecycle.probe,
            on_error_event=lambda err, mid: emitted_errors.append((err, mid)),
            vram_teardown_timeout_s=1.0,
            vram_poll_interval_s=0.01,
        )

        decision = switcher.request_switch(MODEL_ID_QWEN_9B, reason="try_heavy_model")
        self.assertEqual(decision.status, "rolled_back")
        self.assertEqual(decision.active_model_id, DEFAULT_MODEL_ID)
        self.assertEqual(switcher.active_model_id, DEFAULT_MODEL_ID)
        self.assertIsNotNone(decision.error)
        self.assertEqual(decision.error.code, "vram_oom")
        self.assertIn("rollback_load", decision.lifecycle_steps)

        # Structured error emitted and persisted to State.error_events.
        self.assertEqual(len(emitted_errors), 1)
        self.assertEqual(emitted_errors[0][0].code, "vram_oom")
        self.assertEqual(emitted_errors[0][1], MODEL_ID_QWEN_9B)
        persisted_errors = self.state.error_events(limit=5)
        self.assertTrue(any(row["code"] == "vram_oom" for row in persisted_errors))

    def _switcher(self, registry, lifecycle, errors=None):
        return ModelSwitcher(
            registry,
            config=self.config,
            state=self.state,
            runtime=self.runtime,
            core=self.core,
            turns=self.turns,
            governor=self.gov,
            lifecycle=lifecycle,
            probe_fn=lifecycle.probe,
            on_error_event=(lambda err, mid: errors.append(err)) if errors is not None else None,
            vram_teardown_timeout_s=0.2,
            vram_poll_interval_s=0.01,
        )

    def test_load_larger_than_the_gpu_is_refused_without_unloading(self):
        lifecycle = _RecordingLifecycle()
        registry = ModelRegistry(state=self.state, hardware=self.hw_8g)
        errors: list[StructuredError] = []
        switcher = self._switcher(registry, lifecycle, errors)
        saved = registry.require(DEFAULT_MODEL_ID).tuning
        # All MoE experts on an 8 GB GPU at full context: about 10 GB.
        oversized = replace(saved, gpu_layers=99, moe_cpu_offload_all=False, moe_cpu_offload_layers=0,
                            context_length=32768, kv_cache_k="f16", kv_cache_v="f16")

        decision = switcher.apply_tuning_and_reload(DEFAULT_MODEL_ID, oversized, reason="test")

        self.assertEqual(decision.status, "refused")
        self.assertEqual(decision.error.code, "memory_fit_exceeded")
        self.assertIn("the GPU has 8.0 GiB", decision.error.user_message)
        self.assertEqual(lifecycle.events, [])  # The running model was never unloaded.
        self.assertEqual(registry.require(DEFAULT_MODEL_ID).tuning, saved)
        self.assertEqual([e.code for e in errors], ["memory_fit_exceeded"])

    def test_load_needing_more_than_free_vram_rolls_back_without_loading_it(self):
        # Other programs hold 3 GB after teardown, leaving about 5.1 GB for a 5.3 GB load.
        lifecycle = _RecordingLifecycle(desktop_vram_used_mib=3000)
        registry = ModelRegistry(state=self.state, hardware=self.hw_8g)
        switcher = self._switcher(registry, lifecycle)

        decision = switcher.request_switch(MODEL_ID_ORNITH_9B, reason="test")

        self.assertEqual(decision.status, "rolled_back")
        self.assertEqual(decision.active_model_id, DEFAULT_MODEL_ID)
        self.assertEqual(decision.error.code, "memory_fit_exceeded")
        self.assertIn("is free", decision.error.user_message)
        self.assertIn("memory_fit_refused", decision.lifecycle_steps)
        self.assertNotIn("rollback_teardown", decision.lifecycle_steps)
        self.assertFalse(
            any(kind == "load_attempt" and str(detail).startswith(MODEL_ID_ORNITH_9B) for kind, detail in lifecycle.events)
        )
        self.assertEqual(lifecycle.events[-1], ("loaded", DEFAULT_MODEL_ID))

    def test_oversized_reload_of_the_same_model_is_not_retried(self):
        # As at startup: the model being loaded is also the one rollback would restore.
        lifecycle = _RecordingLifecycle(desktop_vram_used_mib=3000)
        registry = ModelRegistry(state=self.state, hardware=self.hw_8g)
        switcher = self._switcher(registry, lifecycle)

        decision = switcher.request_switch(DEFAULT_MODEL_ID, force_reload=True, reason="startup_autoload")

        self.assertEqual(decision.status, "failed")
        self.assertIn("rollback_skipped", decision.lifecycle_steps)
        self.assertEqual([kind for kind, _ in lifecycle.events], ["unload"])
        self.assertFalse(decision.model_loaded)

    def test_failed_rollback_leaves_no_model_loaded_and_a_retry_reloads(self):
        lifecycle = _RecordingLifecycle(fail_on_model_id=MODEL_ID_ORNITH_9B)
        registry = ModelRegistry(state=self.state, hardware=self.hw_8g)
        switcher = self._switcher(registry, lifecycle)
        load = lifecycle.load_model

        def fail_both(profile, **kwargs):
            if profile.id == DEFAULT_MODEL_ID and not getattr(lifecycle, "rollback_failed", False):
                lifecycle.rollback_failed = True
                raise RuntimeFailureError("vram_oom", "CUDA out of memory during rollback")
            return load(profile, **kwargs)

        lifecycle.load_model = fail_both
        decision = switcher.request_switch(MODEL_ID_ORNITH_9B, reason="test")

        self.assertEqual(decision.status, "failed")
        self.assertIn("rollback_failed", decision.lifecycle_steps)
        self.assertFalse(decision.model_loaded)
        self.assertFalse(decision.to_dict()["model_loaded"])
        self.assertFalse(switcher.model_loaded)
        # Choosing the model the registry names loads it instead of answering "unchanged".
        retry = switcher.request_switch(DEFAULT_MODEL_ID, reason="retry")
        self.assertEqual(retry.status, "switched")
        self.assertTrue(retry.model_loaded)
        self.assertTrue(switcher.model_loaded)
        self.assertEqual(lifecycle.events[-1], ("loaded", DEFAULT_MODEL_ID))
        self.assertEqual(switcher.request_switch(DEFAULT_MODEL_ID, reason="again").status, "unchanged")

    def test_per_model_profile_persistence_across_restarts(self):
        registry1 = ModelRegistry(state=self.state, hardware=self.hw_8g)
        moe = registry1.require(MODEL_ID_MINICPM_15B_MOE)
        custom_tuning = replace(
            moe.tuning,
            gpu_layers=99,
            moe_cpu_offload_all=False,
            moe_cpu_offload_layers=14,
            mmproj_placement="cpu",
            context_length=6144,
            kv_cache_k="q8_0",
            kv_cache_v="q4_0",
            flash_attn="on",
            batch_size=1024,
            ubatch_size=256,
            cpu_threads=6,
            use_mmap=False,
            thinking_enabled=True,
        )
        registry1.update_tuning(MODEL_ID_MINICPM_15B_MOE, custom_tuning)
        registry1.set_active_model(MODEL_ID_ORNITH_9B)

        # Simulate full application restart with a fresh State and fresh ModelRegistry.
        state2 = State(self.state.path, self.config.project)
        registry2 = ModelRegistry(state=state2, hardware=self.hw_8g)
        self.assertEqual(registry2.active_model_id, MODEL_ID_ORNITH_9B)
        restored = registry2.require(MODEL_ID_MINICPM_15B_MOE).tuning
        self.assertEqual(restored.moe_cpu_offload_layers, 14)
        self.assertFalse(restored.moe_cpu_offload_all)
        self.assertEqual(restored.mmproj_placement, "cpu")
        self.assertEqual(restored.context_length, 6144)
        self.assertEqual(restored.kv_cache_k, "q8_0")
        self.assertEqual(restored.kv_cache_v, "q4_0")
        self.assertEqual(restored.batch_size, 1024)
        self.assertEqual(restored.ubatch_size, 256)
        self.assertEqual(restored.cpu_threads, 6)
        self.assertFalse(restored.use_mmap)
        self.assertTrue(restored.thinking_enabled)


class MultiModelUiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = _make_config(self.root)
        self.hw_8g = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384, ram_available_mib=12288)
        self.lifecycle = _RecordingLifecycle()
        self.gov = ResourceGovernor(hardware=self.hw_8g, probe_fn=self.lifecycle.probe)
        self.context = ShellContext.create(
            self.config,
            governor=self.gov,
            lifecycle=self.lifecycle,
            auto_connect_quit=False,
            create_runtime=True,
        )
        self.theme = ThemeManager(self._app, initial_mode=ThemeMode.LIGHT)
        self.window = JarvisShellWindow(self.context, self.theme, restore_state=False)

    def tearDown(self):
        self.window.close()
        self.context.adapter.shutdown()
        self._tmp.cleanup()

    def test_compact_selector_and_command_palette_model_switching(self):
        # Compact selector in composer lists all 3 pre-configured models.
        self.assertEqual(self.window.active_model_selector.count(), 3)
        self.assertEqual(self.window.active_model_selector.currentData(), DEFAULT_MODEL_ID)

        # Command palette dynamically exposes all 3 models under "Model" category.
        items = self.window.palette_registry.collect_items()
        model_items = {item.payload: item for item in items if item.action_kind == "switch_model"}
        self.assertEqual(
            set(model_items.keys()),
            {
                MODEL_ID_MINICPM_15B_MOE,
                MODEL_ID_QWEN_9B,
                MODEL_ID_ORNITH_9B,
            },
        )
        self.assertEqual(model_items[DEFAULT_MODEL_ID].badge, "Active")

        # Executing palette item switches active model and syncs compact selector.
        self.window._execute_palette_item(model_items[MODEL_ID_ORNITH_9B])
        self.assertEqual(self.context.model_registry.active_model_id, MODEL_ID_ORNITH_9B)
        self.assertEqual(self.window.active_model_selector.currentData(), MODEL_ID_ORNITH_9B)

    def test_diagnostics_tuner_no_auto_restart_and_explicit_apply_reload(self):
        view = self.window.diagnostics_view
        # Select MiniCPM5 15B-A2.5B in the Diagnostics & Tuning per-model tuner.
        idx = view.tuner_model_combo.findData(MODEL_ID_MINICPM_15B_MOE)
        self.assertGreaterEqual(idx, 0)
        view.tuner_model_combo.setCurrentIndex(idx)

        # Ticking sliders/spinboxes/checkboxes updates memory-fit estimate WITHOUT reloading backend.
        events_before = len(self.lifecycle.events)
        view.moe_cpu_offload_all_check.setChecked(False)
        view.moe_cpu_offload_layers_spin.setValue(0)
        view.model_mmproj_combo.setCurrentText("gpu")
        self.assertEqual(len(self.lifecycle.events), events_before)
        self.assertIsNotNone(view.last_memory_fit)
        self.assertEqual(view.last_memory_fit.overall_status, "oom_risk")

        # Reset to Known-Good Defaults restores the safe CPU MoE split without auto-reloading.
        reset_prof = view.reset_selected_model_defaults()
        self.assertIsNotNone(reset_prof)
        self.assertEqual(reset_prof.tuning.moe_cpu_offload_layers, 14)
        self.assertEqual(len(self.lifecycle.events), events_before)

        # Explicit Apply & Reload persists tuning and reloads backend.
        decision = view.apply_and_reload_model_tuning()
        self.assertIsNotNone(decision)
        self.assertIn(decision.status, {"switched", "reloaded"})
        self.assertGreater(len(self.lifecycle.events), events_before)

        # Zero inline setStyleSheet() in diagnostics_tuning.py.
        src = Path(__file__).resolve().parent.parent / "jarvis" / "ui" / "diagnostics_tuning.py"
        self.assertNotIn("setStyleSheet(", src.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
