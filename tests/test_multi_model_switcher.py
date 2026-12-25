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
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from jarvis.config import COMPACT_HARNESS, EXPANDED_HARNESS, Config, Endpoint, JarvisError, Mode
from jarvis.core import Core
from jarvis.errors import RuntimeFailureError, StructuredError
from jarvis.hardware_probe import HardwareProfile, simulate_hardware
from jarvis.model_registry import (
    DEFAULT_MODEL_ID,
    MODEL_ID_GEMMA_26B_MOE,
    MODEL_ID_MINICPM_15B_MOE,
    MODEL_ID_QWEN4_35B_MOE,
    MODEL_ID_QWEN_35B_MOE,
    MODEL_ID_QWEN_9B,
    ModelRegistry,
    ModelTuningConfig,
    build_default_model_profiles,
    discover_local_model_files,
    estimate_memory_fit,
)
from jarvis.model_switcher import ModelSwitcher
from jarvis.resource_governor import ResourceGovernor
from jarvis.routing import classify_request, expanded_tool_route, lexical_route
from jarvis.runtime import Llama, Result
from jarvis.state import State
from jarvis.tool_flow import Receipt, ToolFlow
from jarvis.tool_schema import ToolError
from jarvis.turns import Turns
from jarvis.web_search import Hit, Lookup, Source, WebSearch
from jarvis.workspace import Workspace, instructions as workspace_instructions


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
                MODEL_ID_QWEN4_35B_MOE,
                MODEL_ID_QWEN_35B_MOE,
                MODEL_ID_GEMMA_26B_MOE,
            },
        )
        # Small models stay on compact harness; bigger 32 GB models default to expanded.
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].harness_tier, "compact")
        self.assertEqual(p8[MODEL_ID_QWEN_9B].harness_tier, "compact")
        self.assertEqual(p8[MODEL_ID_QWEN4_35B_MOE].harness_tier, "expanded")
        self.assertEqual(p8[MODEL_ID_QWEN_35B_MOE].harness_tier, "expanded")
        self.assertEqual(p8[MODEL_ID_GEMMA_26B_MOE].harness_tier, "expanded")
        # Qwen 4 35B-A3B MoE: lazy mmap Engram streaming + built-in MTP speculative decoding + CPU mmproj + thinking
        q4 = p8[MODEL_ID_QWEN4_35B_MOE]
        self.assertEqual(q4.architecture, "moe")
        self.assertEqual(q4.quant, "IQ4_XS")
        self.assertEqual(q4.tuning.lazy_mode, "on")
        self.assertEqual(q4.tuning.spec_type, "draft-mtp")
        self.assertEqual(q4.tuning.spec_draft_n_max, 2)
        self.assertEqual(q4.tuning.mmproj_placement, "cpu")
        self.assertTrue(q4.tuning.thinking_enabled)
        cmd_q4 = q4.llama_server_args(Path("llama-server"))
        self.assertEqual(cmd_q4[cmd_q4.index("--load-mode") + 1], "mmap")
        self.assertEqual(cmd_q4[cmd_q4.index("--lazy-mode") + 1], "on")
        self.assertEqual(cmd_q4[cmd_q4.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(cmd_q4[cmd_q4.index("--spec-draft-n-max") + 1], "2")
        self.assertIn("--mmproj", cmd_q4)
        self.assertIn("--no-mmproj-offload", cmd_q4)
        # Seeding defaults while another model occupies VRAM must still use total GPU capacity, not low free VRAM.
        hw_8g_busy = simulate_hardware(vram_total_mib=8192, vram_free_mib=700, ram_total_mib=32768, ram_available_mib=20000)
        p8_busy = {p.id: p for p in build_default_model_profiles(hw_8g_busy)}
        self.assertEqual(p8_busy[MODEL_ID_QWEN4_35B_MOE].tuning.gpu_layers, 99)
        busy = p8_busy[MODEL_ID_QWEN4_35B_MOE].tuning
        self.assertEqual((busy.moe_cpu_offload_layers, busy.context_length, busy.ubatch_size), (38, 65536, 1024))
        # With 16 GB of RAM the context stays small.
        self.assertEqual(q4.tuning.context_length, 16384)
        # MiniCPM5 15B-A2.5B MoE: default 24K F16 KV + --n-cpu-moe 14
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].architecture, "moe")
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].tuning.gpu_layers, 99)
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].tuning.moe_cpu_offload_layers, 14)
        self.assertEqual(p8[MODEL_ID_MINICPM_15B_MOE].tuning.context_length, 24576)
        # Qwen 3.5 9B: dense daily driver, 100% VRAM
        self.assertEqual(p8[MODEL_ID_QWEN_9B].architecture, "dense")
        self.assertEqual(p8[MODEL_ID_QWEN_9B].tuning.gpu_layers, 99)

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

    def test_saved_qwen4_defaults_move_to_the_current_ones_and_changed_settings_stay(self):
        hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=32768, ram_available_mib=24576)
        default = {p.id: p for p in build_default_model_profiles(hw)}[MODEL_ID_QWEN4_35B_MOE]
        old = replace(default.tuning, context_length=32768, moe_cpu_offload_layers=36, batch_size=512, ubatch_size=256)
        for saved, expected in ((old, default.tuning), (replace(old, cpu_threads=3), replace(old, cpu_threads=3)),
                                (replace(old, context_length=8192), replace(old, context_length=8192))):
            with self.subTest(saved=saved), tempfile.TemporaryDirectory() as tmp:
                state = State(Path(tmp) / "jarvis.sqlite3", "test")
                state.save_model_profile(default.id, replace(default, tuning=saved).to_dict())
                for _ in range(2):
                    registry = ModelRegistry(state=state, hardware=hw, auto_discover_local=False)
                    self.assertEqual(registry.require(default.id).tuning, expected)

    def test_retired_model_is_removed_from_saved_registry(self):
        hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800)
        for retired in ("gemma-4-e4b", "lfm2.5-8b-a1b", "ornith-1.0-9b"):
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
        no_reasoning = replace(
            profiles[MODEL_ID_QWEN_9B],
            capabilities=replace(profiles[MODEL_ID_QWEN_9B].capabilities, thinking_mode=False),
            sampling=replace(profiles[MODEL_ID_QWEN_9B].sampling, reasoning_format=None),
        )
        self.assertNotIn("--reasoning-format", no_reasoning.llama_server_args(server))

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
        # Qwen 3.5 9B (same qwen35 dense architecture), all layers, 8K q8_0 cache: ~5.2 GiB.
        # MiniCPM5, --n-cpu-moe 14, 24K f16 cache: 5721 MiB (llama.cpp: 5694).
        hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=7000, ram_total_mib=16384, ram_available_mib=12288)
        profiles = {p.id: p for p in build_default_model_profiles(hw)}
        dense_9b = replace(profiles[MODEL_ID_QWEN_9B], gguf_path="", estimated_weights_mib=5368)
        moe = replace(profiles[MODEL_ID_MINICPM_15B_MOE], gguf_path="")
        dense_fit = estimate_memory_fit(dense_9b, hw, tuning=replace(
            dense_9b.tuning, gpu_layers=99, context_length=8192, kv_cache_k="q8_0", kv_cache_v="q8_0",
            flash_attn="auto", ubatch_size=512, mmproj_placement="disabled"))
        moe_fit = estimate_memory_fit(moe, hw, tuning=replace(
            moe.tuning, gpu_layers=99, moe_cpu_offload_all=False, moe_cpu_offload_layers=14, context_length=24576,
            kv_cache_k="f16", kv_cache_v="f16", flash_attn="auto", ubatch_size=256))

        # Within 250 MiB of each measurement, so the refusal check does not block loads that fit.
        self.assertLess(abs(dense_fit.estimated_vram_mib - 5162), 250)
        self.assertLess(abs(moe_fit.estimated_vram_mib - 5721), 250)
        # llama.cpp reported exactly these cache sizes: 8 attention layers for qwen35 9B, 28 for MiniCPM5.
        self.assertEqual(dense_fit.kv_vram_mib - dense_9b.recurrent_state_mib, 136)
        self.assertEqual(moe_fit.kv_vram_mib, 672)
        # The token embedding table stays in RAM even with every layer on the GPU.
        self.assertGreaterEqual(dense_fit.weights_ram_mib, dense_9b.cpu_resident_weights_mib)

    def test_saved_builtin_profiles_take_current_model_shape_and_keep_tuning(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = State(Path(tmp) / "jarvis.sqlite3", "shape-test")
            hw = simulate_hardware(vram_total_mib=8192, vram_free_mib=6800)
            registry = ModelRegistry(state=state, hardware=hw)
            qwen = registry.require(MODEL_ID_QWEN_9B)
            stale = replace(qwen, total_layers=36, kv_bytes_per_token_f16=131072, cpu_resident_weights_mib=0,
                            recurrent_state_mib=0, tuning=replace(qwen.tuning, context_length=12288))
            registry.upsert_profile(stale)

            reloaded = ModelRegistry(state=state, hardware=hw).require(MODEL_ID_QWEN_9B)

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

        # Switch from the default MiniCPM5 -> Qwen 3.5 9B (mmproj disabled & thinking_enabled=False on 8 GB)
        decision = switcher.request_switch(MODEL_ID_QWEN_9B, reason="test_switch")
        self.assertEqual(decision.status, "switched")
        self.assertEqual(decision.active_model_id, MODEL_ID_QWEN_9B)
        self.assertEqual(decision.lifecycle_steps, ("teardown", "confirm_vram_freed", "load"))

        # Verify strict sequential teardown: unload happened before load_attempt, and VRAM was freed (500 MiB) before load!
        self.assertEqual(lifecycle.events[0], ("unload", DEFAULT_MODEL_ID))
        self.assertEqual(lifecycle.events[1], ("load_attempt", f"{MODEL_ID_QWEN_9B}:vram_used=500"))
        self.assertEqual(lifecycle.events[2], ("loaded", MODEL_ID_QWEN_9B))

        # Conversation thread is preserved untouched.
        history = self.state.history(self.task)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["user_text"], "Remember constraint X")

        # Thinking disabled on Qwen 3.5 9B by default -> enable_thinking stays False even for thinking mode.
        _, req_body = self.runtime.request([{"role": "user", "content": "hi"}], "thinking", self.core.config.modes["fast"])
        self.assertEqual(req_body["model"], MODEL_ID_QWEN_9B)
        self.assertEqual(req_body["chat_template_kwargs"], {"enable_thinking": False})

        # Vision capability disabled on Qwen 3.5 9B (8 GB default) -> Turns.review_screen forces ocr_only=True.
        seen_ocr_flags: list[bool] = []

        class _FakeScreen:
            def run(self, task_id, text, capture, *, audit=False, cancel=None, ocr_only=False, mode="fast",
                    text_model=None):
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

        decision = switcher.request_switch(MODEL_ID_QWEN_9B, reason="test")

        self.assertEqual(decision.status, "rolled_back")
        self.assertEqual(decision.active_model_id, DEFAULT_MODEL_ID)
        self.assertEqual(decision.error.code, "memory_fit_exceeded")
        self.assertIn("is free", decision.error.user_message)
        self.assertIn("memory_fit_refused", decision.lifecycle_steps)
        self.assertNotIn("rollback_teardown", decision.lifecycle_steps)
        self.assertFalse(
            any(kind == "load_attempt" and str(detail).startswith(MODEL_ID_QWEN_9B) for kind, detail in lifecycle.events)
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
        lifecycle = _RecordingLifecycle(fail_on_model_id=MODEL_ID_QWEN_9B)
        registry = ModelRegistry(state=self.state, hardware=self.hw_8g)
        switcher = self._switcher(registry, lifecycle)
        load = lifecycle.load_model

        def fail_both(profile, **kwargs):
            if profile.id == DEFAULT_MODEL_ID and not getattr(lifecycle, "rollback_failed", False):
                lifecycle.rollback_failed = True
                raise RuntimeFailureError("vram_oom", "CUDA out of memory during rollback")
            return load(profile, **kwargs)

        lifecycle.load_model = fail_both
        decision = switcher.request_switch(MODEL_ID_QWEN_9B, reason="test")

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
        registry1.set_active_model(MODEL_ID_QWEN_9B)

        # Simulate full application restart with a fresh State and fresh ModelRegistry.
        state2 = State(self.state.path, self.config.project)
        registry2 = ModelRegistry(state=state2, hardware=self.hw_8g)
        self.assertEqual(registry2.active_model_id, MODEL_ID_QWEN_9B)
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


class _FakeExpandedLlama(Llama):
    """Deterministic Llama subclass for testing native/envelope tool calls and web summaries."""

    def __init__(self, replies):
        self.endpoint = Endpoint(url="http://127.0.0.1:8080", model="test")
        self.context = 32768
        self.timeout_seconds = 60.0
        self.parallel = 1
        self._replies = list(replies)
        self.calls: list[dict] = []

    def choose(self, prompt, letters, *, cancel=None):
        return None

    def generate(self, messages, mode_name, mode, on_text=None, **kwargs):
        self.calls.append({
            "messages": messages,
            "mode_name": mode_name,
            "mode": mode,
            "kwargs": dict(kwargs),
        })
        reply = self._replies.pop(0)
        if on_text is not None and reply.text and not reply.tool_calls:
            on_text(reply.text)
        return reply


def _native_tool_reply(name: str, arguments_json: str, call_id: str = "call_0") -> Result:
    return Result(
        text="",
        finish_reason="tool_calls",
        tool_calls=(
            {
                "index": 0,
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments_json},
            },
        ),
    )


class _Recording32GBLifecycle(_RecordingLifecycle):
    """Simulates an 8 GB VRAM + 32 GB RAM host with optional failure injection."""

    def probe(self) -> HardwareProfile:
        self.probe_calls += 1
        if self._teardown_polls_remaining > 0:
            self._teardown_polls_remaining -= 1
            if self._teardown_polls_remaining == 0:
                self.vram_used_mib = self.desktop_vram_used_mib
        return simulate_hardware(
            vram_total_mib=8192,
            vram_free_mib=max(0, 8192 - self.vram_used_mib),
            ram_total_mib=32768,
            ram_available_mib=26000,
        )


class HarnessTierAnd32GBModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sources = self.root / "fixtures" / "tool-inputs"
        self.sources.mkdir(parents=True)
        (self.sources / "alpha.md").write_text("Alpha launch date is June 15.", encoding="utf-8")
        (self.sources / "beta.md").write_text("Beta launch date is July 20.", encoding="utf-8")
        self.config = replace(
            _make_config(self.root),
            timeout_seconds=120.0,
            tools={"source_root": str(self.sources), "draft_root": str(self.root / "drafts")},
            search={"provider": "fixture", "privacy_check": False},
        )
        self.state = State(self.root / "state" / "jarvis.sqlite3", self.config.project)
        self.hw_16g = simulate_hardware(
            vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=16384, ram_available_mib=11000
        )
        self.hw_32g = simulate_hardware(
            vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=32768, ram_available_mib=26000
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_small_models_load_compact_and_preserve_small_model_environment(self):
        registry = ModelRegistry(state=self.state, hardware=self.hw_16g, auto_discover_local=False)
        runtime = _FakeExpandedLlama([])
        core = Core(self.config, self.state, runtime)
        turns = Turns(self.config, self.state, runtime)
        switcher = ModelSwitcher(
            registry,
            config=self.config,
            state=self.state,
            runtime=runtime,
            core=core,
            turns=turns,
            lifecycle=_RecordingLifecycle(),
            probe_fn=lambda: self.hw_16g,
            vram_teardown_timeout_s=0.3,
            vram_poll_interval_s=0.01,
        )

        self.assertEqual(switcher.active_harness, COMPACT_HARNESS)
        self.assertEqual(turns.config.harness, COMPACT_HARNESS)
        self.assertEqual(turns.config.hardware["harness_tier"], "compact")
        self.assertEqual(turns.config.tools["proposal_mode"], "fast")
        self.assertEqual(turns.config.tools["plan_mode"], "fast")
        self.assertEqual(turns.config.search["passage_chars"], 1050)
        self.assertEqual(turns.config.search["max_queries"], 2)
        self.assertEqual(turns.config.search["max_fetches"], 5)
        self.assertEqual(turns.config.timeout_seconds, 120.0)

        flow = ToolFlow(turns.config, self.state, runtime)
        self.assertEqual(flow.proposal_mode, "fast")
        self.assertEqual(flow.plan_proposal_mode, "fast")
        self.assertEqual(flow.max_tool_steps, 1)
        self.assertFalse(flow.model_assisted_routing)
        self.assertEqual(flow.resolve_proposal_mode("deep"), "fast")

        # Workspace compact read hint (35-50 lines) and compact 24K step/time caps preserved.
        project = self.root / "proj"
        project.mkdir()
        (project / "app.py").write_text("x = 1\n", encoding="utf-8")
        ws = Workspace(turns.config, self.state, runtime, project, "Inspect app.py")
        steps, _, seconds = ws._budgets()
        self.assertEqual((steps, seconds), (18, 240))
        self.assertEqual(ws._read_default(), 45)
        self.assertIn('count:45', workspace_instructions(
            limits=type("L", (), {"describe": lambda self: "test"})(), read_count=ws._read_default()
        ))

        # 35B Q4_K_M on 16 GB RAM is safely refused without unloading the running small model.
        fit_35b_16g = estimate_memory_fit(registry.require(MODEL_ID_QWEN_35B_MOE), self.hw_16g)
        self.assertTrue(fit_35b_16g.exceeds_capacity)
        decision = switcher.request_switch(MODEL_ID_QWEN_35B_MOE, reason="test_16g_refusal")
        self.assertEqual(decision.status, "refused")
        self.assertEqual(switcher.active_model_id, DEFAULT_MODEL_ID)
        self.assertEqual(switcher.active_harness.tier, "compact")

    def test_32gb_bigger_model_auto_switches_to_expanded_and_restores_compact_on_switch_or_oom_rollback(self):
        registry = ModelRegistry(state=self.state, hardware=self.hw_32g, auto_discover_local=False)
        qwen35 = registry.require(MODEL_ID_QWEN_35B_MOE)
        gemma26 = registry.require(MODEL_ID_GEMMA_26B_MOE)

        # Verify 32 GB profiles have 32K context and dynamic --n-cpu-moe offload that fits 8 GB VRAM + 32 GB RAM.
        self.assertEqual(qwen35.tuning.context_length, 32768)
        self.assertGreater(qwen35.tuning.moe_cpu_offload_layers, 0)
        self.assertIn("--n-cpu-moe", qwen35.llama_server_args(Path("llama-server")))
        self.assertNotEqual(estimate_memory_fit(qwen35, self.hw_32g).overall_status, "oom_risk")

        self.assertEqual(gemma26.tuning.context_length, 32768)
        self.assertTrue(gemma26.capabilities.vision)
        self.assertNotEqual(estimate_memory_fit(gemma26, self.hw_32g).overall_status, "oom_risk")

        lifecycle = _Recording32GBLifecycle()
        runtime = _FakeExpandedLlama([])
        core = Core(self.config, self.state, runtime)
        turns = Turns(self.config, self.state, runtime)
        switcher = ModelSwitcher(
            registry,
            config=self.config,
            state=self.state,
            runtime=runtime,
            core=core,
            turns=turns,
            lifecycle=lifecycle,
            probe_fn=lifecycle.probe,
            vram_teardown_timeout_s=0.3,
            vram_poll_interval_s=0.01,
        )
        self.assertEqual(turns.config.harness, COMPACT_HARNESS)

        # 1. Switch to Qwen 3.5 35B -> automatically switches config, turns, tool_flow, workspace to expanded.
        sw_big = switcher.request_switch(MODEL_ID_QWEN_35B_MOE, reason="upgrade_32gb")
        self.assertEqual(sw_big.status, "switched")
        self.assertEqual(sw_big.harness_tier, "expanded")
        self.assertEqual(switcher.active_harness, EXPANDED_HARNESS)
        self.assertEqual(turns.config.harness, EXPANDED_HARNESS)
        self.assertEqual(core.config.harness, EXPANDED_HARNESS)
        self.assertEqual(turns.config.context, 32768)
        self.assertEqual(turns.config.tools["proposal_mode"], "auto")
        self.assertEqual(turns.config.tools["plan_mode"], "auto")
        self.assertEqual(turns.config.search["passage_chars"], 1700)
        self.assertEqual(turns.config.search["max_queries"], 4)
        self.assertEqual(turns.config.search["max_fetches"], 8)
        self.assertGreaterEqual(turns.config.timeout_seconds, 360.0)

        flow_big = ToolFlow(turns.config, self.state, runtime)
        self.assertEqual(flow_big.proposal_mode, "auto")
        self.assertEqual(flow_big.plan_proposal_mode, "auto")
        self.assertEqual(flow_big.resolve_proposal_mode("deep"), "thinking")
        self.assertGreaterEqual(flow_big.max_tool_steps, 4)
        self.assertTrue(flow_big.model_assisted_routing)

        project = self.root / "proj2"
        project.mkdir()
        (project / "main.py").write_text("pass\n", encoding="utf-8")
        ws_big = Workspace(turns.config, self.state, runtime, project, "Inspect main.py")
        self.assertEqual(ws_big._read_default(), 160)
        self.assertEqual(ws_big._budgets()[:1] + ws_big._budgets()[2:], (24, 420))

        # 2. Switch back to MiniCPM5 -> cleanly restores compact with zero leaked expanded values.
        sw_small = switcher.request_switch(MODEL_ID_MINICPM_15B_MOE, reason="back_to_small")
        self.assertEqual(sw_small.status, "switched")
        self.assertEqual(sw_small.harness_tier, "compact")
        self.assertEqual(turns.config.harness, COMPACT_HARNESS)
        self.assertEqual(turns.config.tools["proposal_mode"], "fast")
        self.assertEqual(turns.config.tools["plan_mode"], "fast")
        self.assertEqual(turns.config.search["passage_chars"], 1050)
        self.assertEqual(turns.config.search["max_queries"], 2)
        self.assertEqual(turns.config.search["max_fetches"], 5)
        self.assertEqual(turns.config.timeout_seconds, 120.0)
        ws_small = Workspace(turns.config, self.state, runtime, project, "Inspect main.py")
        self.assertEqual(ws_small._read_default(), 45)

        # 3. OOM rollback when switching from compact small model to Gemma 26B restores compact cleanly.
        lifecycle.fail_on_model_id = MODEL_ID_GEMMA_26B_MOE
        sw_oom = switcher.request_switch(MODEL_ID_GEMMA_26B_MOE, reason="oom_test")
        self.assertEqual(sw_oom.status, "rolled_back")
        self.assertEqual(sw_oom.active_model_id, MODEL_ID_MINICPM_15B_MOE)
        self.assertEqual(sw_oom.harness_tier, "compact")
        self.assertEqual(turns.config.harness, COMPACT_HARNESS)
        self.assertEqual(turns.config.tools["proposal_mode"], "fast")
        self.assertEqual(turns.config.timeout_seconds, 120.0)

    def test_manual_harness_override_works_regardless_of_loaded_model_and_persists(self):
        registry = ModelRegistry(state=self.state, hardware=self.hw_32g, auto_discover_local=False)
        lifecycle = _Recording32GBLifecycle()
        runtime = _FakeExpandedLlama([])
        turns = Turns(self.config, self.state, runtime)
        switcher = ModelSwitcher(
            registry,
            config=self.config,
            state=self.state,
            runtime=runtime,
            turns=turns,
            lifecycle=lifecycle,
            probe_fn=lifecycle.probe,
            vram_teardown_timeout_s=0.3,
            vram_poll_interval_s=0.01,
        )

        # Force expanded on small model without restarting the server.
        loads_before = len(lifecycle.events)
        applied = switcher.set_harness_override("expanded")
        self.assertEqual(applied, EXPANDED_HARNESS)
        self.assertEqual(turns.config.harness, EXPANDED_HARNESS)
        self.assertEqual(len(lifecycle.events), loads_before)  # No server reload needed.

        # Force compact on big model -> stays compact even after switching to Qwen 35B.
        switcher.set_harness_override("compact")
        sw = switcher.request_switch(MODEL_ID_QWEN_35B_MOE, reason="override_check")
        self.assertEqual(sw.status, "switched")
        self.assertEqual(sw.harness_tier, "compact")
        self.assertEqual(turns.config.harness, COMPACT_HARNESS)

        # Returning to auto immediately activates expanded for the active Qwen 35B profile.
        switcher.set_harness_override("auto")
        self.assertEqual(turns.config.harness, EXPANDED_HARNESS)

        # Per-model tuning harness_override also works directly via ModelProfile.effective_harness().
        small = registry.require(MODEL_ID_MINICPM_15B_MOE)
        self.assertEqual(small.effective_harness(), "compact")
        forced = replace(small, tuning=replace(small.tuning, harness_override="expanded"))
        self.assertEqual(forced.effective_harness(), "expanded")
        self.assertEqual(forced.apply_to_config(self.config).harness, EXPANDED_HARNESS)

        # Registry persists global harness_override across restarts.
        switcher.set_harness_override("compact")
        restarted = ModelRegistry(state=State(self.state.path, self.config.project), hardware=self.hw_32g, auto_discover_local=False)
        self.assertEqual(restarted.harness_override, "compact")

    def test_expanded_multi_step_tool_loop_enforces_taint_write_approval_and_plan_mode(self):
        registry = ModelRegistry(state=self.state, hardware=self.hw_32g, auto_discover_local=False)
        expanded_cfg = registry.require(MODEL_ID_QWEN_35B_MOE).apply_to_config(self.config)
        task_id = self.state.create("admin", "Compare files and draft summary")

        # 1. Routing: multi-tool request is ambiguous in compact, upgraded to model_choice in expanded.
        allowed = {"file_read", "draft_read", "draft_create"}
        prompt = "Read alpha.md and beta.md, then save summary.md"
        self.assertEqual(lexical_route(prompt, allowed).decision, "ambiguous")
        self.assertEqual(expanded_tool_route(prompt, allowed).decision, "model_choice")
        dec_compact = classify_request(prompt, allowed_tools=allowed, harness_tier="compact")
        dec_expanded = classify_request(prompt, allowed_tools=allowed, harness_tier="expanded")
        self.assertEqual(dec_compact.tool_route.decision, "ambiguous")
        self.assertEqual(dec_expanded.tool_route.decision, "model_choice")

        # 2. Multi-step read -> read -> grounded answer persists taint ("file") in turn history.
        rt_reads = _FakeExpandedLlama([
            _native_tool_reply("file_read", '{"path": "alpha.md"}', call_id="c1"),
            _native_tool_reply("file_read", '{"path": "beta.md"}', call_id="c2"),
            Result(text="Alpha launches June 15 and Beta launches July 20.", finish_reason="stop"),
        ])
        turns = Turns(expanded_cfg, self.state, rt_reads)
        reply = turns.ask(task_id, "Read alpha.md and beta.md and compare their dates.", mode="deep")
        self.assertIn("June 15", reply.text)
        self.assertIn("July 20", reply.text)
        # Expanded defaults to native tool mode and honors Deep/thinking mode on tool proposals.
        self.assertIn("tools", rt_reads.calls[0]["kwargs"])
        self.assertEqual(rt_reads.calls[0]["mode_name"], "thinking")
        # Taint persisted from the multi-step reads.
        self.assertIn("file", self.state.chat_taint(task_id))

        # 3. Multi-step read -> write REQUIRES confirm_write() approval because step 1 marked taint.
        task2 = self.state.create("admin", "Read and draft")
        rt_denied = _FakeExpandedLlama([
            _native_tool_reply("file_read", '{"path": "alpha.md"}', call_id="c1"),
            _native_tool_reply("draft_create", '{"name": "out.md", "content": "June 15"}', call_id="c2"),
        ])
        confirm_calls = []
        flow_denied = ToolFlow(
            expanded_cfg,
            self.state,
            rt_denied,
            confirm=lambda req: (confirm_calls.append(req), False)[1],
        )
        with self.assertRaises(ToolError) as denied_exc:
            flow_denied.ask(task2, "Read alpha.md and save a draft to out.md", "fast", "native", None)
        self.assertEqual(denied_exc.exception.code, "confirmation_denied")
        self.assertEqual(len(confirm_calls), 1)
        self.assertIn("file", confirm_calls[0].sources)
        self.assertFalse((self.root / "drafts" / "out.md").exists())

        # Approving confirm_write() allows the write and still records the file taint.
        rt_approved = _FakeExpandedLlama([
            _native_tool_reply("file_read", '{"path": "alpha.md"}', call_id="c1"),
            _native_tool_reply("draft_create", '{"name": "out.md", "content": "June 15"}', call_id="c2"),
        ])
        flow_ok = ToolFlow(expanded_cfg, self.state, rt_approved, confirm=lambda _req: True)
        receipt = flow_ok.ask(task2, "Read alpha.md and save a draft to out.md", "fast", "native", None)
        self.assertIsInstance(receipt, Receipt)
        self.assertEqual(receipt.tool, "draft_create")
        self.assertTrue((self.root / "drafts" / "out.md").is_file())
        self.assertIn("file", self.state.chat_taint(task2))

        # 4. Plan Mode read-only enforcement blocks writes in expanded multi-step mode (even mid-loop).
        task3 = self.state.create("admin", "Plan mode test")
        self.state.set_plan_mode(task3, True)
        rt_plan = _FakeExpandedLlama([
            _native_tool_reply("file_read", '{"path": "alpha.md"}', call_id="c1"),
            _native_tool_reply("draft_create", '{"name": "blocked.md", "content": "nope"}', call_id="c2"),
        ])
        flow_plan = ToolFlow(expanded_cfg, self.state, rt_plan, confirm=lambda _req: True)
        with self.assertRaises(ToolError) as plan_exc:
            flow_plan.ask(task3, "Read alpha.md and save a draft to blocked.md", "fast", "native", None)
        self.assertEqual(plan_exc.exception.code, "plan_mode")
        self.assertFalse((self.root / "drafts" / "blocked.md").exists())

    def test_compact_web_turn_is_verbatim_only_while_expanded_enables_grounded_summary(self):
        registry = ModelRegistry(state=self.state, hardware=self.hw_32g, auto_discover_local=False)
        compact_cfg = registry.require(MODEL_ID_MINICPM_15B_MOE).apply_to_config(self.config)
        expanded_cfg = registry.require(MODEL_ID_QWEN_35B_MOE).apply_to_config(self.config)
        task_id = self.state.create("admin", "Web check")
        src = Source(
            id="W111111111111",
            url="https://example.org/ferry",
            title="Ferry Notice",
            kind="page",
            retrieved_at="2026-12-20T10:00:00+00:00",
            passage="The adult crossing fare is 12 dollars starting January 2026.",
            published="2026-01-01",
        )
        fake_web = type(
            "FakeWeb",
            (),
            {"lookup": lambda self, queries, cancel=None: Lookup("ok", "fixture", len(queries), 1, 5.0, (src,))},
        )()
        model_json = (
            '{"assessment":"answer","claims":[{"source_id":"W111111111111",'
            '"quote":"The adult crossing fare is 12 dollars starting January 2026."}],'
            '"summary":"Adult crossing fares are 12 dollars as of January 2026."}'
        )

        # Compact (even at 24K context): verbatim-only, no summary rendered.
        rt_compact = _FakeExpandedLlama([Result(text=model_json, finish_reason="stop")])
        reply_compact = Turns(compact_cfg, self.state, rt_compact, web=fake_web).ask(
            task_id, "Verify the latest ferry fare", online=True, public_queries=("ferry fare",)
        )
        self.assertIn("The adult crossing fare is 12 dollars starting January 2026.", reply_compact.text)
        self.assertNotIn("Adult crossing fares are 12 dollars", reply_compact.text)

        # Expanded: the model picks a numbered sentence, and its own wording leads when that sentence supports it.
        rt_expanded = _FakeExpandedLlama([Result(text=(
            '{"kind":"clear","search":"","statements":[{"from":["1"],'
            '"text":"Adult crossing fares are 12 dollars as of January 2026."}]}'), finish_reason="stop"),
            Result(text="[true]", finish_reason="stop")])
        reply_expanded = Turns(expanded_cfg, self.state, rt_expanded, web=fake_web).ask(
            task_id, "Verify the latest ferry fare", online=True, public_queries=("ferry fare",)
        )
        self.assertIn("Adult crossing fares are 12 dollars as of January 2026.", reply_expanded.text)
        self.assertIn("[example.org](https://example.org/ferry)", reply_expanded.text)

    def test_tuning_map_preserves_qwen4_lazy_mode_and_mtp_and_reports_fit_mib(self):
        from jarvis.qml_bridge.app_state_models import build_tuning_dict, preview_model_tuning, tuning_from_map

        hw_32g = simulate_hardware(
            vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=32768, ram_available_mib=24576
        )
        registry = ModelRegistry(state=self.state, hardware=hw_32g, auto_discover_local=False)
        q4 = registry.require(MODEL_ID_QWEN4_35B_MOE)

        # Partial update (e.g. changing only contextLength) must preserve lazy_mode and draft-mtp!
        updated = tuning_from_map(q4.tuning, {"contextLength": 65536})
        self.assertEqual(updated.context_length, 65536)
        self.assertEqual(updated.lazy_mode, "on")
        self.assertEqual(updated.spec_type, "draft-mtp")
        self.assertEqual(updated.spec_draft_n_max, 2)

        # Turning mmap off automatically disables lazy_mode.
        no_mmap = tuning_from_map(q4.tuning, {"useMmap": False})
        self.assertFalse(no_mmap.use_mmap)
        self.assertEqual(no_mmap.lazy_mode, "off")

        # UI tuning dict and preview must report non-zero estimated VRAM & RAM MiB and expose MTP/lazy fields.
        td = build_tuning_dict(registry, q4, harness_tier="expanded", harness_override="auto")
        self.assertGreater(td["estimatedVramMib"], 0)
        self.assertGreater(td["estimatedRamMib"], 0)
        self.assertEqual(td["lazyMode"], "on")
        self.assertEqual(td["specType"], "draft-mtp")
        self.assertEqual(td["specDraftNMax"], 2)
        self.assertTrue(td["supportsThinking"])

        prev = preview_model_tuning(registry, MODEL_ID_QWEN4_35B_MOE, {"modelId": MODEL_ID_QWEN4_35B_MOE, "contextLength": 32768})
        self.assertGreater(prev["estimatedVramMib"], 0)
        self.assertGreater(prev["estimatedRamMib"], 0)

    def test_expanded_harness_scales_history_pairs_and_prefill_and_restores_compact(self):
        hw_32g = simulate_hardware(
            vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=32768, ram_available_mib=24576
        )
        registry = ModelRegistry(state=self.state, hardware=hw_32g, auto_discover_local=False)
        q4 = registry.require(MODEL_ID_QWEN4_35B_MOE)
        mini = registry.require(MODEL_ID_MINICPM_15B_MOE)

        expanded_cfg = q4.apply_to_config(self.config)
        self.assertEqual(expanded_cfg.max_history_pairs, 32)
        self.assertEqual(expanded_cfg.context, 65536)
        self.assertNotEqual(estimate_memory_fit(q4, hw_32g).overall_status, "oom_risk")
        self.assertEqual(expanded_cfg.effective_max_prefill_tokens, 28672)

        compact_cfg = mini.apply_to_config(expanded_cfg)
        self.assertEqual(compact_cfg.max_history_pairs, self.config.max_history_pairs)
        self.assertEqual(compact_cfg.effective_max_prefill_tokens, 16384)

    def test_instant_thinking_toggle_and_ondemand_vision_reload(self):
        hw_32g = simulate_hardware(
            vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=32768, ram_available_mib=24576
        )
        gov = ResourceGovernor(hardware=hw_32g)
        runtime = Llama(self.config.endpoints["llama"], self.config.timeout_seconds, self.config.context)
        core = Core(self.config, self.state, runtime, governor=gov)
        turns = Turns(self.config, self.state, runtime, governor=gov)
        lifecycle = _RecordingLifecycle()
        lifecycle.probe = lambda: simulate_hardware(
            vram_total_mib=8192, vram_free_mib=7200, ram_total_mib=32768, ram_available_mib=24576
        )
        registry = ModelRegistry(state=self.state, hardware=hw_32g, auto_discover_local=False)
        q4 = registry.require(MODEL_ID_QWEN4_35B_MOE)
        registry.update_tuning(MODEL_ID_QWEN4_35B_MOE, replace(q4.tuning, mmproj_placement="ondemand"))
        switcher = ModelSwitcher(
            registry,
            config=self.config,
            state=self.state,
            runtime=runtime,
            core=core,
            turns=turns,
            governor=gov,
            lifecycle=lifecycle,
            probe_fn=lifecycle.probe,
            vram_teardown_timeout_s=0.5,
            vram_poll_interval_s=0.01,
        )
        dec = switcher.request_switch(MODEL_ID_QWEN4_35B_MOE, reason="load_q4")
        self.assertEqual(dec.status, "switched")
        self.assertFalse(switcher.vision_loaded)
        self.assertIn("--no-mmproj", lifecycle.loaded_commands[-1])

        # Instant thinking toggle off: no reload, immediately forces enable_thinking=False even in thinking mode.
        loads_before = len(lifecycle.loaded_commands)
        self.assertFalse(switcher.set_thinking_enabled(False))
        self.assertEqual(len(lifecycle.loaded_commands), loads_before)
        _, body_off = runtime.request([{"role": "user", "content": "hi"}], "thinking", core.config.modes["thinking"])
        self.assertEqual(body_off["chat_template_kwargs"], {"enable_thinking": False})

        self.assertTrue(switcher.set_thinking_enabled(True))
        _, body_on = runtime.request([{"role": "user", "content": "hi"}], "thinking", core.config.modes["thinking"])
        self.assertEqual(body_on["chat_template_kwargs"], {"enable_thinking": True})

        # On-demand vision reload loads mmproj on CPU when a vision turn requests it.
        vdec = switcher.ensure_vision_loaded(reason="screen_review")
        self.assertIsNotNone(vdec)
        self.assertEqual(vdec.status, "reloaded")
        self.assertTrue(switcher.vision_loaded)
        self.assertIn("--mmproj", lifecycle.loaded_commands[-1])
        self.assertIn("--no-mmproj-offload", lifecycle.loaded_commands[-1])
        # Second call is a no-op once vision is loaded.
        self.assertIsNone(switcher.ensure_vision_loaded(reason="screen_review_again"))

    def test_delete_downloaded_model_removes_split_shards_and_guards_active_and_external(self):
        hw_32g = simulate_hardware(
            vram_total_mib=8192, vram_free_mib=6800, ram_total_mib=32768, ram_available_mib=24576
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = root / "JarvisModels"
            q4_dir = model_dir / "Qwen4-35B-A3B"
            q4_dir.mkdir(parents=True)
            s1 = q4_dir / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
            s2 = q4_dir / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            mm = q4_dir / "mmproj-F16.gguf"
            s1.write_bytes(b"1" * 1000)
            s2.write_bytes(b"2" * 2000)
            mm.write_bytes(b"3" * 500)

            jan_dir = root / "JanModels" / "qwen3.5-9b"
            jan_dir.mkdir(parents=True)
            jan_gguf = jan_dir / "model.gguf"
            jan_gguf.write_bytes(b"9" * 400)

            registry = ModelRegistry(
                state=State(root / "s.sqlite3", "del-test"),
                hardware=hw_32g,
                model_dir=model_dir,
                search_roots=(model_dir, root / "JanModels"),
            )
            # Active model (MiniCPM5) is not downloaded, Qwen4 is non-active & deletable, Jan Qwen9B is external.
            self.assertTrue(registry.can_delete_downloaded_model(MODEL_ID_QWEN4_35B_MOE))
            self.assertFalse(registry.can_delete_downloaded_model(MODEL_ID_QWEN_9B))
            with self.assertRaises(JarvisError):
                registry.delete_downloaded_model(MODEL_ID_QWEN_9B)
            self.assertTrue(jan_gguf.is_file())

            # Active model cannot be deleted.
            registry.set_active_model(MODEL_ID_QWEN4_35B_MOE)
            self.assertFalse(registry.can_delete_downloaded_model(MODEL_ID_QWEN4_35B_MOE))
            with self.assertRaises(JarvisError):
                registry.delete_downloaded_model(MODEL_ID_QWEN4_35B_MOE)

            # Switch away and delete Qwen4: removes both split shards, mmproj, and empty folder.
            registry.set_active_model(MODEL_ID_MINICPM_15B_MOE)
            deleted, freed = registry.delete_downloaded_model(MODEL_ID_QWEN4_35B_MOE)
            self.assertEqual(len(deleted), 3)
            self.assertEqual(freed, 3500)
            self.assertFalse(s1.exists())
            self.assertFalse(s2.exists())
            self.assertFalse(mm.exists())
            self.assertFalse(q4_dir.exists())
            self.assertFalse(registry.is_model_downloaded(MODEL_ID_QWEN4_35B_MOE))


if __name__ == "__main__":
    unittest.main()
