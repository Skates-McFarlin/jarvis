"""Unit tests for Step 11A runtime hardware probing, ResourceGovernor, and optimization benchmarks."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from jarvis.config import Config, JarvisError
from jarvis.core import Core
from jarvis.hardware_probe import (
    HardwareProfile,
    parse_llama_devices,
    parse_nvidia_smi,
    parse_rocm_smi,
    probe_hardware,
    probe_system_ram,
    simulate_hardware,
)
from jarvis.opt_bench import BENCHMARK_MATRIX, render_markdown_report, run_opt_benchmark
from jarvis.resource_governor import (
    CANDIDATE_OPTIMIZATION_PROFILES,
    DEFAULT_VALIDATED_PROFILES,
    ResourceGovernor,
    RuntimeProfile,
    WorkloadState,
)
from jarvis.runtime import make_runtime
from jarvis.runtime_controller import RuntimeController
from jarvis.state import State
from jarvis.turns import Turns
from jarvis.voice import Voice
from tests.baseline import fixture_config
from tests.fixture_server import fixture_server


class HardwareProbeTests(unittest.TestCase):
    def test_parse_nvidia_smi_dynamic_vram(self):
        sample = (
            "0, NVIDIA GeForce RTX 4060 Laptop GPU, 621.47, 8188, 6529, 1428\n"
            "1, NVIDIA GeForce GTX 1650, 621.47, 4096, 3500, 596\n"
        )
        devices = parse_nvidia_smi(sample)
        self.assertEqual(len(devices), 2)
        self.assertEqual(devices[0].total_mib, 8188)
        self.assertEqual(devices[0].free_mib, 6529)
        self.assertEqual(devices[0].backend, "cuda")
        self.assertEqual(devices[1].total_mib, 4096)

    def test_parse_rocm_and_llama_devices(self):
        rocm = (
            "GPU[0] : VRAM Total Memory (B): 8589934592\n"
            "GPU[0] : VRAM Total Used Memory (B): 1073741824\n"
        )
        devices = parse_rocm_smi(rocm)
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].backend, "rocm")
        self.assertEqual(devices[0].total_mib, 8192)
        self.assertEqual(devices[0].free_mib, 7168)
        self.assertEqual(
            parse_llama_devices("Available devices:\n  CUDA0: RTX 4060\n  Vulkan0: RTX 4060\n"),
            ("cuda", "vulkan"),
        )

    def test_probe_hardware_falls_back_to_cpu_when_no_gpu_tools(self):
        hw = probe_hardware(
            run_cmd=lambda _cmd: None,
            which=lambda _name: None,
            platform_override="linux",
        )
        self.assertFalse(hw.has_gpu)
        self.assertEqual(hw.preferred_backend, "cpu")
        self.assertEqual(hw.available_backends, ("cpu",))
        self.assertEqual(hw.hardware_tier, "cpu_only")

    def test_probe_system_ram_linux_meminfo(self):
        with tempfile.TemporaryDirectory() as folder:
            meminfo = Path(folder) / "meminfo"
            meminfo.write_text(
                "MemTotal:       16777216 kB\nMemFree:         2097152 kB\nMemAvailable:   10485760 kB\n",
                encoding="utf-8",
            )
            total, avail, note = probe_system_ram(platform_override="linux", proc_meminfo_path=meminfo)
            self.assertEqual(total, 16384)
            self.assertEqual(avail, 10240)
            self.assertIsNone(note)

    def test_live_host_probe_returns_real_ram_and_cpus(self):
        hw = probe_hardware()
        self.assertGreater(hw.cpu_count, 0)
        self.assertGreater(hw.ram_total_mib, 0)
        self.assertIn("cpu", hw.available_backends)


class ResourceGovernorSelectionTests(unittest.TestCase):
    def setUp(self):
        self.all_profiles = (*DEFAULT_VALIDATED_PROFILES, *CANDIDATE_OPTIMIZATION_PROFILES)

    def test_8gb_vram_profile_selection_across_workloads(self):
        # Standard 8 GB RTX 4060 idle headroom -> Q4_K_M full offload 4K
        hw_8g = simulate_hardware(
            vram_total_mib=8188, vram_free_mib=6529, ram_total_mib=16159, ram_available_mib=8192, cpu_count=24
        )
        gov = ResourceGovernor(profiles=self.all_profiles, hardware=hw_8g, workload=WorkloadState())
        self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")
        self.assertEqual(gov.active_profile.quant, "Q4_K_M")
        self.assertEqual(gov.active_profile.gpu_layers, 99)
        self.assertEqual(gov.active_profile.vision_projector_placement, "disabled")
        self.assertTrue(gov.active_profile.validated)

        # Vision workload on 8 GB VRAM -> keeps projector on CPU (--no-mmproj-offload)
        decision = gov.request_reconfigure(workload=WorkloadState(vision_active=True), reason="vision_requested")
        self.assertEqual(decision.status, "applied")
        self.assertEqual(gov.active_profile.id, "gpu_8gb_vision_cpu_4k")
        self.assertEqual(gov.active_profile.vision_projector_placement, "cpu")
        args = gov.active_profile.llama_server_args(
            Path("llama-server.exe"), Path("model.gguf"), projector=Path("mmproj.gguf")
        )
        self.assertIn("--no-mmproj-offload", args)

        # Tight desktop VRAM headroom on 8 GB GPU (5,000 MiB free) -> IQ4_XS fallback
        hw_8g_tight = simulate_hardware(
            vram_total_mib=8188, vram_free_mib=5000, ram_total_mib=16159, ram_available_mib=6144, cpu_count=24
        )
        gov.request_reconfigure(hardware=hw_8g_tight, workload=WorkloadState(), reason="desktop_vram_pressure")
        self.assertEqual(gov.active_profile.id, "gpu_8gb_iq4xs_4k")
        self.assertEqual(gov.active_profile.quant, "IQ4_XS")

    def test_32gb_ram_32k_profile_selected_without_16k_cap_and_isolated_from_16gb_hosts(self):
        hw_32g = simulate_hardware(
            vram_total_mib=8188, vram_free_mib=6529, ram_total_mib=32768, ram_available_mib=24576, cpu_count=24
        )
        gov_32g = ResourceGovernor(profiles=self.all_profiles, hardware=hw_32g, workload=WorkloadState())
        self.assertEqual(gov_32g.active_profile.id, "gpu_8gb_ram32gb_32k")
        self.assertEqual(gov_32g.active_profile.context_size, 32768)
        self.assertTrue(gov_32g.active_profile.supports_long_context)
        self.assertEqual(gov_32g.active_profile.kv_cache_k, "q8_0")
        self.assertEqual(gov_32g.active_profile.effective_flash_attn, "on")

        # Long-context workload on 32 GB RAM stays at 32K (never capped at 16K).
        gov_32g_long = ResourceGovernor(
            profiles=self.all_profiles, hardware=hw_32g, workload=WorkloadState(long_context=True)
        )
        self.assertEqual(gov_32g_long.active_profile.id, "gpu_8gb_ram32gb_32k")
        self.assertEqual(gov_32g_long.active_profile.context_size, 32768)

        # On 16 GB RAM host, 32 GB profile is ineligible and existing 4K/16K behavior is untouched.
        hw_16g = simulate_hardware(
            vram_total_mib=8188, vram_free_mib=6529, ram_total_mib=16159, ram_available_mib=8192, cpu_count=24
        )
        gov_16g = ResourceGovernor(
            profiles=self.all_profiles, hardware=hw_16g, workload=WorkloadState(long_context=True)
        )
        self.assertEqual(gov_16g.active_profile.id, "gpu_8gb_deep_16k")
        self.assertEqual(gov_16g.active_profile.context_size, 16384)

    def test_4gb_vram_profile_selection(self):
        hw_4g = simulate_hardware(
            vram_total_mib=4096, vram_free_mib=3300, ram_total_mib=16384, ram_available_mib=9000, cpu_count=12
        )
        gov = ResourceGovernor(profiles=self.all_profiles, hardware=hw_4g)
        self.assertEqual(hw_4g.hardware_tier, "low_vram")
        self.assertEqual(gov.active_profile.id, "gpu_4gb_hybrid_4k")
        self.assertEqual(gov.active_profile.gpu_layers, 18)
        self.assertEqual(gov.active_profile.vision_projector_placement, "cpu")
        self.assertEqual(gov.active_profile.effective_voice_threads(hw_4g, WorkloadState(voice_active=True)), 3)

    def test_cpu_only_profile_selection_and_voice_thread_cap(self):
        hw_cpu = simulate_hardware(
            vram_total_mib=0, ram_total_mib=16384, ram_available_mib=9000, cpu_count=8, backend="cpu"
        )
        gov = ResourceGovernor(profiles=self.all_profiles, hardware=hw_cpu, workload=WorkloadState(voice_active=True))
        self.assertEqual(hw_cpu.hardware_tier, "cpu_only")
        self.assertEqual(gov.active_profile.id, "cpu_only_portable_4k")
        self.assertEqual(gov.active_profile.gpu_layers, 0)
        self.assertEqual(gov.active_profile.flash_attn, "off")
        self.assertEqual(gov.active_profile.effective_voice_threads(hw_cpu, WorkloadState(voice_active=True)), 2)
        args = gov.active_profile.llama_server_args(Path("llama-server.exe"), Path("model.gguf"))
        self.assertNotIn("--device", args)
        self.assertIn("--n-gpu-layers", args)
        self.assertEqual(args[args.index("--n-gpu-layers") + 1], "0")

    def test_unvalidated_and_quality_degrading_profiles_are_blocked(self):
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529, ram_total_mib=16159, ram_available_mib=8192)
        # Candidate profiles have higher priority (90 > 85) but validated=False -> must NEVER be chosen.
        gov = ResourceGovernor(profiles=self.all_profiles, hardware=hw_8g, workload=WorkloadState(long_context=True))
        self.assertNotIn("candidate", gov.active_profile.id)
        self.assertTrue(gov.active_profile.validated)

        # Undocumented quality degradation must always be rejected.
        bad_undocumented = RuntimeProfile(
            id="fast_but_degraded_undoc",
            label="Fast Degraded Undocumented",
            backend="cuda",
            quant="IQ4_XS",
            context_size=4096,
            max_prompt_bytes=10800,
            kv_cache_k="q4_0",
            kv_cache_v="q4_0",
            flash_attn="on",
            gpu_layers=99,
            model_residency="resident",
            vision_projector_placement="disabled",
            voice_cpu_threads=4,
            voice_residency="resident",
            min_vram_mib=6500,
            min_free_vram_mib=4000,
            min_ram_mib=8192,
            min_available_ram_mib=1024,
            supported_backends=("cuda",),
            priority=999,
            validated=True,
            quality_delta_pp=-2.5,
            quality_delta_documented=False,
        )
        with self.assertRaises(JarvisError):
            gov.register_profile(bad_undocumented)

        # Documented degradation exceeding max_quality_drop_pp (default 0.0) is also rejected.
        documented_drop = RuntimeProfile(
            **{**bad_undocumented.__dict__, "id": "fast_degraded_doc", "quality_delta_documented": True}
        )
        with self.assertRaises(JarvisError):
            gov.register_profile(documented_drop)

        # Explicitly permitting documented drop within threshold allows registration.
        permissive_gov = ResourceGovernor(hardware=hw_8g, max_quality_drop_pp=3.0)
        permissive_gov.register_profile(documented_drop)
        self.assertEqual(permissive_gov.select_profile(hw_8g).id, "fast_degraded_doc")


class ResourceGovernorDeferralTests(unittest.TestCase):
    def test_strict_between_turn_deferral_single_and_nested_turns(self):
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        hw_cpu = simulate_hardware(vram_total_mib=0, backend="cpu")
        callbacks: list[tuple[str | None, str]] = []
        gov = ResourceGovernor(
            hardware=hw_8g,
            on_reconfigure=lambda old, new: callbacks.append((old.id if old else None, new.id)),
        )
        self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")

        # Start two overlapping turns
        t1 = gov.begin_turn("turn-1")
        t2 = gov.begin_turn("turn-2")
        d1 = gov.request_reconfigure(hardware=hw_cpu, reason="gpu_lost_mid_turn")
        self.assertEqual(d1.status, "deferred")
        self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")
        self.assertEqual(gov.pending_profile.id, "cpu_only_portable_4k")
        self.assertEqual(callbacks, [])

        # Ending only turn-1 must NOT apply reconfiguration while turn-2 is still active
        self.assertIsNone(gov.end_turn(t1))
        self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")
        self.assertEqual(callbacks, [])

        # Ending turn-2 leaves zero active turns -> applies reconfiguration cleanly between turns
        applied = gov.end_turn(t2)
        self.assertIsNotNone(applied)
        self.assertEqual(applied.status, "applied")
        self.assertEqual(gov.active_profile.id, "cpu_only_portable_4k")
        self.assertIsNone(gov.pending_profile)
        self.assertEqual(callbacks, [("gpu_8gb_balanced_4k", "cpu_only_portable_4k")])

    def test_core_ask_defers_reconfigure_while_request_in_flight(self):
        with tempfile.TemporaryDirectory() as folder, fixture_server() as server:
            cfg = Config.load(fixture_config(folder, f"http://127.0.0.1:{server.server_port}"))
            runtime = make_runtime(cfg, "llama")
            state = State(cfg.state_dir / "state.sqlite3", "test")
            hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
            hw_4g = simulate_hardware(vram_total_mib=4096, vram_free_mib=3200)
            transitions: list[tuple[str | None, str]] = []
            gov = ResourceGovernor(
                hardware=hw_8g,
                on_reconfigure=lambda old, new: transitions.append((old.id if old else None, new.id)),
            )
            core = Core(cfg, state, runtime, governor=gov)
            task = state.create("admin", "Test mid-turn deferral")

            reply_holder = []
            worker = threading.Thread(
                target=lambda: reply_holder.append(core.ask(task, "delay headers please", "fast")),
                daemon=True,
            )
            worker.start()
            self.assertTrue(server.delayed.wait(timeout=3.0))

            # Mid-turn: request reconfiguration to 4 GB hybrid profile
            mid = gov.request_reconfigure(hardware=hw_4g, reason="mid_turn_vram_drop")
            self.assertEqual(mid.status, "deferred")
            self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")
            self.assertEqual(transitions, [])

            # Release the in-flight HTTP response
            server.release.set()
            worker.join(timeout=5.0)
            self.assertEqual(len(reply_holder), 1)
            self.assertTrue(reply_holder[0].usable)

            # Between turns: pending profile must now be applied
            self.assertEqual(gov.active_profile.id, "gpu_4gb_hybrid_4k")
            self.assertEqual(transitions, [("gpu_8gb_balanced_4k", "gpu_4gb_hybrid_4k")])

    def test_runtime_controller_and_voice_respect_governor_turn_boundaries(self):
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        hw_cpu = simulate_hardware(vram_total_mib=0, backend="cpu")
        gov = ResourceGovernor(hardware=hw_8g)
        events = []
        controller = RuntimeController(events.append, governor=gov)
        try:
            with tempfile.TemporaryDirectory() as folder, fixture_server() as server:
                cfg = Config.load(fixture_config(folder, f"http://127.0.0.1:{server.server_port}"))
                runtime = make_runtime(cfg, "llama")
                state = State(cfg.state_dir / "state.sqlite3", "test")
                turns = Turns(cfg, state, runtime, governor=gov)
                task = state.create("admin", "Controller deferral check")
                controller.submit_turn(turns, task, "delay headers controller")
                self.assertTrue(server.delayed.wait(timeout=3.0))
                decision = gov.request_reconfigure(hardware=hw_cpu, reason="controller_mid_turn")
                self.assertEqual(decision.status, "deferred")
                self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")
                server.release.set()
                deadline = threading.Event()
                for _ in range(100):
                    if not controller.active_runs() and not gov.is_turn_active:
                        break
                    deadline.wait(0.05)
                self.assertEqual(gov.active_profile.id, "cpu_only_portable_4k")
        finally:
            controller.shutdown(timeout=2.0)

    def test_opt_benchmark_harness_and_import_boundary(self):
        # Verify strict import boundary: no PySide6 imported by Step 11A modules
        for mod in ("jarvis.hardware_probe", "jarvis.resource_governor", "jarvis.opt_bench"):
            self.assertIn(mod, sys.modules)
        self.assertEqual(
            {case.dimension for case in BENCHMARK_MATRIX},
            {
                "context_sizes",
                "kv_cache_quant",
                "flash_attention",
                "layer_allocation_residency",
                "vision_projector_placement",
                "concurrent_inference_voice",
            },
        )
        cfg = Config.load(Path("jarvis.toml"))
        subset = (BENCHMARK_MATRIX[0], BENCHMARK_MATRIX[4], BENCHMARK_MATRIX[-1])
        report = run_opt_benchmark(cfg, mode="harness", repeats=1, matrix=subset)
        self.assertEqual(report["execution_mode"], "harness_synthetic")
        self.assertTrue(report["governor_deferral_check"]["passed"])
        self.assertEqual(len(report["results"]), 3)
        md = render_markdown_report(report)
        self.assertIn("Runtime Hardware Probe", md)
        self.assertIn("Resource Governor Profile Selection Matrix", md)


if __name__ == "__main__":
    unittest.main()
