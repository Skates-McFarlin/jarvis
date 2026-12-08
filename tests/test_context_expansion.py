"""Phase 1 unit tests: Dynamic 12K/16K context expansion, KV quantization, prefix caching, and Qt telemetry."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from PySide6.QtWidgets import QApplication

from jarvis.config import Config, Endpoint, Mode, ROLES
from jarvis.context_budget import (
    ContextBudgetAllocator,
    build_cached_system_prefix,
    dynamic_max_prompt_bytes,
    normalize_durable_memory,
    strip_volatile_prefix_strings,
)
from jarvis.core import Core
from jarvis.hardware_probe import simulate_hardware, verify_loaded_vram
from jarvis.knowledge import Knowledge
from jarvis.memory import Memory
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.resource_governor import (
    DEFAULT_VALIDATED_PROFILES,
    ResourceGovernor,
    RuntimeProfile,
    WorkloadState,
)
from jarvis.runtime import Result
from jarvis.runtime_events import ContextBudgetEvent
from jarvis.state import State


def _get_qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication(["jarvis-phase1-test"])
    assert isinstance(app, QApplication)
    return app


def _make_config(root: Path, *, context: int = 16384, max_prompt_bytes: int = 43418) -> Config:
    return Config(
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        backend="llama",
        project="phase1",
        context=context,
        timeout_seconds=30.0,
        max_history_pairs=8,
        max_prompt_bytes=max_prompt_bytes,
        endpoints={
            "llama": Endpoint("http://127.0.0.1:8080", "jarvis"),
            "ollama": Endpoint("http://127.0.0.1:11434", "qwen3.5:9b"),
        },
        modes={
            "fast": Mode(512, 0.7, 0.8, 20, None),
            "thinking": Mode(1024, 1.0, 0.95, 20, None),
        },
        hardware={},
        tools={"source_root": str(root / "sources"), "draft_root": str(root / "drafts")},
        config_dir=root,
        knowledge_root=root / "knowledge",
        search={"provider": "brave", "automatic": True},
        vision={"timeout_seconds": 30, "ocr_seconds": 5, "overview_edge": 1280},
    )


class ContextExpansionProfileTests(unittest.TestCase):
    def test_tiered_8gb_profiles_and_cli_flags(self) -> None:
        by_id = {p.id: p for p in DEFAULT_VALIDATED_PROFILES}
        self.assertIn("gpu_8gb_balanced_4k", by_id)
        self.assertIn("gpu_8gb_extended_12k", by_id)
        self.assertIn("gpu_8gb_deep_16k", by_id)

        p4k = by_id["gpu_8gb_balanced_4k"]
        p12k = by_id["gpu_8gb_extended_12k"]
        p16k = by_id["gpu_8gb_deep_16k"]

        self.assertEqual(p4k.context_size, 4096)
        self.assertEqual((p4k.kv_cache_k, p4k.kv_cache_v, p4k.flash_attn), ("f16", "f16", "auto"))

        for prof, expected_ctx in ((p12k, 12288), (p16k, 16384)):
            self.assertEqual(prof.context_size, expected_ctx)
            self.assertEqual(prof.kv_cache_k, "q8_0")
            self.assertEqual(prof.kv_cache_v, "q8_0")
            self.assertEqual(prof.effective_flash_attn, "on")
            self.assertTrue(prof.validated)
            self.assertTrue(prof.supports_long_context)

            args = prof.llama_server_args(Path("llama-server.exe"), Path("qwen35.gguf"))
            self.assertEqual(args[args.index("--ctx-size") + 1], str(expected_ctx))
            self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
            self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
            self.assertEqual(args[args.index("--flash-attn") + 1], "on")
            self.assertEqual(args[args.index("--parallel") + 1], "1")

            ollama_env = prof.ollama_env()
            self.assertEqual(ollama_env["OLLAMA_FLASH_ATTENTION"], "1")
            self.assertEqual(ollama_env["OLLAMA_KV_CACHE_TYPE"], "q8_0")

        self.assertEqual(p4k.ollama_env(), {})

    def test_quantized_v_cache_always_enforces_flash_attn_on(self) -> None:
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6500)
        gov = ResourceGovernor(hardware=hw_8g)
        gov.apply_advanced_overrides(
            context_size=12288,
            kv_cache_k="q8_0",
            kv_cache_v="q8_0",
            flash_attn="off",  # Must be automatically promoted to "on"
        )
        self.assertEqual(gov.active_profile.flash_attn, "on")
        args = gov.active_profile.llama_server_args(Path("llama-server.exe"), Path("model.gguf"))
        self.assertEqual(args[args.index("--flash-attn") + 1], "on")

    def test_long_context_selection_and_oom_health_rollback_to_4k(self) -> None:
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        gov = ResourceGovernor(hardware=hw_8g, workload=WorkloadState(long_context=True))
        self.assertEqual(gov.active_profile.id, "gpu_8gb_deep_16k")

        # OOM on 16K must automatically roll back to proven 4K profile
        decision, fallback = gov.apply_failure_fallback("vram_oom", reason="CUDA out of memory at 16K")
        self.assertIsNotNone(decision)
        self.assertIsNotNone(fallback)
        self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")
        self.assertEqual(gov.active_profile.context_size, 4096)

        # Health-check failure on 12K also rolls back cleanly to 4K
        gov.select_preset("gpu_8gb_extended_12k")
        self.assertEqual(gov.active_profile.id, "gpu_8gb_extended_12k")
        decision2, fallback2 = gov.apply_failure_fallback("health_check_failed", reason="server health timeout")
        self.assertIsNotNone(decision2)
        self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")

    def test_verify_loaded_vram_detects_silent_f16_and_rolls_back(self) -> None:
        hw_8g_ok = simulate_hardware(vram_total_mib=8188, vram_free_mib=1500)
        gov = ResourceGovernor(hardware=simulate_hardware(vram_total_mib=8188, vram_free_mib=6500))
        gov.select_preset("gpu_8gb_deep_16k")

        ok_res, ok_dec = gov.verify_loaded_vram(hardware=hw_8g_ok, server_log="flash_attn = on, cache_type_v = q8_0")
        self.assertTrue(ok_res.ok)
        self.assertFalse(ok_res.silent_f16_fallback_suspected)
        self.assertIsNone(ok_dec)
        self.assertEqual(gov.active_profile.id, "gpu_8gb_deep_16k")

        # Simulate silent f16 fallback pushing VRAM over ceiling
        hw_8g_full = simulate_hardware(vram_total_mib=8188, vram_free_mib=120)
        fail_res, fail_dec = gov.verify_loaded_vram(
            hardware=hw_8g_full,
            server_log="warning: cache_type_v = f16 fallback",
            auto_rollback=True,
        )
        self.assertFalse(fail_res.ok)
        self.assertTrue(fail_res.silent_f16_fallback_suspected)
        self.assertIsNotNone(fail_dec)
        self.assertEqual(gov.active_profile.id, "gpu_8gb_balanced_4k")


class PrefixCachingAndDynamicBudgetTests(unittest.TestCase):
    def test_deterministic_prefix_order_and_volatile_stripping(self) -> None:
        instructions_a = "You are Jarvis. timestamp=2026-12-06T15:35:05Z turn_id=abc123 Turn #1"
        instructions_b = "You are Jarvis. timestamp=2026-12-07T09:00:00Z turn_id=xyz999 Turn #99"
        role_preset = ROLES["spec_prep"]
        memory_a = [
            {"key": "z_tone", "value": "Concise", "updated_at": "2026-12-06T10:00:00Z", "turn_id": "t1"},
            {"key": "a_budget", "value": "$5000", "updated_at": "2026-12-06T11:00:00Z", "run_id": "r1"},
        ]
        memory_b = [
            {"key": "a_budget", "value": "$5000", "updated_at": "2026-12-07T12:00:00Z", "run_id": "r9"},
            {"key": "z_tone", "value": "Concise", "updated_at": "2026-12-07T13:00:00Z", "turn_id": "t9"},
        ]

        prefix_a = build_cached_system_prefix(instructions_a, role_preset, durable_memory=memory_a)
        prefix_b = build_cached_system_prefix(instructions_b, role_preset, durable_memory=memory_b)

        # Must be byte-for-byte identical across turns for KV prefix cache reuse
        self.assertEqual(prefix_a, prefix_b)
        self.assertNotIn("2026-12-06", prefix_a)
        self.assertNotIn("turn_id", prefix_a)
        self.assertNotIn("Turn #1", prefix_a)

        # Verify strict immutability order: (1) static instructions < (2) role preset < (3) durable memory
        idx_inst = prefix_a.index("You are Jarvis.")
        idx_role = prefix_a.index(role_preset[:24])
        idx_mem = prefix_a.index("Stable durable memory")
        self.assertLess(idx_inst, idx_role)
        self.assertLess(idx_role, idx_mem)

    def test_core_request_context_keeps_system_prefix_immutable_across_turns(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "state").mkdir(parents=True)
            cfg = _make_config(root, context=16384, max_prompt_bytes=dynamic_max_prompt_bytes(16384, 1024))
            state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
            task_id = state.create("marketing", "Launch campaign")

            class DummyRuntime:
                context = 16384

            core = Core(cfg, state, DummyRuntime())
            _, _, msgs_1 = core.request_context(task_id, "First dynamic question")
            _, _, msgs_2 = core.request_context(task_id, "Second completely different question")
            self.assertEqual(msgs_1[0]["role"], "system")
            self.assertEqual(msgs_1[0]["content"], msgs_2[0]["content"])
            self.assertIn(ROLES["marketing"][:20], msgs_1[0]["content"])

    def test_evidence_tools_and_attachments_stay_whole_when_they_fit(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            (root / "state").mkdir(parents=True)
            (root / "docs").mkdir()
            passage = "The zebrawood supplier ships on Mondays. Orders close on Friday. Invoices follow a week later."
            (root / "docs" / "supplier.md").write_text(passage, encoding="utf-8")
            cfg = _make_config(root, context=16384, max_prompt_bytes=dynamic_max_prompt_bytes(16384, 1024))
            state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
            Knowledge(state, enable_vectors=False).sync(root / "docs", add=True)
            core = Core(cfg, state, None)
            _, _, messages = core.request_context(
                state.create("marketing", "Plan orders"), "When do they ship?", evidence_query="zebrawood supplier",
                tool_outputs=[{"tool": "file_read", "target": "a.txt", "source": "Tool result stays whole. " * 4}],
                attachments=[{"path": "b.txt", "content": "Attachment stays whole. " * 4}],
            )
            self.assertIn(passage, str(messages))
            self.assertNotIn("[truncated]", str(messages))
            self.assertEqual(core.last_budget_plan.truncated, ())

    def test_dynamic_16k_budget_and_30_percent_knowledge_cap(self) -> None:
        by_id = {p.id: p for p in DEFAULT_VALIDATED_PROFILES}
        p16k = by_id["gpu_8gb_deep_16k"]
        alloc = ContextBudgetAllocator.from_profile(p16k, reserved_output_tokens=1024, budget_profile="knowledge")

        self.assertEqual(alloc.context_limit, 16384)
        self.assertGreater(alloc.available_input_tokens, 14000)
        self.assertGreater(alloc.max_prompt_bytes, 40000)

        # Even if knowledge demands 12,000 tokens, strict 30% cap prevents flooding Qwen 3.5 9B
        buckets = alloc.allocate(
            {"system": 400, "history": 0, "knowledge": 12000, "tool_outputs": 0, "attachments": 0},
            reserved_user_tokens=100,
        )
        max_allowed_knowledge = int(alloc.available_input_tokens * 0.30)
        self.assertLessEqual(buckets["knowledge"], max_allowed_knowledge)
        self.assertGreater(buckets["knowledge"], 3000)


class QtContextBudgetTelemetryTests(unittest.TestCase):
    def test_qt_adapter_emits_context_limit_and_kv_cache_type(self) -> None:
        app = _get_qapp()
        hw_8g = simulate_hardware(vram_total_mib=8188, vram_free_mib=6529)
        gov = ResourceGovernor(hardware=hw_8g, workload=WorkloadState(long_context=True))
        self.assertEqual(gov.active_profile.id, "gpu_8gb_deep_16k")

        adapter = QtRuntimeAdapter(app=app, governor=gov, auto_connect_quit=False)
        received: list[ContextBudgetEvent] = []
        adapter.context_budget_updated.connect(received.append)
        try:
            adapter.emit_context_budget(used_tokens=3200)
            adapter.controller.dispatcher.flush(timeout=2.0)
            for _ in range(20):
                app.processEvents()
                if received:
                    break
            self.assertEqual(len(received), 1)
            evt = received[0]
            self.assertEqual(evt.context_limit_tokens, 16384)
            self.assertEqual(evt.kv_cache_type, "q8_0")
            self.assertEqual(evt.flash_attn, "on")
            self.assertEqual(evt.used_tokens, 3200)
        finally:
            adapter.shutdown(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
