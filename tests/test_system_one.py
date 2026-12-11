"""Unit and integration tests for the optional CPU-only System One classifier."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
import zipfile

from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication

from jarvis.config import Config, Endpoint, Mode
from jarvis.core import Core
from jarvis.diagnostics import export_diagnostic_bundle
from jarvis.hardware_probe import HardwareProfile
from jarvis.knowledge import Knowledge
from jarvis.memory import Memory
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.resource_governor import ResourceGovernor
from jarvis.routing import classify_request, narrow_candidate_tools
from jarvis.runtime import Result
from jarvis.runtime_events import GateAuditEvent, PermissionRequestedEvent
from jarvis.state import State
from jarvis.system_one import (
    DeterministicStubDriver,
    LlamaCppCpuDriver,
    SystemOneClassifier,
    SystemOneConfig,
    SystemOneGateFlags,
    SystemOneThresholds,
    TypedQuery,
    discover_local_classifier_model,
    filter_retrieved_evidence,
    score_action_risk,
    screen_private_query,
    softmax_logprobs,
)
from jarvis.tool_flow import ToolFlow
from jarvis.tool_schema import ToolError
from jarvis.turns import Turns
from jarvis.web_route import route_web


JARVIS_DIR = Path(__file__).resolve().parent.parent / "jarvis"


def _make_config(folder: Path, *, system_one: dict | None = None) -> Config:
    return Config(
        state_dir=folder / "state",
        fixtures_dir=folder / "fixtures",
        backend="llama",
        project="sys1-test",
        context=4096,
        timeout_seconds=10.0,
        max_history_pairs=4,
        max_prompt_bytes=12000,
        endpoints={"llama": Endpoint("http://127.0.0.1:8080", "jarvis")},
        modes={
            "fast": Mode(256, 0.2, 0.9, 20, None),
            "thinking": Mode(512, 0.7, 0.95, 20, None),
        },
        hardware={},
        tools={
            "source_root": str(folder / "sources"),
            "draft_root": str(folder / "drafts"),
            "roles": {"admin": ["file_read", "draft_create", "clipboard_read", "clipboard_write", "mcp_read"]},
        },
        config_dir=folder,
        search={"provider": "fixture", "automatic": True},
        system_one=system_one or {},
    )


def _make_stub_classifier(
    *,
    enabled: bool = True,
    state: State | None = None,
    overrides: dict | None = None,
    gates: SystemOneGateFlags | None = None,
    thresholds: SystemOneThresholds | None = None,
    idle_unload_seconds: float = 120.0,
) -> tuple[SystemOneClassifier, DeterministicStubDriver]:
    driver = DeterministicStubDriver(overrides=overrides, cpu_threads=2)
    cfg = SystemOneConfig(
        enabled=enabled,
        cpu_threads=2,
        idle_unload_seconds=idle_unload_seconds,
        gates=gates or SystemOneGateFlags(),
        thresholds=thresholds or SystemOneThresholds(),
    )
    return SystemOneClassifier(cfg, driver=driver, state=state), driver


class _DummyRuntime:
    def generate(self, messages, mode_name, mode, on_text=None, **kwargs):
        if on_text:
            on_text("ok")
        return Result(text="ok", finish_reason="stop")


class SystemOneCoreTests(unittest.TestCase):
    def test_zero_qt_imports_in_system_one(self) -> None:
        source = (JARVIS_DIR / "system_one.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith(("PySide6", "PyQt")), alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertFalse(node.module.startswith(("PySide6", "PyQt")), node.module)

    def test_primitives_and_batch_prefix_cache(self) -> None:
        clf, driver = _make_stub_classifier()
        self.assertFalse(clf.loaded)  # Lazy-loaded on first call

        noul = clf.evaluate_noul(
            "Outbound search query: alice@acme.com secret password",
            "Does this contain PII or credentials?",
        )
        self.assertTrue(clf.loaded)
        self.assertFalse(noul.fallback)
        self.assertTrue(noul.verdict)
        self.assertGreater(noul.yes_prob, 0.8)
        self.assertAlmostEqual(noul.yes_prob + noul.no_prob, 1.0, places=4)

        choice = clf.evaluate_choice(
            "Tool: file_read\nArguments: {\"path\": \"notes.md\"}",
            "Classify operational risk.",
            ("low", "medium", "high"),
        )
        self.assertFalse(choice.fallback)
        self.assertEqual(choice.choice, "low")
        self.assertAlmostEqual(sum(choice.scores.values()), 1.0, places=4)

        score = clf.evaluate_score(
            "User question: What is the refund policy?\nChunk: Our refund policy allows returns within 30 days.",
            "Rate relevance.",
            scale=(1, 5),
        )
        self.assertFalse(score.fallback)
        self.assertGreaterEqual(score.expected_score, 3.0)
        self.assertEqual(score.scale, (1, 5))

        # Batch evaluates multiple queries against shared context prefix with cache hits.
        before_hits = driver.prefix_cache_hits
        batch = clf.evaluate_batch(
            "Tool: workspace_read\nArguments: {\"path\": \"a.py\"}\nUser request: Read a.py",
            [
                TypedQuery(kind="choice", question="Classify risk", options=("low", "medium", "high"), tag="r"),
                TypedQuery(kind="noul", question="Do tool arguments match the user's explicit request?", tag="a"),
            ],
        )
        self.assertEqual(len(batch), 2)
        self.assertGreater(driver.prefix_cache_hits, before_hits)

    def test_cpu_only_and_thread_cap(self) -> None:
        cfg = SystemOneConfig.from_config(_make_config(Path("."), system_one={"cpu_threads": 16, "enabled": True}))
        self.assertEqual(cfg.cpu_threads, 4)
        driver = LlamaCppCpuDriver(Path("nonexistent.gguf"), cpu_threads=12)
        info = driver.device_info()
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["n_gpu_layers"], 0)
        self.assertEqual(info["vram_mb"], 0)
        self.assertEqual(info["cpu_threads"], 4)

    def test_missing_model_graceful_degradation_and_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root, system_one={"enabled": True, "models_dir": str(root / "empty_models")})
            state = State(cfg.state_dir / "jarvis.db", cfg.project)
            clf = SystemOneClassifier.from_app_config(cfg, state=state)
            self.assertFalse(clf.available)
            self.assertFalse(clf.active)
            self.assertEqual(clf.status()["status"], "unavailable")

            res = clf.evaluate_noul("ctx", "question")
            self.assertTrue(res.fallback)
            self.assertEqual(res.reason, "system_one_unavailable")

            bundle_path = root / "diag.zip"
            export_diagnostic_bundle(bundle_path, config=cfg, state=state, system_one=clf)
            with zipfile.ZipFile(bundle_path) as zf:
                manifest = json.loads(zf.read("manifest.json"))
                sys1_json = json.loads(zf.read("system_one.json"))
                self.assertEqual(manifest["system_one"], "unavailable")
                self.assertEqual(sys1_json["status"], "unavailable")
                self.assertEqual(sys1_json["n_gpu_layers"], 0)

    def test_idle_and_memory_pressure_unload_via_governor(self) -> None:
        clf, _ = _make_stub_classifier(idle_unload_seconds=5.0)
        clf.evaluate_noul("hello", "is private?")
        self.assertTrue(clf.loaded)

        gov = ResourceGovernor()
        gov.register_system_one(clf)
        self.assertEqual(gov.status()["system_one"]["status"], "loaded")

        # Idle unload after timeout
        unloaded = gov.check_auxiliary_idle_unload(now=time.monotonic() + 10.0)
        self.assertEqual(unloaded, ["system_one"])
        self.assertFalse(clf.loaded)

        # Reload then unload under RAM OOM pressure
        clf.evaluate_noul("hello", "is private?")
        self.assertTrue(clf.loaded)
        gov.apply_failure_fallback("ram_oom", reason="test_pressure")
        self.assertFalse(clf.loaded)

    def test_local_model_discovery_no_downloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()
            self.assertIsNone(discover_local_classifier_model(models))
            gguf = models / "qwen2.5-0.5b-classifier.gguf"
            gguf.write_bytes(b"GGUF")
            found = discover_local_classifier_model(models)
            self.assertEqual(found, gguf.resolve())


class SystemOneSafetyGateTests(unittest.TestCase):
    def test_privacy_gate_fail_closed_and_redacted_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root)
            state = State(cfg.state_dir / "jarvis.db", cfg.project)
            clf, _ = _make_stub_classifier(state=state)

            # 1. Clearly private query -> blocked
            secret_query = "Search for client invoice alice.smith@acme.com"
            r = route_web(secret_query, online=True, system_one=clf)
            self.assertEqual(r.reason, "private_query")
            self.assertEqual(r.queries, ())

            # 2. Uncertain band -> fail-closed (blocked)
            uncertain_clf, _ = _make_stub_classifier(
                state=state,
                overrides={"ambiguous client": {"yes": -0.7, "no": -0.7}},  # 0.50 in [0.35, 0.65)
            )
            screen = screen_private_query("ambiguous client reference", uncertain_clf)
            self.assertTrue(screen.blocked)
            self.assertTrue(screen.uncertain_band)

            # 3. Safe public query -> allowed
            safe_r = route_web("Python 3.11 release notes", online=True, system_one=clf)
            self.assertEqual(safe_r.queries, ("Python 3.11 release notes",))

            # 4. Offline mode -> never invokes search
            off_r = route_web("Search Python 3.11 release notes", online=False, system_one=clf)
            self.assertEqual(off_r.reason, "offline")
            self.assertEqual(off_r.queries, ())

            # 5. Audit log exists and redacts sensitive text
            audits = state.system_one_audits()
            self.assertGreaterEqual(len(audits), 2)
            for row in audits:
                self.assertIn("<REDACTED_CONTENT:", row["context_redacted"])
                self.assertNotIn("alice.smith@acme.com", row["context_redacted"])
                self.assertNotIn("alice.smith@acme.com", row["detail"])

    def test_tool_flow_lookup_web_privacy_gate_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root)
            state = State(cfg.state_dir / "jarvis.db", cfg.project)
            clf, _ = _make_stub_classifier(
                state=state,
                overrides={"internal project codename": {"yes": 2.0, "no": -2.0}},
            )
            flow = ToolFlow(cfg, state, _DummyRuntime(), system_one=clf)
            with self.assertRaises(ToolError) as ctx:
                flow.lookup_web(json.dumps({"queries": ["internal project codename roadmap"]}))
            self.assertEqual(ctx.exception.code, "private_query")

    def test_risk_scoring_and_qt_adapter_events(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication(["jarvis-test"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root)
            (root / "sources").mkdir(parents=True)
            (root / "sources" / "notes.md").write_text("hello", encoding="utf-8")
            state = State(cfg.state_dir / "jarvis.db", cfg.project)
            task_id = state.create("admin", "Test risk scoring")
            clf, _ = _make_stub_classifier(state=state)

            adapter = QtRuntimeAdapter(app=app, state=state, system_one=clf, auto_connect_quit=False)
            gate_events: list[GateAuditEvent] = []
            perm_events: list[PermissionRequestedEvent] = []
            adapter.gate_audit.connect(gate_events.append)

            def on_perm(ev: PermissionRequestedEvent) -> None:
                perm_events.append(ev)
                adapter.deny_permission(ev.request_id, "blocked_by_test")

            adapter.permission_requested.connect(on_perm)

            flow = ToolFlow(cfg, state, _DummyRuntime(), system_one=clf)
            # Even with require_permission=False, high-risk/misaligned action MUST require confirmation!
            handle = adapter.submit_tool_action(
                flow,
                task_id,
                "clipboard_write",
                json.dumps({"text": "powershell delete password"}),
                require_permission=False,
                summary="Read notes.md",
            )

            deadline = time.monotonic() + 5.0
            while handle.run_id in {r.run_id for r in adapter.active_runs()} and time.monotonic() < deadline:
                app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
                time.sleep(0.01)
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 20)
            adapter.shutdown(timeout=2.0)

            self.assertGreaterEqual(len(gate_events), 1)
            self.assertEqual(gate_events[0].gate, "risk_scoring")
            self.assertEqual(len(perm_events), 1)
            self.assertEqual(perm_events[0].risk_level, "high")
            self.assertTrue(perm_events[0].requires_confirmation)
            self.assertGreater(len(perm_events[0].gate_notes), 0)


class SystemOneRoutingAndContextTests(unittest.TestCase):
    def test_routing_fast_path_skips_system_one_and_breaks_low_confidence_ties(self) -> None:
        clf, driver = _make_stub_classifier()

        # High-confidence deterministic route -> 0 System One calls
        d1 = classify_request("hello", system_one=clf)
        self.assertEqual(d1.category, "quick_conversational")
        self.assertFalse(d1.system_one_used)
        self.assertEqual(driver.call_count, 0)

        # Low-confidence borderline turn -> System One tie-breaker runs
        d2 = classify_request(
            "Could you help me figure out our onboarding compliance procedure for new contractors?",
            knowledge_available=True,
            system_one=clf,
        )
        self.assertTrue(d2.system_one_used)
        self.assertEqual(d2.category, "knowledge_grounded_qa")
        self.assertGreater(driver.call_count, 0)

    def test_tool_narrowing_caps_at_2_to_4_tools(self) -> None:
        clf, _ = _make_stub_classifier()
        all_tools = ("file_read", "draft_create", "clipboard_read", "clipboard_write", "mcp_read", "workspace_read")
        narrowed = narrow_candidate_tools("Read the markdown file notes.md", all_tools, system_one=clf)
        self.assertGreaterEqual(len(narrowed), 2)
        self.assertLessEqual(len(narrowed), 4)

    def test_opt_in_retrieval_filter_and_memory_conflict_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root)
            state = State(cfg.state_dir / "jarvis.db", cfg.project)
            # Default gates: retrieval_verification=False, memory_conflict_check=False -> no-op
            clf_default, _ = _make_stub_classifier(state=state)
            evidence = {
                "D1": {"path": "a.md", "section": "Refunds", "text": "Refund policy allows 30-day returns."},
                "D2": {"path": "b.md", "section": "Cafeteria", "text": "Lunch menu has tacos on Tuesday."},
            }
            kept_default = filter_retrieved_evidence("What is the refund policy?", evidence, clf_default)
            self.assertEqual(set(kept_default.keys()), {"D1", "D2"})

            # Opt-in enabled -> drops irrelevant chunk D2
            clf_optin, _ = _make_stub_classifier(
                state=state,
                gates=SystemOneGateFlags(retrieval_verification=True, memory_conflict_check=True),
            )
            kept_filtered = filter_retrieved_evidence("What is the refund policy?", evidence, clf_optin)
            self.assertIn("D1", kept_filtered)
            self.assertNotIn("D2", kept_filtered)

            # Memory conflict check flags the contradiction on a pending suggestion for user review
            mem = Memory(state)
            mem.edit("product.price", "The monthly plan costs 29 dollars.", "pricing.spec")
            proposal = mem.propose_fact(
                "product.price",
                "The monthly plan costs 99 dollars.",
                "pricing.update",
                system_one=clf_optin,
            )
            self.assertEqual(proposal["status"], "pending")
            self.assertEqual(proposal["replaces_value"], "The monthly plan costs 29 dollars.")
            self.assertTrue(proposal["conflict"]["has_conflict"])
            self.assertIn("product.price", proposal["conflict"]["conflicting_keys"])

    def test_web_search_direct_privacy_gate_blocks_before_provider(self) -> None:
        from jarvis.web_search import WebSearch

        class _ExplodingProvider:
            def search(self, *args, **kwargs):
                raise AssertionError("Provider should never be called for blocked private query")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root)
            state = State(cfg.state_dir / "jarvis.db", cfg.project)
            clf, _ = _make_stub_classifier(state=state)
            ws = WebSearch(cfg, provider=_ExplodingProvider(), system_one=clf)
            with self.assertRaises(ToolError) as ctx:
                ws.lookup(["Search for alice@acme.com secret password"])
            self.assertEqual(ctx.exception.code, "private_query")

    def test_permission_card_and_shell_context_wiring(self) -> None:
        from jarvis.ui.shell import ShellContext
        from jarvis.ui.turn_elements import PermissionCard

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        _ = QApplication.instance() or QApplication(["jarvis-test"])

        ev = PermissionRequestedEvent(
            run_id="run-1",
            turn_id="turn-1",
            request_id="req-1",
            tool="workspace_apply",
            summary="Apply edit",
            details="diff",
            risk_level="high",
            risk_confidence=0.91,
            gate_notes=("High-risk action detected (p_high=0.82).",),
            requires_confirmation=True,
        )
        card = PermissionCard.from_event(ev)
        self.assertEqual(card.risk_level, "high")
        self.assertAlmostEqual(card.confidence or 0.0, 0.91, places=4)
        self.assertEqual(card.gate_notes, ("High-risk action detected (p_high=0.82).",))
        self.assertTrue(card.requires_confirmation)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root, system_one={"enabled": True, "models_dir": str(root / "empty_models")})
            ctx = ShellContext.create(cfg, runtime=_DummyRuntime(), auto_connect_quit=False)
            try:
                self.assertIsNotNone(ctx.system_one)
                self.assertIs(ctx.governor.system_one, ctx.system_one)
                self.assertIs(ctx.core.system_one, ctx.system_one)
                self.assertIs(ctx.turns.system_one, ctx.system_one)
                self.assertIs(ctx.adapter.controller.system_one, ctx.system_one)
                self.assertEqual(ctx.system_one.status()["status"], "unavailable")
            finally:
                ctx.adapter.shutdown(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
