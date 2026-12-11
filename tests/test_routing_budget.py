"""Step 10A unit and integration tests: adaptive routing, deterministic context budgeting, and composer mode override."""

from __future__ import annotations

from dataclasses import replace
import json
import os
import tempfile
import unittest
from pathlib import Path

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from jarvis.config import Config, Endpoint, Mode
from jarvis.context_budget import (
    MESSAGE_FRAMING_TOKENS,
    BUCKET_NAMES,
    ContextBudgetAllocator,
    VISION_IMAGE_TOKENS,
    estimate_messages_tokens,
    _hard_trim_to_tokens,
    estimate_tokens,
    fit_attachments,
    fit_history,
    fit_knowledge_evidence,
    fit_ocr_lines,
    fit_record_state,
    fit_tool_output,
)
from jarvis.core import Core
from jarvis.knowledge import Knowledge
from jarvis.memory import Memory
from jarvis.routing import CATEGORY_LABELS, INTERACTION_MODES, classify_request, mailbox_tool
from jarvis.runtime import Result
from jarvis.screen_capture import Rect
from jarvis.screen_review import VisionModel
from jarvis.state import State
from jarvis.tool_flow import Receipt, ToolFlow
from jarvis.tool_schema import ToolError
from jarvis.turns import Turns
from jarvis.ui.shell import JarvisShellWindow, ShellContext
from jarvis.ui.theme import ThemeManager
from jarvis.ui.tokens import ThemeMode


def _get_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication(["jarvis-test"])
    assert isinstance(app, QApplication)
    return app


def _make_config(root: Path, *, context: int = 4096, max_prompt_bytes: int = 10800) -> Config:
    return Config(
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        backend="llama",
        project="step10a",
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


class RecordingRuntime:
    """Stub runtime recording every inference call to verify zero extra routing passes."""

    def __init__(self, reply_text: str = "Recorded reply.") -> None:
        self.reply_text = reply_text
        self.calls: list[dict] = []

    def generate(self, messages, mode, mode_cfg, on_text=None, cancel_after_first=False, **kwargs):
        self.calls.append({
            "messages": messages,
            "mode": mode,
            "mode_cfg": mode_cfg,
            "kwargs": kwargs,
        })
        if on_text is not None:
            on_text(self.reply_text)
        return Result(text=self.reply_text, finish_reason="stop", first_token_ms=5.0, elapsed_ms=10.0)


class AdaptiveRoutingPolicyTests(unittest.TestCase):
    """Verify deterministic classification across all 7 categories and mode override precedence."""

    def test_drafts_paths_and_csv_names_route_to_draft_read(self) -> None:
        from jarvis.routing import lexical_route
        from jarvis.tool_schema import TOOLS

        absolute = r"C:\Users\Some One\Project\.jarvis\drafts\list.csv"
        routed = {
            absolute: absolute,
            "Read " + absolute: absolute,
            f'Open "{absolute}" please': absolute,
            "open drafts/notes.md": "drafts/notes.md",
            "Show list.csv": "list.csv",
            "What's in report.csv?": "report.csv",
        }
        for text, target in routed.items():
            with self.subTest(text=text):
                route = lexical_route(text, set(TOOLS))
                self.assertEqual((route.names, route.target, route.decision), (("draft_read",), target, "propose"))
        self.assertEqual(lexical_route("Read pilot-notes.md", set(TOOLS)).names, ("file_read",))
        for text in ("Write a summary of list.csv", "How do I open drafts/notes.md?"):
            with self.subTest(text=text):
                self.assertNotIn("draft_read", lexical_route(text, set(TOOLS)).names)
        self.assertEqual(lexical_route("Show list.csv", {"file_read"}).decision, "denied")

    def test_file_questions_and_named_tools_reach_the_tool(self) -> None:
        from jarvis.routing import lexical_route
        from jarvis.tool_schema import TOOLS

        routed = {
            "Use the file_read tool on pilot-notes.md": ("file_read", "pilot-notes.md"),
            "Use draft_read on summary.md": ("draft_read", "summary.md"),
            "What does pilot-notes.md say about the budget?": ("file_read", "pilot-notes.md"),
            'What does the file "room notes.txt" mention about chairs?': ("file_read", "room notes.txt"),
            "Read the drafts folder file summary.md": ("draft_read", "summary.md"),
            "Open summary.md from the drafts folder": ("draft_read", "summary.md"),
        }
        for text, (tool, target) in routed.items():
            with self.subTest(text=text):
                route = lexical_route(text, set(TOOLS))
                self.assertEqual((route.names[:1], route.target, route.decision), ((tool,), target, "propose"))
        for text in ("Thanks. How would you check a file for typos?", "OK, how do I open drafts/notes.md?",
                     "What does Jarvis do with notes.md?", "What does a .md file contain?",
                     "How does file_read work?", "Don't use file_read on notes.md"):
            with self.subTest(text=text):
                self.assertEqual(lexical_route(text, set(TOOLS)).decision, "text")

    def test_long_prompt_routes_on_a_closing_request_but_not_on_body_text(self) -> None:
        from jarvis.tool_schema import TOOLS

        context = "Some background first.\n\nThe venue moved twice this month and the dates changed.\n\n"
        routed = {
            context + "Check my inbox for the latest email from the venue.": "email_search",
            context + "Search my sent folder and create a marketing exclusion list.": "email_exclusions",
            context + "Read pilot-notes.md and tell me the opening date.": "file_read",
        }
        for prompt, tool in routed.items():
            with self.subTest(prompt=prompt[-40:]):
                decision = classify_request(prompt, allowed_tools=set(TOOLS), online=False)
                self.assertEqual(decision.category, "multi_step_tool_workflow")
                self.assertEqual(decision.tool_route.names[:1], (tool,))
        for prompt in (
            context + "Jarvis can search my inbox and read notes.md.\n\nWhat makes a local assistant useful?",
            context + "How do I search my inbox with Jarvis?",
            "Write a reply to Sam\n\nHi Sam,\n\nCould you check the inbox for the invoice?",
            "Here is the email Sam sent me:\n\nHi,\n\nPlease read agenda.txt before Monday.",
            "Proofread this\n\nThanks for coming.\n\nSearch my inbox for the agenda.",
            context + "Check my inbox for the venue email\nand tell me the date.",
        ):
            with self.subTest(prompt=prompt[-40:]):
                decision = classify_request(prompt, allowed_tools=set(TOOLS), online=False)
                self.assertNotEqual(decision.category, "multi_step_tool_workflow")
                self.assertIsNone(mailbox_tool(prompt))

    def test_all_seven_categories_classified_deterministically(self) -> None:
        cases = [
            (
                "quick_conversational",
                "Hi Jarvis, thanks!",
                {},
                "fast",
            ),
            (
                "complex_reasoning",
                "Compare and contrast event sourcing versus CRUD architecture and evaluate the trade-offs.",
                {},
                "thinking",
            ),
            (
                "current_information_research",
                "What is the latest weather forecast in Toronto today?",
                {},
                "fast",
            ),
            (
                "knowledge_grounded_qa",
                "According to our docs, what is the pilot pricing?",
                {"knowledge_available": True},
                "fast",
            ),
            (
                "screenshot_document_analysis",
                "/screenshot: check alignment on the header",
                {},
                "fast",
            ),
            (
                "workspace_engineering",
                "Refactor jarvis/core.py to fix the budget bug and run unit tests.",
                {},
                "thinking",
            ),
            (
                "multi_step_tool_workflow",
                "First read pilot-notes.md and then draft summary.md with the key takeaways.",
                {},
                "thinking",
            ),
        ]

        seen = set()
        for expected_category, prompt, extra, expected_runtime in cases:
            first = classify_request(prompt, interaction_mode="auto", **extra)
            second = classify_request(prompt, interaction_mode="auto", **extra)
            self.assertEqual(first, second, f"Routing must be deterministic for {expected_category}")
            self.assertEqual(first.category, expected_category)
            self.assertEqual(first.resolved_mode, expected_runtime)
            self.assertFalse(first.override_applied)
            self.assertIn(first.category, CATEGORY_LABELS)
            seen.add(first.category)

        self.assertEqual(seen, set(CATEGORY_LABELS.keys()))

    def test_quick_and_deep_overrides_take_precedence_over_auto(self) -> None:
        complex_prompt = "Analyze the architecture trade-offs step by step and design a migration roadmap."
        quick_prompt = "Hello there!"

        auto_complex = classify_request(complex_prompt, interaction_mode="auto")
        self.assertEqual(auto_complex.category, "complex_reasoning")
        self.assertEqual(auto_complex.resolved_mode, "thinking")
        self.assertFalse(auto_complex.override_applied)

        quick_override = classify_request(complex_prompt, interaction_mode="quick")
        self.assertEqual(quick_override.category, "complex_reasoning")
        self.assertEqual(quick_override.resolved_mode, "fast")
        self.assertTrue(quick_override.override_applied)
        self.assertIn("Quick (override)", quick_override.active_mode_label)

        auto_quick = classify_request(quick_prompt, interaction_mode="auto")
        self.assertEqual(auto_quick.category, "quick_conversational")
        self.assertEqual(auto_quick.resolved_mode, "fast")
        self.assertFalse(auto_quick.override_applied)

        deep_override = classify_request(quick_prompt, interaction_mode="deep")
        self.assertEqual(deep_override.category, "quick_conversational")
        self.assertEqual(deep_override.resolved_mode, "thinking")
        self.assertTrue(deep_override.override_applied)
        self.assertIn("Deep (override)", deep_override.active_mode_label)

    def test_attached_document_routes_to_screenshot_document_analysis(self) -> None:
        decision = classify_request(
            "Summarize this attachment",
            interaction_mode="auto",
            attachments=[{"name": "report.pdf", "text": "Quarterly summary"}],
        )
        self.assertEqual(decision.category, "screenshot_document_analysis")
        self.assertEqual(decision.budget_profile, "screen")


class DeterministicContextBudgetTests(unittest.TestCase):
    """Verify explicit token-budget allocation and overflow truncation/summarization priority."""

    def test_token_estimate_is_not_below_measured_counts(self) -> None:
        # Token counts from llama-tokenize with Ornith 1.0, whose Qwen 3.5 tokenizer splits numbers into digits.
        measured = {
            "Hello world, 12345.\n": 11,
            "| Line 0 | 10,703 | 9,595 | 59,329 | 6,734 | 713,940 |": 44,
            '    "qty": 3651,\n    "price": 15682.546124542248,\n': 36,
        }
        for text, tokens in measured.items():
            with self.subTest(text=text):
                self.assertGreaterEqual(estimate_tokens(text), tokens)
        self.assertEqual(estimate_tokens("1234567890"), 10)

    def test_token_estimate_uses_more_of_the_budget_for_prose(self) -> None:
        prose = "The ferry leaves the north pier every morning and returns before the evening crowds arrive. " * 20
        self.assertLess(estimate_tokens(prose), len(prose.encode("utf-8")) / 3.5)

    def test_hard_trim_keeps_number_heavy_text_within_its_estimate(self) -> None:
        digits = " ".join(str(10**8 + n) for n in range(400))
        trimmed = _hard_trim_to_tokens(digits, 200)
        self.assertTrue(trimmed.endswith("[truncated]"))
        self.assertLessEqual(estimate_tokens(trimmed), 200)

    def test_allocator_respects_qwen_context_limit_and_redistributes_deterministically(self) -> None:
        allocator = ContextBudgetAllocator(
            context_limit=4096,
            reserved_output_tokens=1024,
            max_prompt_bytes=10800,
            profile="knowledge",
        )
        demands = {
            "system": 300,
            "history": 0,
            "knowledge": 2400,
            "tool_outputs": 0,
            "attachments": 0,
        }
        b1 = allocator.allocate(demands, reserved_user_tokens=120)
        b2 = allocator.allocate(demands, reserved_user_tokens=120)
        self.assertEqual(b1, b2)
        self.assertEqual(set(b1.keys()), set(BUCKET_NAMES))
        self.assertLessEqual(sum(b1.values()) + 120, allocator.available_input_tokens)
        self.assertLessEqual(
            allocator.available_input_tokens + allocator.reserved_output_tokens,
            4096,
        )
        # Unused history/tool/attachment tokens should be redistributed to knowledge.
        self.assertGreater(b1["knowledge"], 1500)

    def test_overflow_record_preserves_unresolved_constraints_and_user_preferences(self) -> None:
        record = {
            "goal": "Prepare Q4 launch plan",
            "state": {
                "constraints": ["Must stay under $5000 budget", "Do not email unverified leads"],
                "pending_questions": ["Confirm final launch date"],
                "preferences": ["Always use concise bullet points"],
                "verbose_notes": " ".join(f"filler-note-{i}" for i in range(600)),
            },
            "project_memory": [
                {"kind": "preference", "key": "tone", "value": "Direct and concise", "source": "user_edit"},
                {"kind": "conflict", "status": "unresolved", "key": "pricing", "value": "$12 vs $15", "source": "docs/pricing.md"},
                {"kind": "fact", "key": "history_dump", "value": " ".join(f"old-fact-{i}" for i in range(400)), "source": "archive.md"},
            ],
        }
        fitted, truncated, signals = fit_record_state(record, max_tokens=220)
        self.assertTrue(truncated)
        self.assertIn("unresolved_constraints", signals)
        self.assertIn("user_preferences", signals)
        dumped = json.dumps(fitted, ensure_ascii=False)
        self.assertIn("Must stay under $5000 budget", dumped)
        self.assertIn("Always use concise bullet points", dumped)
        self.assertIn("Direct and concise", dumped)
        self.assertIn("$12 vs $15", dumped)
        self.assertIn("docs/pricing.md", dumped)

    def test_overflow_history_drops_oldest_and_summarizes_constraints_and_preferences(self) -> None:
        history = [
            {
                "user_text": "Remember I prefer short answers and we must never skip verification.",
                "final_text": "Noted. " + ("background chatter " * 120),
            },
            {
                "user_text": "Tell me about topic A. " + ("extra words " * 120),
                "final_text": "Details about topic A. " + ("more words " * 120),
            },
            {
                "user_text": "Most recent question?",
                "final_text": "Most recent answer.",
            },
        ]
        kept, summary, truncated, signals = fit_history(history, max_tokens=160)
        self.assertTrue(truncated)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["user_text"], "Most recent question?")
        self.assertIsNotNone(summary)
        assert summary is not None
        self.assertIn("prefer short answers", summary)
        self.assertIn("never skip verification", summary)
        self.assertIn("user_preferences", signals)
        self.assertIn("unresolved_constraints", signals)

    def test_overflow_history_drops_whole_blocks(self) -> None:
        history = [{"user_text": f"question {n} " + "word " * 20, "final_text": "answer " * 20} for n in range(7)]
        one_pair = fit_history(history[:1], max_tokens=10_000)[0]
        pair_tokens = sum(estimate_tokens(row["user_text"]) + estimate_tokens(row["final_text"]) + 2 * MESSAGE_FRAMING_TOKENS
                          for row in one_pair)
        budget = pair_tokens * 5
        single = fit_history(history, max_tokens=budget)[0]
        kept, _, truncated, _ = fit_history(history, max_tokens=budget, block=4)
        self.assertTrue(truncated)
        self.assertEqual(len(single), 5)
        self.assertEqual([row["user_text"] for row in kept], [row["user_text"] for row in history[4:]])
        # Rounding up would drop every turn, so the turns that fit are kept.
        self.assertEqual(len(fit_history(history[:6], max_tokens=pair_tokens * 3, block=6)[0]), 3)

    def test_overflow_knowledge_tool_attachment_and_ocr_preserve_citations(self) -> None:
        evidence = {
            "D1": {
                "path": "commercial.md",
                "section": "Pricing",
                "lines": [10, 40],
                "sha256": "abc123",
                "text": "The pilot price must remain fixed at $1200.\n" + ("Additional commercial prose. " * 250),
            },
            "D2": {
                "path": "pilot.md",
                "section": "Timeline",
                "lines": [1, 20],
                "sha256": "def456",
                "text": "Deadline is January 14.\n" + ("Additional timeline prose. " * 250),
            },
        }
        fitted_ev, ev_trunc = fit_knowledge_evidence(evidence, max_tokens=220, query="pilot price deadline")
        self.assertTrue(ev_trunc)
        self.assertIn("D1", fitted_ev)
        self.assertEqual(fitted_ev["D1"]["path"], "commercial.md")
        self.assertEqual(fitted_ev["D1"]["section"], "Pricing")
        self.assertEqual(fitted_ev["D1"]["lines"], [10, 40])
        self.assertEqual(fitted_ev["D1"]["sha256"], "abc123")
        self.assertIn("$1200", fitted_ev["D1"]["text"])

        tool_src = {
            "status": "ok",
            "tool": "file_read",
            "target": "pilot-notes.md",
            "source": "Constraint: never publish draft before legal review.\n" + ("Verbose log line.\n" * 400),
        }
        fitted_tool, tool_trunc = fit_tool_output(tool_src, max_tokens=120, query="legal review")
        self.assertTrue(tool_trunc)
        self.assertEqual(fitted_tool["tool"], "file_read")
        self.assertEqual(fitted_tool["target"], "pilot-notes.md")
        self.assertIn("legal review", fitted_tool["source"])

        att = [{"path": "spec.txt", "content": "Required: preserve citations.\n" + ("Body text. " * 400)}]
        fitted_att, att_trunc = fit_attachments(att, max_tokens=100, query="citations")
        self.assertTrue(att_trunc)
        self.assertEqual(fitted_att[0]["path"], "spec.txt")
        self.assertIn("preserve citations", fitted_att[0]["content"])

        ocr = {f"O{i}": (f"Button label {i} " + ("x" * 160), Rect(0, i * 20, 100, 20)) for i in range(1, 13)}
        fitted_ocr, ocr_trunc = fit_ocr_lines(ocr, max_tokens=140, query="Button label 1")
        self.assertTrue(ocr_trunc)
        self.assertIn("O1", fitted_ocr)
        self.assertLess(len(fitted_ocr), len(ocr))


class EndToEndIntegrationTests(unittest.TestCase):
    """Integration tests across Core, Turns, Knowledge, ToolFlow, ScreenReview, and PySide6 composer."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "state").mkdir(parents=True)
        (self.root / "sources").mkdir(parents=True)
        (self.root / "drafts").mkdir(parents=True)
        (self.root / "knowledge").mkdir(parents=True)
        self.config = _make_config(self.root, context=2048, max_prompt_bytes=6000)
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self.runtime = RecordingRuntime("Grounded response.")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_turns_zero_extra_llm_routing_passes_and_mode_selection(self) -> None:
        task_id = self.state.create("admin", "Verify adaptive routing")
        turns = Turns(self.config, self.state, self.runtime)

        turns.ask(task_id, "Hi there!", mode="auto", tool_mode="off")
        self.assertEqual(len(self.runtime.calls), 1)
        self.assertEqual(self.runtime.calls[-1]["mode"], "fast")
        assert turns.last_routing is not None
        self.assertEqual(turns.last_routing.category, "quick_conversational")
        self.assertFalse(turns.last_routing.override_applied)

        turns.ask(
            task_id,
            "Compare and contrast two caching architectures and evaluate the trade-offs step by step.",
            mode="auto",
            tool_mode="off",
        )
        self.assertEqual(len(self.runtime.calls), 2)
        self.assertEqual(self.runtime.calls[-1]["mode"], "thinking")
        assert turns.last_routing is not None
        self.assertEqual(turns.last_routing.category, "complex_reasoning")

        # Explicit Quick override forces fast mode on a complex prompt (still 1 LLM call).
        turns.ask(
            task_id,
            "Compare and contrast two caching architectures and evaluate the trade-offs step by step.",
            mode="quick",
            tool_mode="off",
        )
        self.assertEqual(len(self.runtime.calls), 3)
        self.assertEqual(self.runtime.calls[-1]["mode"], "fast")
        assert turns.last_routing is not None
        self.assertTrue(turns.last_routing.override_applied)

        # Explicit Deep override forces thinking mode on a quick prompt (still 1 LLM call).
        turns.ask(task_id, "Thanks!", mode="deep", tool_mode="off")
        self.assertEqual(len(self.runtime.calls), 4)
        self.assertEqual(self.runtime.calls[-1]["mode"], "thinking")
        assert turns.last_routing is not None
        self.assertTrue(turns.last_routing.override_applied)

    def test_core_and_knowledge_overflow_respect_context_limit_and_preserve_citations(self) -> None:
        doc = self.root / "knowledge" / "policy.md"
        doc.write_text(
            "# Pilot Policy\n"
            "Constraint: All pilot deployments must run locally without cloud sync.\n"
            + ("Additional background policy paragraph with extended operational commentary.\n" * 180),
            encoding="utf-8",
        )
        knowledge = Knowledge(self.state)
        knowledge.sync(self.root / "knowledge", select=True)

        task_id = self.state.create("admin", "Review pilot deployment policy")
        self.state.update(
            task_id,
            {
                "constraints": ["Never enable cloud sync"],
                "pending_questions": ["Confirm offline backup window"],
                "facts": [f"verbose-fact-{i} " + ("detail " * 20) for i in range(25)],
            },
        )
        Memory(self.state).edit("user.preference", "Prefer concise bullet replies", "user_edit")
        core = Core(self.config, self.state, self.runtime)
        _, _, messages = core.request_context(
            task_id,
            "What are the pilot deployment rules?",
            evidence_query="pilot deployment cloud sync",
            mode="deep",
            budget_profile="knowledge",
            attachments=[{"path": "notes.txt", "content": "Must cite policy.md.\n" + ("filler " * 400)}],
        )
        assert core.last_budget_plan is not None
        plan = core.last_budget_plan
        self.assertLessEqual(
            plan.total_input_tokens + plan.reserved_output_tokens,
            self.config.context,
        )
        self.assertLessEqual(
            estimate_messages_tokens(messages) + self.config.modes["thinking"].max_tokens,
            self.config.context,
        )
        self.assertIn("source_citations", plan.preserved_signals)
        self.assertIn("unresolved_constraints", plan.preserved_signals)
        self.assertIn("user_preferences", plan.preserved_signals)
        wire = json.dumps(messages, ensure_ascii=False)
        self.assertIn("policy.md", wire)
        self.assertIn("Never enable cloud sync", wire)
        self.assertIn("Prefer concise bullet replies", wire)

        # Knowledge.budgeted_search respects explicit max_tokens and keeps citations.
        with self.state.transaction("BEGIN") as db:
            ev, truncated = knowledge.budgeted_search(db, "pilot deployment cloud sync", max_tokens=140)
        self.assertTrue(truncated)
        self.assertIn("D1", ev)
        self.assertEqual(ev["D1"]["path"], "policy.md")

    def test_envelope_proposal_tells_the_model_which_actions_exist(self) -> None:
        from types import SimpleNamespace

        runtime = RecordingRuntime('{"action":"none","arguments":{}}')
        flow = ToolFlow(self.config, self.state, runtime)
        attempt = flow.attempt(self.state.create("admin", "Read notes"), "envelope")
        route = SimpleNamespace(decision="model", names=("file_read",), target="notes.md")
        with self.assertRaises(ToolError):
            flow.propose_and_execute(attempt, "Read notes.md", route)
        system = runtime.calls[-1]["messages"][0]["content"]
        self.assertIn('"action":"file_read"', system)
        self.assertIn('"path"', system)
        self.assertNotIn("draft_create", system)

    def test_tool_flow_answer_overflow_truncates_deterministically_within_budget(self) -> None:
        task_id = self.state.create("admin", "Inspect large source file")
        flow = ToolFlow(self.config, self.state, self.runtime)
        attempt = flow.attempt(task_id, "envelope")
        huge_source = "Constraint: keep offline only.\n" + ("Line of raw file data for overflow test.\n" * 400)
        receipt = Receipt(status="ok", tool="file_read", target="big-notes.md", source=huge_source)

        reply = flow.answer(attempt, "What is the constraint in big-notes.md?", "fast", receipt, None, "{}", None)
        self.assertTrue(reply.usable)
        assert flow.last_budget_plan is not None
        self.assertIn("tool_outputs", flow.last_budget_plan.truncated)
        self.assertLessEqual(
            flow.last_budget_plan.total_input_tokens + flow.last_budget_plan.reserved_output_tokens,
            self.config.context,
        )
        sent_wire = json.dumps(self.runtime.calls[-1]["messages"], ensure_ascii=False)
        self.assertIn("big-notes.md", sent_wire)
        self.assertIn("keep offline only", sent_wire)

    def test_screen_review_vision_model_enforces_ocr_budget_under_overflow(self) -> None:
        from unittest.mock import patch
        import time

        vision_runtime = RecordingRuntime(
            json.dumps({
                "summary": "Header aligned.",
                "observations": [{"region": "O1", "detail": "Save button visible."}],
                "fixes": [],
                "uncertainty": [],
            })
        )
        vision_model = VisionModel(self.config)
        huge_ocr = {
            f"O{i}": (f"Control label {i}: " + ("status text " * 40), Rect(0, i * 24, 240, 24))
            for i in range(1, 13)
        }
        with patch("jarvis.vision_hardware.connected_vision", return_value=vision_runtime):
            reply = vision_model.generate(
                b"\x89PNG\r\n\x1a\n",
                "Check Control label 1 alignment",
                huge_ocr,
                time.monotonic() + 20.0,
                None,
                mode="quick",
            )
        self.assertTrue(reply.usable)
        self.assertEqual(len(vision_runtime.calls), 1)
        self.assertEqual(vision_runtime.calls[-1]["mode"], "fast")
        assert vision_model.last_budget_plan is not None
        plan = vision_model.last_budget_plan
        self.assertIn("attachments", plan.truncated)
        self.assertIn("source_citations", plan.preserved_signals)
        self.assertLessEqual(
            plan.total_input_tokens + plan.reserved_output_tokens,
            self.config.context,
        )
        wire = json.dumps(vision_runtime.calls[-1]["messages"], ensure_ascii=False)
        self.assertIn("O1", wire)

    def test_core_simultaneous_all_bucket_overflow_respects_context_limit(self) -> None:
        doc = self.root / "knowledge" / "runbook.md"
        doc.write_text(
            "# Operations Runbook\n"
            "Constraint: Always run local verification before release.\n"
            + ("Operational notes for release verification.\n" * 200),
            encoding="utf-8",
        )
        knowledge = Knowledge(self.state)
        knowledge.sync(self.root / "knowledge", select=True)

        task_id = self.state.create("admin", "Multi-bucket overflow test")
        self.state.update(
            task_id,
            {
                "constraints": [f"Constraint {i}: never bypass local checks" for i in range(6)],
                "pending_questions": ["Confirm final release date"],
                "facts": [f"verbose-fact-{i} " + ("detail " * 25) for i in range(20)],
            },
        )
        mem = Memory(self.state)
        for i in range(8):
            mem.edit(f"user.preference_{i}", f"Preference {i}: concise format " + ("detail " * 25), "user_edit")

        core = Core(self.config, self.state, self.runtime)
        tools = [
            {"status": "ok", "tool": "file_read", "target": f"src_{i}.py", "source": f"Must keep invariant {i}.\n" + ("code line\n" * 200)}
            for i in range(4)
        ]
        atts = [
            {"path": f"doc_{i}.txt", "content": f"Required citation doc_{i}.txt.\n" + ("attachment body " * 200)}
            for i in range(3)
        ]
        _, _, msgs_1 = core.request_context(
            task_id,
            "Summarize all constraints across the runbook, tool outputs, and attachments.",
            evidence_query="local verification release",
            mode="deep",
            budget_profile="workspace",
            tool_outputs=tools,
            attachments=atts,
        )
        plan_1 = core.last_budget_plan
        assert plan_1 is not None
        _, _, msgs_2 = core.request_context(
            task_id,
            "Summarize all constraints across the runbook, tool outputs, and attachments.",
            evidence_query="local verification release",
            mode="deep",
            budget_profile="workspace",
            tool_outputs=tools,
            attachments=atts,
        )
        self.assertEqual(msgs_1, msgs_2)
        self.assertLessEqual(
            plan_1.total_input_tokens + plan_1.reserved_output_tokens,
            self.config.context,
        )
        self.assertLessEqual(
            estimate_messages_tokens(msgs_1) + self.config.modes["thinking"].max_tokens,
            self.config.context,
        )
        self.assertIn("source_citations", plan_1.preserved_signals)
        self.assertIn("unresolved_constraints", plan_1.preserved_signals)
        self.assertIn("user_preferences", plan_1.preserved_signals)

    def test_pyside6_composer_mode_selector_and_override_precedence(self) -> None:
        app = _get_app()
        theme = ThemeManager(app, initial_mode=ThemeMode.LIGHT)
        # This test counts turn requests, so leave out the memory suggestion pass that follows a turn.
        config = replace(self.config, memory={"suggestions": False})
        ctx = ShellContext.create(config)
        ctx.turns = Turns(config, ctx.state, self.runtime)
        window = JarvisShellWindow(ctx, theme, restore_state=False)
        try:
            # Verify Auto / Quick / Deep buttons and default Auto indication.
            self.assertEqual(tuple(window._interaction_mode_buttons.keys()), INTERACTION_MODES)
            self.assertEqual(window.interaction_mode, "auto")
            self.assertTrue(window._interaction_mode_buttons["auto"].isChecked())
            self.assertEqual(window.active_mode_indicator.text(), "Mode: Auto")

            # Clicking Deep switches active mode and shows clear override indication.
            emitted: list[str] = []
            window.interaction_mode_changed.connect(emitted.append)
            window._interaction_mode_buttons["deep"].click()
            self.assertEqual(window.interaction_mode, "deep")
            self.assertEqual(emitted, ["deep"])
            self.assertEqual(window.active_mode_indicator.text(), "Mode: Deep (override)")

            # Submitting a quick greeting while Deep is selected overrides to thinking mode.
            window.composer_input.setPlainText("Hi Jarvis!")
            window.submit_composer_prompt()
            for _ in range(40):
                QCoreApplication.processEvents()
                if not ctx.adapter.active_runs() and self.runtime.calls:
                    break
                import time
                time.sleep(0.02)
            self.assertEqual(len(self.runtime.calls), 1)
            self.assertEqual(self.runtime.calls[-1]["mode"], "thinking")

            # Explicit per-turn override parameter overrides composer selection without mutating composer mode.
            window.submit_unified_turn(
                "Compare and contrast two database architectures step by step.",
                source="text",
                interaction_mode="quick",
            )
            for _ in range(40):
                QCoreApplication.processEvents()
                if not ctx.adapter.active_runs() and len(self.runtime.calls) >= 2:
                    break
                import time
                time.sleep(0.02)
            self.assertEqual(len(self.runtime.calls), 2)
            self.assertEqual(self.runtime.calls[-1]["mode"], "fast")
            # Composer's persistent selection remains Deep.
            self.assertEqual(window.interaction_mode, "deep")

            # Switching back to Auto allows adaptive routing and updates active mode indicator.
            window.set_interaction_mode("auto")
            self.assertEqual(window.active_mode_indicator.text(), "Mode: Auto")
            window.composer_input.setPlainText("Hello again!")
            window.submit_composer_prompt()
            for _ in range(40):
                QCoreApplication.processEvents()
                if not ctx.adapter.active_runs() and len(self.runtime.calls) >= 3 and "Auto → Quick" in window.active_mode_indicator.text():
                    break
                import time
                time.sleep(0.02)
            QCoreApplication.processEvents()
            self.assertEqual(len(self.runtime.calls), 3)
            self.assertEqual(self.runtime.calls[-1]["mode"], "fast")
            self.assertIn("Auto → Quick", window.active_mode_indicator.text())
        finally:
            window.close()
            ctx.adapter.shutdown(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
