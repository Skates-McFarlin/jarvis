"""Regression and behavior tests for Phase 1 coding harness upgrades.

Covers:
1. Scaled Folder.excerpt() character cap, 512 KiB SOURCE_LIMIT, and safe dotfile allowlist.
2. KV-cache prefix stability in Workspace.context() and _ToolMultiStepMixin.
3. Preserving untouched observed files, non-stale prior reads, and scaled failure budgets in propose_fix().
4. Safe parallel read-only native tool calls (and fail-closed single execution for mixed/mutating batches).
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

from jarvis.config import Config, EXPANDED_HARNESS
from jarvis.runtime import Llama, Result, make_runtime
from jarvis.state import State
from jarvis.tool_flow import ToolFlow
from jarvis.tool_models import completed_native_batch
from jarvis.tool_schema import ToolError
from jarvis.workspace import FAILURE_BUDGET, Workspace, failure_budget_for
from jarvis.workspace_files import Folder, SOURCE_LIMIT, source_name
from tests.baseline import ROOT
from tests.fixture_server import fixture_server


class Phase1WorkspaceFilesTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.temp / "repo"
        self.root.mkdir()
        self.cancel = threading.Event()

    def write(self, rel_path: str, text: str) -> None:
        target = self.root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def test_excerpt_scales_with_count_and_observes_all_returned_lines(self):
        lines = [f"value_{i:03d} = 'line payload number {i:03d} with enough characters to exceed 1650'\n"
                 for i in range(1, 181)]
        self.write("large.py", "".join(lines))
        folder = Folder(self.root)

        result = folder.excerpt("large.py", 1, 160)
        self.assertEqual(result["total"], 180)
        self.assertEqual(len(result["lines"]), 160)
        self.assertEqual(result["lines"][-1][0], 160)
        _, observed_lines = folder.observed["large.py"]
        self.assertIn(155, observed_lines)

    def test_source_limit_allows_256kib_and_rejects_over_512kib(self):
        self.assertEqual(SOURCE_LIMIT, 512 * 1024)
        self.write("medium.py", ("x = 1\n" * 45000))  # ~270 KiB
        self.write("huge.py", ("x = 1\n" * 95000))    # ~570 KiB
        folder = Folder(self.root)

        res = folder.excerpt("medium.py", 1, 10)
        self.assertEqual(len(res["lines"]), 10)
        with self.assertRaises(ToolError) as caught:
            folder.excerpt("huge.py", 1, 10)
        self.assertEqual(caught.exception.code, "source_unavailable")

    def test_safe_dotfiles_allowed_and_secrets_and_vcs_blocked(self):
        allowed_paths = (
            ".github/workflows/ci.yml",
            ".gitignore",
            ".eslintrc.json",
            ".prettierrc.yaml",
            ".python-version",
            ".vscode/settings.json",
        )
        blocked_paths = (
            ".env",
            ".env.local",
            ".env.production",
            "app/.env",
            "app/.env.staging",
            ".git/config",
            ".venv/Lib/site.py",
            ".jarvis/state.sqlite3",
            ".ssh/id_rsa",
            ".npmrc",
            ".github/.env",
            ".github/secret.key",
            "certs/server.pem",
        )
        for path in (*allowed_paths, *blocked_paths):
            self.write(path, f"marker-needle in {path}\n")

        folder = Folder(self.root)
        for path in allowed_paths:
            with self.subTest(allowed=path):
                out = folder.excerpt(path, 1, 5)
                self.assertEqual(out["path"], path)
        for path in blocked_paths:
            with self.subTest(blocked=path):
                with self.assertRaises(ToolError) as caught:
                    folder.excerpt(path, 1, 5)
                self.assertEqual(caught.exception.code, "path_denied")

        hits = folder.search("marker-needle", ".", self.cancel, limit=30)["matches"]
        hit_paths = sorted(hit[0] for hit in hits)
        self.assertEqual(hit_paths, sorted(allowed_paths))
        self.assertFalse(source_name(".secrets"))


@unittest.skipUnless(sys.platform == "win32", "Windows workspace file scope")
class Phase1WorkspaceKVAndFixTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.project = self.temp / "project"
        self.project.mkdir()
        (self.project / "settings.py").write_text('DEFAULT_LABEL = "Old"\n', encoding="utf-8")
        (self.project / "panel.py").write_text(
            "from settings import DEFAULT_LABEL\n\ndef label():\n    return DEFAULT_LABEL\n",
            encoding="utf-8",
        )
        (self.project / "sub").mkdir()
        (self.project / "sub" / "CLAUDE.md").write_text("Keep functions short.\n", encoding="utf-8")
        (self.project / "sub" / "helper.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
        self.config = replace(Config.load(ROOT / "jarvis.toml"), state_dir=self.temp / "state")
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)

    def test_workspace_prompt_preserves_kv_prefix_across_steps(self):
        agent = Workspace(replace(self.config, context=24576), self.state, None, self.project, "Update label.")
        agent._candidates_cache = [{"path": "settings.py", "line": 1}]

        step1_history = [
            {"action": "workspace_list", "arguments": {"path": "."}, "result": {"entries": ["panel.py", "settings.py"]}},
        ]
        p1 = agent.context(step1_history, max_bytes=20000)

        # Step 2: add working_notes + new read; prefix through step 1 result must stay byte-identical.
        agent.notes = "Found settings.py, checking panel.py next."
        step2_history = [
            *step1_history,
            {"action": "workspace_read", "arguments": {"path": "settings.py"}, "result": {"path": "settings.py", "lines": [[1, 'DEFAULT_LABEL = "Old"', False]]}},
        ]
        p2 = agent.context(step2_history, max_bytes=20000)

        # Step 3: candidate_locations drops (len >= 2) AND subfolder CLAUDE.md opens AND notes change.
        agent.notes = "Opened sub/helper.py too."
        step3_history = [
            *step2_history,
            {"action": "workspace_read", "arguments": {"path": "sub/helper.py"}, "result": {"path": "sub/helper.py", "lines": [[1, "def helper():", False]]}},
        ]
        p3 = agent.context(step3_history, max_bytes=20000)

        # Prefix up through the first tool result must be identical across all three steps.
        step1_marker = json.dumps(step1_history[0], ensure_ascii=False, separators=(",", ":"))
        idx1 = p1.index(step1_marker) + len(step1_marker)
        self.assertEqual(p1[:idx1], p2[:idx1])
        self.assertEqual(p2[:idx1], p3[:idx1])

        # Prefix up through the second tool result must be identical between step 2 and step 3.
        step2_marker = json.dumps(step2_history[1], ensure_ascii=False, separators=(",", ":"))
        idx2 = p2.index(step2_marker) + len(step2_marker)
        self.assertEqual(p2[:idx2], p3[:idx2])
        # Verify dynamic fields still exist in step 3 at the tail.
        parsed3 = json.loads(p3)
        self.assertIn("folder_rules", parsed3)
        self.assertNotIn("candidate_locations", parsed3)
        self.assertEqual(parsed3["working_notes"]["text"], "Opened sub/helper.py too.")

    def test_propose_fix_preserves_untouched_observed_and_prior_round_reads(self):
        # Round 0 reads both settings.py and panel.py, edits ONLY settings.py (breaking panel.py's import).
        # Round 1 edits panel.py DIRECTLY without re-reading it because panel.py was untouched!
        contexts = []
        queue = iter([
            {"action": "workspace_read", "arguments": {"path": "settings.py"}},
            {"action": "workspace_read", "arguments": {"path": "panel.py"}},
            {
                "action": "workspace_plan",
                "arguments": {
                    "summary": "Rename settings.py only first.",
                    "edits": [{"path": "settings.py", "before": 'DEFAULT_LABEL = "Old"\n', "after": 'DISPLAY_LABEL = "Maple"\n'}],
                    "python_source_check": True,
                    "manual_checks": [],
                },
            },
            # Fix round: edit untouched panel.py immediately without re-reading it.
            {
                "action": "workspace_plan",
                "arguments": {
                    "summary": "Update untouched panel.py using preserved observation.",
                    "edits": [{
                        "path": "panel.py",
                        "before": "from settings import DEFAULT_LABEL\n\ndef label():\n    return DEFAULT_LABEL\n",
                        "after": "from settings import DISPLAY_LABEL\n\ndef label():\n    return DISPLAY_LABEL\n",
                    }],
                    "python_source_check": True,
                    "manual_checks": [],
                },
            },
        ])

        def respond(messages):
            contexts.append(json.loads(messages[-1]["content"]))
            return json.dumps(next(queue))

        server = self.enterContext(fixture_server(respond))
        endpoint = replace(self.config.endpoints["llama"], url=f"http://127.0.0.1:{server.server_port}")
        config = replace(self.config, endpoints=self.config.endpoints | {"llama": endpoint})
        agent = Workspace(config, self.state, make_runtime(config, "llama"), self.project, "Rename DEFAULT_LABEL.")

        agent.propose()
        first = agent.apply()
        self.assertEqual(first.status, "check_failed")

        fix_preview = agent.propose_fix()
        self.assertIn("+++ b/panel.py", fix_preview.diff)
        # Modified settings.py was evicted from observed; untouched panel.py remained observed.
        self.assertNotIn("settings.py", agent.folder.observed)
        self.assertIn("panel.py", agent.folder.observed)
        # Fix round context carried prior_round_results containing untouched panel.py, excluding stale settings.py.
        fix_ctx = contexts[-1]
        prior = fix_ctx.get("prior_round_results", [])
        prior_paths = [item.get("result", {}).get("path") for item in prior]
        self.assertIn("panel.py", prior_paths)
        self.assertNotIn("settings.py", prior_paths)

        second = agent.apply()
        self.assertEqual(second.status, "applied", second.display())

    def test_failure_budget_scales_with_context(self):
        self.assertEqual(failure_budget_for(4096), (1600, 500, 240))
        self.assertEqual(failure_budget_for(8192), (2400, 750, 300))
        self.assertEqual(failure_budget_for(16384), (3200, 1000, 360))
        self.assertEqual(failure_budget_for(24576), (FAILURE_BUDGET, 1500, 480))
        self.assertGreater(FAILURE_BUDGET, 1600)


class _FakeExpandedLlama(Llama):
    def __init__(self, endpoint, replies):
        super().__init__(endpoint, 30.0, 24576)
        self._replies = iter(replies)
        self.seen_requests: list[dict] = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        self.seen_requests.append({"messages": [dict(m) for m in messages], "kwargs": dict(kwargs)})
        reply = next(self._replies)
        if on_text is not None and reply.text:
            on_text(reply.text)
        return reply


class Phase1MultiStepAndParallelToolTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.sources = self.temp / "sources"
        self.drafts = self.temp / "drafts"
        self.sources.mkdir()
        self.drafts.mkdir()
        (self.sources / "alpha.md").write_text("Alpha fact: launch is May 10.\n", encoding="utf-8")
        (self.sources / "beta.md").write_text("Beta fact: owner is Jordan.\n", encoding="utf-8")
        (self.drafts / "notes.md").write_text("Draft note: budget is 42.\n", encoding="utf-8")
        base_cfg = Config.load(ROOT / "jarvis.toml")
        self.config = replace(
            base_cfg,
            state_dir=self.temp / "state",
            context=24576,
            harness=EXPANDED_HARNESS,
            tools={**base_cfg.tools, "source_root": str(self.sources), "draft_root": str(self.drafts)},
        )
        self.state = State(self.config.state_dir / "jarvis.sqlite3", self.config.project)
        self.task_id = self.state.create("admin", "Inspect project docs")

    def test_completed_native_batch_parses_multiple_contiguous_calls(self):
        reply = Result(
            finish_reason="tool_calls",
            tool_calls=[
                {"index": 0, "id": "call_0", "type": "function", "function": {"name": "file_read", "arguments": '{"path":'}},
                {"index": 1, "id": "call_1", "type": "function", "function": {"name": "draft_read", "arguments": '{"path":"notes.md"}'}},
                {"index": 0, "type": "function", "function": {"name": "", "arguments": '"alpha.md"}'}},
            ],
        )
        parsed = completed_native_batch(reply, max_calls=4)
        self.assertEqual(parsed, [
            ("call_0", "file_read", '{"path":"alpha.md"}'),
            ("call_1", "draft_read", '{"path":"notes.md"}'),
        ])

        bad_gap = Result(
            finish_reason="tool_calls",
            tool_calls=[
                {"index": 1, "id": "call_1", "type": "function", "function": {"name": "file_read", "arguments": "{}"}},
            ],
        )
        with self.assertRaises(ToolError):
            completed_native_batch(bad_gap, max_calls=4)

    def test_parallel_read_only_batch_and_kv_stable_system_prompt(self):
        replies = [
            # Step 0: model issues TWO read-only calls in parallel.
            Result(
                finish_reason="tool_calls",
                tool_calls=[
                    {"index": 0, "id": "c0", "type": "function", "function": {"name": "file_read", "arguments": '{"path":"alpha.md"}'}},
                    {"index": 1, "id": "c1", "type": "function", "function": {"name": "draft_read", "arguments": '{"path":"notes.md"}'}},
                ],
            ),
            # Step 1: model issues one more read-only call.
            Result(
                finish_reason="tool_calls",
                tool_calls=[
                    {"index": 0, "id": "c2", "type": "function", "function": {"name": "file_read", "arguments": '{"path":"beta.md"}'}},
                ],
            ),
            # Step 2: model answers directly after seeing all 3 sources.
            Result(text="Launch is May 10, owner is Jordan, budget is 42.", finish_reason="stop"),
        ]
        runtime = _FakeExpandedLlama(self.config.endpoints["llama"], replies)
        flow = ToolFlow(self.config, self.state, runtime)
        from jarvis.routing_rules import Route, expanded_tool_candidates
        route = Route(expanded_tool_candidates(flow.allowed("admin")), None, "model_choice")

        reply = flow.ask(self.task_id, "Read alpha.md, beta.md and notes.md then summarize.", "fast", "native", None, route=route)
        self.assertEqual(reply.text, "Launch is May 10, owner is Jordan, budget is 42.")
        self.assertEqual(len(runtime.seen_requests), 3)

        # parallel_tool_calls=True was enabled for native multi-step expanded calls.
        self.assertTrue(runtime.seen_requests[0]["kwargs"].get("parallel_tool_calls"))

        # System prompt is 100% byte-for-byte identical across all 3 steps (KV cache invariant).
        sys0 = runtime.seen_requests[0]["messages"][0]["content"]
        sys1 = runtime.seen_requests[1]["messages"][0]["content"]
        sys2 = runtime.seen_requests[2]["messages"][0]["content"]
        self.assertEqual(sys0, sys1)
        self.assertEqual(sys1, sys2)

        # Step 1 contains ONE grouped assistant message with both tool_calls followed by two role="tool" messages.
        step1_msgs = runtime.seen_requests[1]["messages"]
        self.assertEqual(step1_msgs[2]["role"], "assistant")
        self.assertEqual(len(step1_msgs[2]["tool_calls"]), 2)
        self.assertEqual([m["role"] for m in step1_msgs[3:5]], ["tool", "tool"])
        self.assertEqual([m["tool_call_id"] for m in step1_msgs[3:5]], ["c0", "c1"])

        # Step 2's prefix messages [0..4] are byte-identical to step 1's messages [0..4] (no retroactive truncation).
        step2_msgs = runtime.seen_requests[2]["messages"]
        self.assertEqual(step2_msgs[:5], step1_msgs[:5])

    def test_mixed_write_batch_fails_safe_to_first_call_only(self):
        # Model tries to batch a read AND a write in the same turn; only the first call should run,
        # and the write must never execute silently as part of a parallel batch.
        replies = [
            Result(
                finish_reason="tool_calls",
                tool_calls=[
                    {"index": 0, "id": "c0", "type": "function", "function": {"name": "file_read", "arguments": '{"path":"alpha.md"}'}},
                    {"index": 1, "id": "c1", "type": "function", "function": {"name": "draft_create", "arguments": '{"name":"out.md","content":"hello"}'}},
                ],
            ),
            Result(text="Read alpha.md only.", finish_reason="stop"),
        ]
        runtime = _FakeExpandedLlama(self.config.endpoints["llama"], replies)
        flow = ToolFlow(self.config, self.state, runtime)
        from jarvis.routing_rules import Route, expanded_tool_candidates
        route = Route(expanded_tool_candidates(flow.allowed("admin")), None, "model_choice")

        reply = flow.ask(self.task_id, "Check alpha.md and maybe draft out.md.", "fast", "native", None, route=route)
        self.assertEqual(reply.text, "Read alpha.md only.")
        self.assertFalse((self.drafts / "out.md").exists())
        # Step 1 should only contain the single executed tool call c0.
        step1_msgs = runtime.seen_requests[1]["messages"]
        self.assertEqual(len(step1_msgs[2]["tool_calls"]), 1)
        self.assertEqual(step1_msgs[2]["tool_calls"][0]["id"], "c0")


if __name__ == "__main__":
    unittest.main()
