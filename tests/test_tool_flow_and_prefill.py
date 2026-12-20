"""Task 3 tests: dynamic tool prompt ceiling, uncached-prefill guardrail, and 1-shot envelope fallback."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pytest

from jarvis.config import Config, DEFAULT_CPU_MOE_MAX_PREFILL_TOKENS, Endpoint, JarvisError, Mode
from jarvis.context_budget import (
    ContextBudgetAllocator,
    dynamic_max_prompt_bytes,
    estimate_messages_tokens,
    estimate_tokens,
)
from jarvis.core import Core
from jarvis.routing import lexical_route
from jarvis.runtime import Llama, Result
from jarvis.state import State
from jarvis.tool_flow import ToolFlow, completed_native
from jarvis.tool_schema import ToolError, envelope_schema
from tests.baseline import fixture_config


def _make_config(
    root: Path,
    *,
    context: int = 24576,
    max_prompt_bytes: int = 21700,
    hardware: dict | None = None,
    max_prefill_tokens: int | None = None,
) -> Config:
    return Config(
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        backend="llama",
        project="task3",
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
            "thinking": Mode(4096, 1.0, 0.95, 20, None),
        },
        hardware=hardware if hardware is not None else {"n_cpu_moe": 14},
        tools={"source_root": str(root / "sources"), "draft_root": str(root / "drafts")},
        config_dir=root,
        max_prefill_tokens=max_prefill_tokens,
    )


class ScriptedLlama(Llama):
    """Llama subclass that returns scripted Result objects without opening sockets."""

    def __init__(self, endpoint: Endpoint, timeout: float, context: int, replies: list[Result]):
        super().__init__(endpoint, timeout, context)
        self._replies = list(replies)
        self.calls: list[dict] = []

    def generate(self, messages, mode_name, mode, on_text=None, cancel_after_first=False, **kwargs):
        self.calls.append({
            "messages": messages,
            "mode_name": mode_name,
            "mode": mode,
            "kwargs": kwargs,
        })
        reply = self._replies.pop(0)
        if on_text is not None and reply.text:
            on_text(reply.text)
        return reply


def _native_call(name: str, raw_args: str, *, call_id: str = "call_1", finish_reason: str = "tool_calls") -> Result:
    return Result(
        finish_reason=finish_reason,
        tool_calls=[{"index": 0, "id": call_id, "type": "function", "function": {"name": name, "arguments": raw_args}}],
    )


def _envelope_reply(action: str, arguments: dict) -> Result:
    return Result(
        text=json.dumps({"action": action, "arguments": arguments}),
        finish_reason="stop",
    )


# ---------------------------------------------------------------------------
# 1. Config max_prefill_tokens + dynamic prompt ceiling + uncached-prefill cap
# ---------------------------------------------------------------------------

def test_config_effective_max_prefill_tokens_defaults_and_toml(tmp_path):
    moe_cfg = _make_config(tmp_path, hardware={"n_cpu_moe": 14}, max_prefill_tokens=None)
    assert moe_cfg.effective_max_prefill_tokens == DEFAULT_CPU_MOE_MAX_PREFILL_TOKENS == 16384

    gpu_cfg = _make_config(tmp_path, hardware={"n_cpu_moe": 0}, max_prefill_tokens=None)
    assert gpu_cfg.effective_max_prefill_tokens is None

    explicit_cfg = _make_config(tmp_path, hardware={"n_cpu_moe": 0}, max_prefill_tokens=8192)
    assert explicit_cfg.effective_max_prefill_tokens == 8192

    cfg_path = fixture_config(tmp_path, "http://127.0.0.1:8080")
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace(
            "max_prompt_bytes = 21700",
            "max_prompt_bytes = 21700\nmax_prefill_tokens = 12288",
        ),
        encoding="utf-8",
    )
    loaded = Config.load(cfg_path)
    assert loaded.max_prefill_tokens == 12288
    assert loaded.effective_max_prefill_tokens == 12288

    bad_path = tmp_path / "bad.toml"
    bad_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace("max_prefill_tokens = 12288", "max_prefill_tokens = 0"),
        encoding="utf-8",
    )
    with pytest.raises(JarvisError, match="max_prefill_tokens"):
        Config.load(bad_path)


def test_large_8k_to_12k_token_tool_request_passes_without_false_size_limit(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "brief.txt").write_text("Launch date is April 12.", encoding="utf-8")

    # Stale static max_prompt_bytes=21700 on a 24576-token context must NOT reject a ~9k-token tool request.
    cfg = _make_config(tmp_path, context=24576, max_prompt_bytes=21700, max_prefill_tokens=16384)
    state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
    task_id = state.create("admin", "Tool ceiling test")

    # Build a ~9k-10k token payload (~40 KB UTF-8, well above stale 21700 bytes, below dynamic ceiling & 16384 prefill).
    filler = ("alpha beta gamma delta epsilon zeta eta theta iota kappa\n" * 800)
    prompt = f"{filler}\nRead brief.txt and tell me the launch date."
    prompt_tokens = estimate_tokens(prompt)
    assert 8000 <= prompt_tokens <= 12000
    assert len(prompt.encode("utf-8")) > 21700
    assert len(prompt.encode("utf-8")) < dynamic_max_prompt_bytes(cfg.context, cfg.modes["fast"].max_tokens)

    runtime = ScriptedLlama(
        cfg.endpoints["llama"],
        cfg.timeout_seconds,
        cfg.context,
        replies=[
            _native_call("file_read", '{"path": "brief.txt"}'),
            Result(text="The launch date is April 12 (brief.txt).", finish_reason="stop"),
        ],
    )
    flow = ToolFlow(cfg, state, runtime)
    reply = flow.ask(task_id, prompt, "fast", "native", None)

    assert reply is not None
    assert "April 12" in reply.text
    assert len(runtime.calls) == 2
    assert "tools" in runtime.calls[0]["kwargs"]


def test_warm_multi_turn_history_exceeding_max_prefill_tokens_is_not_truncated(tmp_path):
    cfg = _make_config(tmp_path, context=24576, max_prompt_bytes=21700, max_prefill_tokens=4096)
    state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
    task_id = state.create("admin", "Warm KV history test")

    # Seed 4 warm turns totaling ~6,000+ tokens (> max_prefill_tokens=4096, < context=24576).
    chunk = "project milestone notes and status summary " * 150
    for idx in range(4):
        t, _, _, gen = state.snapshot(task_id, 0)
        state.save_turn(t, gen, f"Turn {idx} question: {chunk}", f"Turn {idx} answer: {chunk}")

    core = Core(cfg, state, ScriptedLlama(cfg.endpoints["llama"], cfg.timeout_seconds, cfg.context, []))
    _, _, assembled = core.request_context(task_id, "Short follow-up question?", mode="fast")

    plan = core.last_budget_plan
    assert plan is not None
    assert plan.total_input_tokens > 4096
    assert "history" not in plan.truncated
    # All 4 history turns (8 messages) remain intact in the assembled prompt.
    assert sum(1 for m in assembled if "Turn " in str(m.get("content", ""))) >= 8


def test_cold_and_large_newly_injected_payloads_truncate_deterministically_at_max_prefill_tokens(tmp_path):
    cfg = _make_config(tmp_path, context=24576, max_prompt_bytes=21700, max_prefill_tokens=2048)
    state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
    task_id = state.create("admin", "Cold prefill cap test")
    core = Core(cfg, state, ScriptedLlama(cfg.endpoints["llama"], cfg.timeout_seconds, cfg.context, []))

    huge_text = "\n".join(f"Detail line {i}: status update for module {i}." for i in range(600))
    huge_attachment = [{"name": "report.txt", "text": huge_text}]

    # Cold turn (no history): newly injected attachment exceeding max_prefill_tokens truncates deterministically.
    _, _, cold_a = core.request_context(task_id, "Summarize the attached report.", mode="fast", attachments=huge_attachment)
    plan_a = core.last_budget_plan
    _, _, cold_b = core.request_context(task_id, "Summarize the attached report.", mode="fast", attachments=huge_attachment)
    assert cold_a == cold_b
    assert plan_a is not None
    assert "attachments" in plan_a.truncated
    assert plan_a.total_input_tokens <= 2048 + 64  # Bounded by max_prefill_tokens (with small wrapper margin).

    # Warm turn with large history + huge newly attached payload: history is kept, ONLY new attachment truncates.
    warm_task_id = state.create("admin", "Warm plus large attachment")
    hist_chunk = "warm cached context turn content " * 120
    for idx in range(3):
        t, _, _, gen = state.snapshot(warm_task_id, 0)
        state.save_turn(t, gen, f"Warm {idx}: {hist_chunk}", f"Reply {idx}: {hist_chunk}")

    _, _, warm_msgs = core.request_context(warm_task_id, "Check report.txt", mode="fast", attachments=huge_attachment)
    warm_plan = core.last_budget_plan
    assert warm_plan is not None
    assert "history" not in warm_plan.truncated
    assert "attachments" in warm_plan.truncated
    assert warm_plan.used["history"] > 2048
    assert warm_plan.used["attachments"] <= 2048


def test_allocator_prefill_cap_only_limits_uncached_buckets():
    alloc = ContextBudgetAllocator(
        context_limit=24576,
        reserved_output_tokens=512,
        profile="standard",
        max_prefill_tokens=4096,
    )
    demands = {
        "system": 500,
        "history": 10000,
        "knowledge": 0,
        "tool_outputs": 0,
        "attachments": 8000,
    }
    # Warm turn: system + history cached; only attachments is uncached and gets capped.
    warm = alloc.allocate(demands, reserved_user_tokens=100, cached_buckets=("system", "history"))
    assert warm["history"] == 10000
    assert warm["system"] == 500
    assert warm["attachments"] <= 4096 - 100

    # Cold turn: nothing cached; total across all buckets is capped to max_prefill_tokens - user.
    cold = alloc.allocate(demands, reserved_user_tokens=100, cached_buckets=())
    assert sum(cold.values()) <= 4096 - 100


def test_tool_proposal_cold_payload_exceeding_max_prefill_truncates_deterministically(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "brief.txt").write_text("Budget approved.", encoding="utf-8")

    cfg = _make_config(tmp_path, context=24576, max_prompt_bytes=21700, max_prefill_tokens=1500)
    state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
    task_id = state.create("admin", "Tool prefill cap")

    big_body = "\n".join(f"Background item {i}: routine notes without action." for i in range(400))
    prompt = f"{big_body}\n\nRead brief.txt"

    runtime = ScriptedLlama(
        cfg.endpoints["llama"],
        cfg.timeout_seconds,
        cfg.context,
        replies=[
            _native_call("file_read", '{"path": "brief.txt"}'),
            Result(text="Budget approved.", finish_reason="stop"),
        ],
    )
    flow = ToolFlow(cfg, state, runtime)
    flow.ask(task_id, prompt, "fast", "native", None)
    proposal_tokens = estimate_messages_tokens(runtime.calls[0]["messages"])
    assert proposal_tokens <= 1500 + 64


# ---------------------------------------------------------------------------
# 2. Fault-injection tests: 1-shot grammar-constrained envelope fallback
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_native_reply",
    [
        # Malformed JSON (unterminated / invalid syntax that repair refuses)
        _native_call("file_read", '{"path": "brief.txt"'),
        # Wrong argument type (int instead of str)
        _native_call("file_read", '{"path": 12345}'),
        # Unknown extra key forbidden by strict Pydantic schema
        _native_call("file_read", '{"path": "brief.txt", "unexpected_key": true}'),
        # Incomplete native proposal (missing finish_reason="tool_calls")
        _native_call("file_read", '{"path": "brief.txt"}', finish_reason="length"),
    ],
    ids=["malformed_json", "wrong_type", "unknown_key", "incomplete_native"],
)
def test_native_parse_or_schema_failure_recovers_via_one_shot_envelope_fallback(tmp_path, bad_native_reply):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "brief.txt").write_text("Pilot opens March 3.", encoding="utf-8")

    cfg = _make_config(tmp_path, context=24576, max_prompt_bytes=21700)
    state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
    task_id = state.create("admin", "Fallback recovery test")

    runtime = ScriptedLlama(
        cfg.endpoints["llama"],
        cfg.timeout_seconds,
        cfg.context,
        replies=[
            bad_native_reply,
            _envelope_reply("file_read", {"path": "brief.txt"}),
            Result(text="Pilot opens March 3 (brief.txt).", finish_reason="stop"),
        ],
    )
    flow = ToolFlow(cfg, state, runtime)
    reply = flow.ask(task_id, "Read brief.txt and tell me when the pilot opens.", "fast", "native", None)

    assert reply is not None
    assert "March 3" in reply.text
    # Call 0: native proposal, Call 1: 1-shot grammar-constrained envelope retry, Call 2: tool answer.
    assert len(runtime.calls) == 3
    assert "tools" in runtime.calls[0]["kwargs"]
    assert "envelope" not in runtime.calls[0]["kwargs"]
    assert runtime.calls[1]["kwargs"]["envelope"] == envelope_schema(("file_read",))
    assert "tools" not in runtime.calls[1]["kwargs"]


def test_native_happy_path_triggers_zero_retries(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "brief.txt").write_text("Pilot opens March 3.", encoding="utf-8")

    cfg = _make_config(tmp_path, context=24576, max_prompt_bytes=21700)
    state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
    task_id = state.create("admin", "Happy path test")

    runtime = ScriptedLlama(
        cfg.endpoints["llama"],
        cfg.timeout_seconds,
        cfg.context,
        replies=[
            _native_call("file_read", '{"path": "brief.txt"}'),
            Result(text="Pilot opens March 3.", finish_reason="stop"),
        ],
    )
    flow = ToolFlow(cfg, state, runtime)
    reply = flow.ask(task_id, "Read brief.txt", "fast", "native", None)

    assert reply is not None
    assert len(runtime.calls) == 2  # 1 proposal + 1 answer, 0 retries.
    assert "tools" in runtime.calls[0]["kwargs"]
    assert "envelope" not in runtime.calls[0]["kwargs"]


def test_native_fallback_retries_at_most_once_and_fails_closed(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "brief.txt").write_text("Pilot opens March 3.", encoding="utf-8")

    cfg = _make_config(tmp_path, context=24576, max_prompt_bytes=21700)
    state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
    task_id = state.create("admin", "Double failure test")

    runtime = ScriptedLlama(
        cfg.endpoints["llama"],
        cfg.timeout_seconds,
        cfg.context,
        replies=[
            _native_call("file_read", '{"path": 123}'),
            Result(text='{"action":"file_read","arguments":{"path":123}}', finish_reason="stop"),
        ],
    )
    flow = ToolFlow(cfg, state, runtime)
    with pytest.raises(ToolError) as exc_info:
        flow.ask(task_id, "Read brief.txt", "fast", "native", None)

    assert exc_info.value.code == "invalid_arguments"
    assert len(runtime.calls) == 2  # Native + exactly 1 envelope retry, no further retries.


class ToolFlowHardeningTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.sources = self.root / "sources"
        self.sources.mkdir()
        (self.sources / "brief.txt").write_text("Pilot opens March 3.", encoding="utf-8")

    def test_completed_native_accepts_colons_and_dots_in_call_id(self):
        for valid_id in ("call_1", "functions.file_read:0", "call:0.1", "chatcmpl-tool.123:0"):
            with self.subTest(call_id=valid_id):
                reply = _native_call("file_read", '{"path": "brief.txt"}', call_id=valid_id)
                cid, name, raw = completed_native(reply)
                self.assertEqual((cid, name, raw), (valid_id, "file_read", '{"path": "brief.txt"}'))

        for bad_id in ("", "call 1", "call/1", 'call"1', "call\n1", "a" * 161):
            with self.subTest(bad_id=bad_id[:20]):
                reply = _native_call("file_read", '{"path": "brief.txt"}', call_id=bad_id)
                with self.assertRaises(ToolError) as caught:
                    completed_native(reply)
                self.assertEqual(caught.exception.code, "invalid_proposal")

        # End-to-end native call with colon and dot in call_id flows into tool continuation message.
        cfg = _make_config(self.root, context=32768, max_prompt_bytes=21700)
        state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
        task_id = state.create("admin", "Native call ID test")
        runtime = ScriptedLlama(
            cfg.endpoints["llama"],
            cfg.timeout_seconds,
            cfg.context,
            replies=[
                _native_call("file_read", '{"path": "brief.txt"}', call_id="functions.file_read:0"),
                Result(text="Pilot opens March 3.", finish_reason="stop"),
            ],
        )
        flow = ToolFlow(cfg, state, runtime)
        reply = flow.ask(task_id, "Read brief.txt", "fast", "native", None)
        self.assertIn("March 3", reply.text)
        self.assertEqual(runtime.calls[1]["messages"][-1]["tool_call_id"], "functions.file_read:0")

    def test_proposal_mode_respects_deep_thinking_and_preserves_fast_determinism(self):
        cfg = _make_config(self.root, context=32768, max_prompt_bytes=21700)
        state = State(cfg.state_dir / "jarvis.sqlite3", cfg.project)
        task_id = state.create("admin", "Proposal mode test")

        # Fast mode stays deterministic temperature=0.
        fast_rt = ScriptedLlama(
            cfg.endpoints["llama"], cfg.timeout_seconds, cfg.context,
            replies=[_native_call("file_read", '{"path": "brief.txt"}'), Result(text="March 3.", finish_reason="stop")],
        )
        ToolFlow(cfg, state, fast_rt).ask(task_id, "Read brief.txt", "fast", "native", None)
        self.assertEqual(fast_rt.calls[0]["mode_name"], "fast")
        self.assertEqual(fast_rt.calls[0]["mode"].temperature, 0)

        # Deep/thinking mode safely uses thinking mode with its configured temperature.
        deep_rt = ScriptedLlama(
            cfg.endpoints["llama"], cfg.timeout_seconds, cfg.context,
            replies=[
                Result(
                    finish_reason="tool_calls",
                    reasoning_text="PRIVATE_THOUGHT",
                    reasoning_chunks=1,
                    tool_calls=[{"index": 0, "id": "functions.file_read:0", "type": "function",
                                 "function": {"name": "file_read", "arguments": '{"path": "brief.txt"}'}}],
                ),
                Result(text="March 3.", finish_reason="stop"),
            ],
        )
        ToolFlow(cfg, state, deep_rt).ask(task_id, "Read brief.txt", "deep", "native", None)
        self.assertEqual(deep_rt.calls[0]["mode_name"], "thinking")
        self.assertEqual(deep_rt.calls[0]["mode"].temperature, cfg.modes["thinking"].temperature)
        self.assertLessEqual(deep_rt.calls[0]["mode"].max_tokens, cfg.modes["thinking"].max_tokens)
        self.assertNotIn("PRIVATE_THOUGHT", json.dumps(state.history(task_id)))

        # Native thinking parse failure falls back 1-shot to deterministic fast envelope.
        fb_rt = ScriptedLlama(
            cfg.endpoints["llama"], cfg.timeout_seconds, cfg.context,
            replies=[
                _native_call("file_read", '{"path": 123}'),
                _envelope_reply("file_read", {"path": "brief.txt"}),
                Result(text="March 3.", finish_reason="stop"),
            ],
        )
        ToolFlow(cfg, state, fb_rt).ask(task_id, "Read brief.txt", "thinking", "native", None)
        self.assertEqual(fb_rt.calls[0]["mode_name"], "thinking")
        self.assertEqual(fb_rt.calls[1]["mode_name"], "fast")
        self.assertEqual(fb_rt.calls[1]["mode"].temperature, 0)

        # Config toggle tools.proposal_mode = "fast" overrides Deep turns; "thinking" overrides fast turns.
        forced_fast_cfg = replace(cfg, tools={**cfg.tools, "proposal_mode": "fast"})
        ff_rt = ScriptedLlama(
            forced_fast_cfg.endpoints["llama"], forced_fast_cfg.timeout_seconds, forced_fast_cfg.context,
            replies=[_native_call("file_read", '{"path": "brief.txt"}'), Result(text="March 3.", finish_reason="stop")],
        )
        ToolFlow(forced_fast_cfg, state, ff_rt).ask(task_id, "Read brief.txt", "deep", "native", None)
        self.assertEqual(ff_rt.calls[0]["mode_name"], "fast")
        self.assertEqual(ff_rt.calls[0]["mode"].temperature, 0)

        forced_think_cfg = replace(cfg, tools={**cfg.tools, "proposal_mode": "thinking"})
        ft_rt = ScriptedLlama(
            forced_think_cfg.endpoints["llama"], forced_think_cfg.timeout_seconds, forced_think_cfg.context,
            replies=[_native_call("file_read", '{"path": "brief.txt"}'), Result(text="March 3.", finish_reason="stop")],
        )
        ToolFlow(forced_think_cfg, state, ft_rt).ask(task_id, "Read brief.txt", "fast", "native", None)
        self.assertEqual(ft_rt.calls[0]["mode_name"], "thinking")

        bad_cfg = replace(cfg, tools={**cfg.tools, "proposal_mode": "invalid"})
        with self.assertRaises(JarvisError):
            ToolFlow(bad_cfg, state, None)
        bad_plan_cfg = replace(cfg, tools={**cfg.tools, "plan_mode": "invalid"})
        with self.assertRaises(JarvisError):
            ToolFlow(bad_plan_cfg, state, None)
