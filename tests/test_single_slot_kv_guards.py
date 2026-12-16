"""Integration and unit tests for Task 1 single-slot (--parallel 1) KV cache guards."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from jarvis.config import Config, Mode
from jarvis.decisions import CONFLICT
from jarvis.memory import Memory, new_prompt_session
from jarvis.memory_suggest import IDLE_FLUSH_SECONDS, MemorySuggester
from jarvis.runtime import Result, make_runtime
from jarvis.runtime_controller import RuntimeController
from jarvis.server_key import ServerKey
from jarvis.state import State
from jarvis.turns import Turns
from tests.baseline import fixture_config


NON_FACT_QA_TURNS = (
    "What is the capital of France?",
    "How does binary search work in Python?",
    "Explain the difference between TCP and UDP.",
    "Can you convert 100 kilometers to miles?",
    "What are the main HTTP status codes?",
    "How do I sort a list of dictionaries by key?",
    "Summarize the water cycle in three sentences.",
    "What causes a rainbow to form after rain?",
    "Give me three examples of irregular English verbs.",
    "How does garbage collection work in managed runtimes?",
    "What is the time complexity of quicksort on average?",
    "Translate good evening into Spanish and German.",
    "Why do leaves change color in autumn?",
    "What is the formula for compound interest?",
    "How do SQL inner joins differ from left joins?",
    "Explain what a hash collision is in simple terms.",
    "List five prime numbers greater than fifty.",
    "What does the acronym DNS stand for?",
    "How many bytes are in a kilobyte versus a kibibyte?",
    "Could you help me figure out how onboarding steps fit together for new contractors?",
)

FACT_TURN = "Our project is called Quillmoor and I prefer short replies without bullet lists."


def _facts_json(*items):
    return json.dumps({"facts": [dict(zip(("key", "value", "quote", "replaces"), item)) for item in items]})


class _RecordingLlamaServer:
    """Loopback fake llama-server that counts /props and /v1/chat/completions calls."""

    def __init__(self, *, required_key: str | None = None, fail_next_post: bool = False):
        self.required_key = required_key
        self.fail_next_post = fail_next_post
        self.props_calls = 0
        self.chat_bodies: list[dict] = []
        self.lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/props":
                    self.send_response(404)
                    self.end_headers()
                    return
                with parent.lock:
                    parent.props_calls += 1
                    expected = parent.required_key
                if expected is not None and self.headers.get("Authorization") != f"Bearer {expected}":
                    self.send_response(401)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"model_alias": "fixture-model", "total_slots": 1}).encode("utf-8"))

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent.lock:
                    parent.chat_bodies.append(body)
                    should_fail = parent.fail_next_post
                    if should_fail:
                        parent.fail_next_post = False
                if should_fail:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b'{"error": "simulated crash"}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if body.get("logprobs"):
                    top = [
                        {"token": "B", "logprob": math.log(CONFLICT)},
                        {"token": "A", "logprob": math.log(1.0 - CONFLICT)},
                    ]
                    chunk = {
                        "choices": [{
                            "index": 0,
                            "delta": {"content": "B"},
                            "finish_reason": None,
                            "logprobs": {"content": [{"token": "B", "logprob": top[0]["logprob"], "top_logprobs": top}]},
                        }]
                    }
                    end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
                else:
                    chunk = {"choices": [{"index": 0, "delta": {"content": "Short answer."}, "finish_reason": None}]}
                    end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
                for part in (json.dumps(chunk), json.dumps(end), "[DONE]"):
                    self.wfile.write(f"data: {part}\n\n".encode("utf-8"))

            def log_message(self, *_args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def port(self) -> int:
        return self.httpd.server_port

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def test_twenty_non_fact_turns_zero_memory_calls_single_props_and_zero_hot_path_choose(tmp_path):
    """Across 20 non-fact Q&A turns: 0 memory_suggest LLM calls, <= 1 GET /props, 0 Llama.choose() calls."""
    assert len(NON_FACT_QA_TURNS) == 20
    new_prompt_session()
    server = _RecordingLlamaServer(required_key="launch-key-1")
    try:
        cfg = Config.load(fixture_config(tmp_path, server.url))
        ServerKey(cfg.state_dir, server.port).publish("launch-key-1")
        state = State(cfg.state_dir / "state.db", cfg.project)
        task_id = state.create("admin", "QA session")
        runtime = make_runtime(cfg, "llama")
        choose_calls = []
        orig_choose = runtime.choose

        def tracked_choose(*args, **kwargs):
            choose_calls.append(args)
            return orig_choose(*args, **kwargs)

        runtime.choose = tracked_choose
        turns = Turns(cfg, state, runtime)
        suggester = MemorySuggester(idle_seconds=0.05)

        for prompt in NON_FACT_QA_TURNS:
            suggester.cancel()
            result = turns.ask(task_id, prompt, mode="auto", tool_mode="off", online=False)
            assert result.usable
            suggester.schedule(turns, task_id, prompt, result)

        # Even forcing flush/shutdown after all 20 non-fact turns triggers 0 extraction calls.
        suggester.shutdown(timeout=2.0)

        assert server.props_calls == 1
        assert len(server.chat_bodies) == 20
        assert choose_calls == []
        assert all(not body.get("logprobs") for body in server.chat_bodies)
        assert suggester.pending_count == 0
    finally:
        server.close()


def test_confirm_server_cache_invalidates_on_key_change_and_runtime_error(tmp_path):
    """confirm_server() reuses cached result for unchanged key, and re-verifies on key change or error."""
    server = _RecordingLlamaServer(required_key="key-alpha")
    try:
        cfg = Config.load(fixture_config(tmp_path, server.url))
        key_store = ServerKey(cfg.state_dir, server.port)
        key_store.publish("key-alpha")
        runtime = make_runtime(cfg, "llama")
        mode = Mode(max_tokens=32, temperature=0.0, top_p=1.0, top_k=0)

        # Two requests with unchanged key -> 1 /props call.
        runtime.generate([{"role": "user", "content": "Hello"}], "fast", mode)
        runtime.generate([{"role": "user", "content": "Again"}], "fast", mode)
        assert server.props_calls == 1

        # Rotate ServerKey -> cache misses and re-verifies /props.
        server.required_key = "key-beta"
        key_store.publish("key-beta")
        runtime.generate([{"role": "user", "content": "After rotate"}], "fast", mode)
        assert server.props_calls == 2

        # Next request with the same rotated key reuses cache.
        runtime.generate([{"role": "user", "content": "Still beta"}], "fast", mode)
        assert server.props_calls == 2

        # Runtime/HTTP error invalidates cache so next request re-verifies /props.
        server.fail_next_post = True
        with pytest.raises(Exception):
            runtime.generate([{"role": "user", "content": "Trigger failure"}], "fast", mode)
        runtime.generate([{"role": "user", "content": "After recovery"}], "fast", mode)
        assert server.props_calls == 3
    finally:
        server.close()


class _FakeSuggestRuntime:
    def __init__(self, response_text: str, *, delay_event: threading.Event | None = None,
                 started_event: threading.Event | None = None):
        self.response_text = response_text
        self.delay_event = delay_event
        self.started_event = started_event
        self.generate_calls = []
        self.choose_calls = []

    def generate(self, messages, mode_name, mode, on_text=None, *, cancel=None, **kwargs):
        self.generate_calls.append({"messages": messages, "mode_name": mode_name, "mode": mode, **kwargs})
        if self.started_event is not None:
            self.started_event.set()
        if self.delay_event is not None:
            self.delay_event.wait(5.0)
        canceled = bool(cancel is not None and cancel.is_set())
        return Result(text=self.response_text, finish_reason="stop", canceled=canceled)

    def choose(self, prompt, letters, *, cancel=None):
        self.choose_calls.append(prompt)
        return {"A": 1.0 - CONFLICT, "B": CONFLICT}


def _saved_turn(state, text=FACT_TURN):
    """A chat with the user's turn saved, as the app saves it before scheduling suggestions."""
    task_id = state.create("admin", "Chat")
    with state.transaction("BEGIN IMMEDIATE") as db:
        db.execute("INSERT INTO turns(task_id,generation,user_text,final_text) VALUES(?,1,?,'Noted.')",
                   (task_id, text))
    return task_id


def _suggest_cfg():
    return SimpleNamespace(
        modes={"fast": Mode(max_tokens=1024, temperature=0.7, top_p=0.9, top_k=40)},
        memory={"suggestions": True},
        decisions={"memory_conflicts": True},
    )


def test_fact_turn_deferred_until_conversation_switch_and_keeps_conflict_check(tmp_path):
    """Eligible turns do not run immediately; conversation switch flushes them and preserves decisions.conflict()."""
    new_prompt_session()
    state = State(tmp_path / "state.db", "demo")
    Memory(state).edit("preference.tone", "Prefers long detailed replies with bullet lists.", "user edit")
    runtime = _FakeSuggestRuntime(
        _facts_json(("preference.style", "Prefers short replies without bullet lists.",
                     "I prefer short replies without bullet lists", None))
    )
    turns = SimpleNamespace(config=_suggest_cfg(), state=state, runtime=runtime, last_turn_untrusted=True)
    chat = _saved_turn(state)
    suggester = MemorySuggester(idle_seconds=IDLE_FLUSH_SECONDS)

    suggester.schedule(turns, chat, FACT_TURN, Result(text="Got it.", finish_reason="stop"))
    assert runtime.generate_calls == []
    assert suggester.pending_count == 1

    thread = suggester.on_conversation_switch(2)
    assert thread is not None
    thread.join(5.0)
    assert len(runtime.generate_calls) == 1
    assert len(runtime.choose_calls) == 1  # decisions.conflict() still runs during deferred extraction.
    pending = Memory(state).pending()
    assert len(pending) == 1
    assert pending[0]["conflicts"] == [{"key": "preference.tone",
                                        "value": "Prefers long detailed replies with bullet lists."}]


def test_fact_turn_flushes_on_idle_timeout_and_cancels_when_new_turn_starts(tmp_path):
    """Idle timer flushes queued turns after timeout, unless canceled by a new turn starting first."""
    new_prompt_session()
    state = State(tmp_path / "state.db", "demo")
    runtime = _FakeSuggestRuntime(
        _facts_json(("project.name", "The project is called Quillmoor.", "Our project is called Quillmoor", None))
    )
    turns = SimpleNamespace(config=_suggest_cfg(), state=state, runtime=runtime, last_turn_untrusted=True)
    chat = _saved_turn(state)

    # Case 1: New turn starts before idle timeout -> timer is canceled and does NOT fire.
    suggester = MemorySuggester(idle_seconds=0.12)
    suggester.schedule(turns, chat, FACT_TURN, Result(text="Understood.", finish_reason="stop"))
    suggester.cancel()
    time.sleep(0.22)
    assert runtime.generate_calls == []

    # Case 2: Idle timeout elapses without interruption -> flushes automatically.
    suggester2 = MemorySuggester(idle_seconds=0.06)
    done = threading.Event()
    suggester2.listeners.append(lambda _staged: done.set())
    suggester2.schedule(turns, chat, FACT_TURN, Result(text="Understood.", finish_reason="stop"))
    assert runtime.generate_calls == []
    assert done.wait(2.0)
    assert len(runtime.generate_calls) == 1


def test_fact_turn_flushes_on_clean_controller_shutdown(tmp_path):
    """RuntimeController.shutdown() flushes queued eligible turns cleanly."""
    new_prompt_session()
    state = State(tmp_path / "state.db", "demo")
    runtime = _FakeSuggestRuntime(
        _facts_json(("project.name", "The project is called Quillmoor.", "Our project is called Quillmoor", None))
    )
    turns = SimpleNamespace(config=_suggest_cfg(), state=state, runtime=runtime, last_turn_untrusted=True)
    chat = _saved_turn(state)
    controller = RuntimeController(lambda _event: None, state=state)
    controller.memory_suggester.schedule(turns, chat, FACT_TURN, Result(text="Noted.", finish_reason="stop"))
    assert runtime.generate_calls == []

    controller.shutdown(timeout=5.0)
    assert len(runtime.generate_calls) == 1
    assert [row["key"] for row in Memory(state).pending()] == ["project.name"]
