"""Decisions the main model makes: how they are asked, what they change, and that the rules stand without an answer."""

from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
from types import SimpleNamespace

import pytest

from jarvis.config import Config, JarvisError
from jarvis.decisions import CONFLICT, DEEP, DOCUMENTS, Decisions
from jarvis.memory import Memory, capture, new_prompt_session
from jarvis.routing import _apply_decisions, classify_request
from jarvis.runtime import make_runtime
from jarvis.state import State
from tests.baseline import fixture_config


UNCLEAR = "Could you help me figure out how the onboarding steps fit together for new contractors?"


class Chooser:
    """Answers each decision with the next share for option B."""

    def __init__(self, *shares):
        self.shares, self.prompts = list(shares), []

    def choose(self, prompt, letters, *, cancel=None):
        self.prompts.append(prompt)
        share = self.shares.pop(0)
        if isinstance(share, Exception):
            raise share
        return share if share is None or isinstance(share, dict) else {"A": 1 - share, "B": share}


def route(runtime, **options):
    return classify_request(UNCLEAR, decisions=Decisions(runtime), **options)


def test_clear_requests_ask_nothing():
    runtime = Chooser()
    assert classify_request("hello", decisions=Decisions(runtime)).main_model_used is False
    assert runtime.prompts == []


def test_a_category_a_rule_chose_is_never_replaced():
    runtime = Chooser()
    chosen = replace(classify_request(UNCLEAR), category="workspace", confidence=0.5)
    assert _apply_decisions(chosen, UNCLEAR, forced_runtime=None, knowledge_matches=True,
                            decisions=Decisions(runtime)) is chosen and runtime.prompts == []


def test_the_model_settles_the_mode():
    deep = route(Chooser(DEEP))
    assert (deep.category, deep.resolved_mode, deep.main_model_used) == ("complex_reasoning", "thinking", True)
    quick = route(Chooser(DEEP - 0.01))
    assert (quick.category, quick.resolved_mode) == ("quick_conversational", "fast")


def test_documents_are_asked_about_only_when_one_matches():
    runtime = Chooser(DOCUMENTS)
    found = route(runtime, knowledge_available=True, knowledge_matches=True)
    assert found.use_knowledge and found.category == "knowledge_grounded_qa" and len(runtime.prompts) == 1
    runtime = Chooser(0.1)
    assert not route(runtime, knowledge_available=True, knowledge_matches=False).use_knowledge
    assert "saved documents" not in runtime.prompts[0]


def test_a_mode_the_user_chose_is_kept():
    runtime = Chooser()
    assert route(runtime, interaction_mode="fast").resolved_mode == "fast" and runtime.prompts == []


@pytest.mark.parametrize("answer", [None, {}, {"A": 0.1, "B": 0.2}, JarvisError("busy"), OSError("stopped")])
def test_without_an_answer_the_rules_stand(answer):
    assert route(Chooser(answer)) == classify_request(UNCLEAR)


def test_a_canceled_turn_asks_nothing():
    cancel, runtime = threading.Event(), Chooser()
    cancel.set()
    assert Decisions(runtime, cancel=cancel).deep("x") is None and runtime.prompts == []


def test_settings_and_backends_without_probabilities_turn_decisions_off():
    config = SimpleNamespace(decisions={"routing": False})
    assert Decisions.of(config, "routing", Chooser()) is None
    assert Decisions.of(config, "memory_conflicts", Chooser()) is not None
    assert Decisions.of(config, "memory_conflicts", object()) is None


def test_contradicted_facts_are_flagged_and_a_stopped_model_is_asked_once(tmp_path):
    new_prompt_session()
    memory = Memory(State(tmp_path / "state.db", "demo"))
    memory.edit("preference.tone", "Prefers a formal tone.", "user edit")
    memory.edit("preference.length", "Prefers short replies.", "user edit")
    runtime = Chooser(CONFLICT - 0.01, CONFLICT)
    with memory.state.transaction("BEGIN IMMEDIATE") as db:
        episode = capture(db, "turn", "1", "I prefer casual replies.")
    staged = memory.propose_fact("preference.style", "Prefers casual replies.", episode, decisions=Decisions(runtime))
    assert staged["status"] == "pending" and len(staged["possible_conflicts"]) == len(runtime.prompts) - 1 == 1
    stopped = Chooser(OSError("stopped"))
    assert memory.check_conflicts("preference.style", "Prefers casual replies.", Decisions(stopped)) == []
    assert len(stopped.prompts) == 1


def test_llama_reads_the_probabilities_of_the_letters(tmp_path):
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # /props, which Jarvis reads before it sends a prompt.
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"model_alias": "fixture"}')

        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            top = [{"token": token, "logprob": math.log(share)} for token, share in
                   (("B", 0.6), (" B", 0.1), ("A", 0.2), ("The", 0.1))]
            chunk = {"choices": [{"index": 0, "delta": {"content": "B"}, "finish_reason": None,
                                  "logprobs": {"content": [{"token": "B", "logprob": top[0]["logprob"],
                                                            "top_logprobs": top}]}}]}
            end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in (json.dumps(chunk), json.dumps(end), "[DONE]"):
                self.wfile.write(f"data: {part}\n\n".encode())

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        config = Config.load(fixture_config(tmp_path, f"http://127.0.0.1:{server.server_port}"))
        shares = make_runtime(config, "llama").choose("Pick one.", "AB")
        assert Decisions(make_runtime(config, "ollama")).deep("x") is None  # Ollama gives no probabilities.
    finally:
        server.shutdown()
        server.server_close()
    assert shares == pytest.approx({"A": 0.2, "B": 0.7})
    assert len(bodies) == 1 and bodies[0]["max_tokens"] == 1 and bodies[0]["logprobs"] is True
    assert bodies[0]["grammar"] == 'root ::= "A" | "B"'


def test_llama_choose_sends_grammar_and_renormalizes_pre_and_post_sampling_probs(tmp_path):
    bodies = []
    responses = [
        # Pre-grammar top_logprobs: combined A+B mass is 0.70 (< 0.99), with 0.30 on non-option tokens.
        [
            {"token": "B", "logprob": math.log(0.56)},
            {"token": "The", "logprob": math.log(0.20)},
            {"token": "A", "logprob": math.log(0.14)},
            {"token": "Yes", "logprob": math.log(0.10)},
        ],
        # post_sampling_probs-style response: only A and B have non-zero mass (others null/masked).
        [
            {"token": "B", "logprob": math.log(0.96)},
            {"token": "A", "logprob": math.log(0.04)},
            {"token": "The", "logprob": None},
        ],
        # Pre-grammar top_logprobs below MIN_OPTION_SHARE (0.40 < 0.50) -> Decisions returns None.
        [
            {"token": "The", "logprob": math.log(0.60)},
            {"token": "B", "logprob": math.log(0.30)},
            {"token": "A", "logprob": math.log(0.10)},
        ],
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"model_alias": "fixture"}')

        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            top = responses.pop(0)
            chunk = {"choices": [{"index": 0, "delta": {"content": "B"}, "finish_reason": None,
                                  "logprobs": {"content": [{"token": "B", "logprob": top[0]["logprob"],
                                                            "top_logprobs": top}]}}]}
            end = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for part in (json.dumps(chunk), json.dumps(end), "[DONE]"):
                self.wfile.write(f"data: {part}\n\n".encode())

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        config = Config.load(fixture_config(tmp_path, f"http://127.0.0.1:{server.server_port}"))
        runtime = make_runtime(config, "llama")
        decisions = Decisions(runtime)
        pre_grammar_prob = decisions.deep("Evaluate these two rollout plans.")
        post_sampling_prob = decisions.deep("Evaluate these two rollout plans.")
        low_mass_prob = decisions.deep("Evaluate these two rollout plans.")
    finally:
        server.shutdown()
        server.server_close()

    assert len(bodies) == 3
    for body in bodies:
        assert body["grammar"] == 'root ::= "A" | "B"'
        assert body["logprobs"] is True
        assert body["max_tokens"] == 1
    assert pre_grammar_prob == pytest.approx(0.56 / (0.56 + 0.14))
    assert post_sampling_prob == pytest.approx(0.96)
    assert low_mass_prob is None


def test_single_slot_parallel_skips_hot_path_decisions_and_uses_knowledge_match():
    runtime = Chooser(DOCUMENTS, DEEP)
    matched = classify_request(
        UNCLEAR,
        knowledge_available=True,
        knowledge_matches=True,
        decisions=Decisions(runtime),
        parallel=1,
    )
    assert matched.category == "knowledge_grounded_qa"
    assert matched.use_knowledge is True
    assert matched.reason == "knowledge_match"
    assert matched.main_model_used is False
    assert runtime.prompts == []

    unmatched = classify_request(
        UNCLEAR,
        knowledge_available=True,
        knowledge_matches=False,
        decisions=Decisions(runtime),
        parallel=1,
    )
    assert unmatched.category == "quick_conversational"
    assert unmatched.resolved_mode == "fast"
    assert unmatched.main_model_used is False
    assert runtime.prompts == []
