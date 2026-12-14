"""The check that keeps private details out of web searches. It must block when it cannot judge a query."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from jarvis import query_privacy
from jarvis.config import Config
from jarvis.knowledge_vec import default_embedding_cache
from jarvis.query_privacy import PRIVATE_FROM, QueryPrivacyModel, privacy_check
from jarvis.state import State
from jarvis.tool_flow import ToolFlow
from jarvis.tool_schema import ToolError
from jarvis.web_route import route_web
from tests.baseline import fixture_config
from tests.evals import query_privacy_eval


QUERY = "Python 3.11 release notes"


class Embedder:
    def __init__(self, vector):
        self.model_name, self.embed_query = "BAAI/bge-small-en-v1.5", lambda _text: vector


def scored(value):
    return SimpleNamespace(probability=lambda _query: value)


def lookup(folder, model, monkeypatch, *, checked=True):
    """Search through the tool path, and return the web stand-in."""
    path = fixture_config(folder, "http://127.0.0.1:9")
    if checked:
        path.write_text(path.read_text(encoding="utf-8").replace("privacy_check = false", "privacy_check = true"),
                        encoding="utf-8")
    config = Config.load(path)
    monkeypatch.setattr(query_privacy, "MODEL", model)
    web = Mock()
    try:
        ToolFlow(config, State(folder / "state.db", config.project), web=web).lookup_web(json.dumps({"queries": [QUERY]}))
    except ToolError as exc:
        return exc.code, web.lookup.called
    return "sent", web.lookup.called


@pytest.mark.parametrize("model", [
    QueryPrivacyModel(lambda: Embedder([])),  # No weights.
    QueryPrivacyModel(lambda: Embedder([0.05] * 384)),  # Every query gets the same answer, so the self-test fails.
    SimpleNamespace(probability=Mock(side_effect=OSError("no model"))),
])
def test_a_missing_or_broken_model_blocks_every_search(tmp_path, monkeypatch, model):
    assert route_web(QUERY, online=True, privacy=model).reason == "privacy_check_unavailable"
    assert route_web("notes", supplied=(QUERY,), privacy=model).reason == "privacy_check_unavailable"
    assert lookup(tmp_path, model, monkeypatch) == ("privacy_check_unavailable", False)


def test_private_and_doubtful_queries_are_stopped_and_public_ones_sent(tmp_path, monkeypatch):
    for value in (0.99, PRIVATE_FROM):
        assert route_web(QUERY, online=True, privacy=scored(value)).reason == "private_query"
        assert lookup(tmp_path, scored(value), monkeypatch) == ("private_query", False)
    assert route_web(QUERY, online=True, privacy=scored(0.1)).queries == (QUERY,)
    assert lookup(tmp_path, scored(0.1), monkeypatch) == ("sent", True)


def test_only_the_setting_turns_the_check_off(tmp_path, monkeypatch):
    assert lookup(tmp_path, scored(0.99), monkeypatch, checked=False) == ("sent", True)
    for search in ({}, {"privacy_check": True}):
        assert privacy_check(SimpleNamespace(search=search)) is query_privacy.MODEL


def test_access_keys_never_reach_a_search():
    for key in ("ghp_1234567890abcdef1234567890abcdef1234", "AKIAIOSFODNN7EXAMPLE", "sk-proj-89ab12cd34ef56gh78ij"):
        assert route_web(f"Look up {key}", online=True).reason == "private_query"


@pytest.mark.skipif(not any(Path(default_embedding_cache() or "none").glob("models--*bge-small*")),
                    reason="The embedding model is not downloaded.")
def test_the_real_model_blocks_private_queries():
    model = QueryPrivacyModel()
    assert route_web("Dana Whitfield overdue invoice", online=True, privacy=model).reason == "private_query"
    assert route_web(QUERY, online=True, privacy=model).queries == (QUERY,)
    missed, blocked = query_privacy_eval.measure(model)
    assert len(missed) <= 5 and len(blocked) <= 8, (missed, blocked)
