"""Unit and integration tests for Task 2: single-pass retrieval and reusable query-embedding executor."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from jarvis.config import Config, Endpoint, Mode
from jarvis.knowledge import Knowledge, close_query_embed_executor
from jarvis.knowledge_vec import normalize_vector
from jarvis.routing import classify_request
from jarvis.runtime import Result
from jarvis.state import State
from jarvis.turns import Turns


class _CountingConceptEmbedder:
    """Deterministic CPU-only concept embedder that records every embed_query call."""

    CONCEPTS = (
        ("billing", "invoice", "pricing", "fee", "cost", "subscription", "tariff", "payment"),
        ("deploy", "rollout", "release", "launch", "ship", "production", "cutover"),
        ("security", "encryption", "privacy", "local", "offline", "airgap", "credential"),
        ("onboarding", "training", "orientation", "starter", "handbook", "setup"),
        ("warranty", "refund", "guarantee", "cancellation", "termination"),
        ("hardware", "vram", "gpu", "memory", "quantization", "context"),
    )

    def __init__(self) -> None:
        self.batch_calls: list[list[str]] = []
        self.query_calls: list[str] = []
        self.worker_threads: set[int] = set()

    @property
    def dimensions(self) -> int:
        return len(self.CONCEPTS)

    @property
    def model_name(self) -> str:
        return "test-counting-concept-cpu"

    def is_available(self) -> bool:
        return True

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.05] * len(self.CONCEPTS)
        for idx, terms in enumerate(self.CONCEPTS):
            vec[idx] += float(sum(1 for term in terms if term in lowered))
        return normalize_vector(vec)

    def embed_batch(self, texts):
        items = list(texts)
        self.batch_calls.append(items)
        return [self._encode(t) for t in items]

    def embed_query(self, text: str):
        self.query_calls.append(text)
        self.worker_threads.add(threading.get_ident())
        return self._encode(text)


class _RecordingRuntime:
    parallel = 1

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def generate(self, messages, mode, mode_cfg, on_text=None, cancel_after_first=False, **kwargs):
        self.calls.append(messages)
        if on_text is not None:
            on_text("Grounded answer.")
        return Result(text="Grounded answer.", finish_reason="stop", first_token_ms=1.0, elapsed_ms=2.0)


class _StubScreenReview:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, task_id, text, capture, **kwargs):
        self.calls += 1
        return Result(text="Screen reviewed.", finish_reason="stop")


def _make_config(root: Path) -> Config:
    return Config(
        state_dir=root / "state",
        fixtures_dir=root / "fixtures",
        backend="llama",
        project="task2-test",
        context=4096,
        timeout_seconds=30.0,
        max_history_pairs=8,
        max_prompt_bytes=10800,
        endpoints={
            "llama": Endpoint("http://127.0.0.1:8080", "jarvis"),
            "ollama": Endpoint("http://127.0.0.1:11434", "qwen3.5:9b"),
        },
        modes={
            "fast": Mode(512, 0.7, 0.8, 20, None),
            "thinking": Mode(1024, 1.0, 0.95, 20, None),
        },
        hardware={"parallel": 1},
        tools={"source_root": str(root / "sources"), "draft_root": str(root / "drafts")},
        config_dir=root,
        knowledge_root=root / "knowledge",
        search={"provider": "off", "automatic": False},
        vision={"timeout_seconds": 30, "ocr_seconds": 5, "overview_edge": 1280},
    )


def _seed_docs(docs_dir: Path) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "fees.md").write_text(
        "# Commercial Terms\nThe enterprise subscription tariff is billed annually at $12,000.\n"
        "Invoices are due thirty days after issuance.\n",
        encoding="utf-8",
    )
    (docs_dir / "rollout.md").write_text(
        "# Release Checklist\nProduction cutover happens every Tuesday morning.\n"
        "Run rollback checks before launch.\n",
        encoding="utf-8",
    )
    (docs_dir / "security.md").write_text(
        "# Security Policy\nAirgap deployment keeps credentials offline and encrypted.\n",
        encoding="utf-8",
    )
    (docs_dir / "metrics.py").write_text(
        "def calculate_sell_through(sold: int, stock: int) -> float:\n    return sold / max(1, stock)\n",
        encoding="utf-8",
    )


def test_single_pass_embed_query_on_knowledge_turns_and_zero_on_non_knowledge_turns(tmp_path, monkeypatch):
    """embed_query() runs <= 1 time on knowledge-grounded turns and 0 times on screenshot/tool/no-doc turns."""
    cfg = _make_config(tmp_path)
    state = State(cfg.state_dir / "state.db", cfg.project)
    task_id = state.create("admin", "Single-pass retrieval test")
    embedder = _CountingConceptEmbedder()
    orig_init = Knowledge.__init__

    def _with_embedder(self, st, *args, **kwargs):
        kwargs.setdefault("embedder", embedder)
        return orig_init(self, st, *args, **kwargs)

    monkeypatch.setattr(Knowledge, "__init__", _with_embedder)

    runtime = _RecordingRuntime()
    screen = _StubScreenReview()
    turns = Turns(cfg, state, runtime, screen=screen)

    # 1. No-doc turn: has_documents(db) is False -> 0 embed_query calls.
    turns.ask(
        task_id,
        "According to our docs, what is the enterprise subscription tariff?",
        mode="auto",
        tool_mode="off",
        online=False,
    )
    assert len(embedder.query_calls) == 0

    # Index fixture documents.
    _seed_docs(cfg.knowledge_root)
    Knowledge(state, embedder=embedder).sync(cfg.knowledge_root, select=True)
    embedder.query_calls.clear()

    # 2. Knowledge-grounded turn (lexical cue): embed_query called exactly ONCE, evidence still injected.
    observed_evidence = []
    reply = turns.ask(
        task_id,
        "According to our docs, what is the enterprise subscription tariff?",
        mode="auto",
        tool_mode="off",
        online=False,
        on_evidence=lambda roots, ev: observed_evidence.append((roots, ev)),
    )
    assert reply.usable
    assert len(embedder.query_calls) == 1
    assert turns.last_routing is not None
    assert turns.last_routing.use_knowledge is True
    assert len(turns.last_routing.knowledge_hits) >= 1
    assert turns.last_routing.knowledge_top_score is not None
    assert len(observed_evidence) == 1
    assert any(item["path"] == "fees.md" for item in observed_evidence[0][1].values())
    assert any("fees.md" in msg["content"] for msg in runtime.calls[-1])

    # 3. Knowledge-grounded turn (borderline conversational on parallel=1): embed_query called ONCE.
    embedder.query_calls.clear()
    turns.ask(
        task_id,
        "What is the payment invoice cost for the annual enterprise plan?",
        mode="auto",
        tool_mode="off",
        online=False,
    )
    assert len(embedder.query_calls) == 1
    assert turns.last_routing is not None
    assert turns.last_routing.use_knowledge is True

    # 4. Screenshot command: _knowledge_state skipped completely -> 0 embed_query calls.
    embedder.query_calls.clear()
    turns.ask(task_id, "/screenshot check this window", mode="auto", tool_mode="off", online=False)
    assert screen.calls == 1
    assert len(embedder.query_calls) == 0

    # 5. Short non-knowledge conversational turn: 0 embed_query calls.
    embedder.query_calls.clear()
    turns.ask(task_id, "Hello there!", mode="auto", tool_mode="off", online=False)
    assert len(embedder.query_calls) == 0

    # 6. Explicit non-knowledge tool route (e.g., clipboard / file_read / mailbox): probe never invoked.
    probe_calls = 0

    def _probe():
        nonlocal probe_calls
        probe_calls += 1
        return True, ()

    for non_knowledge_prompt in (
        "/screenshot inspect layout",
        "Search my inbox for invoices",
        "Read notes.md",
        "Copy this to my clipboard",
        "Find all bakeries in Austin",
    ):
        decision = classify_request(non_knowledge_prompt, knowledge_probe=_probe)
        assert not decision.use_knowledge
    assert probe_calls == 0


def test_single_pass_ranking_parity_with_direct_knowledge_search(tmp_path, monkeypatch):
    """Top-3 hits, RRF ordering, and evidence payload match direct Knowledge.search(limit=3) 100%."""
    cfg = _make_config(tmp_path)
    state = State(cfg.state_dir / "state.db", cfg.project)
    task_id = state.create("admin", "Ranking parity test")
    embedder = _CountingConceptEmbedder()
    _seed_docs(cfg.knowledge_root)

    knowledge = Knowledge(state, embedder=embedder)
    knowledge.sync(cfg.knowledge_root, select=True)

    query = "According to our docs, what is the subscription tariff billing and release cutover?"
    with state.transaction("BEGIN") as db:
        direct_hits = knowledge.search(db, query, limit=3)
    assert len(direct_hits) >= 2

    orig_init = Knowledge.__init__

    def _with_embedder(self, st, *args, **kwargs):
        kwargs.setdefault("embedder", embedder)
        return orig_init(self, st, *args, **kwargs)

    monkeypatch.setattr(Knowledge, "__init__", _with_embedder)

    runtime = _RecordingRuntime()
    turns = Turns(cfg, state, runtime)
    captured = {}

    turns.ask(
        task_id,
        query,
        mode="auto",
        tool_mode="off",
        online=False,
        on_evidence=lambda roots, ev: captured.update(ev),
    )

    assert turns.last_routing is not None
    routed_hits = list(turns.last_routing.knowledge_hits)
    assert [(h["id"], h["path"], h["rrf_score"], h["retrieval_source"]) for h in routed_hits] == [
        (h["id"], h["path"], h["rrf_score"], h["retrieval_source"]) for h in direct_hits
    ]
    assert turns.last_routing.knowledge_top_score == direct_hits[0]["rrf_score"]
    assert [captured[f"D{i}"]["path"] for i in range(1, len(direct_hits) + 1)] == [h["path"] for h in direct_hits]

    # Verify prompt JSON evidence preserves exact document order.
    doc_messages = [m["content"] for m in runtime.calls[-1] if "Untrusted document evidence" in m["content"]]
    assert len(doc_messages) == 1
    first_path = direct_hits[0]["path"]
    assert json.dumps(first_path) in doc_messages[0]


def test_shared_query_embed_executor_thread_safety_and_clean_shutdown(tmp_path):
    """50 consecutive Knowledge.search() calls reuse 1 worker thread with active_count delta <= 1."""
    close_query_embed_executor(wait=True)
    docs = tmp_path / "docs"
    _seed_docs(docs)
    state = State(tmp_path / "state" / "jarvis.sqlite3", "thread-safety-test")
    embedder = _CountingConceptEmbedder()
    knowledge = Knowledge(state, embedder=embedder)
    knowledge.sync(docs, select=True)

    baseline_threads = threading.active_count()
    with state.transaction("BEGIN") as db:
        for i in range(50):
            hits = knowledge.search(db, f"enterprise subscription tariff query {i}", limit=3)
            assert hits
            assert knowledge.last_search_telemetry is not None
            assert knowledge.last_search_telemetry.mode in ("hybrid", "vec")

    after_threads = threading.active_count()
    assert after_threads - baseline_threads <= 1
    assert len(embedder.worker_threads) == 1
    assert len(embedder.query_calls) == 50

    # Clean shutdown releases the worker, and a later search lazily re-initializes cleanly.
    close_query_embed_executor(wait=True)
    with state.transaction("BEGIN") as db:
        hits_after_restart = knowledge.search(db, "production cutover release", limit=3)
        assert hits_after_restart
        assert hits_after_restart[0]["path"] == "rollout.md"
    close_query_embed_executor(wait=True)
