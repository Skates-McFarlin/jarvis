"""The Knowledge and Memory panel's data: index status, search results, memory flags and folder syncs."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from jarvis.knowledge import Knowledge
from jarvis.memory import Memory
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.state import State
from jarvis.ui.knowledge_workspace_model import (
    load_knowledge_status_and_docs,
    load_memory_records,
    run_knowledge_search,
)


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_index_status_search_provenance_and_outdated_root(tmp_path: Path) -> None:
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    docs = tmp_path / "project_docs"
    docs.mkdir()
    (docs / "architecture.md").write_text(
        "# Architecture Overview\n\nJarvis uses SQLite FTS5 for deterministic local retrieval.\n", encoding="utf-8")
    (docs / "notes.txt").write_text("Release checklist.\n", encoding="utf-8")
    (docs / "unsupported.bin").write_bytes(b"\x00\x01\x02")
    Knowledge(state).sync(docs, select=True)

    status, rows = load_knowledge_status_and_docs(state)
    assert (status.status, status.document_count, len(rows)) == ("warnings", 2, 3)

    top = run_knowledge_search(state, "deterministic local retrieval")[0]
    assert (top.path, top.heading) == ("architecture.md", "Architecture Overview")
    assert "lines" in top.location
    assert "deterministic local retrieval" in top.snippet

    with state.transaction("BEGIN IMMEDIATE") as db:
        db.execute("UPDATE knowledge_sources SET selected_root=? WHERE project=?", (str(tmp_path), state.project))
    status, rows = load_knowledge_status_and_docs(state)
    assert status.root_outdated is True
    assert next(row for row in rows if row.path == "architecture.md").flag == "outdated"


def test_memory_conflict_and_outdated_flags_and_edits_survive_a_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "jarvis.sqlite3"
    state = State(db_path, "proj")
    memory = Memory(state)
    # Sprint 1 ends with two values for product.name and one for product.region.
    for facts in ({"product.name": "Apollo", "product.region": "US-East"}, {"product.name": "Zeus"}):
        task = state.create("admin", "Sprint 1")
        state.update(task, {"memory": facts})
        state.complete(task)
    memory.run()
    for _ in range(2):  # Sprint 2 makes the sprint 1 facts outdated.
        state.complete(state.create("admin", "Sprint 2"))
    memory.run()

    records = {row.key: row for row in load_memory_records(state)}
    assert records["product.name"].status == "conflict"
    assert records["product.region"].flag == "outdated"

    memory.edit("product.name", "Apollo v2", "test")
    memory.edit("product.region", None, "test")
    records = {row.key: row for row in load_memory_records(State(db_path, "proj"))}
    assert (records["product.name"].value, records["product.name"].status) == ("Apollo v2", "active")
    assert "product.region" not in records


def test_knowledge_sync_excludes_dependency_and_vcs_dirs_and_supports_async_select(tmp_path: Path):
    """Knowledge.sync skips node_modules/.git/dist and submit_knowledge_sync supports select=True."""
    import time

    app = _ensure_app()
    state = State(tmp_path / "state" / "jarvis.sqlite3", "jarvis")
    kn = Knowledge(state, enable_vectors=False)

    repo_root = tmp_path / "project"
    (repo_root / "docs").mkdir(parents=True)
    (repo_root / "docs" / "notes.md").write_text("# Notes\nReal project documentation.\n", encoding="utf-8")
    (repo_root / "node_modules" / "pkg").mkdir(parents=True)
    (repo_root / "node_modules" / "pkg" / "README.md").write_text("# Pkg\nShould be excluded.\n", encoding="utf-8")
    (repo_root / "node_modules" / "pkg" / "index.js").write_text("module.exports = 1;\n", encoding="utf-8")
    (repo_root / ".git").mkdir()
    (repo_root / ".git" / "config.txt").write_text("git config\n", encoding="utf-8")
    (repo_root / "dist").mkdir()
    (repo_root / "dist" / "bundle.txt").write_text("compiled output\n", encoding="utf-8")

    adapter = QtRuntimeAdapter(app=app, state=state, auto_connect_quit=False)
    completed = []
    adapter.run_completed.connect(lambda ev: completed.append(ev))
    try:
        handle = adapter.submit_knowledge_sync(kn, repo_root, select=True)
        deadline = time.monotonic() + 5.0
        while not completed and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert handle.run_id
        assert len(completed) == 1

        status = kn.status()
        assert status["selected_root"] == str(repo_root)
        assert status["indexed_root"] == str(repo_root)
        assert status["document_count"] == 1
        assert status["issues"] == []
    finally:
        adapter.shutdown()


def test_knowledge_sync_skips_empty_folder_and_unchanged_noop(tmp_path: Path) -> None:
    state = State(tmp_path / "state" / "jarvis.sqlite3", "jarvis")
    kn = Knowledge(state, enable_vectors=False)

    # 1. Empty folder -> skipped, nothing published
    empty_dir = tmp_path / "empty_folder"
    empty_dir.mkdir()
    res_empty = kn.sync(empty_dir, select=True)
    assert res_empty["skipped"] is True
    assert res_empty["reason"] == "no_files"
    assert kn.status()["indexed_root"] is None
    assert kn.status()["last_success"] is None

    # 2. Folder with a file -> syncs normally
    kb_dir = tmp_path / "kb"
    (kb_dir / "guides").mkdir(parents=True)
    (kb_dir / "guides" / "intro.md").write_text("# Intro\nHello knowledge.\n", encoding="utf-8")
    res_first = kn.sync(kb_dir, select=True)
    assert res_first.get("skipped") is not True
    assert res_first["added"] == 1
    first_success = kn.status()["last_success"]
    assert first_success is not None

    # 3. Re-sync with nothing changed -> skipped without rewriting DB
    res_repeat = kn.sync()
    assert res_repeat["skipped"] is True
    assert res_repeat["reason"] == "up_to_date"
    assert res_repeat["unchanged"] == 1
    assert kn.status()["last_success"] == first_success

    # 4. Selecting another empty folder does not wipe existing index
    empty_dir_2 = tmp_path / "empty_folder_2"
    empty_dir_2.mkdir()
    res_switch_empty = kn.sync(empty_dir_2, select=True)
    assert res_switch_empty["skipped"] is True
    assert res_switch_empty["reason"] == "no_files"
    assert kn.status()["indexed_root"] == str(kb_dir.resolve())
    assert kn.status()["document_count"] == 1

