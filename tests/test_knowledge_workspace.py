"""Verification tests for Phase 9: Transparent Knowledge & Memory Workspace."""

from __future__ import annotations

import ast
from dataclasses import replace
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from jarvis.config import Config
from jarvis.knowledge import Knowledge
from jarvis.memory import Memory
from jarvis.qt_adapter import QtRuntimeAdapter
from jarvis.state import State
from jarvis.ui.knowledge_workspace import KNOWLEDGE_TAB_TITLES, KnowledgeMemoryWorkspace
from jarvis.ui.shell import JarvisShellWindow, ShellContext
from jarvis.ui.theme import ThemeManager


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _make_config(tmp_path: Path) -> Config:
    base = Config.load(Path(__file__).resolve().parents[1] / "jarvis.toml")
    return replace(
        base,
        project="kn_test",
        state_dir=tmp_path / "state",
        config_dir=tmp_path / "cfg",
    )


def test_no_webengine_inline_stylesheet_or_hidden_llm_imports_in_knowledge_workspace() -> None:
    root = Path(__file__).resolve().parents[1] / "jarvis" / "ui"
    forbidden_modules = {"runtime", "turns", "public_http", "web_search"}
    for name in ("knowledge_workspace.py", "knowledge_workspace_model.py"):
        src = (root / name).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                assert "WebEngine" not in mod
                assert mod.split(".")[-1] not in forbidden_modules
                for alias in node.names:
                    assert "WebEngine" not in alias.name
                    assert alias.name not in forbidden_modules
        assert ".setStyleSheet(" not in src


def test_four_distinct_tabs_and_live_indexing_status_and_retrieval_provenance(tmp_path: Path) -> None:
    app = _ensure_app()
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    tm = ThemeManager(app)

    docs_dir = tmp_path / "project_docs"
    docs_dir.mkdir()
    (docs_dir / "architecture.md").write_text(
        "# Architecture Overview\n\nJarvis uses SQLite FTS5 for deterministic local retrieval.\n\n"
        "## Security Boundaries\n\nAll writes use atomic os.replace commits.\n",
        encoding="utf-8",
    )
    (docs_dir / "notes.txt").write_text("Release checklist: verify overwrite protection.\n", encoding="utf-8")
    (docs_dir / "unsupported.bin").write_bytes(b"\x00\x01\x02")

    ws = KnowledgeMemoryWorkspace(
        state_provider=lambda: state,
        fallback_root_provider=lambda: docs_dir,
        theme_manager=tm,
    )

    # 1. Verify four clearly separated tabs
    assert ws.tabs.count() == 4
    tab_titles = tuple(ws.tabs.tabText(i) for i in range(ws.tabs.count()))
    assert tab_titles == KNOWLEDGE_TAB_TITLES

    # 2. Live indexing-status updates driven by Knowledge events
    assert ws.sync_status_badge.text() == "idle"
    ws.on_knowledge_event({"status": "syncing", "detail": "Scanning project_docs..."})
    assert ws.sync_status_badge.text() == "syncing"
    assert "Scanning project_docs" in ws.folder_meta_label.text()

    snap = ws.sync_folder(docs_dir, select=True)
    assert snap is not None
    # unsupported.bin generates a Knowledge issue -> status is "warnings"
    assert snap.status == "warnings"
    assert ws.sync_status_badge.text() == "warnings"
    assert snap.document_count == 2
    assert ws.documents_model.rowCount() == 3  # 2 indexed + 1 warning issue
    assert not ws.knowledge_issue_badge.isHidden()

    # 3. Search & explainable retrieval provenance (exact file, section heading, line range, snippet)
    hits = ws.execute_knowledge_search("deterministic local retrieval")
    assert len(hits) >= 1
    top = hits[0]
    assert top.path == "architecture.md"
    assert top.heading == "Architecture Overview"
    assert "lines" in top.location
    assert "deterministic local retrieval" in top.snippet
    assert "architecture.md" in ws.passage_provenance_label.text()
    assert "Architecture Overview" in ws.passage_provenance_label.text()
    assert ws.retrieval_model.rowCount() == len(hits)

    # Preserve existing Knowledge index on fresh Knowledge instance
    kn2 = Knowledge(state)
    assert kn2.status()["document_count"] == 2


def test_conflict_and_outdated_badges_and_memory_edit_delete_persistence_across_restarts(tmp_path: Path) -> None:
    app = _ensure_app()
    db_path = tmp_path / "jarvis.sqlite3"
    state = State(db_path, "proj")
    tm = ThemeManager(app)
    mem = Memory(state)

    # Seed two completed tasks in sprint gen 1 with conflicting objective assertions for product.name
    # and one consistent assertion for product.region (which will become outdated in sprint gen 2).
    t1 = state.create("admin", "Sprint 1 task A")
    state.update(t1, {"memory": {"product.name": "Apollo", "product.region": "US-East"}})
    state.complete(t1)

    t2 = state.create("admin", "Sprint 1 task B")
    state.update(t2, {"memory": {"product.name": "Zeus"}})
    state.complete(t2)
    mem.run()

    # Advance sprint generation to 2 by completing two more tasks so gen-1 records are metadata-outdated
    t3 = state.create("admin", "Sprint 2 task A")
    state.complete(t3)
    t4 = state.create("admin", "Sprint 2 task B")
    state.complete(t4)
    mem.run()

    ws = KnowledgeMemoryWorkspace(state_provider=lambda: state, theme_manager=tm)

    # Conflict badge rendered strictly from Memory.resolve() metadata
    assert not ws.memory_conflict_badge.isHidden()
    assert "1 conflict" in ws.memory_conflict_badge.text()

    # Outdated badge rendered strictly from sprint generation metadata
    assert not ws.memory_outdated_badge.isHidden()
    assert "1 outdated" in ws.memory_outdated_badge.text()

    # Active Turn Context also flags the conflict without hidden LLM calls
    assert not ws.context_conflict_badge.isHidden()

    # Inline edit: add a new preference and resolve the conflict via UI controls
    ws.memory_key_input.setText("preference.editor")
    ws.memory_value_input.setText("concise markdown")
    ws.memory_source_input.setText("ui.preference.set")
    ws._on_save_memory_clicked()

    ws.edit_memory_record("product.name", "Apollo v2", source="ui.memory.resolve")
    assert ws.memory_conflict_badge.isHidden()

    # Inline delete: forget product.region
    ws.delete_memory_record("product.region")

    # Simulate full application restart with a fresh State and fresh KnowledgeMemoryWorkspace
    restarted_state = State(db_path, "proj")
    ws_restarted = KnowledgeMemoryWorkspace(state_provider=lambda: restarted_state, theme_manager=tm)
    records = {r.key: r for r in ws_restarted.memory_model.all_records()}

    assert "preference.editor" in records
    assert records["preference.editor"].value == "concise markdown"
    assert "product.name" in records
    assert records["product.name"].value == "Apollo v2"
    assert records["product.name"].status == "active"
    assert "product.region" not in records  # deleted/forgotten persisted across restart
    assert ws_restarted.memory_conflict_badge.isHidden()


def test_active_turn_context_and_conversation_history_in_shell(tmp_path: Path) -> None:
    app = _ensure_app()
    cfg = _make_config(tmp_path)
    ctx = ShellContext.create(cfg, create_runtime=False, auto_connect_quit=False)
    tm = ThemeManager(app)
    win = JarvisShellWindow(ctx, tm, restore_state=False)
    try:
        tid = ctx.state.create("admin", "Prepare quarterly summary")
        ctx.state.update(
            tid,
            {
                "constraints": ["Use verified metrics only"],
                "facts": ["Q4 revenue reached target"],
            },
        )
        ctx.state.save_turn(ctx.state.status(tid), 1, "Summarize Q4", "Q4 summary ready.")
        win.refresh_history()
        win.open_conversation(tid)

        # Active Turn Context reflects task constraints & facts + live evidence
        win.knowledge_workspace.set_active_task(
            tid,
            evidence=[{"label": "q4.md", "target": "q4.md", "location": "lines 1–12", "snippet": "Revenue target met."}],
        )
        assert win.knowledge_workspace.context_model.rowCount() >= 4
        entries = [
            win.knowledge_workspace.context_model.entry_at(i)
            for i in range(win.knowledge_workspace.context_model.rowCount())
        ]
        assert any(e and e.category == "Constraint" and "verified metrics" in e.title for e in entries)
        assert any(e and e.category == "Evidence" and e.title == "q4.md" for e in entries)

        # Conversation History table lists persisted conversation and opens it on signal
        assert win.knowledge_workspace.history_model.rowCount() >= 1
        opened_ids: list[int] = []
        win.knowledge_workspace.conversation_open_requested.connect(opened_ids.append)
        win.knowledge_workspace.history_table_view.setCurrentIndex(
            win.knowledge_workspace.history_model.index(0, 0)
        )
        win.knowledge_workspace._on_open_selected_conversation()
        assert opened_ids == [tid]
    finally:
        win.close()
        ctx.adapter.shutdown()


def test_live_adapter_knowledge_sync_and_watcher_tuple_events_and_outdated_root(tmp_path: Path) -> None:
    import time

    app = _ensure_app()
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    kn = Knowledge(state)
    tm = ThemeManager(app)
    adapter = QtRuntimeAdapter(app=app, state=state, auto_connect_quit=False)

    docs_a = tmp_path / "docs_a"
    docs_a.mkdir()
    (docs_a / "guide.md").write_text("# Setup Guide\n\nLocal sync uses SQLite WAL mode.\n", encoding="utf-8")

    ws = KnowledgeMemoryWorkspace(
        state_provider=lambda: state,
        knowledge_provider=lambda: kn,
        fallback_root_provider=lambda: docs_a,
        adapter=adapter,
        theme_manager=tm,
    )
    try:
        synced_snapshots: list[object] = []
        ws.knowledge_synced.connect(synced_snapshots.append)

        # 1. Async background sync via QtRuntimeAdapter emits live run_started -> syncing -> ready
        handle = adapter.submit_knowledge_sync(kn, docs_a)
        deadline = time.monotonic() + 5.0
        while not synced_snapshots and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert handle.run_id
        assert len(synced_snapshots) == 1
        assert ws.sync_status_badge.text() == "ready"
        assert ws.documents_model.rowCount() == 1
        assert ws.documents_model.row_at(0) is not None
        assert ws.documents_model.row_at(0).path == "guide.md"

        # 2. KnowledgeSync watcher tuple events update live status cleanly
        ws.on_knowledge_event(("syncing", str(docs_a)))
        assert ws.sync_status_badge.text() == "syncing"
        assert "docs_a" in ws.folder_meta_label.text()

        ws.on_knowledge_event(("status", kn.status(docs_a) | {"watch_message": "Periodic sync active."}))
        assert ws.sync_status_badge.text() == "ready"

        ws.on_knowledge_event(("error", "Temporary lock on guide.md"))
        assert ws.sync_status_badge.text() == "error"
        assert "Temporary lock" in ws.folder_meta_label.text()

        # 3. Outdated root flag strictly from Knowledge metadata (selected_root != indexed_root)
        docs_b = tmp_path / "docs_b"
        docs_b.mkdir()
        with state.transaction("BEGIN IMMEDIATE") as db:
            db.execute(
                "UPDATE knowledge_sources SET selected_root=? WHERE project=?",
                (str(docs_b), state.project),
            )
        snap = ws.refresh_knowledge()
        assert snap.root_outdated is True
        assert not ws.knowledge_outdated_badge.isHidden()
        assert ws.documents_model.row_at(0).flag == "outdated"
    finally:
        adapter.shutdown()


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

