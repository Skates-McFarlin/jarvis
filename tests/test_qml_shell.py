"""QML shell smoke tests, model roleNames verification, performance, and runtime boundary tests."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
import os
from pathlib import Path
import re
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, Qt
from PySide6.QtQml import QQmlExpression, qmlContext
from PySide6.QtWidgets import QApplication

from jarvis.app_context import ShellContext
from jarvis.config import Config
from jarvis.memory import capture_edit
from jarvis.qml_app import QML_DIR, create_qml_shell
from jarvis.qml_bridge.app_state import format_relative_time
from jarvis.qml_bridge.chat_vm import parse_structured_blocks
from jarvis.runtime_events import (
    EvidenceReadyEvent,
    PermissionRequestedEvent,
    PermissionResolvedEvent,
    RunCompletedEvent,
    RunStartedEvent,
    TokenDeltaEvent,
    VoiceTurnCompletedEvent,
)
from jarvis.ui.command_palette_model import PaletteListModel
from jarvis.ui.history_model import HistoryItem, HistoryListModel
from jarvis.ui.knowledge_workspace_model import (
    MemoryRecordsModel,
    RetrievalResultsModel,
)
from jarvis.ui.transcript_model import TranscriptListModel


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


@pytest.fixture()
def qml_session(qapp: QApplication, tmp_path: Path):
    cfg = replace(Config.load(Path("jarvis.toml")), state_dir=tmp_path)
    ctx = ShellContext.create(cfg, create_runtime=False, auto_connect_quit=False)
    session = create_qml_shell(
        ctx,
        theme_mode="dark",
        enable_system_tray=False,
        enable_mica=False,
        show_window=False,
        app=qapp,
    )
    yield session
    session.close()
    ctx.adapter.shutdown()
    qapp.processEvents()


def _process_until(qapp: QApplication, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return bool(predicate())


def test_qml_engine_loads_zero_warnings(qml_session) -> None:
    assert qml_session.root_window is not None
    assert qml_session.warnings == []
    assert qml_session.workspace_vm is not None
    assert qml_session.overlay_vm is not None


def test_window_text_never_renders_as_html(qml_session) -> None:
    """Titles, passages and source names come from files and web pages. HTML in them could load remote images."""
    missing = [
        f"{path.name}:{number}"
        for path in QML_DIR.rglob("*.qml")
        for number, (line, following) in enumerate(pairwise([*path.read_text(encoding="utf-8").splitlines(), ""]), 1)
        if re.search(r"\bText \{", line) and "textFormat: Text.PlainText" not in line + following
    ]
    assert missing == []

    header = qml_session.root_window.findChild(QObject, "headerBar")
    plain_tooltip = QQmlExpression(
        qmlContext(header), header, "ToolTip.toolTip.contentItem.textFormat === Text.PlainText")
    assert plain_tooltip.evaluate()[0] is True, plain_tooltip.error().toString()


def test_delete_conversation_from_sidebar(qml_session, qapp) -> None:
    chat = qml_session.chat_vm
    state = qml_session.context.state
    keep, gone = state.create("admin", "Keep me"), state.create("admin", "Remove me")
    for task_id in (keep, gone):
        with state.transaction("BEGIN IMMEDIATE") as db:
            first = db.execute("INSERT INTO turns(task_id, generation, user_text, final_text) VALUES (?,1,'q','a')",
                               (task_id,)).lastrowid
            second = db.execute("INSERT INTO turns(task_id, generation, user_text, final_text) VALUES (?,1,'q','a')",
                                (task_id,)).lastrowid
            db.execute("INSERT INTO desktop_references(turn_id, links) VALUES (?, '[]')", (first,))
            for turn, parent in ((first, None), (second, first)):
                db.execute("INSERT INTO turn_branches(turn_id, task_id, parent_turn_id, branch_group) VALUES (?,?,?,'g')",
                           (turn, task_id, parent))
            db.execute("INSERT INTO tool_writes(task_id, intent, fingerprint) VALUES (?, 'i', 'f')", (task_id,))
        state.log_error("code", "message", task_id=task_id)
    with state.transaction("BEGIN IMMEDIATE") as db:
        db.execute("UPDATE tasks SET source_id=? WHERE id=?", (gone, keep))
    chat.refreshHistory()
    chat.openConversation(gone)
    qml_session.workspace_vm.refreshTasks()

    sidebar = qml_session.root_window.findChild(QObject, "dockedSidebar")
    call = QQmlExpression(qmlContext(sidebar), sidebar, f"confirmDelete({gone}, 'Remove me')")
    call.evaluate()
    assert not call.hasError(), call.error().toString()
    qapp.processEvents()
    popup = sidebar.findChild(QObject, "deleteChatPopup")
    assert popup.property("visible") is True
    assert len(state.list_tasks()) == 2  # Nothing is deleted before confirmation.
    content = popup.property("contentItem")  # Keep the wrapper alive while its child is used.
    button = content.findChild(QObject, "confirmDeleteChatButton")
    click = QQmlExpression(qmlContext(button), button, "clicked()")
    click.evaluate()
    assert not click.hasError(), click.error().toString()

    assert [row["id"] for row in state.list_tasks()] == [keep]
    assert state.status(keep)["source_id"] is None
    assert len(state.history(keep)) == 2
    assert chat.activeTaskId == -1 and chat.messageCount == 0 and chat.historyCount == 1
    assert [row["taskId"] for row in qml_session.workspace_vm.tasks] == [keep]
    with state.transaction("BEGIN") as db:
        for table in ("turns", "turn_branches", "tool_writes", "error_events"):
            assert db.execute(f"SELECT COUNT(*) FROM {table} WHERE task_id=?", (gone,)).fetchone()[0] == 0
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
    assert qml_session.warnings == []


def test_delete_conversation_is_refused_when_unsafe(qml_session, monkeypatch) -> None:
    chat, state = qml_session.chat_vm, qml_session.context.state
    task_id = state.create("admin", "Busy")
    run = SimpleNamespace(kind="turn")
    monkeypatch.setattr(qml_session.context.adapter, "active_runs", lambda: (run,))
    assert chat.deleteConversation(task_id) is False
    run.kind = "knowledge_sync"
    with state.transaction("BEGIN IMMEDIATE") as db:
        db.execute("INSERT INTO memory_assertions(project,key,value,authority,task_id,generation,episode_id) "
                   "VALUES (?,'a.b','v','objective',?,1,?)", (state.project, task_id, capture_edit(db, "s", "a.b", "v")))
    assert chat.deleteConversation(task_id) is False
    assert [row["id"] for row in state.list_tasks()] == [task_id]


def _history_rows(chat) -> list[str]:
    model = chat.historyModel
    return [model.index(row, 0).data() for row in range(model.rowCount())]


def _evaluate(item: QObject, code: str):
    expression = QQmlExpression(qmlContext(item), item, code)
    value = expression.evaluate()[0]
    assert not expression.hasError(), expression.error().toString()
    return value


def test_chat_sections_group_collapse_search_and_survive_a_reload(qml_session) -> None:
    chat, state = qml_session.chat_vm, qml_session.context.state
    first, second, third = (state.create("admin", goal) for goal in ("Paint", "Tiles", "Lease"))
    chat.refreshHistory()
    assert _history_rows(chat) == ["Lease", "Tiles", "Paint"]  # No headings until there is a section.

    assert chat.createSection("  Home   repairs ", first) == ""
    assert chat.createSection("Work", -1) == ""
    home, work = (section["sectionId"] for section in chat.sections)
    chat.moveChatToSection(second, home)
    assert _history_rows(chat) == ["Home repairs", "Tiles", "Paint", "Work", "Other chats", "Lease"]
    assert chat.historyCount == 3

    chat.setSectionCollapsed(home, True)
    assert _history_rows(chat) == ["Home repairs", "Work", "Other chats", "Lease"]
    assert chat.historyCount == 3
    chat.setHistoryQuery("paint")  # A search looks inside collapsed sections.
    assert _history_rows(chat) == ["Paint"] and chat.historyCount == 1
    chat.setHistoryQuery("")
    assert _history_rows(chat) == ["Home repairs", "Work", "Other chats", "Lease"]

    chat.shiftSection(work, -1)
    chat.shiftSection(work, -1)  # Already first.
    assert [section["name"] for section in chat.sections] == ["Work", "Home repairs"]
    assert "already have" in chat.renameSection(work, "home REPAIRS")
    assert chat.createSection("   ", -1) != ""
    assert chat.renameSection(work, "WORK") == ""
    saved = type(state)(state.path, state.project).chat_sections()
    assert [(row["name"], row["collapsed"], row["task_ids"]) for row in saved] == [
        ("WORK", False, []), ("Home repairs", True, [first, second])]

    chat.moveChatToSection(second, 0)
    assert chat.deleteConversation(first) is True
    assert state.chat_sections()[1]["task_ids"] == []
    chat.moveChatToSection(third, home)
    chat.deleteSection(home)
    chat.deleteSection(work)
    assert _history_rows(chat) == ["Lease", "Tiles"]
    assert chat.sections == []


def test_chat_sections_from_the_sidebar(qml_session, qapp) -> None:
    chat, state = qml_session.chat_vm, qml_session.context.state
    task_id = state.create("admin", "Paint")
    chat.refreshHistory()
    qml_session.root_window.show()
    sidebar = qml_session.root_window.findChild(QObject, "dockedSidebar")

    _evaluate(sidebar, f"newSection({task_id})")
    qapp.processEvents()
    popup = sidebar.findChild(QObject, "sectionPopup")
    content = popup.property("contentItem")
    field, save = (content.findChild(QObject, name) for name in ("sectionNameField", "saveSectionButton"))
    assert save.property("enabled") is False
    field.setProperty("text", "Home")
    _evaluate(save, "clicked()")
    qapp.processEvents()
    assert popup.property("visible") is False
    assert _history_rows(chat) == ["Home", "Paint"]
    home = chat.sections[0]["sectionId"]

    menu = sidebar.findChild(QObject, "chatMenu")
    _evaluate(sidebar, f"showChatMenu({task_id}, 'Paint', {home})")
    assert _evaluate(menu, "itemAt(0).text") == "Home"
    assert _evaluate(menu, "count") == 4
    _evaluate(menu, "itemAt(2).triggered()")  # Remove from section
    _evaluate(menu, "close()")
    assert _history_rows(chat) == ["Home", "Other chats", "Paint"]
    _evaluate(menu, "itemAt(0).triggered()")
    assert _history_rows(chat) == ["Home", "Paint"]

    _evaluate(sidebar, "newSection(-1)")
    field.setProperty("text", "home")
    _evaluate(save, "clicked()")
    assert popup.property("visible") is True and "already have" in popup.property("error")
    _evaluate(popup, "close()")

    _evaluate(sidebar, f"confirmDeleteSection({home}, 'Home')")
    qapp.processEvents()
    assert len(chat.sections) == 1
    confirm = sidebar.findChild(QObject, "deleteChatPopup").property("contentItem")
    _evaluate(confirm.findChild(QObject, "confirmDeleteChatButton"), "clicked()")
    assert _history_rows(chat) == ["Paint"]
    assert qml_session.warnings == []


def test_all_models_expose_valid_role_names() -> None:
    expected = [
        (HistoryListModel(), {b"title", b"roleTag", b"status", b"taskId", b"subtitle"}),
        (TranscriptListModel(), {b"uid", b"sender", b"text", b"status", b"isStreaming"}),
        (RetrievalResultsModel(), {b"docPath", b"heading", b"location", b"snippet"}),
        (MemoryRecordsModel(), {b"memKey", b"memValue", b"status", b"flag"}),
        (PaletteListModel(), {b"itemKey", b"title", b"subtitle", b"category", b"iconName"}),
    ]
    for model, required in expected:
        names = set(model.roleNames().values())
        assert required.issubset(names), f"{type(model).__name__} missing roles: {required - names}"


def test_structured_markdown_block_parser() -> None:
    md = "Here is a function:\n\n```python\ndef add(a, b):\n    return a + b\n```\n\nDone."
    blocks = parse_structured_blocks(md, theme_mode="dark")
    kinds = [b["kind"] for b in blocks]
    assert "prose" in kinds
    assert "code" in kinds
    code_blocks = [b for b in blocks if b["kind"] == "code"]
    assert len(code_blocks) == 1
    assert code_blocks[0]["language"] == "python"
    assert "def add(a, b):" in code_blocks[0]["rawText"]
    assert "<span" in code_blocks[0]["htmlBody"]


def test_responsive_breakpoints_and_theme_modes(qml_session, qapp: QApplication) -> None:
    win = qml_session.root_window
    assert win is not None
    win.show()
    qapp.processEvents()

    for width in (500, 1100, 1600):
        win.resize(width, 720)
        qapp.processEvents()
        assert bool(win.property("isCompactWidth")) is (width < 720)
        if width < 720:
            assert qml_session.app_state.sidebarOpen is False

    for theme in ("dark", "light", "high_contrast"):
        qml_session.app_state.setThemeMode(theme)
        qapp.processEvents()
        assert qml_session.app_state.themeMode == theme

    for tab in ("knowledge", "memory", "tasks", "artifacts", "diagnostics"):
        qml_session.app_state.openWorkspaceTab(tab)
        qapp.processEvents()
        assert qml_session.app_state.activeWorkspaceTab == tab
        assert qml_session.app_state.drawerOpen is True

    assert qml_session.warnings == []


def test_history_5500_items_load_and_filter_fast(qml_session) -> None:
    items = [
        HistoryItem(
            task_id=i,
            goal=f"Project milestone #{i} {'alpha' if i % 500 == 0 else 'beta'}",
            role="admin",
            status="active",
            subtitle="General · Active",
            search_text=f"project milestone #{i} {'alpha' if i % 500 == 0 else 'beta'} admin active",
        )
        for i in range(1, 5601)
    ]
    t0 = time.perf_counter()
    qml_session.chat_vm._history_source.set_items(items)
    qml_session.chat_vm.setHistoryQuery("alpha")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert qml_session.chat_vm.historyCount == 11
    assert elapsed_ms < 500.0


def test_streaming_60_tok_s_and_approvals(qml_session, qapp: QApplication) -> None:
    adapter = qml_session.context.adapter
    adapter.run_started.emit(RunStartedEvent(run_id="r-stream", turn_id="t-stream", kind="turn"))
    for i in range(60):
        adapter.token_delta.emit(TokenDeltaEvent(run_id="r-stream", turn_id="t-stream", text=f"tok{i} "))
    adapter.evidence_ready.emit(
        EvidenceReadyEvent(
            run_id="r-stream",
            turn_id="t-stream",
            links=({"label": "Spec Doc", "target": "docs/spec.md", "location": "L1-L20"},),
        )
    )
    adapter.permission_requested.emit(
        PermissionRequestedEvent(
            request_id="req-1",
            run_id="r-stream",
            turn_id="t-stream",
            tool="workspace_apply",
            summary="Apply edit to app.py",
            details="--- a/app.py\n+++ b/app.py",
        )
    )
    qapp.processEvents()

    assert qml_session.chat_vm.transcriptModel.rowCount() == 1
    assert qml_session.workspace_vm.pendingApprovalCount == 1

    adapter.permission_resolved.emit(
        PermissionResolvedEvent(
            request_id="req-1",
            run_id="r-stream",
            turn_id="t-stream",
            decision="approved",
        )
    )
    adapter.run_completed.emit(RunCompletedEvent(run_id="r-stream", turn_id="t-stream", status="ok"))
    qapp.processEvents()

    assert qml_session.workspace_vm.pendingApprovalCount == 0
    msg = qml_session.chat_vm.transcriptModel.message_at(0)
    assert msg is not None
    assert "tok59" in msg.text
    assert msg.permission is not None and msg.permission.status == "approved"
    assert qml_session.warnings == []


def test_command_palette_and_voice_hud(qml_session, qapp: QApplication) -> None:
    ov = qml_session.overlay_vm
    ov.openPalette()
    assert ov.paletteOpen is True
    ov.setPaletteQuery("@vision")
    assert ov.paletteModel.rowCount() >= 1
    ov.executePaletteIndex(0)
    qapp.processEvents()
    assert ov.paletteOpen is False
    assert qml_session.composer_vm.rolePreset == "vision"

    ov.triggerVoiceHud()
    assert ov.voiceHudVisible is True
    assert ov.voiceState == "listening"
    ov.bargeInCancel()
    assert ov.voiceHudVisible is False
    assert ov.voiceState == "idle"
    assert qml_session.warnings == []


def test_push_to_talk_sends_on_the_second_press_and_shows_the_turn(qml_session, qapp: QApplication) -> None:
    ctx, overlay, chat = qml_session.context, qml_session.overlay_vm, qml_session.chat_vm
    task_id = chat.ensure_active_task("Voice conversation")

    class FakeVoice:
        active = None

        def check_availability(self):
            return True, ""

        def start(self, task_id, **_kwargs):
            self.active = SimpleNamespace(task_id=task_id, phase="Recording", released=False)
            return self.active

        def release(self, turn):
            turn.released, turn.phase = True, "Transcribing"

        def stop(self, **_kwargs):
            pass

    voice = ctx.attach_voice(FakeVoice())
    overlay.triggerVoiceHud()
    recording = voice.active
    assert overlay.voiceState == "listening" and not recording.released
    overlay.triggerVoiceHud()
    assert voice.active is recording and recording.released

    ctx.state.save_turn(ctx.state.status(task_id), 1, "What is next?", "The quarterly report.")
    ctx.adapter.voice_turn_completed.emit(
        VoiceTurnCompletedEvent(run_id="v", turn_id="v", task_id=task_id, transcript="What is next?",
                                text="The quarterly report."))
    qapp.processEvents()
    assert [m.text for m in chat.transcriptModel.messages()] == ["What is next?", "The quarterly report."]
    assert overlay.voiceState == "idle"
    assert qml_session.warnings == []


def test_relative_time() -> None:
    assert format_relative_time("") == "Never"


def test_strict_runtime_separation_no_qt_imports() -> None:
    import ast

    protected = (
        Path("jarvis/core.py"),
        Path("jarvis/turns.py"),
        Path("jarvis/routing.py"),
        Path("jarvis/context_budget.py"),
        Path("jarvis/resource_governor.py"),
        Path("jarvis/runtime_controller.py"),
    )
    for path in protected:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("PySide6"), f"Qt import in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("PySide6"), f"Qt import in {path}"


def test_right_drawer_and_sidebar_actually_open_and_reopen(qml_session, qapp: QApplication) -> None:
    from PySide6.QtCore import QObject

    win = qml_session.root_window
    assert win is not None
    win.resize(1180, 760)
    win.show()
    qapp.processEvents()

    right_drawer = win.findChild(QObject, "rightDrawer")
    docked_sidebar = win.findChild(QObject, "dockedSidebar")
    assert right_drawer is not None
    assert docked_sidebar is not None

    def _wait_until(predicate, timeout_s: float = 0.6) -> bool:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            qapp.processEvents()
            if predicate():
                return True
            time.sleep(0.015)
        qapp.processEvents()
        return bool(predicate())

    # Initially right drawer is closed
    assert qml_session.app_state.drawerOpen is False

    # Clicking every right-hand menu tab must actually make rightDrawer visible with width > 0
    for tab in ("knowledge", "memory", "tasks", "artifacts", "diagnostics"):
        qml_session.app_state.openWorkspaceTab(tab)
        assert _wait_until(lambda: bool(right_drawer.property("visible")) and float(right_drawer.property("width")) > 100.0)
        assert qml_session.app_state.activeWorkspaceTab == tab

    # Clicking the active tab again closes the drawer, and clicking it a third time reopens it
    qml_session.app_state.openWorkspaceTab("diagnostics")
    assert _wait_until(lambda: not bool(right_drawer.property("visible")) and float(right_drawer.property("width")) == 0.0)
    qml_session.app_state.openWorkspaceTab("diagnostics")
    assert _wait_until(lambda: bool(right_drawer.property("visible")) and float(right_drawer.property("width")) > 100.0)

    # Collapsing and reopening dockedSidebar must not deadlock at visible=false
    qml_session.app_state.setSidebarOpen(False)
    assert _wait_until(lambda: not bool(docked_sidebar.property("visible")) and float(docked_sidebar.property("width")) == 0.0)
    qml_session.app_state.setSidebarOpen(True)
    assert _wait_until(lambda: bool(docked_sidebar.property("visible")) and float(docked_sidebar.property("width")) > 100.0)
    assert qml_session.warnings == []


def test_model_switching_updates_app_state_diagnostics_and_palette(qml_session, qapp: QApplication) -> None:
    app_state = qml_session.app_state
    ws = qml_session.workspace_vm
    ov = qml_session.overlay_vm

    models = app_state.availableModels
    assert len(models) >= 2
    initial_id = app_state.activeModelId
    target = next(m for m in models if m["id"] != initial_id)

    app_state.selectModel(target["id"])
    assert _process_until(qapp, lambda: not app_state.modelSwitching)

    assert app_state.activeModelId == target["id"]
    assert app_state.modelName == target["name"]
    assert any(m["id"] == target["id"] and m["active"] for m in app_state.availableModels)
    assert any(row["label"] == "Active Model" and row["value"] == target["name"] for row in ws.diagnosticsRows)
    assert any(row["label"] == "Request dumps" and row["value"].startswith("Off. Folder: ")
               for row in ws.diagnosticsRows)

    # Command palette also exposes models and can switch back
    ov.openPalette()
    ov.setPaletteQuery(initial_id)
    assert ov.paletteModel.rowCount() >= 1
    ov.executePaletteIndex(0)
    assert _process_until(qapp, lambda: not app_state.modelSwitching)
    assert app_state.activeModelId == initial_id
    assert qml_session.warnings == []


def test_qml_model_tuning_and_moe_split(qml_session, qapp: QApplication) -> None:
    app_state = qml_session.app_state

    # Switch to a MoE model and verify tuning metadata is exposed to QML
    app_state.selectModel("minicpm5-15b-a2.5b")
    assert _process_until(qapp, lambda: not app_state.modelSwitching)

    tuning = app_state.activeModelTuning
    assert tuning["modelId"] == "minicpm5-15b-a2.5b"
    assert tuning["isMoe"] is True
    assert tuning["moeLayers"] == 27
    assert tuning["contextLength"] >= 8192

    # Live preview returns fit summary and rejects out-of-range values
    preview_ok = app_state.previewModelTuning(
        {
            "modelId": "minicpm5-15b-a2.5b",
            "contextLength": 16384,
            "gpuLayers": 99,
            "moeCpuOffloadAll": False,
            "moeCpuOffloadLayers": 18,
            "kvCacheK": "q8_0",
            "kvCacheV": "q8_0",
        }
    )
    assert preview_ok["error"] == ""
    assert preview_ok["fitSummary"]

    preview_bad = app_state.previewModelTuning({"modelId": "minicpm5-15b-a2.5b", "contextLength": 999999})
    assert preview_bad["fitStatus"] == "error"
    assert preview_bad["error"]

    # Apply custom context + partial MoE GPU/CPU split
    app_state.applyModelTuning(
        {
            "modelId": "minicpm5-15b-a2.5b",
            "contextLength": 16384,
            "gpuLayers": 99,
            "moeCpuOffloadAll": False,
            "moeCpuOffloadLayers": 18,
            "moeOverrideMode": "ot",
            "kvCacheK": "q8_0",
            "kvCacheV": "q8_0",
            "flashAttn": "on",
        }
    )
    assert _process_until(qapp, lambda: not app_state.modelSwitching)

    updated = app_state.activeModelTuning
    assert updated["contextLength"] == 16384
    assert app_state.contextMaxTokens == 16384
    assert updated["moeCpuOffloadAll"] is False
    assert updated["moeCpuOffloadLayers"] == 18
    assert updated["moeOverrideMode"] == "ot"

    # Reset restores hardware-tuned defaults (>= 8192 context)
    app_state.resetModelTuning("minicpm5-15b-a2.5b")
    assert _process_until(qapp, lambda: not app_state.modelSwitching)
    restored = app_state.activeModelTuning
    assert restored["contextLength"] >= 8192
    assert qml_session.warnings == []


def test_model_switch_loads_off_the_gui_thread(qml_session, qapp: QApplication) -> None:
    """A model load can take two minutes. The window must keep painting and answering while it runs."""
    import threading

    from jarvis.model_switcher import NoOpBackendLifecycle

    class SlowLifecycle(NoOpBackendLifecycle):
        def __init__(self) -> None:
            self.loading = threading.Event()
            self.release = threading.Event()
            self.load_thread = ""

        def load_model(self, profile, *, hardware, vision_active=False) -> None:
            self.load_thread = threading.current_thread().name
            self.loading.set()
            assert self.release.wait(10)

    app_state = qml_session.app_state
    composer = qml_session.composer_vm
    switcher = qml_session.context.model_switcher
    lifecycle = SlowLifecycle()
    switcher._lifecycle = lifecycle
    target = next(m for m in app_state.availableModels if m["id"] != app_state.activeModelId)

    started = time.perf_counter()
    app_state.selectModel(target["id"])
    assert time.perf_counter() - started < 1.0
    assert lifecycle.loading.wait(5)
    try:
        assert app_state.modelSwitching
        assert lifecycle.load_thread != threading.main_thread().name
        # The window can still read switcher state while the load holds the switcher's lock.
        app_state.refreshTelemetry()
        # A second switch and a message are both refused until the load ends; the draft is kept.
        app_state.selectModel(app_state.activeModelId)
        assert "finish loading" in app_state.bannerText
        composer.setText("hello")
        composer.send()
        assert composer.text == "hello"
        assert "finish loading" in app_state.bannerText
        # Voice and screen review would also hit the stopped server, so neither starts a run.
        overlay = qml_session.overlay_vm
        adapter = qml_session.context.adapter
        app_state.clearBanner()
        overlay.triggerVoiceHud()
        assert "finish loading" in app_state.bannerText
        app_state.clearBanner()
        overlay.triggerScreenCapture()
        assert "finish loading" in app_state.bannerText
        assert not overlay.voiceHudVisible
        assert [run.kind for run in adapter.active_runs()] == ["model_switch"]
    finally:
        lifecycle.release.set()

    assert _process_until(qapp, lambda: not app_state.modelSwitching)
    assert app_state.activeModelId == target["id"]
    assert app_state.bannerText == f"Switched model to {target['name']}"
    assert app_state.runtimeStatus == "ready"
    composer.setText("")


def test_knowledge_top_level_folder_tree_and_skip_empty_sync(
    qml_session, qapp: QApplication, tmp_path: Path
) -> None:
    from jarvis.knowledge import Knowledge

    ws_vm = qml_session.workspace_vm
    kn = Knowledge(qml_session.context.state, enable_vectors=False)

    # 1. Selecting an empty folder does not trigger a sync run
    empty_dir = tmp_path / "empty_kb"
    empty_dir.mkdir()
    ws_vm.setKnowledgeFolder(str(empty_dir))
    qapp.processEvents()
    assert ws_vm._active_knowledge_sync_run_id is None
    assert ws_vm.knowledgeDocCount == 0
    assert ws_vm.knowledgeFolderCount == 0

    # 2. Index a folder with top-level subfolders and a root file
    kb_dir = tmp_path / "kb"
    (kb_dir / "docs" / "guides").mkdir(parents=True)
    (kb_dir / "notes").mkdir(parents=True)
    (kb_dir / "README.md").write_text("# Root\nTop level overview.\n", encoding="utf-8")
    (kb_dir / "docs" / "architecture.md").write_text("# Arch\nSystem architecture.\n", encoding="utf-8")
    (kb_dir / "docs" / "guides" / "setup.md").write_text("# Setup\nHow to install.\n", encoding="utf-8")
    (kb_dir / "notes" / "meeting.txt").write_text("Meeting notes from Tuesday.\n", encoding="utf-8")

    kn.sync(kb_dir, select=True)
    qml_session.app_state.openWorkspaceTab("knowledge")
    ws_vm.refreshKnowledge()
    qapp.processEvents()

    folders = ws_vm.knowledgeFolders
    assert [f["name"] for f in folders] == ["docs", "notes", "Root"]
    assert [f["docCount"] for f in folders] == [2, 1, 1]
    assert [d["displayPath"] for d in folders[0]["docs"]] == ["architecture.md", "guides/setup.md"]
    assert folders[2]["isRoot"] is True

    # Tree rows include 3 folder headers + 4 expanded docs = 7 rows
    assert len(ws_vm.knowledgeTreeRows) == 7

    # Collapsing 'docs' hides its 2 docs while keeping the header
    ws_vm.toggleKnowledgeFolder("docs")
    qapp.processEvents()
    assert len(ws_vm.knowledgeTreeRows) == 5
    docs_folder = next(f for f in ws_vm.knowledgeFolders if f["name"] == "docs")
    assert docs_folder["expanded"] is False

    # Re-expanding restores all 7 rows with zero QML warnings
    ws_vm.toggleKnowledgeFolder("docs")
    qapp.processEvents()
    assert len(ws_vm.knowledgeTreeRows) == 7
    assert qml_session.warnings == []


def test_knowledge_multi_folder_code_sync_no_outdated_and_no_chat_pollution(
    qml_session, qapp: QApplication, tmp_path: Path
) -> None:
    import time
    from jarvis.knowledge import Knowledge

    ws_vm = qml_session.workspace_vm
    chat_vm = qml_session.chat_vm
    app_state = qml_session.app_state
    kn = Knowledge(qml_session.context.state, enable_vectors=False)

    # Create two separate project folders with both docs and source code + a lockfile
    folder_a = tmp_path / "Imaging"
    (folder_a / "src").mkdir(parents=True)
    (folder_a / "README.md").write_text("# Imaging\nAnatomy imaging toolkit.\n", encoding="utf-8")
    (folder_a / "src" / "engine.py").write_text(
        "def compute_radiance(intensity: float) -> float:\n    return intensity * 1.5\n",
        encoding="utf-8",
    )
    (folder_a / "package-lock.json").write_text('{"lockfileVersion": 3}\n', encoding="utf-8")

    folder_b = tmp_path / "Storefront"
    (folder_b / "app").mkdir(parents=True)
    (folder_b / "app" / "metrics.ts").write_text(
        "export function calculateSellThrough(sold: number, received: number): number { return sold / received; }\n",
        encoding="utf-8",
    )

    # 1. Sync folder_a via adapter (real background knowledge_sync run) and verify ChatVM/AppState stay clean
    initial_messages = chat_vm.messageCount
    handle = qml_session.context.adapter.submit_knowledge_sync(kn, folder_a, add=True)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        qapp.processEvents()
        if not any(h.run_id == handle.run_id for h in qml_session.context.adapter.controller.active_runs()):
            break
        time.sleep(0.02)
    qapp.processEvents()

    assert chat_vm.messageCount == initial_messages
    assert app_state.isStreaming is False

    # Code file (.py) was synced and lockfile was excluded
    with qml_session.context.state.transaction("BEGIN") as db:
        hits = kn.search(db, "compute_radiance", limit=5)
    assert any("engine.py" in h["path"] for h in hits)
    ws_vm.refreshKnowledge()
    qapp.processEvents()
    assert ws_vm.knowledgeRootCount == 1
    assert ws_vm.knowledgeDocCount == 2  # README.md + src/engine.py (not package-lock.json)
    assert all(
        row["flag"] == "ok"
        for row in ws_vm.knowledgeTreeRows
        if row["kind"] == "doc"
    )

    # 2. Add second folder (Storefront) alongside Imaging without replacing Imaging
    kn.sync(folder_b, add=True)
    ws_vm.refreshKnowledge()
    qapp.processEvents()
    assert ws_vm.knowledgeRootCount == 2
    assert ws_vm.knowledgeDocCount == 3
    assert [r["label"] for r in ws_vm.knowledgeRoots] == ["Imaging", "Storefront"]
    assert all(
        row["flag"] == "ok"
        for row in ws_vm.knowledgeTreeRows
        if row["kind"] == "doc"
    )

    # Both folders are searchable simultaneously (including .ts code in Storefront)
    with qml_session.context.state.transaction("BEGIN") as db:
        hits_a = kn.search(db, "compute_radiance", limit=5)
        hits_b = kn.search(db, "calculateSellThrough", limit=5)
    assert any("Imaging/src/engine.py" == h["path"] for h in hits_a)
    assert any("Storefront/app/metrics.ts" == h["path"] for h in hits_b)

    # 3. Remove first folder cleanly via WorkspaceVM slot and verify progress bar reaches 100%
    ws_vm.removeKnowledgeFolder(str(folder_a))
    assert ws_vm.knowledgeSyncActive is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        qapp.processEvents()
        if not ws_vm.knowledgeSyncActive:
            break
        time.sleep(0.02)
    qapp.processEvents()
    assert ws_vm.knowledgeSyncActive is False
    assert ws_vm.knowledgeSyncProgress == 1.0
    assert ws_vm.knowledgeSyncStage == "Done"
    assert ws_vm.knowledgeRootCount == 1
    assert ws_vm.knowledgeDocCount == 1
    assert [r["label"] for r in ws_vm.knowledgeRoots] == ["Storefront"]
    assert all(
        row["flag"] == "ok"
        for row in ws_vm.knowledgeTreeRows
        if row["kind"] == "doc"
    )
    assert qml_session.warnings == []







def test_finished_sync_bar_clears_itself(qml_session) -> None:
    ws_vm = qml_session.workspace_vm
    ws_vm._set_sync_progress(False, 1.0, "Done")
    assert ws_vm._sync_done_timer.isActive()
    ws_vm._sync_done_timer.timeout.emit()
    assert ws_vm.knowledgeSyncStage == ""
    assert ws_vm.knowledgeSyncProgress == 0.0

    # A new sync that starts before the timer fires keeps its bar.
    ws_vm._set_sync_progress(False, 1.0, "Done")
    ws_vm._set_sync_progress(True, 0.2, "Indexing")
    assert not ws_vm._sync_done_timer.isActive()


def test_panel_widths_are_clamped_and_remembered(qml_session, tmp_path: Path) -> None:
    from jarvis.qml_bridge.app_state import AppState

    state = qml_session.app_state
    state.setSidebarWidth(10_000)
    assert state.sidebarWidth == state.sidebarMaxWidth
    state.setDrawerWidth(10)
    assert state.drawerWidth == state.drawerMinWidth
    state.setDrawerWidth(500)
    state.savePanelWidths()

    reopened = AppState(context=qml_session.context)
    assert (reopened.sidebarWidth, reopened.drawerWidth) == (state.sidebarMaxWidth, 500)


def test_window_layout_ignores_a_damaged_file(tmp_path: Path) -> None:
    from jarvis.qml_bridge.window_layout import FILE_NAME, WindowLayoutStore

    (tmp_path / FILE_NAME).write_text("{not json", encoding="utf-8")
    store = WindowLayoutStore(tmp_path)
    assert store.geometry() is None
    store.update({"geometry": {"x": 10, "y": 20, "width": 900, "height": 600}})
    assert WindowLayoutStore(tmp_path).geometry() == {"x": 10, "y": 20, "width": 900, "height": 600}


def test_frameless_resize_hit_test() -> None:
    from jarvis.ui import frameless_snap as fs

    rect = (100, 100, 900, 700)
    assert fs.hit_test(500, 400, rect, 6) == 0
    assert fs.hit_test(101, 400, rect, 6) == fs.HTLEFT
    assert fs.hit_test(899, 400, rect, 6) == fs.HTRIGHT
    assert fs.hit_test(500, 101, rect, 6) == fs.HTTOP
    assert fs.hit_test(500, 699, rect, 6) == fs.HTBOTTOM
    assert fs.hit_test(101, 101, rect, 6) == fs.HTTOPLEFT
    assert fs.hit_test(899, 699, rect, 6) == fs.HTBOTTOMRIGHT


def test_tray_uses_the_shortcut_icon(qapp) -> None:
    from jarvis.ui.system_tray import APP_ICON_PATH, JarvisSystemTray, app_icon

    assert APP_ICON_PATH.is_file()
    assert not app_icon().isNull()
    tray = JarvisSystemTray(create_native_tray=False)
    assert not tray._build_tray_icon().isNull()
    tray.set_status("error", "boom")
    assert not tray._build_tray_icon().isNull()


def test_harness_tier_badge_and_manual_override_in_qml(qml_session, qapp: QApplication) -> None:
    app_state = qml_session.app_state
    assert app_state.harnessOverride == "auto"
    assert app_state.harnessTier == "compact"
    assert app_state.harnessTierLabel == "Compact"

    app_state.setHarnessOverride("expanded")
    qapp.processEvents()
    assert app_state.harnessOverride == "expanded"
    assert app_state.harnessTier == "expanded"
    assert app_state.harnessTierLabel == "Expanded"
    assert qml_session.context.config.harness.tier == "expanded"

    app_state.setHarnessOverride("compact")
    qapp.processEvents()
    assert app_state.harnessOverride == "compact"
    assert app_state.harnessTier == "compact"
    assert qml_session.context.config.harness.tier == "compact"

    app_state.setHarnessOverride("auto")
    qapp.processEvents()
    assert app_state.harnessOverride == "auto"
    assert app_state.harnessTier == "compact"
    assert qml_session.warnings == []
