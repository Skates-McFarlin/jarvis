"""Verification tests for Phase 8: Integrated Artifact Workbench."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication
import pytest

from dataclasses import replace
from jarvis.config import Config
from jarvis.state import State
from jarvis.ui.artifact_workbench import (
    ArtifactWorkbench,
    DiffViewerWidget,
    OverwriteConfirmDialog,
)
from jarvis.ui.artifact_workbench_model import (
    ArtifactRecord,
    OverwriteResponse,
    compute_diff,
)
from jarvis.ui.shell import JarvisShellWindow, ShellContext
from jarvis.ui.theme import ThemeManager
from jarvis.ui.turn_elements import ArtifactCard, ImageAttachment, ProposedFileChange


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _make_png_bytes(width: int = 80, height: int = 60) -> bytes:
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(QColor("#2563EB"))
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


def _make_config(tmp_path: Path) -> Config:
    base = Config.load(Path(__file__).resolve().parents[1] / "jarvis.toml")
    return replace(
        base,
        project="artifact_test",
        state_dir=tmp_path / "state",
        config_dir=tmp_path / "cfg",
    )


def test_no_webengine_or_inline_stylesheet_in_artifact_workbench() -> None:
    import ast

    root = Path(__file__).resolve().parents[1] / "jarvis" / "ui"
    for name in ("artifact_workbench.py", "artifact_workbench_model.py"):
        src = (root / name).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                assert "WebEngine" not in mod
                for alias in node.names:
                    assert "WebEngine" not in alias.name
        assert ".setStyleSheet(" not in src


def test_multi_format_viewers_markdown_code_table_image_report(tmp_path: Path) -> None:
    app = _ensure_app()
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    tm = ThemeManager(app)
    wb = ArtifactWorkbench(state_provider=lambda: state, theme_manager=tm)

    # 1. Markdown + raw toggle
    md_card = ArtifactCard.create(
        "Design Spec",
        kind="markdown",
        content="# Heading\n\n- Item A\n- Item B\n",
        summary="Markdown spec",
    )
    wb.open_artifact_card(md_card, turn_id="turn-1", tool_source="draft_tool")
    assert wb.viewer_stack.currentWidget() is wb.markdown_view
    assert not wb.raw_toggle_button.isHidden()
    wb.raw_toggle_button.setChecked(True)
    assert wb.viewer_stack.currentWidget() is wb.code_view
    assert "# Heading" in wb.code_view.toPlainText()
    wb.raw_toggle_button.setChecked(False)

    # 2. Syntax-highlighted Python code
    code_card = ArtifactCard.create(
        "worker.py",
        path=tmp_path / "worker.py",
        kind="code",
        content="def greet(name: str) -> str:\n    return f'hi {name}'\n",
    )
    wb.open_artifact_card(code_card, turn_id="turn-2", tool_source="workspace")
    assert wb.viewer_stack.currentWidget() is wb.code_view
    assert "def greet" in wb.code_view.toPlainText()

    # 3. Structured table (QTableView + StructuredTableModel)
    csv_card = ArtifactCard.create(
        "metrics.csv",
        path=tmp_path / "metrics.csv",
        kind="table",
        content="metric,value\nlatency_ms,42\nthroughput,1200\n",
    )
    wb.open_artifact_card(csv_card, turn_id="turn-3", tool_source="analytics")
    assert wb.viewer_stack.currentWidget() is wb.table_view
    assert wb.table_model.rowCount() == 2
    assert wb.table_model.columnCount() == 2
    assert wb.table_model.headerData(0, Qt.Orientation.Horizontal) == "metric"
    wb.table_model.sort(1, Qt.SortOrder.DescendingOrder)
    assert wb.table_model.data(wb.table_model.index(0, 0)) == "throughput"

    # 4. Image viewer (zoom in / out / actual / fit)
    img = ImageAttachment.create(
        "Dashboard Capture",
        image_bytes=_make_png_bytes(160, 120),
        width=160,
        height=120,
        is_screenshot=True,
    )
    wb.open_image(img, turn_id="turn-4", tool_source="screen_review")
    assert wb.viewer_stack.currentWidget() is wb.image_view
    assert wb.image_view.is_fit_mode
    wb.image_view.zoom_actual()
    assert not wb.image_view.is_fit_mode
    assert wb.image_view.zoom_factor == pytest.approx(1.0)
    wb.image_view.zoom_in()
    assert wb.image_view.zoom_factor > 1.0
    wb.image_view.zoom_out()
    assert wb.image_view.zoom_factor == pytest.approx(1.0)
    wb.image_view.zoom_fit()
    assert wb.image_view.is_fit_mode

    # 5. Report
    report_card = ArtifactCard.create(
        "Release Report",
        kind="report",
        content="## Summary\n\nAll checks passed.\n",
        summary="Release readiness report",
    )
    wb.open_artifact_card(report_card, turn_id="turn-5", tool_source="handoff")
    assert wb.viewer_stack.currentWidget() is wb.markdown_view
    assert "turn-5" in wb.provenance_label.text()
    assert "handoff" in wb.provenance_label.text()


def test_diff_viewer_side_by_side_unified_synced_scrollbars_and_highlights() -> None:
    app = _ensure_app()
    tm = ThemeManager(app)
    viewer = DiffViewerWidget(theme_manager=tm)

    before = "\n".join(f"line {i}" for i in range(1, 80))
    after = "\n".join(
        f"line {i} MODIFIED" if i in (5, 40) else f"line {i}"
        for i in range(1, 80)
    ) + "\nadded tail line"

    comp = viewer.set_texts(before, after, title="app.py diff", left_label="v1", right_label="v2")
    assert comp.added_lines == 3
    assert comp.removed_lines == 2
    assert viewer.mode == "side_by_side"
    assert len(viewer.left_edit.extraSelections()) > 0
    assert len(viewer.right_edit.extraSelections()) > 0

    # Synced vertical scrollbar verification
    viewer.resize(600, 200)
    viewer.show()
    QApplication.processEvents()
    viewer.left_edit.verticalScrollBar().setValue(10)
    QApplication.processEvents()
    assert viewer.right_edit.verticalScrollBar().value() == viewer.left_edit.verticalScrollBar().value()

    # Toggle to unified mode
    viewer.set_mode("unified")
    assert viewer.mode == "unified"
    assert "+line 5 MODIFIED" in viewer.unified_edit.toPlainText()
    assert "-line 5" in viewer.unified_edit.toPlainText()

    # Copy diff
    copied = viewer.copy_diff()
    assert "+added tail line" in copied
    viewer.close()


def test_revision_comparison_and_reopening_phase1_artifacts_with_provenance(tmp_path: Path) -> None:
    _ensure_app()
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    draft_dir = tmp_path / "drafts"
    draft_dir.mkdir()
    (draft_dir / "phase1_draft.md").write_text("# Phase 1 Draft\nOriginal body.\n", encoding="utf-8")

    specs_dir = tmp_path / "docs" / "specs" / "abc12345678901234567890123456789"
    specs_dir.mkdir(parents=True)
    (specs_dir / "manifest.json").write_text(
        json.dumps({"job_id": "abc12345678901234567890123456789", "project": "proj", "state": "prepared"}),
        encoding="utf-8",
    )
    (specs_dir / "spec.md").write_text("# Handoff Spec\nAcceptance criteria.\n", encoding="utf-8")

    task_id = state.create("admin", "Create config")
    cfg_file = tmp_path / "sample.py"
    cfg_file.write_text("VALUE = 1\n", encoding="utf-8")
    state.update(task_id, {"artifacts": [str(cfg_file)]})

    wb = ArtifactWorkbench(
        state_provider=lambda: state,
        draft_root_provider=lambda: draft_dir,
        specs_root_provider=lambda: tmp_path / "docs" / "specs",
    )

    # Phase 1 artifacts discovered without breaking storage
    ids = {rec.artifact_id for rec in wb.store.list_artifacts()}
    assert "draft:phase1_draft.md" in ids
    assert f"spec:{specs_dir.name}" in ids
    assert any(aid.startswith(f"task-artifact:{task_id}:") for aid in ids)

    # Record v1 and v2 of the same artifact -> revision comparison
    v1 = ArtifactCard.create("plan.md", artifact_id="plan-doc", kind="markdown", content="# Plan\nStep 1\n")
    wb.open_artifact_card(v1, turn_id="turn-10", tool_source="planner", task_id=task_id)
    v2 = ArtifactCard.create("plan.md", artifact_id="plan-doc", kind="markdown", content="# Plan\nStep 1\nStep 2\n")
    rec = wb.open_artifact_card(v2, turn_id="turn-11", tool_source="planner", task_id=task_id)
    assert len(rec.revisions) == 2
    assert wb.compare_button.isEnabled()

    wb.compare_button.setChecked(True)
    assert wb.viewer_stack.currentWidget() is wb.diff_view
    assert "+Step 2" in wb.diff_view.unified_text

    # Reopen from a fresh workbench instance backed by the same State -> provenance + revisions preserved
    wb2 = ArtifactWorkbench(
        state_provider=lambda: state,
        draft_root_provider=lambda: draft_dir,
        specs_root_provider=lambda: tmp_path / "docs" / "specs",
    )
    reopened = wb2.reopen_artifact("plan-doc")
    assert reopened is not None
    assert len(reopened.revisions) == 2
    assert reopened.provenance.turn_id == "turn-11"
    assert reopened.provenance.tool_source == "planner"
    assert reopened.provenance.timestamp != ""
    assert "turn-11" in wb2.provenance_label.text()


def test_export_atomic_and_overwrite_protection_cancel_rename_replace(tmp_path: Path) -> None:
    _ensure_app()
    state = State(tmp_path / "jarvis.sqlite3", "proj")
    wb = ArtifactWorkbench(state_provider=lambda: state)

    card = ArtifactCard.create("notes.md", artifact_id="notes-1", kind="markdown", content="# New Notes\nUpdated.\n")
    wb.open_artifact_card(card, turn_id="turn-20", tool_source="writer")

    export_target = tmp_path / "exported_notes.md"
    # Fresh export succeeds atomically
    res1 = wb.export_current_to(export_target, fmt="md")
    assert res1.status == "exported"
    assert export_target.read_text(encoding="utf-8") == "# New Notes\nUpdated.\n"

    # Mutate disk file to distinguish old vs new content
    export_target.write_text("# Existing Disk Content\nDo not lose.\n", encoding="utf-8")

    # 1. Cancel path -> disk untouched
    res_cancel = wb.export_current_to(
        export_target,
        fmt="md",
        overwrite_handler=lambda _old, _sug: OverwriteResponse("cancel"),
    )
    assert res_cancel.status == "canceled"
    assert export_target.read_text(encoding="utf-8") == "# Existing Disk Content\nDo not lose.\n"

    # 2. Rename path -> original untouched, new file written atomically
    res_rename = wb.export_current_to(
        export_target,
        fmt="md",
        overwrite_handler=lambda _old, sug: OverwriteResponse("rename", sug),
    )
    assert res_rename.status == "renamed"
    assert res_rename.path is not None and res_rename.path != export_target
    assert res_rename.path.read_text(encoding="utf-8") == "# New Notes\nUpdated.\n"
    assert export_target.read_text(encoding="utf-8") == "# Existing Disk Content\nDo not lose.\n"

    # 3. Replace path -> disk atomically replaced AND prior disk content preserved in revision history
    res_replace = wb.export_current_to(
        export_target,
        fmt="md",
        overwrite_handler=lambda old, _sug: OverwriteResponse("replace", old),
    )
    assert res_replace.status == "replaced"
    assert export_target.read_text(encoding="utf-8") == "# New Notes\nUpdated.\n"
    updated_rec = wb.store.get_artifact("notes-1")
    assert updated_rec is not None
    assert any("Existing Disk Content" in rev.content for rev in updated_rec.revisions)

    # Verify OverwriteConfirmDialog buttons directly
    dlg = OverwriteConfirmDialog(export_target, tmp_path / "exported_notes (1).md")
    dlg._choose_rename()
    assert dlg.response.decision == "rename"
    assert dlg.response.target_path == tmp_path / "exported_notes (1).md"
    dlg._choose_replace()
    assert dlg.response.decision == "replace"
    dlg._choose_cancel()
    assert dlg.response.decision == "cancel"


def test_shell_side_by_side_inspection_with_active_conversation(tmp_path: Path) -> None:
    app = _ensure_app()
    cfg = _make_config(tmp_path)
    ctx = ShellContext.create(cfg, create_runtime=False, auto_connect_quit=False)
    tm = ThemeManager(app)
    win = JarvisShellWindow(ctx, tm, restore_state=False)
    try:
        # Open an artifact from the conversation -> drawer opens side-by-side without clearing conversation
        card = ArtifactCard.create("summary.md", kind="markdown", content="# Summary\nSide by side.\n")
        win._on_artifact_opened("turn-99", card)
        assert win.is_workspace_visible
        assert win.workspace_drawer.active_tab() == "artifacts"
        assert win.artifact_workbench.current_record is not None
        assert win.artifact_workbench.current_record.provenance.turn_id == "turn-99"
        assert win.center_panel.isVisible() or not win.center_panel.isHidden()

        # Open a diff from conversation -> opens in DiffViewerWidget
        diff = ProposedFileChange.from_diff(
            "jarvis/demo.py",
            "--- a/jarvis/demo.py\n+++ b/jarvis/demo.py\n@@ -1,2 +1,2 @@\n-x = 1\n+x = 2\n",
        )
        win._on_diff_inspect_requested("turn-99", [diff])
        assert win.workspace_drawer.active_tab() == "diffs"
        assert "+x = 2" in win.diff_viewer.unified_text
    finally:
        win.close()
        ctx.adapter.shutdown()
