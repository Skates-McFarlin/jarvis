"""Tests and verification benchmarks for Step 5B rich turn elements and interactive controls."""

from __future__ import annotations

import ast
from dataclasses import dataclass, replace
import os
from pathlib import Path
import statistics
import tempfile
import threading
import time
import unittest

from PySide6.QtCore import QBuffer, QByteArray, QCoreApplication, QEvent, QEventLoop, QIODevice, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter
from PySide6.QtWidgets import QApplication, QStyleOptionViewItem

from jarvis.config import Config
from jarvis.desktop_turn import SourceLink
from jarvis.runtime import Result
from jarvis.runtime_events import EventEmitter
from jarvis.screen_review import ScreenResult
from jarvis.tool_flow import Receipt, ToolFlow
from jarvis.ui import (
    ArtifactCard,
    BoundedImageCache,
    CitationItem,
    ImageAttachment,
    JarvisShellWindow,
    PermissionCard,
    ProposedFileChange,
    ShellContext,
    ThemeManager,
    ThemeMode,
    ToolActivityItem,
    ToolActivitySummary,
    TranscriptListView,
    TranscriptMessage,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
UI_DIR = ROOT_DIR / "jarvis" / "ui"


def _get_or_create_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_config(state_dir: Path) -> Config:
    base = Config.load(ROOT_DIR / "jarvis.toml")
    return replace(base, state_dir=state_dir, project="rich-turns-test")


def _process_events(ms: int = 25) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def _wait_until(predicate, timeout_s: float = 4.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if predicate():
            return True
        _process_events(20)
    return bool(predicate())


def _make_png_bytes(width: int = 320, height: int = 180) -> bytes:
    img = QImage(width, height, QImage.Format.Format_ARGB32)
    img.fill(QColor("#2563EB"))
    painter = QPainter(img)
    painter.fillRect(20, 20, width - 40, height - 40, QColor("#F8FAFC"))
    painter.end()
    buf = QByteArray()
    qbuf = QBuffer(buf)
    qbuf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(qbuf, "PNG")
    qbuf.close()
    return bytes(buf)


def _click_at(view: TranscriptListView, pos: QPoint) -> None:
    ev = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(pos),
        QPointF(pos),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    view.mouseReleaseEvent(ev)


class _SequencedRuntime:
    """Deterministic stub Runtime returning distinct replies on each generate() call."""

    def __init__(self, replies: list[str], delay_s: float = 0.002) -> None:
        self._replies = list(replies)
        self._delay_s = delay_s
        self.calls: list[list[dict]] = []

    def generate(
        self,
        messages,
        mode="fast",
        settings=None,
        on_text=None,
        cancel_after_first=False,
        cancel=None,
        **_kwargs,
    ) -> Result:
        self.calls.append(list(messages))
        text = self._replies.pop(0) if self._replies else f"Reply #{len(self.calls)}"
        if on_text is not None:
            for part in text.split(" "):
                if cancel is not None and cancel.is_set():
                    return Result(text="", finish_reason="canceled", canceled=True)
                on_text(part + " ")
                if self._delay_s > 0:
                    time.sleep(self._delay_s)
        return Result(text=text, finish_reason="stop", canceled=False)


@dataclass
class _FakeEdit:
    path: str
    _diff: str

    def diff(self) -> str:
        return self._diff


@dataclass
class _FakePreview:
    summary: str
    edits: tuple[_FakeEdit, ...]

    @property
    def diff(self) -> str:
        return "".join(e.diff() for e in self.edits)


class Step5BArchitectureTests(unittest.TestCase):
    """Ensure Step 5B preserves all Phase 2/3/5A architectural boundaries."""

    def test_no_webengine_inline_qss_or_set_index_widget_in_step5b(self) -> None:
        files = [
            UI_DIR / "turn_elements.py",
            UI_DIR / "transcript_model.py",
            UI_DIR / "conversation_workspace.py",
            UI_DIR / "workspace_drawer.py",
            UI_DIR / "shell.py",
        ]
        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("WebEngine", alias.name)
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn("WebEngine", node.module or "")
                    for alias in node.names:
                        self.assertNotIn("WebEngine", alias.name)
                elif isinstance(node, ast.Attribute):
                    self.assertNotEqual(node.attr, "setStyleSheet", f"Inline setStyleSheet in {path.name}:{node.lineno}")
                    self.assertNotEqual(node.attr, "setIndexWidget", f"Forbidden setIndexWidget in {path.name}:{node.lineno}")

    def test_backend_modules_never_import_pyside6(self) -> None:
        backend_files = [
            ROOT_DIR / "jarvis" / "state.py",
            ROOT_DIR / "jarvis" / "core.py",
            ROOT_DIR / "jarvis" / "turns.py",
            ROOT_DIR / "jarvis" / "desktop_turn.py",
            ROOT_DIR / "jarvis" / "runtime_controller.py",
        ]
        for path in backend_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(alias.name.startswith("PySide6"), f"PySide6 imported in {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith("PySide6"), f"PySide6 imported in {path.name}")


class RichTurnElementsAndDPITests(unittest.TestCase):
    """Verify citations, 150% DPI image/screenshot attachments, artifact cards, and collapsible tool summaries."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmp.name))
        self.theme = ThemeManager(self.app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_attachment_rendering_at_150_percent_dpi(self) -> None:
        png = _make_png_bytes(480, 270)
        cache = BoundedImageCache(maxsize=8)
        attachment = ImageAttachment.create(
            "Desktop capture",
            image_bytes=png,
            caption="Overview · 480x270",
            is_screenshot=True,
            regions_summary="9 regions",
        )
        pix_150 = cache.get_thumbnail(attachment, 240, 140, dpr=1.5)
        self.assertIsNotNone(pix_150)
        assert pix_150 is not None
        self.assertFalse(pix_150.isNull())
        self.assertAlmostEqual(pix_150.devicePixelRatio(), 1.5, places=2)
        # Physical width/height must be scaled for 1.5x DPI (360x203 or aspect-fitted within 360x210)
        self.assertGreater(pix_150.width(), 240)
        self.assertLessEqual(pix_150.width(), 360)
        self.assertLessEqual(pix_150.height(), 210)

        # Render full delegate row onto a 1.5x DPI QImage surface and verify clean paint
        view = TranscriptListView(theme_manager=self.theme)
        view.resize(740, 520)
        msg = TranscriptMessage.create(
            "assistant",
            "Reviewed the captured screenshot.",
            uid="dpi-msg",
            images=[attachment],
            citations=[CitationItem("W1  Docs", "https://example.com/docs")],
        )
        view.transcript_model.set_messages([msg])
        idx = view.transcript_model.index(0, 0)
        layout = view.delegate._get_or_build_layout(msg, 720)

        dpr = 1.5
        surface = QImage(int(720 * dpr), int(layout.total_height * dpr), QImage.Format.Format_ARGB32)
        surface.setDevicePixelRatio(dpr)
        surface.fill(Qt.GlobalColor.white)
        painter = QPainter(surface)
        option = QStyleOptionViewItem()
        option.rect = view.viewport().rect()
        option.rect.setWidth(720)
        option.rect.setHeight(layout.total_height)
        view.delegate.paint(painter, option, idx)
        painter.end()

        self.assertEqual(view.delegate._image_cache.__len__(), 1)
        view.close()

    def test_citations_artifacts_and_collapsible_tool_summary_open_secondary_workspace(self) -> None:
        ctx = ShellContext.create(self.cfg, auto_connect_quit=False, create_runtime=False)
        window = JarvisShellWindow(ctx, self.theme, owns_adapter=False, restore_state=False)
        window.resize(1160, 740)
        window.show()
        try:
            draft_path = Path(self.tmp.name) / "release-notes.md"
            draft_path.write_text("# Release Notes\n\nAll checks passed.\n", encoding="utf-8")

            msg = TranscriptMessage.create(
                "assistant",
                "Generated the release notes and verified sources.",
                uid="rich-1",
                citations=[CitationItem.from_any(SourceLink("D1  notes.md", draft_path, "lines 1-3"))],
                artifacts=[
                    ArtifactCard.create(
                        "release-notes.md",
                        path=draft_path,
                        kind="draft",
                        summary="Generated release draft",
                    )
                ],
                tool_activity=ToolActivitySummary(
                    items=[
                        ToolActivityItem("file_read", "outcome", "read", target="notes.md"),
                        ToolActivityItem("draft_create", "outcome", "created", target="release-notes.md"),
                    ],
                    expanded=False,
                ),
            )
            window.conversation_workspace.set_messages([msg])
            _process_events(30)
            view = window.transcript_view
            view.grab()

            idx = view.transcript_model.index(0, 0)
            item_rect = view.visualRect(idx)
            card_origin = QPoint(item_rect.left() + 12, item_rect.top() + 5)
            layout_collapsed = view.delegate._get_or_build_layout(msg, view.viewport().width())
            collapsed_h = layout_collapsed.total_height

            # 1. Click collapsible tool-activity header -> expands and grows row height
            tool_act = next(a for a in layout_collapsed.actions if a.kind == "tool_toggle")
            _click_at(view, tool_act.rect.center() + card_origin)
            self.assertTrue(msg.tool_activity.expanded)
            layout_expanded = view.delegate._get_or_build_layout(msg, view.viewport().width())
            self.assertGreater(layout_expanded.total_height, collapsed_h)

            # 2. Click citation chip -> opens secondary workspace drawer to 'sources' tab
            cite_act = next(a for a in layout_expanded.actions if a.kind == "citation")
            _click_at(view, cite_act.rect.center() + card_origin)
            self.assertTrue(window.is_workspace_visible)
            self.assertEqual(window.workspace_drawer.active_tab(), "sources")
            self.assertIsNotNone(window.workspace_drawer.current_source)
            self.assertIn("notes.md", window.workspace_drawer.current_source.label)

            # 3. Click generated artifact card -> opens secondary workspace drawer to 'artifacts' tab
            art_act = next(a for a in layout_expanded.actions if a.kind == "artifact")
            _click_at(view, art_act.rect.center() + card_origin)
            self.assertTrue(window.is_workspace_visible)
            self.assertEqual(window.workspace_drawer.active_tab(), "artifacts")
            self.assertIsNotNone(window.workspace_drawer.current_artifact)
            self.assertEqual(window.workspace_drawer.current_artifact.title, "release-notes.md")
        finally:
            window.close()
            ctx.adapter.shutdown()


class InlinePermissionApprovalTests(unittest.TestCase):
    """Verify inline approval/denial round-trips and diff inspection via Phase 2A PermissionGate."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmp.name))
        self.theme = ThemeManager(self.app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_inline_approve_deny_and_inspect_diff_round_trip(self) -> None:
        ctx = ShellContext.create(self.cfg, auto_connect_quit=False, create_runtime=False)
        window = JarvisShellWindow(ctx, self.theme, owns_adapter=False, restore_state=False)
        window.resize(1160, 740)
        window.show()
        try:
            sample_diff = "--- a/app.py\n+++ b/app.py\n@@ -1,2 +1,2 @@\n-old = 1\n+new = 2\n"
            preview = _FakePreview("Update app.py constant", (_FakeEdit("app.py", sample_diff),))

            # Round-trip 1: Inspect Diff -> Approve
            decisions: list[str] = []
            done_approve = threading.Event()

            def run_with_approval(handle, emitter: EventEmitter, gate) -> None:
                emitter.run_started(kind="workspace", prompt="Update constant")
                dec = gate.request(
                    emitter,
                    tool="workspace_apply",
                    summary=preview.summary,
                    details=preview.diff,
                    idempotency_key="idem-approve-1",
                    payload=preview,
                    cancel=handle.cancel,
                )
                decisions.append(dec.decision)
                emitter.run_completed(status="applied" if dec.approved else "rejected", text="Done.")
                done_approve.set()

            ctx.adapter.submit_custom(run_with_approval, kind="workspace", turn_id="perm-turn-1")

            self.assertTrue(
                _wait_until(
                    lambda: (
                        window.conversation_workspace.model.rowCount() > 0
                        and window.conversation_workspace.model.message_at(0).permission is not None
                    )
                )
            )
            view = window.transcript_view
            view.grab()
            idx = view.transcript_model.index(0, 0)
            msg = view.transcript_model.message_at(0)
            self.assertEqual(msg.permission.status, "pending")
            self.assertEqual(len(msg.permission.file_changes), 1)

            item_rect = view.visualRect(idx)
            card_origin = QPoint(item_rect.left() + 12, item_rect.top() + 5)
            _, rich_actions, _ = view.delegate._streaming_rich_layout(
                msg, view.delegate._content_width_for(view.viewport().width())
            )

            # Click Inspect Diff -> opens secondary workspace drawer 'diffs' tab
            inspect_act = next(a for a in rich_actions if a.kind == "inspect_diff")
            _click_at(view, inspect_act.rect.center() + card_origin)
            self.assertTrue(window.is_workspace_visible)
            self.assertEqual(window.workspace_drawer.active_tab(), "diffs")
            self.assertIn("+new = 2", window.workspace_drawer.current_diff_text)

            # Click Approve -> unblocks Phase 2A PermissionGate and marks card Approved
            approve_act = next(a for a in rich_actions if a.kind == "permission_approve")
            _click_at(view, approve_act.rect.center() + card_origin)
            # Duplicate click must remain idempotent no-op
            _click_at(view, approve_act.rect.center() + card_origin)

            self.assertTrue(done_approve.wait(timeout=3.0))
            self.assertTrue(_wait_until(lambda: msg.permission.status == "approved"))
            self.assertEqual(decisions, ["approved"])

            # Round-trip 2: ToolFlow with require_permission=True -> Deny
            task_id = ctx.state.create("admin", "Tool approval test")
            tool_flow = ToolFlow(self.cfg, ctx.state)
            ctx.adapter.submit_tool_action(
                tool_flow,
                task_id,
                "draft_create",
                '{"name":"denied.md","content":"hello"}',
                intent_id="intent-deny-1",
                require_permission=True,
                summary="Create denied.md draft",
                turn_id="perm-turn-2",
            )
            self.assertTrue(
                _wait_until(
                    lambda: (
                        window.conversation_workspace.model.row_for_turn("perm-turn-2") >= 0
                        and window.conversation_workspace.model.message_at(
                            window.conversation_workspace.model.row_for_turn("perm-turn-2")
                        ).permission
                        is not None
                    )
                )
            )
            row2 = window.conversation_workspace.model.row_for_turn("perm-turn-2")
            msg2 = window.conversation_workspace.model.message_at(row2)
            req_id = msg2.permission.request_id
            # Trigger Deny directly through TranscriptListView's permission channel
            view.permission_decision_requested.emit(req_id, False)
            self.assertTrue(_wait_until(lambda: msg2.permission.status == "denied"))
            # Draft file must NOT have been written when permission was denied
            self.assertFalse((tool_flow.draft_root / "denied.md").exists())
        finally:
            window.close()
            ctx.adapter.shutdown()


class BranchingAndSearchTests(unittest.TestCase):
    """Verify edit-and-resubmit, regenerate, lossless branch switching, and in-conversation search."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmp.name))
        self.theme = ThemeManager(self.app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_edit_regenerate_and_branch_switching_preserve_sibling_history(self) -> None:
        runtime = _SequencedRuntime([
            "Original answer one.",
            "Original answer two.",
            "Edited branch answer one.",
            "Regenerated answer two.",
        ])
        ctx = ShellContext.create(self.cfg, runtime=runtime, auto_connect_quit=False, create_runtime=False)
        window = JarvisShellWindow(ctx, self.theme, owns_adapter=False, restore_state=False)
        window.resize(1100, 720)
        window.show()
        try:
            # Turn 1
            window.composer_input.setPlainText("Prompt one")
            window.submit_composer_prompt()
            self.assertTrue(_wait_until(lambda: window._active_turn_id is None))

            # Turn 2
            window.composer_input.setPlainText("Prompt two")
            window.submit_composer_prompt()
            self.assertTrue(_wait_until(lambda: window._active_turn_id is None))

            model = window.conversation_workspace.model
            self.assertEqual(model.rowCount(), 4)
            t1_db_id = model.message_at(0).branch.turn_db_id
            self.assertIsNotNone(t1_db_id)

            # Edit & resubmit Turn 1 -> creates sibling branch at root without deleting Turn 1 or Turn 2
            self.assertTrue(window.conversation_workspace.begin_edit_prompt(0))
            self.assertTrue(window.conversation_workspace.prompt_edit_bar.isVisible())
            window.conversation_workspace.prompt_edit_bar.editor.setPlainText("Prompt one edited")
            window.conversation_workspace.prompt_edit_bar.submit()
            self.assertTrue(_wait_until(lambda: window._active_turn_id is None and model.rowCount() == 2))

            self.assertEqual(model.message_at(0).text, "Prompt one edited")
            self.assertEqual(model.message_at(1).text, "Edited branch answer one.")
            self.assertEqual(model.message_at(0).branch.sibling_count, 2)
            self.assertEqual(model.message_at(0).branch.sibling_index, 1)

            # Switch back to sibling 1/2 via mouse click on branch_prev button -> restores Turn 1 AND Turn 2!
            view = window.transcript_view
            view.grab()
            idx0 = model.index(0, 0)
            item_rect = view.visualRect(idx0)
            card_origin = QPoint(item_rect.left() + 12, item_rect.top() + 5)
            layout0 = view.delegate._get_or_build_layout(model.message_at(0), view.viewport().width())
            prev_act = next(a for a in layout0.actions if a.kind == "branch_prev")
            _click_at(view, prev_act.rect.center() + card_origin)

            self.assertEqual(model.rowCount(), 4)
            self.assertEqual(model.message_at(0).text, "Prompt one")
            self.assertEqual(model.message_at(1).text, "Original answer one.")
            self.assertEqual(model.message_at(2).text, "Prompt two")
            self.assertEqual(model.message_at(3).text, "Original answer two.")
            self.assertEqual(model.message_at(0).branch.sibling_index, 0)

            # Regenerate Turn 2 -> creates sibling answer under Turn 1 while keeping original Turn 2!
            self.assertTrue(window.conversation_workspace.request_regenerate(3))
            self.assertTrue(
                _wait_until(
                    lambda: (
                        window._active_turn_id is None
                        and model.rowCount() == 4
                        and model.message_at(3).text == "Regenerated answer two."
                    )
                )
            )
            self.assertEqual(model.message_at(3).branch.sibling_count, 2)
            self.assertEqual(model.message_at(3).branch.sibling_index, 1)

            # Switch Turn 2 back to original answer -> still preserved!
            orig_t2_id = model.message_at(3).branch.prev_sibling_id()
            self.assertIsNotNone(orig_t2_id)
            window.switch_conversation_branch(orig_t2_id)
            self.assertEqual(model.message_at(3).text, "Original answer two.")

            # Switch Turn 1 forward to edited branch -> still preserved!
            edited_t1_id = model.message_at(0).branch.next_sibling_id()
            self.assertIsNotNone(edited_t1_id)
            window.switch_conversation_branch(edited_t1_id)
            self.assertEqual(model.rowCount(), 2)
            self.assertEqual(model.message_at(0).text, "Prompt one edited")
        finally:
            window.close()
            ctx.adapter.shutdown()

    def test_in_conversation_search_jump_and_highlight(self) -> None:
        ctx = ShellContext.create(self.cfg, auto_connect_quit=False, create_runtime=False)
        window = JarvisShellWindow(ctx, self.theme, owns_adapter=False, restore_state=False)
        window.resize(1000, 680)
        window.show()
        try:
            ws = window.conversation_workspace
            ws.set_messages([
                TranscriptMessage.create("user", "Check alpha token in config.", uid="s0"),
                TranscriptMessage.create("assistant", "Found alpha in `alpha.toml`.", uid="s1"),
                TranscriptMessage.create("user", "No match here.", uid="s2"),
                TranscriptMessage.create("assistant", "Final alpha verification complete.", uid="s3"),
            ])
            ws.open_search()
            self.assertTrue(ws.search_bar.isVisible())
            count = ws.search_conversation("alpha")
            self.assertEqual(count, 4)  # row 0 (1), row 1 (2), row 3 (1)
            self.assertEqual(ws.search_bar.match_label.text(), "1 of 4")
            self.assertEqual(ws.transcript_view.currentIndex().row(), 0)
            self.assertEqual(ws.transcript_view.delegate._search_query, "alpha")

            # Jump next through matches and wrap around
            self.assertEqual(ws.next_search_match(), 1)
            self.assertEqual(ws.search_bar.match_label.text(), "2 of 4")
            self.assertEqual(ws.next_search_match(), 1)
            self.assertEqual(ws.next_search_match(), 3)
            self.assertEqual(ws.search_bar.match_label.text(), "4 of 4")
            self.assertEqual(ws.next_search_match(), 0)  # wraps to first

            # Jump previous wraps back to last
            self.assertEqual(ws.prev_search_match(), 3)
            self.assertEqual(ws.search_bar.match_label.text(), "4 of 4")

            # Paint with active highlight to ensure QAbstractTextDocumentLayout selection path succeeds cleanly
            ws.transcript_view.grab()

            ws.close_search()
            self.assertFalse(ws.search_bar.isVisible())
            self.assertEqual(ws.transcript_view.delegate._search_query, "")
        finally:
            window.close()
            ctx.adapter.shutdown()


class Step5BTypingLatencyRegressionTest(unittest.TestCase):
    """Ensure rich turn elements do not regress Step 5A composer typing latency during 60 tok/s streaming."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmp.name))
        self.theme = ThemeManager(self.app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_typing_latency_with_rich_turn_elements_no_regression(self) -> None:
        ctx = ShellContext.create(self.cfg, auto_connect_quit=False, create_runtime=False)
        window = JarvisShellWindow(ctx, self.theme, owns_adapter=False, restore_state=False)
        window.resize(1100, 720)
        window.show()
        try:
            png = _make_png_bytes(240, 135)
            seed: list[TranscriptMessage] = []
            for i in range(60):
                if i % 2 == 0:
                    seed.append(TranscriptMessage.create("user", f"Prompt {i}", uid=f"rich-seed-{i}"))
                else:
                    seed.append(
                        TranscriptMessage.create(
                            "assistant",
                            f"Result {i} with `code_{i}`.",
                            uid=f"rich-seed-{i}",
                            citations=[CitationItem(f"W{i} Source", f"https://example.com/{i}")],
                            images=[ImageAttachment.create(f"Capture {i}", image_bytes=png, is_screenshot=True)] if i % 10 == 1 else (),
                            artifacts=[ArtifactCard.create(f"draft_{i}.md", kind="draft")] if i % 6 == 1 else (),
                            tool_activity=ToolActivitySummary([ToolActivityItem("file_read", "outcome", "read")]),
                        )
                    )
            window.conversation_workspace.set_messages(seed)
            _process_events(30)

            turn_id = "bench-5b-60tps"
            window.conversation_workspace.begin_user_turn("Stream with rich history", turn_id)
            started = threading.Event()
            stop = threading.Event()

            def stream_60_tps(_handle, emitter: EventEmitter, _gate) -> None:
                emitter.run_started(kind="turn", prompt="Stream with rich history")
                started.set()
                tokens = ["Token ", "**stream** ", "`code` ", "batch ", "update.\n\n"]
                idx = 0
                interval = 1.0 / 60.0
                next_t = time.perf_counter()
                while not stop.is_set() and idx < 150:
                    emitter.token_delta(tokens[idx % len(tokens)])
                    idx += 1
                    next_t += interval
                    sleep_for = next_t - time.perf_counter()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                emitter.run_completed(status="completed")

            ctx.adapter.submit_custom(stream_60_tps, kind="turn", turn_id=turn_id)
            self.assertTrue(started.wait(timeout=2.0))
            _process_events(40)

            window.composer_input.setFocus()
            latencies_ms: list[float] = []
            sample = "Typing smoothly with rich turn cards and streaming active!"
            for ch in sample:
                QCoreApplication.processEvents()
                key_ev = QKeyEvent(
                    QEvent.Type.KeyPress,
                    ord(ch.upper()) if ch.isalpha() else Qt.Key.Key_Space,
                    Qt.KeyboardModifier.NoModifier,
                    ch,
                )
                t0 = time.perf_counter()
                QCoreApplication.sendEvent(window.composer_input, key_ev)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                time.sleep(0.008)

            stop.set()
            _process_events(80)

            latencies_ms.sort()
            p50 = statistics.median(latencies_ms)
            p95 = latencies_ms[int(len(latencies_ms) * 0.95)]
            self.assertEqual(window.composer_input.toPlainText(), sample)
            self.assertLess(p50, 1.0, f"Composer typing p50={p50:.3f} ms (limit <1.0 ms)")
            self.assertLess(p95, 3.0, f"Composer typing p95={p95:.3f} ms (limit <3.0 ms)")
        finally:
            window.close()
            ctx.adapter.shutdown()


if __name__ == "__main__":
    unittest.main()
