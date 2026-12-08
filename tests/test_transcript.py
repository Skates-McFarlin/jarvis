"""Tests and automated performance benchmarks for Step 5A conversation transcript & streaming renderer."""

from __future__ import annotations

import ast
from dataclasses import replace
import gc
import os
from pathlib import Path
import statistics
import tempfile
import threading
import time
import tracemalloc
import unittest

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QGuiApplication, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QAbstractItemView, QApplication, QProgressBar

from jarvis.config import Config
from jarvis.runtime import Result
from jarvis.runtime_events import EventEmitter, PhaseChangedEvent, TokenDeltaEvent, ToolProgressEvent
from jarvis.ui import (
    ConversationWorkspace,
    ExecutionStatusBar,
    IncrementalMarkdownParser,
    JarvisShellWindow,
    ShellContext,
    ThemeManager,
    ThemeMode,
    TranscriptListView,
    TranscriptMessage,
    format_runtime_status,
    parse_markdown,
    sanitize_status_text,
)
from jarvis.ui.tokens import DARK_THEME, HIGH_CONTRAST_THEME, LIGHT_THEME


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
    return replace(base, state_dir=state_dir, project="transcript-test")


def _process_events(ms: int = 30) -> None:
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class _FakeStreamingRuntime:
    """Minimal Runtime stub that streams tokens through Core/Turns/DesktopTurn."""

    def __init__(self, chunks: list[str], delay_s: float = 0.005) -> None:
        self._chunks = chunks
        self._delay_s = delay_s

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
        out: list[str] = []
        for chunk in self._chunks:
            if cancel is not None and cancel.is_set():
                return Result(text="".join(out), finish_reason="canceled", canceled=True)
            out.append(chunk)
            if on_text is not None:
                on_text(chunk)
            if self._delay_s > 0:
                time.sleep(self._delay_s)
        return Result(text="".join(out), finish_reason="stop", canceled=False)


class Step5AArchitectureConstraintsTests(unittest.TestCase):
    """Verify no QWebEngineView, no inline setStyleSheet, and no setIndexWidget."""

    def test_no_webengine_inline_qss_or_set_index_widget(self) -> None:
        step5a_files = [
            UI_DIR / "markdown_stream.py",
            UI_DIR / "transcript_model.py",
            UI_DIR / "execution_status.py",
            UI_DIR / "conversation_workspace.py",
            UI_DIR / "shell.py",
        ]
        for path in step5a_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("WebEngine", alias.name, f"Forbidden WebEngine import in {path.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn("WebEngine", mod, f"Forbidden WebEngine import in {path.name}")
                    for alias in node.names:
                        self.assertNotIn("WebEngine", alias.name, f"Forbidden WebEngine import in {path.name}")
                elif isinstance(node, ast.Name):
                    self.assertNotEqual(node.id, "QWebEngineView", f"Forbidden QWebEngineView in {path.name}:{node.lineno}")
                elif isinstance(node, ast.Attribute):
                    self.assertNotEqual(
                        node.attr,
                        "QWebEngineView",
                        f"Forbidden QWebEngineView in {path.name}:{node.lineno}",
                    )
                    self.assertNotEqual(
                        node.attr,
                        "setStyleSheet",
                        f"Inline setStyleSheet() in {path.name}:{node.lineno}",
                    )
                    self.assertNotEqual(
                        node.attr,
                        "setIndexWidget",
                        f"Forbidden setIndexWidget() in {path.name}:{node.lineno}",
                    )


class StreamingMarkdownAndHighlightingTests(unittest.TestCase):
    """Verify streamed Markdown structures, syntax highlighting, escaping, and incremental parsing."""

    def test_markdown_blocks_and_syntax_highlighting(self) -> None:
        sample = (
            "# Release Summary\n\n"
            "Here is **bold**, *italic*, `inline_code()`, and a [link](https://example.com).\n\n"
            "> Important note about <script>alert(1)</script> safety.\n\n"
            "- First item\n"
            "- Second item\n\n"
            "| Metric | Target |\n"
            "| --- | --- |\n"
            "| Typing p50 | <1 ms |\n"
            "| Scroll | 5,000+ rows |\n\n"
            "```python\n"
            "def greet(name: str) -> str:\n"
            "    # say hello\n"
            "    return f'Hello, {name}'\n"
            "```\n"
        )
        for tokens in (LIGHT_THEME, DARK_THEME, HIGH_CONTRAST_THEME):
            blocks = parse_markdown(sample, tokens)
            kinds = [b.kind for b in blocks]
            self.assertEqual(kinds, ["heading", "paragraph", "blockquote", "list", "table", "code"])
            self.assertEqual(blocks[0].level, 1)
            self.assertIn("<b>bold</b>", blocks[1].html_body)
            self.assertIn("<i>italic</i>", blocks[1].html_body)
            self.assertIn("inline_code()", blocks[1].html_body)
            self.assertIn("https://example.com", blocks[1].html_body)
            # Raw HTML must be escaped
            self.assertNotIn("<script>", blocks[2].html_body)
            self.assertIn("&lt;script&gt;", blocks[2].html_body)
            # Table rendered with headers & cells
            self.assertIn("<th", blocks[4].html_body)
            self.assertIn("Typing p50", blocks[4].html_body)
            # Fenced code block preserves raw code_text without fences and applies syntax spans
            code_block = blocks[5]
            self.assertEqual(code_block.language, "python")
            self.assertEqual(
                code_block.code_text,
                "def greet(name: str) -> str:\n    # say hello\n    return f'Hello, {name}'",
            )
            self.assertIn("<span style=", code_block.html_body)

    def test_incremental_parser_commits_blocks_once_without_reparsing(self) -> None:
        parser = IncrementalMarkdownParser(LIGHT_THEME)
        parser.append("# Heading\n\n")
        self.assertEqual(len(parser.committed_blocks), 1)
        self.assertEqual(parser.committed_builds, 1)

        parser.append("First paragraph ")
        parser.append("with more text.\n\n")
        self.assertEqual(len(parser.committed_blocks), 2)
        self.assertEqual(parser.committed_builds, 2)
        first_committed_obj = parser.committed_blocks[0]
        second_committed_obj = parser.committed_blocks[1]

        # Stream a fenced code block token-by-token
        for token in ["```python\n", "x = ", "42\n", "print(x)\n", "```\n"]:
            parser.append(token)
        self.assertEqual(len(parser.committed_blocks), 3)
        self.assertEqual(parser.committed_builds, 3)
        # Earlier committed blocks are identical object instances (never rebuilt)
        self.assertIs(parser.committed_blocks[0], first_committed_obj)
        self.assertIs(parser.committed_blocks[1], second_committed_obj)
        self.assertEqual(parser.committed_blocks[2].code_text, "x = 42\nprint(x)")


class TruthfulExecutionStatusTests(unittest.TestCase):
    """Verify truthful status strictly from real runtime events with no progress bars or CoT."""

    def test_status_mapping_and_chain_of_thought_filtering(self) -> None:
        _get_or_create_app()
        bar = ExecutionStatusBar()
        self.assertFalse(bar.isVisible())
        self.assertEqual(bar.findChildren(QProgressBar), [])

        # Chain-of-thought tags must never leak into status text
        sanitized = sanitize_status_text("<think>secret internal reasoning</think> Searching")
        self.assertNotIn("secret internal reasoning", sanitized)
        self.assertEqual(sanitized, "Searching")

        phase_ev = PhaseChangedEvent(
            turn_id="t1",
            run_id="r1",
            phase="<think>private chain</think> Searching",
        )
        bar.apply_event(phase_ev)
        self.assertEqual(bar.status_text, "Searching")
        self.assertTrue(bar.isVisible())

        tool_ev = ToolProgressEvent(
            turn_id="t1",
            run_id="r1",
            tool="web_search",
            stage="running",
            status="active",
        )
        bar.apply_event(tool_ev)
        self.assertIn("web search", bar.status_text.lower())

        tok_ev = TokenDeltaEvent(turn_id="t1", run_id="r1", text="Hello")
        bar.apply_event(tok_ev)
        self.assertEqual(bar.status_text, "Generating")

        self.assertIsNotNone(format_runtime_status(tok_ev))
        bar.close()


class CopyActionsAndShellWiringTests(unittest.TestCase):
    """Verify per-message copy, per-code-block copy, and end-to-end Turns/DesktopTurn wiring."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmp.name))
        self.theme = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=True,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_per_message_and_per_code_block_copy_hit_testing(self) -> None:
        view = TranscriptListView(theme_manager=self.theme)
        view.resize(720, 520)
        view.show()

        markdown = (
            "Here is a snippet:\n\n"
            "```python\n"
            "def add(a, b):\n"
            "    return a + b\n"
            "```\n\n"
            "And another:\n\n"
            "```json\n"
            '{"ok": true}\n'
            "```\n"
        )
        view.transcript_model.set_messages([TranscriptMessage.create("assistant", markdown, uid="m1")])
        _process_events(30)
        view.grab()  # Trigger paint so exact layout rects are cached

        idx = view.transcript_model.index(0, 0)
        item_rect = view.visualRect(idx)
        layout = view.delegate._get_or_build_layout(view.transcript_model.message_at(0), view.viewport().width())

        copied_msgs: list[tuple[str, str]] = []
        copied_codes: list[tuple[str, int, str]] = []
        view.message_copied.connect(lambda uid, txt: copied_msgs.append((uid, txt)))
        view.code_copied.connect(lambda uid, cidx, txt: copied_codes.append((uid, cidx, txt)))

        # Click per-message Copy button
        card_origin = QPoint(item_rect.left() + 12, item_rect.top() + 5)
        msg_btn_center = layout.copy_message_rect.center() + card_origin
        click_ev = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(msg_btn_center),
            QPointF(msg_btn_center),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        view.mouseReleaseEvent(click_ev)
        self.assertEqual(len(copied_msgs), 1)
        self.assertEqual(copied_msgs[0][1], markdown)
        self.assertEqual(QGuiApplication.clipboard().text(), markdown)
        self.assertEqual(view.delegate._copied_key, ("m1", None))

        # Click first code block Copy button
        code_blocks = [b for b in layout.blocks if b.block.kind == "code"]
        self.assertEqual(len(code_blocks), 2)
        code_btn_center = code_blocks[0].code_copy_rect.center() + card_origin
        click_code_ev = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(code_btn_center),
            QPointF(code_btn_center),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        view.mouseReleaseEvent(click_code_ev)
        self.assertEqual(len(copied_codes), 1)
        self.assertEqual(copied_codes[0][1], 0)
        self.assertEqual(copied_codes[0][2], "def add(a, b):\n    return a + b")
        self.assertEqual(QGuiApplication.clipboard().text(), "def add(a, b):\n    return a + b")
        self.assertEqual(view.delegate._copied_key, ("m1", 0))

        # Programmatic second code block copy
        self.assertTrue(view.copy_code_block(0, 1))
        self.assertEqual(QGuiApplication.clipboard().text(), '{"ok": true}')
        view.close()

    def test_shell_wired_to_turns_and_desktop_turn_through_adapter(self) -> None:
        fake_runtime = _FakeStreamingRuntime(
            [
                "## Answer\n\n",
                "Here is the result:\n\n",
                "```python\n",
                "print('hello')\n",
                "```\n",
            ],
            delay_s=0.005,
        )
        ctx = ShellContext.create(
            self.cfg,
            runtime=fake_runtime,
            auto_connect_quit=False,
            create_runtime=False,
        )
        window = JarvisShellWindow(ctx, self.theme, owns_adapter=False, restore_state=False)
        window.resize(1100, 720)
        window.show()
        try:
            self.assertIsInstance(window.conversation_workspace, ConversationWorkspace)
            self.assertIsInstance(window.transcript_view, TranscriptListView)
            self.assertEqual(window.findChildren(QProgressBar), [])

            window.composer_input.setPlainText("Show me a hello snippet")
            window.submit_composer_prompt()

            # Wait for background DesktopTurn -> Turns -> QtRuntimeAdapter completion
            deadline = time.perf_counter() + 4.0
            while window._active_turn_id is not None and time.perf_counter() < deadline:
                _process_events(25)

            self.assertIsNone(window._active_turn_id)
            model = window.conversation_workspace.model
            self.assertEqual(model.rowCount(), 2)
            self.assertEqual(model.message_at(0).role, "user")
            self.assertEqual(model.message_at(0).text, "Show me a hello snippet")
            self.assertEqual(model.message_at(1).role, "assistant")
            self.assertIn("print('hello')", model.message_at(1).text)
            self.assertFalse(model.message_at(1).is_streaming)
            self.assertFalse(window.execution_status_bar.isVisible())

            # Verify existing SQLite history format is preserved and reloads cleanly
            saved_turns = ctx.state.history(window._active_task_id)
            self.assertEqual(len(saved_turns), 1)
            self.assertEqual(saved_turns[0]["user_text"], "Show me a hello snippet")
            self.assertIn("print('hello')", saved_turns[0]["final_text"])

            window.open_conversation(window._active_task_id)
            self.assertEqual(window.conversation_workspace.model.rowCount(), 2)
        finally:
            window.close()
            ctx.adapter.shutdown()


class Step5APerformanceBenchmarks(unittest.TestCase):
    """Automated performance & memory benchmarks required for Step 5A."""

    def setUp(self) -> None:
        self.app = _get_or_create_app()
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = _make_config(Path(self.tmp.name))
        self.theme = ThemeManager(
            self.app,
            initial_mode=ThemeMode.LIGHT,
            reduced_motion_override=True,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_benchmark_5000_messages_flat_memory_and_smooth_scrolling(self) -> None:
        view = TranscriptListView(theme_manager=self.theme)
        view.resize(760, 600)
        view.show()

        messages: list[TranscriptMessage] = []
        for i in range(5000):
            if i % 2 == 0:
                messages.append(
                    TranscriptMessage.create(
                        "user",
                        f"Question #{i // 2}: explain step {i} in the pipeline.",
                        uid=f"m-{i}",
                    )
                )
            elif i % 10 == 1:
                messages.append(
                    TranscriptMessage.create(
                        "assistant",
                        f"### Step {i}\n\n```python\ndef step_{i}(x):\n    return x * 2\n```\n",
                        uid=f"m-{i}",
                    )
                )
            else:
                messages.append(
                    TranscriptMessage.create(
                        "assistant",
                        f"Response #{i}: **verified** output with `status=ok` and concise summary.",
                        uid=f"m-{i}",
                    )
                )

        t0 = time.perf_counter()
        view.transcript_model.set_messages(messages)
        load_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(view.transcript_model.rowCount(), 5000)
        self.assertLess(load_ms, 50.0, f"5,000-message model load took {load_ms:.2f} ms")

        # Confirm zero setIndexWidget() usage
        self.assertIsNone(view.indexWidget(view.transcript_model.index(0, 0)))
        self.assertIsNone(view.indexWidget(view.transcript_model.index(4999, 0)))

        # Jump & paint across top, middle, and bottom
        t_jump = time.perf_counter()
        view.scrollTo(view.transcript_model.index(2500, 0), QAbstractItemView.ScrollHint.PositionAtCenter)
        view.scrollTo(view.transcript_model.index(4999, 0), QAbstractItemView.ScrollHint.PositionAtBottom)
        jump_ms = (time.perf_counter() - t_jump) * 1000.0
        self.assertLess(jump_ms, 100.0, f"5,000-item scroll jump took {jump_ms:.2f} ms")

        # Simulate 20 real-painted scroll frames across the full 5,000-item range
        vbar = view.verticalScrollBar()
        max_val = max(1, vbar.maximum())
        self.assertGreater(max_val, 100_000)
        frame_times_ms: list[float] = []
        for step in range(20):
            target = int((step / 19.0) * max_val)
            ts = time.perf_counter()
            vbar.setValue(target)
            view.viewport().grab()
            frame_times_ms.append((time.perf_counter() - ts) * 1000.0)

        p50_scroll = statistics.median(frame_times_ms)
        self.assertLess(p50_scroll, 16.0, f"Median scroll frame {p50_scroll:.2f} ms exceeded 16 ms budget")
        # Caches must be populated by real paints yet remain strictly bounded regardless of 5,000 rows
        self.assertGreater(view.delegate.layout_cache_size, 0)
        self.assertLessEqual(view.delegate.layout_cache_size, 48)
        self.assertLessEqual(view.delegate.doc_cache_size, 96)
        view.close()

    def test_benchmark_composer_typing_latency_during_60_tok_per_sec_streaming(self) -> None:
        ctx = ShellContext.create(self.cfg, auto_connect_quit=False, create_runtime=False)
        window = JarvisShellWindow(ctx, self.theme, owns_adapter=False, restore_state=False)
        window.resize(1100, 720)
        window.show()
        try:
            # Seed 200 existing messages to make the scenario realistic
            seed = [
                TranscriptMessage.create(
                    "user" if i % 2 == 0 else "assistant",
                    f"Existing turn {i} with `code_{i}` and **markdown**.",
                    uid=f"seed-{i}",
                )
                for i in range(200)
            ]
            window.conversation_workspace.set_messages(seed)
            _process_events(30)

            turn_id = "bench-60tps"
            window.conversation_workspace.begin_user_turn("Benchmark streaming", turn_id)
            streaming_started = threading.Event()
            stop_streaming = threading.Event()

            def stream_60_tps(_handle, emitter: EventEmitter, _permissions) -> None:
                emitter.run_started(kind="turn", prompt="Benchmark streaming")
                streaming_started.set()
                tokens = [
                    "Streaming ", "markdown ", "with ", "`inline` ", "and ", "**bold** ",
                    "text ", "at ", "60 ", "tokens ", "per ", "second.\n\n",
                    "```python\n", "def compute(n):\n", "    return n * n\n", "```\n\n",
                ]
                idx = 0
                interval = 1.0 / 60.0
                next_t = time.perf_counter()
                while not stop_streaming.is_set() and idx < 180:
                    emitter.token_delta(tokens[idx % len(tokens)])
                    idx += 1
                    next_t += interval
                    sleep_for = next_t - time.perf_counter()
                    if sleep_for > 0:
                        time.sleep(sleep_for)
                emitter.run_completed(status="completed")

            ctx.adapter.submit_custom(stream_60_tps, kind="turn", turn_id=turn_id)
            self.assertTrue(streaming_started.wait(timeout=2.0))
            _process_events(40)  # Warm up caches & Qt font shaping

            # Measure 60 real keystroke dispatches into composer_input during active 60 tok/s streaming
            window.composer_input.setFocus()
            latencies_ms: list[float] = []
            sample_text = "Typing into the composer smoothly while Jarvis streams markdown!"
            for ch in sample_text:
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

            stop_streaming.set()
            _process_events(80)

            latencies_ms.sort()
            p50 = statistics.median(latencies_ms)
            p95 = latencies_ms[int(len(latencies_ms) * 0.95)]

            self.assertEqual(window.composer_input.toPlainText(), sample_text)
            # Confirm earlier 200 seeded messages were never mutated during streaming
            self.assertEqual(window.conversation_workspace.model.message_at(0).version, 0)
            self.assertLess(p50, 1.0, f"Composer typing p50={p50:.3f} ms (limit <1.0 ms)")
            self.assertLess(p95, 3.0, f"Composer typing p95={p95:.3f} ms (limit <3.0 ms)")
        finally:
            window.close()
            ctx.adapter.shutdown()

    def test_benchmark_zero_memory_growth_during_long_streaming_turn(self) -> None:
        view = TranscriptListView(theme_manager=self.theme)
        view.resize(760, 600)
        view.show()

        # Run a warmup turn first so font/QTextDocument/regex one-time caches settle
        view.start_streaming_message("warmup-turn")
        for i in range(15):
            view.append_streaming_delta("warmup-turn", f"Warmup block {i}\n\n```python\nx = {i}\n```\n\n")
        view.finish_streaming_message("warmup-turn")
        view.transcript_model.clear()
        view.delegate.clear_caches()
        gc.collect()

        # Now stream a long turn of 120 blocks (paragraphs + fenced code blocks)
        # and verify caches stay strictly bounded and memory does not leak across repeated turns.
        tracemalloc.start()
        try:
            def run_long_turn(turn_id: str) -> None:
                view.start_streaming_message(turn_id)
                for b in range(60):
                    view.append_streaming_delta(turn_id, f"Paragraph {b}: streaming **tokens** and `code_{b}`.\n\n")
                    view.append_streaming_delta(
                        turn_id,
                        f"```python\ndef fn_{b}(v):\n    return v + {b}\n```\n\n",
                    )
                    # Periodically paint visible viewport as happens in live GUI
                    if b % 10 == 0:
                        view.viewport().repaint()
                self.assertLessEqual(view.delegate.doc_cache_size, 96)
                self.assertLessEqual(view.delegate.layout_cache_size, 48)
                view.finish_streaming_message(turn_id)

            # Cycle 1 establishes steady-state working set
            run_long_turn("long-turn-1")
            view.transcript_model.clear()
            view.delegate.clear_caches()
            gc.collect()
            baseline_cur, _ = tracemalloc.get_traced_memory()

            # Cycles 2..4 should show ~zero net memory growth once cleared
            for cycle in range(2, 5):
                run_long_turn(f"long-turn-{cycle}")
                view.transcript_model.clear()
                view.delegate.clear_caches()
                gc.collect()

            final_cur, _ = tracemalloc.get_traced_memory()
            growth_kb = (final_cur - baseline_cur) / 1024.0
            self.assertLess(
                growth_kb,
                64.0,
                f"Expected flat memory across long streaming turns, grew by {growth_kb:.1f} KiB",
            )
        finally:
            tracemalloc.stop()
            view.close()


if __name__ == "__main__":
    unittest.main()
