"""View-model for the quick overlay: a small window that answers questions about whatever app is in front."""

from __future__ import annotations

from threading import Event
import time
from typing import Any
from uuid import uuid4

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtQml import QmlElement, QmlSingleton

from .. import quick_context
from ..app_context import ShellContext
from ..config import JarvisError
from ..screen_uia import clean_lines
from ..voice import APPROVE_IN_WINDOW, AWAITING_APPROVAL
from .chat_vm import parse_structured_blocks, title_for

QML_IMPORT_NAME = "Jarvis.Bridge"
QML_IMPORT_MAJOR_VERSION = 1

POLL_MS = 15
# Longest the overlay waits before taking the keyboard, so typing after the shortcut reaches it.
FOCUS_SECONDS = 0.12
RECENT_COPY_SECONDS = 60
VOICE_WAIT_SECONDS = 3.0
LABELS = {"selection": "Selected text", "clipboard": "Clipboard", "window": "Window"}


@QmlElement
@QmlSingleton
class QuickVM(QObject):
    """One overlay conversation. It starts when the overlay opens and is kept in the chat history."""

    visibleChanged = Signal()
    contextChanged = Signal()
    replyChanged = Signal()
    activateRequested = Signal()
    mainWindowRequested = Signal()

    def __init__(
        self,
        context: ShellContext | None = None,
        app_state: Any | None = None,
        chat_vm: Any | None = None,
        overlay_vm: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._context, self._app_state, self._chat_vm, self._overlay_vm = context, app_state, chat_vm, overlay_vm
        self._visible = self._focused = False
        self._screen = [0, 0, 1280, 720]

        self._read: Any | None = None
        self._items: list[dict[str, Any]] = []
        self._context_ready = Event()
        self._context_ready.set()
        self._focus_by: float | None = None
        self._copied_at: float | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._poll)

        self._task_id: int | None = None
        self._turn_id = ""
        self._voice_turn_id = ""
        self._waiting_question = ""  # asked before the window was read
        self._question = self._answer = self._status = self._notice = ""

        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.dataChanged.connect(self._on_copied)
        if overlay_vm is not None:
            overlay_vm.wakeDetected.connect(self._on_wake)
        if context is not None:
            adapter = context.adapter
            adapter.phase_changed.connect(self._on_phase)
            adapter.token_delta.connect(self._on_token)
            adapter.run_completed.connect(self._on_completed)
            adapter.run_canceled.connect(self._on_canceled)
            adapter.run_error.connect(self._on_error)
            adapter.voice_state_changed.connect(self._on_voice_state)
            adapter.voice_transcript_updated.connect(self._on_voice_transcript)
            adapter.voice_response_delta.connect(self._on_voice_delta)
            adapter.voice_turn_completed.connect(self._on_voice_completed)

    # -- Properties --------------------------------------------------------

    @Property(bool, notify=visibleChanged)
    def visible(self) -> bool:
        return self._visible

    @Property("QVariantList", notify=visibleChanged)
    def screenArea(self) -> list[int]:
        """x, y, width and height of the screen to open on."""
        return list(self._screen)

    @Property("QVariantList", notify=contextChanged)
    def contextItems(self) -> list[dict[str, Any]]:
        return [{key: item[key] for key in ("kind", "label", "detail", "on")} for item in self._items]

    @Property(bool, notify=contextChanged)
    def reading(self) -> bool:
        return self._read is not None

    @Property(bool, notify=replyChanged)
    def busy(self) -> bool:
        return bool(self._turn_id or self._voice_turn_id or self._waiting_question)

    @Property(bool, notify=replyChanged)
    def voiceActive(self) -> bool:
        return bool(self._voice_turn_id)

    @Property(str, notify=replyChanged)
    def question(self) -> str:
        return self._question

    @Property(str, notify=replyChanged)
    def status(self) -> str:
        return self._status

    @Property(str, notify=replyChanged)
    def notice(self) -> str:
        return self._notice

    @Property(bool, notify=replyChanged)
    def hasAnswer(self) -> bool:
        return bool(self._answer)

    @Property(bool, notify=replyChanged)
    def canOpenChat(self) -> bool:
        return self._task_id is not None and bool(self._answer) and not self.busy

    @Property("QVariantList", notify=replyChanged)
    def answerBlocks(self) -> list[dict[str, Any]]:
        mode = self._app_state.themeMode if self._app_state is not None else "dark"
        return parse_structured_blocks(self._answer, theme_mode=mode)

    # -- Opening and closing -----------------------------------------------

    @Slot()
    def summon(self) -> None:
        """The shortcut: open over the current app, take the focus back, or close when already in use."""
        if self._visible and self._focused:
            self.close()
        elif self._visible and self.busy:
            self.activateRequested.emit()  # What the running question is about must not change.
        else:
            self._open(take_focus=True)

    @Slot(bool)
    def setFocused(self, focused: bool) -> None:
        self._focused = focused

    def _open(self, *, take_focus: bool) -> None:
        # Read first: once the overlay has the focus, the other app's selection is harder to find.
        self._read = quick_context.start_context()
        self._items = []
        self._context_ready.clear()
        self._focus_by = time.monotonic() + FOCUS_SECONDS if take_focus else None
        self._notice = ""
        if not self._visible:
            self._task_id = None
            self._question = self._answer = self._status = ""
            screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
            if screen is not None:
                area = screen.availableGeometry()
                self._screen = [area.x(), area.y(), area.width(), area.height()]
            self._visible = True
            self.visibleChanged.emit()
        self.contextChanged.emit()
        self.replyChanged.emit()
        self._timer.start()
        self._poll()

    @Slot()
    def close(self) -> None:
        """Hide the overlay and stop whatever it is doing."""
        self.stop()
        self._timer.stop()
        self._read, self._items = None, []  # Captured text is not kept.
        self._context_ready.set()
        if self._visible:
            self._visible = self._focused = False
            self.visibleChanged.emit()
        self.contextChanged.emit()

    @Slot()
    def stop(self) -> None:
        self._waiting_question = ""
        if self._turn_id and self._context is not None:
            self._context.adapter.cancel_turn(self._turn_id)
            self._turn_id, self._notice = "", "Stopped."
        if self._voice_turn_id:
            self._voice_turn_id = ""
            if self._overlay_vm is not None:
                self._overlay_vm.bargeInCancel()
        self._status = ""
        self.replyChanged.emit()

    # -- Context -----------------------------------------------------------

    @Slot()
    def _on_copied(self) -> None:
        # Copying an answer out of Jarvis does not make it something to ask about.
        self._copied_at = None if QGuiApplication.clipboard().ownsClipboard() else time.monotonic()

    def _clipboard_text(self) -> str:
        try:
            if quick_context.clipboard_is_private():
                return ""
        except (AttributeError, OSError):
            return ""
        limit = quick_context.MAX_CHARS
        return clean_lines(QGuiApplication.clipboard().text()[:limit + 1], limit)

    @Slot()
    def _poll(self) -> None:
        read = self._read
        if self._focus_by is not None and (read is None or read.selected.is_set()
                                           or time.monotonic() >= self._focus_by):
            self._focus_by = None
            self.activateRequested.emit()
        if self._focus_by is None and (read is None or read.done):
            self._timer.stop()
            self._finish_context(read)

    def _finish_context(self, read: Any | None) -> None:
        texts = {"selection": read.selection if read is not None else "", "clipboard": self._clipboard_text()}
        title = read.title if read is not None else ""
        items = [{"kind": kind, "text": text, "tree": None, "title": title if kind == "selection" else "",
                  "detail": f"{len(text):,} characters"} for kind, text in texts.items() if text.strip()]
        if read is not None and read.tree is not None:
            items.append({"kind": "window", "text": "", "tree": read.tree, "title": title,
                          "detail": title or "Untitled"})
        kinds = {item["kind"] for item in items}
        recent = self._copied_at is not None and time.monotonic() - self._copied_at <= RECENT_COPY_SECONDS
        # One source at a time keeps answers quick and on topic. The others are a click away.
        chosen = ("selection" if "selection" in kinds else "clipboard" if recent and "clipboard" in kinds
                  else "window")
        self._items = [{**item, "label": LABELS[item["kind"]], "on": item["kind"] == chosen} for item in items]
        self._read = None
        self._context_ready.set()
        self.contextChanged.emit()
        if self._waiting_question:
            question, self._waiting_question = self._waiting_question, ""
            self._submit(question)

    @Slot(str)
    def toggleContext(self, kind: str) -> None:
        self._items = [{**item, "on": not item["on"]} if item["kind"] == kind else item for item in self._items]
        self.contextChanged.emit()

    def _attachments(self, question: str) -> tuple[dict[str, str], ...]:
        found = []
        for item in self._items:
            if item["on"]:
                text = (quick_context.window_text(item["tree"], question) if item["tree"] is not None
                        else item["text"])
                found.append(quick_context.attachment(item["kind"], item["title"], text))
        return tuple(found)

    # -- Typed questions ---------------------------------------------------

    def _refuse(self, reason: str) -> bool:
        self._notice = reason
        self.replyChanged.emit()
        return False

    @Slot(str, result=bool)
    def ask(self, text: str) -> bool:
        """Send a question with the chosen context. Returns whether it was accepted."""
        question = text.strip()
        if not question or self.busy:
            return False
        if self._context is None or self._context.turns is None:
            return self._refuse("Local runtime backend is not configured.")
        if self._app_state is not None and self._app_state.modelSwitching:
            return self._refuse("Wait for the model to finish loading, then try again.")
        if self._app_state is not None and self._app_state.isStreaming:
            return self._refuse("Wait for the reply in the Jarvis window to finish, then try again.")
        self._question, self._answer, self._notice = question, "", ""
        if self._context_ready.is_set():
            return self._submit(question)
        self._waiting_question, self._status = question, "Reading the window…"
        self.replyChanged.emit()
        return True

    def _submit(self, question: str) -> bool:
        turn_id = uuid4().hex
        try:
            if self._task_id is None:
                self._task_id = int(self._context.state.create("admin", title_for(question)))
            self._turn_id, self._status = turn_id, "Thinking"
            if self._chat_vm is not None:
                self._chat_vm.show_elsewhere(turn_id)
            # Approval cards are shown only in the main window, so the overlay runs no tools.
            self._context.adapter.submit_turn(self._context.turns, self._task_id, question, turn_id=turn_id,
                                              tool_mode="off", attachments=self._attachments(question))
        except JarvisError as exc:
            self._turn_id = self._status = ""
            return self._refuse(str(exc))
        self.replyChanged.emit()
        return True

    def _mine(self, event: Any) -> bool:
        return bool(self._turn_id) and event.turn_id == self._turn_id

    def _finish(self, *, notice: str = "") -> None:
        self._turn_id = self._voice_turn_id = self._status = ""
        self._notice = notice
        self.replyChanged.emit()
        if self._chat_vm is not None and self._task_id is not None:
            self._chat_vm.refresh_after(self._task_id)

    @Slot(object)
    def _on_phase(self, event: Any) -> None:
        if self._mine(event):
            self._status = str(getattr(event, "label", "") or getattr(event, "phase", "") or self._status)
            self.replyChanged.emit()

    @Slot(object)
    def _on_token(self, event: Any) -> None:
        if self._mine(event):
            self._answer += event.text
            self.replyChanged.emit()

    @Slot(object)
    def _on_completed(self, event: Any) -> None:
        if self._mine(event):
            self._answer = event.text or self._answer
            cut = getattr(event.result, "cut_off", False) is True
            self._finish(notice="The answer reached its length limit." if cut else "")

    @Slot(object)
    def _on_canceled(self, event: Any) -> None:
        if self._mine(event):
            self._finish(notice="Stopped.")

    @Slot(object)
    def _on_error(self, event: Any) -> None:
        if self._mine(event):
            self._finish(notice=event.user_message or event.message or "Something went wrong.")

    # -- "Hey Jarvis" ------------------------------------------------------

    @Slot(str, int)
    def _on_wake(self, turn_id: str, task_id: int) -> None:
        """Open without taking the focus, and read the window while the user is still speaking."""
        turn = getattr(self._context.voice, "active", None) if self._context is not None else None
        if self.busy or turn is None or turn.id != turn_id:
            return  # A typed question is running, so the voice bar shows this one.
        self._overlay_vm.show_voice_elsewhere(turn_id)
        self._open(take_focus=False)
        self._voice_turn_id, self._task_id = turn_id, task_id
        self._question, self._answer, self._status = "", "", "Listening…"
        turn.context = lambda: self._voice_attachments(turn)
        self.replyChanged.emit()

    def _voice_attachments(self, turn: Any) -> tuple[dict[str, str], ...]:
        """Runs on the voice thread once the request is transcribed."""
        self._context_ready.wait(VOICE_WAIT_SECONDS)
        return self._attachments(turn.transcript) if self._voice_turn_id == turn.id else ()

    def _my_voice(self, event: Any) -> bool:
        return bool(self._voice_turn_id) and event.turn_id == self._voice_turn_id

    @Slot(object)
    def _on_voice_state(self, event: Any) -> None:
        if not self._my_voice(event):
            return
        if event.state in ("Ready", "Interrupted") and not event.transcript:
            self.close()  # Nothing was said after the phrase, or it was not the phrase at all.
        elif event.state == "Unavailable":
            self._finish(notice=event.detail or "Voice stopped.")
        elif event.state == "Interrupted":
            self._finish(notice="Stopped.")
        elif event.state != "Ready":
            self._status = (APPROVE_IN_WINDOW if event.phase == AWAITING_APPROVAL else
                            {"Listening": "Listening…", "Speaking": "Speaking…"}.get(event.state, "Thinking…"))
            self.replyChanged.emit()

    @Slot(object)
    def _on_voice_transcript(self, event: Any) -> None:
        if self._my_voice(event):
            self._question = event.text
            self.replyChanged.emit()

    @Slot(object)
    def _on_voice_delta(self, event: Any) -> None:
        if self._my_voice(event):
            self._answer += event.text
            self.replyChanged.emit()

    @Slot(object)
    def _on_voice_completed(self, event: Any) -> None:
        if self._my_voice(event):
            self._answer = event.text or self._answer
            self._finish()

    # -- After the answer --------------------------------------------------

    @Slot()
    def copyAnswer(self) -> None:
        if self._answer:
            QGuiApplication.clipboard().setText(self._answer)
            self._notice = "Copied."
            self.replyChanged.emit()

    @Slot()
    def openInJarvis(self) -> None:
        if not self.canOpenChat or self._chat_vm is None:
            return
        task_id = self._task_id
        self.close()
        self._chat_vm.openConversation(task_id)
        self.mainWindowRequested.emit()
