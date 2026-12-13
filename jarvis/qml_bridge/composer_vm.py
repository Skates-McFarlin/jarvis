"""Composer input, mode/role presets, attachments, and turn submission view-model for QML."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot
from PySide6.QtQml import QmlElement, QmlSingleton

from ..app_context import ShellContext
from ..config import JarvisError
from ..steering import with_steering

QML_IMPORT_NAME = "Jarvis.Bridge"
QML_IMPORT_MAJOR_VERSION = 1

_MODES = ("auto", "quick", "deep")
_MODE_TO_RUNTIME = {
    "auto": "fast",
    "quick": "fast",
    "deep": "thinking",
}
_ROLES = (
    {"id": "admin", "label": "General", "tag": "@admin"},
    {"id": "marketing", "label": "Marketing", "tag": "@marketing"},
    {"id": "vision", "label": "Vision", "tag": "@vision"},
    {"id": "spec_prep", "label": "Spec Prep", "tag": "@spec_prep"},
)
_ROLE_IDS = tuple(r["id"] for r in _ROLES)
# Runs that go on while the user chats.
_BACKGROUND_KINDS = ("knowledge_sync", "model_switch")


@QmlElement
@QmlSingleton
class ComposerVM(QObject):
    """View-model for the unified floating composer dock.

    A message sent while a run works waits in a queue. "redirect" messages also go to that run, which takes them
    between its steps. The queue keeps every message until the run reports that it took it, so anything the run ends
    without is sent as the next message.
    """

    textChanged = Signal()
    modeChanged = Signal()
    rolePresetChanged = Signal()
    attachmentsChanged = Signal()
    isBusyChanged = Signal()
    editingChanged = Signal()
    queueChanged = Signal()
    planModeChanged = Signal()
    voiceRequested = Signal()
    screenshotRequested = Signal()
    attachFileRequested = Signal()

    def __init__(
        self,
        context: ShellContext | None = None,
        app_state: Any | None = None,
        chat_vm: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._context = context
        self._app_state = app_state
        self._chat_vm = chat_vm

        self._text: str = ""
        self._mode: str = "auto"
        self._role_preset: str = "admin"
        self._attachments: list[dict[str, str]] = []
        self._active_turn_id: str | None = None
        self._editing_turn: int = -1  # saved turn the next send replaces
        self._editing_task: int = -1
        # Messages waiting for the current run, oldest first.
        self._queue: list[dict[str, Any]] = []
        # The chat each typed turn belongs to, and the turns sent to a chat that is not open.
        self._turn_tasks: dict[str, int] = {}
        self._elsewhere: set[str] = set()
        # Starts another code edit in the folder of the last one. Set by the window.
        self.follow_code_edit: Callable[[str], bool] | None = None
        # Plan mode belongs to the open chat. For a chat that is not saved yet, it is kept here until the first send.
        self._plan_mode = False
        self._drain_timer = QTimer(self)
        self._drain_timer.setSingleShot(True)
        self._drain_timer.timeout.connect(self._send_next)

        if self._app_state is not None:
            self._app_state.runtimeStatusChanged.connect(self.isBusyChanged.emit)
        if self._chat_vm is not None:
            self._chat_vm.editMessageRequested.connect(self._on_edit_requested)
            self._chat_vm.editFailed.connect(self._on_edit_failed)
            self._chat_vm.activeTaskIdChanged.connect(self._on_chat_changed)
            self._chat_vm.regenerateRequested.connect(self._on_regenerate_requested)
            self._chat_vm.conversationDeleted.connect(self._on_conversation_deleted)
        adapter = getattr(context, "adapter", None)
        if adapter is not None:
            adapter.steering_applied.connect(self._on_steering_applied)
            adapter.run_completed.connect(self._on_run_completed)
            adapter.run_canceled.connect(self._on_run_stopped)
            adapter.run_error.connect(self._on_run_error)
            # Approving a plan turns plan mode off.
            adapter.phase_changed.connect(self._on_phase_changed)

    # -- Properties --------------------------------------------------------

    @Property(str, notify=textChanged)
    def text(self) -> str:
        return self._text

    @Property(str, notify=modeChanged)
    def mode(self) -> str:
        return self._mode

    @Property(str, notify=rolePresetChanged)
    def rolePreset(self) -> str:
        return self._role_preset

    @Property(str, notify=rolePresetChanged)
    def roleTag(self) -> str:
        return f"@{self._role_preset}"

    @Property(str, notify=rolePresetChanged)
    def roleLabel(self) -> str:
        for item in _ROLES:
            if item["id"] == self._role_preset:
                return item["label"]
        return "General"

    @Property("QVariantList", notify=attachmentsChanged)
    def attachments(self) -> list[dict[str, str]]:
        return list(self._attachments)

    @Property(bool, notify=isBusyChanged)
    def isBusy(self) -> bool:
        if self._app_state is not None:
            return bool(self._app_state.isStreaming)
        return False

    @Property(bool, notify=textChanged)
    def canSend(self) -> bool:
        return bool(self._text.strip() or self._attachments)

    @Property(bool, notify=editingChanged)
    def isEditing(self) -> bool:
        return self._editing_turn >= 0

    @Property(bool, notify=planModeChanged)
    def planMode(self) -> bool:
        """True while Jarvis can only read in this chat, until the user approves a plan."""
        return self._plan_mode

    @Property("QVariantList", notify=queueChanged)
    def queue(self) -> list[dict[str, str]]:
        """Messages that wait for the current run."""
        return [{"id": item["id"], "text": item["text"], "kind": item["kind"]} for item in self._queue]

    # -- Slots -------------------------------------------------------------

    @Slot(str)
    def setText(self, value: str) -> None:
        if value == self._text:
            return
        self._text = value
        self.textChanged.emit()

    @Slot(str)
    def setMode(self, mode: str) -> None:
        normalized = mode.strip().lower()
        if normalized not in _MODES or normalized == self._mode:
            return
        self._mode = normalized
        self.modeChanged.emit()

    @Slot(bool)
    def setPlanMode(self, on: bool) -> None:
        if on == self._plan_mode:
            return
        if on and self._working_runs():
            self._app_state.showBanner("Wait for the current work to finish, or stop it, then turn on plan mode.",
                                       "warning")
            return
        task = self._chat_vm.activeTaskId if self._chat_vm is not None else -1
        if task >= 0:
            self._context.state.set_plan_mode(task, on)
        self._plan_mode = on
        self.planModeChanged.emit()

    @Slot(object)
    def _on_phase_changed(self, _event: Any) -> None:
        # Other work must not undo the choice made for a chat that is not saved yet.
        if self._chat_vm is not None and self._chat_vm.activeTaskId >= 0:
            self._load_plan_mode()

    def ensure_chat(self, prompt: str, role: str = "admin") -> int | None:
        """Return the open chat, or start one that keeps the plan mode chosen before it was saved."""
        if self._chat_vm is None:
            return None
        plan_first = self._plan_mode  # Opening the new chat below loads its own setting.
        task_id = self._chat_vm.ensure_active_task(prompt, role=role)
        if plan_first and task_id is not None and not self._context.state.plan_mode(task_id):
            self._context.state.set_plan_mode(task_id, True)
            self._load_plan_mode()
        return task_id

    @Slot()
    def _load_plan_mode(self) -> None:
        task = self._chat_vm.activeTaskId if self._chat_vm is not None else -1
        on = task >= 0 and self._context is not None and self._context.state.plan_mode(task)
        if on != self._plan_mode:
            self._plan_mode = on
            self.planModeChanged.emit()

    @Slot(str)
    def setRolePreset(self, role: str) -> None:
        cleaned = role.strip().lower().removeprefix("@")
        if cleaned not in _ROLE_IDS or cleaned == self._role_preset:
            return
        self._role_preset = cleaned
        self.rolePresetChanged.emit()

    @Slot()
    def cycleRolePreset(self) -> None:
        idx = _ROLE_IDS.index(self._role_preset)
        self.setRolePreset(_ROLE_IDS[(idx + 1) % len(_ROLE_IDS)])

    @Slot(str)
    def addAttachmentPath(self, file_path: str) -> None:
        cleaned = file_path.strip()
        if not cleaned:
            return
        p = Path(cleaned)
        if any(a["path"] == str(p) for a in self._attachments):
            return
        self._attachments.append({"name": p.name, "path": str(p)})
        self.attachmentsChanged.emit()
        self.textChanged.emit()

    @Slot(int)
    def removeAttachment(self, index: int) -> None:
        if 0 <= index < len(self._attachments):
            self._attachments.pop(index)
            self.attachmentsChanged.emit()
            self.textChanged.emit()

    @Slot()
    def send(self) -> None:
        """Send the message, or redirect the run that is working."""
        self._send("redirect")

    @Slot()
    def sendAfter(self) -> None:
        """Send the message, or keep it until the run that is working has finished."""
        self._send("follow_up")

    def _send(self, kind: str) -> None:
        prompt = self._text.strip()
        if not prompt and not self._attachments:
            return
        if self._refuse_while_loading():
            return
        if self._attachments:
            attached_names = ", ".join(a["name"] for a in self._attachments)
            prompt = f"{prompt}\n\n[Attached: {attached_names}]".strip()
        replaces = self._editing_turn
        if replaces >= 0 and self._refuse_while_busy():
            return

        # Clear composer immediately for responsive UX
        self._text = ""
        self._attachments.clear()
        self.textChanged.emit()
        self.attachmentsChanged.emit()
        self._stop_editing()
        if replaces < 0 and (self._queue or self._working_runs()):
            self._enqueue(prompt, kind)
        else:
            self._submit(prompt, replaces, edited=True)

    # -- Messages sent while a run works -----------------------------------

    def _working_runs(self) -> list[Any]:
        if self._context is None or self._context.adapter is None:
            return []
        return [run for run in self._context.adapter.active_runs() if run.kind not in _BACKGROUND_KINDS]

    def _run_to_steer(self) -> Any | None:
        """The run the user is looking at: the reply in the open chat, or the code edit in the Artifacts pane."""
        runs = self._working_runs()
        for run in runs:
            task = self._turn_tasks.get(run.turn_id)
            shown = self._chat_vm is not None and self._chat_vm.transcriptModel.row_for_turn(run.turn_id) >= 0
            if run.kind in ("turn", "screen_review") and (
                    shown if task is None else task == self._chat_vm.activeTaskId):
                return run
        return next((run for run in runs if run.kind == "workspace"), None)

    def _enqueue(self, text: str, kind: str) -> None:
        run = self._run_to_steer()
        item = {"id": uuid4().hex, "text": text, "kind": kind, "run_id": run.run_id if run is not None else "",
                "code_edit": run is not None and run.kind == "workspace" and kind == "redirect",
                "task": self._chat_vm.activeTaskId if self._chat_vm is not None else -1,
                "mode": _MODE_TO_RUNTIME.get(self._mode, "fast")}
        self._queue.append(item)
        # A run that cannot take it leaves it here, so it is sent when the run ends.
        item["offered"] = (kind == "redirect" and run is not None
                           and self._context.adapter.steer(run.run_id, item["id"], text))
        self.queueChanged.emit()
        self._drain_timer.start(0)

    def _take_back(self, message_id: str) -> str | None:
        """Remove a waiting message, unless its run just took it."""
        item = next((item for item in self._queue if item["id"] == message_id), None)
        if item is None or item["offered"] and not self._context.adapter.unsteer(item["run_id"], message_id):
            return None
        self._queue.remove(item)
        self.queueChanged.emit()
        return item["text"]

    @Slot(str)
    def removeQueued(self, message_id: str) -> None:
        self._take_back(message_id)

    @Slot(str)
    def editQueued(self, message_id: str) -> None:
        text = self._take_back(message_id)
        if text is not None:
            self.setText(with_steering(text, [self._text] if self._text.strip() else []))

    @Slot(object)
    def _on_steering_applied(self, event: Any) -> None:
        self._queue = [item for item in self._queue if item["id"] not in event.message_ids]
        self.queueChanged.emit()
        if self._chat_vm is not None:
            self._chat_vm.add_to_user_message(event.turn_id, event.texts)

    @Slot(object)
    def _on_run_completed(self, event: Any) -> None:
        self._turn_ended(event.turn_id)
        self._drain_timer.start(0)

    @Slot(object)
    def _on_run_error(self, event: Any) -> None:
        # Refusing an action ends the run the way the user wanted, so what they typed next still goes out.
        if event.code == "confirmation_denied":
            self._on_run_completed(event)
        else:
            self._on_run_stopped(event)

    @Slot(object)
    def _on_run_stopped(self, event: Any) -> None:
        """Put the messages that waited for a stopped run back into the composer."""
        self._turn_ended(event.turn_id)
        waiting = [item["text"] for item in self._queue if item["run_id"] == event.run_id]
        if waiting:
            self._queue = [item for item in self._queue if item["run_id"] != event.run_id]
            self.queueChanged.emit()
            draft = [self._text] if self._text.strip() else []
            # A failed edit has just brought its own text back, and that comes first.
            parts = draft + waiting if self.isEditing else waiting + draft
            self.setText("\n\n".join(parts))
        self._drain_timer.start(0)

    def _turn_ended(self, turn_id: str) -> None:
        task = self._turn_tasks.pop(turn_id, None)
        if turn_id in self._elsewhere:
            self._elsewhere.discard(turn_id)
            self._chat_vm.refresh_after(task)

    @Slot(int)
    def _on_conversation_deleted(self, task_id: int) -> None:
        self._queue = [item for item in self._queue if item["task"] != task_id]
        self.queueChanged.emit()

    @Slot()
    def _send_next(self) -> None:
        """Send the oldest waiting message once nothing runs. Messages meant for the last run go first."""
        if not self._queue:
            return
        if self.isBusy or self._working_runs() or getattr(self._app_state, "modelSwitching", False):
            self._drain_timer.start(50)
            return
        item = next((item for item in self._queue if item["kind"] == "redirect"), self._queue[0])
        self._queue.remove(item)
        self.queueChanged.emit()
        if item["code_edit"]:
            if self.follow_code_edit is None or not self.follow_code_edit(item["text"]):
                self.setText(with_steering(item["text"], [self._text] if self._text.strip() else []))
        elif item["task"] in (-1, self._chat_vm.activeTaskId):
            self._submit(item["text"], mode=item["mode"])
        else:
            self._submit_elsewhere(item)

    def _submit_elsewhere(self, item: dict[str, Any]) -> None:
        """Send a message to the chat it was typed in, which is no longer open."""
        turn_id = uuid4().hex
        self._active_turn_id = turn_id
        self._turn_tasks[turn_id] = item["task"]
        self._elsewhere.add(turn_id)
        self._chat_vm.show_elsewhere(turn_id)
        self._context.adapter.submit_turn(self._context.turns, item["task"], item["text"], mode=item["mode"],
                                          turn_id=turn_id)

    def _refuse_while_loading(self) -> bool:
        # The model server is down while it loads; keep the draft so the user can send it after.
        if self._app_state is None or not getattr(self._app_state, "modelSwitching", False):
            return False
        self._app_state.showBanner("Wait for the model to finish loading, then send.", "warning")
        return True

    def _refuse_while_busy(self) -> bool:
        if not self.isBusy:
            return False
        self._app_state.showBanner("Wait for the current reply to finish, or stop it, then try again.", "warning")
        return True

    def _submit(self, prompt: str, replaces: int = -1, *, edited: bool = False, mode: str | None = None) -> None:
        """Send a prompt, as a new version of the saved turn *replaces* when one is given."""
        turn_id = uuid4().hex
        self._active_turn_id = turn_id
        branch: dict[str, Any] = {}
        if replaces >= 0:
            try:
                branch["parent_turn_id"] = self._chat_vm.begin_replacement(prompt, replaces, turn_id, edited=edited)
            except JarvisError as exc:
                self.setText(prompt)
                self._app_state.showBanner(str(exc), "warning")
                return

        if self._chat_vm is not None:
            task_id = self.ensure_chat(prompt, role=self._role_preset)
            self._chat_vm.append_user_message(prompt, turn_id=turn_id)
        else:
            task_id = None

        if self._context is None or self._context.turns is None or task_id is None:
            if self._app_state is not None:
                self._app_state.showBanner("Local runtime backend is not configured.", "warning")
            return

        self._turn_tasks[turn_id] = task_id
        runtime_mode = mode or _MODE_TO_RUNTIME.get(self._mode, "fast")
        self._context.adapter.submit_turn(
            self._context.turns,
            task_id,
            prompt,
            mode=runtime_mode,
            turn_id=turn_id,
            **branch,
        )

    @Slot()
    def cancel(self) -> None:
        if self._context is None:
            return
        # A screen review or code edit may be what is running, long after the last typed turn ended.
        if not (self._active_turn_id and self._context.adapter.cancel_turn(self._active_turn_id)):
            self._context.adapter.cancel_all()

    @Slot()
    def cancelEditing(self) -> None:
        if self.isEditing:
            self._stop_editing()
            self.setText("")

    @Slot()
    def _stop_editing(self) -> None:
        if self._editing_turn >= 0:
            self._editing_turn = -1
            self.editingChanged.emit()

    @Slot()
    def _on_chat_changed(self) -> None:
        if self._chat_vm.activeTaskId != self._editing_task:
            self._stop_editing()
        self._load_plan_mode()

    @Slot(str, int)
    def _on_edit_failed(self, text: str, replaces: int) -> None:
        if not self._text.strip():  # keep anything typed since
            self._on_edit_requested(text, replaces)

    @Slot(str, int)
    def _on_edit_requested(self, text: str, replaces: int) -> None:
        self.setText(text)
        self._editing_turn = replaces
        self._editing_task = self._chat_vm.activeTaskId
        self.editingChanged.emit()

    @Slot()
    def triggerVoice(self) -> None:
        self.voiceRequested.emit()

    @Slot()
    def triggerScreenshot(self) -> None:
        self.screenshotRequested.emit()

    @Slot()
    def triggerAttachFile(self) -> None:
        self.attachFileRequested.emit()

    @Slot(str, int)
    def _on_regenerate_requested(self, prompt: str, replaces: int) -> None:
        if self._refuse_while_loading() or self._refuse_while_busy():
            return
        self._submit(prompt, replaces)
