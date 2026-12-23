"""Composer input, mode/role presets, attachments, and turn submission view-model for QML."""

from __future__ import annotations

from pathlib import Path
import re
import time
from typing import Any, Callable
from uuid import uuid4

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot
from PySide6.QtQml import QmlElement, QmlSingleton

from ..app_context import ShellContext
from ..attachments import AttachedFile
from ..config import JarvisError
from ..guidance import list_skills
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
# How long Send waits for attached files that are still being read. Most are done before the user presses Send.
_READ_SECONDS = 0.5
# Ends a message that was sent with files, so the chat shows their names. Their text is never saved.
_ATTACHED = re.compile(r"\s*\[Attached: [^\n]+\]\s*\Z")


# The commands of `jarvis agent`, with what each does here. Those in _WITH_ARGUMENT also take a word after them.
_COMMANDS = (
    ("plan", "Only read, and say what would change"),
    ("ask", "Ask before every edit and command"),
    ("auto", "Turn on Code and apply edits at once"),
    ("diff", "Show everything this coding session changed"),
    ("undo", "Put back the file from before the latest edit"),
    ("compact", "Shorten earlier tool results of the coding session"),
    ("sessions", "List saved coding sessions"),
    ("resume", "Continue the latest coding session"),
    ("rules", "List what is always allowed. /rules clear removes it"),
    ("mcp", "List MCP servers and their tools"),
    ("chrome", "Show the Chrome connection"),
    ("reset", "Start an empty chat with a fresh coding agent"),
    ("code", "Turn Code mode on or off"),
)
_WITH_ARGUMENT = ("resume", "rules")
_SLASH = re.compile(r"/([a-z0-9_-]*)\Z", re.IGNORECASE)
_STEP = re.compile(r"Step \d+/\d+\Z")


def _with_names(text: str, files: list[AttachedFile]) -> str:
    return f"{text}\n\n[Attached: {', '.join(file.name for file in files)}]".strip() if files else text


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
    codeModeChanged = Signal()
    menuChanged = Signal()
    progressChanged = Signal()
    focusRequested = Signal()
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
        self._attachments: list[AttachedFile] = []
        # The files of each turn sent since Jarvis started, for Edit and Regenerate.
        self._sent_files: dict[str, list[AttachedFile]] = {}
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
        # Runs Code mode turns. It sets itself with set_coding_vm.
        self._coding_vm: Any | None = None
        # Plan mode belongs to the open chat. For a chat that is not saved yet, it is kept here until the first send.
        self._plan_mode = False
        # Code mode routes turns in the main chat canvas through the unified CodingAgent.
        self._code_mode = False
        # The / menu closes with Esc until the text changes.
        self._menu: list[dict[str, str]] = []
        self._menu_closed = False
        self.textChanged.connect(self._update_menu)
        self.editingChanged.connect(self._update_menu)
        # What the current run is doing, and since when. The clock shows that a slow step is still going.
        self._step, self._doing, self._doing_since = "", "", 0.0
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self.progressChanged.emit)
        self.isBusyChanged.connect(self._on_busy_changed)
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
            # A terminal command can also change the open chat's plan mode.
            adapter.phase_changed.connect(self._on_phase_changed)
            adapter.phase_changed.connect(self._on_progress_phase)
            adapter.tool_progress.connect(self._on_progress_tool)
            adapter.token_delta.connect(self._on_progress_text)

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
        return [{"name": file.name, "path": str(file.path)} for file in self._attachments]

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

    @Property(bool, notify=codeModeChanged)
    def codeMode(self) -> bool:
        """True when composer turns run through the unified CodingAgent in the main chat canvas."""
        return self._code_mode

    def set_coding_vm(self, coding_vm: Any) -> None:
        self._coding_vm = coding_vm

    @Slot(bool)
    def setCodeMode(self, on: bool) -> None:
        enabled = bool(on)
        if enabled == self._code_mode:
            return
        self._code_mode = enabled
        self.codeModeChanged.emit()
        if enabled and self._coding_vm is not None and not self._coding_vm.folder:
            self._coding_vm.chooseFolder()

    def showCodeMode(self) -> None:
        """Turn Code mode on without asking for a folder, which sending asks for."""
        if not self._code_mode:
            self._code_mode = True
            self.codeModeChanged.emit()

    @Property("QVariantList", notify=queueChanged)
    def queue(self) -> list[dict[str, str]]:
        """Messages that wait for the current run."""
        return [{"id": item["id"], "text": _with_names(item["text"], item["files"]), "kind": item["kind"]}
                for item in self._queue]

    # -- Slots -------------------------------------------------------------

    @Slot(str)
    def setText(self, value: str) -> None:
        if value == self._text:
            return
        self._text = value
        self._menu_closed = False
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
        if any(file.path == p and not file.error for file in self._attachments):
            return
        # Attaching a file that could not be read tries it again.
        self._set_attachments([*(file for file in self._attachments if file.path != p), AttachedFile(p)])

    def _set_attachments(self, files: list[AttachedFile]) -> None:
        self._attachments = list(files)
        self.attachmentsChanged.emit()
        self.textChanged.emit()

    def _attach_again(self, files: list[AttachedFile]) -> None:
        """Put the files of a message that comes back beside any the user has added since."""
        known = {file.path for file in self._attachments}
        self._set_attachments(self._attachments + [file for file in files if file.path not in known])

    @Slot(int)
    def removeAttachment(self, index: int) -> None:
        if 0 <= index < len(self._attachments):
            self._set_attachments(self._attachments[:index] + self._attachments[index + 1:])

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
        if self._run_command(prompt):
            return
        if self._refuse_while_loading():
            return
        replaces = self._editing_turn
        if replaces >= 0 and self._refuse_while_busy():
            return
        files = self._attachments
        if self._refuse_unread(files):
            return

        # Clear composer immediately for responsive UX
        self._text = ""
        self._set_attachments([])
        self._stop_editing()
        if replaces < 0 and (self._queue or self._working_runs()):
            self._enqueue(prompt, kind, files)
        else:
            self._submit(prompt, replaces, edited=True, files=files)

    def _refuse_unread(self, files: list[AttachedFile]) -> bool:
        """Keep the draft when a file has no text to send, so a message never goes out without its files."""
        end = time.monotonic() + _READ_SECONDS
        for file in files:
            if not file.wait(max(0.0, end - time.monotonic())):
                self._warn(f"Still reading {file.name}. Send again in a moment.")
                return True
            if file.error:
                self._warn(f"Nothing was sent, because {file.name} could not be read. {file.error} "
                           "Remove it or attach it again.")
                return True
        return False

    def _warn(self, text: str) -> None:
        if self._app_state is not None:
            self._app_state.showBanner(text, "warning")

    # -- Slash commands ----------------------------------------------------

    @Property("QVariantList", notify=menuChanged)
    def menu(self) -> list[dict[str, str]]:
        """The commands and skills that match a message of only / and a part of a name."""
        return list(self._menu)

    def _skills(self) -> dict[str, str]:
        """The user's saved skills. The coding agent does not use them."""
        if self._code_mode or self._context is None:
            return {}
        return {skill.name.lower(): skill.description for skill in list_skills(self._context.config)}

    @Slot()
    def _update_menu(self) -> None:
        match = None if self._menu_closed or self.isEditing else _SLASH.match(self._text)
        rows = []
        if match is not None:
            skills = self._skills()
            rows = [{"name": name, "hint": hint, "kind": "command"} for name, hint in _COMMANDS if name not in skills]
            rows += [{"name": name, "hint": hint or "Skill", "kind": "skill"} for name, hint in skills.items()]
            rows = [row for row in rows if row["name"].startswith(match[1].lower())]
        if rows != self._menu:
            self._menu = rows
            self.menuChanged.emit()

    @Slot()
    def closeMenu(self) -> None:
        self._menu_closed = True
        self._update_menu()

    @Slot(int)
    def chooseMenuItem(self, index: int) -> None:
        """Run a command from the menu. A skill needs a request, so its name is only filled in."""
        if not 0 <= index < len(self._menu):
            return
        row = self._menu[index]
        if row["kind"] == "skill":
            self.draft(f"/{row['name']} ")
        else:
            self._run_command(f"/{row['name']}")

    @Slot(str)
    def draft(self, text: str) -> None:
        """Put text in the composer for the user to finish, and place the cursor after it."""
        self.setText(text)
        self.focusRequested.emit()

    def _run_command(self, text: str) -> bool:
        """Run a message that is a slash command. Anything else, such as "/plan a trip", is a normal message."""
        name, _, argument = text.removeprefix("/").partition(" ")
        name, argument = name.lower(), argument.strip()
        coding = self._coding_vm
        if (not text.startswith("/") or coding is None or self.isEditing or name in self._skills()
                or name not in dict(_COMMANDS) or argument and name not in _WITH_ARGUMENT
                or name == "rules" and argument not in ("", "clear") or len(argument.split()) > 1):
            return False
        self.setText("")
        if name in ("plan", "ask", "auto"):
            if name == "auto":
                self.setCodeMode(True)
            if self._code_mode:
                coding.setPermissionMode("auto_edit" if name == "auto" else name)
            else:
                self.setPlanMode(name == "plan")
        elif name == "resume":
            coding.resumeSession(argument or "last")
        elif name == "rules" and argument:
            coding.clearRules()
        elif name in ("sessions", "rules", "mcp", "chrome"):
            self._app_state.showWorkspaceTab("agent")
        elif name == "code":
            self.setCodeMode(not self._code_mode)
        else:
            {"diff": coding.showDiff, "undo": coding.undoLastEdit, "compact": coding.compactContext,
             "reset": coding.newSession}[name]()
        return True

    # -- What the current run is doing -------------------------------------

    @Property(str, notify=progressChanged)
    def progress(self) -> str:
        """Such as "Step 3/24 · Running pytest -q · 12 s", or an empty string when nothing runs."""
        if not self.isBusy:
            return ""
        seconds = int(time.monotonic() - self._doing_since) if self._doing_since else 0
        spent = "" if seconds < 3 else (f"{seconds} s" if seconds < 60 else f"{seconds // 60} min {seconds % 60} s")
        return " · ".join(part for part in (self._step, self._doing or "Working", spent) if part)

    def _show_progress(self, event: Any, doing: str, step: str | None = None) -> None:
        run = next((run for run in self._working_runs() if run.turn_id == event.turn_id), None)
        if run is None or doing == self._doing and step in (None, self._step):
            return
        self._step = self._step if step is None else step
        self._doing, self._doing_since = doing, time.monotonic()
        self.progressChanged.emit()

    @Slot(object)
    def _on_progress_phase(self, event: Any) -> None:
        if _STEP.match(event.phase):
            self._show_progress(event, "Thinking", event.phase)
        else:
            self._show_progress(event, event.phase.rstrip("…"))

    @Slot(object)
    def _on_progress_tool(self, event: Any) -> None:
        item = self._chat_vm.timeline_item(event) if self._chat_vm is not None else None
        if item is not None and item.status == "running":
            self._show_progress(event, item.detail)

    @Slot(object)
    def _on_progress_text(self, event: Any) -> None:
        if event.text:
            self._show_progress(event, "Writing")

    @Slot()
    def _on_busy_changed(self) -> None:
        if self.isBusy and not self._clock.isActive():
            self._step, self._doing, self._doing_since = "", "", time.monotonic()
            self._clock.start()
        elif not self.isBusy:
            self._clock.stop()
        self.progressChanged.emit()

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
            if run.kind in ("turn", "screen_review", "chat") and (
                    shown if task is None else task == self._chat_vm.activeTaskId):
                return run
        return next((run for run in runs if run.kind == "workspace"), None)

    def _enqueue(self, text: str, kind: str, files: list[AttachedFile]) -> None:
        run = self._run_to_steer()
        if files or self._code_mode and self._coding_vm is not None and self._coding_vm.pageErrors:
            kind = "follow_up"  # A working run takes only text, so files and page errors wait for their own turn.
        item = {"id": uuid4().hex, "text": text, "files": files, "kind": kind,
                "run_id": run.run_id if run is not None else "",
                "code_edit": run is not None and run.kind == "workspace" and kind == "redirect",
                "task": self._chat_vm.activeTaskId if self._chat_vm is not None else -1,
                "mode": _MODE_TO_RUNTIME.get(self._mode, "fast")}
        self._queue.append(item)
        # A run that cannot take it leaves it here, so it is sent when the run ends.
        item["offered"] = (kind == "redirect" and run is not None
                           and self._context.adapter.steer(run.run_id, item["id"], text))
        self.queueChanged.emit()
        self._drain_timer.start(0)

    def _take_back(self, message_id: str) -> dict[str, Any] | None:
        """Remove a waiting message, unless its run just took it."""
        item = next((item for item in self._queue if item["id"] == message_id), None)
        if item is None or item["offered"] and not self._context.adapter.unsteer(item["run_id"], message_id):
            return None
        self._queue.remove(item)
        self.queueChanged.emit()
        return item

    @Slot(str)
    def removeQueued(self, message_id: str) -> None:
        self._take_back(message_id)

    @Slot(str)
    def editQueued(self, message_id: str) -> None:
        item = self._take_back(message_id)
        if item is not None:
            parts = [text for text in (item["text"], self._text) if text.strip()]
            self.setText("\n\n".join(parts))
            self._attach_again(item["files"])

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
        stopped = [item for item in self._queue if item["run_id"] == event.run_id]
        if stopped:
            waiting = [item["text"] for item in stopped if item["text"]]
            self._queue = [item for item in self._queue if item["run_id"] != event.run_id]
            self.queueChanged.emit()
            draft = [self._text] if self._text.strip() else []
            # A failed edit has just brought its own text back, and that comes first.
            parts = draft + waiting if self.isEditing else waiting + draft
            self.setText("\n\n".join(parts))
            self._attach_again([file for item in stopped for file in item["files"]])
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
            self._submit(item["text"], mode=item["mode"], files=item["files"])
        else:
            self._submit_elsewhere(item)

    def _submit_elsewhere(self, item: dict[str, Any]) -> None:
        """Send a message to the chat it was typed in, which is no longer open."""
        turn_id = uuid4().hex
        self._active_turn_id = turn_id
        self._turn_tasks[turn_id] = item["task"]
        self._elsewhere.add(turn_id)
        self._chat_vm.show_elsewhere(turn_id)
        self._context.adapter.submit_turn(self._context.turns, item["task"],
                                          _with_names(item["text"], item["files"]), mode=item["mode"],
                                          turn_id=turn_id, **self._file_args(turn_id, item["files"]))

    def _file_args(self, turn_id: str, files: list[AttachedFile]) -> dict[str, Any]:
        """What a turn with files needs. It runs no tools: they cannot see the files, and some search the web."""
        if not files:
            return {}
        self._sent_files[turn_id] = files
        return {"attachments": tuple(file.for_turn() for file in files), "tool_mode": "off"}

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

    def _submit(self, text: str, replaces: int = -1, *, edited: bool = False, mode: str | None = None,
                files: list[AttachedFile] | None = None) -> None:
        """Send a message, as a new version of the saved turn *replaces* when one is given."""
        files = files or []
        prompt = _with_names(text, files)
        turn_id = uuid4().hex
        self._active_turn_id = turn_id
        branch: dict[str, Any] = {}
        if replaces >= 0:
            try:
                branch["parent_turn_id"] = self._chat_vm.begin_replacement(prompt, replaces, turn_id, edited=edited)
            except JarvisError as exc:
                self.setText(text)
                self._attach_again(files)
                self._app_state.showBanner(str(exc), "warning")
                return

        use_code_mode = bool(self._code_mode and self._coding_vm is not None and not files and replaces < 0)
        if use_code_mode and not self._coding_vm.folder:
            self.setText(text)
            self._warn("Choose a project folder first to run Code mode.")
            self._coding_vm.chooseFolder()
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
        if use_code_mode:
            self._coding_vm.submit(task_id, prompt, turn_id, runtime_mode)
            return
        self._context.adapter.submit_turn(
            self._context.turns,
            task_id,
            prompt,
            mode=runtime_mode,
            turn_id=turn_id,
            **branch,
            **self._file_args(turn_id, files),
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
            self._set_attachments([])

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
        if not self._text.strip() and not self._attachments:  # keep anything added since
            # The chat was loaded again, so its messages no longer name the turn that failed.
            self._edit(text, replaces, self._sent_files.get(self._active_turn_id or "", []))

    @Slot(str, int)
    def _on_edit_requested(self, text: str, replaces: int) -> None:
        self._edit(text, replaces, self._files_of(text, replaces))

    def _files_of(self, prompt: str, saved_turn: int) -> list[AttachedFile]:
        """The files sent with a message in the open chat, if Jarvis still has them."""
        for msg in reversed(self._chat_vm.transcriptModel.messages()):
            if (msg.role == "user" and msg.text == prompt and msg.turn_id in self._sent_files
                    and (-1 if msg.turn_db_id is None else msg.turn_db_id) == saved_turn):
                return self._sent_files[msg.turn_id]
        return []

    def _edit(self, text: str, replaces: int, files: list[AttachedFile]) -> None:
        if _ATTACHED.search(text):
            text = _ATTACHED.sub("", text)
            self._set_attachments(files)
            if not files:
                self._warn("Jarvis does not save attached files. Attach them again before you send.")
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
        files = self._files_of(prompt, replaces) if _ATTACHED.search(prompt) else []
        if files:
            prompt = _ATTACHED.sub("", prompt)
        elif _ATTACHED.search(prompt):
            self._warn("Jarvis does not save attached files. Edit the message and attach them again.")
            return
        self._submit(prompt, replaces, files=files)
