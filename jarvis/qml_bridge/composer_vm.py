"""Composer input, mode/role presets, attachments, and turn submission view-model for QML."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from PySide6.QtCore import Property, QObject, Signal, Slot
from PySide6.QtQml import QmlElement, QmlSingleton

from ..ui.shell import ShellContext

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


@QmlElement
@QmlSingleton
class ComposerVM(QObject):
    """View-model for the unified floating composer dock."""

    textChanged = Signal()
    modeChanged = Signal()
    rolePresetChanged = Signal()
    webModeChanged = Signal()
    attachmentsChanged = Signal()
    isBusyChanged = Signal()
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
        self._web_mode: str = "auto"  # "auto" | "online" | "offline"
        self._attachments: list[dict[str, str]] = []
        self._active_turn_id: str | None = None

        if self._app_state is not None:
            self._app_state.runtimeStatusChanged.connect(self.isBusyChanged.emit)
        if self._chat_vm is not None:
            self._chat_vm.editMessageRequested.connect(self.setText)
            self._chat_vm.regenerateRequested.connect(self._on_regenerate_requested)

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

    @Property("QVariantList", constant=True)
    def availableRoles(self) -> list[dict[str, str]]:
        return list(_ROLES)

    @Property(str, notify=webModeChanged)
    def webMode(self) -> str:
        return self._web_mode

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
    def setWebMode(self, mode: str) -> None:
        normalized = mode.strip().lower()
        if normalized not in ("auto", "online", "offline") or normalized == self._web_mode:
            return
        self._web_mode = normalized
        self.webModeChanged.emit()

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
    def clearAttachments(self) -> None:
        if not self._attachments:
            return
        self._attachments.clear()
        self.attachmentsChanged.emit()
        self.textChanged.emit()

    @Slot()
    def send(self) -> None:
        prompt = self._text.strip()
        if not prompt and not self._attachments:
            return
        if self._app_state is not None and getattr(self._app_state, "modelSwitching", False):
            # The model server is down while it loads; keep the draft so the user can send it after.
            self._app_state.showBanner("Wait for the model to finish loading, then send.", "warning")
            return
        if self._attachments:
            attached_names = ", ".join(a["name"] for a in self._attachments)
            prompt = f"{prompt}\n\n[Attached: {attached_names}]".strip()

        turn_id = uuid4().hex
        self._active_turn_id = turn_id

        # Clear composer immediately for responsive UX
        self._text = ""
        self._attachments.clear()
        self.textChanged.emit()
        self.attachmentsChanged.emit()

        if self._chat_vm is not None:
            task_id = self._chat_vm.ensure_active_task(prompt, role=self._role_preset)
            self._chat_vm.append_user_message(prompt, turn_id=turn_id)
        else:
            task_id = None

        if self._context is None or self._context.turns is None or task_id is None:
            if self._app_state is not None:
                self._app_state.showBanner("Local runtime backend is not configured.", "warning")
            return

        online_flag: bool | None = None
        if self._web_mode == "online":
            online_flag = True
        elif self._web_mode == "offline":
            online_flag = False

        runtime_mode = _MODE_TO_RUNTIME.get(self._mode, "fast")
        self._context.adapter.submit_turn(
            self._context.turns,
            task_id,
            prompt,
            mode=runtime_mode,
            online=online_flag,
            turn_id=turn_id,
        )

    @Slot()
    def cancel(self) -> None:
        if self._context is None:
            return
        if self._active_turn_id:
            self._context.adapter.cancel_turn(self._active_turn_id)
        else:
            self._context.adapter.cancel_all()

    @Slot()
    def triggerVoice(self) -> None:
        self.voiceRequested.emit()

    @Slot()
    def triggerScreenshot(self) -> None:
        self.screenshotRequested.emit()

    @Slot()
    def triggerAttachFile(self) -> None:
        self.attachFileRequested.emit()

    @Slot(int)
    def _on_regenerate_requested(self, task_id: int) -> None:
        if self._chat_vm is None:
            return
        msgs = self._chat_vm.transcriptModel.messages()
        for msg in reversed(msgs):
            if msg.role == "user" and msg.text.strip():
                self.setText(msg.text)
                self.send()
                return
