"""Command Palette (Ctrl+K) and Floating Voice/Vision HUD view-model for QML."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QmlElement, QmlSingleton

from ..app_context import ShellContext
from ..tool_schema import ToolError
from ..ui.command_palette_model import PaletteItem, PaletteListModel, filter_palette_items
from ..voice import APPROVE_IN_WINDOW, AWAITING_APPROVAL, WAKE_DETECTED

# Windows fades a hidden window out, so the picture waits for the fade to finish.
HIDE_DELAY_MS = 300
# How long Jarvis stays hidden while another window reports its controls.
TREE_SECONDS = 1.5
TREE_POLL_MS = 20
SYSTEM_DEFAULT = "Windows default"

QML_IMPORT_NAME = "Jarvis.Bridge"
QML_IMPORT_MAJOR_VERSION = 1


@QmlElement
@QmlSingleton
class OverlayVM(QObject):
    """View-model for CommandPalette (Ctrl+K) and Floating Voice/Vision HUD."""

    paletteOpenChanged = Signal()
    paletteQueryChanged = Signal()
    paletteSelectedIndexChanged = Signal()
    voiceHudVisibleChanged = Signal()
    voiceStateChanged = Signal()
    voiceLevelChanged = Signal()
    voiceTranscriptChanged = Signal()
    voiceSettingsChanged = Signal()
    voiceSettingsRequested = Signal()
    captureChoicesChanged = Signal()
    wakeDetected = Signal(str, int)  # voice turn, conversation

    def __init__(
        self,
        context: ShellContext | None = None,
        app_state: Any | None = None,
        chat_vm: Any | None = None,
        composer_vm: Any | None = None,
        coding_vm: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._context = context
        self._app_state = app_state
        self._chat_vm = chat_vm
        self._composer_vm = composer_vm
        self._coding_vm = coding_vm

        # Reuse existing virtualized PaletteListModel with roleNames()
        self._palette_model = PaletteListModel(self)
        self._palette_open: bool = False
        self._palette_query: str = ""
        self._palette_selected_index: int = 0
        self._all_items: list[PaletteItem] = []

        # Voice / Vision HUD state
        self._voice_hud_visible: bool = False
        self._voice_state: str = "idle"  # "idle" | "listening" | "thinking" | "speaking"
        self._voice_level: float = 0.0
        self._voice_transcript: str = ""
        self._voice_muted: bool = False
        self._hud_skips_turn: str = ""  # a voice turn shown in the quick overlay instead
        self._wake_enabled: bool = False
        self._wake_status: str = ""
        self._input_devices: list[dict[str, Any]] = []
        self._output_devices: list[dict[str, Any]] = []
        self._saved_devices_applied: bool = False

        # Screen capture
        self._window: Any | None = None
        self._capture_choices: list[dict[str, Any]] = []
        self._capture_waiting: bool = False

        if self._chat_vm is not None:
            self._chat_vm.activeTaskIdChanged.connect(self._follow_chat_with_wake)
            self._chat_vm.conversationDeleted.connect(self._on_conversation_deleted)
        if self._composer_vm is not None:
            self._composer_vm.voiceRequested.connect(self.triggerVoiceHud)
            self._composer_vm.screenshotRequested.connect(self.triggerScreenCapture)

        if self._context is not None:
            self._wire_voice_signals(self._context)

    def _wire_voice_signals(self, context: ShellContext) -> None:
        adapter = context.adapter
        adapter.voice_state_changed.connect(self._on_voice_state)
        adapter.voice_level_updated.connect(self._on_voice_level)
        adapter.voice_transcript_updated.connect(self._on_voice_transcript)
        adapter.voice_turn_completed.connect(self._on_voice_completed)

    @Slot(object)
    def _on_voice_state(self, event: Any) -> None:
        state = str(getattr(event, "state", "idle") or "idle").lower()
        self._voice_state = "approval" if getattr(event, "phase", "") == AWAITING_APPROVAL else state
        self.voiceStateChanged.emit()
        wake_status = str(getattr(event, "wake_status", "") or "")
        wake_enabled = bool(getattr(event, "wake_enabled", False))
        settings = (bool(getattr(event, "muted", False)), wake_enabled, wake_status)
        if settings != (self._voice_muted, self._wake_enabled, self._wake_status):
            if self._wake_enabled and not wake_enabled and not wake_status.startswith("Wake word"):
                self._show_banner(wake_status, "warning")  # it stopped by itself and says why
            self._voice_muted, self._wake_enabled, self._wake_status = settings
            self.voiceSettingsChanged.emit()
        turn_id = str(getattr(event, "turn_id", "") or "")
        if getattr(event, "reason", "") == WAKE_DETECTED and event.task_id is not None:
            self.wakeDetected.emit(turn_id, event.task_id)
        if state in ("listening", "thinking", "speaking") and turn_id != self._hud_skips_turn:
            self._set_voice_hud_visible(True)

    def show_voice_elsewhere(self, turn_id: str) -> None:
        """Keep the voice bar away from a turn that the quick overlay shows."""
        self._hud_skips_turn = turn_id
        self._set_voice_hud_visible(False)

    @Slot(object)
    def _on_voice_level(self, event: Any) -> None:
        level = float(getattr(event, "level", 0.0) or 0.0)
        self._voice_level = max(0.0, min(1.0, level))
        self.voiceLevelChanged.emit()

    @Slot(object)
    def _on_voice_transcript(self, event: Any) -> None:
        text = str(getattr(event, "text", "") or "")
        if text != self._voice_transcript:
            self._voice_transcript = text
            self.voiceTranscriptChanged.emit()

    @Slot(object)
    def _on_voice_completed(self, _event: Any) -> None:
        self._voice_state = "idle"
        self._voice_level = 0.0
        self.voiceStateChanged.emit()
        self.voiceLevelChanged.emit()

    # -- Properties --------------------------------------------------------

    @Property(QObject, constant=True)
    def paletteModel(self) -> PaletteListModel:
        return self._palette_model

    @Property(bool, notify=paletteOpenChanged)
    def paletteOpen(self) -> bool:
        return self._palette_open

    @Property(int, notify=paletteSelectedIndexChanged)
    def paletteSelectedIndex(self) -> int:
        return self._palette_selected_index

    @Property(bool, notify=voiceHudVisibleChanged)
    def voiceHudVisible(self) -> bool:
        return self._voice_hud_visible

    @Property(str, notify=voiceStateChanged)
    def voiceState(self) -> str:
        return self._voice_state

    @Property(str, notify=voiceStateChanged)
    def voiceStateLabel(self) -> str:
        return {
            "idle": "Ready",
            "listening": "Listening… press again to send",
            "thinking": "Thinking…",
            "speaking": "Speaking…",
            "approval": APPROVE_IN_WINDOW,
        }.get(self._voice_state, self._voice_state.capitalize())

    @Property(float, notify=voiceLevelChanged)
    def voiceLevel(self) -> float:
        return self._voice_level

    @Property(str, notify=voiceTranscriptChanged)
    def voiceTranscript(self) -> str:
        return self._voice_transcript

    @Property(bool, notify=voiceSettingsChanged)
    def voiceMuted(self) -> bool:
        return self._voice_muted

    @Property(bool, notify=voiceSettingsChanged)
    def wakeEnabled(self) -> bool:
        return self._wake_enabled

    @Property(str, notify=voiceSettingsChanged)
    def wakeStatus(self) -> str:
        return self._wake_status

    @Property("QVariantList", notify=voiceSettingsChanged)
    def inputDevices(self) -> list[dict[str, Any]]:
        return list(self._input_devices)

    @Property("QVariantList", notify=voiceSettingsChanged)
    def outputDevices(self) -> list[dict[str, Any]]:
        return list(self._output_devices)

    @Property("QVariantList", notify=captureChoicesChanged)
    def captureChoices(self) -> list[dict[str, Any]]:
        return list(self._capture_choices)

    # -- Command Palette Logic (100% Python) -------------------------------

    def _build_palette_items(self) -> list[PaletteItem]:
        items: list[PaletteItem] = [
            # Role presets
            PaletteItem("role:admin", "@admin — General Assistant", "Switch active role preset", "Role Preset", "sparkle", "set_role", badge="Role", payload="admin", priority=40, keywords=("admin", "general", "role")),
            PaletteItem("role:marketing", "@marketing — Marketing", "Switch active role preset", "Role Preset", "sparkle", "set_role", badge="Role", payload="marketing", priority=39, keywords=("marketing", "role")),
            PaletteItem("role:vision", "@vision — Screen Review", "Switch active role preset", "Role Preset", "camera", "set_role", badge="Role", payload="vision", priority=38, keywords=("vision", "screen", "role")),
            PaletteItem("role:spec_prep", "@spec_prep — Specification", "Switch active role preset", "Role Preset", "artifacts", "set_role", badge="Role", payload="spec_prep", priority=37, keywords=("spec", "specification", "role")),
            # Modes
            PaletteItem("mode:auto", "Mode: Auto", "Adaptive routing between quick and deep", "Mode", "sparkle", "set_mode", payload="auto", priority=30, keywords=("auto", "mode")),
            PaletteItem("mode:quick", "Mode: Quick", "Fast low-latency response", "Mode", "sparkle", "set_mode", payload="quick", priority=29, keywords=("quick", "fast", "mode")),
            PaletteItem("mode:deep", "Mode: Deep", "Extended thinking mode", "Mode", "sparkle", "set_mode", payload="deep", priority=28, keywords=("deep", "thinking", "mode")),
            # Workspace tabs
            PaletteItem("tab:knowledge", "Open Knowledge & Citations", "Browse indexed project docs and FTS search", "Workspace", "knowledge", "open_tab", payload="knowledge", priority=25, keywords=("knowledge", "docs", "search")),
            PaletteItem("tab:memory", "Open Persistent Memory", "Inspect and filter stored memories", "Workspace", "memory", "open_tab", payload="memory", priority=24, keywords=("memory", "preferences")),
            PaletteItem("tab:tasks", "Open Tasks", "View objectives and agent runs", "Workspace", "tasks", "open_tab", payload="tasks", priority=23, keywords=("tasks", "runs", "agent")),
            PaletteItem("tab:artifacts", "Open Artifacts", "Review code diffs, email drafts and CSV rows", "Workspace", "artifacts", "open_tab", payload="artifacts", priority=22, keywords=("artifacts", "diffs", "approvals", "permissions")),
            PaletteItem("tab:agent", "Open Coding Agent", "MCP servers, Chrome, background processes, saved sessions and rules", "Workspace", "code", "open_tab", payload="agent", priority=22, keywords=("agent", "mcp", "chrome", "bridge", "process", "sessions", "rules")),
            PaletteItem("tab:diagnostics", "Open Hardware & Diagnostics", "Inspect GPU VRAM, quantization, and governor profile", "Workspace", "diagnostics", "open_tab", payload="diagnostics", priority=21, keywords=("diagnostics", "vram", "gpu", "model")),
            # Actions
            PaletteItem("action:new", "New Conversation", "Start a fresh conversation", "Action", "plus", "new_chat", shortcut="Ctrl+N", priority=35, keywords=("new", "chat", "conversation")),
            PaletteItem("action:voice", "Voice: Start or Send", "Start recording, or finish and send", "Action", "mic", "voice_hud", shortcut="Ctrl+Shift+F9", priority=20, keywords=("voice", "mic", "ptt")),
            PaletteItem("action:voice_settings", "Voice Settings", "Microphone, speaker, mute and Hey Jarvis", "Action", "volume_on", "voice_settings", priority=18, keywords=("voice", "microphone", "speaker", "mute", "wake", "hey jarvis")),
            PaletteItem("action:replay", "Replay Last Spoken Answer", "Say the last spoken answer again", "Action", "volume_on", "voice_replay", priority=17, keywords=("voice", "replay", "repeat", "speak")),
            PaletteItem("action:screen", "Capture Screen", "Ask about the window behind Jarvis", "Action", "camera", "screen_capture", shortcut="Ctrl+Alt+Shift+S", priority=19, keywords=("screen", "screenshot", "capture")),
            PaletteItem("layout:compact", "Layout: Compact", "Collapse sidebar and drawer", "Layout", "layout", "set_layout", payload="compact", priority=15, keywords=("compact", "layout")),
            PaletteItem("layout:standard", "Layout: Standard", "Sidebar + conversation stream", "Layout", "layout", "set_layout", payload="standard", priority=14, keywords=("standard", "layout")),
            PaletteItem("layout:expanded", "Layout: Expanded", "Sidebar + stream + workspace drawer", "Layout", "layout", "set_layout", payload="expanded", priority=13, keywords=("expanded", "layout")),
            PaletteItem("theme:dark", "Theme: Dark", "Dark tonal surface palette", "Theme", "moon", "set_theme", payload="dark", priority=10, keywords=("dark", "theme")),
            PaletteItem("theme:light", "Theme: Light", "Light surface palette", "Theme", "sun", "set_theme", payload="light", priority=9, keywords=("light", "theme")),
            PaletteItem("theme:high_contrast", "Theme: High Contrast", "High-contrast accessibility theme", "Theme", "contrast", "set_theme", payload="high_contrast", priority=8, keywords=("contrast", "accessibility", "theme")),
        ]

        items += self._coding_items()

        # Append registered local models from ModelRegistry
        if self._context is not None and getattr(self._context, "model_registry", None) is not None:
            try:
                registry = self._context.model_registry
                active_id = registry.active_model_id
                for idx, prof in enumerate(registry.list_profiles()):
                    is_active = prof.id == active_id
                    is_downloaded = registry.is_model_downloaded(prof.id)
                    arch = "MoE" if prof.is_moe else "Dense"
                    status_tag = "Active" if is_active else ("Offline" if is_downloaded else "Download")
                    items.append(
                        PaletteItem(
                            key=f"model:{prof.id}",
                            title=f"Model: {prof.name}",
                            subtitle=(
                                f"{arch} · {prof.tuning.context_length} tok"
                                + (" · Active" if is_active else (" · Ready offline" if is_downloaded else " · Click to download"))
                            ),
                            category="Model",
                            icon_name="cpu",
                            action_kind="select_model",
                            badge=status_tag,
                            payload=prof.id,
                            priority=(36 - idx) if is_downloaded else (28 - idx),
                            keywords=("model", "switch", prof.id.lower(), prof.name.lower(), arch.lower()),
                        )
                    )
            except Exception:
                pass

        # Append recent conversations from State
        if self._context is not None and self._context.state is not None:
            try:
                rows = self._context.state.list_tasks()
                for row in reversed(rows[-15:]):
                    tid = int(row["id"])
                    goal = str(row.get("goal") or f"Conversation #{tid}")
                    role = str(row.get("role") or "admin")
                    items.append(
                        PaletteItem(
                            key=f"task:{tid}",
                            title=goal,
                            subtitle=f"Open conversation #{tid} (@{role})",
                            category="Conversation",
                            icon_name="tasks",
                            action_kind="open_task",
                            badge=str(row.get("status") or "active"),
                            payload=tid,
                            priority=5,
                            keywords=(goal.lower(), role, f"#{tid}"),
                        )
                    )
            except Exception:
                pass
        return items

    def _coding_items(self) -> list[PaletteItem]:
        coding, composer = self._coding_vm, self._composer_vm
        if coding is None or composer is None:
            return []

        def item(key: str, title: str, subtitle: str, icon: str, payload: Any = None, *, on: bool = True,
                 badge: str = "", words: tuple[str, ...] = ()) -> PaletteItem:
            return PaletteItem(f"coding:{key}", title, subtitle, "Coding", icon, f"coding_{key.partition(':')[0]}",
                               badge=badge, payload=payload, enabled=on, priority=34, keywords=("code", "coding", *words))

        idle, mode = not coding.running, coding.permissionMode
        rows = [
            item("toggle", "Turn Code Mode Off" if composer.codeMode else "Turn Code Mode On",
                 "Toggle Code Mode: the coding agent answers in the chat", "code", words=("toggle", "agent")),
            item("folder", "Choose Project Folder", coding.folder or "No folder chosen", "folder", on=idle,
                 words=("workspace", "repo")),
        ]
        rows += [item(f"mode:{key}", f"Permission Mode: {label}", hint, "shield", key, on=idle,
                      badge="Current" if mode == key else "", words=("permission", "switch"))
                 for key, label, hint in (("plan", "Plan", "The coding agent only reads"),
                                          ("ask", "Ask", "Approve every edit and command"),
                                          ("auto_edit", "Auto-edit", "Edits apply at once and can be undone"))]
        return rows + [
            item("undo", "Undo Last Edit", "Put back the file from before the coding agent's latest edit", "diffs",
                 on=coding.canUndo, words=("revert",)),
            item("compact", "Compact Context", "Shorten earlier tool results of this coding session", "layout",
                 on=idle and coding.hasSession, words=("context", "tokens")),
            item("resume", "Resume Last Session", "Continue the latest saved coding session of this project", "tasks",
                 on=idle, words=("continue", "session")),
            item("new", "New Coding Session", "Empty chat and a fresh coding agent", "plus", on=idle,
                 words=("session", "reset")),
        ]

    @Slot()
    def openPalette(self) -> None:
        self._all_items = self._build_palette_items()
        self._palette_query = ""
        self._palette_selected_index = 0
        self._palette_model.set_items(filter_palette_items("", self._all_items, limit=40))
        self.paletteQueryChanged.emit()
        self.paletteSelectedIndexChanged.emit()
        if not self._palette_open:
            self._palette_open = True
            self.paletteOpenChanged.emit()

    @Slot()
    def closePalette(self) -> None:
        if self._palette_open:
            self._palette_open = False
            self.paletteOpenChanged.emit()

    @Slot()
    def togglePalette(self) -> None:
        if self._palette_open:
            self.closePalette()
        else:
            self.openPalette()

    @Slot(str)
    def setPaletteQuery(self, query: str) -> None:
        if query == self._palette_query:
            return
        self._palette_query = query
        filtered = filter_palette_items(query, self._all_items, limit=40)
        self._palette_model.set_items(filtered)
        self._palette_selected_index = 0
        self.paletteQueryChanged.emit()
        self.paletteSelectedIndexChanged.emit()

    @Slot(int)
    def movePaletteSelection(self, delta: int) -> None:
        count = self._palette_model.rowCount()
        if count <= 0:
            return
        self._palette_selected_index = (self._palette_selected_index + delta) % count
        self.paletteSelectedIndexChanged.emit()

    @Slot(int)
    def executePaletteIndex(self, index: int) -> None:
        item = self._palette_model.item_at(index)
        if item is None:
            return
        self.closePalette()
        kind = item.action_kind
        payload = item.payload
        if kind == "set_role" and self._composer_vm is not None:
            self._composer_vm.setRolePreset(str(payload))
        elif kind == "set_mode" and self._composer_vm is not None:
            self._composer_vm.setMode(str(payload))
        elif kind == "open_tab" and self._app_state is not None:
            self._app_state.openWorkspaceTab(str(payload))
        elif kind == "new_chat" and self._chat_vm is not None:
            self._chat_vm.startNewConversation()
        elif kind == "open_task" and self._chat_vm is not None:
            self._chat_vm.openConversation(int(payload))
        elif kind == "set_layout" and self._app_state is not None:
            self._app_state.setLayoutMode(str(payload))
        elif kind == "set_theme" and self._app_state is not None:
            self._app_state.setThemeMode(str(payload))
        elif kind == "select_model" and self._app_state is not None:
            self._app_state.selectModel(str(payload))
        elif kind.startswith("coding_") and self._coding_vm is not None:
            self._run_coding_command(kind.removeprefix("coding_"), payload)
        elif kind == "voice_hud":
            self.triggerVoiceHud()
        elif kind == "screen_capture":
            self.triggerScreenCapture()
        elif kind == "voice_settings":
            self.voiceSettingsRequested.emit()
        elif kind == "voice_replay":
            self.replayLast()

    def _run_coding_command(self, name: str, payload: Any) -> None:
        coding = self._coding_vm
        if name == "toggle":
            self._composer_vm.setCodeMode(not self._composer_vm.codeMode)
        elif name == "mode":
            coding.setPermissionMode(str(payload))
        else:
            {"folder": coding.chooseFolder, "undo": coding.undoLastEdit, "compact": coding.compactContext,
             "resume": coding.resumeLastSession, "new": coding.newSession}[name]()

    # -- Voice & Vision HUD Slots ------------------------------------------

    def _set_voice_hud_visible(self, visible: bool) -> None:
        val = bool(visible)
        if val != self._voice_hud_visible:
            self._voice_hud_visible = val
            self.voiceHudVisibleChanged.emit()

    def _refuse_while_model_loads(self) -> bool:
        """The model server is down while a model loads, so a turn started now would only fail."""
        if self._app_state is None or not getattr(self._app_state, "modelSwitching", False):
            return False
        self._app_state.showBanner("Wait for the model to finish loading, then try again.", "warning")
        return True

    def _send_recording(self) -> bool:
        """Finish the recording in progress, if there is one, and send it."""
        turn = getattr(self._context.voice, "active", None) if self._context is not None else None
        if turn is None or turn.phase not in ("Opening microphone", "Recording"):
            return False
        self._context.adapter.release_voice_ptt(turn)
        return True

    def _voice_chat(self) -> int | None:
        """The open chat, or a new one that keeps the plan mode chosen for it."""
        if self._composer_vm is not None:
            return self._composer_vm.ensure_chat("Voice conversation")
        return self._chat_vm.ensure_active_task("Voice conversation") if self._chat_vm is not None else None

    @Slot()
    def triggerVoiceHud(self) -> None:
        """Start recording. While recording, finish and send instead."""
        if self._send_recording():
            return
        if self._refuse_while_model_loads():
            return
        self._voice_level = 0.0
        self._voice_state = "listening"
        self._voice_transcript = ""
        if self._context is not None:
            try:
                self._ensure_voice()
                ok, reason = self._context.adapter.check_voice_availability()
                if ok:
                    task_id = self._voice_chat()
                    if task_id is not None:
                        self._context.adapter.start_voice_ptt(task_id)
                elif reason:
                    self._voice_transcript = str(reason)
            except Exception as exc:
                self._voice_transcript = str(exc)
        self.voiceStateChanged.emit()
        self.voiceLevelChanged.emit()
        self.voiceTranscriptChanged.emit()
        self._set_voice_hud_visible(True)

    # -- Voice settings ----------------------------------------------------

    def _show_banner(self, text: str, tone: str = "info") -> None:
        if self._app_state is not None:
            self._app_state.showBanner(text, tone)

    def _ensure_voice(self) -> Any | None:
        """Start the voice service, using the devices chosen in an earlier session if they are still there."""
        if self._context is None:
            return None
        voice = self._context.ensure_voice()
        if voice is not None and not self._saved_devices_applied:
            self._saved_devices_applied = True
            for kind, apply in (("input", self._context.adapter.set_voice_input_device),
                                ("output", self._context.adapter.set_voice_output_device)):
                saved = self._saved_device(kind)
                if saved is not None and (saved == "" or saved in {d["id"] for d in self._devices(kind)}):
                    apply(saved or None)
        return voice

    def _saved_device(self, kind: str) -> str | None:
        value = self._app_state.window_layout.get(f"voice_{kind}_device") if self._app_state is not None else None
        return value if isinstance(value, str) else None

    @staticmethod
    def _devices(kind: str) -> list[dict[str, Any]]:
        from ..voice_devices import list_audio_devices

        found = list_audio_devices(kind)
        # Windows lists each device once per audio system. WASAPI has the full names, and is the default here.
        found = [d for d in found if "WASAPI" in d.hostapi] or found
        # Numbers change when a device is plugged in. The name and audio system together do not.
        return [{"id": f"{d.name}, {d.hostapi}", "label": d.name} for d in found]

    def _device_rows(self, kind: str, current: Any) -> list[dict[str, Any]]:
        rows = [{"id": "", "label": SYSTEM_DEFAULT}, *self._devices(kind)]
        chosen = "" if current is None else str(current)
        if chosen not in {row["id"] for row in rows}:
            rows.append({"id": chosen, "label": chosen})  # set in the configuration file, or unplugged
        return [{**row, "selected": row["id"] == chosen} for row in rows]

    @Slot()
    def refreshVoiceSettings(self) -> None:
        voice = self._ensure_voice()
        if voice is None:
            self._input_devices, self._output_devices = [], []
            self._wake_status = "Voice is not available. Check the [voice] settings and the model server."
        else:
            microphone, output = getattr(voice, "microphone", None), getattr(voice, "output", None)
            if not self._wake_enabled and self._voice_state not in ("listening", "processing", "speaking"):
                # Nothing is using audio, so it is safe to look for newly connected devices.
                getattr(microphone, "refresh_devices", lambda: None)()
            self._input_devices = self._device_rows("input", getattr(microphone, "device", None))
            self._output_devices = self._device_rows("output", getattr(output, "device", None))
        self.voiceSettingsChanged.emit()

    @Slot(str, str)
    def selectVoiceDevice(self, kind: str, device_id: str) -> None:
        if self._ensure_voice() is None or kind not in ("input", "output"):
            return
        adapter = self._context.adapter
        apply = adapter.set_voice_input_device if kind == "input" else adapter.set_voice_output_device
        ok, detail = apply(device_id or None)
        if not ok:
            self._show_banner(detail, "warning")
        if self._app_state is not None:
            self._app_state.window_layout.update({f"voice_{kind}_device": device_id})
        rows = [{**row, "selected": row["id"] == device_id}
                for row in (self._input_devices if kind == "input" else self._output_devices)]
        if kind == "input":
            self._input_devices = rows
        else:
            self._output_devices = rows
        self.voiceSettingsChanged.emit()

    @Slot()
    def toggleMute(self) -> None:
        if self._ensure_voice() is None:
            self._show_banner("Voice is not available.", "warning")
            return
        self._voice_muted = self._context.adapter.set_voice_muted(not self._voice_muted)
        self.voiceSettingsChanged.emit()

    @Slot()
    def replayLast(self) -> None:
        if self._context is None or self._context.adapter.replay_voice_last():
            return
        self._show_banner("Turn the sound back on to replay an answer." if self._voice_muted
                          else "There is no spoken answer to replay yet.", "info")

    @Slot(bool)
    def setWakeEnabled(self, enabled: bool) -> None:
        """Listen for "Hey Jarvis". Off at every start, so the microphone never opens unasked."""
        voice = self._ensure_voice()
        if voice is None:
            self._show_banner("Voice is not available.", "warning")
            return
        task_id = None
        if enabled:
            task_id = self._voice_chat()
            if task_id is None:
                return
        self._wake_enabled = enabled
        self._context.adapter.set_voice_wake(task_id)
        self.voiceSettingsChanged.emit()

    @Slot()
    def _follow_chat_with_wake(self) -> None:
        """Spoken requests go to the chat on screen. A blank new chat takes over with its first message."""
        if self._wake_enabled and self._context is not None and self._chat_vm.activeTaskId >= 0:
            if getattr(self._context.voice, "wake_task", None) != self._chat_vm.activeTaskId:
                self._context.adapter.set_voice_wake(self._chat_vm.activeTaskId)

    @Slot(int)
    def _on_conversation_deleted(self, task_id: int) -> None:
        if self._wake_enabled and getattr(self._context.voice, "wake_task", None) == task_id:
            self.setWakeEnabled(False)
            self._show_banner('"Hey Jarvis" is off because its chat was deleted.', "info")

    # -- Screen capture ----------------------------------------------------

    def attach_window(self, window: Any) -> None:
        self._window = window

    def _own_windows(self) -> list[Any]:
        return [w for w in QGuiApplication.topLevelWindows() if w.isVisible()]

    @Slot()
    def refreshCaptureChoices(self) -> None:
        """List what can be captured: the window behind Jarvis, each monitor, and other open windows."""
        rows = [{"kind": "foreground", "target": 0, "label": "Window behind Jarvis", "icon": "layout"}]
        try:
            from ..screen_capture import DesktopCapture

            desktop = DesktopCapture()
            monitors = desktop.monitor_choices()
            own = {int(w.winId()) for w in self._own_windows()}
            rows += [{"kind": "monitor", "target": n, "icon": "maximize",
                      "label": f"Monitor {n}" if len(monitors) > 1 else "Whole screen"}
                     for n in range(1, len(monitors) + 1)]
            rows += [{"kind": "window", "target": int(handle), "label": title, "icon": "camera"}
                     for handle, title in desktop.choices()
                     if int(handle) not in own and title != "Program Manager"]
        except (ToolError, ImportError, OSError):
            pass  # The first choice still reports why when it is used.
        self._capture_choices = rows
        self.captureChoicesChanged.emit()

    @Slot()
    def triggerScreenCapture(self) -> None:
        self.captureScreen("foreground", 0)

    @Slot(str, "QVariant")
    def captureScreen(self, kind: str, target: Any) -> None:
        """Step out of the way, take the picture, come back, then ask the model about it."""
        if self._capture_waiting or self._refuse_while_model_loads():
            return
        if self._context is None or self._context.turns is None:
            self._show_banner("Local runtime backend is not configured for screen capture.", "warning")
            return
        if self._app_state is not None and self._app_state.isStreaming:
            self._show_banner("Wait for the current reply to finish, or stop it, then capture again.", "warning")
            return
        from ..screen_capture import Capture

        request = Capture(target=kind, monitor=int(target) if kind == "monitor" else 1,
                          window=int(target) if kind == "window" else None)
        self._set_voice_hud_visible(False)
        window = self._window if self._window is not None and self._window.isVisible() else None
        self._capture_waiting = True
        if window is not None:
            window.setVisible(False)
        QTimer.singleShot(HIDE_DELAY_MS if window is not None else 0, lambda: self._finish_capture(request, window))

    def _finish_capture(self, request: Any, window: Any | None) -> None:
        """Take the picture and read the window's controls while Jarvis is out of the way and focus is elsewhere."""
        frame = pending = None
        problem = ""
        try:
            from ..screen_capture import DesktopCapture
            from ..screen_uia import start_read

            desktop = DesktopCapture()
            try:
                pending = start_read(desktop, request, seconds=TREE_SECONDS)
            except (ToolError, OSError):
                pass  # The picture below either works or explains why the window cannot be read.
            frame = desktop.grab(request)
        except ImportError:
            problem = "Install Jarvis's pinned screenshot dependencies."
        except (ToolError, OSError) as exc:
            problem = f"Screen capture unavailable: {exc}"
        except Exception:  # Whatever goes wrong, the hidden window has to come back.
            problem = "Screen capture failed unexpectedly."
        self._await_tree(request, window, frame, pending, problem)

    def _await_tree(self, request: Any, window: Any | None, frame: Any, pending: Any, problem: str) -> None:
        if pending is not None and not pending.done:
            QTimer.singleShot(TREE_POLL_MS, lambda: self._await_tree(request, window, frame, pending, problem))
            return
        tree = None
        if pending is not None:
            try:
                tree = pending.wait()
            except ToolError:
                pass
        self._capture_waiting = False
        if window is not None:
            window.setVisible(True)
            window.requestActivate()
        if frame is not None:
            frame.tree = tree
        elif tree is not None and tree.usable():
            # Another window covering this one spoils the picture, but not the controls.
            from ..screen_capture import Frame

            frame = Frame(None, tree.bounds, request.target, False, tree)
        else:
            self._show_banner(problem, "warning")
            return
        typed = self._composer_vm.text.strip() if self._composer_vm is not None else ""
        question = typed or "What is on the screen?"
        task_id = self._chat_vm.ensure_active_task(question, role="vision") if self._chat_vm is not None else None
        if task_id is None:
            return
        turn_id = uuid4().hex
        self._chat_vm.append_user_message(question, turn_id=turn_id)
        if typed:
            self._composer_vm.setText("")
        self._context.adapter.submit_screen_review(self._context.turns, task_id, question, frame, turn_id=turn_id)

    # -- Stop --------------------------------------------------------------

    @Slot()
    def bargeInCancel(self) -> None:
        if self._context is not None:
            self._context.adapter.interrupt_voice(background=True)
        self._voice_state = "idle"
        self._voice_level = 0.0
        self._voice_transcript = ""
        self.voiceStateChanged.emit()
        self.voiceLevelChanged.emit()
        self.voiceTranscriptChanged.emit()
        self._set_voice_hud_visible(False)
