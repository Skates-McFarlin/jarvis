"""Command Palette (Ctrl+K) and Floating Voice/Vision HUD view-model for QML."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Property, QObject, Signal, Slot
from PySide6.QtQml import QmlElement, QmlSingleton

from ..ui.command_palette_model import PaletteItem, PaletteListModel, filter_palette_items
from ..ui.shell import ShellContext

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

    def __init__(
        self,
        context: ShellContext | None = None,
        app_state: Any | None = None,
        chat_vm: Any | None = None,
        composer_vm: Any | None = None,
        workspace_vm: Any | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._context = context
        self._app_state = app_state
        self._chat_vm = chat_vm
        self._composer_vm = composer_vm
        self._workspace_vm = workspace_vm

        # Reuse existing virtualized PaletteListModel with roleNames()
        self._palette_model = PaletteListModel(self)
        self._palette_open: bool = False
        self._palette_query: str = ""
        self._palette_selected_index: int = 0
        self._all_items: list[PaletteItem] = []

        # Voice / Vision HUD state
        self._voice_hud_visible: bool = False
        self._voice_state: str = "idle"  # "idle" | "listening" | "thinking" | "speaking" | "capturing"
        self._voice_level: float = 0.0
        self._voice_transcript: str = ""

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
        self._voice_state = state
        self.voiceStateChanged.emit()
        if state in ("listening", "thinking", "speaking"):
            self._set_voice_hud_visible(True)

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

    @Property(str, notify=paletteQueryChanged)
    def paletteQuery(self) -> str:
        return self._palette_query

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
            "listening": "Listening…",
            "thinking": "Thinking…",
            "speaking": "Speaking…",
            "capturing": "Capturing screen…",
        }.get(self._voice_state, self._voice_state.capitalize())

    @Property(float, notify=voiceLevelChanged)
    def voiceLevel(self) -> float:
        return self._voice_level

    @Property(str, notify=voiceTranscriptChanged)
    def voiceTranscript(self) -> str:
        return self._voice_transcript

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
            PaletteItem("tab:diffs", "Open Diffs & Approvals", "Review file changes and pending approvals", "Workspace", "diffs", "open_tab", payload="diffs", priority=22, keywords=("diffs", "approvals", "permissions")),
            PaletteItem("tab:diagnostics", "Open Hardware & Diagnostics", "Inspect GPU VRAM, quantization, and governor profile", "Workspace", "diagnostics", "open_tab", payload="diagnostics", priority=21, keywords=("diagnostics", "vram", "gpu", "model")),
            # Actions
            PaletteItem("action:new", "New Conversation", "Start a fresh conversation", "Action", "plus", "new_chat", shortcut="Ctrl+N", priority=35, keywords=("new", "chat", "conversation")),
            PaletteItem("action:voice", "Toggle Voice HUD", "Open floating voice push-to-talk pill", "Action", "mic", "voice_hud", shortcut="Ctrl+Shift+F9", priority=20, keywords=("voice", "mic", "ptt")),
            PaletteItem("action:screen", "Capture Screen", "Capture visible screen area for review", "Action", "camera", "screen_capture", shortcut="Ctrl+Alt+Shift+S", priority=19, keywords=("screen", "screenshot", "capture")),
            PaletteItem("layout:compact", "Layout: Compact", "Collapse sidebar and drawer", "Layout", "layout", "set_layout", payload="compact", priority=15, keywords=("compact", "layout")),
            PaletteItem("layout:standard", "Layout: Standard", "Sidebar + conversation stream", "Layout", "layout", "set_layout", payload="standard", priority=14, keywords=("standard", "layout")),
            PaletteItem("layout:expanded", "Layout: Expanded", "Sidebar + stream + workspace drawer", "Layout", "layout", "set_layout", payload="expanded", priority=13, keywords=("expanded", "layout")),
            PaletteItem("theme:dark", "Theme: Dark", "Dark tonal surface palette", "Theme", "moon", "set_theme", payload="dark", priority=10, keywords=("dark", "theme")),
            PaletteItem("theme:light", "Theme: Light", "Light surface palette", "Theme", "sun", "set_theme", payload="light", priority=9, keywords=("light", "theme")),
            PaletteItem("theme:high_contrast", "Theme: High Contrast", "High-contrast accessibility theme", "Theme", "contrast", "set_theme", payload="high_contrast", priority=8, keywords=("contrast", "accessibility", "theme")),
        ]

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
        elif kind == "voice_hud":
            self.triggerVoiceHud()
        elif kind == "screen_capture":
            self.triggerScreenCapture()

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

    @Slot()
    def triggerVoiceHud(self) -> None:
        if self._refuse_while_model_loads():
            return
        self._voice_level = 0.0
        self._voice_state = "listening"
        self._voice_transcript = ""
        if self._context is not None:
            try:
                self._context.ensure_voice()
                ok, reason = self._context.adapter.check_voice_availability()
                if ok:
                    task_id = (
                        self._chat_vm.ensure_active_task("Voice conversation")
                        if self._chat_vm is not None
                        else None
                    )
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

    @Slot()
    def triggerScreenCapture(self) -> None:
        if self._refuse_while_model_loads():
            return
        self._voice_state = "capturing"
        self._voice_level = 0.0
        self._voice_transcript = ""
        self.voiceStateChanged.emit()
        self.voiceLevelChanged.emit()
        self.voiceTranscriptChanged.emit()
        self._set_voice_hud_visible(True)

        if self._context is None or self._context.turns is None:
            if self._app_state is not None:
                self._app_state.showBanner("Local runtime backend is not configured for screen capture.", "warning")
            return
        try:
            from ..screen_capture import Capture

            capture = Capture()
            question = (
                self._composer_vm.text.strip()
                if self._composer_vm is not None and self._composer_vm.text.strip()
                else "Review this screenshot."
            )
            task_id = (
                self._chat_vm.ensure_active_task(question, role="vision")
                if self._chat_vm is not None
                else None
            )
            if task_id is not None:
                self._context.adapter.submit_screen_review(
                    self._context.turns,
                    task_id,
                    question,
                    capture,
                )
        except Exception as exc:
            if self._app_state is not None:
                self._app_state.showBanner(f"Screen capture unavailable: {exc}", "warning")
            self._set_voice_hud_visible(False)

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

    @Slot()
    def hideVoiceHud(self) -> None:
        self._set_voice_hud_visible(False)
