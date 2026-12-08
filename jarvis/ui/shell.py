"""Unified, adaptive PySide6 desktop application shell for Jarvis.

Wires QMainWindow to the Phase 2 runtime adapter layer (QtRuntimeAdapter,
Turns, Core, Runtime, State, Workspace, AppInteraction, DesktopTurn) and uses
only the Phase 3 Product Design System (zero inline setStyleSheet calls).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence
from uuid import uuid4

from PySide6.QtCore import (
    QAbstractAnimation,
    QEvent,
    Property,
    QRect,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QCloseEvent, QGuiApplication, QKeyEvent, QKeySequence, QSessionManager, QShortcut, QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..app_interaction import AppInteraction
from ..config import Config, JarvisError
from ..core import Core
from ..desktop_turn import DesktopTurn
from ..hardware_probe import HardwareProfile, probe_hardware
from ..model_downloader import ModelDownloadManager
from ..model_registry import ModelRegistry
from ..model_switcher import BackendLifecycleAdapter, ModelSwitcher, SwitchDecision
from ..qt_adapter import QtRuntimeAdapter
from ..resource_governor import ResourceGovernor, RuntimeProfile
from ..routing import INTERACTION_MODES, INTERACTION_MODE_LABELS, normalize_interaction_mode
from ..runtime import Runtime, make_runtime
from ..runtime_events import (
    PhaseChangedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunStartedEvent,
)
from ..screen_capture import Capture
from ..state import State, _UNSET
from ..tool_flow import ToolFlow
from ..tool_schema import TOOLS
from ..turns import Turns
from ..workspace import Workspace
from .accessibility import install_accessibility_factory
from .artifact_workbench import ArtifactWorkbench, DiffViewerWidget
from .command_palette import CommandPalette
from .command_palette_model import PaletteItem, PaletteRegistry
from .conversation_workspace import ConversationWorkspace
from .diagnostics_tuning import DiagnosticsTuningView
from .global_hotkey import (
    DEFAULT_GLOBAL_HOTKEY,
    HotkeyRegistrationResult,
    Win32GlobalHotkeyManager,
    Win32HotkeyApi,
)
from .history_model import HistoryItem, HistoryListView, ROLE_LABELS, STATUS_LABELS
from .knowledge_workspace import KnowledgeMemoryWorkspace
from .layout_state import (
    DEFAULT_SIDEBAR_WIDTH,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_WORKSPACE_WIDTH,
    LayoutMode,
    MIN_CONVERSATION_WIDTH,
    MIN_SIDEBAR_WIDTH,
    MIN_WORKSPACE_WIDTH,
    ShellState,
    ShellStateStore,
    available_screen_geometries,
    decode_qt_bytes,
    encode_qt_bytes,
    validate_rect_on_screens,
)
from .primitives import (
    IconButton,
    JarvisBadge,
    JarvisBanner,
    JarvisButton,
    JarvisEmptyState,
    JarvisLabel,
    JarvisSearchInput,
    JarvisSplitter,
    JarvisTextEdit,
)
from .status_indicator import RuntimeStatusIndicator
from .system_tray import JarvisSystemTray
from .task_workbench import TaskAgentWorkbench
from .theme import ThemeManager, repolish
from .turn_elements import ArtifactCard
from .voice_assistant import VoiceAssistantWindow
from .windows_native import Win32PowerDeviceMonitor
from .workspace_drawer import SecondaryWorkspaceDrawer

_QWIDGETSIZE_MAX = 16777215
_CACHED_INITIAL_HARDWARE: HardwareProfile | None = None


def _initial_host_hardware() -> HardwareProfile:
    global _CACHED_INITIAL_HARDWARE
    if _CACHED_INITIAL_HARDWARE is None:
        _CACHED_INITIAL_HARDWARE = probe_hardware()
    return _CACHED_INITIAL_HARDWARE


@dataclass
class ShellContext:
    """Explicit wiring container connecting the Qt shell to Phase 2 runtime services."""

    config: Config
    state: State
    adapter: QtRuntimeAdapter
    runtime: Runtime | None = None
    core: Core | None = None
    turns: Turns | None = None
    governor: ResourceGovernor | None = None
    system_one: Any | None = None
    model_registry: ModelRegistry | None = None
    model_switcher: ModelSwitcher | None = None
    model_downloader: ModelDownloadManager | None = None
    tool_flow: ToolFlow | None = None
    voice: Any | None = None
    workspace_cls: type[Workspace] = Workspace
    app_interaction_cls: type[AppInteraction] = AppInteraction
    desktop_turn_cls: type[DesktopTurn] = DesktopTurn

    def attach_voice(self, voice: Any) -> Any:
        """Bind a single shared Voice instance to ShellContext and QtRuntimeAdapter."""
        self.voice = voice
        if voice is not None:
            if self.governor is not None and getattr(voice, "governor", None) is None:
                voice.governor = self.governor
            self.adapter.attach_voice(voice)
        return voice

    def ensure_voice(self, factory: Callable[[Config, Turns], Any] | None = None) -> Any | None:
        """Lazily initialize and attach the shared Voice service without duplicating Runtime."""
        if self.voice is not None:
            if self.adapter.voice is not self.voice:
                self.adapter.attach_voice(self.voice)
            return self.voice
        if self.turns is None:
            return None
        builder = factory
        if builder is None:
            from ..voice_devices import local_voice
            builder = local_voice
        try:
            voice = builder(self.config, self.turns)
        except JarvisError:
            return None
        return self.attach_voice(voice)

    def get_tool_flow(self) -> ToolFlow | None:
        if self.tool_flow is not None:
            return self.tool_flow
        try:
            self.tool_flow = ToolFlow(self.config, self.state, self.runtime, system_one=self.system_one)
        except JarvisError:
            return None
        return self.tool_flow

    def apply_runtime_profile(self, profile: RuntimeProfile) -> None:
        """Apply an active ResourceGovernor profile to config, Core, Turns, and Runtime between turns."""
        if self.governor is not None and self.governor.is_turn_active:
            return
        hw = self.governor.hardware if self.governor is not None else None
        wl = self.governor.workload if self.governor is not None else None
        self.config = profile.apply_to_config(self.config, hardware=hw, workload=wl)
        if self.core is not None:
            self.core.config = self.config
        if self.turns is not None:
            self.turns.config = self.config
        if self.runtime is not None and hasattr(self.runtime, "context"):
            self.runtime.context = profile.context_size

    @classmethod
    def create(
        cls,
        config: Config,
        *,
        runtime: Runtime | None = None,
        state: State | None = None,
        adapter: QtRuntimeAdapter | None = None,
        governor: ResourceGovernor | None = None,
        system_one: Any | None = None,
        model_registry: ModelRegistry | None = None,
        model_switcher: ModelSwitcher | None = None,
        model_downloader: ModelDownloadManager | None = None,
        lifecycle: BackendLifecycleAdapter | None = None,
        voice: Any | None = None,
        auto_connect_quit: bool = True,
        create_runtime: bool = True,
    ) -> ShellContext:
        db_path = Path(config.state_dir) / "jarvis.sqlite3"
        resolved_state = state if state is not None else State(db_path, config.project)
        resolved_governor = (
            governor
            if governor is not None
            else ResourceGovernor(hardware=_initial_host_hardware())
        )
        resolved_system_one = system_one
        if resolved_system_one is None:
            resolved_system_one = getattr(resolved_governor, "system_one", None)
        if resolved_system_one is None:
            from ..system_one import SystemOneClassifier
            resolved_system_one = SystemOneClassifier.from_app_config(config, state=resolved_state)
        resolved_governor.register_system_one(resolved_system_one)
        resolved_runtime = runtime
        if resolved_runtime is None and create_runtime:
            resolved_runtime = make_runtime(config, config.backend)
        resolved_core = (
            Core(config, resolved_state, resolved_runtime, governor=resolved_governor, system_one=resolved_system_one)
            if resolved_runtime is not None
            else None
        )
        resolved_turns = (
            Turns(config, resolved_state, resolved_runtime, governor=resolved_governor, system_one=resolved_system_one)
            if resolved_runtime is not None
            else None
        )
        resolved_adapter = (
            adapter
            if adapter is not None
            else QtRuntimeAdapter(
                state=resolved_state,
                governor=resolved_governor,
                system_one=resolved_system_one,
                auto_connect_quit=auto_connect_quit,
            )
        )
        if adapter is not None and getattr(resolved_adapter.controller, "governor", None) is None:
            resolved_adapter.controller.governor = resolved_governor
        if adapter is not None and getattr(resolved_adapter.controller, "system_one", None) is None:
            resolved_adapter.set_system_one(resolved_system_one)
        resolved_registry = (
            model_registry
            if model_registry is not None
            else ModelRegistry(state=resolved_state, hardware=resolved_governor.hardware)
        )
        resolved_downloader = (
            model_downloader
            if model_downloader is not None
            else ModelDownloadManager(
                on_completed=lambda mid, gguf, mm: resolved_registry.attach_downloaded_files(mid, gguf, mm),
            )
        )
        ctx = cls(
            config=config,
            state=resolved_state,
            adapter=resolved_adapter,
            runtime=resolved_runtime,
            core=resolved_core,
            turns=resolved_turns,
            governor=resolved_governor,
            system_one=resolved_system_one,
            model_registry=resolved_registry,
            model_switcher=model_switcher,
            model_downloader=resolved_downloader,
            voice=voice,
        )
        if voice is not None:
            ctx.attach_voice(voice)
        if ctx.model_switcher is None:
            ctx.model_switcher = ModelSwitcher(
                resolved_registry,
                config=ctx.config,
                state=resolved_state,
                runtime=resolved_runtime,
                core=resolved_core,
                turns=resolved_turns,
                governor=resolved_governor,
                lifecycle=lifecycle,
                on_config_updated=lambda next_cfg: setattr(ctx, "config", next_cfg),
            )
        return ctx

    def switch_project(self, project: str) -> State:
        """Open State, Core, and Turns for another project in the same database."""
        next_config = replace(self.config, project=project)
        next_state = State(self.state.path, project)
        self.config = next_config
        self.state = next_state
        self.tool_flow = None
        self.adapter.set_state(next_state)
        if self.system_one is not None:
            self.system_one.state = next_state
        if self.runtime is not None:
            self.core = Core(next_config, next_state, self.runtime, governor=self.governor, system_one=self.system_one)
            self.turns = Turns(next_config, next_state, self.runtime, governor=self.governor, system_one=self.system_one)
        if self.voice is not None and self.turns is not None:
            self.voice.turns = self.turns
        if self.model_switcher is not None:
            self.model_switcher.bind_services(
                config=self.config,
                state=next_state,
                runtime=self.runtime,
                core=self.core,
                turns=self.turns,
            )
        return next_state


class JarvisShellWindow(QMainWindow):
    """Unified, adaptive Jarvis desktop application shell."""

    layout_mode_changed = Signal(object)  # emits LayoutMode
    interaction_mode_changed = Signal(str)  # emits "auto" | "quick" | "deep"
    model_switched = Signal(object)  # emits SwitchDecision
    project_changed = Signal(str)
    conversation_selected = Signal(object)  # emits HistoryItem | None
    prompt_submitted = Signal(str)
    unified_input_dispatched = Signal(str, object)  # emits (source, handle_or_none)
    summoned_compact = Signal()
    hotkey_conflict = Signal(str, str)  # emits (spec, detail)
    voice_trigger_requested = Signal()
    screenshot_capture_requested = Signal()
    system_suspended = Signal()
    system_resumed = Signal(str, bool, str)
    exit_requested = Signal()

    def __init__(
        self,
        context: ShellContext,
        theme_manager: ThemeManager,
        *,
        screens_provider: Callable[[], Sequence[QRect]] | None = None,
        owns_adapter: bool = True,
        restore_state: bool = True,
        enable_global_hotkey: bool = False,
        global_hotkey: str | None = None,
        hotkey_api: Win32HotkeyApi | None = None,
        enable_system_tray: bool = False,
        tray_available_probe: Callable[[], bool] | None = None,
        create_native_tray: bool = True,
        enable_power_monitor: bool = True,
        voice_handler: Callable[[], str | None] | None = None,
        screenshot_handler: Callable[[], Any] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.context = context
        self.theme_manager = theme_manager
        self._screens_provider = screens_provider
        self._owns_adapter = owns_adapter
        self._state_store = ShellStateStore(context.state)
        self._voice_handler = voice_handler
        self._screenshot_handler = screenshot_handler
        self._voice_window: VoiceAssistantWindow | None = None
        self._attached_files: list[Path] = []
        self._last_hotkey_result: HotkeyRegistrationResult | None = None
        self._enable_system_tray = bool(enable_system_tray)
        self._exiting: bool = False
        self._cleaned_up_for_exit: bool = False
        self._prev_quit_on_last_window_closed: bool | None = None
        self._diagnostics_polling_before_suspend: bool = False
        self._screen_signal_connected: bool = False
        self.system_tray: JarvisSystemTray | None = None
        self.context.adapter.voice_turn_completed.connect(self._on_voice_turn_completed)

        self._layout_mode: LayoutMode = LayoutMode.STANDARD_CONVERSATION
        self._interaction_mode: str = "auto"
        self._last_routed_detail: str = ""
        self._sidebar_visible: bool = True
        self._workspace_visible: bool = False
        self._last_sidebar_width: int = DEFAULT_SIDEBAR_WIDTH
        self._last_workspace_width: int = DEFAULT_WORKSPACE_WIDTH
        self._active_task_id: int | None = None
        self._active_turn_id: str | None = None
        self._pending_branch_reload: bool = False
        self._restoring: bool = False

        # Animated width backing values for reduced-motion-aware panel collapse/expand.
        self._sidebar_anim_width: int = DEFAULT_SIDEBAR_WIDTH
        self._workspace_anim_width: int = DEFAULT_WORKSPACE_WIDTH
        self._sidebar_animation = None
        self._workspace_animation = None

        self.setWindowTitle("Jarvis")
        self.setMinimumSize(640, 480)
        self.resize(DEFAULT_WINDOW_SIZE)
        install_accessibility_factory()

        self._build_ui()
        self._build_command_palette()
        self._build_global_hotkey(
            enable=enable_global_hotkey,
            spec=global_hotkey,
            api=hotkey_api,
        )
        self._build_system_tray(
            enable=enable_system_tray,
            available_probe=tray_available_probe,
            create_native_tray=create_native_tray,
        )
        self._build_power_and_lifecycle(enable_power_monitor=enable_power_monitor)
        self._build_shortcuts()
        self._connect_adapter()
        self._load_projects()
        self.sync_active_model_selector()
        self.refresh_history()

        if restore_state:
            self.restore_shell_state()
        else:
            self.set_layout_mode(LayoutMode.STANDARD_CONVERSATION, animate=False)

    # ------------------------------------------------------------------
    # Qt properties for reduced-motion-aware panel animations
    # ------------------------------------------------------------------
    def _get_sidebar_anim_width(self) -> int:
        return self._sidebar_anim_width

    def _set_sidebar_anim_width(self, width: int) -> None:
        clamped = max(0, int(width))
        self._sidebar_anim_width = clamped
        self.sidebar_panel.setMinimumWidth(0)
        self.sidebar_panel.setMaximumWidth(clamped)
        self._sync_splitter_for_widths(sidebar_w=clamped)

    sidebarAnimWidth = Property(int, _get_sidebar_anim_width, _set_sidebar_anim_width)

    def _get_workspace_anim_width(self) -> int:
        return self._workspace_anim_width

    def _set_workspace_anim_width(self, width: int) -> None:
        clamped = max(0, int(width))
        self._workspace_anim_width = clamped
        self.workspace_drawer.setMinimumWidth(0)
        self.workspace_drawer.setMaximumWidth(clamped)
        self._sync_splitter_for_widths(workspace_w=clamped)

    workspaceAnimWidth = Property(int, _get_workspace_anim_width, _set_workspace_anim_width)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setProperty("surface", "canvas")
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top header bar
        self.header_bar = QFrame(central)
        self.header_bar.setProperty("shellSurface", "header")
        header_layout = QHBoxLayout(self.header_bar)
        header_layout.setContentsMargins(12, 8, 12, 8)
        header_layout.setSpacing(10)

        self.sidebar_toggle_button = IconButton(
            "sidebar",
            accessible_name="Toggle navigation sidebar",
            accessible_description="Show or hide the project and history sidebar",
            tooltip="Toggle sidebar (Ctrl+B)",
            theme_manager=self.theme_manager,
            parent=self.header_bar,
        )
        self.sidebar_toggle_button.clicked.connect(self.toggle_sidebar)
        header_layout.addWidget(self.sidebar_toggle_button)

        self.conversation_title_label = JarvisLabel(
            "New conversation",
            role="section",
            accessible_name="Active conversation title",
            parent=self.header_bar,
        )
        self.conversation_title_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        header_layout.addWidget(self.conversation_title_label, 1)

        self.conversation_meta_badge = JarvisBadge(
            "General",
            tone="neutral",
            accessible_name="Conversation role",
            parent=self.header_bar,
        )
        header_layout.addWidget(self.conversation_meta_badge)

        # Mode switcher segmented control
        mode_frame = QFrame(self.header_bar)
        mode_frame.setProperty("shellSurface", "segmented")
        mode_frame.setAccessibleName("Layout mode selector")
        mode_layout = QHBoxLayout(mode_frame)
        mode_layout.setContentsMargins(2, 2, 2, 2)
        mode_layout.setSpacing(2)

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_buttons: dict[LayoutMode, QPushButton] = {}
        for mode in LayoutMode:
            btn = QPushButton(mode.short_label, mode_frame)
            btn.setProperty("jarvisRole", "modeButton")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(f"{mode.label} ({mode.shortcut})")
            btn.setAccessibleName(mode.label)
            btn.setAccessibleDescription(f"Switch layout to {mode.label} ({mode.shortcut})")
            btn.clicked.connect(lambda _checked=False, m=mode: self.set_layout_mode(m))
            self._mode_group.addButton(btn)
            self._mode_buttons[mode] = btn
            mode_layout.addWidget(btn)
        header_layout.addWidget(mode_frame)

        # Discreet adapter-driven runtime/connectivity status indicator
        self.status_indicator = RuntimeStatusIndicator(
            self.context.adapter,
            parent=self.header_bar,
        )
        header_layout.addWidget(self.status_indicator)

        self.palette_button = IconButton(
            "command",
            accessible_name="Open command palette",
            accessible_description="Open the universal command palette (Ctrl+K)",
            tooltip="Command palette (Ctrl+K)",
            theme_manager=self.theme_manager,
            parent=self.header_bar,
        )
        self.palette_button.clicked.connect(self.open_command_palette)
        header_layout.addWidget(self.palette_button)

        self.workspace_toggle_button = IconButton(
            "panel_right",
            accessible_name="Toggle secondary workspace drawer",
            accessible_description="Show or hide the secondary workspace drawer",
            tooltip="Toggle workspace drawer (Ctrl+E)",
            theme_manager=self.theme_manager,
            parent=self.header_bar,
        )
        self.workspace_toggle_button.clicked.connect(self.toggle_workspace_drawer)
        header_layout.addWidget(self.workspace_toggle_button)

        root.addWidget(self.header_bar)

        # Inline banner for global hotkey conflicts or quick-access notices (hidden until needed)
        self.hotkey_banner = JarvisBanner(
            "",
            tone="warning",
            dismissible=True,
            theme_manager=self.theme_manager,
            parent=central,
        )
        self.hotkey_banner.setVisible(False)
        root.addWidget(self.hotkey_banner)

        # Main three-pane splitter
        self.main_splitter = JarvisSplitter(
            Qt.Orientation.Horizontal,
            accessible_name="Main workspace splitter",
            accessible_description="Resize sidebar, conversation area, and secondary workspace drawer",
            parent=central,
        )
        self.main_splitter.splitterMoved.connect(self._on_splitter_moved)

        # Pane 0: Collapsible project & navigation sidebar
        self.sidebar_panel = self._build_sidebar(self.main_splitter)
        self.main_splitter.addWidget(self.sidebar_panel)

        # Pane 1: Central conversation container + persistent bottom command composer slot
        self.center_panel = self._build_center_pane(self.main_splitter)
        self.main_splitter.addWidget(self.center_panel)

        # Pane 2: Context-sensitive secondary workspace drawer (QStackedWidget)
        self.workspace_drawer = SecondaryWorkspaceDrawer(
            theme_manager=self.theme_manager,
            parent=self.main_splitter,
        )
        self.workspace_drawer.close_requested.connect(lambda: self.set_workspace_visible(False))

        # Mount live Task & Agent Workbench inside the secondary workspace "tasks" slot.
        self.task_workbench = TaskAgentWorkbench(
            self.context.adapter,
            state_provider=lambda: self.context.state,
            tool_flow_provider=self.context.get_tool_flow,
            theme_manager=self.theme_manager,
            parent=self.workspace_drawer,
        )
        self.task_workbench.artifact_opened.connect(self._on_workbench_artifact_opened)
        self.task_workbench.attention_changed.connect(self._on_workbench_attention_changed)
        self.workspace_drawer.set_panel("tasks", self.task_workbench)

        # Mount integrated Artifact Workbench inside "artifacts" and DiffViewerWidget inside "diffs".
        self.artifact_workbench = ArtifactWorkbench(
            state_provider=lambda: self.context.state,
            draft_root_provider=self._resolve_draft_root,
            specs_root_provider=lambda: self.context.config.config_dir / "docs" / "specs",
            theme_manager=self.theme_manager,
            parent=self.workspace_drawer,
        )
        self.workspace_drawer.set_panel("artifacts", self.artifact_workbench)

        self.diff_viewer = DiffViewerWidget(
            theme_manager=self.theme_manager,
            parent=self.workspace_drawer,
        )
        self.workspace_drawer.set_panel("diffs", self.diff_viewer)

        # Mount transparent Knowledge & Memory Workspace inside "knowledge" slot.
        self.knowledge_workspace = KnowledgeMemoryWorkspace(
            state_provider=lambda: self.context.state,
            fallback_root_provider=lambda: getattr(self.context.config, "knowledge_root", None),
            adapter=self.context.adapter,
            theme_manager=self.theme_manager,
            parent=self.workspace_drawer,
        )
        self.knowledge_workspace.conversation_open_requested.connect(self.open_conversation)
        self.workspace_drawer.set_panel("knowledge", self.knowledge_workspace)

        # Mount dedicated Diagnostics & Tuning view inside "diagnostics" slot (zero telemetry in default UI).
        self.diagnostics_view = DiagnosticsTuningView(
            governor_provider=lambda: self.context.governor,
            config_provider=lambda: self.context.config,
            state_provider=lambda: self.context.state,
            runtime_provider=lambda: self.context.runtime,
            recovery_report_provider=lambda: self.context.adapter.last_recovery_report,
            model_registry_provider=lambda: self.context.model_registry,
            model_switcher_provider=lambda: self.context.model_switcher,
            on_profile_applied=self.context.apply_runtime_profile,
            on_model_switched=lambda _dec: self.sync_active_model_selector(),
            theme_manager=self.theme_manager,
            parent=self.workspace_drawer,
        )
        self.workspace_drawer.set_panel("diagnostics", self.diagnostics_view)

        self.main_splitter.addWidget(self.workspace_drawer)

        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)

        root.addWidget(self.main_splitter, 1)
        self.setCentralWidget(central)
        repolish(self.header_bar)

    def _build_sidebar(self, parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setProperty("shellSurface", "sidebar")
        panel.setMinimumWidth(MIN_SIDEBAR_WIDTH)
        panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        panel.setAccessibleName("Project and navigation sidebar")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Project selector + New button
        project_row = QHBoxLayout()
        project_row.setContentsMargins(0, 0, 0, 0)
        project_row.setSpacing(6)

        self.project_selector = QComboBox(panel)
        self.project_selector.setAccessibleName("Active project")
        self.project_selector.setAccessibleDescription("Select the active Jarvis project")
        self.project_selector.currentTextChanged.connect(self._on_project_selected)
        project_row.addWidget(self.project_selector, 1)

        self.new_conversation_button = JarvisButton(
            "New",
            variant="primary",
            size="sm",
            icon_name="plus",
            theme_manager=self.theme_manager,
            accessible_name="New conversation",
            accessible_description="Start a new conversation (Ctrl+N)",
            parent=panel,
        )
        self.new_conversation_button.setToolTip("New conversation (Ctrl+N)")
        self.new_conversation_button.clicked.connect(self.start_new_conversation)
        project_row.addWidget(self.new_conversation_button)
        layout.addLayout(project_row)

        # Navigation quick-entry to Task & Agent Workbench
        workbench_nav_row = QHBoxLayout()
        workbench_nav_row.setContentsMargins(0, 0, 0, 0)
        workbench_nav_row.setSpacing(6)

        self.workbench_nav_button = JarvisButton(
            "Task & Agent Workbench",
            variant="secondary",
            size="sm",
            icon_name="tasks",
            theme_manager=self.theme_manager,
            accessible_name="Open Task and Agent Workbench",
            accessible_description="Inspect live runtime tasks, tool operations, permission gates, and recovery",
            parent=panel,
        )
        self.workbench_nav_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.workbench_nav_button.clicked.connect(lambda: self.open_task_workbench())
        workbench_nav_row.addWidget(self.workbench_nav_button, 1)

        self.workbench_attention_badge = JarvisBadge(
            "0",
            tone="neutral",
            accessible_name="Workbench active or attention count",
            parent=panel,
        )
        self.workbench_attention_badge.setVisible(False)
        workbench_nav_row.addWidget(self.workbench_attention_badge)
        layout.addLayout(workbench_nav_row)

        # Search input
        self.history_search = JarvisSearchInput(
            placeholder="Search history...",
            accessible_name="Search conversation and task history",
            accessible_description="Filter conversations and tasks by title, role, or status (Ctrl+Shift+F)",
            theme_manager=self.theme_manager,
            parent=panel,
        )
        layout.addWidget(self.history_search)

        # History section caption
        history_header = QHBoxLayout()
        history_header.setContentsMargins(2, 2, 2, 0)
        history_label = JarvisLabel("History", role="caption", parent=panel)
        history_header.addWidget(history_label, 1)
        self.history_count_label = JarvisLabel("0", role="caption", parent=panel)
        history_header.addWidget(self.history_count_label)
        layout.addLayout(history_header)

        # Virtualized history QListView
        self.history_view = HistoryListView(
            theme_manager=self.theme_manager,
            parent=panel,
        )
        self.history_search.textChanged.connect(self._on_history_search_changed)
        self.history_view.item_activated.connect(self._on_history_item_activated)
        layout.addWidget(self.history_view, 1)

        repolish(panel)
        return panel

    def _build_center_pane(self, parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setProperty("shellSurface", "conversation")
        panel.setMinimumWidth(MIN_CONVERSATION_WIDTH)
        panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        panel.setAccessibleName("Conversation workspace")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Central conversation container slot (Step 5A virtualized transcript + status)
        self.conversation_slot = QWidget(panel)
        self.conversation_slot.setAccessibleName("Conversation viewport")
        self._conversation_slot_layout = QVBoxLayout(self.conversation_slot)
        self._conversation_slot_layout.setContentsMargins(12, 8, 12, 8)
        self._conversation_slot_layout.setSpacing(6)

        self.conversation_workspace = ConversationWorkspace(
            self.context.adapter,
            theme_manager=self.theme_manager,
            parent=self.conversation_slot,
        )
        self.conversation_workspace.artifact_opened.connect(self._on_artifact_opened)
        self.conversation_workspace.citation_opened.connect(self._on_citation_opened)
        self.conversation_workspace.image_opened.connect(self._on_image_opened)
        self.conversation_workspace.diff_inspect_requested.connect(self._on_diff_inspect_requested)
        self.conversation_workspace.edit_resubmit_requested.connect(self.edit_and_resubmit_turn)
        self.conversation_workspace.regenerate_requested.connect(self.regenerate_turn)
        self.conversation_workspace.branch_switch_requested.connect(self.switch_conversation_branch)
        self.conversation_empty_state = self.conversation_workspace.empty_state
        self.transcript_view = self.conversation_workspace.transcript_view
        self.execution_status_bar = self.conversation_workspace.execution_status_bar
        self._conversation_slot_layout.addWidget(self.conversation_workspace, 1)

        layout.addWidget(self.conversation_slot, 1)

        # Persistent bottom command composer slot (replaceable in Prompt 5)
        self.composer_slot = QFrame(panel)
        self.composer_slot.setProperty("shellSurface", "composer")
        self.composer_slot.setAccessibleName("Command composer")
        self._composer_slot_layout = QVBoxLayout(self.composer_slot)
        self._composer_slot_layout.setContentsMargins(14, 10, 14, 12)
        self._composer_slot_layout.setSpacing(6)

        # Attachment chips row (visible when local files are attached)
        self.attachments_row_widget = QWidget(self.composer_slot)
        self._attachments_layout = QHBoxLayout(self.attachments_row_widget)
        self._attachments_layout.setContentsMargins(0, 0, 0, 0)
        self._attachments_layout.setSpacing(6)
        self._attachments_layout.addStretch(1)
        self.attachments_row_widget.setVisible(False)
        self._composer_slot_layout.addWidget(self.attachments_row_widget)

        # Interaction mode selector row (Auto / Quick / Deep) + clear active-mode indicator
        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.setSpacing(8)

        self.interaction_mode_frame = QFrame(self.composer_slot)
        self.interaction_mode_frame.setProperty("shellSurface", "segmented")
        self.interaction_mode_frame.setAccessibleName("Interaction mode selector")
        imode_layout = QHBoxLayout(self.interaction_mode_frame)
        imode_layout.setContentsMargins(2, 2, 2, 2)
        imode_layout.setSpacing(2)

        self._interaction_mode_group = QButtonGroup(self)
        self._interaction_mode_group.setExclusive(True)
        self._interaction_mode_buttons: dict[str, QPushButton] = {}
        mode_tooltips = {
            "auto": "Auto mode — adaptive routing selects Quick or Deep per turn",
            "quick": "Quick mode — override this turn for fast response",
            "deep": "Deep mode — override this turn for deeper reasoning",
        }
        for mode_key in INTERACTION_MODES:
            label = INTERACTION_MODE_LABELS[mode_key]
            btn = QPushButton(label, self.interaction_mode_frame)
            btn.setProperty("jarvisRole", "modeButton")
            btn.setCheckable(True)
            btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(mode_tooltips[mode_key])
            btn.setAccessibleName(f"{label} interaction mode")
            btn.setAccessibleDescription(mode_tooltips[mode_key])
            btn.clicked.connect(lambda _checked=False, m=mode_key: self.set_interaction_mode(m))
            self._interaction_mode_group.addButton(btn)
            self._interaction_mode_buttons[mode_key] = btn
            imode_layout.addWidget(btn)
        self._interaction_mode_buttons["auto"].setChecked(True)
        mode_row.addWidget(self.interaction_mode_frame, 0)

        self.active_mode_indicator = JarvisLabel(
            "Mode: Auto",
            role="caption",
            accessible_name="Active interaction mode",
            parent=self.composer_slot,
        )
        mode_row.addWidget(self.active_mode_indicator, 1)

        # Compact active-model selector (only the selector in the main UI; all tuning lives in Diagnostics & Tuning)
        self.active_model_selector = QComboBox(self.composer_slot)
        self.active_model_selector.setObjectName("active_model_selector")
        self.active_model_selector.setAccessibleName("Active model selector")
        self.active_model_selector.setAccessibleDescription(
            "Switch the active local model profile between turns"
        )
        self.active_model_selector.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.active_model_selector.setMinimumWidth(155)
        self.active_model_selector.setMaximumWidth(210)
        self.active_model_selector.activated.connect(self._on_model_selector_activated)
        mode_row.addWidget(self.active_model_selector, 0)

        self._composer_slot_layout.addLayout(mode_row)

        composer_row = QHBoxLayout()
        composer_row.setContentsMargins(0, 0, 0, 0)
        composer_row.setSpacing(8)

        # Unified quick-access action buttons (Voice, Screenshot, Attach File)
        quick_actions = QVBoxLayout()
        quick_actions.setContentsMargins(0, 0, 0, 0)
        quick_actions.setSpacing(4)

        quick_top = QHBoxLayout()
        quick_top.setContentsMargins(0, 0, 0, 0)
        quick_top.setSpacing(4)

        self.voice_button = IconButton(
            "mic",
            accessible_name="Voice input",
            accessible_description="Trigger voice input into the active turn",
            tooltip="Voice input",
            theme_manager=self.theme_manager,
            parent=self.composer_slot,
        )
        self.voice_button.clicked.connect(self.trigger_voice_input)
        quick_top.addWidget(self.voice_button)

        self.screenshot_button = IconButton(
            "camera",
            accessible_name="Capture screenshot",
            accessible_description="Capture a screenshot and review it through Turns",
            tooltip="Capture screenshot",
            theme_manager=self.theme_manager,
            parent=self.composer_slot,
        )
        self.screenshot_button.clicked.connect(self.trigger_screenshot_capture)
        quick_top.addWidget(self.screenshot_button)

        self.attach_file_button = IconButton(
            "paperclip",
            accessible_name="Attach file",
            accessible_description="Attach a local file to the next turn",
            tooltip="Attach file",
            theme_manager=self.theme_manager,
            parent=self.composer_slot,
        )
        self.attach_file_button.clicked.connect(self.open_attach_file_dialog)
        quick_top.addWidget(self.attach_file_button)
        quick_actions.addLayout(quick_top)
        quick_actions.addStretch(1)
        composer_row.addLayout(quick_actions)

        self.composer_input = JarvisTextEdit(
            role="prose",
            placeholder="Message Jarvis... (Ctrl+Enter to send)",
            accessible_name="Command composer input",
            accessible_description="Type a prompt and press Ctrl+Enter or click Send",
            theme_manager=self.theme_manager,
            parent=self.composer_slot,
        )
        self.composer_input.setFixedHeight(64)
        self.composer_input.installEventFilter(self)
        composer_row.addWidget(self.composer_input, 1)

        controls_col = QVBoxLayout()
        controls_col.setContentsMargins(0, 0, 0, 0)
        controls_col.setSpacing(6)

        self.send_button = JarvisButton(
            "Send",
            variant="primary",
            size="md",
            icon_name="send",
            theme_manager=self.theme_manager,
            accessible_name="Send message",
            accessible_description="Submit the current prompt to Jarvis",
            parent=self.composer_slot,
        )
        self.send_button.clicked.connect(self.submit_composer_prompt)
        controls_col.addWidget(self.send_button)

        self.cancel_button = JarvisButton(
            "Stop",
            variant="danger",
            size="sm",
            icon_name="stop",
            theme_manager=self.theme_manager,
            accessible_name="Stop active run",
            accessible_description="Cancel the active runtime turn (Escape)",
            parent=self.composer_slot,
        )
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self.cancel_active_turn)
        controls_col.addWidget(self.cancel_button)
        controls_col.addStretch(1)

        composer_row.addLayout(controls_col)
        self._composer_slot_layout.addLayout(composer_row)

        layout.addWidget(self.composer_slot, 0)
        repolish(panel)
        repolish(self.composer_slot)
        return panel

    def _build_shortcuts(self) -> None:
        self._shortcuts: list[QShortcut] = []

        def _bind(seq: str, slot: Callable[[], Any]) -> None:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

        _bind("Ctrl+1", lambda: self.set_layout_mode(LayoutMode.COMPACT_ASSISTANT))
        _bind("Ctrl+2", lambda: self.set_layout_mode(LayoutMode.STANDARD_CONVERSATION))
        _bind("Ctrl+3", lambda: self.set_layout_mode(LayoutMode.EXPANDED_WORKSPACE))
        _bind("Ctrl+B", self.toggle_sidebar)
        _bind("Ctrl+E", self.toggle_workspace_drawer)
        _bind("Ctrl+F", self.open_conversation_search)
        _bind("Ctrl+Shift+F", self.focus_history_search)
        _bind("Ctrl+K", self.open_command_palette)
        _bind("Ctrl+N", self.start_new_conversation)
        _bind("Ctrl+Q", self.request_exit)
        _bind("Escape", self._on_escape_shortcut)

    def _connect_adapter(self) -> None:
        adapter = self.context.adapter
        adapter.run_started.connect(self._on_adapter_run_started)
        adapter.phase_changed.connect(self._on_adapter_phase_changed)
        adapter.permission_requested.connect(self._on_adapter_permission_requested)
        adapter.run_completed.connect(self._on_adapter_run_finished)
        adapter.run_canceled.connect(self._on_adapter_run_finished)
        adapter.run_error.connect(self._on_adapter_run_finished)

    # ------------------------------------------------------------------
    # Public slot API for Prompts 5-9
    # ------------------------------------------------------------------
    def set_conversation_widget(self, widget: QWidget) -> None:
        """Replace the central conversation container content (for Prompt 5)."""
        while self._conversation_slot_layout.count():
            item = self._conversation_slot_layout.takeAt(0)
            old = item.widget()
            if old is not None:
                old.setParent(None)
        self._conversation_slot_layout.addWidget(widget, 1)

    def set_composer_widget(self, widget: QWidget) -> None:
        """Replace the persistent bottom command composer content (for Prompt 5)."""
        while self._composer_slot_layout.count():
            item = self._composer_slot_layout.takeAt(0)
            old = item.widget()
            if old is not None:
                old.setParent(None)
        self._composer_slot_layout.addWidget(widget)

    def set_workspace_panel(self, tab_key: str, widget: QWidget) -> None:
        """Replace a named secondary workspace drawer slot (for Prompts 5-9)."""
        self.workspace_drawer.set_panel(tab_key, widget)

    def show_workspace_tab(self, tab_key: str, *, animate: bool = True) -> None:
        self.workspace_drawer.set_active_tab(tab_key)
        self.set_workspace_visible(True, animate=animate)

    # ------------------------------------------------------------------
    # Layout modes & reduced-motion-aware panel collapse/expand
    # ------------------------------------------------------------------
    @property
    def layout_mode(self) -> LayoutMode:
        return self._layout_mode

    @property
    def is_sidebar_visible(self) -> bool:
        return self._sidebar_visible

    @property
    def is_workspace_visible(self) -> bool:
        return self._workspace_visible

    def set_layout_mode(self, mode: LayoutMode | str, *, animate: bool = True) -> None:
        target = LayoutMode.parse(mode)
        changed = target != self._layout_mode
        self._layout_mode = target
        self._mode_buttons[target].setChecked(True)

        if target == LayoutMode.COMPACT_ASSISTANT:
            self.set_sidebar_visible(False, animate=animate, sync_mode=False)
            self.set_workspace_visible(False, animate=animate, sync_mode=False)
        elif target == LayoutMode.STANDARD_CONVERSATION:
            self.set_sidebar_visible(True, animate=animate, sync_mode=False)
            self.set_workspace_visible(False, animate=animate, sync_mode=False)
        else:
            self.set_sidebar_visible(True, animate=animate, sync_mode=False)
            self.set_workspace_visible(True, animate=animate, sync_mode=False)

        if changed:
            self.layout_mode_changed.emit(target)

    def toggle_sidebar(self) -> None:
        self.set_sidebar_visible(not self._sidebar_visible)

    def toggle_workspace_drawer(self) -> None:
        self.set_workspace_visible(not self._workspace_visible)

    def set_sidebar_visible(
        self,
        visible: bool,
        *,
        animate: bool = True,
        sync_mode: bool = True,
    ) -> None:
        target = bool(visible)
        if self._sidebar_animation is not None:
            self._sidebar_animation.stop()
            self._sidebar_animation = None

        if not target and self._sidebar_visible and self.sidebar_panel.width() >= MIN_SIDEBAR_WIDTH:
            self._last_sidebar_width = self.sidebar_panel.width()

        self._sidebar_visible = target
        duration_ms = (
            0
            if (not animate or self.theme_manager.reduced_motion or not self.isVisible())
            else self.theme_manager.effective_duration_ms(self.theme_manager.tokens.motion.normal_ms)
        )

        if duration_ms <= 0:
            self.sidebar_panel.setMinimumWidth(MIN_SIDEBAR_WIDTH if target else 0)
            self.sidebar_panel.setMaximumWidth(_QWIDGETSIZE_MAX if target else 0)
            self.sidebar_panel.setVisible(target)
            self._apply_splitter_sizes()
        else:
            start_w = self.sidebar_panel.width() if self.sidebar_panel.isVisible() else 0
            end_w = max(MIN_SIDEBAR_WIDTH, self._last_sidebar_width) if target else 0
            if target:
                self.sidebar_panel.setMinimumWidth(0)
                self.sidebar_panel.setMaximumWidth(max(1, start_w))
                self.sidebar_panel.setVisible(True)
            anim = self.theme_manager.create_property_animation(
                self,
                b"sidebarAnimWidth",
                duration_ms=duration_ms,
                parent=self,
            )
            anim.setStartValue(start_w)
            anim.setEndValue(end_w)
            anim.finished.connect(lambda t=target: self._finish_sidebar_transition(t))
            self._sidebar_animation = anim
            anim.start()

        if sync_mode:
            self._sync_mode_from_panels()

    def _finish_sidebar_transition(self, target_visible: bool) -> None:
        self._sidebar_animation = None
        if target_visible:
            self.sidebar_panel.setMinimumWidth(MIN_SIDEBAR_WIDTH)
            self.sidebar_panel.setMaximumWidth(_QWIDGETSIZE_MAX)
            self.sidebar_panel.setVisible(True)
        else:
            self.sidebar_panel.setVisible(False)
            self.sidebar_panel.setMinimumWidth(MIN_SIDEBAR_WIDTH)
            self.sidebar_panel.setMaximumWidth(_QWIDGETSIZE_MAX)
        self._apply_splitter_sizes()

    def set_workspace_visible(
        self,
        visible: bool,
        *,
        animate: bool = True,
        sync_mode: bool = True,
    ) -> None:
        target = bool(visible)
        if self._workspace_animation is not None:
            self._workspace_animation.stop()
            self._workspace_animation = None

        if not target and self._workspace_visible and self.workspace_drawer.width() >= MIN_WORKSPACE_WIDTH:
            self._last_workspace_width = self.workspace_drawer.width()

        self._workspace_visible = target
        duration_ms = (
            0
            if (not animate or self.theme_manager.reduced_motion or not self.isVisible())
            else self.theme_manager.effective_duration_ms(self.theme_manager.tokens.motion.normal_ms)
        )

        if duration_ms <= 0:
            self.workspace_drawer.setMinimumWidth(MIN_WORKSPACE_WIDTH if target else 0)
            self.workspace_drawer.setMaximumWidth(_QWIDGETSIZE_MAX if target else 0)
            self.workspace_drawer.setVisible(target)
            self._apply_splitter_sizes()
        else:
            start_w = self.workspace_drawer.width() if self.workspace_drawer.isVisible() else 0
            end_w = max(MIN_WORKSPACE_WIDTH, self._last_workspace_width) if target else 0
            if target:
                self.workspace_drawer.setMinimumWidth(0)
                self.workspace_drawer.setMaximumWidth(max(1, start_w))
                self.workspace_drawer.setVisible(True)
            anim = self.theme_manager.create_property_animation(
                self,
                b"workspaceAnimWidth",
                duration_ms=duration_ms,
                parent=self,
            )
            anim.setStartValue(start_w)
            anim.setEndValue(end_w)
            anim.finished.connect(lambda t=target: self._finish_workspace_transition(t))
            self._workspace_animation = anim
            anim.start()

        if sync_mode:
            self._sync_mode_from_panels()

    def _finish_workspace_transition(self, target_visible: bool) -> None:
        self._workspace_animation = None
        if target_visible:
            self.workspace_drawer.setMinimumWidth(MIN_WORKSPACE_WIDTH)
            self.workspace_drawer.setMaximumWidth(_QWIDGETSIZE_MAX)
            self.workspace_drawer.setVisible(True)
        else:
            self.workspace_drawer.setVisible(False)
            self.workspace_drawer.setMinimumWidth(MIN_WORKSPACE_WIDTH)
            self.workspace_drawer.setMaximumWidth(_QWIDGETSIZE_MAX)
        self._apply_splitter_sizes()

    def _sync_mode_from_panels(self) -> None:
        if not self._sidebar_visible and not self._workspace_visible:
            inferred = LayoutMode.COMPACT_ASSISTANT
        elif self._workspace_visible:
            inferred = LayoutMode.EXPANDED_WORKSPACE
        else:
            inferred = LayoutMode.STANDARD_CONVERSATION
        if inferred != self._layout_mode:
            self._layout_mode = inferred
            self._mode_buttons[inferred].setChecked(True)
            self.layout_mode_changed.emit(inferred)

    def _apply_splitter_sizes(self) -> None:
        total = max(self.main_splitter.width(), self.width(), 900)
        s_w = max(MIN_SIDEBAR_WIDTH, self._last_sidebar_width) if self._sidebar_visible else 0
        w_w = max(MIN_WORKSPACE_WIDTH, self._last_workspace_width) if self._workspace_visible else 0
        c_w = max(MIN_CONVERSATION_WIDTH, total - s_w - w_w)
        self.main_splitter.setSizes([s_w, c_w, w_w])

    def _sync_splitter_for_widths(
        self,
        *,
        sidebar_w: int | None = None,
        workspace_w: int | None = None,
    ) -> None:
        total = max(self.main_splitter.width(), self.width(), 900)
        s_w = sidebar_w if sidebar_w is not None else (self._last_sidebar_width if self._sidebar_visible else 0)
        w_w = workspace_w if workspace_w is not None else (self._last_workspace_width if self._workspace_visible else 0)
        c_w = max(MIN_CONVERSATION_WIDTH, total - s_w - w_w)
        self.main_splitter.setSizes([s_w, c_w, w_w])

    @Slot(int, int)
    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        sizes = self.main_splitter.sizes()
        if len(sizes) == 3:
            if self._sidebar_visible and sizes[0] >= MIN_SIDEBAR_WIDTH:
                self._last_sidebar_width = sizes[0]
            if self._workspace_visible and sizes[2] >= MIN_WORKSPACE_WIDTH:
                self._last_workspace_width = sizes[2]

    @property
    def is_panel_animating(self) -> bool:
        for anim in (self._sidebar_animation, self._workspace_animation):
            if anim is not None and anim.state() == QAbstractAnimation.State.Running:
                return True
        return False

    # ------------------------------------------------------------------
    # Project, history, and conversation coordination
    # ------------------------------------------------------------------
    def _load_projects(self) -> None:
        projects = self.context.state.list_projects()
        current = self.context.state.project
        if current not in projects:
            projects.append(current)
        self.project_selector.blockSignals(True)
        self.project_selector.clear()
        self.project_selector.addItems(projects)
        self.project_selector.setCurrentText(current)
        self.project_selector.blockSignals(False)

    @Slot(str)
    def _on_project_selected(self, project_name: str) -> None:
        if not project_name or project_name == self.context.state.project:
            return
        self.save_shell_state()
        new_state = self.context.switch_project(project_name)
        self._state_store.set_state(new_state)
        self._active_task_id = None
        self.refresh_history()
        self.task_workbench.reset_for_project_switch()
        self.artifact_workbench.reset_for_project_switch()
        self.knowledge_workspace.reset_for_project_switch()
        self._render_empty_conversation()
        self.project_changed.emit(project_name)

    def refresh_history(self) -> int:
        count = self.history_view.source_model.load_from_state(self.context.state)
        self._update_history_count()
        if self._active_task_id is not None:
            self.history_view.select_task_id(self._active_task_id)
        if hasattr(self, "knowledge_workspace"):
            self.knowledge_workspace.refresh_conversation_history()
        return count

    @Slot(str)
    def _on_history_search_changed(self, query: str) -> None:
        self.history_view.set_filter_query(query)
        self._update_history_count()

    def _update_history_count(self) -> None:
        shown = self.history_view.proxy_model.rowCount()
        total = self.history_view.source_model.rowCount()
        self.history_count_label.setText(f"{shown}" if shown == total else f"{shown}/{total}")

    @Slot(object)
    def _on_history_item_activated(self, item: HistoryItem) -> None:
        self.open_conversation(item.task_id)

    @property
    def active_task_id(self) -> int | None:
        return self._active_task_id

    def open_conversation(self, task_id: int) -> None:
        try:
            task = self.context.state.status(task_id)
            turns = self.context.state.history(task_id)
        except JarvisError:
            return

        self._active_task_id = task_id
        self.history_view.select_task_id(task_id)
        self.conversation_title_label.setText(task["goal"])
        role_label = ROLE_LABELS.get(task["role"], task["role"])
        status_label = STATUS_LABELS.get(task["status"], task["status"])
        self.conversation_meta_badge.setText(f"{role_label} · {status_label}")
        self.conversation_meta_badge.set_tone(
            "success" if task["status"] == "completed" else "accent" if task["status"] == "active" else "neutral"
        )

        self.conversation_workspace.load_turns(turns)
        if hasattr(self, "knowledge_workspace"):
            self.knowledge_workspace.set_active_task(task_id)
        if self._voice_window is not None:
            self._voice_window.set_active_task(task_id)

        self.conversation_selected.emit(self.history_view.selected_item())

    def start_new_conversation(self) -> None:
        self._active_task_id = None
        self.history_view.clearSelection()
        self._render_empty_conversation()
        if self._voice_window is not None:
            self._voice_window.set_active_task(None)
        self.composer_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.conversation_selected.emit(None)

    def _render_empty_conversation(self) -> None:
        self.conversation_title_label.setText("New conversation")
        self.conversation_meta_badge.setText("General")
        self.conversation_meta_badge.set_tone("neutral")
        self.conversation_workspace.clear()

    def focus_history_search(self) -> None:
        if not self._sidebar_visible:
            self.set_sidebar_visible(True)
        self.history_search.line_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.history_search.line_edit.selectAll()

    def open_conversation_search(self) -> None:
        self.conversation_workspace.open_search()

    def _resolve_draft_root(self) -> Path | None:
        flow = self.context.get_tool_flow()
        if flow is not None:
            return getattr(flow, "draft_root", None)
        return None

    # ------------------------------------------------------------------
    # Rich turn element -> secondary workspace & branch controls (Step 5B)
    # ------------------------------------------------------------------
    @Slot(str, object)
    def _on_artifact_opened(self, turn_uid: str, artifact: Any) -> None:
        self.workspace_drawer.show_artifact(
            artifact,
            turn_id=turn_uid or self._active_turn_id or "",
            tool_source="conversation",
            task_id=self._active_task_id,
            project=self.context.state.project,
        )
        self.set_workspace_visible(True)

    @Slot(str, object)
    def _on_citation_opened(self, _uid: str, citation: Any) -> None:
        self.workspace_drawer.show_source(citation)
        self.set_workspace_visible(True)

    @Slot(str, object)
    def _on_image_opened(self, turn_uid: str, attachment: Any) -> None:
        self.workspace_drawer.show_image(
            attachment,
            turn_id=turn_uid or self._active_turn_id or "",
            tool_source="screen_review",
            task_id=self._active_task_id,
            project=self.context.state.project,
        )
        self.set_workspace_visible(True)

    @Slot(str, object)
    def _on_diff_inspect_requested(self, _uid: str, payload: Any) -> None:
        self.workspace_drawer.show_diff(payload)
        self.set_workspace_visible(True)

    @Slot(object)
    def _on_workbench_artifact_opened(self, artifact: ArtifactCard) -> None:
        self.workspace_drawer.show_artifact(
            artifact,
            turn_id=self._active_turn_id or "",
            tool_source="task_workbench",
            task_id=self._active_task_id,
            project=self.context.state.project,
        )
        self.set_workspace_visible(True)

    @Slot(int, int)
    def _on_workbench_attention_changed(self, active_count: int, attention_count: int) -> None:
        if attention_count > 0:
            self.workbench_attention_badge.setText(str(attention_count))
            self.workbench_attention_badge.set_tone("warning")
            self.workbench_attention_badge.setVisible(True)
        elif active_count > 0:
            self.workbench_attention_badge.setText(str(active_count))
            self.workbench_attention_badge.set_tone("accent")
            self.workbench_attention_badge.setVisible(True)
        else:
            self.workbench_attention_badge.setVisible(False)

    def open_task_workbench(self, *, task_id: int | None = None, animate: bool = True) -> None:
        """Open the Task & Agent Workbench in the secondary workspace drawer."""
        self.task_workbench.refresh()
        if task_id is not None:
            for snap in self.task_workbench.snapshots:
                if snap.task_id == task_id:
                    self.task_workbench.select_run(snap.run_id)
                    break
        self.show_workspace_tab("tasks", animate=animate)

    @Slot(object)
    def _on_adapter_permission_requested(self, _event: Any) -> None:
        self._update_tray_status("attention", "Approval needed")
        self.show_workspace_tab("tasks", animate=False)

    @Slot(object, object, str)
    def edit_and_resubmit_turn(
        self,
        turn_db_id: int | None,
        parent_turn_id: int | None,
        new_prompt: str,
    ) -> None:
        """Edit-and-resubmit a prior prompt through Turns/DesktopTurn, creating a sibling branch."""
        text = new_prompt.strip()
        if not text or self._active_task_id is None or self.context.turns is None:
            return
        if self._active_turn_id is not None:
            return
        resolved_parent: Any = parent_turn_id
        if turn_db_id is not None and resolved_parent is _UNSET:
            try:
                resolved_parent = self.context.state.turn_lineage(self._active_task_id, turn_db_id)["parent_turn_id"]
            except JarvisError:
                return
        self._pending_branch_reload = True
        turn_id = uuid4().hex
        self._active_turn_id = turn_id
        self.conversation_workspace.begin_user_turn(text, turn_id)
        handle = self.context.adapter.submit_turn(
            self.context.turns,
            self._active_task_id,
            text,
            mode=self._interaction_mode,
            turn_id=turn_id,
            parent_turn_id=resolved_parent,
        )
        self._active_turn_id = handle.turn_id

    @Slot(object, object, str)
    def regenerate_turn(
        self,
        turn_db_id: int | None,
        parent_turn_id: int | None,
        original_prompt: str,
    ) -> None:
        """Regenerate an assistant answer through Turns/DesktopTurn as a sibling branch."""
        if self._active_task_id is None or self.context.turns is None:
            return
        if self._active_turn_id is not None:
            return
        prompt = original_prompt.strip()
        resolved_parent: Any = parent_turn_id
        if turn_db_id is not None:
            try:
                lineage = self.context.state.turn_lineage(self._active_task_id, turn_db_id)
                resolved_parent = lineage["parent_turn_id"]
                if not prompt:
                    prompt = str(lineage["user_text"]).strip()
            except JarvisError:
                return
        if not prompt:
            return
        self._pending_branch_reload = True
        turn_id = uuid4().hex
        self._active_turn_id = turn_id
        self.conversation_workspace.begin_user_turn(prompt, turn_id)
        handle = self.context.adapter.submit_turn(
            self.context.turns,
            self._active_task_id,
            prompt,
            mode=self._interaction_mode,
            turn_id=turn_id,
            parent_turn_id=resolved_parent,
        )
        self._active_turn_id = handle.turn_id

    @Slot(int)
    def switch_conversation_branch(self, target_turn_db_id: int) -> None:
        """Switch active sibling branch via Turns.select_branch() without losing sibling history."""
        if self._active_task_id is None or self._active_turn_id is not None:
            return
        try:
            if self.context.turns is not None:
                turns = self.context.turns.select_branch(self._active_task_id, target_turn_db_id)
            else:
                turns = self.context.state.select_branch(self._active_task_id, target_turn_db_id)
        except JarvisError:
            return
        self.conversation_workspace.load_turns(turns)

    # ------------------------------------------------------------------
    # Phase 6: Universal Command Palette, Global Hotkey & Fast Reopen
    # ------------------------------------------------------------------
    def _build_command_palette(self) -> None:
        self.palette_registry = PaletteRegistry(
            config_provider=lambda: self.context.config,
            state_provider=lambda: self.context.state,
            active_task_id_provider=lambda: self._active_task_id,
            tool_flow_provider=self.context.get_tool_flow,
            app_interaction_cls_provider=lambda: self.context.app_interaction_cls,
            shell_actions_provider=self._build_shell_palette_actions,
            model_registry_provider=lambda: self.context.model_registry,
        )
        self.command_palette = CommandPalette(
            self.palette_registry,
            theme_manager=self.theme_manager,
            parent=self,
        )
        self.command_palette.item_activated.connect(self._execute_palette_item)

    def _build_shell_palette_actions(self) -> list[PaletteItem]:
        hotkey_label = self.hotkey_manager.active_spec if hasattr(self, "hotkey_manager") and self.hotkey_manager.is_registered else "Not active"
        return [
            PaletteItem(
                key="shell:new_conversation",
                title="New Conversation",
                subtitle="Start a fresh conversation in the current project",
                category="Command",
                icon_name="plus",
                action_kind="shell_action",
                shortcut="Ctrl+N",
                keywords=("new", "chat", "conversation", "start", "clear"),
                payload=self.start_new_conversation,
                priority=24,
            ),
            PaletteItem(
                key="shell:task_workbench",
                title="Open Task & Agent Workbench",
                subtitle="Inspect live runtime tasks, tool proposals, approval gates, and recovery",
                category="Task",
                icon_name="tasks",
                action_kind="shell_action",
                keywords=("workbench", "agent", "tasks", "runs", "approval", "recovery", "tools"),
                payload=self.open_task_workbench,
                priority=22,
            ),
            PaletteItem(
                key="shell:settings",
                title="Open Settings",
                subtitle=f"View model, theme ({self.theme_manager.mode.value}), and global hotkey ({hotkey_label})",
                category="Settings",
                icon_name="settings",
                action_kind="shell_action",
                keywords=("settings", "preferences", "hotkey", "shortcut", "config", "model", "audio"),
                payload=self.open_settings_panel,
                priority=20,
            ),
            PaletteItem(
                key="shell:voice",
                title="Voice Input",
                subtitle="Trigger voice capture and route transcription through DesktopTurn",
                category="Command",
                icon_name="mic",
                action_kind="shell_action",
                keywords=("voice", "microphone", "speak", "dictate", "talk"),
                payload=self.trigger_voice_input,
                priority=18,
            ),
            PaletteItem(
                key="shell:screenshot",
                title="Capture Screenshot",
                subtitle="Capture screen target and review through Turns",
                category="Command",
                icon_name="camera",
                action_kind="shell_action",
                keywords=("screenshot", "screen", "capture", "vision", "ocr"),
                payload=self.trigger_screenshot_capture,
                priority=18,
            ),
            PaletteItem(
                key="shell:attach_file",
                title="Attach File",
                subtitle="Attach a local document or image to the next turn",
                category="Command",
                icon_name="paperclip",
                action_kind="shell_action",
                keywords=("attach", "file", "upload", "document", "image"),
                payload=self.open_attach_file_dialog,
                priority=17,
            ),
            PaletteItem(
                key="shell:toggle_sidebar",
                title="Toggle Navigation Sidebar",
                subtitle="Show or hide the project and conversation history sidebar",
                category="Command",
                icon_name="sidebar",
                action_kind="shell_action",
                shortcut="Ctrl+B",
                keywords=("sidebar", "navigation", "history", "toggle"),
                payload=self.toggle_sidebar,
                priority=12,
            ),
            PaletteItem(
                key="shell:toggle_workspace",
                title="Toggle Workspace Drawer",
                subtitle="Show or hide the secondary workspace drawer",
                category="Command",
                icon_name="panel_right",
                action_kind="shell_action",
                shortcut="Ctrl+E",
                keywords=("workspace", "drawer", "panel", "toggle"),
                payload=self.toggle_workspace_drawer,
                priority=12,
            ),
            PaletteItem(
                key="shell:search_conversation",
                title="Search Active Conversation",
                subtitle="Find text inside the open conversation transcript",
                category="Command",
                icon_name="search",
                action_kind="shell_action",
                shortcut="Ctrl+F",
                keywords=("search", "find", "transcript", "conversation"),
                payload=self.open_conversation_search,
                priority=12,
            ),
            PaletteItem(
                key="shell:focus_history",
                title="Filter Sidebar History",
                subtitle="Focus the conversation history filter input",
                category="Command",
                icon_name="filter",
                action_kind="shell_action",
                shortcut="Ctrl+Shift+F",
                keywords=("filter", "history", "sidebar", "search"),
                payload=self.focus_history_search,
                priority=10,
            ),
            PaletteItem(
                key="shell:open_voice_assistant",
                title="Open Voice Assistant",
                subtitle="Launch the compact voice-first assistant sharing this conversation",
                category="Command",
                icon_name="mic",
                action_kind="shell_action",
                shortcut="",
                keywords=("voice", "mic", "microphone", "speak", "talk", "assistant"),
                payload=self.open_voice_assistant,
                priority=14,
            ),
            PaletteItem(
                key="shell:hide_window",
                title="Hide Jarvis Window",
                subtitle="Keep Jarvis warm in the background for instant reopen",
                category="Command",
                icon_name="close",
                action_kind="shell_action",
                keywords=("hide", "minimize", "background", "tray", "dismiss"),
                payload=self.hide_to_background,
                priority=8,
            ),
        ]

    def _build_global_hotkey(
        self,
        *,
        enable: bool,
        spec: str | None,
        api: Win32HotkeyApi | None,
    ) -> None:
        self.hotkey_manager = Win32GlobalHotkeyManager(
            api=api,
            auto_connect_quit=self._owns_adapter,
            parent=self,
        )
        self.hotkey_manager.hotkey_triggered.connect(self._on_global_hotkey_triggered)
        self.hotkey_manager.conflict_detected.connect(self._on_hotkey_conflict)
        if enable:
            configured = spec
            if not configured:
                try:
                    meta = self.context.state.project_metadata().get("metadata", {})
                    configured = str(meta.get("global_hotkey") or DEFAULT_GLOBAL_HOTKEY)
                except JarvisError:
                    configured = DEFAULT_GLOBAL_HOTKEY
            self.configure_global_hotkey(configured)

    def configure_global_hotkey(self, spec: str) -> HotkeyRegistrationResult:
        """Register or reconfigure the global Windows hotkey and persist on success."""
        result = self.hotkey_manager.reconfigure(spec) if self.hotkey_manager.is_registered else self.hotkey_manager.register(spec)
        self._last_hotkey_result = result
        if result.ok:
            self.hotkey_banner.setVisible(False)
            if self.system_tray is not None:
                self.system_tray.set_hotkey_hint(result.spec)
            try:
                self.context.state.update_project_metadata({"global_hotkey": result.spec})
            except JarvisError:
                pass
        else:
            self.hotkey_banner.set_message(
                "Global hotkey conflict" if result.conflict else "Global hotkey unavailable",
                result.message,
                tone="warning" if result.conflict else "danger",
            )
            self.hotkey_banner.setVisible(True)
        return result

    @Slot(str)
    def _on_global_hotkey_triggered(self, _spec: str) -> None:
        self.summon_compact_assistant()

    @Slot(str, str)
    def _on_hotkey_conflict(self, spec: str, detail: str) -> None:
        self.hotkey_banner.set_message(f"Hotkey conflict ({spec})", detail, tone="warning")
        self.hotkey_banner.setVisible(True)
        self.hotkey_conflict.emit(spec, detail)

    def open_command_palette(self, initial_query: str = "") -> None:
        """Open the frameless modal command palette (Ctrl+K)."""
        self.command_palette.open_palette(initial_query)

    def hide_to_background(self) -> None:
        """Hide the warm window without tearing down widgets or runtime state."""
        if self.command_palette.isVisible():
            self.command_palette.hide()
        self.hide()
        if self.system_tray is not None:
            self.system_tray.set_window_visible(False)

    def reopen_window(self, *, compact: bool = False) -> None:
        """Fast warm reopen via showNormal() + raise_() + activateWindow()."""
        if compact and self._layout_mode != LayoutMode.COMPACT_ASSISTANT:
            self.set_layout_mode(LayoutMode.COMPACT_ASSISTANT, animate=False)
        self.showNormal()
        self.raise_()
        self.activateWindow()
        self.composer_input.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        if self.system_tray is not None:
            self.system_tray.set_window_visible(True)

    def toggle_window_visibility(self) -> None:
        """Toggle between visible foreground window and hidden background/tray state."""
        if self.isVisible() and not self.isMinimized():
            self.hide_to_background()
        else:
            self.reopen_window(compact=False)

    def summon_compact_assistant(self) -> None:
        """Summon Jarvis in Compact Assistant mode (used by global Win32 hotkey)."""
        self.reopen_window(compact=True)
        self.summoned_compact.emit()

    def switch_project(self, project_name: str) -> None:
        """Programmatically switch to another project and keep selector synchronized."""
        if not project_name or project_name == self.context.state.project:
            return
        idx = self.project_selector.findText(project_name)
        if idx < 0:
            self.project_selector.addItem(project_name)
        self.project_selector.setCurrentText(project_name)

    def sync_active_model_selector(self) -> None:
        """Synchronize the compact composer model selector with ModelRegistry/ModelSwitcher state."""
        registry = self.context.model_registry
        switcher = self.context.model_switcher
        if not hasattr(self, "active_model_selector"):
            return
        if registry is None:
            self.active_model_selector.setVisible(False)
            return
        self.active_model_selector.setVisible(True)
        profiles = registry.list_profiles()
        active_id = registry.active_model_id
        pending_id = switcher.pending_model_id if switcher is not None else None

        self.active_model_selector.blockSignals(True)
        try:
            self.active_model_selector.clear()
            selected_idx = 0
            for idx, profile in enumerate(profiles):
                self.active_model_selector.addItem(profile.name, profile.id)
                if profile.id == active_id:
                    selected_idx = idx
            if self.active_model_selector.count() > 0:
                self.active_model_selector.setCurrentIndex(selected_idx)
        finally:
            self.active_model_selector.blockSignals(False)

        active = registry.active_profile
        caps = active.effective_capabilities()
        if pending_id:
            pending_prof = registry.get(pending_id)
            pending_name = pending_prof.name if pending_prof else pending_id
            self.active_model_selector.setToolTip(
                f"Active model: {active.name} · Queued after current turn: {pending_name}"
            )
        else:
            self.active_model_selector.setToolTip(f"Active model: {active.name}")

        if hasattr(self, "screenshot_button"):
            if caps.vision:
                self.screenshot_button.setToolTip("Capture screenshot")
            else:
                self.screenshot_button.setToolTip(
                    f"Capture screenshot (OCR-only: {active.name} is text-only)"
                )

    @Slot(int)
    def _on_model_selector_activated(self, index: int) -> None:
        model_id = self.active_model_selector.itemData(index)
        if model_id:
            self.switch_active_model(str(model_id), reason="composer_selector")

    def switch_active_model(
        self,
        model_id: str,
        *,
        force_reload: bool = False,
        reason: str = "user_switch",
    ) -> SwitchDecision | None:
        """Safely switch active model while preserving the current conversation thread."""
        switcher = self.context.model_switcher
        if switcher is None:
            return None
        decision = switcher.request_switch(model_id, force_reload=force_reload, reason=reason)
        self.sync_active_model_selector()
        if hasattr(self, "diagnostics_view") and hasattr(self.diagnostics_view, "sync_from_model_registry"):
            self.diagnostics_view.sync_from_model_registry()
        self.model_switched.emit(decision)
        return decision

    def open_settings_panel(self) -> None:
        """Open the dedicated Diagnostics & Tuning view in the secondary workspace."""
        self.workspace_drawer.set_active_tab("diagnostics")
        self.set_workspace_visible(True)
        self.diagnostics_view.sync_from_governor()
        self.diagnostics_view.refresh_recent_events()

    @Slot(object)
    def _execute_palette_item(self, item: PaletteItem) -> None:
        kind = item.action_kind
        payload = item.payload
        if kind == "open_conversation" and isinstance(payload, int):
            self.open_conversation(payload)
            return
        if kind == "inspect_task" and isinstance(payload, int):
            self.open_task_workbench(task_id=payload)
            return
        if kind == "open_artifact" and isinstance(payload, dict):
            art_path = str(payload.get("path") or "")
            card = ArtifactCard(
                artifact_id=f"artifact:{payload.get('task_id')}:{art_path}",
                title=str(payload.get("title") or "Artifact"),
                kind="artifact",
                path=art_path,
                summary=f"From {payload.get('goal') or 'task'}",
                tab_key="artifacts",
            )
            self.workspace_drawer.show_artifact(card)
            self.set_workspace_visible(True)
            return
        if kind == "open_knowledge_hit" and isinstance(payload, dict):
            self.workspace_drawer.show_knowledge_passage(payload)
            self.set_workspace_visible(True)
            return
        if kind == "switch_project" and isinstance(payload, str):
            self.switch_project(payload)
            return
        if kind == "switch_model" and isinstance(payload, str):
            self.switch_active_model(payload, reason="command_palette")
            return
        if kind == "layout_mode" and isinstance(payload, LayoutMode):
            self.set_layout_mode(payload)
            return
        if kind == "workspace_tab" and isinstance(payload, str):
            self.show_workspace_tab(payload)
            return
        if kind == "theme_mode":
            self.theme_manager.set_mode(payload)
            return
        if kind == "invoke_tool" and isinstance(payload, dict):
            self.invoke_registered_tool(str(payload.get("name") or ""))
            return
        if kind == "invoke_workspace_tool" and isinstance(payload, dict):
            tool_name = str(payload.get("name") or "")
            self.invoke_registered_tool(tool_name)
            return
        if kind == "invoke_app_interaction":
            self.invoke_app_interaction_command()
            return
        if kind == "shell_action" and callable(payload):
            payload()
            return

    # ------------------------------------------------------------------
    # Unified Input Pipeline (Text, Voice, Screenshot, Files, Tools)
    # ------------------------------------------------------------------
    def _ensure_active_task(self, title_source: str) -> int:
        if self._active_task_id is None:
            goal = title_source.splitlines()[0][:80].strip() or "Conversation"
            self._active_task_id = self.context.state.create("admin", goal)
            self.refresh_history()
            self.history_view.select_task_id(self._active_task_id)
            self.conversation_title_label.setText(goal)
            self.conversation_meta_badge.setText("General · Active")
            self.conversation_meta_badge.set_tone("accent")
        return self._active_task_id

    def attach_file(self, path: Path | str) -> bool:
        """Attach a local file to the next unified DesktopTurn submission."""
        resolved = Path(path)
        if resolved in self._attached_files:
            return False
        self._attached_files.append(resolved)
        self._rebuild_attachment_chips()
        return True

    def remove_attachment(self, path: Path | str) -> bool:
        target = Path(path)
        if target not in self._attached_files:
            return False
        self._attached_files.remove(target)
        self._rebuild_attachment_chips()
        return True

    def clear_attachments(self) -> None:
        self._attached_files.clear()
        self._rebuild_attachment_chips()

    @property
    def attached_files(self) -> tuple[Path, ...]:
        return tuple(self._attached_files)

    def _rebuild_attachment_chips(self) -> None:
        while self._attachments_layout.count() > 1:
            item = self._attachments_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        for file_path in self._attached_files:
            chip = QFrame(self.attachments_row_widget)
            chip.setProperty("jarvisRole", "attachmentChip")
            chip_layout = QHBoxLayout(chip)
            chip_layout.setContentsMargins(6, 2, 4, 2)
            chip_layout.setSpacing(4)
            lbl = JarvisLabel(file_path.name, role="caption", parent=chip)
            chip_layout.addWidget(lbl)
            rm = IconButton(
                "close",
                accessible_name=f"Remove {file_path.name}",
                tooltip=f"Remove {file_path.name}",
                theme_manager=self.theme_manager,
                parent=chip,
            )
            rm.clicked.connect(lambda _checked=False, p=file_path: self.remove_attachment(p))
            chip_layout.addWidget(rm)
            self._attachments_layout.insertWidget(self._attachments_layout.count() - 1, chip)
        self.attachments_row_widget.setVisible(bool(self._attached_files))

    def open_attach_file_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileNames(
            self,
            "Attach files to Jarvis turn",
            str(Path.home()),
            "Supported files (*.md *.txt *.pdf *.docx *.png *.jpg *.jpeg *.py *.json);;All files (*.*)",
        )
        for path in selected:
            self.attach_file(path)

    def open_voice_assistant(self, *, show: bool = True) -> VoiceAssistantWindow:
        """Open or focus the compact Voice-First Assistant window sharing this ShellContext."""
        self.context.ensure_voice()
        if self._voice_window is None:
            self._voice_window = VoiceAssistantWindow(
                self.context,
                self.theme_manager,
                active_task_id=self._active_task_id,
                owns_adapter=False,
            )
            self._voice_window.handoff_to_main_requested.connect(self._on_voice_handoff_to_main)
        else:
            if self._active_task_id is not None:
                self._voice_window.set_active_task(self._active_task_id)
        if show:
            self._voice_window.showNormal()
            self._voice_window.raise_()
            self._voice_window.activateWindow()
        return self._voice_window

    @Slot(object)
    def _on_voice_handoff_to_main(self, task_id: Any) -> None:
        """Seamlessly continue the active voice thread inside the main text conversation."""
        self.reopen_window(compact=False)
        self.refresh_history()
        if isinstance(task_id, int):
            self.open_conversation(task_id)
        self.composer_input.setFocus(Qt.FocusReason.ActiveWindowFocusReason)

    @Slot(object)
    def _on_voice_turn_completed(self, event: Any) -> None:
        """Keep the main conversation transcript synchronized when a voice turn completes."""
        task_id = getattr(event, "task_id", None)
        if task_id is None:
            return
        self.refresh_history()
        if self._active_task_id is None or self._active_task_id == task_id:
            self.open_conversation(int(task_id))

    def trigger_voice_input(self) -> Any:
        """Trigger voice capture (custom handler if provided, else compact Voice Assistant window)."""
        self.voice_trigger_requested.emit()
        if self._voice_handler is not None:
            transcript = self._voice_handler()
            if transcript and transcript.strip():
                return self.submit_voice_transcript(transcript)
            return None
        return self.open_voice_assistant()

    def submit_voice_transcript(self, transcript: str) -> Any:
        """Route a voice transcript through the unified DesktopTurn / Turns pipeline."""
        return self.submit_unified_turn(transcript, source="voice")

    def trigger_screenshot_capture(self) -> Any:
        """Trigger screenshot capture and route through the unified Turns screen-review pipeline."""
        self.screenshot_capture_requested.emit()
        capture = self._screenshot_handler() if self._screenshot_handler is not None else Capture()
        if capture is None:
            return None
        question = self.composer_input.toPlainText().strip() or "Review this screenshot."
        return self.submit_screenshot_capture(capture, question=question)

    def submit_screenshot_capture(self, capture: Any, *, question: str = "Review this screenshot.") -> Any:
        """Route a screenshot capture through the unified Turns / DesktopTurn pipeline."""
        return self.submit_unified_turn(question, source="screenshot", screenshot_capture=capture)

    def invoke_registered_tool(
        self,
        tool_name: str,
        *,
        raw_args: str | None = None,
        prompt: str | None = None,
    ) -> Any:
        """Invoke a registered tool sourced from ToolFlow / TOOLS through the unified pipeline."""
        if tool_name not in TOOLS:
            return None
        spec = TOOLS[tool_name]
        tool_flow = self.context.get_tool_flow()
        task_id = self._ensure_active_task(f"Tool: {tool_name.replace('_', ' ')}")
        role = "admin"
        try:
            role = str(self.context.state.status(task_id).get("role") or "admin")
        except JarvisError:
            pass

        if not spec.managed and tool_flow is not None:
            if tool_name not in tool_flow.enabled or tool_name not in tool_flow.allowed(role):
                self.hotkey_banner.set_message(
                    "Tool unavailable",
                    f"Tool '{tool_name.replace('_', ' ')}' is not enabled or permitted for role '{role}'.",
                    tone="warning",
                )
                self.hotkey_banner.setVisible(True)
                return None

        # Explicit direct tool execution when JSON arguments are provided (or zero-arg tools like clipboard_read).
        fields = tuple(spec.schema.model_fields.keys())
        if not spec.managed and tool_flow is not None and (raw_args is not None or not fields):
            args_json = raw_args if raw_args is not None else "{}"
            return self.submit_unified_turn(
                prompt or f"Run {tool_name.replace('_', ' ')}",
                source="tool",
                tool_request=(tool_name, args_json),
            )

        # Workspace or model-assisted tools route cleanly through Turns / DesktopTurn or composer.
        user_text = (prompt if prompt is not None else self.composer_input.toPlainText()).strip()
        if user_text:
            return self.submit_unified_turn(user_text, source="tool", tool_mode="envelope")
        self.composer_input.setPlainText(f"Use {tool_name.replace('_', ' ')}: ")
        self.composer_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
        return None

    def invoke_app_interaction_command(self, text: str | None = None) -> Any:
        """Route an AppInteraction workflow command through QtRuntimeAdapter."""
        target_text = (text if text is not None else self.composer_input.toPlainText()).strip()
        if not target_text:
            self.composer_input.setPlainText("Set Display name to ")
            self.composer_input.setFocus(Qt.FocusReason.ShortcutFocusReason)
            return None
        interaction = getattr(self.context, "app_interaction", None)
        if interaction is not None:
            turn_id = uuid4().hex
            self._active_turn_id = turn_id
            self.conversation_workspace.begin_user_turn(f"App automation: {target_text}", turn_id)
            handle = self.context.adapter.submit_app_interaction_flow(interaction, target_text, turn_id=turn_id)
            self._active_turn_id = handle.turn_id
            self.unified_input_dispatched.emit("app_interaction", handle)
            return handle
        return self.submit_unified_turn(target_text, source="app_interaction")

    @property
    def interaction_mode(self) -> str:
        return self._interaction_mode

    def set_interaction_mode(self, mode: str) -> None:
        """Select composer interaction mode ('auto', 'quick', or 'deep') with clear active indication."""
        normalized, _, _ = normalize_interaction_mode(mode)
        changed = normalized != self._interaction_mode
        self._interaction_mode = normalized
        self._last_routed_detail = ""
        btn = self._interaction_mode_buttons.get(normalized)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)
        self._update_active_mode_indicator()
        if changed:
            self.interaction_mode_changed.emit(normalized)

    def _update_active_mode_indicator(self, *, routed_detail: str = "") -> None:
        if routed_detail:
            self._last_routed_detail = routed_detail
            self.active_mode_indicator.setText(f"Mode: {routed_detail}")
            return
        if self._interaction_mode == "auto":
            self.active_mode_indicator.setText("Mode: Auto")
        else:
            label = INTERACTION_MODE_LABELS[self._interaction_mode]
            self.active_mode_indicator.setText(f"Mode: {label} (override)")

    @Slot(object)
    def _on_adapter_phase_changed(self, event: Any) -> None:
        if isinstance(event, PhaseChangedEvent):
            if event.phase:
                self._update_tray_status("running", event.phase)
            if event.phase == "Routing" and event.detail:
                self._update_active_mode_indicator(routed_detail=event.detail)

    def submit_unified_turn(
        self,
        prompt: str,
        *,
        source: str = "text",
        attachments: Sequence[Path] | None = None,
        screenshot_capture: Any = None,
        tool_request: tuple[str, str] | None = None,
        tool_mode: str | None = None,
        evidence_query: str | None = None,
        interaction_mode: str | None = None,
    ) -> Any:
        """Single unified entry point routing text, voice, screenshot, files, and tools through DesktopTurn/Turns."""
        text = prompt.strip()
        files = list(attachments) if attachments is not None else list(self._attached_files)
        if not text and not files and screenshot_capture is None and tool_request is None:
            return None

        effective_mode, _, _ = normalize_interaction_mode(
            interaction_mode if interaction_mode is not None else self._interaction_mode
        )
        if interaction_mode is not None and effective_mode != self._interaction_mode:
            self._update_active_mode_indicator(
                routed_detail=f"{INTERACTION_MODE_LABELS[effective_mode]} (per-turn override)"
                if effective_mode != "auto"
                else "Auto (per-turn override)"
            )
        else:
            self._update_active_mode_indicator()

        if attachments is None and self._attached_files:
            self.clear_attachments()

        effective_prompt = text
        if files:
            attachment_lines = "\n".join(f"[Attached file: {p}]" for p in files)
            effective_prompt = f"{text}\n\n{attachment_lines}".strip() if text else attachment_lines

        self.prompt_submitted.emit(effective_prompt)
        task_id = self._ensure_active_task(effective_prompt or "Assistant turn")
        turn_id = uuid4().hex
        handle = None

        if tool_request is not None:
            tool_name, raw_args = tool_request
            tool_flow = self.context.get_tool_flow()
            if tool_flow is not None:
                spec = TOOLS[tool_name]
                self._active_turn_id = turn_id
                self.conversation_workspace.begin_user_turn(effective_prompt, turn_id)
                handle = self.context.adapter.submit_tool_action(
                    tool_flow,
                    task_id,
                    tool_name,
                    raw_args,
                    require_permission=spec.writes or spec.explicit,
                    summary=f"{tool_name.replace('_', ' ').title()}: {spec.description}",
                    turn_id=turn_id,
                )
                self._active_turn_id = handle.turn_id
        elif screenshot_capture is not None and self.context.turns is not None:
            self._active_turn_id = turn_id
            self.conversation_workspace.begin_user_turn(effective_prompt, turn_id)
            handle = self.context.adapter.submit_screen_review(
                self.context.turns,
                task_id,
                effective_prompt,
                screenshot_capture,
                mode=effective_mode,
                turn_id=turn_id,
            )
            self._active_turn_id = handle.turn_id
        elif self.context.turns is not None:
            self._active_turn_id = turn_id
            self.conversation_workspace.begin_user_turn(effective_prompt, turn_id)
            handle = self.context.adapter.submit_turn(
                self.context.turns,
                task_id,
                effective_prompt,
                mode=effective_mode,
                evidence_query=evidence_query,
                tool_mode=tool_mode,
                turn_id=turn_id,
            )
            self._active_turn_id = handle.turn_id

        self.unified_input_dispatched.emit(source, handle)
        return handle

    # ------------------------------------------------------------------
    # Composer & Phase 2 adapter submission
    # ------------------------------------------------------------------
    def submit_composer_prompt(self) -> None:
        text = self.composer_input.toPlainText().strip()
        if not text and not self._attached_files:
            return
        self.composer_input.clear()
        self.submit_unified_turn(text, source="text")

    def cancel_active_turn(self) -> None:
        if self._active_turn_id:
            self.context.adapter.cancel_turn(self._active_turn_id)

    def _on_escape_shortcut(self) -> None:
        if self.conversation_workspace.search_bar.isVisible():
            self.conversation_workspace.close_search()
            return
        if self.conversation_workspace.prompt_edit_bar.isVisible():
            self.conversation_workspace.prompt_edit_bar.cancel()
            return
        if self._active_turn_id:
            self.cancel_active_turn()

    @Slot(object)
    def _on_adapter_run_started(self, event: RunStartedEvent) -> None:
        self._active_turn_id = event.turn_id
        self.cancel_button.setVisible(True)
        self.send_button.setEnabled(False)
        self._update_tray_status("running")

    @Slot(object)
    def _on_adapter_run_finished(
        self,
        event: RunCompletedEvent | RunCanceledEvent | RunErrorEvent,
    ) -> None:
        if event.turn_id == self._active_turn_id:
            self._active_turn_id = None
        self.cancel_button.setVisible(False)
        self.send_button.setEnabled(True)
        if isinstance(event, RunErrorEvent):
            self._update_tray_status("error", "Run failed")
        else:
            self._update_tray_status("ready")
        if self.context.governor is not None and not self.context.governor.is_turn_active:
            self.context.governor.apply_pending_if_idle()
            self.context.apply_runtime_profile(self.context.governor.active_profile)
        if self.context.model_switcher is not None and not self.context.model_switcher.is_turn_active:
            queued_decision = self.context.model_switcher.apply_pending_if_idle()
            self.sync_active_model_selector()
            if queued_decision is not None:
                self.model_switched.emit(queued_decision)
        if hasattr(self, "diagnostics_view") and self.diagnostics_view.isVisible():
            self.diagnostics_view.sync_from_governor()
            if hasattr(self.diagnostics_view, "sync_from_model_registry"):
                self.diagnostics_view.sync_from_model_registry()
            self.diagnostics_view.refresh_recent_events()
        if (
            isinstance(event, RunCompletedEvent)
            and self._active_task_id is not None
            and self._pending_branch_reload
        ):
            self._pending_branch_reload = False
            try:
                turns = self.context.state.history(self._active_task_id)
            except JarvisError:
                return
            self.conversation_workspace.load_turns(turns)
        elif (
            isinstance(event, RunCompletedEvent)
            and self._active_task_id is not None
        ):
            self._sync_latest_branch_metadata()

    def _sync_latest_branch_metadata(self) -> None:
        """Attach persisted turn_db_id/branch metadata to live messages without clearing rich cards."""
        if self._active_task_id is None:
            return
        try:
            turns = self.context.state.history(self._active_task_id)
        except JarvisError:
            return
        if not turns:
            return
        latest = turns[-1]
        turn_db_id = latest.get("id")
        if turn_db_id is None:
            return
        from .turn_elements import BranchMeta

        sibling_ids = tuple(int(s) for s in (latest.get("sibling_ids") or [int(turn_db_id)]))
        branch = BranchMeta(
            turn_db_id=int(turn_db_id),
            parent_turn_id=(
                int(latest["parent_turn_id"]) if latest.get("parent_turn_id") is not None else None
            ),
            sibling_ids=sibling_ids,
            sibling_index=int(latest.get("sibling_index", 0)),
            sibling_count=int(latest.get("sibling_count", len(sibling_ids))),
        )
        model = self.conversation_workspace.model
        count = model.rowCount()
        if count >= 1:
            last_msg = model.message_at(count - 1)
            if last_msg is not None and last_msg.role == "assistant" and last_msg.branch is None:
                last_msg.branch = branch
                model._bump_row(count - 1)
        if count >= 2:
            prev_msg = model.message_at(count - 2)
            if prev_msg is not None and prev_msg.role == "user" and prev_msg.branch is None:
                prev_msg.branch = branch
                model._bump_row(count - 2)

    def eventFilter(self, watched, event) -> bool:  # type: ignore[override]
        if watched is self.composer_input and event.type() == QEvent.Type.KeyPress:
            if isinstance(event, QKeyEvent):
                if (
                    event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                    and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                ):
                    self.submit_composer_prompt()
                    return True
        return super().eventFilter(watched, event)

    # ------------------------------------------------------------------
    # Geometry, splitter, mode, and workspace persistence
    # ------------------------------------------------------------------
    def capture_shell_state(self) -> ShellState:
        sizes = tuple(int(v) for v in self.main_splitter.sizes())
        sidebar_w = (
            sizes[0]
            if len(sizes) == 3 and self._sidebar_visible and sizes[0] >= MIN_SIDEBAR_WIDTH
            else self._last_sidebar_width
        )
        workspace_w = (
            sizes[2]
            if len(sizes) == 3 and self._workspace_visible and sizes[2] >= MIN_WORKSPACE_WIDTH
            else self._last_workspace_width
        )
        return ShellState(
            layout_mode=self._layout_mode,
            sidebar_visible=self._sidebar_visible,
            workspace_visible=self._workspace_visible,
            active_workspace_tab=self.workspace_drawer.active_tab(),
            sidebar_width=sidebar_w,
            workspace_width=workspace_w,
            splitter_sizes=sizes,
            geometry_b64=encode_qt_bytes(self.saveGeometry()),
            window_state_b64=encode_qt_bytes(self.saveState()),
            active_task_id=self._active_task_id,
            theme_mode=self.theme_manager.mode.value,
        )

    def save_shell_state(self) -> ShellState:
        snapshot = self.capture_shell_state()
        self._state_store.save(snapshot)
        return snapshot

    def restore_shell_state(
        self,
        *,
        screens_provider: Callable[[], Sequence[QRect]] | None = None,
    ) -> ShellState:
        self._restoring = True
        try:
            saved = self._state_store.load()
            provider = screens_provider if screens_provider is not None else self._screens_provider

            # 1. Restore geometry & validate against currently available screens.
            raw_geom = decode_qt_bytes(saved.geometry_b64)
            if not raw_geom.isEmpty():
                self.restoreGeometry(raw_geom)
            else:
                self.resize(DEFAULT_WINDOW_SIZE)

            screens = available_screen_geometries(provider)
            validated_rect = validate_rect_on_screens(
                self.geometry(),
                screens,
                default_size=DEFAULT_WINDOW_SIZE,
            )
            self.setGeometry(validated_rect)

            # 2. Restore QMainWindow state (toolbars/docks if any).
            raw_state = decode_qt_bytes(saved.window_state_b64)
            if not raw_state.isEmpty():
                self.restoreState(raw_state)

            # 3. Restore panel widths, active workspace tab, mode, and visibility.
            self._last_sidebar_width = saved.sidebar_width
            self._last_workspace_width = saved.workspace_width
            self.workspace_drawer.set_active_tab(saved.active_workspace_tab, emit_signal=False)

            self._layout_mode = saved.layout_mode
            self._mode_buttons[saved.layout_mode].setChecked(True)
            self.set_sidebar_visible(saved.sidebar_visible, animate=False, sync_mode=False)
            self.set_workspace_visible(saved.workspace_visible, animate=False, sync_mode=False)

            if len(saved.splitter_sizes) == 3 and sum(saved.splitter_sizes) > 0:
                restored_sizes = list(saved.splitter_sizes)
                if not saved.sidebar_visible:
                    restored_sizes[0] = 0
                if not saved.workspace_visible:
                    restored_sizes[2] = 0
                self.main_splitter.setSizes(restored_sizes)
            else:
                self._apply_splitter_sizes()

            # 4. Restore active conversation if it still exists.
            if saved.active_task_id is not None:
                self.open_conversation(saved.active_task_id)

            return saved
        finally:
            self._restoring = False

    # ------------------------------------------------------------------
    # System Tray, Power/Device Recovery, Mixed-DPI, and Clean Exit
    # ------------------------------------------------------------------
    def _build_system_tray(
        self,
        *,
        enable: bool,
        available_probe: Callable[[], bool] | None,
        create_native_tray: bool,
    ) -> None:
        if not enable:
            return
        self.system_tray = JarvisSystemTray(
            self.theme_manager,
            tray_available_probe=available_probe,
            create_native_tray=create_native_tray,
            parent=self,
        )
        self.system_tray.summon_compact_requested.connect(self.summon_compact_assistant)
        self.system_tray.toggle_visibility_requested.connect(self.toggle_window_visibility)
        self.system_tray.open_voice_requested.connect(lambda: self.open_voice_assistant(show=True))
        self.system_tray.open_palette_requested.connect(self.open_command_palette)
        self.system_tray.exit_requested.connect(self.request_exit)
        if self.hotkey_manager.active_spec:
            self.system_tray.set_hotkey_hint(self.hotkey_manager.active_spec)
        self.system_tray.show()

        app = QApplication.instance()
        if isinstance(app, QApplication) and self._owns_adapter:
            self._prev_quit_on_last_window_closed = app.quitOnLastWindowClosed()
            app.setQuitOnLastWindowClosed(False)

    def _build_power_and_lifecycle(self, *, enable_power_monitor: bool) -> None:
        self.power_monitor = Win32PowerDeviceMonitor(
            auto_install=enable_power_monitor,
            parent=self,
        )
        self.power_monitor.system_suspending.connect(self.handle_system_suspend)
        self.power_monitor.system_resumed.connect(self.handle_system_resume)
        self.power_monitor.device_changed.connect(self.handle_device_change)
        self.power_monitor.session_ending.connect(self.request_exit)

        app = QGuiApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._on_app_about_to_quit)
            if isinstance(app, QGuiApplication):
                app.commitDataRequest.connect(self._on_commit_data_request)

    def _update_tray_status(self, state: str, detail: str = "") -> None:
        if self.system_tray is not None:
            self.system_tray.set_status(state, detail)

    @Slot()
    def handle_system_suspend(self) -> None:
        """Pause background polling and cleanly suspend audio streams on OS sleep."""
        if hasattr(self, "diagnostics_view"):
            self._diagnostics_polling_before_suspend = getattr(
                self.diagnostics_view, "_polling_active", False
            )
            self.diagnostics_view.set_live_polling_active(False)
        if self._voice_window is not None:
            self._voice_window.handle_system_suspend()
        else:
            self.context.adapter.on_voice_system_suspend()
        self._update_tray_status("suspended")
        self.system_suspended.emit()

    @Slot(str)
    def handle_system_resume(self, reason: str = "automatic") -> tuple[bool, str]:
        """Recover audio devices, GPU/runtime backend health, and UI state on OS wake."""
        if self._voice_window is not None:
            voice_ok, _voice_detail = self._voice_window.handle_system_resume()
        else:
            voice_ok, _voice_detail = self.context.adapter.on_voice_system_resume()

        self.theme_manager.refresh_system_preferences()

        if hasattr(self, "diagnostics_view") and self._diagnostics_polling_before_suspend:
            self.diagnostics_view.set_live_polling_active(True)
            self._diagnostics_polling_before_suspend = False

        backend_status = "ready"
        runtime = self.context.runtime
        if runtime is not None and hasattr(runtime, "health"):
            try:
                healthy = bool(runtime.health())
            except Exception:
                healthy = False
            if not healthy:
                backend_status = "offline"
                self.hotkey_banner.set_message(
                    "Local AI backend needs attention after sleep",
                    "The local GPU/model runtime did not respond after system resume. "
                    "Open Diagnostics to verify or restart the backend.",
                    tone="warning",
                )
                self.hotkey_banner.setVisible(True)
                self._update_tray_status("offline", "Backend check failed")
            else:
                self._update_tray_status("ready")
        else:
            self._update_tray_status("ready")

        self.system_resumed.emit(reason, voice_ok, backend_status)
        return voice_ok, backend_status

    @Slot(int)
    def handle_device_change(self, _event_code: int) -> None:
        """Re-enumerate audio devices when Windows reports hardware arrival/removal."""
        self.context.adapter.check_voice_availability()
        if self._voice_window is not None:
            self._voice_window.refresh_audio_devices()

    @Slot()
    def request_exit(self) -> None:
        """Trigger a clean full application exit (from tray menu, Ctrl+Q, or OS shutdown)."""
        if self._exiting:
            return
        self._exiting = True
        self.exit_requested.emit()
        self._cleanup_for_exit()
        self.close()
        app = QApplication.instance()
        if isinstance(app, QApplication) and self._owns_adapter:
            app.quit()

    @Slot(QSessionManager)
    def _on_commit_data_request(self, _manager: QSessionManager) -> None:
        """Handle Windows OS shutdown/logoff without hanging on hidden tray state."""
        self._exiting = True
        self._cleanup_for_exit()

    @Slot()
    def _on_app_about_to_quit(self) -> None:
        self._exiting = True
        self._cleanup_for_exit()

    def _cleanup_for_exit(self) -> None:
        """Idempotently release tray, hotkeys, power filter, timers, and runtime workers."""
        if self._cleaned_up_for_exit:
            return
        self._cleaned_up_for_exit = True
        if self.system_tray is not None:
            self.system_tray.cleanup()
        if self._voice_window is not None:
            self._voice_window.close()
        if hasattr(self, "diagnostics_view"):
            self.diagnostics_view.set_live_polling_active(False)
        self.power_monitor.uninstall()
        self.hotkey_manager.unregister()
        self.save_shell_state()
        if self._owns_adapter:
            self.context.adapter.shutdown()
            app = QApplication.instance()
            if isinstance(app, QApplication) and self._prev_quit_on_last_window_closed is not None:
                app.setQuitOnLastWindowClosed(self._prev_quit_on_last_window_closed)
                self._prev_quit_on_last_window_closed = None

    def showEvent(self, event: QShowEvent) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self.system_tray is not None:
            self.system_tray.set_window_visible(True)
        if not self._screen_signal_connected and self.windowHandle() is not None:
            self._screen_signal_connected = True
            self.windowHandle().screenChanged.connect(self._on_screen_changed)

    def changeEvent(self, event: QEvent) -> None:  # type: ignore[override]
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self._refresh_for_dpi_change()
        elif event.type() == QEvent.Type.WindowStateChange and self.system_tray is not None:
            self.system_tray.set_window_visible(self.isVisible() and not self.isMinimized())
        super().changeEvent(event)

    @Slot(object)
    def _on_screen_changed(self, _screen: object) -> None:
        self._refresh_for_dpi_change()

    def _refresh_for_dpi_change(self) -> None:
        """Recompute delegate geometry and crisp DPR pixmaps when moving across mixed-DPI displays."""
        if hasattr(self, "history_view"):
            self.history_view.doItemsLayout()
            self.history_view.viewport().update()
        if hasattr(self, "conversation_workspace") and hasattr(self.conversation_workspace, "transcript_view"):
            tv = self.conversation_workspace.transcript_view
            tv.doItemsLayout()
            tv.viewport().update()
        self.updateGeometry()
        self.update()

    def closeEvent(self, event: QCloseEvent) -> None:  # type: ignore[override]
        if self.system_tray is not None and not self._exiting:
            self.save_shell_state()
            self.hide_to_background()
            event.ignore()
            return
        self._cleanup_for_exit()
        super().closeEvent(event)
