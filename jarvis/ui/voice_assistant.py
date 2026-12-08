"""Dedicated, compact PySide6 Voice-First Assistant window.

Runs independently of JarvisShellWindow or alongside it while sharing the exact
same ShellContext / QtRuntimeAdapter / Voice / DesktopTurn / State services
(no duplicate runtime instance). Uses only the Phase 3 Design System tokens
and custom QPainter rendering (zero inline setStyleSheet calls).
"""

from __future__ import annotations

import ctypes
import math
import sys
from typing import Any, Callable, Sequence

from PySide6.QtCore import QEvent, QRectF, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent, QColor, QHideEvent, QKeyEvent, QPainter, QShowEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..config import JarvisError
from ..runtime_events import (
    VoiceDeviceEvent,
    VoiceLevelEvent,
    VoiceResponseDeltaEvent,
    VoiceStateEvent,
    VoiceTranscriptEvent,
    VoiceTurnCompletedEvent,
)
from ..voice import VOICE_STATES, map_voice_phase
from ..voice_devices import AudioDeviceInfo, list_audio_devices
from .accessibility import install_accessibility_factory
from .icons import make_themed_icon
from .primitives import IconButton, JarvisBadge, JarvisButton, JarvisLabel
from .theme import ThemeManager, repolish
from .tokens import ThemeTokens

# Windows power broadcast constants (WinUser.h)
WM_POWERBROADCAST = 0x0218
PBT_APMSUSPEND = 0x0004
PBT_APMRESUMESUSPEND = 0x0007
PBT_APMRESUMEAUTOMATIC = 0x0012

VOICE_WINDOW_DEFAULT_SIZE = QSize(390, 470)
VOICE_WINDOW_MIN_SIZE = QSize(340, 380)

_STATE_TONES: dict[str, str] = {
    "Ready": "neutral",
    "Listening": "accent",
    "Processing": "accent",
    "Speaking": "success",
    "Interrupted": "warning",
    "Unavailable": "danger",
}


class VoiceLevelMeter(QWidget):
    """Low-CPU microphone & voice activity meter drawn with QPainter.

    Strictly caps frame updates at 20-30 FPS (default 25 FPS = 40 ms timer)
    and stops its QTimer completely whenever idle or hidden.
    """

    MIN_FPS = 20
    MAX_FPS = 30
    DEFAULT_FPS = 25
    BAR_COUNT = 15

    def __init__(
        self,
        theme_manager: ThemeManager | None = None,
        *,
        fps_cap: int = DEFAULT_FPS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._fps_cap = max(self.MIN_FPS, min(self.MAX_FPS, int(fps_cap)))
        self._interval_ms = max(33, min(50, int(round(1000.0 / self._fps_cap))))

        self._active = False
        self._state = "Ready"
        self._target_level = 0.0
        self._display_level = 0.0
        self._peak_level = 0.0
        self._phase_tick = 0
        self._bars: list[float] = [0.0] * self.BAR_COUNT

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._timer.setInterval(self._interval_ms)
        self._timer.timeout.connect(self._on_tick)

        self.setMinimumHeight(44)
        self.setMaximumHeight(52)
        self.setProperty("jarvisPrimitive", "voiceLevelMeter")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Microphone level meter")
        self.setAccessibleDescription("Displays live microphone audio level while listening or speaking")

        if theme_manager is not None:
            theme_manager.theme_changed.connect(self._on_theme_changed)

    @property
    def fps_cap(self) -> int:
        return self._fps_cap

    @property
    def interval_ms(self) -> int:
        return self._interval_ms

    @property
    def is_animating(self) -> bool:
        return self._timer.isActive()

    @property
    def level(self) -> float:
        return self._display_level

    @property
    def peak(self) -> float:
        return self._peak_level

    @property
    def timer(self) -> QTimer:
        return self._timer

    def set_level(self, level: float, peak: float | None = None) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        self._target_level = clamped
        if peak is not None:
            self._peak_level = max(0.0, min(1.0, float(peak)))
        else:
            self._peak_level = max(self._peak_level * 0.9, clamped)
        if not self._timer.isActive() and self.isVisible():
            self._display_level = clamped
            self._recompute_bars()
            self.update()

    def set_voice_state(self, state: str) -> None:
        self._state = state
        should_animate = state in {"Listening", "Speaking"}
        self.set_active(should_animate)
        if not should_animate:
            self._target_level = 0.0
            self._display_level = 0.0
            self._peak_level = 0.0
            self._bars = [0.0] * self.BAR_COUNT
            self.update()

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        self._sync_timer()

    def pause(self) -> None:
        """Force-stop the animation timer immediately."""
        if self._timer.isActive():
            self._timer.stop()

    def _sync_timer(self) -> None:
        if self._active and self.isVisible():
            if not self._timer.isActive():
                self._timer.start(self._interval_ms)
        else:
            if self._timer.isActive():
                self._timer.stop()

    def _on_theme_changed(self, _tokens: ThemeTokens) -> None:
        if self.isVisible():
            self.update()

    def showEvent(self, event: QShowEvent) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._sync_timer()

    def hideEvent(self, event: QHideEvent) -> None:  # type: ignore[override]
        self.pause()
        super().hideEvent(event)

    @Slot()
    def _on_tick(self) -> None:
        if not self._active or not self.isVisible():
            self.pause()
            return
        self._phase_tick += 1
        # Smoothly track real input level; when Speaking with no mic level, show gentle pulse.
        if self._state == "Speaking" and self._target_level <= 0.01:
            reduced = self._theme_manager.reduced_motion if self._theme_manager is not None else False
            target = 0.35 if reduced else (0.28 + 0.16 * abs(math.sin(self._phase_tick * 0.35)))
        else:
            target = self._target_level
        self._display_level += (target - self._display_level) * 0.45
        self._peak_level = max(self._display_level, self._peak_level * 0.92)
        self._recompute_bars()
        self.update()

    def _recompute_bars(self) -> None:
        reduced = self._theme_manager.reduced_motion if self._theme_manager is not None else False
        center = (self.BAR_COUNT - 1) / 2.0
        for idx in range(self.BAR_COUNT):
            dist = abs(idx - center) / max(1.0, center)
            envelope = max(0.22, 1.0 - 0.65 * (dist * dist))
            if reduced or self._display_level <= 0.005:
                val = self._display_level * envelope
            else:
                wave = 0.85 + 0.15 * math.sin(self._phase_tick * 0.45 + idx * 0.65)
                val = min(1.0, self._display_level * envelope * wave)
            self._bars[idx] = max(0.0, min(1.0, val))

    def _bar_colors(self) -> tuple[QColor, QColor, QColor]:
        if self._theme_manager is not None:
            c = self._theme_manager.tokens.colors
            bg = QColor(c.bg_subtle)
            muted = QColor(c.border_default)
            if self._state == "Listening":
                fg = QColor(c.accent)
            elif self._state == "Speaking":
                fg = QColor(c.success_fg)
            elif self._state == "Interrupted":
                fg = QColor(c.warning_fg)
            elif self._state == "Unavailable":
                fg = QColor(c.danger_fg)
            else:
                fg = QColor(c.text_muted)
            return bg, muted, fg
        return QColor("#F3F4F6"), QColor("#CBD5E1"), QColor("#2563EB")

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = self.rect()
        bg, muted, active_color = self._bar_colors()

        # Subtle rounded container track
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(rect).adjusted(0.5, 0.5, -0.5, -0.5), 8.0, 8.0)

        pad_x = 12.0
        pad_y = 8.0
        inner_w = max(10.0, rect.width() - 2.0 * pad_x)
        inner_h = max(8.0, rect.height() - 2.0 * pad_y)
        gap = 4.0
        bar_w = max(3.0, (inner_w - gap * (self.BAR_COUNT - 1)) / self.BAR_COUNT)
        mid_y = pad_y + inner_h / 2.0

        for idx, value in enumerate(self._bars):
            x = pad_x + idx * (bar_w + gap)
            bar_h = max(4.0, value * inner_h)
            y = mid_y - bar_h / 2.0
            painter.setBrush(active_color if value > 0.03 else muted)
            painter.drawRoundedRect(QRectF(x, y, bar_w, bar_h), bar_w / 2.0, bar_w / 2.0)

        painter.end()


class VoiceAssistantWindow(QWidget):
    """Dedicated, compact Voice-First Assistant window backed by the shared Phase 2 adapter."""

    state_changed = Signal(str)
    handoff_to_main_requested = Signal(object)  # emits active_task_id: int | None
    voice_turn_finished = Signal(object)  # emits VoiceTurnCompletedEvent

    def __init__(
        self,
        context: Any,
        theme_manager: ThemeManager,
        *,
        active_task_id: int | None = None,
        owns_adapter: bool = False,
        device_lister: Callable[[str | None], Sequence[AudioDeviceInfo]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.context = context
        self.theme_manager = theme_manager
        self._owns_adapter = owns_adapter
        self._device_lister = device_lister or list_audio_devices
        self._active_task_id: int | None = active_task_id
        self._active_turn: Any = None
        self._voice_state: str = "Ready"
        self._mic_open: bool = False
        self._muted: bool = False
        self._wake_enabled: bool = False
        self._available: bool = True
        self._space_ptt_active: bool = False
        self._last_interrupt_latency_ms: float | None = None
        self._live_response_buffer: str = ""

        self.setObjectName("JarvisVoiceAssistantWindow")
        self.setProperty("jarvisPrimitive", "voiceAssistantWindow")
        self.setWindowTitle("Jarvis Voice")
        install_accessibility_factory()
        self.setMinimumSize(VOICE_WINDOW_MIN_SIZE)
        self.resize(VOICE_WINDOW_DEFAULT_SIZE)
        self.setAccessibleName("Jarvis Voice Assistant")
        self.setAccessibleDescription("Compact voice-first assistant sharing the active Jarvis runtime and conversation thread")

        self._build_ui()
        self._connect_adapter()
        self.theme_manager.theme_changed.connect(self._on_theme_changed)

        # Ensure an active task exists if running standalone
        if self._active_task_id is None and hasattr(self.context, "state") and self.context.state is not None:
            list_fn = getattr(self.context.state, "list_tasks", None) or getattr(self.context.state, "tasks", None)
            tasks = list_fn() if callable(list_fn) else []
            if tasks:
                self._active_task_id = int(tasks[0]["id"])
        self._refresh_thread_label()
        self.refresh_audio_devices()
        self._sync_initial_voice_state()
        repolish(self)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def voice_state(self) -> str:
        return self._voice_state

    @property
    def active_task_id(self) -> int | None:
        return self._active_task_id

    @property
    def mic_open(self) -> bool:
        return self._mic_open

    @property
    def muted(self) -> bool:
        return self._muted

    @property
    def wake_enabled(self) -> bool:
        return self._wake_enabled

    @property
    def last_interrupt_latency_ms(self) -> float | None:
        return self._last_interrupt_latency_ms

    # ------------------------------------------------------------------
    # UI Construction (zero inline setStyleSheet)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # 1. Top Header: Title + State Badge + Mic-Active Indicator
        header = QHBoxLayout()
        header.setSpacing(8)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        self.title_label = JarvisLabel("Jarvis Voice", role="section", parent=self)
        self.thread_label = JarvisLabel("New conversation", role="caption", parent=self)
        title_col.addWidget(self.title_label)
        title_col.addWidget(self.thread_label)
        header.addLayout(title_col, 1)

        self.state_badge = JarvisBadge("Ready", tone="neutral", parent=self)
        self.state_badge.setAccessibleName("Voice runtime state")
        header.addWidget(self.state_badge, 0, Qt.AlignmentFlag.AlignVCenter)

        self.mic_indicator = QFrame(self)
        self.mic_indicator.setProperty("voiceSurface", "micIndicator")
        self.mic_indicator.setProperty("micActive", False)
        self.mic_indicator.setProperty("micUnavailable", False)
        self.mic_indicator.setAccessibleName("Microphone status: Off")
        mic_layout = QHBoxLayout(self.mic_indicator)
        mic_layout.setContentsMargins(8, 3, 10, 3)
        mic_layout.setSpacing(6)
        self.mic_dot = QLabel(self.mic_indicator)
        self.mic_dot.setProperty("voiceRole", "micDot")
        self.mic_dot.setProperty("micActive", False)
        self.mic_dot.setProperty("micUnavailable", False)
        self.mic_status_label = JarvisLabel("Mic Off", role="caption", parent=self.mic_indicator)
        mic_layout.addWidget(self.mic_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        mic_layout.addWidget(self.mic_status_label, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.mic_indicator, 0, Qt.AlignmentFlag.AlignVCenter)

        root.addLayout(header)

        # 2. Meter & Live Transcription Card
        card = QFrame(self)
        card.setProperty("voiceSurface", "card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 12, 12, 12)
        card_layout.setSpacing(8)

        self.level_meter = VoiceLevelMeter(self.theme_manager, parent=card)
        card_layout.addWidget(self.level_meter)

        self.detail_label = JarvisLabel(
            "Hold Push-to-Talk or Space to speak.",
            role="secondary",
            word_wrap=True,
            parent=card,
        )
        card_layout.addWidget(self.detail_label)

        # Live Transcription Preview Box
        transcript_frame = QFrame(card)
        transcript_frame.setProperty("voiceSurface", "transcript")
        t_layout = QVBoxLayout(transcript_frame)
        t_layout.setContentsMargins(10, 8, 10, 8)
        t_layout.setSpacing(6)

        self.transcript_heading = JarvisLabel("Live Transcription", role="caption", parent=transcript_frame)
        self.transcript_preview = JarvisLabel(
            "Ready to listen…",
            role="body",
            word_wrap=True,
            parent=transcript_frame,
        )
        self.transcript_preview.setAccessibleName("Live transcription preview")
        self.response_preview = JarvisLabel(
            "",
            role="secondary",
            word_wrap=True,
            parent=transcript_frame,
        )
        self.response_preview.setAccessibleName("Assistant voice response preview")
        self.response_preview.setVisible(False)

        t_layout.addWidget(self.transcript_heading)
        t_layout.addWidget(self.transcript_preview)
        t_layout.addWidget(self.response_preview)
        card_layout.addWidget(transcript_frame, 1)

        root.addWidget(card, 1)

        # 3. Primary Controls: Push-to-Talk + Interrupt / Mute / Replay
        self.ptt_button = JarvisButton(
            "Hold to Talk (Space)",
            variant="primary",
            accessible_name="Push to talk",
            accessible_description="Press and hold to record voice input; release to send. Pressing while speaking interrupts playback.",
            parent=self,
        )
        self.ptt_button.setProperty("voiceAction", "ptt")
        self.ptt_button.setIcon(self._icon("mic"))
        self.ptt_button.pressed.connect(self._on_ptt_pressed)
        self.ptt_button.released.connect(self._on_ptt_released)
        root.addWidget(self.ptt_button)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(8)

        self.interrupt_button = JarvisButton(
            "Interrupt",
            variant="danger",
            accessible_name="Interrupt voice",
            accessible_description="Immediately stop listening, processing, or speaking",
            parent=self,
        )
        self.interrupt_button.setIcon(self._icon("stop"))
        self.interrupt_button.setEnabled(False)
        self.interrupt_button.clicked.connect(self.interrupt_voice)
        controls_row.addWidget(self.interrupt_button, 1)

        self.mute_button = JarvisButton(
            "Mute",
            variant="secondary",
            accessible_name="Mute playback",
            accessible_description="Mute or unmute spoken assistant playback",
            parent=self,
        )
        self.mute_button.setCheckable(True)
        self.mute_button.setIcon(self._icon("volume_on"))
        self.mute_button.toggled.connect(self._on_mute_toggled)
        controls_row.addWidget(self.mute_button)

        self.replay_button = IconButton(
            "play",
            accessible_name="Replay last response",
            accessible_description="Speak the most recent assistant response again",
            tooltip="Replay last response",
            theme_manager=self.theme_manager,
            parent=self,
        )
        self.replay_button.setEnabled(False)
        self.replay_button.clicked.connect(self.replay_last_response)
        controls_row.addWidget(self.replay_button)

        self.audio_settings_toggle = IconButton(
            "settings",
            accessible_name="Audio and wake settings",
            accessible_description="Show or hide microphone, speaker, and optional wake-word settings",
            tooltip="Audio & wake settings",
            theme_manager=self.theme_manager,
            parent=self,
        )
        self.audio_settings_toggle.setCheckable(True)
        self.audio_settings_toggle.toggled.connect(self._on_settings_toggled)
        controls_row.addWidget(self.audio_settings_toggle)

        root.addLayout(controls_row)

        # 4. Collapsible Audio Device & Optional Wake-Word Panel (hidden by default)
        self.settings_panel = QFrame(self)
        self.settings_panel.setProperty("voiceSurface", "card")
        self.settings_panel.setVisible(False)
        sp_layout = QVBoxLayout(self.settings_panel)
        sp_layout.setContentsMargins(10, 8, 10, 8)
        sp_layout.setSpacing(6)

        in_row = QHBoxLayout()
        in_row.setSpacing(6)
        in_row.addWidget(JarvisLabel("Mic:", role="caption", parent=self.settings_panel))
        self.input_device_combo = QComboBox(self.settings_panel)
        self.input_device_combo.setAccessibleName("Microphone input device")
        self.input_device_combo.activated.connect(self._on_input_device_selected)
        in_row.addWidget(self.input_device_combo, 1)
        self.refresh_devices_button = IconButton(
            "refresh",
            accessible_name="Refresh audio devices",
            accessible_description="Re-scan Windows input and output audio devices",
            tooltip="Refresh audio devices",
            theme_manager=self.theme_manager,
            parent=self.settings_panel,
        )
        self.refresh_devices_button.clicked.connect(self.refresh_audio_devices)
        in_row.addWidget(self.refresh_devices_button)
        sp_layout.addLayout(in_row)

        out_row = QHBoxLayout()
        out_row.setSpacing(6)
        out_row.addWidget(JarvisLabel("Speaker:", role="caption", parent=self.settings_panel))
        self.output_device_combo = QComboBox(self.settings_panel)
        self.output_device_combo.setAccessibleName("Speaker output device")
        self.output_device_combo.activated.connect(self._on_output_device_selected)
        out_row.addWidget(self.output_device_combo, 1)
        sp_layout.addLayout(out_row)

        self.wake_checkbox = QCheckBox(
            "Enable optional wake word (“Hey Jarvis”) — off by default",
            self.settings_panel,
        )
        self.wake_checkbox.setChecked(False)
        self.wake_checkbox.setAccessibleName("Optional wake word toggle")
        self.wake_checkbox.toggled.connect(self._on_wake_toggled)
        sp_layout.addWidget(self.wake_checkbox)

        root.addWidget(self.settings_panel)

        # 5. Seamless Handoff Footer
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.handoff_button = JarvisButton(
            "Continue in Main Chat",
            variant="ghost",
            accessible_name="Continue in main chat window",
            accessible_description="Hand off the active voice conversation thread to the main Jarvis text window",
            parent=self,
        )
        self.handoff_button.setIcon(self._icon("external"))
        self.handoff_button.clicked.connect(self.request_handoff_to_main)
        footer.addWidget(self.handoff_button, 1)
        root.addLayout(footer)

    def _icon(self, name: str, *, role: str = "default"):
        return make_themed_icon(name, self.theme_manager.tokens, role=role)

    @Slot(object)
    def _on_theme_changed(self, _tokens: ThemeTokens) -> None:
        self.ptt_button.setIcon(self._icon("mic" if self._available else "mic_off", role="on_accent"))
        self.interrupt_button.setIcon(self._icon("stop", role="on_danger"))
        self.mute_button.setIcon(self._icon("volume_off" if self._muted else "volume_on"))
        self.handoff_button.setIcon(self._icon("external"))
        repolish(self)

    # ------------------------------------------------------------------
    # Adapter Wiring (Phase 2 QtRuntimeAdapter)
    # ------------------------------------------------------------------
    def _connect_adapter(self) -> None:
        adapter = self.context.adapter
        adapter.voice_state_changed.connect(self._on_voice_state_event)
        adapter.voice_level_updated.connect(self._on_voice_level_event)
        adapter.voice_transcript_updated.connect(self._on_voice_transcript_event)
        adapter.voice_response_delta.connect(self._on_voice_response_delta_event)
        adapter.voice_turn_completed.connect(self._on_voice_turn_completed_event)
        adapter.voice_device_changed.connect(self._on_voice_device_event)

    def _sync_initial_voice_state(self) -> None:
        voice = self.context.adapter.voice
        if voice is None:
            self._apply_visual_state(
                "Unavailable",
                detail="Voice service is not configured. Check local speech models and audio dependencies.",
                mic_open=False,
                available=False,
            )
            return
        ok, detail = self.context.adapter.check_voice_availability()
        if not ok:
            self._apply_visual_state("Unavailable", detail=detail, mic_open=False, available=False)
            return
        _, phase, snap_detail, transcript, text = voice.snapshot()
        state = map_voice_phase(phase, available=True)
        self._apply_visual_state(
            state,
            detail=snap_detail or "Hold Push-to-Talk or Space to speak.",
            mic_open=bool(getattr(voice, "mic_open", False)),
            available=True,
        )
        if transcript:
            self.transcript_preview.setText(f"You: {transcript}")
        if text:
            self.response_preview.setText(f"Jarvis: {text}")
            self.response_preview.setVisible(True)
            self.replay_button.setEnabled(not self._muted)

    # ------------------------------------------------------------------
    # Shared Thread / Handoff Management
    # ------------------------------------------------------------------
    def set_active_task(self, task_id: int | None) -> None:
        """Bind this compact voice window to a specific conversation thread/task ID."""
        self._active_task_id = task_id
        self._refresh_thread_label()
        if self._wake_enabled and task_id is not None:
            self.context.adapter.set_voice_wake(task_id)

    def _ensure_active_task(self) -> int:
        if self._active_task_id is not None:
            return self._active_task_id
        state = self.context.state
        tasks = state.tasks()
        if tasks:
            self._active_task_id = int(tasks[0]["id"])
        else:
            self._active_task_id = int(state.create("admin", "Voice Conversation"))
        self._refresh_thread_label()
        return self._active_task_id

    def _refresh_thread_label(self) -> None:
        if self._active_task_id is None or getattr(self.context, "state", None) is None:
            self.thread_label.setText("New conversation")
            return
        try:
            task = self.context.state.task(self._active_task_id)
            goal = str(task.get("goal") or f"Thread #{self._active_task_id}")
            if len(goal) > 36:
                goal = goal[:35].rstrip() + "…"
            self.thread_label.setText(goal)
        except Exception:
            self.thread_label.setText(f"Thread #{self._active_task_id}")

    @Slot()
    def request_handoff_to_main(self) -> None:
        """Emit handoff request with the active task ID for seamless continuation in text chat."""
        task_id = self._active_task_id
        self.handoff_to_main_requested.emit(task_id)

    # ------------------------------------------------------------------
    # Voice Actions (PTT, Barge-In Interrupt, Mute, Replay, Wake, Devices)
    # ------------------------------------------------------------------
    @Slot()
    def _on_ptt_pressed(self) -> None:
        self.start_push_to_talk()

    @Slot()
    def _on_ptt_released(self) -> None:
        self.release_push_to_talk()

    def start_push_to_talk(self, *, offline: bool = False) -> Any:
        """Start push-to-talk capture (automatically performing barge-in if speaking/processing)."""
        if self.context.adapter.voice is None:
            self._apply_visual_state(
                "Unavailable",
                detail="Voice service is unavailable.",
                mic_open=False,
                available=False,
            )
            return None
        task_id = self._ensure_active_task()
        self._live_response_buffer = ""
        try:
            turn = self.context.adapter.start_voice_ptt(task_id, offline=offline)
            self._active_turn = turn
            return turn
        except JarvisError as exc:
            self._apply_visual_state("Unavailable", detail=str(exc), mic_open=False, available=False)
            return None

    def release_push_to_talk(self) -> None:
        """Release push-to-talk capture to begin STT + turn processing."""
        if self._active_turn is not None:
            self.context.adapter.release_voice_ptt(self._active_turn)
        else:
            self.context.adapter.release_voice_ptt(None)

    @Slot()
    def interrupt_voice(self) -> None:
        """Immediately trigger barge-in cancellation of active listening/processing/speaking."""
        self.context.adapter.interrupt_voice(background=True)

    @Slot(bool)
    def _on_mute_toggled(self, checked: bool) -> None:
        self.set_muted(checked)

    def set_muted(self, muted: bool) -> None:
        self._muted = self.context.adapter.set_voice_muted(bool(muted))
        self.mute_button.blockSignals(True)
        self.mute_button.setChecked(self._muted)
        self.mute_button.setText("Unmute" if self._muted else "Mute")
        self.mute_button.setIcon(self._icon("volume_off" if self._muted else "volume_on"))
        self.mute_button.blockSignals(False)
        self.replay_button.setEnabled(not self._muted and bool(self.response_preview.text()))

    @Slot()
    def replay_last_response(self) -> bool:
        return self.context.adapter.replay_voice_last()

    @Slot(bool)
    def _on_settings_toggled(self, checked: bool) -> None:
        self.settings_panel.setVisible(bool(checked))
        if checked:
            self.refresh_audio_devices()

    @Slot(bool)
    def _on_wake_toggled(self, checked: bool) -> None:
        self._wake_enabled = bool(checked)
        if checked:
            task_id = self._ensure_active_task()
            self.context.adapter.set_voice_wake(task_id)
        else:
            self.context.adapter.set_voice_wake(None)

    def refresh_audio_devices(self) -> None:
        """Populate input and output device dropdowns from Windows audio enumeration."""
        devices = list(self._device_lister(None))
        inputs = [d for d in devices if d.kind == "input"]
        outputs = [d for d in devices if d.kind == "output"]

        current_in = getattr(getattr(self.context.adapter.voice, "microphone", None), "device", None)
        current_out = getattr(getattr(self.context.adapter.voice, "output", None), "device", None)

        self.input_device_combo.blockSignals(True)
        self.input_device_combo.clear()
        self.input_device_combo.addItem("System Default Microphone", None)
        in_select = 0
        for dev in inputs:
            label = f"{dev.name} ({dev.hostapi})" + (" [Default]" if dev.is_default else "")
            self.input_device_combo.addItem(label, dev.index)
            if current_in is not None and dev.index == current_in:
                in_select = self.input_device_combo.count() - 1
        self.input_device_combo.setCurrentIndex(in_select)
        self.input_device_combo.blockSignals(False)

        self.output_device_combo.blockSignals(True)
        self.output_device_combo.clear()
        self.output_device_combo.addItem("System Default Speaker", None)
        out_select = 0
        for dev in outputs:
            label = f"{dev.name} ({dev.hostapi})" + (" [Default]" if dev.is_default else "")
            self.output_device_combo.addItem(label, dev.index)
            if current_out is not None and dev.index == current_out:
                out_select = self.output_device_combo.count() - 1
        self.output_device_combo.setCurrentIndex(out_select)
        self.output_device_combo.blockSignals(False)

    @Slot(int)
    def _on_input_device_selected(self, index: int) -> None:
        device = self.input_device_combo.itemData(index)
        ok, detail = self.context.adapter.set_voice_input_device(device)
        if not ok:
            self._apply_visual_state("Unavailable", detail=detail, mic_open=False, available=False)

    @Slot(int)
    def _on_output_device_selected(self, index: int) -> None:
        device = self.output_device_combo.itemData(index)
        _ok, detail = self.context.adapter.set_voice_output_device(device)
        if detail:
            self.detail_label.setText(detail)

    # ------------------------------------------------------------------
    # GUI-Thread Event Handlers (from QtRuntimeAdapter)
    # ------------------------------------------------------------------
    @Slot(object)
    def _on_voice_state_event(self, event: VoiceStateEvent) -> None:
        if event.task_id is not None and self._active_task_id is None:
            self._active_task_id = int(event.task_id)
            self._refresh_thread_label()
        if event.interrupt_latency_ms is not None:
            self._last_interrupt_latency_ms = event.interrupt_latency_ms
        self._muted = event.muted
        self._wake_enabled = event.wake_enabled
        if self.wake_checkbox.isChecked() != event.wake_enabled:
            self.wake_checkbox.blockSignals(True)
            self.wake_checkbox.setChecked(event.wake_enabled)
            self.wake_checkbox.blockSignals(False)

        detail = event.detail
        if event.state == "Interrupted" and event.interrupt_latency_ms is not None:
            detail = f"Interrupted ({event.interrupt_latency_ms:.1f} ms). {event.detail}".strip()
        elif event.state == "Listening" and not detail:
            detail = "Listening… release to send."
        elif event.state == "Processing" and not detail:
            detail = f"{event.phase}…" if event.phase else "Processing…"
        elif event.state == "Speaking" and not detail:
            detail = "Speaking response… press Interrupt or Talk to barge in."
        elif event.state == "Ready" and not detail:
            detail = "Hold Push-to-Talk or Space to speak."

        self._apply_visual_state(
            event.state,
            detail=detail,
            mic_open=event.mic_open,
            available=event.available,
        )
        if event.transcript:
            self.transcript_preview.setText(f"You: {event.transcript}")
        if event.text:
            self.response_preview.setText(f"Jarvis: {event.text}")
            self.response_preview.setVisible(True)
            self.replay_button.setEnabled(not self._muted)

    @Slot(object)
    def _on_voice_level_event(self, event: VoiceLevelEvent) -> None:
        self.level_meter.set_level(event.level, event.peak)
        if event.mic_open != self._mic_open:
            self._update_mic_indicator(event.mic_open, self._available)

    @Slot(object)
    def _on_voice_transcript_event(self, event: VoiceTranscriptEvent) -> None:
        prefix = "You: " if event.is_final else "Listening: "
        self.transcript_preview.setText(f"{prefix}{event.text}")

    @Slot(object)
    def _on_voice_response_delta_event(self, event: VoiceResponseDeltaEvent) -> None:
        self._live_response_buffer += event.text
        self.response_preview.setText(f"Jarvis: {self._live_response_buffer}")
        self.response_preview.setVisible(True)

    @Slot(object)
    def _on_voice_turn_completed_event(self, event: VoiceTurnCompletedEvent) -> None:
        if event.transcript:
            self.transcript_preview.setText(f"You: {event.transcript}")
        if event.text:
            self._live_response_buffer = event.text
            self.response_preview.setText(f"Jarvis: {event.text}")
            self.response_preview.setVisible(True)
            self.replay_button.setEnabled(not self._muted)
        self.voice_turn_finished.emit(event)

    @Slot(object)
    def _on_voice_device_event(self, event: VoiceDeviceEvent) -> None:
        if event.detail:
            self.detail_label.setText(event.detail)
        if not event.available:
            self._apply_visual_state("Unavailable", detail=event.detail, mic_open=False, available=False)

    def _apply_visual_state(
        self,
        state: str,
        *,
        detail: str = "",
        mic_open: bool = False,
        available: bool = True,
    ) -> None:
        normalized = state if state in VOICE_STATES else "Ready"
        changed = normalized != self._voice_state
        self._voice_state = normalized
        self._available = available

        tone = _STATE_TONES.get(normalized, "neutral")
        self.state_badge.setText(normalized)
        self.state_badge.set_tone(tone)
        if detail:
            self.detail_label.setText(detail)

        self._update_mic_indicator(mic_open, available)
        self.level_meter.set_voice_state(normalized)

        busy = normalized in {"Listening", "Processing", "Speaking"}
        self.interrupt_button.setEnabled(busy)
        self.ptt_button.setEnabled(available or normalized != "Unavailable" or self.context.adapter.voice is not None)
        if normalized == "Listening":
            self.ptt_button.setText("Release to Send")
        elif normalized in {"Speaking", "Processing"}:
            self.ptt_button.setText("Hold to Barge In (Space)")
        else:
            self.ptt_button.setText("Hold to Talk (Space)")
        self.ptt_button.setIcon(self._icon("mic" if available else "mic_off"))

        if changed:
            self.state_changed.emit(normalized)

    def _update_mic_indicator(self, mic_open: bool, available: bool) -> None:
        self._mic_open = bool(mic_open)
        unavail = not available
        if mic_open:
            label = "Mic Active"
            acc = "Microphone status: Active and recording"
        elif unavail:
            label = "Mic Unavailable"
            acc = "Microphone status: Unavailable"
        else:
            label = "Mic Off"
            acc = "Microphone status: Off"
        self.mic_status_label.setText(label)
        self.mic_indicator.setAccessibleName(acc)
        self.mic_indicator.setProperty("micActive", self._mic_open)
        self.mic_indicator.setProperty("micUnavailable", unavail)
        self.mic_dot.setProperty("micActive", self._mic_open)
        self.mic_dot.setProperty("micUnavailable", unavail)
        repolish(self.mic_indicator)
        repolish(self.mic_dot)

    # ------------------------------------------------------------------
    # Windows Sleep / Resume Recovery
    # ------------------------------------------------------------------
    def handle_system_suspend(self) -> None:
        """Pause visual timers and cleanly suspend audio streams on OS sleep."""
        self.level_meter.pause()
        self.context.adapter.on_voice_system_suspend()
        self._apply_visual_state(
            "Unavailable",
            detail="System suspended. Voice will resume after wake.",
            mic_open=False,
            available=False,
        )

    def handle_system_resume(self) -> tuple[bool, str]:
        """Re-enumerate Windows audio devices and recover cleanly on OS wake."""
        ok, detail = self.context.adapter.on_voice_system_resume()
        self.refresh_audio_devices()
        if ok:
            self._apply_visual_state(
                "Ready",
                detail=detail or "Voice recovered after system resume.",
                mic_open=False,
                available=True,
            )
        else:
            self._apply_visual_state(
                "Unavailable",
                detail=detail or "Microphone unavailable after system resume.",
                mic_open=False,
                available=False,
            )
        return ok, detail

    def nativeEvent(self, event_type, message):  # type: ignore[override]
        if sys.platform == "win32" and event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                class _MSG(ctypes.Structure):
                    _fields_ = [
                        ("hwnd", ctypes.c_void_p),
                        ("message", ctypes.c_uint),
                        ("wParam", ctypes.c_size_t),
                        ("lParam", ctypes.c_ssize_t),
                    ]

                msg = _MSG.from_address(int(message))
                if msg.message == WM_POWERBROADCAST:
                    if msg.wParam == PBT_APMSUSPEND:
                        self.handle_system_suspend()
                    elif msg.wParam in (PBT_APMRESUMEAUTOMATIC, PBT_APMRESUMESUSPEND):
                        self.handle_system_resume()
            except Exception:
                pass
        return super().nativeEvent(event_type, message)

    # ------------------------------------------------------------------
    # Keyboard & Window Lifecycle
    # ------------------------------------------------------------------
    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat() and not self._space_ptt_active:
            self._space_ptt_active = True
            self.start_push_to_talk()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            if self._voice_state in {"Listening", "Processing", "Speaking"}:
                self.interrupt_voice()
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat() and self._space_ptt_active:
            self._space_ptt_active = False
            self.release_push_to_talk()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def changeEvent(self, event: QEvent) -> None:  # type: ignore[override]
        if event.type() == QEvent.Type.WindowStateChange and self.isMinimized():
            self.level_meter.pause()
        super().changeEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:  # type: ignore[override]
        self.level_meter.pause()
        super().hideEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:  # type: ignore[override]
        self.level_meter.pause()
        if self._voice_state in {"Listening", "Processing", "Speaking"}:
            self.context.adapter.interrupt_voice(background=False)
        if self._owns_adapter:
            self.context.adapter.shutdown()
        super().closeEvent(event)
