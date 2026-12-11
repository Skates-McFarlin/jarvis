"""Dedicated PySide6 Diagnostics & Tuning view for the secondary workspace / settings.

Kept strictly out of the default conversation UI:
- Live hardware telemetry is polled ONLY while this view is actually visible/open
  (zero background polling when closed or on another workspace tab).
- Exposes validated Step 11A performance presets, bounded advanced engine controls,
  one-click `Restore Known-Good Defaults`, recent structured runtime recovery/errors,
  and a direct trigger for the Phase 2B scrubbed diagnostic bundle export.
- Uses only Phase 3 Design System primitives and Qt dynamic properties (zero inline setStyleSheet).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Callable

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..config import Config, JarvisError
from ..diagnostics import DiagnosticBundleReport, export_diagnostic_bundle
from ..hardware_probe import HardwareProfile, probe_hardware
from ..model_registry import (
    MemoryFitEstimate,
    ModelProfile,
    ModelRegistry,
    ModelTuningConfig,
    estimate_memory_fit,
)
from ..model_switcher import ModelSwitcher, SwitchDecision
from ..resource_governor import GovernorDecision, ResourceGovernor, RuntimeProfile
from ..state import State
from .primitives import (
    JarvisBadge,
    JarvisBanner,
    JarvisButton,
    JarvisLabel,
    JarvisTextEdit,
)
from .theme import ThemeManager, repolish
from .tokens import LIGHT_THEME, ThemeTokens


DEFAULT_POLL_INTERVAL_MS = 3000


def _format_gib(mib: int) -> str:
    if mib <= 0:
        return "0 MiB"
    if mib >= 1024:
        return f"{mib / 1024.0:.2f} GiB ({mib} MiB)"
    return f"{mib} MiB"


class DiagnosticsTuningView(QFrame):
    """Dedicated Diagnostics & Tuning workspace view (mounted in SecondaryWorkspaceDrawer)."""

    # Internal cross-thread signal delivering async hardware probe results onto the GUI thread.
    _hardware_probed = Signal(object)

    # Public GUI-thread signals for shell/test integration.
    hardware_refreshed = Signal(object)  # emits HardwareProfile
    preset_changed = Signal(object)  # emits GovernorDecision
    advanced_settings_applied = Signal(object)  # emits GovernorDecision
    defaults_restored = Signal(object)  # emits GovernorDecision
    diagnostic_bundle_exported = Signal(object)  # emits DiagnosticBundleReport
    model_tuning_applied = Signal(object)  # emits SwitchDecision
    model_defaults_reset = Signal(object)  # emits ModelProfile
    memory_fit_updated = Signal(object)  # emits MemoryFitEstimate

    def __init__(
        self,
        *,
        governor_provider: Callable[[], ResourceGovernor | None],
        config_provider: Callable[[], Config | None],
        state_provider: Callable[[], State | None],
        runtime_provider: Callable[[], Any | None] | None = None,
        recovery_report_provider: Callable[[], Any | None] | None = None,
        model_registry_provider: Callable[[], ModelRegistry | None] | None = None,
        model_switcher_provider: Callable[[], ModelSwitcher | None] | None = None,
        on_profile_applied: Callable[[RuntimeProfile], None] | None = None,
        on_model_switched: Callable[[SwitchDecision], None] | None = None,
        probe_fn: Callable[[], HardwareProfile] | None = None,
        export_path_provider: Callable[[Path], Path | None] | None = None,
        poll_interval_ms: int = DEFAULT_POLL_INTERVAL_MS,
        async_probe: bool = True,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._governor_provider = governor_provider
        self._config_provider = config_provider
        self._state_provider = state_provider
        self._runtime_provider = runtime_provider
        self._recovery_report_provider = recovery_report_provider
        self._model_registry_provider = model_registry_provider
        self._model_switcher_provider = model_switcher_provider
        self._on_profile_applied = on_profile_applied
        self._on_model_switched = on_model_switched
        self._probe_fn = probe_fn
        self._export_path_provider = export_path_provider
        self._async_probe = bool(async_probe)
        self._theme_manager = theme_manager

        self._poll_interval_ms = max(100, int(poll_interval_ms))
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(self._poll_interval_ms)
        self._poll_timer.timeout.connect(self._on_poll_timeout)

        self._probe_lock = threading.Lock()
        self._probe_in_flight = False
        self._polling_active = False
        self._probe_count = 0
        self._last_hardware: HardwareProfile | None = None
        self._last_export_report: DiagnosticBundleReport | None = None
        self._last_memory_fit: MemoryFitEstimate | None = None
        self._syncing_controls = False
        self._syncing_model_controls = False

        self.setProperty("surface", "panel")
        self.setObjectName("diagnostics_tuning_view")
        self.setAccessibleName("Diagnostics and Tuning")
        self.setAccessibleDescription(
            "Live hardware status, validated performance presets, advanced engine controls, "
            "restore known-good defaults, and scrubbed diagnostic bundle export."
        )

        self._hardware_probed.connect(self._apply_probed_hardware, Qt.ConnectionType.QueuedConnection)

        self._build_ui()

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(self._theme_manager.tokens if self._theme_manager else LIGHT_THEME)

        # Populate preset list and static governor/model state without triggering a live hardware probe yet.
        self.sync_from_governor()
        self.sync_from_model_registry()

    # ------------------------------------------------------------------
    # Properties for observability and testing
    # ------------------------------------------------------------------
    @property
    def is_polling_active(self) -> bool:
        return self._polling_active and self._poll_timer.isActive()

    @property
    def probe_count(self) -> int:
        return self._probe_count

    @property
    def last_hardware(self) -> HardwareProfile | None:
        return self._last_hardware

    @property
    def last_export_report(self) -> DiagnosticBundleReport | None:
        return self._last_export_report

    @property
    def last_memory_fit(self) -> MemoryFitEstimate | None:
        return self._last_memory_fit

    # ------------------------------------------------------------------
    # UI construction (Phase 3 Design System only, zero inline QSS)
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        outer.addWidget(scroll, 1)

        content = QWidget(scroll)
        content.setProperty("surface", "panel")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(12, 10, 12, 14)
        layout.setSpacing(12)

        # Status / feedback banner (hidden until an action or deferred state occurs)
        self.status_banner = JarvisBanner(
            "",
            tone="info",
            dismissible=True,
            theme_manager=self._theme_manager,
            parent=content,
        )
        self.status_banner.setVisible(False)
        layout.addWidget(self.status_banner)

        # --------------------------------------------------------------
        # Section 1: Live Measured Hardware Status
        # --------------------------------------------------------------
        hw_card = QFrame(content)
        hw_card.setProperty("surface", "subtle")
        hw_layout = QVBoxLayout(hw_card)
        hw_layout.setContentsMargins(10, 10, 10, 10)
        hw_layout.setSpacing(6)

        hw_header = QHBoxLayout()
        hw_header.setSpacing(8)
        hw_title = JarvisLabel("Live Hardware Status", role="section", parent=hw_card)
        hw_title.setWordWrap(True)
        hw_header.addWidget(hw_title, 1)

        self.polling_badge = JarvisBadge("Paused", tone="neutral", parent=hw_card)
        hw_header.addWidget(self.polling_badge)

        self.refresh_hw_button = JarvisButton(
            "Refresh",
            variant="ghost",
            size="sm",
            accessible_name="Refresh hardware status",
            parent=hw_card,
        )
        self.refresh_hw_button.clicked.connect(lambda: self.refresh_hardware(sync=False))
        hw_header.addWidget(self.refresh_hw_button)
        hw_layout.addLayout(hw_header)

        hw_form = QFormLayout()
        hw_form.setContentsMargins(0, 2, 0, 0)
        hw_form.setSpacing(4)
        hw_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self.hw_tier_label = JarvisLabel("Not sampled yet", role="muted", parent=hw_card)
        self.hw_tier_label.setWordWrap(True)
        self.hw_gpu_label = JarvisLabel("—", role="body", parent=hw_card)
        self.hw_gpu_label.setWordWrap(True)
        self.hw_vram_label = JarvisLabel("—", role="body", parent=hw_card)
        self.hw_vram_label.setWordWrap(True)
        self.hw_ram_label = JarvisLabel("—", role="body", parent=hw_card)
        self.hw_ram_label.setWordWrap(True)
        self.hw_cpu_label = JarvisLabel("—", role="body", parent=hw_card)
        self.hw_cpu_label.setWordWrap(True)
        self.hw_backends_label = JarvisLabel("—", role="muted", parent=hw_card)
        self.hw_backends_label.setWordWrap(True)

        hw_form.addRow(JarvisLabel("Tier / Backend", role="caption", parent=hw_card), self.hw_tier_label)
        hw_form.addRow(JarvisLabel("GPU", role="caption", parent=hw_card), self.hw_gpu_label)
        hw_form.addRow(JarvisLabel("VRAM", role="caption", parent=hw_card), self.hw_vram_label)
        hw_form.addRow(JarvisLabel("System RAM", role="caption", parent=hw_card), self.hw_ram_label)
        hw_form.addRow(JarvisLabel("CPU", role="caption", parent=hw_card), self.hw_cpu_label)
        hw_form.addRow(JarvisLabel("Backends", role="caption", parent=hw_card), self.hw_backends_label)
        hw_layout.addLayout(hw_form)
        layout.addWidget(hw_card)

        # --------------------------------------------------------------
        # Section 2: Per-Model & MoE Performance Tuner + Memory-Fit Estimator
        # --------------------------------------------------------------
        self.model_tuner_card = QFrame(content)
        self.model_tuner_card.setProperty("surface", "subtle")
        tuner_layout = QVBoxLayout(self.model_tuner_card)
        tuner_layout.setContentsMargins(10, 10, 10, 10)
        tuner_layout.setSpacing(8)

        tuner_header = QHBoxLayout()
        tuner_header.setSpacing(8)
        tuner_title = JarvisLabel("Model & MoE Tuner", role="section", parent=self.model_tuner_card)
        tuner_title.setWordWrap(True)
        tuner_header.addWidget(tuner_title, 1)

        self.memory_fit_badge = JarvisBadge("Fit: —", tone="neutral", parent=self.model_tuner_card)
        tuner_header.addWidget(self.memory_fit_badge)
        tuner_layout.addLayout(tuner_header)

        tuner_note = JarvisLabel(
            "Settings are saved per model. Changes never auto-restart the backend until you click Apply & Reload.",
            role="muted",
            parent=self.model_tuner_card,
        )
        tuner_note.setWordWrap(True)
        tuner_layout.addWidget(tuner_note)

        self.tuner_model_combo = QComboBox(self.model_tuner_card)
        self.tuner_model_combo.setAccessibleName("Model profile to tune")
        self.tuner_model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tuner_model_combo.setMinimumContentsLength(10)
        self.tuner_model_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.tuner_model_combo.currentIndexChanged.connect(self._on_tuner_model_changed)
        tuner_layout.addWidget(self.tuner_model_combo)

        self.tuner_model_meta_label = JarvisLabel("—", role="caption", parent=self.model_tuner_card)
        self.tuner_model_meta_label.setWordWrap(True)
        tuner_layout.addWidget(self.tuner_model_meta_label)

        # Pre-load Memory Fit Estimator display
        self.memory_fit_summary_label = JarvisLabel(
            "Estimated VRAM / RAM footprint: —",
            role="body",
            parent=self.model_tuner_card,
        )
        self.memory_fit_summary_label.setWordWrap(True)
        tuner_layout.addWidget(self.memory_fit_summary_label)

        self.memory_fit_warning_label = JarvisLabel("", role="caption", parent=self.model_tuner_card)
        self.memory_fit_warning_label.setWordWrap(True)
        self.memory_fit_warning_label.setVisible(False)
        tuner_layout.addWidget(self.memory_fit_warning_label)

        tuner_form = QFormLayout()
        tuner_form.setContentsMargins(0, 2, 0, 0)
        tuner_form.setSpacing(6)
        tuner_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        tuner_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.model_gpu_layers_spin = QSpinBox(self.model_tuner_card)
        self.model_gpu_layers_spin.setRange(0, 256)
        self.model_gpu_layers_spin.setAccessibleName("Per-model GPU layer offload (-ngl)")
        self.model_gpu_layers_spin.valueChanged.connect(self._on_model_tuning_control_changed)

        self.moe_cpu_offload_all_check = QCheckBox(
            "All MoE on CPU",
            self.model_tuner_card,
        )
        self.moe_cpu_offload_all_check.setAccessibleName("Full CPU MoE expert offload toggle")
        self.moe_cpu_offload_all_check.setAccessibleDescription(
            "Offload all Mixture-of-Experts routed experts to system RAM (--cpu-moe)"
        )
        self.moe_cpu_offload_all_check.toggled.connect(self._on_moe_all_toggled)

        self.moe_cpu_offload_layers_spin = QSpinBox(self.model_tuner_card)
        self.moe_cpu_offload_layers_spin.setRange(0, 128)
        self.moe_cpu_offload_layers_spin.setAccessibleName("CPU MoE expert layer count (--n-cpu-moe)")
        self.moe_cpu_offload_layers_spin.valueChanged.connect(self._on_model_tuning_control_changed)

        self.model_mmproj_combo = QComboBox(self.model_tuner_card)
        self.model_mmproj_combo.addItems(["gpu", "cpu", "ondemand", "disabled"])
        self.model_mmproj_combo.setAccessibleName("Multimodal projector (mmproj) placement")
        self.model_mmproj_combo.currentIndexChanged.connect(self._on_model_tuning_control_changed)

        self.model_context_spin = QSpinBox(self.model_tuner_card)
        self.model_context_spin.setRange(512, 131072)
        self.model_context_spin.setSingleStep(1024)
        self.model_context_spin.setAccessibleName("Per-model context length")
        self.model_context_spin.valueChanged.connect(self._on_model_tuning_control_changed)

        self.model_kv_k_combo = QComboBox(self.model_tuner_card)
        self.model_kv_k_combo.addItems(["f16", "q8_0", "q4_0"])
        self.model_kv_k_combo.setAccessibleName("Per-model KV cache K quantization")
        self.model_kv_k_combo.currentIndexChanged.connect(self._on_model_tuning_control_changed)

        self.model_kv_v_combo = QComboBox(self.model_tuner_card)
        self.model_kv_v_combo.addItems(["f16", "q8_0", "q4_0"])
        self.model_kv_v_combo.setAccessibleName("Per-model KV cache V quantization")
        self.model_kv_v_combo.currentIndexChanged.connect(self._on_model_tuning_control_changed)

        self.model_flash_attn_combo = QComboBox(self.model_tuner_card)
        self.model_flash_attn_combo.addItems(["auto", "on", "off"])
        self.model_flash_attn_combo.setAccessibleName("Per-model Flash Attention")
        self.model_flash_attn_combo.currentIndexChanged.connect(self._on_model_tuning_control_changed)

        self.model_batch_spin = QSpinBox(self.model_tuner_card)
        self.model_batch_spin.setRange(32, 8192)
        self.model_batch_spin.setSingleStep(64)
        self.model_batch_spin.setAccessibleName("Per-model batch size")
        self.model_batch_spin.valueChanged.connect(self._on_model_tuning_control_changed)

        self.model_ubatch_spin = QSpinBox(self.model_tuner_card)
        self.model_ubatch_spin.setRange(32, 8192)
        self.model_ubatch_spin.setSingleStep(64)
        self.model_ubatch_spin.setAccessibleName("Per-model micro-batch (ubatch) size")
        self.model_ubatch_spin.valueChanged.connect(self._on_model_tuning_control_changed)

        self.model_cpu_threads_spin = QSpinBox(self.model_tuner_card)
        self.model_cpu_threads_spin.setRange(1, 128)
        self.model_cpu_threads_spin.setAccessibleName("Per-model CPU thread count")
        self.model_cpu_threads_spin.valueChanged.connect(self._on_model_tuning_control_changed)

        self.model_mmap_check = QCheckBox("Use mmap", self.model_tuner_card)
        self.model_mmap_check.setAccessibleName("Per-model mmap toggle")
        self.model_mmap_check.toggled.connect(self._on_model_tuning_control_changed)

        self.model_thinking_check = QCheckBox("Thinking mode", self.model_tuner_card)
        self.model_thinking_check.setAccessibleName("Per-model thinking mode toggle")
        self.model_thinking_check.toggled.connect(self._on_model_tuning_control_changed)

        tuner_form.addRow(JarvisLabel("GPU layers (-ngl)", role="caption", parent=self.model_tuner_card), self.model_gpu_layers_spin)
        tuner_form.addRow(JarvisLabel("MoE full CPU", role="caption", parent=self.model_tuner_card), self.moe_cpu_offload_all_check)
        tuner_form.addRow(JarvisLabel("CPU MoE layers", role="caption", parent=self.model_tuner_card), self.moe_cpu_offload_layers_spin)
        tuner_form.addRow(JarvisLabel("mmproj placement", role="caption", parent=self.model_tuner_card), self.model_mmproj_combo)
        tuner_form.addRow(JarvisLabel("Context length", role="caption", parent=self.model_tuner_card), self.model_context_spin)
        tuner_form.addRow(JarvisLabel("KV cache (K)", role="caption", parent=self.model_tuner_card), self.model_kv_k_combo)
        tuner_form.addRow(JarvisLabel("KV cache (V)", role="caption", parent=self.model_tuner_card), self.model_kv_v_combo)
        tuner_form.addRow(JarvisLabel("Flash attention", role="caption", parent=self.model_tuner_card), self.model_flash_attn_combo)
        tuner_form.addRow(JarvisLabel("Batch size", role="caption", parent=self.model_tuner_card), self.model_batch_spin)
        tuner_form.addRow(JarvisLabel("Micro-batch (ubatch)", role="caption", parent=self.model_tuner_card), self.model_ubatch_spin)
        tuner_form.addRow(JarvisLabel("CPU threads", role="caption", parent=self.model_tuner_card), self.model_cpu_threads_spin)
        tuner_form.addRow(JarvisLabel("Memory mapping", role="caption", parent=self.model_tuner_card), self.model_mmap_check)
        tuner_form.addRow(JarvisLabel("Reasoning", role="caption", parent=self.model_tuner_card), self.model_thinking_check)
        tuner_layout.addLayout(tuner_form)

        tuner_actions = QHBoxLayout()
        tuner_actions.setSpacing(6)
        self.model_apply_reload_button = JarvisButton(
            "Apply & Reload",
            variant="primary",
            size="sm",
            accessible_name="Apply per-model tuning and reload backend",
            parent=self.model_tuner_card,
        )
        self.model_apply_reload_button.clicked.connect(self.apply_and_reload_model_tuning)
        tuner_actions.addWidget(self.model_apply_reload_button)

        self.model_reset_defaults_button = JarvisButton(
            "Reset",
            variant="secondary",
            size="sm",
            accessible_name="Reset selected model to known-good defaults",
            parent=self.model_tuner_card,
        )
        self.model_reset_defaults_button.clicked.connect(self.reset_selected_model_defaults)
        tuner_actions.addWidget(self.model_reset_defaults_button)
        tuner_actions.addStretch(1)
        tuner_layout.addLayout(tuner_actions)
        layout.addWidget(self.model_tuner_card)

        # --------------------------------------------------------------
        # Section 3: Validated Performance Presets & Restore Defaults
        # --------------------------------------------------------------
        preset_card = QFrame(content)
        preset_card.setProperty("surface", "subtle")
        preset_layout = QVBoxLayout(preset_card)
        preset_layout.setContentsMargins(10, 10, 10, 10)
        preset_layout.setSpacing(8)

        preset_header = QHBoxLayout()
        preset_header.setSpacing(8)
        preset_title = JarvisLabel("Performance Presets", role="section", parent=preset_card)
        preset_title.setWordWrap(True)
        preset_header.addWidget(preset_title, 1)

        self.profile_state_badge = JarvisBadge("Validated", tone="success", parent=preset_card)
        preset_header.addWidget(self.profile_state_badge)
        preset_layout.addLayout(preset_header)

        self.active_profile_label = JarvisLabel("Active profile: —", role="body", parent=preset_card)
        self.active_profile_label.setWordWrap(True)
        preset_layout.addWidget(self.active_profile_label)

        self.pending_profile_label = JarvisLabel("", role="caption", parent=preset_card)
        self.pending_profile_label.setWordWrap(True)
        self.pending_profile_label.setVisible(False)
        preset_layout.addWidget(self.pending_profile_label)

        self.preset_combo = QComboBox(preset_card)
        self.preset_combo.setAccessibleName("Validated performance preset")
        self.preset_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumContentsLength(10)
        self.preset_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        preset_layout.addWidget(self.preset_combo)

        preset_actions = QHBoxLayout()
        preset_actions.setSpacing(8)

        self.apply_preset_button = JarvisButton(
            "Apply Preset",
            variant="primary",
            size="sm",
            accessible_name="Apply selected performance preset",
            parent=preset_card,
        )
        self.apply_preset_button.clicked.connect(self.apply_selected_preset)
        preset_actions.addWidget(self.apply_preset_button)

        self.restore_defaults_button = JarvisButton(
            "Restore Defaults",
            variant="secondary",
            size="sm",
            accessible_name="Restore Known-Good Defaults",
            parent=preset_card,
        )
        self.restore_defaults_button.clicked.connect(self.restore_known_good_defaults)
        preset_actions.addWidget(self.restore_defaults_button)
        preset_actions.addStretch(1)
        preset_layout.addLayout(preset_actions)
        layout.addWidget(preset_card)

        # --------------------------------------------------------------
        # Section 3: Advanced Engine Controls
        # --------------------------------------------------------------
        adv_card = QFrame(content)
        adv_card.setProperty("surface", "subtle")
        adv_layout = QVBoxLayout(adv_card)
        adv_layout.setContentsMargins(10, 10, 10, 10)
        adv_layout.setSpacing(8)

        adv_title = JarvisLabel("Advanced Engine Controls", role="section", parent=adv_card)
        adv_layout.addWidget(adv_title)

        adv_note = JarvisLabel(
            "Changes apply immediately when idle, or automatically between turns if a response is running.",
            role="muted",
            parent=adv_card,
        )
        adv_note.setWordWrap(True)
        adv_layout.addWidget(adv_note)

        adv_form = QFormLayout()
        adv_form.setContentsMargins(0, 2, 0, 0)
        adv_form.setSpacing(6)
        adv_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        adv_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.context_spin = QSpinBox(adv_card)
        self.context_spin.setRange(1024, 32768)
        self.context_spin.setSingleStep(1024)
        self.context_spin.setAccessibleName("Context size tokens")

        self.gpu_layers_spin = QSpinBox(adv_card)
        self.gpu_layers_spin.setRange(0, 256)
        self.gpu_layers_spin.setAccessibleName("GPU offload layers")

        self.kv_k_combo = QComboBox(adv_card)
        self.kv_k_combo.addItems(["f16", "q8_0", "q4_0"])
        self.kv_k_combo.setAccessibleName("KV cache K precision")

        self.kv_v_combo = QComboBox(adv_card)
        self.kv_v_combo.addItems(["f16", "q8_0", "q4_0"])
        self.kv_v_combo.setAccessibleName("KV cache V precision")

        self.flash_attn_combo = QComboBox(adv_card)
        self.flash_attn_combo.addItems(["auto", "on", "off"])
        self.flash_attn_combo.setAccessibleName("Flash attention mode")

        self.projector_combo = QComboBox(adv_card)
        self.projector_combo.addItems(["disabled", "cpu", "gpu"])
        self.projector_combo.setAccessibleName("Vision projector placement")

        self.residency_combo = QComboBox(adv_card)
        self.residency_combo.addItems(["resident", "ondemand"])
        self.residency_combo.setAccessibleName("Model residency policy")

        self.voice_threads_spin = QSpinBox(adv_card)
        self.voice_threads_spin.setRange(1, 64)
        self.voice_threads_spin.setAccessibleName("Voice CPU threads")

        adv_form.addRow(JarvisLabel("Context tokens", role="caption", parent=adv_card), self.context_spin)
        adv_form.addRow(JarvisLabel("GPU layers", role="caption", parent=adv_card), self.gpu_layers_spin)
        adv_form.addRow(JarvisLabel("KV cache (K)", role="caption", parent=adv_card), self.kv_k_combo)
        adv_form.addRow(JarvisLabel("KV cache (V)", role="caption", parent=adv_card), self.kv_v_combo)
        adv_form.addRow(JarvisLabel("Flash attention", role="caption", parent=adv_card), self.flash_attn_combo)
        adv_form.addRow(JarvisLabel("Vision projector", role="caption", parent=adv_card), self.projector_combo)
        adv_form.addRow(JarvisLabel("Model residency", role="caption", parent=adv_card), self.residency_combo)
        adv_form.addRow(JarvisLabel("Voice threads", role="caption", parent=adv_card), self.voice_threads_spin)
        adv_layout.addLayout(adv_form)

        adv_actions = QHBoxLayout()
        adv_actions.setSpacing(8)
        self.apply_advanced_button = JarvisButton(
            "Apply Engine Settings",
            variant="secondary",
            size="sm",
            accessible_name="Apply advanced engine settings",
            parent=adv_card,
        )
        self.apply_advanced_button.clicked.connect(self.apply_advanced_settings)
        adv_actions.addWidget(self.apply_advanced_button)
        adv_actions.addStretch(1)
        adv_layout.addLayout(adv_actions)
        layout.addWidget(adv_card)

        # --------------------------------------------------------------
        # Section 4: Diagnostic Bundle Export (Phase 2B) & Recent Events
        # --------------------------------------------------------------
        diag_card = QFrame(content)
        diag_card.setProperty("surface", "subtle")
        diag_layout = QVBoxLayout(diag_card)
        diag_layout.setContentsMargins(10, 10, 10, 10)
        diag_layout.setSpacing(8)

        diag_title = JarvisLabel("Diagnostics & Export", role="section", parent=diag_card)
        diag_title.setWordWrap(True)
        diag_layout.addWidget(diag_title)

        self.redact_checkbox = QCheckBox(
            "Redact sensitive content",
            diag_card,
        )
        self.redact_checkbox.setChecked(True)
        self.redact_checkbox.setAccessibleName("Redact content in diagnostic bundle")
        self.redact_checkbox.setAccessibleDescription(
            "Redact prompts, replies, and document passages before exporting the diagnostic bundle"
        )
        diag_layout.addWidget(self.redact_checkbox)

        export_row = QHBoxLayout()
        export_row.setSpacing(8)
        self.export_bundle_button = JarvisButton(
            "Export Diagnostic Bundle",
            variant="primary",
            size="sm",
            accessible_name="Export scrubbed diagnostic bundle",
            parent=diag_card,
        )
        self.export_bundle_button.clicked.connect(self.export_scrubbed_bundle)
        export_row.addWidget(self.export_bundle_button)
        export_row.addStretch(1)
        diag_layout.addLayout(export_row)

        self.runtime_events_view = JarvisTextEdit(
            read_only=True,
            placeholder="No recent runtime errors or recovery events.",
            accessible_name="Recent runtime recovery and error events",
            parent=diag_card,
        )
        self.runtime_events_view.setMinimumHeight(110)
        self.runtime_events_view.setMaximumHeight(180)
        diag_layout.addWidget(self.runtime_events_view)
        layout.addWidget(diag_card)

        layout.addStretch(1)
        scroll.setWidget(content)

    # ------------------------------------------------------------------
    # Visibility-gated live hardware polling (zero background polling when closed)
    # ------------------------------------------------------------------
    def set_live_polling_active(self, active: bool) -> None:
        target = bool(active)
        if target == self._polling_active:
            return
        self._polling_active = target
        if target:
            self.polling_badge.setText("Live")
            self.polling_badge.setProperty("tone", "success")
            repolish(self.polling_badge)
            self.sync_from_governor()
            self.sync_from_model_registry()
            self.refresh_recent_events()
            self.refresh_hardware(sync=not self._async_probe)
            self._poll_timer.start()
        else:
            self._poll_timer.stop()
            self.polling_badge.setText("Paused")
            self.polling_badge.setProperty("tone", "neutral")
            repolish(self.polling_badge)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self.set_live_polling_active(True)

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self.set_live_polling_active(False)
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        self.set_live_polling_active(False)
        super().closeEvent(event)

    @Slot()
    def _on_poll_timeout(self) -> None:
        if not self._polling_active or not self.isVisible():
            self.set_live_polling_active(False)
            return
        self.refresh_hardware(sync=not self._async_probe)
        self.sync_from_governor()
        self.refresh_recent_events()

    def _resolve_probe_fn(self) -> Callable[[], HardwareProfile]:
        if self._probe_fn is not None:
            return self._probe_fn
        governor = self._governor_provider()
        if governor is not None and hasattr(governor, "_probe_fn"):
            return governor._probe_fn
        return probe_hardware

    def refresh_hardware(self, *, sync: bool = False) -> HardwareProfile | None:
        """Sample live hardware telemetry (runs off the GUI thread unless sync=True)."""
        probe = self._resolve_probe_fn()
        if sync:
            hw = probe()
            self._apply_probed_hardware(hw)
            return hw

        with self._probe_lock:
            if self._probe_in_flight:
                return self._last_hardware
            self._probe_in_flight = True

        def worker() -> None:
            try:
                hw = probe()
                try:
                    self._hardware_probed.emit(hw)
                except RuntimeError:
                    pass
            finally:
                with self._probe_lock:
                    self._probe_in_flight = False

        threading.Thread(target=worker, name="jarvis-hw-probe", daemon=True).start()
        return self._last_hardware

    @Slot(object)
    def _apply_probed_hardware(self, hw: HardwareProfile) -> None:
        self._last_hardware = hw
        self._probe_count += 1
        self.hw_tier_label.setText(f"{hw.hardware_tier} · {hw.preferred_backend.upper()}")
        gpu = hw.primary_gpu
        if gpu is not None:
            driver = f" (driver {gpu.driver})" if gpu.driver else ""
            self.hw_gpu_label.setText(f"{gpu.name}{driver}")
            self.hw_vram_label.setText(
                f"{_format_gib(gpu.used_mib)} used / {_format_gib(gpu.total_mib)} total · "
                f"{_format_gib(gpu.free_mib)} free"
            )
        else:
            self.hw_gpu_label.setText("No discrete GPU detected (CPU mode)")
            self.hw_vram_label.setText("0 MiB")
        self.hw_ram_label.setText(
            f"{_format_gib(hw.ram_available_mib)} available / {_format_gib(hw.ram_total_mib)} total"
        )
        self.hw_cpu_label.setText(f"{hw.cpu_count} logical threads")
        self.hw_backends_label.setText(", ".join(hw.available_backends) or "cpu")
        self.voice_threads_spin.setMaximum(max(1, hw.cpu_count))
        self.model_cpu_threads_spin.setMaximum(max(1, hw.cpu_count))
        self.update_memory_fit_estimate()
        self.hardware_refreshed.emit(hw)

    # ------------------------------------------------------------------
    # Per-Model & MoE Performance Tuner + Pre-Load Memory-Fit Estimator
    # ------------------------------------------------------------------
    def _effective_hardware(self) -> HardwareProfile | None:
        if self._last_hardware is not None:
            return self._last_hardware
        governor = self._governor_provider()
        if governor is not None:
            return governor.hardware
        registry = self._model_registry_provider() if self._model_registry_provider else None
        if registry is not None:
            return registry.hardware
        return None

    def sync_from_model_registry(self, *, select_model_id: str | None = None) -> None:
        """Populate per-model selector and controls from ModelRegistry without restarting backend."""
        registry = self._model_registry_provider() if self._model_registry_provider else None
        if registry is None:
            self.model_tuner_card.setVisible(False)
            return
        self.model_tuner_card.setVisible(True)
        profiles = registry.list_profiles()
        current_selected = select_model_id or self.tuner_model_combo.currentData() or registry.active_model_id

        self._syncing_model_controls = True
        try:
            self.tuner_model_combo.clear()
            selected_idx = 0
            for idx, prof in enumerate(profiles):
                suffix = " (Active)" if prof.id == registry.active_model_id else ""
                self.tuner_model_combo.addItem(f"{prof.name}{suffix}", prof.id)
                if prof.id == current_selected:
                    selected_idx = idx
            if self.tuner_model_combo.count() > 0:
                self.tuner_model_combo.setCurrentIndex(selected_idx)
        finally:
            self._syncing_model_controls = False

        self._load_selected_model_into_controls()

    @Slot(int)
    def _on_tuner_model_changed(self, _index: int) -> None:
        if self._syncing_model_controls:
            return
        self._load_selected_model_into_controls()

    def _selected_model_profile(self) -> ModelProfile | None:
        registry = self._model_registry_provider() if self._model_registry_provider else None
        if registry is None:
            return None
        model_id = self.tuner_model_combo.currentData()
        if not model_id:
            return registry.active_profile
        return registry.get(str(model_id)) or registry.active_profile

    def _load_selected_model_into_controls(self) -> None:
        profile = self._selected_model_profile()
        if profile is None:
            return
        hw = self._effective_hardware()
        max_threads = max(1, hw.cpu_count) if hw is not None else 64
        t = profile.tuning

        self._syncing_model_controls = True
        try:
            arch = (
                f"MoE ({profile.total_params_b:g}B total / {profile.active_params_b:g}B active)"
                if profile.is_moe
                else f"Dense ({profile.total_params_b:g}B)"
            )
            caps = profile.capabilities
            cap_list = [
                name
                for name, enabled in (
                    ("Vision", caps.vision),
                    ("Audio", caps.audio),
                    ("Tools", caps.tool_calling),
                    ("Thinking", caps.thinking_mode),
                )
                if enabled
            ]
            self.tuner_model_meta_label.setText(
                f"{arch} · {', '.join(cap_list) or 'Text-only'} · {profile.gguf_path}"
            )

            self.model_gpu_layers_spin.setValue(max(0, min(256, t.gpu_layers)))
            self.moe_cpu_offload_all_check.setEnabled(profile.is_moe)
            self.moe_cpu_offload_all_check.setChecked(profile.is_moe and t.moe_cpu_offload_all)

            moe_max = max(0, profile.moe_layers or profile.total_layers) if profile.is_moe else 0
            self.moe_cpu_offload_layers_spin.setRange(0, moe_max)
            self.moe_cpu_offload_layers_spin.setValue(
                max(0, min(moe_max, t.moe_cpu_offload_layers)) if profile.is_moe else 0
            )
            self.moe_cpu_offload_layers_spin.setEnabled(profile.is_moe and not t.moe_cpu_offload_all)

            has_mmproj = bool(profile.mmproj_path and profile.capabilities.vision)
            self.model_mmproj_combo.setEnabled(has_mmproj)
            self._set_combo_text(self.model_mmproj_combo, t.mmproj_placement if has_mmproj else "disabled")

            self.model_context_spin.setRange(512, max(1024, profile.max_context_limit))
            self.model_context_spin.setValue(max(512, min(profile.max_context_limit, t.context_length)))
            self._set_combo_text(self.model_kv_k_combo, t.kv_cache_k)
            self._set_combo_text(self.model_kv_v_combo, t.kv_cache_v)
            self._set_combo_text(self.model_flash_attn_combo, t.flash_attn)
            self.model_batch_spin.setValue(max(32, min(8192, t.batch_size)))
            self.model_ubatch_spin.setValue(max(32, min(t.batch_size, t.ubatch_size)))
            self.model_cpu_threads_spin.setRange(1, max_threads)
            self.model_cpu_threads_spin.setValue(max(1, min(max_threads, t.cpu_threads)))
            self.model_mmap_check.setChecked(bool(t.use_mmap))
            self.model_thinking_check.setEnabled(bool(profile.capabilities.thinking_mode))
            self.model_thinking_check.setChecked(bool(profile.capabilities.thinking_mode and t.thinking_enabled))
        finally:
            self._syncing_model_controls = False

        self.update_memory_fit_estimate()

    @Slot(bool)
    def _on_moe_all_toggled(self, checked: bool) -> None:
        profile = self._selected_model_profile()
        is_moe = bool(profile and profile.is_moe)
        self.moe_cpu_offload_layers_spin.setEnabled(is_moe and not checked)
        self._on_model_tuning_control_changed()

    def _on_model_tuning_control_changed(self, *_args: Any) -> None:
        if self._syncing_model_controls:
            return
        # Keep ubatch <= batch without triggering backend reload.
        if self.model_ubatch_spin.value() > self.model_batch_spin.value():
            self._syncing_model_controls = True
            try:
                self.model_ubatch_spin.setValue(self.model_batch_spin.value())
            finally:
                self._syncing_model_controls = False
        self.update_memory_fit_estimate()

    def current_tuner_config(self) -> ModelTuningConfig | None:
        profile = self._selected_model_profile()
        if profile is None:
            return None
        batch = int(self.model_batch_spin.value())
        ubatch = min(batch, int(self.model_ubatch_spin.value()))
        return ModelTuningConfig(
            gpu_layers=int(self.model_gpu_layers_spin.value()),
            moe_cpu_offload_all=bool(profile.is_moe and self.moe_cpu_offload_all_check.isChecked()),
            moe_cpu_offload_layers=(
                0
                if (not profile.is_moe or self.moe_cpu_offload_all_check.isChecked())
                else int(self.moe_cpu_offload_layers_spin.value())
            ),
            moe_override_mode=profile.tuning.moe_override_mode,
            mmproj_placement=(
                self.model_mmproj_combo.currentText()
                if (profile.mmproj_path and profile.capabilities.vision)
                else "disabled"
            ),
            context_length=int(self.model_context_spin.value()),
            kv_cache_k=self.model_kv_k_combo.currentText(),
            kv_cache_v=self.model_kv_v_combo.currentText(),
            flash_attn=self.model_flash_attn_combo.currentText(),
            batch_size=batch,
            ubatch_size=ubatch,
            cpu_threads=int(self.model_cpu_threads_spin.value()),
            use_mmap=bool(self.model_mmap_check.isChecked()),
            thinking_enabled=bool(profile.capabilities.thinking_mode and self.model_thinking_check.isChecked()),
        )

    def update_memory_fit_estimate(self) -> MemoryFitEstimate | None:
        """Recompute pre-load VRAM/RAM fit estimate against live probed headroom (never reloads backend)."""
        profile = self._selected_model_profile()
        hw = self._effective_hardware()
        tuning = self.current_tuner_config()
        if profile is None or hw is None or tuning is None:
            return None

        fit = estimate_memory_fit(profile, hw, tuning=tuning)
        self._last_memory_fit = fit
        self.memory_fit_summary_label.setText(fit.summary_text())

        if fit.overall_status == "oom_risk":
            self.memory_fit_badge.setText("OOM Risk")
            self.memory_fit_badge.setProperty("tone", "danger")
        elif fit.overall_status == "warning":
            self.memory_fit_badge.setText("Tight / Swap Risk")
            self.memory_fit_badge.setProperty("tone", "warning")
        else:
            self.memory_fit_badge.setText("Fits")
            self.memory_fit_badge.setProperty("tone", "success")
        repolish(self.memory_fit_badge)

        if fit.warnings:
            self.memory_fit_warning_label.setText(" · ".join(fit.warnings))
            self.memory_fit_warning_label.setVisible(True)
        else:
            self.memory_fit_warning_label.setText("")
            self.memory_fit_warning_label.setVisible(False)

        self.memory_fit_updated.emit(fit)
        return fit

    def apply_and_reload_model_tuning(self) -> SwitchDecision | None:
        """Explicitly persist the selected model's tuning and safely reload/switch the backend."""
        profile = self._selected_model_profile()
        tuning = self.current_tuner_config()
        switcher = self._model_switcher_provider() if self._model_switcher_provider else None
        if profile is None or tuning is None or switcher is None:
            return None
        try:
            decision = switcher.apply_tuning_and_reload(
                profile.id,
                tuning,
                reason="diagnostics_ui_apply_reload",
            )
        except JarvisError as exc:
            self._show_banner(str(exc), tone="danger")
            return None

        self.sync_from_model_registry(select_model_id=decision.active_model_id)
        if self._on_model_switched is not None:
            self._on_model_switched(decision)

        if decision.status == "queued":
            self._show_banner(
                f"Saved tuning for {profile.name} — reload queued until the active turn finishes.",
                tone="info",
            )
        elif decision.status in {"refused", "rolled_back", "failed"}:
            msg = decision.error.user_message if decision.error else f"Failed to reload {profile.name}; rolled back."
            if not getattr(decision, "model_loaded", True) and "No model is loaded" not in msg:
                msg += " No model is loaded."
            self._show_banner(msg, tone="danger")
        elif decision.status in {"switched", "reloaded"}:
            self._show_banner(f"Applied tuning and reloaded {profile.name}.", tone="success")
        else:
            self._show_banner(f"Model {profile.name} is active.", tone="info")

        self.model_tuning_applied.emit(decision)
        return decision

    def reset_selected_model_defaults(self) -> ModelProfile | None:
        """Reset the selected model's tuning parameters to hardware-derived known-good defaults."""
        profile = self._selected_model_profile()
        registry = self._model_registry_provider() if self._model_registry_provider else None
        if profile is None or registry is None:
            return None
        try:
            reset_profile = registry.reset_profile_to_defaults(
                profile.id,
                hardware=self._effective_hardware(),
            )
        except JarvisError as exc:
            self._show_banner(str(exc), tone="danger")
            return None

        self.sync_from_model_registry(select_model_id=reset_profile.id)
        self._show_banner(
            f"Reset {reset_profile.name} to known-good defaults. Click Apply & Reload to activate.",
            tone="info",
        )
        self.model_defaults_reset.emit(reset_profile)
        return reset_profile

    # ------------------------------------------------------------------
    # Governor synchronization, presets, advanced tuning, restore defaults
    # ------------------------------------------------------------------
    def sync_from_governor(self) -> None:
        """Refresh preset list and advanced engine control values from the ResourceGovernor."""
        governor = self._governor_provider()
        if governor is None:
            self.active_profile_label.setText("Resource Governor not configured.")
            self.apply_preset_button.setEnabled(False)
            self.apply_advanced_button.setEnabled(False)
            self.restore_defaults_button.setEnabled(False)
            return

        self.apply_preset_button.setEnabled(True)
        self.apply_advanced_button.setEnabled(True)
        self.restore_defaults_button.setEnabled(True)

        active = governor.active_profile
        pending = governor.pending_profile
        validated = governor.validated_profiles()

        self._syncing_controls = True
        try:
            self.preset_combo.clear()
            selected_idx = 0
            base_active_id = active.id[:-len(":custom")] if active.id.endswith(":custom") else active.id
            for idx, profile in enumerate(validated):
                self.preset_combo.addItem(profile.label, profile.id)
                if profile.id == base_active_id:
                    selected_idx = idx
            if self.preset_combo.count() > 0:
                self.preset_combo.setCurrentIndex(selected_idx)

            shown = pending or active
            self.context_spin.setValue(max(1024, min(32768, shown.context_size)))
            self.gpu_layers_spin.setValue(max(0, min(256, shown.gpu_layers)))
            self._set_combo_text(self.kv_k_combo, shown.kv_cache_k)
            self._set_combo_text(self.kv_v_combo, shown.kv_cache_v)
            self._set_combo_text(self.flash_attn_combo, shown.flash_attn)
            self._set_combo_text(self.projector_combo, shown.vision_projector_placement)
            self._set_combo_text(self.residency_combo, shown.model_residency)
            self.voice_threads_spin.setValue(max(1, min(self.voice_threads_spin.maximum(), shown.voice_cpu_threads)))
        finally:
            self._syncing_controls = False

        self.active_profile_label.setText(
            f"Active: {active.label}\n"
            f"ID: {active.id} · {active.quant} · {active.context_size} ctx · "
            f"{active.gpu_layers} GPU layers · KV {active.kv_cache_k}/{active.kv_cache_v} · FA {active.flash_attn}"
        )

        if governor.is_custom_override:
            self.profile_state_badge.setText("Custom")
            self.profile_state_badge.setProperty("tone", "warning")
        elif pending is not None:
            self.profile_state_badge.setText("Deferred")
            self.profile_state_badge.setProperty("tone", "accent")
        else:
            self.profile_state_badge.setText("Validated")
            self.profile_state_badge.setProperty("tone", "success")
        repolish(self.profile_state_badge)

        if pending is not None:
            self.pending_profile_label.setText(
                f"Pending between turns: {pending.label} ({pending.id}) — will apply automatically once the active turn finishes."
            )
            self.pending_profile_label.setVisible(True)
        else:
            self.pending_profile_label.setVisible(False)

    @staticmethod
    def _set_combo_text(combo: QComboBox, value: str) -> None:
        idx = combo.findText(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _show_banner(self, message: str, *, tone: str = "info") -> None:
        self.status_banner.set_message(message, tone=tone)
        self.status_banner.setVisible(True)

    def _notify_applied_if_idle(self, decision: GovernorDecision, governor: ResourceGovernor) -> None:
        if decision.status in {"applied", "fallback_applied"}:
            runtime = self._runtime_provider() if self._runtime_provider else None
            governor.apply_to_runtime(runtime)
            if self._on_profile_applied is not None:
                self._on_profile_applied(governor.active_profile)

    def apply_selected_preset(self) -> GovernorDecision | None:
        governor = self._governor_provider()
        if governor is None:
            return None
        profile_id = self.preset_combo.currentData()
        if not profile_id:
            return None
        try:
            decision = governor.select_preset(str(profile_id), reason="diagnostics_ui_preset")
        except JarvisError as exc:
            self._show_banner(str(exc), tone="danger")
            return None
        self._notify_applied_if_idle(decision, governor)
        self.sync_from_governor()
        if decision.status == "deferred":
            self._show_banner(
                f"Preset '{decision.target_profile_id}' queued — will apply automatically between turns.",
                tone="info",
            )
        elif decision.status == "applied":
            self._show_banner(f"Applied preset '{decision.active_profile_id}'.", tone="success")
        else:
            self._show_banner(f"Preset '{decision.active_profile_id}' is already active.", tone="info")
        self.preset_changed.emit(decision)
        return decision

    def apply_advanced_settings(self) -> GovernorDecision | None:
        governor = self._governor_provider()
        if governor is None:
            return None
        try:
            decision = governor.apply_advanced_overrides(
                context_size=int(self.context_spin.value()),
                gpu_layers=int(self.gpu_layers_spin.value()),
                kv_cache_k=self.kv_k_combo.currentText(),
                kv_cache_v=self.kv_v_combo.currentText(),
                flash_attn=self.flash_attn_combo.currentText(),
                vision_projector_placement=self.projector_combo.currentText(),
                model_residency=self.residency_combo.currentText(),
                voice_cpu_threads=int(self.voice_threads_spin.value()),
                reason="diagnostics_ui_advanced",
            )
        except JarvisError as exc:
            self._show_banner(str(exc), tone="danger")
            return None
        self._notify_applied_if_idle(decision, governor)
        self.sync_from_governor()
        if decision.status == "deferred":
            self._show_banner(
                "Advanced engine settings queued — will apply automatically between turns.",
                tone="info",
            )
        elif decision.status == "applied":
            self._show_banner("Applied advanced engine settings.", tone="success")
        else:
            self._show_banner("Advanced engine settings unchanged.", tone="info")
        self.advanced_settings_applied.emit(decision)
        return decision

    def restore_known_good_defaults(self) -> GovernorDecision | None:
        """One-click Restore Known-Good Defaults action."""
        governor = self._governor_provider()
        if governor is None:
            return None
        try:
            decision = governor.restore_known_good_defaults(
                reprobe=False,
                reason="diagnostics_ui_restore_defaults",
            )
        except JarvisError as exc:
            self._show_banner(str(exc), tone="danger")
            return None
        self._notify_applied_if_idle(decision, governor)
        self.sync_from_governor()
        if decision.status == "deferred":
            self._show_banner(
                f"Known-good defaults ('{decision.target_profile_id}') queued — will apply between turns.",
                tone="info",
            )
        else:
            self._show_banner(
                f"Restored known-good defaults ('{decision.active_profile_id}').",
                tone="success",
            )
        self.defaults_restored.emit(decision)
        return decision

    # ------------------------------------------------------------------
    # Recent errors/recovery log & Phase 2B scrubbed diagnostic bundle export
    # ------------------------------------------------------------------
    def refresh_recent_events(self) -> None:
        state = self._state_provider()
        lines: list[str] = []
        if state is not None:
            try:
                errors = state.error_events(limit=8)
                for row in errors:
                    code = row.get("code", "error")
                    msg = row.get("message", "")
                    ts = row.get("created_at", "")
                    lines.append(f"[{ts}] {code}: {msg}".strip())
            except Exception:
                pass
        governor = self._governor_provider()
        if governor is not None and governor.history:
            if lines:
                lines.append("")
            lines.append("Recent Governor transitions:")
            for dec in governor.history[-5:]:
                lines.append(
                    f"- {dec.status}: {dec.previous_profile_id} -> {dec.target_profile_id} ({dec.reason})"
                )
        self.runtime_events_view.setPlainText("\n".join(lines))

    def export_scrubbed_bundle(self, output_path: Path | None = None) -> DiagnosticBundleReport | None:
        """Trigger the Phase 2B scrubbed diagnostic bundle export."""
        config = self._config_provider()
        state = self._state_provider()
        governor = self._governor_provider()
        recovery_report = self._recovery_report_provider() if self._recovery_report_provider else None

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        default_dir = Path(config.state_dir) if config is not None else Path.cwd()
        suggested = default_dir / f"jarvis-diagnostics-{stamp}.zip"

        target = output_path
        if target is None:
            if self._export_path_provider is not None:
                target = self._export_path_provider(suggested)
            else:
                chosen, _ = QFileDialog.getSaveFileName(
                    self,
                    "Export Scrubbed Diagnostic Bundle",
                    str(suggested),
                    "Diagnostic Bundle (*.zip)",
                )
                target = Path(chosen) if chosen else None

        if target is None:
            return None

        try:
            report = export_diagnostic_bundle(
                Path(target),
                config=config,
                state=state,
                recovery_report=recovery_report,
                governor=governor,
                redact_content=bool(self.redact_checkbox.isChecked()),
            )
        except Exception as exc:
            self._show_banner(f"Diagnostic bundle export failed: {exc}", tone="danger")
            return None

        self._last_export_report = report
        self._show_banner(
            f"Exported scrubbed diagnostic bundle ({len(report.files)} files, {report.bytes_written:,} bytes) "
            f"to {report.output_path.name}.",
            tone="success",
        )
        self.diagnostic_bundle_exported.emit(report)
        return report

    @Slot(object)
    def apply_tokens(self, _tokens: ThemeTokens) -> None:
        repolish(self)
