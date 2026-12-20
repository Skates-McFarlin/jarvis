"""Global application state and telemetry view-model for the Jarvis QML shell."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Property, QObject, QTimer, Signal, Slot
from PySide6.QtQml import QmlElement, QmlSingleton

from ..app_context import ShellContext
from ..config import VALID_HARNESS_OVERRIDES
from ..model_registry import ModelTuningConfig, infer_model_source
from ..model_server import autoload_active_model, shared_server_stopped
from ..model_switcher import NoOpBackendLifecycle, SubprocessLlamaLifecycle
from .window_layout import ARTIFACTS_RANGE, DRAWER_RANGE, SIDEBAR_RANGE, WindowLayoutStore, clamp_width

QML_IMPORT_NAME = "Jarvis.Bridge"
QML_IMPORT_MAJOR_VERSION = 1

_LAYOUT_MODES = ("compact", "standard", "expanded")
_THEME_MODES = ("dark", "light", "high_contrast")
_WORKSPACE_TABS = ("knowledge", "memory", "tasks", "artifacts", "diagnostics")


def format_relative_time(iso_ts: str) -> str:
    """Format an ISO-8601 timestamp into a compact human-readable relative label."""
    if not iso_ts:
        return "Never"
    from datetime import datetime, timezone

    raw = iso_ts.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta_s = max(0, int((datetime.now(timezone.utc) - dt).total_seconds()))
    except ValueError:
        return raw[:16]
    if delta_s < 10:
        return "just now"
    if delta_s < 60:
        return f"{delta_s}s ago"
    mins = delta_s // 60
    if mins < 60:
        return f"{mins}m ago"
    hours = mins // 60
    if hours < 24:
        return f"{hours}h ago"
    days = hours // 24
    return f"{days}d ago"


def format_tokens_short(tokens: int) -> str:
    if tokens >= 1000:
        return f"{tokens / 1000.0:.1f}k"
    return str(tokens)


# Context sizes offered by the context pill, capped at each model's own limit.
_CONTEXT_SIZES = (4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072)


@QmlElement
@QmlSingleton
class AppState(QObject):
    """Global QML singleton exposing shell layout, theme, status, and live telemetry."""

    layoutModeChanged = Signal()
    sidebarOpenChanged = Signal()
    drawerOpenChanged = Signal()
    activeWorkspaceTabChanged = Signal()
    themeModeChanged = Signal()
    windowTitleChanged = Signal()
    projectNameChanged = Signal()
    runtimeStatusChanged = Signal()
    telemetryChanged = Signal()
    activeModelTuningChanged = Signal()
    contextBudgetChanged = Signal()
    bannerChanged = Signal()
    panelWidthsChanged = Signal()
    modelSwitchingChanged = Signal()
    harnessTierChanged = Signal()

    # Internal thread-safe bridge for background model downloads
    _downloadStateUpdated = Signal(object)
    # Carries (report, result, error) from the model switch worker back to the GUI thread
    _modelSwitchFinished = Signal(object)
    # A headless run closed the server this window shared
    _sharedServerStopped = Signal()

    def __init__(self, context: ShellContext | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._layout_mode: str = "standard"
        self._sidebar_open: bool = True
        self._drawer_open: bool = False
        self._active_workspace_tab: str = "knowledge"
        self._theme_mode: str = "dark"
        self._window_title: str = "Jarvis"
        self._project_name: str = context.config.project if context is not None else "default"

        # Runtime status
        self._runtime_status: str = "ready"
        self._runtime_status_label: str = "Ready"
        self._runtime_status_detail: str = ""
        self._is_streaming: bool = False
        self._background_run_ids: set[str] = set()

        # Banner / toast notification
        self._banner_text: str = ""
        self._banner_tone: str = "info"

        # Model & Hardware telemetry
        self._active_model_id: str = ""
        self._pending_model_id: str = ""
        self._model_switch_run_id: str = ""
        self._available_models: list[dict[str, Any]] = []
        self._active_model_tuning: dict[str, Any] = {}
        self._model_name: str = ""
        self._quantization: str = ""
        self._vram_used_gb: float = 0.0
        self._vram_total_gb: float = 0.0
        self._tokens_per_sec: float = 0.0
        self._stream_start_ts: float = 0.0
        self._stream_chars: int = 0
        self._harness_tier: str = "compact"
        self._harness_override: str = "auto"

        # Context Meter telemetry
        self._context_used_tokens: int = 0
        self._context_max_tokens: int = 8192
        self._context_breakdown: dict[str, int] = {
            "system": 0,
            "objective": 0,
            "knowledge": 0,
            "history": 0,
        }

        # Side panel widths the user dragged, remembered between launches
        state_dir = getattr(getattr(context, "config", None), "state_dir", None)
        self.window_layout = WindowLayoutStore(state_dir)
        self._sidebar_width = clamp_width(self.window_layout.get("sidebar_width"), SIDEBAR_RANGE, 264)
        self._drawer_width = clamp_width(self.window_layout.get("drawer_width"), DRAWER_RANGE, 340)
        # Diffs and tables need more room than the other panels, so that pane keeps its own width.
        self._artifacts_width = clamp_width(self.window_layout.get("artifacts_width"), ARTIFACTS_RANGE, 560)

        self._banner_timer = QTimer(self)
        self._banner_timer.setSingleShot(True)
        self._banner_timer.setInterval(4000)
        self._banner_timer.timeout.connect(self.clearBanner)

        self._downloadStateUpdated.connect(self._on_download_state_updated)
        self._modelSwitchFinished.connect(self._on_model_switch_finished)
        self._sharedServerStopped.connect(self.load_active_model)

        if context is not None:
            self._wire_context(context)

    def _wire_context(self, context: ShellContext) -> None:
        self._project_name = str(context.config.project or "default")
        self._context_max_tokens = int(getattr(context.config, "context", 8192) or 8192)
        downloader = getattr(context, "model_downloader", None)
        if downloader is not None:
            downloader._on_state_changed = lambda st: self._downloadStateUpdated.emit(st)
        self._refresh_hardware_telemetry()

        adapter = context.adapter
        adapter.run_started.connect(self._on_run_started)
        adapter.phase_changed.connect(self._on_phase_changed)
        adapter.token_delta.connect(self._on_token_delta)
        adapter.run_completed.connect(self._on_run_completed)
        adapter.run_canceled.connect(self._on_run_canceled)
        adapter.run_error.connect(self._on_run_error)
        adapter.permission_requested.connect(self._on_permission_requested)
        adapter.permission_resolved.connect(self._on_permission_resolved)
        if hasattr(adapter, "context_budget_updated"):
            adapter.context_budget_updated.connect(self._on_context_budget_updated)

    def _refresh_hardware_telemetry(self) -> None:
        if self._context is None:
            return
        cfg = self._context.config
        registry = getattr(self._context, "model_registry", None)
        switcher = getattr(self._context, "model_switcher", None)
        downloader = getattr(self._context, "model_downloader", None)
        gov = self._context.governor

        if registry is not None:
            try:
                active = registry.active_profile
                self._active_model_id = str(active.id)
                self._model_name = str(active.name)
                running = getattr(switcher, "running_profile", None)
                if running is None or running.id != active.id:
                    running = active
                self._context_max_tokens = int(getattr(running.tuning, "context_length", 8192) or 8192)
                self._quantization = str(active.quant)
                self._harness_override = str(
                    getattr(registry, "harness_override", getattr(cfg, "harness_override", "auto")) or "auto"
                )
                if switcher is not None and getattr(switcher, "active_harness", None) is not None:
                    self._harness_tier = str(switcher.active_harness.tier)
                elif hasattr(registry, "active_harness_tier"):
                    self._harness_tier = str(registry.active_harness_tier())
                else:
                    self._harness_tier = str(getattr(cfg, "active_harness_tier", "compact") or "compact")
                self._active_model_tuning = self._build_tuning_dict(registry, active)
                self._pending_model_id = str(switcher.pending_model_id or "") if switcher is not None else ""
                ready_models: list[dict[str, Any]] = []
                catalog_models: list[dict[str, Any]] = []
                for prof in registry.list_profiles():
                    caps = prof.effective_capabilities()
                    fit_label = ""
                    fit_level = "ok"
                    try:
                        fit = registry.estimate_fit(prof.id)
                        fit_label = fit.summary_text()
                        fit_level = str(getattr(fit, "overall_status", "ok") or "ok")
                    except Exception:
                        pass
                    gguf_path, mmproj_path = registry.resolve_local_files(prof.id)
                    downloaded = bool(gguf_path is not None and gguf_path.is_file())
                    source_label = infer_model_source(gguf_path)
                    if downloaded and gguf_path is not None:
                        try:
                            total_bytes = gguf_path.stat().st_size
                            if mmproj_path is not None and mmproj_path.is_file():
                                total_bytes += mmproj_path.stat().st_size
                            size_label = f"{total_bytes / (1024 ** 3):.1f} GB"
                        except OSError:
                            size_label = f"~{prof.estimated_weights_mib / 1024.0:.1f} GB"
                    else:
                        est_mib = prof.estimated_weights_mib + (
                            prof.estimated_mmproj_mib if prof.capabilities.vision else 0
                        )
                        size_label = f"~{est_mib / 1024.0:.1f} GB"
                    dl_state = downloader.get_state(prof.id) if downloader is not None else None
                    downloading = bool(dl_state is not None and dl_state.status == "downloading")
                    item = {
                        "id": str(prof.id),
                        "name": str(prof.name),
                        "architecture": "MoE" if prof.is_moe else "Dense",
                        "contextLength": int(getattr(prof.tuning, "context_length", 4096) or 4096),
                        "vision": bool(caps.vision),
                        "thinking": bool(caps.thinking_mode),
                        "active": prof.id == active.id,
                        "pending": bool(self._pending_model_id and prof.id == self._pending_model_id),
                        "description": str(prof.description or ""),
                        "fitLabel": fit_label,
                        "fitLevel": fit_level,
                        "downloaded": downloaded,
                        "sourceLabel": source_label,
                        "sizeLabel": size_label,
                        "downloadable": bool(prof.download_repo and prof.download_gguf_file),
                        "downloading": downloading,
                        "downloadProgress": float(dl_state.progress) if downloading and dl_state is not None else 0.0,
                        "downloadDetail": dl_state.detail_text if dl_state is not None else "",
                        "harnessTier": str(getattr(prof, "harness_tier", "compact") or "compact"),
                    }
                    if downloaded:
                        ready_models.append(item)
                    else:
                        catalog_models.append(item)
                self._available_models = ready_models + catalog_models
            except Exception:
                self._model_name = str(getattr(cfg, "model", "") or "")
        else:
            self._model_name = str(getattr(cfg, "model", "") or "")
            self._harness_override = str(getattr(cfg, "harness_override", "auto") or "auto")
            self._harness_tier = str(getattr(cfg, "active_harness_tier", "compact") or "compact")

        if gov is not None:
            profile = getattr(gov, "active_profile", None)
            if profile is not None:
                if registry is None:
                    self._quantization = str(getattr(profile, "quant", "") or "")
                    self._context_max_tokens = int(getattr(profile, "context_size", 4096) or 4096)
            hw = getattr(gov, "hardware", None)
            if hw is not None:
                total_mib = float(getattr(hw, "total_vram_mib", 0) or 0)
                free_mib = float(getattr(hw, "free_vram_mib", 0) or 0)
                self._vram_total_gb = round(total_mib / 1024.0, 1)
                self._vram_used_gb = round(max(0.0, total_mib - free_mib) / 1024.0, 1)
        self.telemetryChanged.emit()
        self.activeModelTuningChanged.emit()
        self.contextBudgetChanged.emit()
        self.harnessTierChanged.emit()

    def _build_tuning_dict(self, registry: Any, profile: Any) -> dict[str, Any]:
        t = profile.tuning
        caps = profile.effective_capabilities()
        hw = getattr(registry, "hardware", None)
        max_threads = max(1, int(getattr(hw, "cpu_count", 16) or 16))
        fit_summary = ""
        fit_status = "ok"
        est_vram = 0
        est_ram = 0
        try:
            fit = registry.estimate_fit(profile.id)
            fit_summary = fit.summary_text()
            fit_status = str(getattr(fit, "overall_status", "ok") or "ok")
            est_vram = int(getattr(fit, "total_vram_mib", 0) or 0)
            est_ram = int(getattr(fit, "total_ram_mib", 0) or 0)
        except Exception:
            pass
        return {
            "modelId": str(profile.id),
            "modelName": str(profile.name),
            "isMoe": bool(profile.is_moe),
            "totalLayers": int(getattr(profile, "total_layers", 36) or 36),
            "moeLayers": int(getattr(profile, "moe_layers", 0) or 0),
            "maxContextLimit": int(getattr(profile, "max_context_limit", 32768) or 32768),
            "hasVision": bool(caps.vision),
            "hasThinking": bool(caps.thinking_mode),
            "maxCpuThreads": max_threads,
            "gpuLayers": int(t.gpu_layers),
            "moeCpuOffloadAll": bool(t.moe_cpu_offload_all),
            "moeCpuOffloadLayers": int(t.moe_cpu_offload_layers),
            "moeOverrideMode": str(t.moe_override_mode or "flag"),
            "contextLength": int(t.context_length),
            "kvCacheK": str(t.kv_cache_k or "q8_0"),
            "kvCacheV": str(t.kv_cache_v or "q8_0"),
            "flashAttn": str(t.flash_attn or "auto"),
            "mmprojPlacement": str(t.mmproj_placement or "disabled"),
            "batchSize": int(t.batch_size),
            "ubatchSize": int(t.ubatch_size),
            "cpuThreads": int(t.cpu_threads),
            "useMmap": bool(t.use_mmap),
            "thinkingEnabled": bool(t.thinking_enabled),
            "fitSummary": fit_summary,
            "fitStatus": fit_status,
            "estimatedVramMib": est_vram,
            "estimatedRamMib": est_ram,
            "harnessTier": str(getattr(profile, "harness_tier", "compact") or "compact"),
            "effectiveHarness": self._harness_tier,
            "harnessOverride": self._harness_override,
        }

    def _tuning_from_map(self, base: ModelTuningConfig, raw: dict[str, Any]) -> ModelTuningConfig:
        batch = int(raw.get("batchSize", base.batch_size))
        ubatch = min(batch, int(raw.get("ubatchSize", base.ubatch_size)))
        return ModelTuningConfig(
            gpu_layers=int(raw.get("gpuLayers", base.gpu_layers)),
            moe_cpu_offload_all=bool(raw.get("moeCpuOffloadAll", base.moe_cpu_offload_all)),
            moe_cpu_offload_layers=int(raw.get("moeCpuOffloadLayers", base.moe_cpu_offload_layers)),
            moe_override_mode=str(raw.get("moeOverrideMode", base.moe_override_mode) or "flag"),
            mmproj_placement=str(raw.get("mmprojPlacement", base.mmproj_placement) or "disabled"),
            context_length=int(raw.get("contextLength", base.context_length)),
            kv_cache_k=str(raw.get("kvCacheK", base.kv_cache_k) or "q8_0"),
            kv_cache_v=str(raw.get("kvCacheV", base.kv_cache_v) or "q8_0"),
            flash_attn=str(raw.get("flashAttn", base.flash_attn) or "auto"),
            batch_size=batch,
            ubatch_size=ubatch,
            cpu_threads=int(raw.get("cpuThreads", base.cpu_threads)),
            use_mmap=bool(raw.get("useMmap", base.use_mmap)),
            thinking_enabled=bool(raw.get("thinkingEnabled", base.thinking_enabled)),
            harness_override=str(raw.get("harnessOverride", base.harness_override) or "auto"),
        )

    def _drain_pending_model_switch(self) -> None:
        if self._context is None:
            return
        switcher = getattr(self._context, "model_switcher", None)
        if (
            switcher is None
            or self._model_switch_run_id
            or switcher.is_turn_active
            or not switcher.pending_model_id
        ):
            return

        def report(decision: Any, error: Exception | None) -> None:
            if error is not None:
                self.showBanner(f"Model switch failed: {error}", "danger")
            elif decision is not None and decision.status in ("switched", "reloaded"):
                self.showBanner(f"Switched model to {self._model_display_name(decision.active_model_id)}", "info")
            elif decision is not None and decision.error is not None:
                self.showBanner(decision.error.user_message, "danger")

        self._start_model_switch(switcher.apply_pending_if_idle, report, quiet_if_busy=True)

    def _model_display_name(self, model_id: str) -> str:
        reg = getattr(self._context, "model_registry", None) if self._context is not None else None
        prof = reg.get(model_id) if reg is not None else None
        return prof.name if prof is not None else model_id

    def _switch_failure_text(self, decision: Any) -> str:
        active_name = self._model_display_name(decision.active_model_id)
        text = (
            decision.error.user_message
            if decision.error is not None and getattr(decision.error, "user_message", "")
            else f"Failed to load {self._model_display_name(decision.target_model_id)}; kept {active_name}"
        )
        if not getattr(decision, "model_loaded", True) and "No model is loaded" not in text:
            text += f" No model is loaded. Choose {active_name} again to retry."
        return text

    @Slot()
    def load_active_model(self) -> None:
        """Load the model this window uses, or share the server that already runs it."""
        switcher = getattr(self._context, "model_switcher", None)
        registry = getattr(self._context, "model_registry", None)
        lifecycle = getattr(switcher, "_lifecycle", None)
        if registry is None or not isinstance(lifecycle, SubprocessLlamaLifecycle):
            return

        def report(decision: Any, error: Exception | None) -> None:
            if error is not None:
                self.showBanner(f"Could not load the model: {error}", "danger")
            elif decision is not None and decision.status in ("refused", "rolled_back", "failed"):
                self.showBanner(self._switch_failure_text(decision), "danger")

        self._start_model_switch(lambda: autoload_active_model(lifecycle, registry, switcher), report,
                                 quiet_if_busy=True)

    def reclaim_model(self) -> None:
        """Load the model after a headless run whose server this window shared has ended."""
        switcher = getattr(self._context, "model_switcher", None)
        lifecycle = getattr(switcher, "_lifecycle", None)
        if not isinstance(lifecycle, SubprocessLlamaLifecycle):
            return

        def wait() -> None:
            # Messages still work until that server stops, and it may be one that keeps running.
            if shared_server_stopped(lifecycle, switcher):
                try:
                    self._sharedServerStopped.emit()
                except RuntimeError:
                    pass  # The window has closed.

        threading.Thread(target=wait, name="jarvis-reclaim-model", daemon=True).start()

    def _start_model_switch(
        self,
        call: Callable[[], Any],
        report: Callable[[Any, Exception | None], None],
        *,
        quiet_if_busy: bool = False,
    ) -> bool:
        """Run a model switch on a runtime worker so the window stays responsive while the model loads.

        The worker hands its result back through _modelSwitchFinished, which Qt queues to the GUI thread,
        where report() shows the outcome.
        """
        if self._context is None:
            return False
        if self._model_switch_run_id:
            if not quiet_if_busy:
                self.showBanner("Wait for the current model to finish loading.", "warning")
            return False

        def work(_handle: Any, _emitter: Any, _permissions: Any) -> None:
            try:
                result, error = call(), None
            except Exception as exc:
                result, error = None, exc
            self._modelSwitchFinished.emit((report, result, error))

        try:
            handle = self._context.adapter.submit_custom(work, kind="model_switch")
        except Exception as exc:
            self.showBanner(f"Could not switch model: {exc}", "danger")
            return False
        # The worker's signal is queued, so it cannot be handled before this line runs.
        self._model_switch_run_id = str(handle.run_id)
        self.modelSwitchingChanged.emit()
        if not self._is_streaming:
            self._set_runtime_status("running", "Loading model…", "")
        return True

    @Slot(object)
    def _on_model_switch_finished(self, payload: Any) -> None:
        report, result, error = payload
        self._model_switch_run_id = ""
        self.modelSwitchingChanged.emit()
        if not self._is_streaming:
            self._set_runtime_status("ready", "Ready", "")
        try:
            report(result, error)
        finally:
            self._refresh_hardware_telemetry()
            # A switch asked for during this one, or during a turn that has since ended, runs now.
            self._drain_pending_model_switch()

    # -- Runtime adapter event handlers ------------------------------------

    @Slot(object)
    def _on_run_started(self, event: Any) -> None:
        kind = str(getattr(event, "kind", "") or "")
        run_id = str(getattr(event, "run_id", "") or "")
        if kind == "knowledge_sync":
            if run_id:
                self._background_run_ids.add(run_id)
            return
        self._is_streaming = True
        self._stream_start_ts = time.monotonic()
        self._stream_chars = 0
        self._tokens_per_sec = 0.0
        self._set_runtime_status("running", "Working…", kind)
        self.telemetryChanged.emit()

    @Slot(object)
    def _on_phase_changed(self, event: Any) -> None:
        run_id = str(getattr(event, "run_id", "") or "")
        if run_id in self._background_run_ids:
            return
        label = str(getattr(event, "label", "") or getattr(event, "phase", "") or "Working…")
        detail = str(getattr(event, "detail", "") or "")
        self._set_runtime_status("running", label, detail)

    @Slot(object)
    def _on_token_delta(self, event: Any) -> None:
        text = str(getattr(event, "text", "") or "")
        if not text:
            return
        self._stream_chars += len(text)
        elapsed = max(0.05, time.monotonic() - self._stream_start_ts)
        # Approximate BPE tokens from chars (~3.5 chars/token)
        est_tokens = self._stream_chars / 3.5
        self._tokens_per_sec = round(est_tokens / elapsed, 1)
        self.telemetryChanged.emit()

    @Slot(object)
    def _on_run_completed(self, event: Any) -> None:
        run_id = str(getattr(event, "run_id", "") or "")
        if run_id in self._background_run_ids:
            self._background_run_ids.discard(run_id)
            return
        self._is_streaming = False
        self._set_runtime_status("ready", "Ready", "")
        result = getattr(event, "result", None)
        usage = getattr(result, "usage", None) if result is not None else None
        if isinstance(usage, dict) and usage:
            prompt_tok = int(usage.get("prompt_tokens") or usage.get("prompt_eval_count") or 0)
            completion_tok = int(usage.get("completion_tokens") or usage.get("eval_count") or 0)
            total_tok = int(usage.get("total_tokens") or (prompt_tok + completion_tok))
            if total_tok > 0:
                self._context_used_tokens = total_tok
                if completion_tok > 0:
                    self._context_breakdown["history"] = max(
                        self._context_breakdown.get("history", 0),
                        completion_tok,
                    )
                self.contextBudgetChanged.emit()
        self._drain_pending_model_switch()
        self._refresh_hardware_telemetry()

    @Slot(object)
    def _on_run_canceled(self, event: Any) -> None:
        run_id = str(getattr(event, "run_id", "") or "")
        if run_id in self._background_run_ids:
            self._background_run_ids.discard(run_id)
            return
        self._is_streaming = False
        self._tokens_per_sec = 0.0
        self._set_runtime_status("ready", "Canceled", "")
        self._drain_pending_model_switch()
        self._refresh_hardware_telemetry()

    @Slot(object)
    def _on_run_error(self, event: Any) -> None:
        run_id = str(getattr(event, "run_id", "") or "")
        if run_id in self._background_run_ids:
            self._background_run_ids.discard(run_id)
            return
        self._is_streaming = False
        self._tokens_per_sec = 0.0
        msg = str(getattr(event, "user_message", "") or getattr(event, "detail", "") or "Runtime error")
        self._set_runtime_status("error", "Error", msg)
        self.showBanner(msg, "danger")
        self._drain_pending_model_switch()
        self._refresh_hardware_telemetry()

    @Slot(object)
    def _on_permission_requested(self, event: Any) -> None:
        summary = str(getattr(event, "summary", "") or "Approval required")
        self._set_runtime_status("attention", "Awaiting Approval", summary)

    @Slot(object)
    def _on_permission_resolved(self, _event: Any) -> None:
        if self._is_streaming:
            self._set_runtime_status("running", "Working…", "")
        else:
            self._set_runtime_status("ready", "Ready", "")

    def _set_runtime_status(self, key: str, label: str, detail: str) -> None:
        if (
            self._runtime_status == key
            and self._runtime_status_label == label
            and self._runtime_status_detail == detail
        ):
            return
        self._runtime_status = key
        self._runtime_status_label = label
        self._runtime_status_detail = detail
        self.runtimeStatusChanged.emit()

    # -- Properties --------------------------------------------------------

    @Property(str, notify=layoutModeChanged)
    def layoutMode(self) -> str:
        return self._layout_mode

    @Property(bool, notify=sidebarOpenChanged)
    def sidebarOpen(self) -> bool:
        return self._sidebar_open

    @Property(bool, notify=drawerOpenChanged)
    def drawerOpen(self) -> bool:
        return self._drawer_open

    @Property(str, notify=activeWorkspaceTabChanged)
    def activeWorkspaceTab(self) -> str:
        return self._active_workspace_tab

    @Property(str, notify=themeModeChanged)
    def themeMode(self) -> str:
        return self._theme_mode

    @Property(str, notify=windowTitleChanged)
    def windowTitle(self) -> str:
        return self._window_title

    @Property(str, notify=projectNameChanged)
    def projectName(self) -> str:
        return self._project_name

    @Property(str, notify=runtimeStatusChanged)
    def runtimeStatus(self) -> str:
        return self._runtime_status

    @Property(str, notify=runtimeStatusChanged)
    def runtimeStatusDetail(self) -> str:
        return self._runtime_status_detail

    @Property(bool, notify=runtimeStatusChanged)
    def isStreaming(self) -> bool:
        return self._is_streaming

    @Property(bool, notify=modelSwitchingChanged)
    def modelSwitching(self) -> bool:
        return bool(self._model_switch_run_id)

    @Property(str, notify=telemetryChanged)
    def activeModelId(self) -> str:
        return self._active_model_id

    @Property("QVariantList", notify=telemetryChanged)
    def availableModels(self) -> list[dict[str, Any]]:
        return list(self._available_models)

    @Property(str, notify=telemetryChanged)
    def modelName(self) -> str:
        return self._model_name

    @Property(str, notify=telemetryChanged)
    def quantization(self) -> str:
        return self._quantization

    @Property(str, notify=telemetryChanged)
    def vramSummary(self) -> str:
        if self._vram_total_gb <= 0:
            return "CPU"
        return f"{self._vram_used_gb:.1f}/{self._vram_total_gb:.1f} GB"

    @Property("QVariantMap", notify=activeModelTuningChanged)
    def activeModelTuning(self) -> dict[str, Any]:
        return dict(self._active_model_tuning)

    @Property(str, notify=telemetryChanged)
    def modelPillText(self) -> str:
        parts = [self._model_name, self._quantization]
        if self._vram_total_gb > 0:
            parts.append(self.vramSummary)
        if self._is_streaming and self._tokens_per_sec > 0:
            parts.append(f"{self._tokens_per_sec:.1f} tok/s")
        return " · ".join(p for p in parts if p)

    @Property(str, notify=harnessTierChanged)
    def harnessTier(self) -> str:
        return self._harness_tier

    @Property(str, notify=harnessTierChanged)
    def harnessTierLabel(self) -> str:
        return "Expanded" if self._harness_tier == "expanded" else "Compact"

    @Property(str, notify=harnessTierChanged)
    def harnessOverride(self) -> str:
        return self._harness_override

    @Property(str, notify=harnessTierChanged)
    def harnessBadgeText(self) -> str:
        if self._harness_override == "auto":
            return self.harnessTierLabel
        return f"{self.harnessTierLabel} (Manual)"

    @Property(int, notify=contextBudgetChanged)
    def contextUsedTokens(self) -> int:
        return self._context_used_tokens

    @Property(int, notify=contextBudgetChanged)
    def contextMaxTokens(self) -> int:
        return self._context_max_tokens

    @Property(float, notify=contextBudgetChanged)
    def contextUsageRatio(self) -> float:
        if self._context_max_tokens <= 0:
            return 0.0
        return min(1.0, max(0.0, self._context_used_tokens / float(self._context_max_tokens)))

    @Property(str, notify=contextBudgetChanged)
    def contextSummary(self) -> str:
        return f"{format_tokens_short(self._context_used_tokens)} / {format_tokens_short(self._context_max_tokens)} tok"

    @Property("QVariantMap", notify=contextBudgetChanged)
    def contextBreakdown(self) -> dict[str, int]:
        return dict(self._context_breakdown)

    @Property(str, notify=bannerChanged)
    def bannerText(self) -> str:
        return self._banner_text

    @Property(str, notify=bannerChanged)
    def bannerTone(self) -> str:
        return self._banner_tone

    # -- Slots -------------------------------------------------------------

    @Slot(str)
    def setLayoutMode(self, mode: str) -> None:
        normalized = mode.strip().lower()
        if normalized not in _LAYOUT_MODES or normalized == self._layout_mode:
            return
        self._layout_mode = normalized
        if normalized == "compact":
            self.setSidebarOpen(False)
            self.setDrawerOpen(False)
        elif normalized == "standard":
            self.setSidebarOpen(True)
        elif normalized == "expanded":
            self.setSidebarOpen(True)
            self.setDrawerOpen(True)
        self.layoutModeChanged.emit()

    @Slot()
    def cycleLayoutMode(self) -> None:
        idx = _LAYOUT_MODES.index(self._layout_mode)
        self.setLayoutMode(_LAYOUT_MODES[(idx + 1) % len(_LAYOUT_MODES)])

    @Slot(bool)
    def setSidebarOpen(self, opened: bool) -> None:
        val = bool(opened)
        if val == self._sidebar_open:
            return
        self._sidebar_open = val
        self.sidebarOpenChanged.emit()

    @Property(int, notify=panelWidthsChanged)
    def sidebarWidth(self) -> int:
        return self._sidebar_width

    @Property(int, notify=panelWidthsChanged)
    def drawerWidth(self) -> int:
        return self._artifacts_width if self._active_workspace_tab == "artifacts" else self._drawer_width

    @Property(int, constant=True)
    def sidebarMaxWidth(self) -> int:
        return SIDEBAR_RANGE[1]

    @Property(int, constant=True)
    def drawerMinWidth(self) -> int:
        return DRAWER_RANGE[0]

    @Slot(int)
    def setSidebarWidth(self, width: int) -> None:
        value = clamp_width(width, SIDEBAR_RANGE, self._sidebar_width)
        if value != self._sidebar_width:
            self._sidebar_width = value
            self.panelWidthsChanged.emit()

    @Slot(int)
    def setDrawerWidth(self, width: int) -> None:
        artifacts = self._active_workspace_tab == "artifacts"
        value = clamp_width(width, ARTIFACTS_RANGE if artifacts else DRAWER_RANGE, self.drawerWidth)
        if value == self.drawerWidth:
            return
        if artifacts:
            self._artifacts_width = value
        else:
            self._drawer_width = value
        self.panelWidthsChanged.emit()

    @Slot()
    def savePanelWidths(self) -> None:
        """Called when a drag ends, so the file is written once per drag."""
        self.window_layout.update({"sidebar_width": self._sidebar_width, "drawer_width": self._drawer_width,
                                   "artifacts_width": self._artifacts_width})

    @Slot()
    def toggleSidebar(self) -> None:
        self.setSidebarOpen(not self._sidebar_open)

    @Slot(bool)
    def setDrawerOpen(self, opened: bool) -> None:
        val = bool(opened)
        if val == self._drawer_open:
            return
        self._drawer_open = val
        self.drawerOpenChanged.emit()

    @Slot(str)
    def openWorkspaceTab(self, tab: str) -> None:
        normalized = tab.strip().lower()
        if self._drawer_open and self._active_workspace_tab == normalized:
            self.setDrawerOpen(False)
        else:
            self.showWorkspaceTab(normalized)

    @Slot(str)
    def showWorkspaceTab(self, tab: str) -> None:
        """Open a panel, or leave it open when it already is."""
        if tab not in _WORKSPACE_TABS:
            return
        if self._active_workspace_tab != tab:
            self._active_workspace_tab = tab
            self.activeWorkspaceTabChanged.emit()
            self.panelWidthsChanged.emit()
        self.setDrawerOpen(True)

    @Slot(str)
    def setThemeMode(self, mode: str) -> None:
        normalized = mode.strip().lower()
        if normalized == "system":
            normalized = "dark"
        if normalized not in _THEME_MODES or normalized == self._theme_mode:
            return
        self._theme_mode = normalized
        self.themeModeChanged.emit()

    @Slot()
    def cycleThemeMode(self) -> None:
        idx = _THEME_MODES.index(self._theme_mode)
        self.setThemeMode(_THEME_MODES[(idx + 1) % len(_THEME_MODES)])

    @Slot(int, int, int, int, int)
    def updateContextBudget(
        self,
        system_tok: int,
        objective_tok: int,
        knowledge_tok: int,
        history_tok: int,
        max_tok: int = 4096,
    ) -> None:
        self._context_breakdown = {
            "system": max(0, int(system_tok)),
            "objective": max(0, int(objective_tok)),
            "knowledge": max(0, int(knowledge_tok)),
            "history": max(0, int(history_tok)),
        }
        self._context_used_tokens = sum(self._context_breakdown.values())
        self._context_max_tokens = max(256, int(max_tok))
        self.contextBudgetChanged.emit()

    @Slot(object)
    def _on_context_budget_updated(self, event: Any) -> None:
        ctx_limit = int(getattr(event, "context_limit_tokens", 0) or 0)
        if ctx_limit > 0:
            self._context_max_tokens = max(256, ctx_limit)
        used = getattr(event, "used", None) or {}
        if used:
            self._context_breakdown = {
                "system": max(0, int(used.get("system", 0))),
                "objective": max(0, int(used.get("tool_outputs", 0))),
                "knowledge": max(0, int(used.get("knowledge", 0))),
                "history": max(0, int(used.get("history", 0))),
            }
            total_used = int(getattr(event, "used_tokens", 0) or 0)
            self._context_used_tokens = max(total_used, sum(self._context_breakdown.values()))
        elif getattr(event, "used_tokens", 0):
            self._context_used_tokens = max(0, int(event.used_tokens))
        self.contextBudgetChanged.emit()

    @Slot(str, str)
    def showBanner(self, text: str, tone: str = "info") -> None:
        self._banner_text = text.strip()
        self._banner_tone = tone.strip() or "info"
        self.bannerChanged.emit()
        if self._banner_text:
            self._banner_timer.start()

    @Slot()
    def clearBanner(self) -> None:
        if not self._banner_text:
            return
        self._banner_text = ""
        self.bannerChanged.emit()

    @Slot()
    def refreshTelemetry(self) -> None:
        self._refresh_hardware_telemetry()

    @Slot(object)
    def _on_download_state_updated(self, state: Any) -> None:
        self._refresh_hardware_telemetry()
        status = getattr(state, "status", "")
        mid = getattr(state, "model_id", "")
        registry = getattr(self._context, "model_registry", None) if self._context is not None else None
        prof = registry.get(mid) if registry is not None else None
        name = prof.name if prof is not None else mid
        if status == "completed":
            self.showBanner(f"Downloaded {name} — ready for offline use", "info")
        elif status == "failed":
            err = getattr(state, "error", "") or "Download failed"
            self.showBanner(f"Failed to download {name}: {err}", "danger")
        elif status == "canceled":
            self.showBanner(f"Canceled download for {name}", "warning")

    @Slot(str)
    def downloadModel(self, model_id: str) -> None:
        cleaned = model_id.strip()
        if not cleaned or self._context is None:
            return
        registry = getattr(self._context, "model_registry", None)
        downloader = getattr(self._context, "model_downloader", None)
        if registry is None or downloader is None:
            self.showBanner("Model downloader is not available.", "warning")
            return
        prof = registry.get(cleaned)
        if prof is None:
            self.showBanner(f"Unknown model: {cleaned}", "danger")
            return
        if registry.is_model_downloaded(cleaned):
            self.showBanner(f"{prof.name} is already downloaded locally.", "info")
            self._refresh_hardware_telemetry()
            return
        try:
            downloader.start_download(prof)
            self.showBanner(f"Downloading {prof.name} to ~/JarvisModels…", "info")
            self._refresh_hardware_telemetry()
        except Exception as exc:
            self.showBanner(f"Could not start download: {exc}", "danger")

    @Slot(str)
    def cancelModelDownload(self, model_id: str) -> None:
        cleaned = model_id.strip()
        if not cleaned or self._context is None:
            return
        downloader = getattr(self._context, "model_downloader", None)
        if downloader is not None:
            downloader.cancel_download(cleaned)
            self._refresh_hardware_telemetry()

    @Slot(str)
    def setHarnessOverride(self, mode: str) -> None:
        """Switch harness override ('auto' | 'compact' | 'expanded') immediately without reloading the model."""
        normalized = str(mode or "auto").strip().lower()
        if normalized not in VALID_HARNESS_OVERRIDES:
            return
        if self._context is None:
            self._harness_override = normalized
            if normalized in {"compact", "expanded"}:
                self._harness_tier = normalized
            self.harnessTierChanged.emit()
            return
        switcher = getattr(self._context, "model_switcher", None)
        registry = getattr(self._context, "model_registry", None)
        try:
            if switcher is not None and hasattr(switcher, "set_harness_override"):
                applied = switcher.set_harness_override(normalized)
                self._harness_tier = str(applied.tier)
                self._harness_override = normalized
            elif registry is not None and hasattr(registry, "set_harness_override"):
                registry.set_harness_override(normalized)
                active = registry.active_profile
                updated_cfg = active.apply_to_config(
                    self._context.config,
                    harness_override=normalized if normalized != "auto" else None,
                )
                self._context.config = updated_cfg
                if getattr(self._context, "turns", None) is not None:
                    self._context.turns.config = updated_cfg
                self._harness_tier = str(updated_cfg.active_harness_tier)
                self._harness_override = normalized
            else:
                self._harness_override = normalized
                if normalized in {"compact", "expanded"}:
                    self._harness_tier = normalized
        except Exception as exc:
            self.showBanner(f"Could not update harness tier: {exc}", "danger")
            return
        self._refresh_hardware_telemetry()
        if normalized == "auto":
            self.showBanner(f"Harness: Auto → {self.harnessTierLabel}", "info")
        else:
            self.showBanner(f"Harness override: {self.harnessTierLabel}", "info")

    @Slot(str)
    def selectModel(self, model_id: str) -> None:
        cleaned = model_id.strip()
        if not cleaned or self._context is None:
            return
        registry = getattr(self._context, "model_registry", None)
        switcher = getattr(self._context, "model_switcher", None)
        downloader = getattr(self._context, "model_downloader", None)
        has_real_lifecycle = switcher is not None and not isinstance(
            getattr(switcher, "_lifecycle", None), NoOpBackendLifecycle
        )
        if registry is not None and has_real_lifecycle:
            prof = registry.get(cleaned)
            if prof is not None and not registry.is_model_downloaded(cleaned):
                if downloader is not None and downloader.is_downloading(cleaned):
                    self.showBanner(f"{prof.name} is currently downloading…", "info")
                    return
                if prof.download_repo and prof.download_gguf_file and downloader is not None:
                    self.downloadModel(cleaned)
                    return
                self.showBanner(f"{prof.name} is not downloaded locally yet.", "warning")
                return
        if switcher is not None:
            def report(decision: Any, error: Exception | None) -> None:
                if error is not None:
                    self.showBanner(f"Could not switch model: {error}", "danger")
                    return
                target_name = self._model_display_name(decision.target_model_id)
                active_name = self._model_display_name(decision.active_model_id)
                if decision.status in ("switched", "reloaded"):
                    self.showBanner(f"Switched model to {active_name}", "info")
                elif decision.status == "queued":
                    self.showBanner(f"Queued switch to {target_name} after current turn", "warning")
                elif decision.status in ("refused", "rolled_back", "failed"):
                    self.showBanner(self._switch_failure_text(decision), "danger")

            if self._start_model_switch(lambda: switcher.request_switch(cleaned, reason="qml_ui"), report):
                self.showBanner(f"Loading {self._model_display_name(cleaned)}…", "info")
            return
        if registry is not None:
            try:
                prof = registry.set_active_model(cleaned)
                self.showBanner(f"Switched model to {prof.name}", "info")
            except Exception as exc:
                self.showBanner(f"Could not switch model: {exc}", "danger")
            self._refresh_hardware_telemetry()

    @Slot("QVariantMap", result="QVariantMap")
    def previewModelTuning(self, tuning_map: dict[str, Any]) -> dict[str, Any]:
        if self._context is None:
            return {"fitSummary": "", "fitStatus": "ok", "error": ""}
        registry = getattr(self._context, "model_registry", None)
        if registry is None:
            return {"fitSummary": "", "fitStatus": "ok", "error": ""}
        try:
            model_id = str(tuning_map.get("modelId") or self._active_model_id or registry.active_model_id)
            prof = registry.require(model_id)
            draft = self._tuning_from_map(prof.tuning, dict(tuning_map))
            hw = getattr(registry, "hardware", None)
            draft.validate(
                max_context_limit=prof.max_context_limit,
                max_moe_layers=max(prof.moe_layers, prof.total_layers),
                max_cpu_threads=max(1, int(hw.cpu_count)) if hw is not None else None,
            )
            fit = registry.estimate_fit(prof.id, tuning=draft)
            return {
                "fitSummary": fit.summary_text(),
                "fitStatus": str(getattr(fit, "overall_status", "ok") or "ok"),
                "estimatedVramMib": int(getattr(fit, "total_vram_mib", 0) or 0),
                "estimatedRamMib": int(getattr(fit, "total_ram_mib", 0) or 0),
                "error": "",
            }
        except Exception as exc:
            return {"fitSummary": "", "fitStatus": "error", "error": str(exc)}

    @Slot("QVariantMap")
    def applyModelTuning(self, tuning_map: dict[str, Any]) -> None:
        if self._context is None:
            return
        registry = getattr(self._context, "model_registry", None)
        switcher = getattr(self._context, "model_switcher", None)
        if registry is None:
            self.showBanner("Model registry is not available.", "warning")
            return
        try:
            model_id = str(tuning_map.get("modelId") or self._active_model_id or registry.active_model_id)
            prof = registry.require(model_id)
            new_tuning = self._tuning_from_map(prof.tuning, dict(tuning_map))
            if switcher is not None:
                hw = getattr(registry, "hardware", None)
                new_tuning.validate(
                    max_context_limit=prof.max_context_limit,
                    max_moe_layers=max(prof.moe_layers, prof.total_layers),
                    max_cpu_threads=max(1, int(hw.cpu_count)) if hw is not None else None,
                )

                def report(decision: Any, error: Exception | None) -> None:
                    if error is not None:
                        self.showBanner(f"Invalid tuning: {error}", "danger")
                    elif decision.status in ("switched", "reloaded"):
                        self.showBanner(f"Applied tuning & reloaded {prof.name}", "info")
                    elif decision.status == "queued":
                        self.showBanner(f"Saved tuning; reload of {prof.name} queued after current turn", "warning")
                    else:
                        err_msg = (
                            decision.error.user_message
                            if decision.error is not None and getattr(decision.error, "user_message", "")
                            else f"Failed to reload {prof.name} with new tuning; rolled back"
                        )
                        self.showBanner(err_msg, "danger")

                if self._start_model_switch(
                    lambda: switcher.apply_tuning_and_reload(model_id, new_tuning, reason="qml_tuning_apply"),
                    report,
                ):
                    self.showBanner(f"Reloading {prof.name} with new tuning…", "info")
                return
            else:
                registry.update_tuning(model_id, new_tuning)
                self.showBanner(f"Saved tuning for {prof.name}", "info")
        except Exception as exc:
            self.showBanner(f"Invalid tuning: {exc}", "danger")
        self._refresh_hardware_telemetry()

    @Slot(result="QVariantList")
    def contextSizeOptions(self) -> list[dict[str, Any]]:
        """Context sizes the active model accepts, each with whether it fits this machine."""
        registry = getattr(self._context, "model_registry", None) if self._context is not None else None
        if registry is None:
            return []
        try:
            prof = registry.require(self._active_model_id or registry.active_model_id)
        except Exception:
            return []
        current = int(prof.tuning.context_length)
        sizes = sorted({size for size in _CONTEXT_SIZES if size <= prof.max_context_limit} | {current})
        options = []
        for size in sizes:
            preview = self.previewModelTuning({"modelId": prof.id, "contextLength": size})
            options.append({
                "tokens": size,
                "label": f"{size // 1024}K" if size % 1024 == 0 else format_tokens_short(size),
                "current": size == current,
                "fitStatus": preview.get("fitStatus", "ok"),
                "fitSummary": preview.get("fitSummary", "") or preview.get("error", ""),
            })
        return options

    @Slot(int)
    def setContextLength(self, tokens: int) -> None:
        """Reload the active model with a new context size."""
        model_id = self._active_model_id
        if not model_id and self._context is not None and getattr(self._context, "model_registry", None) is not None:
            model_id = self._context.model_registry.active_model_id
        self.applyModelTuning({"modelId": model_id, "contextLength": int(tokens)})

    @Slot(str)
    def resetModelTuning(self, model_id: str = "") -> None:
        if self._context is None:
            return
        registry = getattr(self._context, "model_registry", None)
        switcher = getattr(self._context, "model_switcher", None)
        if registry is None:
            return
        if self._model_switch_run_id:
            # Defaults written now would be overwritten or half-applied by the load in progress.
            self.showBanner("Wait for the current model to finish loading.", "warning")
            return
        try:
            target_id = model_id.strip() or self._active_model_id or registry.active_model_id
            reset_prof = registry.reset_profile_to_defaults(target_id)
            if switcher is not None and target_id == registry.active_model_id:
                def report(decision: Any, error: Exception | None) -> None:
                    if error is not None:
                        self.showBanner(f"Could not reset defaults: {error}", "danger")
                    elif decision.status in ("switched", "reloaded"):
                        self.showBanner(f"Restored defaults & reloaded {reset_prof.name}", "info")
                    elif decision.status == "queued":
                        self.showBanner("Restored defaults; reload queued after current turn", "warning")
                    elif decision.error is not None:
                        self.showBanner(decision.error.user_message, "danger")
                    else:
                        self.showBanner(f"Restored defaults for {reset_prof.name}", "warning")

                if self._start_model_switch(
                    lambda: switcher.request_switch(target_id, force_reload=True, reason="qml_tuning_reset"),
                    report,
                ):
                    self.showBanner(f"Restored defaults; reloading {reset_prof.name}…", "info")
                return
            else:
                self.showBanner(f"Restored defaults for {reset_prof.name}", "info")
        except Exception as exc:
            self.showBanner(f"Could not reset defaults: {exc}", "danger")
        self._refresh_hardware_telemetry()
