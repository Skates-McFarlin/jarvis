"""Pure-Python telemetry, model-list, and tuning builders for AppState."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from ..model_registry import ModelTuningConfig, infer_model_source

# Context sizes offered by the context pill, capped at each model's own limit.
_CONTEXT_SIZES = (4096, 8192, 16384, 24576, 32768, 49152, 65536, 98304, 131072)


def format_relative_time(iso_ts: str) -> str:
    """Format an ISO-8601 timestamp into a compact human-readable relative label."""
    if not iso_ts:
        return "Never"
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


def build_available_models_list(
    registry: Any,
    active: Any,
    *,
    pending_model_id: str,
    downloader: Any,
) -> list[dict[str, Any]]:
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
                if hasattr(registry, "list_downloaded_files"):
                    total_bytes = sum(p.stat().st_size for p in registry.list_downloaded_files(prof.id))
                else:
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
        can_delete = bool(
            downloaded
            and not downloading
            and prof.id != active.id
            and hasattr(registry, "can_delete_downloaded_model")
            and registry.can_delete_downloaded_model(prof.id)
        )
        item = {
            "id": str(prof.id),
            "name": str(prof.name),
            "architecture": "MoE" if prof.is_moe else "Dense",
            "contextLength": int(getattr(prof.tuning, "context_length", 4096) or 4096),
            "vision": bool(caps.vision),
            "thinking": bool(caps.thinking_mode),
            "active": prof.id == active.id,
            "pending": bool(pending_model_id and prof.id == pending_model_id),
            "description": str(prof.description or ""),
            "fitLabel": fit_label,
            "fitLevel": fit_level,
            "downloaded": downloaded,
            "canDelete": can_delete,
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
    return ready_models + catalog_models


def build_tuning_dict(
    registry: Any,
    profile: Any,
    *,
    harness_tier: str,
    harness_override: str,
) -> dict[str, Any]:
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
        est_vram = int(getattr(fit, "estimated_vram_mib", 0) or 0)
        est_ram = int(getattr(fit, "estimated_ram_mib", 0) or 0)
    except Exception:
        pass
    return {
        "modelId": str(profile.id),
        "modelName": str(profile.name),
        "isMoe": bool(profile.is_moe),
        "totalLayers": int(getattr(profile, "total_layers", 36) or 36),
        "moeLayers": int(getattr(profile, "moe_layers", 0) or 0),
        "maxContextLimit": int(getattr(profile, "max_context_limit", 32768) or 32768),
        "hasVision": bool(profile.capabilities.vision and profile.mmproj_path),
        "hasThinking": bool(caps.thinking_mode),
        "supportsThinking": bool(profile.capabilities.thinking_mode),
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
        "lazyMode": str(getattr(t, "lazy_mode", "off") or "off"),
        "specType": str(getattr(t, "spec_type", None) or "none"),
        "specDraftNMax": int(getattr(t, "spec_draft_n_max", 2) or 2),
        "thinkingEnabled": bool(t.thinking_enabled),
        "fitSummary": fit_summary,
        "fitStatus": fit_status,
        "estimatedVramMib": est_vram,
        "estimatedRamMib": est_ram,
        "harnessTier": str(getattr(profile, "harness_tier", "compact") or "compact"),
        "effectiveHarness": harness_tier,
        "harnessOverride": harness_override,
    }


def tuning_from_map(base: ModelTuningConfig, raw: dict[str, Any]) -> ModelTuningConfig:
    batch = int(raw.get("batchSize", base.batch_size))
    ubatch = min(batch, int(raw.get("ubatchSize", base.ubatch_size)))
    use_mmap = bool(raw.get("useMmap", base.use_mmap))
    if "lazyMode" in raw:
        lazy_mode = str(raw.get("lazyMode") or "off").strip().lower() or "off"
    else:
        lazy_mode = str(base.lazy_mode or "off").strip().lower() or "off"
    if not use_mmap:
        lazy_mode = "off"
    if "specType" in raw:
        raw_spec = str(raw.get("specType") or "").strip().lower()
        spec_type = None if raw_spec in {"", "none"} else raw_spec
    else:
        spec_type = base.spec_type
    spec_draft_n_max = int(raw.get("specDraftNMax", base.spec_draft_n_max))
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
        use_mmap=use_mmap,
        thinking_enabled=bool(raw.get("thinkingEnabled", base.thinking_enabled)),
        harness_override=str(raw.get("harnessOverride", base.harness_override) or "auto"),
        lazy_mode=lazy_mode,
        spec_type=spec_type,
        spec_draft_n_max=spec_draft_n_max,
    )


def build_context_size_options(
    registry: Any,
    active_model_id: str,
    preview_fn: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    try:
        prof = registry.require(active_model_id or registry.active_model_id)
    except Exception:
        return []
    current = int(prof.tuning.context_length)
    sizes = sorted({size for size in _CONTEXT_SIZES if size <= prof.max_context_limit} | {current})
    options = []
    for size in sizes:
        preview = preview_fn({"modelId": prof.id, "contextLength": size})
        options.append({
            "tokens": size,
            "label": f"{size // 1024}K" if size % 1024 == 0 else format_tokens_short(size),
            "current": size == current,
            "fitStatus": preview.get("fitStatus", "ok"),
            "fitSummary": preview.get("fitSummary", "") or preview.get("error", ""),
        })
    return options


def preview_model_tuning(
    registry: Any,
    active_model_id: str,
    tuning_map: dict[str, Any],
) -> dict[str, Any]:
    if registry is None:
        return {"fitSummary": "", "fitStatus": "ok", "error": ""}
    try:
        model_id = str(tuning_map.get("modelId") or active_model_id or registry.active_model_id)
        prof = registry.require(model_id)
        draft = tuning_from_map(prof.tuning, dict(tuning_map))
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
            "estimatedVramMib": int(getattr(fit, "estimated_vram_mib", 0) or 0),
            "estimatedRamMib": int(getattr(fit, "estimated_ram_mib", 0) or 0),
            "error": "",
        }
    except Exception as exc:
        return {"fitSummary": "", "fitStatus": "error", "error": str(exc)}


def format_tuning_reload_banner(
    decision: Any,
    error: Exception | None,
    *,
    model_name: str,
    error_prefix: str,
    reloaded_text: str,
    queued_text: str,
    fallback_text: str,
    fallback_level: str = "danger",
) -> tuple[str, str]:
    if error is not None:
        return f"{error_prefix}: {error}", "danger"
    if decision.status in ("switched", "reloaded"):
        return reloaded_text, "info"
    if decision.status == "queued":
        return queued_text, "warning"
    if decision.error is not None and getattr(decision.error, "user_message", ""):
        return decision.error.user_message, "danger"
    return fallback_text.format(name=model_name), fallback_level

