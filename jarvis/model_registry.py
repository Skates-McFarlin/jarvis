"""Persisted Multi-Model Registry, Per-Model MoE/mmproj Profiles, and Memory-Fit Estimator.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
All default tuning profiles and memory-fit warnings are derived dynamically from
the Phase 11A HardwareProfile probe (no hardcoded 8 GB VRAM / 16 GB RAM ceilings).
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading
from typing import Any, Mapping, Sequence

from .config import (
    COMPACT_HARNESS,
    EXPANDED_HARNESS,
    VALID_HARNESS_OVERRIDES,
    VALID_HARNESS_TIERS,
    Config,
    HarnessOverride,
    HarnessSettings,
    HarnessTier,
    JarvisError,
    Mode,
    harness_settings_for,
)
from .hardware_probe import HardwareProfile, probe_hardware
from .model_catalog import (
    _DISCOVERY_PATTERNS,
    _MODEL_SHAPE_FIELDS,
    _match_profile_id_from_text,
    _pick_companion_mmproj,
    _recommended_cpu_threads,
    _vram_budget_mib,
    build_default_model_profiles,
    default_model_dir,
    default_model_search_roots,
    discover_llama_server,
    discover_local_model_files,
    infer_model_source,
    resolve_model_paths,
)
from .model_fit import (
    _GPU_COMPUTE_MIB,
    _KV_TYPE_MULTIPLIER,
    _NO_FLASH_ATTN_COMPUTE_FACTOR,
    _VRAM_TOTAL_LIMIT,
    MemoryFitEstimate,
    _resolve_file_size_mib,
    estimate_memory_fit,
)
from .model_profiles import (
    DEFAULT_MODEL_ID,
    MODEL_FILE_PINS,
    MODEL_ID_GEMMA_26B_MOE,
    MODEL_ID_MINICPM_15B_MOE,
    MODEL_ID_ORNITH_9B,
    MODEL_ID_QWEN_35B_MOE,
    MODEL_ID_QWEN_9B,
    RETIRED_MODEL_IDS,
    VALID_ARCHITECTURES,
    VALID_FLASH_ATTN,
    VALID_KV_TYPES,
    VALID_MMPROJ_PLACEMENTS,
    VALID_MOE_OVERRIDE_MODES,
    ModelCapabilities,
    ModelFilePin,
    ModelProfile,
    ModelTuningConfig,
    SamplingDefaults,
    _QWEN35_35B_KV_BYTES_PER_TOKEN_F16,
    _QWEN35_9B_KV_BYTES_PER_TOKEN_F16,
)
from .persistence import atomic_write_json


class ModelRegistry:
    """Persisted multi-model profile registry backed by State (SQLite) or JSON file."""

    def __init__(
        self,
        *,
        state: Any | None = None,
        storage_path: Path | None = None,
        hardware: HardwareProfile | None = None,
        probe_fn: Any = probe_hardware,
        seed_defaults: bool = True,
        auto_discover_local: bool = True,
        model_dir: Path | None = None,
        search_roots: Sequence[Path] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._state = state
        self._storage_path = Path(storage_path) if storage_path is not None else None
        self._probe_fn = probe_fn
        self._hardware: HardwareProfile = hardware if hardware is not None else self._probe_fn()
        self._auto_discover_local = bool(auto_discover_local)
        self._model_dir = Path(model_dir) if model_dir is not None else default_model_dir()
        self._search_roots = tuple(search_roots) if search_roots is not None else None
        self._profiles: dict[str, ModelProfile] = {}
        self._active_model_id: str = DEFAULT_MODEL_ID
        self._last_known_good_model_id: str = DEFAULT_MODEL_ID
        self._harness_override: HarnessOverride = "auto"

        self._load_or_seed(seed_defaults=seed_defaults)

    @property
    def hardware(self) -> HardwareProfile:
        with self._lock:
            return self._hardware

    def update_hardware(self, hardware: HardwareProfile) -> None:
        with self._lock:
            self._hardware = hardware

    @property
    def active_model_id(self) -> str:
        with self._lock:
            return self._active_model_id

    @property
    def last_known_good_model_id(self) -> str:
        with self._lock:
            return self._last_known_good_model_id

    @property
    def active_profile(self) -> ModelProfile:
        with self._lock:
            return self._profiles[self._active_model_id]

    @property
    def harness_override(self) -> HarnessOverride:
        with self._lock:
            return self._harness_override

    def set_harness_override(self, mode: str) -> HarnessOverride:
        normalized = str(mode or "auto").strip().lower()
        if normalized not in VALID_HARNESS_OVERRIDES:
            raise JarvisError("Harness override must be one of auto, compact, or expanded.")
        with self._lock:
            self._harness_override = normalized  # type: ignore[assignment]
            self._persist_meta_locked()
            return self._harness_override

    def active_harness_tier(self) -> HarnessTier:
        with self._lock:
            profile = self._profiles[self._active_model_id]
            return profile.effective_harness(
                override=self._harness_override if self._harness_override != "auto" else None
            )

    def list_profiles(self) -> tuple[ModelProfile, ...]:
        with self._lock:
            order = [
                MODEL_ID_MINICPM_15B_MOE,
                MODEL_ID_QWEN_9B,
                MODEL_ID_ORNITH_9B,
                MODEL_ID_QWEN_35B_MOE,
                MODEL_ID_GEMMA_26B_MOE,
            ]
            ordered = [self._profiles[mid] for mid in order if mid in self._profiles]
            extras = [p for mid, p in sorted(self._profiles.items()) if mid not in order]
            return tuple(ordered + extras)

    def resolve_local_files(self, model_id: str) -> tuple[Path | None, Path | None]:
        """Return (gguf_path, mmproj_path) on disk for model_id, or (None, None) if not downloaded."""
        with self._lock:
            profile = self.require(model_id)
        return resolve_model_paths(
            profile,
            model_dir=self._model_dir,
            search_roots=self._search_roots,
        )

    def is_model_downloaded(self, model_id: str) -> bool:
        gguf_path, _ = self.resolve_local_files(model_id)
        return gguf_path is not None and gguf_path.is_file()

    def attach_downloaded_files(
        self,
        model_id: str,
        gguf_path: Path,
        mmproj_path: Path | None = None,
    ) -> ModelProfile:
        """Bind a downloaded or locally located GGUF (and optional mmproj) to a model profile."""
        with self._lock:
            existing = self.require(model_id)
            updated = replace(
                existing,
                gguf_path=str(Path(gguf_path)),
                mmproj_path=str(Path(mmproj_path)) if mmproj_path is not None else existing.mmproj_path,
            )
            self._profiles[model_id] = updated
            self._persist_profile_locked(updated)
            return updated

    def sync_discovered_local_models(self) -> int:
        """Link locally discovered GGUF/mmproj files (JarvisModels, Jan) onto matching profiles."""
        discovered = discover_local_model_files(search_roots=self._search_roots)
        if not discovered:
            return 0
        updated_count = 0
        with self._lock:
            for mid, (gguf_file, mmproj_file) in discovered.items():
                existing = self._profiles.get(mid)
                if existing is None:
                    continue
                cur_gguf = Path(existing.gguf_path) if existing.gguf_path else None
                cur_gguf_exists = bool(
                    cur_gguf is not None
                    and (
                        (cur_gguf.is_absolute() and cur_gguf.is_file())
                        or (not cur_gguf.is_absolute() and (self._model_dir / cur_gguf).is_file())
                    )
                )
                cur_mm = Path(existing.mmproj_path) if existing.mmproj_path else None
                cur_mm_exists = bool(
                    cur_mm is not None
                    and (
                        (cur_mm.is_absolute() and cur_mm.is_file())
                        or (not cur_mm.is_absolute() and (self._model_dir / cur_mm).is_file())
                    )
                )
                new_gguf = existing.gguf_path if cur_gguf_exists else str(gguf_file)
                new_mm = existing.mmproj_path
                if not cur_mm_exists and mmproj_file is not None and existing.capabilities.vision:
                    new_mm = str(mmproj_file)
                if new_gguf != existing.gguf_path or new_mm != existing.mmproj_path:
                    updated = replace(existing, gguf_path=new_gguf, mmproj_path=new_mm)
                    self._profiles[mid] = updated
                    self._persist_profile_locked(updated)
                    updated_count += 1
        return updated_count

    def get(self, model_id: str) -> ModelProfile | None:
        with self._lock:
            return self._profiles.get(model_id)

    def require(self, model_id: str) -> ModelProfile:
        with self._lock:
            profile = self._profiles.get(model_id)
            if profile is None:
                raise JarvisError(f"Unknown model profile: {model_id!r}.")
            return profile

    def upsert_profile(self, profile: ModelProfile) -> ModelProfile:
        profile.tuning.validate(
            max_context_limit=profile.max_context_limit,
            max_moe_layers=max(profile.moe_layers, profile.total_layers),
            max_cpu_threads=max(1, self._hardware.cpu_count) if self._hardware else None,
        )
        with self._lock:
            self._profiles[profile.id] = profile
            self._persist_profile_locked(profile)
            return profile

    def update_tuning(self, model_id: str, tuning: ModelTuningConfig) -> ModelProfile:
        with self._lock:
            existing = self.require(model_id)
            tuning.validate(
                max_context_limit=existing.max_context_limit,
                max_moe_layers=max(existing.moe_layers, existing.total_layers),
                max_cpu_threads=max(1, self._hardware.cpu_count) if self._hardware else None,
            )
            updated = replace(existing, tuning=tuning)
            self._profiles[model_id] = updated
            self._persist_profile_locked(updated)
            return updated

    def reset_profile_to_defaults(
        self,
        model_id: str,
        *,
        hardware: HardwareProfile | None = None,
    ) -> ModelProfile:
        """Reset a single model's tuning and template defaults using the probed hardware."""
        with self._lock:
            hw = hardware if hardware is not None else self._hardware
            defaults = {p.id: p for p in build_default_model_profiles(hw)}
            if model_id not in defaults:
                raise JarvisError(f"No built-in default template exists for model {model_id!r}.")
            existing = self._profiles.get(model_id)
            default_profile = defaults[model_id]
            # Preserve custom local GGUF / mmproj paths if the user customized them.
            if existing is not None:
                default_profile = replace(
                    default_profile,
                    gguf_path=existing.gguf_path or default_profile.gguf_path,
                    mmproj_path=existing.mmproj_path if existing.mmproj_path is not None else default_profile.mmproj_path,
                )
            self._profiles[model_id] = default_profile
            self._persist_profile_locked(default_profile)
            return default_profile

    def set_active_model(self, model_id: str, *, mark_known_good: bool = True) -> ModelProfile:
        with self._lock:
            profile = self.require(model_id)
            self._active_model_id = model_id
            if mark_known_good:
                self._last_known_good_model_id = model_id
            self._persist_meta_locked()
            return profile

    def estimate_fit(
        self,
        model_id: str,
        *,
        hardware: HardwareProfile | None = None,
        tuning: ModelTuningConfig | None = None,
        vision_active: bool = False,
    ) -> MemoryFitEstimate:
        with self._lock:
            profile = self.require(model_id)
            hw = hardware if hardware is not None else self._hardware
        return estimate_memory_fit(profile, hw, tuning=tuning, vision_active=vision_active)

    def reload(self) -> None:
        """Reload all persisted profiles and active model selection from storage."""
        with self._lock:
            self._profiles.clear()
            self._load_or_seed(seed_defaults=True)

    # ------------------------------------------------------------------
    # Persistence helpers (State SQLite or atomic JSON fallback)
    # ------------------------------------------------------------------
    def _load_or_seed(self, *, seed_defaults: bool) -> None:
        loaded_profiles: dict[str, ModelProfile] = {}
        meta: dict[str, str] = {}

        if self._state is not None and hasattr(self._state, "load_model_profiles"):
            raw_profiles = self._state.load_model_profiles()
            for mid, payload in raw_profiles.items():
                try:
                    loaded_profiles[mid] = ModelProfile.from_dict(payload)
                except Exception:
                    continue
            meta = self._state.load_model_registry_meta()
        elif self._storage_path is not None and self._storage_path.is_file():
            try:
                raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for mid, payload in (raw.get("profiles") or {}).items():
                        try:
                            loaded_profiles[mid] = ModelProfile.from_dict(payload)
                        except Exception:
                            continue
                    if raw.get("active_model_id"):
                        meta["active_model_id"] = str(raw["active_model_id"])
                    if raw.get("last_known_good_model_id"):
                        meta["last_known_good_model_id"] = str(raw["last_known_good_model_id"])
                    if raw.get("harness_override"):
                        meta["harness_override"] = str(raw["harness_override"])
            except (OSError, ValueError):
                pass

        seeded_any = False
        for retired_id in RETIRED_MODEL_IDS:
            if loaded_profiles.pop(retired_id, None) is not None:
                seeded_any = True
                if self._state is not None and hasattr(self._state, "delete_model_profile"):
                    self._state.delete_model_profile(retired_id)

        self._profiles.update(loaded_profiles)

        if seed_defaults:
            for default_profile in build_default_model_profiles(self._hardware):
                if default_profile.id not in self._profiles:
                    self._profiles[default_profile.id] = default_profile
                    seeded_any = True
                else:
                    existing = self._profiles[default_profile.id]
                    # Saved copies keep the shape figures of the build that saved them; nothing edits them.
                    shape = {name: getattr(default_profile, name) for name in _MODEL_SHAPE_FIELDS}
                    if any(getattr(existing, name) != value for name, value in shape.items()):
                        existing = replace(existing, **shape)
                        self._profiles[default_profile.id] = existing
                        seeded_any = True
                    if (
                        existing.download_repo is None and default_profile.download_repo is not None
                    ) or (
                        existing.download_gguf_file is None and default_profile.download_gguf_file is not None
                    ):
                        self._profiles[default_profile.id] = replace(
                            existing,
                            download_repo=existing.download_repo or default_profile.download_repo,
                            download_gguf_file=existing.download_gguf_file or default_profile.download_gguf_file,
                            download_mmproj_file=existing.download_mmproj_file or default_profile.download_mmproj_file,
                        )
                        seeded_any = True

        if self._auto_discover_local:
            discovered_updates = self.sync_discovered_local_models()
            if discovered_updates > 0:
                seeded_any = True

        active_id = meta.get("active_model_id")
        if active_id and active_id in self._profiles:
            self._active_model_id = active_id
        elif DEFAULT_MODEL_ID in self._profiles:
            self._active_model_id = DEFAULT_MODEL_ID
        else:
            self._active_model_id = next(iter(self._profiles))

        lkg_id = meta.get("last_known_good_model_id")
        if lkg_id and lkg_id in self._profiles:
            self._last_known_good_model_id = lkg_id
        else:
            self._last_known_good_model_id = self._active_model_id

        saved_override = str(meta.get("harness_override", "auto")).strip().lower()
        self._harness_override = (
            saved_override if saved_override in VALID_HARNESS_OVERRIDES else "auto"  # type: ignore[assignment]
        )

        if seeded_any or not meta:
            self._persist_all_locked()

    def _persist_profile_locked(self, profile: ModelProfile) -> None:
        if self._state is not None and hasattr(self._state, "save_model_profile"):
            self._state.save_model_profile(profile.id, profile.to_dict())
        elif self._storage_path is not None:
            self._write_json_locked()

    def _persist_meta_locked(self) -> None:
        if self._state is not None and hasattr(self._state, "save_model_registry_meta"):
            self._state.save_model_registry_meta(
                {
                    "active_model_id": self._active_model_id,
                    "last_known_good_model_id": self._last_known_good_model_id,
                    "harness_override": self._harness_override,
                }
            )
        elif self._storage_path is not None:
            self._write_json_locked()

    def _persist_all_locked(self) -> None:
        if self._state is not None and hasattr(self._state, "save_model_profile"):
            for profile in self._profiles.values():
                self._state.save_model_profile(profile.id, profile.to_dict())
            self._persist_meta_locked()
        elif self._storage_path is not None:
            self._write_json_locked()

    def _write_json_locked(self) -> None:
        assert self._storage_path is not None
        payload = {
            "schema_version": 1,
            "active_model_id": self._active_model_id,
            "last_known_good_model_id": self._last_known_good_model_id,
            "harness_override": self._harness_override,
            "profiles": {mid: p.to_dict() for mid, p in self._profiles.items()},
        }
        atomic_write_json(self._storage_path, payload)
