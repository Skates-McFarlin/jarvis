"""Versioned LoRA GGUF adapter registry with path containment and safe activation/rollback.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
Local `.gguf` adapter files and manifest live under `<state_dir>/lora/` and stay untracked.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import threading
from typing import Any, Mapping

from .config import JarvisError
from .persistence import atomic_write_json
from .time_utils import utc_iso_now as _utc_now


logger = logging.getLogger(__name__)

LORA_DIR_NAME = "lora"
MANIFEST_FILENAME = "manifest.json"
MANIFEST_VERSION = 1

VALID_ADAPTER_STATUSES = frozenset({"candidate", "active", "rolled_back"})
DEFAULT_LORA_SCALE = 1.0
MAX_LORA_SCALE = 2.0

_ADAPTER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Cache base-model SHA-256 by (resolved path, size, mtime_ns) to avoid re-hashing unchanged multi-GB GGUFs.
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_SHA256_CACHE_LOCK = threading.Lock()


def validate_adapter_id(adapter_id: str) -> str:
    """Validate an adapter identifier (safe single-segment identifier without path separators)."""
    if not isinstance(adapter_id, str):
        raise JarvisError("LoRA adapter_id must be a string.")
    cleaned = adapter_id.strip()
    if not cleaned or ".." in cleaned or not _ADAPTER_ID_RE.fullmatch(cleaned):
        raise JarvisError(
            "LoRA adapter_id must be 1-128 characters of letters, digits, '.', '_' or '-' "
            "(starting with a letter or digit, without '..')."
        )
    return cleaned


def validate_scale(scale: Any) -> float:
    """Validate LoRA adapter scale (> 0.0 and <= 2.0)."""
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise JarvisError("LoRA scale must be a number greater than 0 and at most 2.0.")
    value = float(scale)
    if not math.isfinite(value) or value <= 0.0 or value > MAX_LORA_SCALE:
        raise JarvisError("LoRA scale must be greater than 0 and at most 2.0.")
    return value


def validate_status(status: str) -> str:
    """Validate adapter lifecycle status."""
    if not isinstance(status, str) or status not in VALID_ADAPTER_STATUSES:
        raise JarvisError(
            f"Unsupported LoRA adapter status: {status!r}. "
            f"Expected one of {', '.join(sorted(VALID_ADAPTER_STATUSES))}."
        )
    return status


def validate_sha256(digest: str | None) -> str | None:
    """Normalize and validate an optional SHA-256 hex digest."""
    if digest is None:
        return None
    if not isinstance(digest, str):
        raise JarvisError("base_model_sha256 must be a 64-character hex string or null.")
    cleaned = digest.strip().lower()
    if not cleaned:
        return None
    if not _SHA256_RE.fullmatch(cleaned):
        raise JarvisError("base_model_sha256 must be a 64-character lowercase hex SHA-256 digest.")
    return cleaned


def resolve_contained_adapter_path(lora_dir: Path, raw_path: str | Path) -> Path:
    """Resolve raw_path and guarantee it stays strictly inside lora_dir with a .gguf extension.

    Rejects path traversal (`..`), arbitrary external host paths, drive-relative paths,
    and symlinks escaping `lora_dir`.
    """
    if isinstance(raw_path, Path):
        raw_str = str(raw_path)
    elif isinstance(raw_path, str):
        raw_str = raw_path
    else:
        raise JarvisError("LoRA adapter path must be a string or Path.")

    if not raw_str.strip() or "\x00" in raw_str:
        raise JarvisError("LoRA adapter path must be a non-empty path inside the local lora directory.")

    root = Path(lora_dir).resolve(strict=False)
    candidate = Path(raw_str)
    if not candidate.is_absolute():
        if candidate.drive or candidate.root:
            raise JarvisError("LoRA adapter path must stay inside the local lora directory.")
        target = root / candidate
    else:
        target = candidate

    resolved = target.resolve(strict=False)
    try:
        rel = resolved.relative_to(root)
    except ValueError as exc:
        raise JarvisError(
            f"LoRA adapter path {raw_str!r} escapes the local lora directory ({root})."
        ) from exc

    if rel == Path(".") or not rel.parts:
        raise JarvisError("LoRA adapter path must point to a .gguf file inside the local lora directory.")
    if resolved.suffix.lower() != ".gguf":
        raise JarvisError(f"LoRA adapter file must have a .gguf extension: {raw_str!r}.")
    return resolved


def compute_file_sha256(path: Path) -> str:
    """Stream SHA-256 digest of a file in 1 MiB chunks."""
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    cache_key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    with _SHA256_CACHE_LOCK:
        cached = _SHA256_CACHE.get(cache_key)
    if cached is not None:
        return cached

    hasher = hashlib.sha256()
    with resolved.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    with _SHA256_CACHE_LOCK:
        if len(_SHA256_CACHE) > 64:
            _SHA256_CACHE.clear()
        _SHA256_CACHE[cache_key] = digest
    return digest


@dataclass(frozen=True)
class LoraAdapter:
    """Metadata for one versioned Q8_0 .gguf LoRA adapter."""

    adapter_id: str
    path: str
    base_model_id: str
    base_model_sha256: str | None = None
    created_at: str = ""
    status: str = "candidate"
    scale: float = DEFAULT_LORA_SCALE
    eval_notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "adapter_id", validate_adapter_id(self.adapter_id))
        if not isinstance(self.path, str) or not self.path.strip():
            raise JarvisError("LoRA adapter path must be a non-empty string.")
        if not isinstance(self.base_model_id, str) or not self.base_model_id.strip():
            raise JarvisError("LoRA base_model_id must be a non-empty string.")
        object.__setattr__(self, "base_model_id", self.base_model_id.strip())
        object.__setattr__(self, "base_model_sha256", validate_sha256(self.base_model_sha256))
        object.__setattr__(self, "created_at", str(self.created_at or _utc_now()))
        object.__setattr__(self, "status", validate_status(self.status))
        object.__setattr__(self, "scale", validate_scale(self.scale))
        object.__setattr__(self, "eval_notes", str(self.eval_notes or ""))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, default_scale: float = DEFAULT_LORA_SCALE) -> LoraAdapter:
        if not isinstance(data, Mapping):
            raise JarvisError("LoRA adapter entry must be a JSON object.")
        raw_scale = data.get("scale", default_scale)
        return cls(
            adapter_id=str(data.get("adapter_id", "")),
            path=str(data.get("path", "")),
            base_model_id=str(data.get("base_model_id", "")),
            base_model_sha256=data.get("base_model_sha256"),
            created_at=str(data.get("created_at", "")),
            status=str(data.get("status", "candidate")),
            scale=validate_scale(raw_scale),
            eval_notes=str(data.get("eval_notes", "")),
        )


@dataclass(frozen=True)
class ResolvedLoraAdapter:
    """A verified, active LoRA adapter ready to be appended to llama-server argv."""

    adapter: LoraAdapter
    path: Path
    scale: float


class LoraRegistry:
    """Persisted manifest of versioned LoRA adapters stored under `<state_dir>/lora/`."""

    def __init__(self, state_dir: Path, *, default_scale: float = DEFAULT_LORA_SCALE) -> None:
        self._lock = threading.RLock()
        self.state_dir = Path(state_dir)
        self.lora_dir = self.state_dir / LORA_DIR_NAME
        self.manifest_path = self.lora_dir / MANIFEST_FILENAME
        self.default_scale = validate_scale(default_scale)

    def _load_manifest_locked(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            return {
                "version": MANIFEST_VERSION,
                "active_adapter_id": None,
                "history": [],
                "adapters": [],
            }
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise JarvisError(f"Could not read LoRA manifest {self.manifest_path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise JarvisError(f"Invalid LoRA manifest format in {self.manifest_path}.")
        adapters_raw = raw.get("adapters", [])
        if not isinstance(adapters_raw, list):
            raise JarvisError(f"Invalid adapters list in LoRA manifest {self.manifest_path}.")
        history_raw = raw.get("history", [])
        if not isinstance(history_raw, list):
            history_raw = []
        active_id = raw.get("active_adapter_id")
        if active_id is not None and not isinstance(active_id, str):
            active_id = None
        return {
            "version": int(raw.get("version", MANIFEST_VERSION)),
            "active_adapter_id": active_id or None,
            "history": [str(item) for item in history_raw if isinstance(item, str) and item.strip()],
            "adapters": [
                LoraAdapter.from_dict(item, default_scale=self.default_scale)
                for item in adapters_raw
            ],
        }

    def _save_manifest_locked(self, data: Mapping[str, Any]) -> None:
        self.lora_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": MANIFEST_VERSION,
            "active_adapter_id": data.get("active_adapter_id"),
            "history": list(data.get("history", [])),
            "adapters": [
                adapter.to_dict() if isinstance(adapter, LoraAdapter) else dict(adapter)
                for adapter in data.get("adapters", [])
            ],
        }
        atomic_write_json(self.manifest_path, payload)

    @property
    def active_adapter_id(self) -> str | None:
        with self._lock:
            manifest = self._load_manifest_locked()
            return manifest["active_adapter_id"]

    def resolve_adapter_path(self, adapter: LoraAdapter) -> Path:
        """Resolve an adapter's GGUF path while strictly enforcing containment inside `<state_dir>/lora/`."""
        return resolve_contained_adapter_path(self.lora_dir, adapter.path)

    def register(
        self,
        adapter_id: str,
        path: str | Path,
        base_model_id: str,
        *,
        base_model_sha256: str | None = None,
        scale: float | None = None,
        eval_notes: str = "",
        created_at: str | None = None,
        status: str = "candidate",
        overwrite: bool = False,
    ) -> LoraAdapter:
        """Register a versioned LoRA adapter whose file path is contained inside `<state_dir>/lora/`."""
        resolved = resolve_contained_adapter_path(self.lora_dir, path)
        root = self.lora_dir.resolve(strict=False)
        rel_posix = resolved.relative_to(root).as_posix()
        resolved_scale = self.default_scale if scale is None else validate_scale(scale)
        validated_status = validate_status(status)

        if validated_status == "active" and not resolved.is_file():
            raise JarvisError(f"Cannot register active LoRA adapter {adapter_id!r}: file not found at {resolved}.")

        entry = LoraAdapter(
            adapter_id=adapter_id,
            path=rel_posix,
            base_model_id=base_model_id,
            base_model_sha256=base_model_sha256,
            created_at=created_at or _utc_now(),
            status=validated_status,
            scale=resolved_scale,
            eval_notes=eval_notes,
        )

        with self._lock:
            manifest = self._load_manifest_locked()
            adapters: list[LoraAdapter] = list(manifest["adapters"])
            existing_idx = next(
                (idx for idx, item in enumerate(adapters) if item.adapter_id == entry.adapter_id),
                None,
            )
            if existing_idx is not None and not overwrite:
                raise JarvisError(f"LoRA adapter {entry.adapter_id!r} is already registered.")

            history: list[str] = list(manifest["history"])
            active_id: str | None = manifest["active_adapter_id"]

            if validated_status == "active":
                if active_id and active_id != entry.adapter_id:
                    if not history or history[-1] != active_id:
                        history.append(active_id)
                    adapters = [
                        LoraAdapter(**(item.to_dict() | {"status": "candidate"}))
                        if item.adapter_id == active_id and item.status == "active"
                        else item
                        for item in adapters
                    ]
                active_id = entry.adapter_id

            if existing_idx is not None:
                adapters[existing_idx] = entry
            else:
                adapters.append(entry)

            manifest["adapters"] = adapters
            manifest["active_adapter_id"] = active_id
            manifest["history"] = history
            self._save_manifest_locked(manifest)
            return entry

    def list_adapters(
        self,
        *,
        base_model_id: str | None = None,
        status: str | None = None,
    ) -> list[LoraAdapter]:
        """List registered adapters, optionally filtered by base_model_id or status."""
        if status is not None:
            validate_status(status)
        with self._lock:
            manifest = self._load_manifest_locked()
            adapters: list[LoraAdapter] = list(manifest["adapters"])
        if base_model_id is not None:
            adapters = [item for item in adapters if item.base_model_id == base_model_id]
        if status is not None:
            adapters = [item for item in adapters if item.status == status]
        return adapters

    def get(self, adapter_id: str) -> LoraAdapter | None:
        cleaned = validate_adapter_id(adapter_id)
        with self._lock:
            manifest = self._load_manifest_locked()
            for item in manifest["adapters"]:
                if item.adapter_id == cleaned:
                    return item
        return None

    def get_active(self) -> LoraAdapter | None:
        with self._lock:
            manifest = self._load_manifest_locked()
            active_id = manifest["active_adapter_id"]
            if active_id:
                for item in manifest["adapters"]:
                    if item.adapter_id == active_id and item.status == "active":
                        return item
            for item in manifest["adapters"]:
                if item.status == "active":
                    return item
        return None

    def activate(self, adapter_id: str, *, scale: float | None = None) -> LoraAdapter:
        """Verify containment and file existence, then mark adapter_id as the active LoRA adapter."""
        cleaned_id = validate_adapter_id(adapter_id)
        new_scale = validate_scale(scale) if scale is not None else None

        with self._lock:
            manifest = self._load_manifest_locked()
            adapters: list[LoraAdapter] = list(manifest["adapters"])
            target_idx = next(
                (idx for idx, item in enumerate(adapters) if item.adapter_id == cleaned_id),
                None,
            )
            if target_idx is None:
                raise JarvisError(f"LoRA adapter {cleaned_id!r} was not found in {self.manifest_path}.")

            target = adapters[target_idx]
            resolved = self.resolve_adapter_path(target)
            if not resolved.is_file():
                raise JarvisError(
                    f"Cannot activate LoRA adapter {cleaned_id!r}: GGUF file is missing at {resolved}."
                )

            prev_active_id: str | None = manifest["active_adapter_id"]
            history: list[str] = list(manifest["history"])

            if prev_active_id and prev_active_id != cleaned_id:
                if not history or history[-1] != prev_active_id:
                    history.append(prev_active_id)

            updated_adapters: list[LoraAdapter] = []
            activated: LoraAdapter | None = None
            for item in adapters:
                if item.adapter_id == cleaned_id:
                    updated = LoraAdapter(
                        **(item.to_dict() | {
                            "status": "active",
                            "scale": new_scale if new_scale is not None else item.scale,
                        })
                    )
                    activated = updated
                    updated_adapters.append(updated)
                elif item.status == "active":
                    updated_adapters.append(LoraAdapter(**(item.to_dict() | {"status": "candidate"})))
                else:
                    updated_adapters.append(item)

            assert activated is not None
            manifest["adapters"] = updated_adapters
            manifest["active_adapter_id"] = cleaned_id
            manifest["history"] = history
            self._save_manifest_locked(manifest)
            return activated

    def disable(self) -> dict[str, Any]:
        """Disable the currently active LoRA adapter without deleting any files."""
        with self._lock:
            manifest = self._load_manifest_locked()
            prev_active_id: str | None = manifest["active_adapter_id"]
            adapters: list[LoraAdapter] = []
            for item in manifest["adapters"]:
                if item.status == "active":
                    if prev_active_id is None:
                        prev_active_id = item.adapter_id
                    adapters.append(LoraAdapter(**(item.to_dict() | {"status": "candidate"})))
                else:
                    adapters.append(item)
            manifest["adapters"] = adapters
            manifest["active_adapter_id"] = None
            self._save_manifest_locked(manifest)
            return {
                "status": "disabled",
                "previous_adapter_id": prev_active_id,
                "active_adapter_id": None,
            }

    def rollback(self) -> dict[str, Any]:
        """Roll back the active adapter to the previous valid active adapter, or disable LoRA."""
        with self._lock:
            manifest = self._load_manifest_locked()
            adapters: list[LoraAdapter] = list(manifest["adapters"])
            by_id = {item.adapter_id: item for item in adapters}
            prev_active_id: str | None = manifest["active_adapter_id"]
            if prev_active_id is None:
                active_item = next((item for item in adapters if item.status == "active"), None)
                prev_active_id = active_item.adapter_id if active_item is not None else None

            if prev_active_id is None:
                return {
                    "status": "disabled",
                    "rolled_back_adapter_id": None,
                    "active_adapter_id": None,
                    "adapter": None,
                }

            history: list[str] = list(manifest["history"])
            restored_id: str | None = None
            while history:
                candidate_id = history.pop()
                if candidate_id == prev_active_id:
                    continue
                candidate = by_id.get(candidate_id)
                if candidate is None:
                    continue
                try:
                    resolved = self.resolve_adapter_path(candidate)
                except JarvisError:
                    continue
                if resolved.is_file():
                    restored_id = candidate_id
                    break

            updated_adapters: list[LoraAdapter] = []
            restored_adapter: LoraAdapter | None = None
            for item in adapters:
                if item.adapter_id == prev_active_id:
                    updated_adapters.append(LoraAdapter(**(item.to_dict() | {"status": "rolled_back"})))
                elif restored_id is not None and item.adapter_id == restored_id:
                    restored_adapter = LoraAdapter(**(item.to_dict() | {"status": "active"}))
                    updated_adapters.append(restored_adapter)
                elif item.status == "active":
                    updated_adapters.append(LoraAdapter(**(item.to_dict() | {"status": "candidate"})))
                else:
                    updated_adapters.append(item)

            manifest["adapters"] = updated_adapters
            manifest["active_adapter_id"] = restored_id
            manifest["history"] = history
            self._save_manifest_locked(manifest)

            if restored_adapter is not None:
                return {
                    "status": "rolled_back",
                    "rolled_back_adapter_id": prev_active_id,
                    "active_adapter_id": restored_adapter.adapter_id,
                    "adapter": restored_adapter.to_dict(),
                }
            return {
                "status": "disabled",
                "rolled_back_adapter_id": prev_active_id,
                "active_adapter_id": None,
                "adapter": None,
            }

    def resolve_for_model(
        self,
        base_model_id: str,
        *,
        base_model_path: Path | None = None,
        adapter_id: str | None = None,
        enabled: bool = True,
    ) -> ResolvedLoraAdapter | None:
        """Resolve and verify the active adapter for base_model_id; log a warning and return None on any mismatch."""
        if not enabled:
            return None

        try:
            requested_id = adapter_id.strip() if isinstance(adapter_id, str) else ""
            if requested_id:
                adapter = self.get(requested_id)
                if adapter is None:
                    logger.warning(
                        "Skipping LoRA load: configured active_adapter %r is not registered in %s.",
                        requested_id,
                        self.manifest_path,
                    )
                    return None
            else:
                adapter = self.get_active()
                if adapter is None:
                    return None
        except (JarvisError, OSError, ValueError) as exc:
            logger.warning("Skipping LoRA load due to unreadable registry: %s", exc)
            return None

        if adapter.base_model_id != base_model_id:
            logger.warning(
                "Skipping LoRA adapter %r: targets base model %r, but loading %r.",
                adapter.adapter_id,
                adapter.base_model_id,
                base_model_id,
            )
            return None

        try:
            resolved_path = self.resolve_adapter_path(adapter)
        except JarvisError as exc:
            logger.warning("Skipping LoRA adapter %r: %s", adapter.adapter_id, exc)
            return None

        if not resolved_path.is_file():
            logger.warning(
                "Skipping LoRA adapter %r: GGUF file is missing at %s.",
                adapter.adapter_id,
                resolved_path,
            )
            return None

        if adapter.base_model_sha256:
            if base_model_path is None or not Path(base_model_path).is_file():
                logger.warning(
                    "Skipping LoRA adapter %r: cannot verify base_model_sha256 because base model path is unavailable.",
                    adapter.adapter_id,
                )
                return None
            try:
                actual_sha256 = compute_file_sha256(Path(base_model_path))
            except OSError as exc:
                logger.warning(
                    "Skipping LoRA adapter %r: could not hash base model %s (%s).",
                    adapter.adapter_id,
                    base_model_path,
                    exc,
                )
                return None
            if actual_sha256 != adapter.base_model_sha256:
                logger.warning(
                    "Skipping LoRA adapter %r: base model SHA-256 mismatch for %r (expected %s, got %s).",
                    adapter.adapter_id,
                    base_model_id,
                    adapter.base_model_sha256,
                    actual_sha256,
                )
                return None

        try:
            scale = validate_scale(adapter.scale)
        except JarvisError as exc:
            logger.warning("Skipping LoRA adapter %r: %s", adapter.adapter_id, exc)
            return None

        return ResolvedLoraAdapter(adapter=adapter, path=resolved_path, scale=scale)
