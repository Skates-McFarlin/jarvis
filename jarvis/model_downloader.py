"""Resumable background GGUF / mmproj model downloader for Jarvis.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
Downloads catalog models from Hugging Face into ~/JarvisModels using atomic .part
files with HTTP Range resume support and cancellation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import threading
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import JarvisError
from .model_registry import ModelProfile, default_model_dir


HF_BASE_URL = "https://huggingface.co"
_CHUNK_BYTES = 1024 * 512  # 512 KiB
_USER_AGENT = "Jarvis-Desktop/1.0"


@dataclass(frozen=True)
class ModelDownloadState:
    """Snapshot of a model download job."""

    model_id: str
    status: str = "idle"  # "idle" | "downloading" | "completed" | "failed" | "canceled"
    downloaded_bytes: int = 0
    total_bytes: int = 0
    progress: float = 0.0
    current_file: str = ""
    error: str = ""
    gguf_path: str = ""
    mmproj_path: str = ""

    @property
    def detail_text(self) -> str:
        if self.status == "downloading":
            pct = int(round(self.progress * 100))
            dl_gb = self.downloaded_bytes / (1024 ** 3)
            if self.total_bytes > 0:
                tot_gb = self.total_bytes / (1024 ** 3)
                return f"Downloading {pct}% ({dl_gb:.2f} / {tot_gb:.2f} GB)"
            return f"Downloading ({dl_gb:.2f} GB)"
        if self.status == "completed":
            return "Downloaded"
        if self.status == "canceled":
            return "Canceled"
        if self.status == "failed":
            return self.error or "Download failed"
        return ""


class ModelDownloadManager:
    """Manages concurrent/queued Hugging Face GGUF downloads into ~/JarvisModels."""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        on_state_changed: Callable[[ModelDownloadState], None] | None = None,
        on_completed: Callable[[str, Path, Path | None], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._model_dir = Path(model_dir) if model_dir is not None else default_model_dir()
        self._on_state_changed = on_state_changed
        self._on_completed = on_completed
        self._states: dict[str, ModelDownloadState] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}

    @property
    def model_dir(self) -> Path:
        return self._model_dir

    def get_state(self, model_id: str) -> ModelDownloadState | None:
        with self._lock:
            return self._states.get(model_id)

    def is_downloading(self, model_id: str) -> bool:
        with self._lock:
            st = self._states.get(model_id)
            return st is not None and st.status == "downloading"

    def start_download(self, profile: ModelProfile) -> ModelDownloadState:
        """Start downloading a profile's GGUF (and companion mmproj if configured) in a background thread."""
        if not profile.download_repo or not profile.download_gguf_file:
            raise JarvisError(f"Model {profile.name} does not have a configured download source.")

        with self._lock:
            existing = self._states.get(profile.id)
            if existing is not None and existing.status == "downloading":
                return existing

            cancel_event = threading.Event()
            self._cancel_flags[profile.id] = cancel_event
            state = ModelDownloadState(
                model_id=profile.id,
                status="downloading",
                current_file=profile.download_gguf_file,
            )
            self._states[profile.id] = state
            self._emit_state(state)

            worker = threading.Thread(
                target=self._run_download,
                args=(profile, cancel_event),
                name=f"jarvis-dl-{profile.id}",
                daemon=True,
            )
            self._threads[profile.id] = worker
            worker.start()
            return state

    def cancel_download(self, model_id: str) -> bool:
        with self._lock:
            flag = self._cancel_flags.get(model_id)
            if flag is None:
                return False
            flag.set()
            return True

    def cancel_all(self) -> None:
        with self._lock:
            for flag in self._cancel_flags.values():
                flag.set()

    def _emit_state(self, state: ModelDownloadState) -> None:
        with self._lock:
            self._states[state.model_id] = state
        cb = self._on_state_changed
        if cb is not None:
            try:
                cb(state)
            except Exception:
                pass

    def _local_filenames(self, profile: ModelProfile) -> list[tuple[str, Path]]:
        """Build ordered list of (remote_url, local_target_path) files to download."""
        assert profile.download_repo and profile.download_gguf_file
        repo = profile.download_repo.strip("/")
        gguf_local_name = Path(profile.gguf_path).name if profile.gguf_path else profile.download_gguf_file
        if not gguf_local_name.lower().endswith(".gguf"):
            gguf_local_name = profile.download_gguf_file
        files: list[tuple[str, Path]] = [
            (
                f"{HF_BASE_URL}/{repo}/resolve/main/{profile.download_gguf_file}",
                self._model_dir / gguf_local_name,
            )
        ]
        if profile.download_mmproj_file and profile.capabilities.vision:
            mm_local_name = (
                Path(profile.mmproj_path).name
                if profile.mmproj_path
                else f"mmproj-{profile.id}.gguf"
            )
            if not mm_local_name.lower().endswith(".gguf"):
                mm_local_name = f"mmproj-{profile.id}.gguf"
            files.append(
                (
                    f"{HF_BASE_URL}/{repo}/resolve/main/{profile.download_mmproj_file}",
                    self._model_dir / mm_local_name,
                )
            )
        return files

    def _run_download(self, profile: ModelProfile, cancel_event: threading.Event) -> None:
        try:
            self._model_dir.mkdir(parents=True, exist_ok=True)
            targets = self._local_filenames(profile)

            # Estimate total bytes across all files (fallback to profile estimates until Content-Length is known).
            file_totals: list[int] = [0] * len(targets)
            file_done: list[int] = [0] * len(targets)

            for idx, (url, dest) in enumerate(targets):
                if cancel_event.is_set():
                    self._emit_state(ModelDownloadState(model_id=profile.id, status="canceled"))
                    return

                if dest.is_file() and dest.stat().st_size > 0:
                    size = dest.stat().st_size
                    file_totals[idx] = size
                    file_done[idx] = size
                    continue

                part_path = Path(f"{dest}.part")
                existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
                headers = {"User-Agent": _USER_AGENT}
                if existing_bytes > 0:
                    headers["Range"] = f"bytes={existing_bytes}-"

                req = Request(url, headers=headers)
                try:
                    resp = urlopen(req, timeout=30)
                except HTTPError as exc:
                    if exc.code == 416 and existing_bytes > 0:
                        # Range not satisfiable usually means the partial file is already complete.
                        part_path.replace(dest)
                        size = dest.stat().st_size
                        file_totals[idx] = size
                        file_done[idx] = size
                        continue
                    raise

                with resp:
                    status_code = getattr(resp, "status", 200)
                    content_length = int(resp.headers.get("Content-Length") or 0)
                    if status_code == 206 and existing_bytes > 0:
                        file_total = existing_bytes + content_length
                        open_mode = "ab"
                    else:
                        existing_bytes = 0
                        file_total = content_length
                        open_mode = "wb"

                    file_totals[idx] = file_total
                    file_done[idx] = existing_bytes

                    # Estimate remaining files' sizes if not yet fetched so overall progress is smooth.
                    est_total = sum(file_totals)
                    if idx == 0 and len(targets) > 1 and file_totals[1] == 0:
                        est_total += max(0, profile.estimated_mmproj_mib * 1024 * 1024)

                    last_emit_bytes = existing_bytes
                    with part_path.open(open_mode) as handle:
                        while True:
                            if cancel_event.is_set():
                                self._emit_state(ModelDownloadState(model_id=profile.id, status="canceled"))
                                return
                            chunk = resp.read(_CHUNK_BYTES)
                            if not chunk:
                                break
                            handle.write(chunk)
                            file_done[idx] += len(chunk)
                            if file_done[idx] - last_emit_bytes >= 2 * 1024 * 1024:
                                last_emit_bytes = file_done[idx]
                                done_all = sum(file_done)
                                prog = min(0.99, done_all / est_total) if est_total > 0 else 0.0
                                self._emit_state(
                                    ModelDownloadState(
                                        model_id=profile.id,
                                        status="downloading",
                                        downloaded_bytes=done_all,
                                        total_bytes=est_total,
                                        progress=prog,
                                        current_file=dest.name,
                                    )
                                )

                # A dropped connection ends the read without an error. Keep the partial file so a retry resumes.
                if file_total and file_done[idx] != file_total:
                    raise JarvisError(f"The download of {dest.name} was interrupted. Try again to resume it.")
                part_path.replace(dest)

            gguf_dest = targets[0][1]
            mmproj_dest = targets[1][1] if len(targets) > 1 else None
            total_done = sum(p.stat().st_size for _, p in targets if p.is_file())
            completed_state = ModelDownloadState(
                model_id=profile.id,
                status="completed",
                downloaded_bytes=total_done,
                total_bytes=total_done,
                progress=1.0,
                current_file=gguf_dest.name,
                gguf_path=str(gguf_dest),
                mmproj_path=str(mmproj_dest) if mmproj_dest is not None else "",
            )
            if self._on_completed is not None:
                try:
                    self._on_completed(profile.id, gguf_dest, mmproj_dest)
                except Exception:
                    pass
            self._emit_state(completed_state)
        except (HTTPError, URLError, OSError, JarvisError) as exc:
            self._emit_state(
                ModelDownloadState(
                    model_id=profile.id,
                    status="failed",
                    error=str(exc),
                )
            )
        except Exception as exc:
            self._emit_state(
                ModelDownloadState(
                    model_id=profile.id,
                    status="failed",
                    error=f"Unexpected download error: {exc}",
                )
            )
