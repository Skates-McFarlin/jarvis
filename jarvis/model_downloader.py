"""Resumable background GGUF / mmproj model downloader for Jarvis.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
Downloads catalog models from Hugging Face into ~/JarvisModels using .part files with
HTTP Range resume support and cancellation. A file gets its final name only after its
size and SHA-256 match the pin in model_registry. Every connection, redirects included,
is HTTPS to a public address.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import http.client
from pathlib import Path
import socket
import threading
from typing import Callable, Iterator
from urllib.parse import urljoin, urlsplit, urlunsplit

from .config import JarvisError
from .model_registry import MODEL_FILE_PINS, ModelFilePin, ModelProfile, default_model_dir
from .public_http import TLS, public_url, resolve_public
from .tool_schema import ToolError


HF_BASE_URL = "https://huggingface.co"
_CHUNK_BYTES = 1024 * 512  # 512 KiB
_USER_AGENT = "Jarvis-Desktop/1.0"
_CONNECT_SECONDS = 10
_READ_SECONDS = 30
_MAX_REDIRECTS = 5


class _Canceled(Exception):
    pass


def _connect(host: str) -> socket.socket:
    """Open TLS to a public address of host, using the addresses that were checked."""
    for family, kind, protocol, _, address in resolve_public(host, 443):
        raw = socket.socket(family, kind, protocol)
        try:
            raw.settimeout(_CONNECT_SECONDS)
            raw.connect(address)
        except OSError:
            raw.close()
            continue
        try:
            raw.settimeout(_READ_SECONDS)
            return TLS.wrap_socket(raw, server_hostname=host)
        except BaseException:
            raw.close()
            raise
    raise OSError(f"Could not connect to {host}.")


@contextmanager
def _open_url(url: str, offset: int) -> Iterator[http.client.HTTPResponse]:
    """GET url from offset, checking the destination of each redirect before connecting to it."""
    headers = {"User-Agent": _USER_AGENT, "Accept-Encoding": "identity", "Connection": "close"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    for _ in range(_MAX_REDIRECTS + 1):
        try:
            url = public_url(url)
            parsed = urlsplit(url)
            if parsed.scheme != "https":
                raise ToolError("destination_denied", "Model downloads require HTTPS.")
            sock = _connect(parsed.hostname)
        except ToolError:
            raise JarvisError("The download was stopped because it led to an address that is not public HTTPS.") from None
        connection = http.client.HTTPConnection(parsed.netloc)
        connection.auto_open = False
        connection.sock = sock
        try:
            connection.request("GET", urlunsplit(("", "", parsed.path, parsed.query, "")), headers=headers)
            with connection.getresponse() as response:
                if response.status not in {301, 302, 303, 307, 308}:
                    yield response
                    return
                url = urljoin(url, response.getheader("Location", ""))
        finally:
            connection.close()
            sock.close()
    raise JarvisError("The download was redirected too many times.")


def _matches_pin(path: Path, pin: ModelFilePin, cancel_event: threading.Event) -> bool:
    if path.stat().st_size != pin.size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES * 8):
            if cancel_event.is_set():
                raise _Canceled
            digest.update(chunk)
    return digest.hexdigest() == pin.sha256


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
    verifying: bool = False

    @property
    def detail_text(self) -> str:
        if self.status == "downloading":
            if self.verifying:
                return "Checking the downloaded file"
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
        self._local_filenames(profile)  # Refuse a file without a pinned hash before starting.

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

    def _local_filenames(self, profile: ModelProfile) -> list[tuple[str, Path, ModelFilePin]]:
        """Build ordered list of (remote_url, local_target_path, pin) files to download."""
        assert profile.download_repo and profile.download_gguf_file
        repo = profile.download_repo.strip("/")

        def target(remote: str, local_rel: Path | str) -> tuple[str, Path, ModelFilePin]:
            pin = MODEL_FILE_PINS.get((repo, remote))
            if pin is None:
                raise JarvisError(f"Jarvis has no published checksum for {remote}, so it cannot download it safely.")
            return f"{HF_BASE_URL}/{repo}/resolve/{pin.revision}/{remote}", self._model_dir / local_rel, pin

        raw_gguf = Path(profile.gguf_path) if profile.gguf_path else Path(Path(profile.download_gguf_file).name)
        gguf_subdir = raw_gguf.parent if (not raw_gguf.is_absolute() and str(raw_gguf.parent) not in {"", "."}) else Path()
        gguf_local_name = raw_gguf.name if raw_gguf.name.lower().endswith(".gguf") else Path(profile.download_gguf_file).name
        gguf_rel = gguf_subdir / gguf_local_name if gguf_subdir != Path() else Path(gguf_local_name)
        files = [target(profile.download_gguf_file, gguf_rel)]

        for extra_remote in getattr(profile, "download_extra_files", ()) or ():
            extra_name = Path(extra_remote).name
            extra_rel = gguf_subdir / extra_name if gguf_subdir != Path() else Path(extra_name)
            files.append(target(extra_remote, extra_rel))

        if profile.download_mmproj_file and profile.capabilities.vision:
            raw_mm = Path(profile.mmproj_path) if profile.mmproj_path else Path(f"mmproj-{profile.id}.gguf")
            mm_name = raw_mm.name if raw_mm.name.lower().endswith(".gguf") else f"mmproj-{profile.id}.gguf"
            mm_subdir = raw_mm.parent if (not raw_mm.is_absolute() and str(raw_mm.parent) not in {"", "."}) else gguf_subdir
            mm_rel = mm_subdir / mm_name if mm_subdir != Path() else Path(mm_name)
            files.append(target(profile.download_mmproj_file, mm_rel))
        return files

    def _fetch_file(
        self,
        url: str,
        dest: Path,
        pin: ModelFilePin,
        cancel_event: threading.Event,
        report: Callable[..., None],
    ) -> None:
        """Download one file to dest, or raise and leave dest untouched."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size > 0:
            report(pin.size, verifying=True)
            if not _matches_pin(dest, pin, cancel_event):
                raise JarvisError(f"{dest} already exists but is not the published file. Move it aside, then try again.")
            return

        part_path = Path(f"{dest}.part")
        done = part_path.stat().st_size if part_path.is_file() else 0
        if done > pin.size:
            done = 0
        if done < pin.size:
            with _open_url(url, done) as resp:
                if resp.status == 206 and done:
                    if resp.getheader("Content-Range", "") != f"bytes {done}-{pin.size - 1}/{pin.size}":
                        raise JarvisError(f"The server sent the wrong part of {dest.name}. Try again later.")
                elif resp.status == 200:
                    done = 0
                    if resp.length is not None and resp.length != pin.size:
                        raise JarvisError(f"The server offered a different file from the published {dest.name}.")
                else:
                    raise JarvisError(f"The server could not provide {dest.name} (HTTP {resp.status}).")

                report(done)
                last_report = done
                with part_path.open("ab" if done else "wb") as handle:
                    while True:
                        if cancel_event.is_set():
                            raise _Canceled
                        chunk = resp.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        done += len(chunk)
                        if done > pin.size:
                            break
                        handle.write(chunk)
                        if done - last_report >= 2 * 1024 * 1024:
                            last_report = done
                            report(done)

        # A dropped connection ends the read without an error. Keep the partial file so a retry resumes.
        if done < pin.size:
            raise JarvisError(f"The download of {dest.name} was interrupted. Try again to resume it.")
        report(pin.size, verifying=True)
        if done > pin.size or not _matches_pin(part_path, pin, cancel_event):
            # Resuming from bad bytes can never succeed.
            part_path.unlink()
            raise JarvisError(f"{dest.name} did not match its published SHA-256, so it was deleted. Try again.")
        part_path.replace(dest)

    def _run_download(self, profile: ModelProfile, cancel_event: threading.Event) -> None:
        try:
            self._model_dir.mkdir(parents=True, exist_ok=True)
            targets = self._local_filenames(profile)
            total = sum(pin.size for _, _, pin in targets)
            finished = 0

            # The weights come last, because a model counts as downloaded once they are in place.
            for url, dest, pin in reversed(targets):
                if cancel_event.is_set():
                    raise _Canceled

                def report(done: int, *, verifying: bool = False) -> None:
                    self._emit_state(
                        ModelDownloadState(
                            model_id=profile.id,
                            status="downloading",
                            downloaded_bytes=finished + done,
                            total_bytes=total,
                            progress=min(0.99, (finished + done) / total),
                            current_file=dest.name,
                            verifying=verifying,
                        )
                    )

                self._fetch_file(url, dest, pin, cancel_event, report)
                finished += pin.size

            gguf_dest = targets[0][1]
            has_mmproj = bool(profile.download_mmproj_file and profile.capabilities.vision)
            mmproj_dest = targets[-1][1] if (has_mmproj and len(targets) > 1) else None
            completed_state = ModelDownloadState(
                model_id=profile.id,
                status="completed",
                downloaded_bytes=total,
                total_bytes=total,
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
        except _Canceled:
            self._emit_state(ModelDownloadState(model_id=profile.id, status="canceled"))
        except http.client.HTTPException:
            self._fail(profile.id, "The connection to the model server was interrupted. Try again to resume.")
        except (OSError, JarvisError) as exc:
            self._fail(profile.id, str(exc))
        except Exception as exc:
            self._fail(profile.id, f"Unexpected download error: {exc}")

    def _fail(self, model_id: str, error: str) -> None:
        self._emit_state(ModelDownloadState(model_id=model_id, status="failed", error=error))
