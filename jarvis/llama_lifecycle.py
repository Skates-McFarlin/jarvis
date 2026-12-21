"""Local llama-server subprocess lifecycle management for multi-model switching.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
import http.client
import json
import logging
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Protocol

from .config import JarvisError
from .hardware_probe import HardwareProfile
from .lora_registry import LoraRegistry, ResolvedLoraAdapter
from .model_registry import ModelProfile, resolve_model_paths
from .server_key import ServerKey, new_key, server_env
from .win32_system import subprocess_no_window_flags
from .win_job import KillOnCloseJob

logger = logging.getLogger(__name__)
NO_WINDOW = subprocess_no_window_flags()
CLOSING_WAIT_S = 2.0
CANCELED_LOAD_WAIT_S = 5.0


def _switcher_module() -> Any:
    return sys.modules.get("jarvis.model_switcher")


def _resolve_model_paths_fn() -> Any:
    mod = _switcher_module()
    return getattr(mod, "resolve_model_paths", resolve_model_paths) if mod is not None else resolve_model_paths


def _subprocess_mod() -> Any:
    mod = _switcher_module()
    return getattr(mod, "subprocess", subprocess) if mod is not None else subprocess


class MemoryFitExceeded(JarvisError):
    """The load was not started because its estimated memory use exceeds what is free."""


class LoadCanceled(JarvisError):
    """Jarvis is closing, so no model is loaded any more."""

    def __init__(self) -> None:
        super().__init__("Jarvis is closing, so the model was not loaded.")


# Kept under its old name for callers and tests that import it from here.
_KillOnCloseJob = KillOnCloseJob


class BackendLifecycleAdapter(Protocol):
    """Protocol for tearing down and loading the local inference backend."""

    def unload_current(self, profile: ModelProfile | None) -> None: ...

    def load_model(
        self,
        profile: ModelProfile,
        *,
        hardware: HardwareProfile,
        vision_active: bool = False,
    ) -> None: ...


class NoOpBackendLifecycle:
    """Default lifecycle adapter when no local server subprocess is managed directly."""

    def unload_current(self, profile: ModelProfile | None) -> None:
        return None

    def load_model(
        self,
        profile: ModelProfile,
        *,
        hardware: HardwareProfile,
        vision_active: bool = False,
    ) -> None:
        return None

    def loaded_context(self) -> int | None:
        return None


def _server_context_from_props(props: Any) -> int | None:
    """Return the per-slot context llama-server reports in /props, or None."""
    if not isinstance(props, dict):
        return None
    settings = props.get("default_generation_settings")
    value = settings.get("n_ctx") if isinstance(settings, dict) else None
    try:
        n_ctx = int(value)
    except (TypeError, ValueError):
        return None
    return n_ctx if n_ctx > 0 else None


class SubprocessLlamaLifecycle:
    """Manages a local llama-server subprocess with clean process termination before relaunch."""

    def __init__(
        self,
        server_path: Path,
        *,
        server_key: ServerKey,
        host: str = "127.0.0.1",
        port: int = 8080,
        model_dir: Path | None = None,
        health_check: Callable[[], bool] | None = None,
        startup_timeout_s: float = 120.0,
        shutdown_timeout_s: float = 8.0,
        lora_config: Mapping[str, Any] | None = None,
        state_dir: Path | None = None,
    ) -> None:
        self.server_path = Path(server_path)
        self._server_key = server_key
        self._launch_key: str | None = None  # The key of the server this process started.
        self.host = host
        self.port = int(port)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.health_check = health_check
        self.startup_timeout_s = float(startup_timeout_s)
        self.shutdown_timeout_s = float(shutdown_timeout_s)
        self._state_dir = Path(state_dir) if state_dir is not None else self._server_key.path.parent
        self._lora_config: dict[str, Any] = dict(lora_config) if lora_config is not None else {}
        self._lora_configured_explicitly = lora_config is not None
        self.last_lora_adapter: str | None = None
        self._process: subprocess.Popen | None = None
        self._recent_output: deque[str] = deque(maxlen=120)
        self.last_command: list[str] = []
        self._job: _KillOnCloseJob | None = None
        self._closing = threading.Event()

    def configure_lora(
        self,
        lora_config: Mapping[str, Any] | None,
        *,
        state_dir: Path | None = None,
    ) -> None:
        """Configure `[lora]` settings and state directory used to resolve active adapters."""
        self._lora_config = dict(lora_config) if lora_config is not None else {}
        if state_dir is not None:
            self._state_dir = Path(state_dir)

    def _resolve_lora(self, profile: ModelProfile, resolved_gguf: Path) -> ResolvedLoraAdapter | None:
        if not bool(self._lora_config.get("enabled", False)):
            return None
        try:
            default_scale = float(self._lora_config.get("default_scale", 1.0))
            registry = LoraRegistry(self._state_dir, default_scale=default_scale)
            configured_adapter = str(self._lora_config.get("active_adapter", "") or "").strip() or None
            return registry.resolve_for_model(
                profile.id,
                base_model_path=resolved_gguf,
                adapter_id=configured_adapter,
                enabled=True,
            )
        except Exception as exc:
            logger.warning(
                "Skipping LoRA adapter resolution for %r due to unexpected error: %s",
                profile.id,
                exc,
            )
            return None

    def cancel_loads(self) -> None:
        """End a load in progress and refuse later ones, because Jarvis is closing. Safe from any thread."""
        self._closing.set()

    def _read_props(self) -> dict[str, Any] | None:
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=2.0)
            key = self._launch_key or self._server_key.read()
            conn.request("GET", "/props", headers={"Authorization": f"Bearer {key}"} if key else {})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                return None
            props = json.loads(body.decode("utf-8"))
            return props if isinstance(props, dict) else None
        except (OSError, http.client.HTTPException, ValueError):
            return None
        finally:
            if conn is not None:
                conn.close()

    def _server_answers(self) -> bool:
        """True while any HTTP server answers on the port, including one still loading (503)."""
        conn: http.client.HTTPConnection | None = None
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=1.0)
            conn.request("GET", "/health")
            conn.getresponse().read()
            return True
        except OSError:
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass

    def _wait_until_port_free(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while not self._closing.is_set() and self._server_answers():
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
        return True

    def served_model_alias(self) -> str | None:
        """The model alias the server on the port reports in /props, or None."""
        props = self._read_props()
        alias = props.get("model_alias") if props is not None else None
        return alias if isinstance(alias, str) and alias else None

    def loaded_context(self) -> int | None:
        """Read the context the running server was started with from its /props endpoint."""
        return _server_context_from_props(self._read_props())

    def unload_current(self, profile: ModelProfile | None) -> None:
        proc = self._process
        self._process = None
        key, self._launch_key = self._launch_key, None
        if key is not None:
            self._server_key.clear(key)
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            closing = self._closing.is_set()
            try:
                proc.wait(timeout=min(CLOSING_WAIT_S, self.shutdown_timeout_s) if closing else self.shutdown_timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                if not closing:
                    proc.wait(timeout=5.0)
        # The process can be gone before the socket is released. Wait so the next load starts on a
        # free port; load_model refuses to start while anything still answers there.
        self._wait_until_port_free(self.shutdown_timeout_s)

    def load_model(
        self,
        profile: ModelProfile,
        *,
        hardware: HardwareProfile,
        vision_active: bool = False,
    ) -> None:
        resolved_gguf, resolved_mmproj = _resolve_model_paths_fn()(profile, model_dir=self.model_dir)
        if resolved_gguf is None or not resolved_gguf.is_file():
            raise JarvisError(
                f"{profile.name} is not downloaded yet. Download it from the model picker first."
            )
        effective_profile = replace(
            profile,
            gguf_path=str(resolved_gguf),
            mmproj_path=str(resolved_mmproj) if resolved_mmproj is not None else profile.mmproj_path,
        )
        resolved_lora = self._resolve_lora(effective_profile, resolved_gguf)
        self.last_lora_adapter = resolved_lora.adapter.adapter_id if resolved_lora is not None else None
        cmd = effective_profile.llama_server_args(
            self.server_path,
            host=self.host,
            port=self.port,
            alias=effective_profile.id,
            backend=hardware.preferred_backend,
            vision_active=vision_active,
            model_dir=self.model_dir,
            lora_path=resolved_lora.path if resolved_lora is not None else None,
            lora_scale=resolved_lora.scale if resolved_lora is not None else 1.0,
        )
        self.last_command = list(cmd)
        if not self._wait_until_port_free(self.shutdown_timeout_s):
            raise JarvisError(
                f"Another server is already running on {self.host}:{self.port}, so Jarvis cannot "
                f"start {profile.name}. Close the other server (or the Jarvis copy that started it) "
                "and try again."
            )
        if self._closing.is_set():
            raise LoadCanceled()
        key = new_key()
        proc = _subprocess_mod().Popen(
            cmd,
            env=server_env(key),
            cwd=self.server_path.parent if self.server_path.parent.is_dir() else None,
            stdout=_subprocess_mod().PIPE,
            stderr=_subprocess_mod().STDOUT,
            creationflags=NO_WINDOW,
        )
        if self._job is None:
            self._job = _KillOnCloseJob()
        if not self._job.assign(proc):
            # The next load makes a new job.
            self._job.close()
            self._job = None
            # Windows also refuses a process that has already exited. The health check below reports that one.
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
                if proc.stdout is not None:
                    proc.stdout.close()
                raise JarvisError(
                    f"Windows could not tie llama-server to Jarvis, so {profile.name} was not loaded. "
                    "The server could have kept running after Jarvis closed. Try again."
                )
        self._process = proc
        self._launch_key = key
        recent_output: deque[str] = deque(maxlen=120)
        self._recent_output = recent_output

        def _drain_stdout() -> None:
            stream = proc.stdout
            if stream is None:
                return
            try:
                for raw_line in stream:
                    recent_output.append(raw_line.decode("utf-8", errors="replace").rstrip("\r\n"))
            except OSError:
                pass
            finally:
                try:
                    stream.close()
                except OSError:
                    pass

        drain_thread = threading.Thread(
            target=_drain_stdout,
            name="jarvis-llama-stdout-drain",
            daemon=True,
        )
        drain_thread.start()
        if self.health_check is not None:
            deadline = time.monotonic() + self.startup_timeout_s
            while time.monotonic() < deadline:
                if self._closing.is_set():
                    self.unload_current(profile)
                    raise LoadCanceled()
                if proc.poll() is not None:
                    self._launch_key = None
                    drain_thread.join(timeout=0.5)
                    out = "\n".join(recent_output)[-1000:]
                    raise JarvisError(f"llama-server exited during model load (code {proc.returncode}): {out}")
                if self.health_check():
                    self._verify_serving(profile)
                    break
                time.sleep(0.2)
            else:
                self.unload_current(profile)
                raise JarvisError(f"llama-server timed out loading {profile.name}.")
        # Shared only once this server holds the port, so a launch that lost a race cannot replace the winner's key.
        try:
            self._server_key.publish(key)
        except JarvisError:
            self.unload_current(profile)
            raise

    def _verify_serving(self, profile: ModelProfile) -> None:
        """Check that the server answering on the port is the one serving profile, not another."""
        props = self._read_props()
        alias = props.get("model_alias") if props is not None else None
        if alias == profile.id:
            return
        self.unload_current(profile)
        found = f"'{alias}'" if isinstance(alias, str) and alias else "an unknown model"
        raise JarvisError(
            f"The server on {self.host}:{self.port} is serving {found}, not {profile.name}. "
            "Another server may be using the port."
        )


