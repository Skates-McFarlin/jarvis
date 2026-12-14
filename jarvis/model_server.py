"""Starts the local model server, or finds the one that is already running.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import http.client
import threading
import time

from .config import Config, JarvisError
from .model_registry import default_model_dir, discover_llama_server
from .model_switcher import SubprocessLlamaLifecycle, SwitchDecision
from .runtime import loopback_address, unidentified_server
from .server_key import ServerKey

# How long to wait for a server that another Jarvis process is still loading.
LOADING_WAIT_S = 120.0
# How long a headless run may take to stop the server it started.
STOPPING_WAIT_S = 20.0
# How long a healthy server may take to accept the shared key: its launcher shares the key just after it loads.
KEY_WAIT_S = 3.0
_reclaiming = threading.Lock()


def probe_llama_health(host: str, port: int) -> bool:
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=1.5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        return resp.status == 200
    except OSError:
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass


def build_llama_lifecycle(config: Config) -> SubprocessLlamaLifecycle | None:
    if config.backend != "llama":
        return None
    server_path = discover_llama_server()
    if server_path is None:
        return None
    host, port = loopback_address(config.endpoints["llama"].url)
    return SubprocessLlamaLifecycle(
        server_path,
        server_key=ServerKey(config.state_dir, port),
        host=host,
        port=port,
        model_dir=default_model_dir(),
        health_check=lambda: probe_llama_health(host, port),
    )


def wait_for_alias(lifecycle: SubprocessLlamaLifecycle) -> str | None:
    deadline = time.monotonic() + KEY_WAIT_S
    while (alias := lifecycle.served_model_alias()) is None and time.monotonic() < deadline:
        time.sleep(0.1)
    return alias


def autoload_active_model(lifecycle: SubprocessLlamaLifecycle, registry, switcher) -> SwitchDecision | None:
    """Load the active model at startup, reusing a running server only if it serves that model.

    A server serving another model belongs to another program, or to an older Jarvis build. The
    load then fails with the switcher's "another server is running" error instead of Jarvis
    quietly chatting with the wrong model. Returns None when there was nothing to load.
    """
    active_id = registry.active_model_id
    deadline = time.monotonic() + LOADING_WAIT_S
    while (not probe_llama_health(lifecycle.host, lifecycle.port) and lifecycle._server_answers()
           and time.monotonic() < deadline and not switcher.closing):
        time.sleep(0.5)  # jarvis exec is loading the model.
    if (
        probe_llama_health(lifecycle.host, lifecycle.port)
        and wait_for_alias(lifecycle) == active_id
    ):
        switcher.refresh_server_context()
        return None
    if not registry.is_model_downloaded(active_id):
        return None
    return switcher.request_switch(active_id, force_reload=True, reason="startup_autoload")


def shared_server_stopped(lifecycle: SubprocessLlamaLifecycle, switcher) -> bool:
    """Wait for the server of a headless run that has ended. True when the window must load the model itself."""
    if lifecycle._process is not None or not _reclaiming.acquire(blocking=False):
        return False
    try:
        deadline = time.monotonic() + STOPPING_WAIT_S
        while lifecycle._server_answers():
            if time.monotonic() >= deadline or switcher.closing:
                return False  # The server belongs to something that is still running.
            time.sleep(0.5)
        return not switcher.closing
    finally:
        _reclaiming.release()


def ensure_model(lifecycle: SubprocessLlamaLifecycle | None, registry, switcher, *,
                 allow_unidentified: bool = False) -> None:
    """Make the active model available to a run without a window, or explain why it is not.

    A server that the window started is shared. One started here ends with this process.
    """
    if lifecycle is None:
        return
    active_id = registry.active_model_id
    deadline = time.monotonic() + LOADING_WAIT_S
    while lifecycle._server_answers():
        if probe_llama_health(lifecycle.host, lifecycle.port):
            alias = lifecycle.served_model_alias() if allow_unidentified else wait_for_alias(lifecycle)
            if alias is None and not allow_unidentified:
                if not lifecycle._server_answers():
                    continue  # It stopped while it was being checked.
                raise JarvisError(unidentified_server(lifecycle.host, lifecycle.port))
            # A server with any other name was set up by hand for this endpoint, so it is the one to use.
            if alias != active_id and alias in {profile.id for profile in registry.list_profiles()}:
                raise JarvisError(f"The server on {lifecycle.host}:{lifecycle.port} is serving {alias}, not "
                                  f"{active_id}. Close it or choose its model in Jarvis.")
            switcher.refresh_server_context()
            return
        if time.monotonic() >= deadline:
            raise JarvisError("The model server is still loading. Try again later.")
        time.sleep(0.5)
    if not registry.is_model_downloaded(active_id):
        raise JarvisError(f"{active_id} is not downloaded. Download it in the Jarvis window first.")
    decision = switcher.request_switch(active_id, force_reload=True, reason="headless_run")
    if decision.status != "reloaded":
        raise JarvisError(decision.error.user_message if decision.error is not None
                          else f"The model could not be loaded ({decision.status}).")
