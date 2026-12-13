"""Starts the local model server, or finds the one that is already running.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import http.client
import threading
import time
from urllib.parse import urlsplit

from .config import Config, JarvisError
from .model_registry import default_model_dir, discover_llama_server
from .model_switcher import SubprocessLlamaLifecycle

# How long to wait for a server that another Jarvis process is still loading.
LOADING_WAIT_S = 120.0
# How long a headless run may take to stop the server it started.
STOPPING_WAIT_S = 20.0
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
    endpoint = config.endpoints.get("llama")
    parsed = urlsplit(endpoint.url if endpoint is not None else "http://127.0.0.1:8080")
    host = parsed.hostname or "127.0.0.1"
    port = int(parsed.port or 8080)
    return SubprocessLlamaLifecycle(
        server_path,
        host=host,
        port=port,
        model_dir=default_model_dir(),
        health_check=lambda: probe_llama_health(host, port),
    )


def autoload_active_model(lifecycle: SubprocessLlamaLifecycle, registry, switcher) -> None:
    """Load the active model at startup, reusing a running server only if it serves that model.

    A server serving another model belongs to another program, or to an older Jarvis build. The
    load then fails with the switcher's "another server is running" error instead of Jarvis
    quietly chatting with the wrong model.
    """
    active_id = registry.active_model_id
    deadline = time.monotonic() + LOADING_WAIT_S
    while (not probe_llama_health(lifecycle.host, lifecycle.port) and lifecycle._server_answers()
           and time.monotonic() < deadline):
        time.sleep(0.5)  # jarvis exec is loading the model.
    if (
        probe_llama_health(lifecycle.host, lifecycle.port)
        and lifecycle.served_model_alias() == active_id
    ):
        switcher.refresh_server_context()
        return
    if registry.is_model_downloaded(active_id):
        try:
            switcher.request_switch(
                active_id,
                force_reload=True,
                reason="startup_autoload",
            )
        except Exception:
            pass


def reclaim_model(lifecycle: SubprocessLlamaLifecycle, registry, switcher) -> None:
    """Load the model for the window after a headless run whose server it shared has ended."""
    if lifecycle._process is not None or not _reclaiming.acquire(blocking=False):
        return
    try:
        deadline = time.monotonic() + STOPPING_WAIT_S
        while lifecycle._server_answers():
            if time.monotonic() >= deadline:
                return  # The server belongs to something that is still running.
            time.sleep(0.5)
        autoload_active_model(lifecycle, registry, switcher)
    finally:
        _reclaiming.release()


def ensure_model(lifecycle: SubprocessLlamaLifecycle | None, registry, switcher) -> None:
    """Make the active model available to a run without a window, or explain why it is not.

    A server that the window started is shared. One started here ends with this process.
    """
    if lifecycle is None:
        return
    active_id = registry.active_model_id
    deadline = time.monotonic() + LOADING_WAIT_S
    while lifecycle._server_answers():
        if probe_llama_health(lifecycle.host, lifecycle.port):
            alias = lifecycle.served_model_alias()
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
