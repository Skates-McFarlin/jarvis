"""The API key of the model server Jarvis starts, shared by the Jarvis processes that use that server.

Each launch gets a new key. The server reads it from its environment, so it is on no command line, and the file
that shares it with the window or a headless run is encrypted for the current Windows user.
"""

from __future__ import annotations

import os
from pathlib import Path
import secrets

from .config import JarvisError
from .credentials import dpapi


def new_key() -> str:
    return secrets.token_urlsafe(32)


def server_env(key: str, env=None) -> dict[str, str]:
    """The environment that makes llama-server require key."""
    return {**(os.environ if env is None else env), "LLAMA_API_KEY": key}


class ServerKey:
    """The key of the server on one port."""

    def __init__(self, state_dir: Path, port: int):
        self.path = Path(state_dir) / f"llama-server-{int(port)}.dpapi"

    def read(self) -> str | None:
        """The shared key, or None when Jarvis started no server here or the file is unreadable."""
        try:
            return dpapi("CryptUnprotectData", self.path.read_bytes()).decode("utf-8")
        except (OSError, ValueError):
            return None

    def publish(self, key: str) -> None:
        from .persistence import atomic_write_bytes

        try:
            atomic_write_bytes(self.path, dpapi("CryptProtectData", key.encode("utf-8")))
        except OSError as exc:
            raise JarvisError(f"The model server key could not be saved, so its server cannot be used. {exc}") from exc

    def clear(self, key: str) -> None:
        """Remove key if it is still the shared one. Another process may have started a newer server."""
        if self.read() == key:
            try:
                self.path.unlink(missing_ok=True)
            except OSError:
                pass  # The key is useless once its server has stopped.
