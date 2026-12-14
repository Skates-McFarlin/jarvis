"""Sealed credentials, and the client for the process that uses them.

This process never decrypts a credential. It holds ciphertext from Windows DPAPI and asks the credential process
(credential_broker.py) for one of a few fixed actions. A token set in the environment or in TOML passes through
this process once, at startup, when it is sealed.
"""

from __future__ import annotations

import base64
import ctypes
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time
import weakref
from ctypes import wintypes
from pathlib import Path

from .config import JarvisError
from .tool_schema import ToolError
from .win_job import KillOnCloseJob


DEFAULT_FASTMAIL_ENV = "FASTMAIL_MCP_TOKEN"
BRAVE_ENV = ("BRAVE_SEARCH_API_KEY", "BRAVE_API_KEY")
SERVICES = ("fastmail", "brave")
ENTROPY = b"Jarvis credential v1"
STARTUP_SECONDS = 15.0
# A reply can be lost after Fastmail has saved the draft, so the caller must not assume that it failed.
DRAFT_UNKNOWN = ("outcome_unknown", "Jarvis lost track of this draft while saving it. Check Fastmail Drafts before "
                 "you retry.")
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
# -P keeps the working folder off the import path, so a file there cannot replace a module.
BOOT = "import sys; sys.path.insert(0, sys.argv[1]); from jarvis.credential_broker import main; main()"


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]


def dpapi(function: str, data: bytes) -> bytes:
    """Run CryptProtectData or CryptUnprotectData for the current Windows user."""
    if sys.platform != "win32":
        raise OSError("Credentials need Windows data protection.")
    call = getattr(ctypes.WinDLL("crypt32", use_last_error=True), function)
    call.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.POINTER(_Blob), ctypes.c_void_p,
                     ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_Blob)]
    call.restype = wintypes.BOOL
    free = ctypes.WinDLL("kernel32").LocalFree
    free.argtypes, free.restype = [ctypes.c_void_p], ctypes.c_void_p
    buffers = [ctypes.create_string_buffer(value, len(value)) for value in (data, ENTROPY)]
    source, entropy = (_Blob(len(buffer), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))) for buffer in buffers)
    result = _Blob()
    if not call(ctypes.byref(source), None, ctypes.byref(entropy), None, None, 1, ctypes.byref(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        free(result.data)


class Sealed:
    """A credential only the credential process opens. Printing or copying it shows no secret."""

    __slots__ = ("blob",)

    def __init__(self, blob: bytes):
        self.blob = blob

    def __repr__(self):
        return "<sealed credential>"


def seal(secret: str) -> Sealed:
    try:
        return Sealed(dpapi("CryptProtectData", secret.strip().encode("utf-8")))
    except OSError:
        raise JarvisError("Windows could not protect a credential, so Jarvis did not keep it.") from None


def seal_tools(tools):
    """Return the [tools] table with any inline Fastmail token sealed."""
    fastmail = tools.get("fastmail") if isinstance(tools, dict) else None
    if not isinstance(fastmail, dict) or "token" not in fastmail or isinstance(fastmail["token"], Sealed):
        return tools
    token = fastmail["token"]
    if not isinstance(token, str) or not token.strip():
        raise JarvisError("Set tools.fastmail.token to a nonempty string or omit it to use token_env.")
    return {**tools, "fastmail": {**fastmail, "token": seal(token)}}


# Environment credentials removed at startup, by variable name.
_isolated: dict[str, Sealed] = {}


def isolate_environment(config) -> None:
    """Seal credentials found in the environment and remove them from it.

    Call this before starting anything else, so the model server, project checks and MCP servers inherit none.
    """
    for name in dict.fromkeys((*config.credentials.env["fastmail"], DEFAULT_FASTMAIL_ENV, *BRAVE_ENV)):
        if value := os.environ.get(name, "").strip():
            _isolated[name] = seal(value)
        os.environ.pop(name, None)


def store_path(state_dir, service: str) -> Path:
    if service not in SERVICES:
        raise JarvisError(f"Choose one of {', '.join(SERVICES)}.")
    return Path(state_dir) / "credentials" / f"{service}.dpapi"


class _Process:
    """One credential process. Its pipes are private to this process; nothing listens on the network."""

    def __init__(self, settings: dict, hidden: set[str]):
        self.closed = False
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._waiting: dict[int, queue.SimpleQueue] = {}
        self._job = KillOnCloseJob()
        try:
            self._child = subprocess.Popen(
                [sys.executable, "-P", "-X", "utf8", "-c", BOOT, str(PACKAGE_ROOT)], cwd=PACKAGE_ROOT,
                env={key: value for key, value in os.environ.items() if key.upper() not in hidden},
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            self._job.close()
            raise ToolError("credentials_unavailable", "The credential process could not be started.") from None
        self._job.assign(self._child)
        try:
            self._send(settings)
        except ToolError:
            self.close()
            raise
        self._reader = threading.Thread(target=self._read, name="jarvis-credentials", daemon=True)
        self._reader.start()

    def _send(self, frame: dict) -> None:
        try:
            with self._lock:
                self._child.stdin.write(json.dumps(frame).encode("utf-8") + b"\n")
                self._child.stdin.flush()
        except (OSError, ValueError):
            self.closed = True
            raise ToolError("credentials_unavailable", "The credential process stopped. Try again.") from None

    def _read(self) -> None:
        try:
            for line in self._child.stdout:
                frame = json.loads(line)
                if (answer := self._waiting.pop(frame["id"], None)) is not None:
                    answer.put(frame)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self.closed = True
        for number in list(self._waiting):
            if (answer := self._waiting.pop(number, None)) is not None:
                answer.put(None)

    def request(self, action, credential, arguments, deadline, cancel):
        number, answer = next(self._ids), queue.SimpleQueue()
        self._waiting[number] = answer
        unknown = DRAFT_UNKNOWN if action == "fastmail.draft_email" else None
        try:
            self._send({"id": number, "action": action, "credential": credential, "arguments": arguments})
            while True:
                if cancel is not None and cancel.is_set():
                    raise ToolError(*unknown or ("canceled", "Request canceled."))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ToolError(*unknown or ("timeout", "The request exceeded its deadline."))
                try:
                    frame = answer.get(timeout=min(0.05 if cancel is not None else 0.5, remaining))
                    break
                except queue.Empty:
                    if self.closed and answer.empty():
                        frame = None
                        break
        finally:
            self._waiting.pop(number, None)
        if frame is None:
            raise ToolError(*unknown or ("credentials_unavailable", "The credential process stopped. Try again."))
        if "error" in frame:
            raise ToolError(frame["error"]["code"], frame["error"]["message"])
        return frame["result"]

    def close(self) -> None:
        self.closed = True
        # A virtual environment's python.exe is a launcher for the real process, which may have started outside the
        # job. Losing its input stops it in every case, including when Jarvis itself crashes.
        try:
            self._child.stdin.close()
        except OSError:
            pass
        self._job.close()
        if self._child.poll() is None:
            self._child.kill()
        self._child.wait(timeout=5)


class Credentials:
    """What this process may know about credentials: whether one is set, and how to ask for an action."""

    def __init__(self, tools: dict, state_dir: Path | None):
        fastmail = seal_tools(tools).get("fastmail", {})
        fastmail = fastmail if isinstance(fastmail, dict) else {}
        token_env = fastmail.get("token_env", DEFAULT_FASTMAIL_ENV)
        self.env = {"fastmail": (token_env,) if isinstance(token_env, str) else (), "brave": BRAVE_ENV}
        self._inline = {"fastmail": fastmail["token"]} if "token" in fastmail else {}
        self._state_dir = state_dir
        # The process is told its destination once. No later request can name another one.
        self._settings = {"fastmail": {key: fastmail[key] for key in ("url", "from_address", "timeout_seconds")
                                       if key in fastmail}}
        self._hidden = {name.upper() for name in (*self.env["fastmail"], DEFAULT_FASTMAIL_ENV, *BRAVE_ENV)}
        self._process: _Process | None = None
        self._lock = threading.Lock()

    def source(self, service: str) -> str | None:
        """Say where a credential comes from: stored, config or environment. None when there is none."""
        if self._state_dir is not None and store_path(self._state_dir, service).is_file():
            return "stored"
        if service in self._inline:
            return "config"
        if any(os.environ.get(name, "").strip() or name in _isolated for name in self.env[service]):
            return "environment"
        return None

    def sealed(self, service: str) -> Sealed | None:
        source = self.source(service)
        if source == "stored":
            try:
                return Sealed(store_path(self._state_dir, service).read_bytes())
            except OSError:
                raise ToolError("missing_credentials", f"The stored {service} credential could not be read.") from None
        if source == "config":
            return self._inline[service]
        for name in self.env[service] if source else ():
            if value := os.environ.get(name, "").strip():
                return seal(value)
            if name in _isolated:
                return _isolated[name]
        return None

    def store(self, service: str, credential: Sealed) -> None:
        from .persistence import atomic_write_bytes

        atomic_write_bytes(store_path(self._state_dir, service), credential.blob)

    def delete(self, service: str) -> bool:
        path = store_path(self._state_dir, service)
        found = path.is_file()
        path.unlink(missing_ok=True)
        return found

    def call(self, service: str, action: str, arguments: dict, *, seconds: float | None = None,
             deadline: float | None = None, cancel=None):
        """Ask the credential process for one action. Give the time allowed as seconds or a monotonic deadline."""
        credential = self.sealed(service)
        if credential is None:
            raise ToolError("missing_credentials", f"No {service} credential is set.")
        with self._lock:
            if self._process is None or self._process.closed:
                if self._process is not None:
                    self._process.close()
                self._process = _Process(self._settings, self._hidden)
                weakref.finalize(self, self._process.close)
            process = self._process
        if deadline is None:
            deadline = time.monotonic() + STARTUP_SECONDS + (seconds or 0)
        return process.request(f"{service}.{action}", base64.b64encode(credential.blob).decode("ascii"),
                               arguments, deadline, cancel)
