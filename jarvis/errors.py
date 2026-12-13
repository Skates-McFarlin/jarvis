"""Structured error catalog and exception classification for Jarvis runtime.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import re
import sqlite3
from typing import Any

from .config import JarvisError
from .tool_schema import ToolError


@dataclass(frozen=True)
class StructuredError:
    """User-facing and machine-readable error payload for events and diagnostics."""

    code: str
    user_message: str
    detail: str = ""
    recoverable: bool = True
    category: str = "runtime"

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "user_message": self.user_message,
            "detail": self.detail,
            "recoverable": self.recoverable,
            "category": self.category,
        }


class StructuredJarvisError(JarvisError):
    """JarvisError carrying a stable error code, clear user message, and category."""

    def __init__(
        self,
        code: str,
        user_message: str,
        *,
        detail: str = "",
        recoverable: bool = True,
        category: str = "runtime",
    ) -> None:
        super().__init__(user_message)
        self.code = code
        self.user_message = user_message
        self.detail = detail or user_message
        self.recoverable = recoverable
        self.category = category

    def to_structured(self) -> StructuredError:
        return StructuredError(
            code=self.code,
            user_message=self.user_message,
            detail=self.detail,
            recoverable=self.recoverable,
            category=self.category,
        )


class PersistenceError(StructuredJarvisError):
    """Raised when schema migration, atomic persistence, or database integrity fails."""

    def __init__(
        self,
        code: str,
        user_message: str,
        *,
        detail: str = "",
        recoverable: bool = False,
        backup_path: str | None = None,
    ) -> None:
        super().__init__(
            code,
            user_message,
            detail=detail,
            recoverable=recoverable,
            category="persistence",
        )
        self.backup_path = backup_path


class RecoveryError(StructuredJarvisError):
    """Raised when crash recovery or workflow resumption cannot proceed safely."""

    def __init__(
        self,
        code: str,
        user_message: str,
        *,
        detail: str = "",
        recoverable: bool = True,
    ) -> None:
        super().__init__(
            code,
            user_message,
            detail=detail,
            recoverable=recoverable,
            category="recovery",
        )


class RuntimeFailureError(StructuredJarvisError):
    """Structured error for inference resource exhaustion, GPU unavailability, or backend crashes."""

    def __init__(
        self,
        code: str,
        user_message: str,
        *,
        detail: str = "",
        recoverable: bool = True,
        category: str = "resource",
        fallback_profile_id: str | None = None,
        recovered: bool = False,
    ) -> None:
        super().__init__(
            code,
            user_message,
            detail=detail,
            recoverable=recoverable,
            category=category,
        )
        self.fallback_profile_id = fallback_profile_id
        self.recovered = recovered


_GPU_UNAVAILABLE_RE = re.compile(
    r"(?i)(?:"
    r"no cuda[- ]capable device"
    r"|cuda driver version is insufficient"
    r"|cuda(?: acceleration)? unavailable"
    r"|failed to initialize cuda"
    r"|cudagetdevicecount"
    r"|ggml_cuda_init"
    r"|gpu(?: acceleration)? unavailable"
    r"|vulkan unavailable"
    r"|rocm unavailable"
    r"|metal unavailable"
    r"|vk_error_device_lost"
    r"|gpu device lost"
    r"|hip error:\s*no device"
    r")"
)

_VRAM_OOM_RE = re.compile(
    r"(?i)(?:"
    r"cuda(?: error:)? out of memory"
    r"|cudamalloc"
    r"|cublas_status_alloc_failed"
    r"|vk_error_out_of_device_memory"
    r"|metal out of memory"
    r"|hip out of memory"
    r"|vram(?: exhausted| out of memory| allocation failed)"
    r"|not enough vram"
    r"|insufficient vram"
    r"|ggml_backend_cuda.*(?:out of memory|failed to allocate)"
    r"|failed to allocate.*(?:vram|gpu|cuda|buffer on device)"
    r"|kv cache.*(?:out of memory|insufficient|failed to allocate)"
    r")"
)

# llama-server rejects a prompt longer than its context window with HTTP 400. That is not a memory failure:
# the preset is fine, only the prompt needs to be shorter.
_CONTEXT_OVERFLOW_RE = re.compile(r"(?i)exceeds the available context size|exceed_context_size_error")
_N_PROMPT_TOKENS_RE = re.compile(r"""n_prompt_tokens['"]?\s*[:=]\s*(\d+)""")
_N_CTX_RE = re.compile(r"""\bn_ctx['"]?\s*[:=]\s*(\d+)""")

_RAM_OOM_RE = re.compile(
    r"(?i)(?:"
    r"std::bad_alloc"
    r"|cannot allocate memory"
    r"|out of memory"
    r"|ram exhausted"
    r"|insufficient ram"
    r"|memory allocation failed"
    r"|not enough memory"
    r")"
)

_BACKEND_CRASH_RE = re.compile(
    r"(?i)(?:"
    r"model stream ended before its terminal event"
    r"|cannot read https?://"
    r"|http 50[234]\b"
    r"|connection refused"
    r"|connection reset"
    r"|remote end closed"
    r"|broken pipe"
    r"|backend crash"
    r"|server crashed"
    r"|inference backend.*(?:exited|crashed|terminated|unavailable)"
    r"|segmentation fault"
    r"|process exited unexpectedly"
    r")"
)

_RUNTIME_FAILURE_MESSAGES: dict[str, tuple[str, str]] = {
    "context_overflow": (
        "The request is longer than the model's context window. Start a new chat or shorten the request.",
        "model",
    ),
    "vram_oom": (
        "GPU memory (VRAM) was exhausted during inference. Jarvis stepped down to a lighter safe profile.",
        "resource",
    ),
    "ram_oom": (
        "System memory (RAM) was exhausted during inference. Jarvis stepped down to a lower-memory profile.",
        "resource",
    ),
    "gpu_unavailable": (
        "GPU acceleration is unavailable. Jarvis fell back to the safe CPU profile.",
        "resource",
    ),
    "backend_crash": (
        "The local inference backend stopped unexpectedly. Jarvis attempted safe recovery.",
        "runtime",
    ),
    "runtime_fallback_exhausted": (
        "Inference failed even after stepping down to the safest fallback profile. Check the local model server or export diagnostics.",
        "runtime",
    ),
}


def classify_runtime_failure(exc: BaseException) -> str | None:
    """Classify an exception (and its cause chain) into a runtime failure code, or None."""
    seen: set[int] = set()
    current: BaseException | None = exc
    depth = 0
    while current is not None and id(current) not in seen and depth < 5:
        seen.add(id(current))
        depth += 1
        if isinstance(current, RuntimeFailureError):
            return current.code
        if isinstance(current, MemoryError):
            return "ram_oom"
        if isinstance(
            current,
            (
                ConnectionRefusedError,
                ConnectionResetError,
                BrokenPipeError,
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.IncompleteRead,
            ),
        ):
            return "backend_crash"
        text = str(current)
        if text:
            if _CONTEXT_OVERFLOW_RE.search(text):
                return "context_overflow"
            if _GPU_UNAVAILABLE_RE.search(text):
                return "gpu_unavailable"
            if _VRAM_OOM_RE.search(text):
                return "vram_oom"
            if _RAM_OOM_RE.search(text):
                return "ram_oom"
            if _BACKEND_CRASH_RE.search(text):
                return "backend_crash"
        current = current.__cause__ or current.__context__
    return None


def context_overflow_sizes(exc: BaseException) -> tuple[int | None, int | None]:
    """Return (n_prompt_tokens, n_ctx) from a llama-server context overflow error, or None for each one missing."""
    n_prompt = n_ctx = None
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < 5:
        seen.add(id(current))
        for text in (str(current), getattr(current, "detail", "") or ""):
            if n_prompt is None and (match := _N_PROMPT_TOKENS_RE.search(text)):
                n_prompt = int(match.group(1))
            if n_ctx is None and (match := _N_CTX_RE.search(text)):
                n_ctx = int(match.group(1))
        current = current.__cause__ or current.__context__
    return n_prompt, n_ctx


def make_runtime_failure_error(
    code: str,
    detail: str = "",
    *,
    fallback_profile_id: str | None = None,
    recoverable: bool = True,
    user_message: str | None = None,
    recovered: bool = False,
) -> RuntimeFailureError:
    default_msg, category = _RUNTIME_FAILURE_MESSAGES.get(
        code,
        ("The local inference runtime encountered a failure.", "runtime"),
    )
    return RuntimeFailureError(
        code,
        user_message or default_msg,
        detail=detail or default_msg,
        recoverable=recoverable,
        category=category,
        fallback_profile_id=fallback_profile_id,
        recovered=recovered,
    )


_TOOL_ERROR_META: dict[str, tuple[str, bool]] = {
    "permission_denied": ("permission", True),
    "explicit_required": ("permission", True),
    "confirmation_required": ("permission", True),
    "confirmation_denied": ("permission", True),
    "ambiguous": ("validation", True),
    "target_required": ("validation", True),
    "target_mismatch": ("validation", True),
    "invalid_intent": ("validation", True),
    "intent_conflict": ("validation", True),
    "invalid_goal": ("validation", True),
    "invalid_action": ("validation", True),
    "size_limit": ("validation", True),
    "outcome_unknown": ("recovery", False),
    "stale_file": ("recovery", True),
    "stop_hook_failed": ("recovery", True),
    "plan_mode": ("permission", True),
    "model_timeout": ("model", True),
    "model_stream": ("model", True),
    "incomplete_proposal": ("model", True),
    "invalid_proposal": ("model", True),
    "answer_failed": ("model", True),
    "answer_budget": ("model", True),
    "vision_timeout": ("model", True),
    "vision_error": ("model", True),
    "vision_invalid": ("model", True),
    "screen_timeout": ("timeout", True),
    "timeout": ("timeout", True),
    "network_error": ("network", True),
    "destination_denied": ("network", True),
    "provider_auth": ("network", True),
    "provider_rate_limit": ("network", True),
    "not_found": ("io", True),
    "io_error": ("io", True),
    "linked_path": ("security", True),
    "task_changed": ("state", True),
}


def classify_error(exc: BaseException) -> StructuredError:
    """Convert any runtime exception into a StructuredError with a stable code."""
    if isinstance(exc, StructuredJarvisError):
        return exc.to_structured()

    if isinstance(exc, ToolError):
        category, recoverable = _TOOL_ERROR_META.get(exc.code, ("tool", True))
        message = str(exc).strip() or f"Tool operation failed ({exc.code})."
        return StructuredError(
            code=exc.code,
            user_message=message,
            detail=message,
            recoverable=recoverable,
            category=category,
        )

    if isinstance(exc, sqlite3.DatabaseError):
        raw = str(exc)
        lowered = raw.lower()
        if any(token in lowered for token in ("malformed", "not a database", "corrupt", "file is encrypted")):
            return StructuredError(
                code="database_corrupt",
                user_message="Local Jarvis state storage appears corrupted. Restore from backup or export diagnostics.",
                detail=raw,
                recoverable=False,
                category="persistence",
            )
        if "locked" in lowered or "busy" in lowered:
            return StructuredError(
                code="database_locked",
                user_message="Local Jarvis state storage is temporarily busy. Retry in a moment.",
                detail=raw,
                recoverable=True,
                category="persistence",
            )
        return StructuredError(
            code="database_error",
            user_message="Local Jarvis state storage encountered an error.",
            detail=raw,
            recoverable=False,
            category="persistence",
        )

    if isinstance(exc, TimeoutError):
        raw = str(exc) or "Operation timed out."
        return StructuredError(
            code="timeout",
            user_message="The operation timed out before completing. Retry when ready.",
            detail=raw,
            recoverable=True,
            category="timeout",
        )

    if isinstance(exc, PermissionError):
        raw = str(exc) or "Permission denied."
        return StructuredError(
            code="permission_denied",
            user_message="Access to the requested local resource was denied.",
            detail=raw,
            recoverable=True,
            category="permission",
        )

    if isinstance(exc, FileNotFoundError):
        raw = str(exc) or "File not found."
        return StructuredError(
            code="not_found",
            user_message="The requested local file or folder could not be found.",
            detail=raw,
            recoverable=True,
            category="io",
        )

    runtime_failure = classify_runtime_failure(exc)
    if runtime_failure is not None:
        raw = str(exc) or type(exc).__name__
        return make_runtime_failure_error(runtime_failure, detail=raw).to_structured()

    if isinstance(exc, OSError):
        raw = str(exc) or type(exc).__name__
        return StructuredError(
            code="io_error",
            user_message="A local file or operating system error prevented the action from completing.",
            detail=raw,
            recoverable=True,
            category="io",
        )

    if isinstance(exc, JarvisError):
        message = str(exc).strip() or "The request could not be completed."
        lowered = message.lower()
        if "prompt budget" in lowered:
            code, category = "prompt_budget_exceeded", "validation"
        elif "deadline" in lowered or "timed out" in lowered or "timeout" in lowered:
            code, category = "model_timeout", "model"
        elif "shutting down" in lowered:
            code, category = "shutting_down", "runtime"
        elif "not found" in lowered:
            code, category = "not_found", "state"
        else:
            code, category = "jarvis_error", "runtime"
        return StructuredError(
            code=code,
            user_message=message,
            detail=message,
            recoverable=True,
            category=category,
        )

    raw = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    return StructuredError(
        code="runtime_error",
        user_message="An unexpected error occurred while running the request.",
        detail=raw,
        recoverable=False,
        category="runtime",
    )
