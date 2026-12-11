"""Opt-in per-request dumps for tracing model failures to the exact request.

Turn it on with ``[diagnostics] dump_requests = true`` in the local TOML. Each model request then writes
one JSON file to ``<state_dir>/diagnostics/requests/``; only the newest ``KEEP`` files are kept.
The files hold prompts, mail content and replies, so they stay local and private.
"""
import contextvars
import json
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .prompt_boundary import find_tool_markup, tool_markup_names

KEEP = 50
REQUEST_PATHS = ("plain_chat", "tool_proposal", "tool_answer", "web_answer")
_SAMPLING_KEYS = ("max_tokens", "temperature", "top_p", "top_k", "seed", "chat_template_kwargs",
                  "reasoning_format", "think", "cache_prompt", "num_ctx", "num_predict")
_SCOPE = contextvars.ContextVar("jarvis_request_scope", default=None)


def dump_enabled(config) -> bool:
    return (getattr(config, "diagnostics", None) or {}).get("dump_requests") is True


def dump_dir(config) -> Path:
    return Path(config.state_dir) / "diagnostics" / "requests"


@contextmanager
def request_scope(path: str, budget_plan=None):
    """Label the model requests made inside this block with their request path and budget plan."""
    token = _SCOPE.set({"path": path, "budget_plan": budget_plan})
    try:
        yield
    finally:
        _SCOPE.reset(token)


def _without_images(messages):
    """Keep message text but replace inline image data, which is large and not needed to trace a request."""
    cleaned = []
    for item in messages or ():
        if not isinstance(item, dict):
            cleaned.append(item)
            continue
        item = dict(item)
        if isinstance(item.get("content"), list):
            item["content"] = [
                {"type": part.get("type"), "omitted": "image data"}
                if isinstance(part, dict) and part.get("type") in {"image_url", "input_image", "image"} else part
                for part in item["content"]
            ]
        if item.get("images"):
            item["images"] = [f"<omitted image {index}>" for index, _ in enumerate(item["images"])]
        cleaned.append(item)
    return cleaned


def build_record(*, endpoint_path, body, mode_name, tools, envelope, result=None, error=None, backend=None):
    scope = _SCOPE.get() or {}
    plan = scope.get("budget_plan")
    sampling = {key: body[key] for key in _SAMPLING_KEYS if key in body}
    sampling.update({key: value for key, value in (body.get("options") or {}).items() if key in _SAMPLING_KEYS})
    text = getattr(result, "text", "") or ""
    reasoning = getattr(result, "reasoning_text", "") or ""
    markup = bool(text) and find_tool_markup(text) is not None
    return {
        "schema": 1,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "request_path": scope.get("path") or "other",
        "backend": backend,
        "endpoint_path": endpoint_path,
        "model": body.get("model"),
        "mode": mode_name,
        "messages": _without_images(body.get("messages")),
        "tools": tools,
        "envelope": envelope,
        "tool_choice": body.get("tool_choice"),
        "parallel_tool_calls": body.get("parallel_tool_calls"),
        "response_format": body.get("response_format") if envelope is None else None,
        "sampling": sampling,
        "budget_plan": plan.as_dict() if hasattr(plan, "as_dict") else plan,
        "reply": None if result is None else {
            "text": text,
            "reasoning_chars": len(reasoning),
            "reasoning_chunks": result.reasoning_chunks,
            "finish_reason": result.finish_reason,
            "tool_calls": list(result.tool_calls),
            "canceled": result.canceled,
            "usage": dict(result.usage),
            "elapsed_ms": result.elapsed_ms,
            "first_token_ms": result.first_token_ms,
        },
        "tool_markup_in_text": markup,
        "tool_markup_names": tool_markup_names(text) if markup else [],
        "error": None if error is None else {"type": type(error).__name__, "message": str(error)},
    }


class RequestDumper:
    """Write one JSON file per model request and keep only the newest ``keep`` files."""

    def __init__(self, directory: Path, keep: int = KEEP):
        self.directory = Path(directory)
        self.keep = max(1, int(keep))
        self._lock = threading.Lock()
        self._sequence = 0

    def write(self, record: dict) -> Path:
        with self._lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            self._sequence += 1
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            target = self.directory / f"{stamp}-{self._sequence:04d}-{record.get('request_path', 'other')}.json"
            partial = target.with_suffix(".tmp")
            partial.write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            partial.replace(target)
            self.prune()
            return target

    def files(self) -> list[Path]:
        if not self.directory.is_dir():
            return []
        return sorted(self.directory.glob("*.json"))

    def prune(self) -> None:
        for stale in self.files()[:-self.keep]:
            stale.unlink(missing_ok=True)
