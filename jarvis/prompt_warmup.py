"""Lets a freshly loaded model read the chat's fixed instructions before the first message needs them.

The rules and tool descriptions take about ten seconds to read on a laptop. The server keeps what it has read, so the
first message then starts at once. A message that arrives first stops the reading and does not wait for it.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

from .chat_loop import MIN_CONTEXT, ChatLoop, ChatRequest
from .config import Mode
from .core import chat_system_message
from .request_dump import request_scope
from .runtime import Llama
from .tool_flow import ToolFlow
from .web_search import resolve_provider

ROLE = "admin"  # The role of every chat the window starts.


def fixed_prompt(turns: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """The start of any new chat's prompt and its tools, or None when this model's chat uses no tool loop."""
    config, runtime = turns.config, turns.runtime
    if (not isinstance(runtime, Llama) or turns.state is None or config.context < MIN_CONTEXT
            or getattr(config.harness, "default_tool_mode", "envelope") != "native"):
        return None
    may_search = (config.search.get("automatic", True)
                  and resolve_provider(config.search.get("provider", "auto")) != "off")
    flow = ToolFlow(config, turns.state, runtime, web=turns.web)
    # No chat has the number 0, so no chat is left out and none has plan mode on.
    loop = ChatLoop(turns, None, flow, ChatRequest(0, "Hello", "fast", may_search=may_search))
    loop.attempt = SimpleNamespace(task={"role": ROLE})
    tools = loop.definitions(turns._knowledge_state("")[0])
    return [chat_system_message(ROLE), {"role": "user", "content": "Hello"}], tools


class PromptWarmup:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel: threading.Event | None = None

    def start(self, turns: Any) -> threading.Thread:
        cancel = threading.Event()
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()
            self._cancel = cancel
        governor = getattr(turns, "governor", None)
        # A model switch must not stop the server in the middle of this.
        hold = governor.begin_turn() if governor is not None else None

        def run() -> None:
            try:
                prompt = fixed_prompt(turns)
                if prompt is not None and not cancel.is_set():
                    with request_scope("warmup"):
                        turns.runtime.generate(prompt[0], "fast", Mode(1, 0.0, 1.0, 1), tools=prompt[1], cancel=cancel)
            except Exception:
                pass  # The first message then reads the instructions itself, as it did before.
            finally:
                if governor is not None:
                    governor.end_turn(hold)

        thread = threading.Thread(target=run, name="jarvis-prompt-warmup", daemon=True)
        thread.start()
        return thread

    def cancel(self) -> None:
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()
                self._cancel = None
