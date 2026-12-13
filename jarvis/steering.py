"""Messages the user sends while a run is working.

The window keeps every message until the run reports that it took it, so a message is never lost: one that no run
takes is sent as the next message. A run looks for messages only between steps, never in the middle of one.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

import threading

from .routing import lexical_route
from .tool_schema import ToolError
from .web_route import EXPLICIT

# A longer message would crowd the request out of a small context window, so it waits for the next turn.
MAX_BYTES = 1200


class Redirected(ToolError):
    """The user asked for something else, so this turn ends here and their message starts the next one."""

    def __init__(self, text, saved=False):
        super().__init__("redirected", text)
        self.saved = saved


class Steering:
    """One run's inbox. The window adds messages and the worker takes them."""

    def __init__(self):
        self._lock = threading.Lock()
        self._items = []
        # Called with the (id, text) pairs a run took.
        self.on_taken = None

    def add(self, message_id, text):
        if not text.strip() or len(text.encode("utf-8")) > MAX_BYTES:
            return False
        with self._lock:
            self._items.append((message_id, text.strip()))
        return True

    def remove(self, message_id):
        """Withdraw a message. False when the run already took it."""
        with self._lock:
            kept = [item for item in self._items if item[0] != message_id]
            found = len(kept) < len(self._items)
            self._items = kept
        return found

    def pending(self):
        with self._lock:
            return bool(self._items)

    def take(self, accept=None):
        """Remove and return the waiting messages, or only those that accept allows."""
        with self._lock:
            taken = [item for item in self._items if accept is None or accept(item[1])]
            self._items = [item for item in self._items if item not in taken]
        return taken


def needs_new_turn(text, allowed):
    """True when a message asks for its own tool or web search, so it cannot just adjust the current work."""
    return lexical_route(text, allowed).decision != "text" or EXPLICIT.match(text.strip()) is not None


def with_steering(text, messages):
    """The request together with what the user added while it ran."""
    return "\n\n".join([text, *messages])
