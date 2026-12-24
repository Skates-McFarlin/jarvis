"""Open, switch to, arrange and close Windows apps for the chat.

An app is closed the way its X button does it, so it can still ask to save. Nothing is ever forced to close, and
Jarvis's own windows are left out. Whether the user must approve first is decided in tool_flow.py.

Strict import boundary: this module must never import PySide6 or any GUI toolkit.
"""

from __future__ import annotations

import difflib
import re
import time
from functools import lru_cache
from typing import Any

from .cancellation import check_turn
from .tool_schema import ToolError
from .window_control import OpenWindow, WindowControl, short, window_app_candidates, words

ACTIONS = ("open", "switch", "close", "minimize", "maximize", "restore")
OPEN_SECONDS, CLOSE_SECONDS = 6.0, 3.0
_OPEN_VERB = re.compile(r"\b(?:open|launch|start|run|load|fire up|bring up|pull up|use)\b", re.I)


@lru_cache(maxsize=1)
def shared_control() -> WindowControl:
    """One control for the whole process, because reading the installed apps takes a second."""
    return WindowControl()


class PcApps:
    def __init__(self, control: WindowControl | None = None) -> None:
        self.control = control or shared_control()

    # -- Finding -----------------------------------------------------------------------------------------------------

    def windows(self) -> list[dict[str, Any]]:
        return [{"app": item.app, "title": item.title, "state": item.state} for item in self.control.open_windows()]

    def installed(self, name: str) -> tuple[str, str]:
        """The (name, id) of one installed app, or an error that names similar ones."""
        self.control.refresh()
        exact = [item for item in self.control.apps.items() if item[0].casefold() == name.strip().casefold()]
        if found := exact[0] if len(exact) == 1 else self.control.find_app(name):
            return found
        wanted, names = set(short(name)), list(self.control.apps)
        close = [item for item in names if wanted and wanted <= set(words(item))]
        close += [item for item in difflib.get_close_matches(name, names, 4, 0.6) if item not in close]
        hint = f" Similar apps: {', '.join(close[:6])}." if close else ""
        raise ToolError("not_found", f"There is no single installed app called {name.strip()[:80]}.{hint}")

    def matching(self, name: str, title: str = "") -> list[OpenWindow]:
        """The open windows of an app, frontmost first. title narrows them down."""
        wanted, words_in_title = short(name), words(title)
        exact = name.strip().casefold()
        everything = self.control.open_windows()
        found = [item for item in everything if item.app.casefold() == exact] or [
            item for item in everything if wanted and wanted in window_app_candidates(item.title, item.program)]
        chosen = [item for item in found if set(words_in_title) <= set(words(item.title))]
        if not chosen:
            if found:
                raise ToolError("not_found", f"No {name.strip()[:80]} window has that title. Its windows: "
                                + "; ".join(item.title for item in found[:8]))
            running = ", ".join(dict.fromkeys(item.app for item in everything)) or "none"
            raise ToolError("not_open", f"{name.strip()[:80]} has no open window. Open apps: {running}.")
        return chosen

    @staticmethod
    def named_by_user(name: str, request: str) -> bool:
        """True when the user's own message asks to open this app, so asking again would add nothing."""
        return bool(short(name)) and set(short(name)) <= set(words(request)) and bool(_OPEN_VERB.search(request))

    # -- Doing -------------------------------------------------------------------------------------------------------

    def open(self, app: tuple[str, str], cancel: Any = None) -> dict[str, Any]:
        name, app_id = app
        before = {item.handle for item in self.control.open_windows()}
        self.control.open_app(app_id)
        deadline = time.monotonic() + OPEN_SECONDS
        while time.monotonic() < deadline:
            check_turn(cancel)
            fresh = [item for item in self.control.open_windows() if item.handle not in before]
            if fresh:
                return {"opened": name, "window": fresh[0].title}
            time.sleep(0.15)
        return {"started": name, "note": "No new window has appeared yet. It may still be loading, or it may have used "
                                         "a window that was already open. Do not say that it is open."}

    def arrange(self, window: OpenWindow, action: str) -> dict[str, Any]:
        self._still(window)
        worked = (self.control.switch(window.handle) if action == "switch"
                  else self.control.show(window.handle, action))
        if not worked:
            raise ToolError("refused_by_windows", f"Windows did not {action} {window.title}.")
        return {action: window.title}

    def close(self, chosen: list[OpenWindow], cancel: Any = None) -> dict[str, Any]:
        """Ask each window to close, and report which ones really did."""
        asked, refused = [], []
        for window in chosen:
            check_turn(cancel)
            try:
                self._still(window)
            except ToolError:
                continue  # It closed by itself, or its number now belongs to another window.
            (asked if self.control.ask_to_close(window.handle) else refused).append(window)
        deadline = time.monotonic() + CLOSE_SECONDS
        while time.monotonic() < deadline and any(self._is_open(window) for window in asked):
            time.sleep(0.05)
        waiting = [window for window in asked if self._is_open(window)]
        result: dict[str, Any] = {"closed": [w.title for w in chosen if w not in waiting and w not in refused]}
        if waiting:
            result["still_open"] = [window.title for window in waiting]
            result["note"] = "These are still open. They may be asking whether to save. Jarvis never forces an app to close."
        if refused:
            result["refused"] = [window.title for window in refused]
            result["refused_note"] = "Windows did not allow it. The app may be running as administrator."
        return result

    def _is_open(self, window: OpenWindow) -> bool:
        return self.control.owner(window.handle) == window.process

    def _still(self, window: OpenWindow) -> None:
        if not self._is_open(window):
            raise ToolError("not_open", f"{window.title} is not open any more.")
