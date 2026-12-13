"""Remember the desktop window's size, position and side panel widths between launches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..persistence import atomic_write_json

FILE_NAME = "window-layout.json"

SIDEBAR_RANGE = (200, 480)
DRAWER_RANGE = (260, 720)
ARTIFACTS_RANGE = (360, 1100)


def clamp_width(value: Any, bounds: tuple[int, int], default: int) -> int:
    try:
        width = int(value)
    except (TypeError, ValueError):
        return default
    return max(bounds[0], min(bounds[1], width))


class WindowLayoutStore:
    """A small JSON file in the state folder. A missing or damaged file means defaults."""

    def __init__(self, folder: Path | None) -> None:
        self.path = Path(folder) / FILE_NAME if folder is not None else None
        self.values: dict[str, Any] = {}
        if self.path is not None:
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.values = data
            except (OSError, ValueError):
                pass

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def update(self, values: dict[str, Any]) -> None:
        if all(self.values.get(key) == value for key, value in values.items()):
            return
        self.values = {**self.values, **values}
        if self.path is None:
            return
        try:
            atomic_write_json(self.path, self.values)
        except OSError:
            pass  # Losing a window size is not worth interrupting the user.

    def geometry(self) -> dict[str, int] | None:
        raw = self.values.get("geometry")
        if not isinstance(raw, dict):
            return None
        try:
            geo = {key: int(raw[key]) for key in ("x", "y", "width", "height")}
        except (KeyError, TypeError, ValueError):
            return None
        return geo if geo["width"] > 0 and geo["height"] > 0 else None
