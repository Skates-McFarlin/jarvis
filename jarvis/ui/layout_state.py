"""Layout modes, shell state persistence via State, and multi-monitor geometry validation."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Sequence

from PySide6.QtCore import QByteArray, QRect, QSize
from PySide6.QtGui import QGuiApplication


WORKSPACE_TAB_KEYS: tuple[str, ...] = (
    "sources",
    "artifacts",
    "tasks",
    "diffs",
    "knowledge",
    "diagnostics",
)

SHELL_STATE_METADATA_KEY = "shell_state"
DEFAULT_WINDOW_SIZE = QSize(1180, 760)
DEFAULT_SIDEBAR_WIDTH = 272
DEFAULT_WORKSPACE_WIDTH = 340
MIN_SIDEBAR_WIDTH = 210
MIN_CONVERSATION_WIDTH = 360
MIN_WORKSPACE_WIDTH = 260


class LayoutMode(str, Enum):
    """Three adaptive desktop layout modes."""

    COMPACT_ASSISTANT = "compact"
    STANDARD_CONVERSATION = "standard"
    EXPANDED_WORKSPACE = "expanded"

    @property
    def label(self) -> str:
        return {
            LayoutMode.COMPACT_ASSISTANT: "Compact Assistant",
            LayoutMode.STANDARD_CONVERSATION: "Standard Conversation",
            LayoutMode.EXPANDED_WORKSPACE: "Expanded Workspace",
        }[self]

    @property
    def short_label(self) -> str:
        return {
            LayoutMode.COMPACT_ASSISTANT: "Compact",
            LayoutMode.STANDARD_CONVERSATION: "Standard",
            LayoutMode.EXPANDED_WORKSPACE: "Expanded",
        }[self]

    @property
    def shortcut(self) -> str:
        return {
            LayoutMode.COMPACT_ASSISTANT: "Ctrl+1",
            LayoutMode.STANDARD_CONVERSATION: "Ctrl+2",
            LayoutMode.EXPANDED_WORKSPACE: "Ctrl+3",
        }[self]

    @classmethod
    def parse(cls, value: Any, default: LayoutMode | None = None) -> LayoutMode:
        fallback = default or cls.STANDARD_CONVERSATION
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            for item in cls:
                if item.value == normalized or item.name.lower() == normalized:
                    return item
        return fallback


@dataclass(frozen=True)
class ShellState:
    """Serializable UI shell state persisted across restarts."""

    layout_mode: LayoutMode = LayoutMode.STANDARD_CONVERSATION
    sidebar_visible: bool = True
    workspace_visible: bool = False
    active_workspace_tab: str = "sources"
    sidebar_width: int = DEFAULT_SIDEBAR_WIDTH
    workspace_width: int = DEFAULT_WORKSPACE_WIDTH
    splitter_sizes: tuple[int, ...] = ()
    geometry_b64: str = ""
    window_state_b64: str = ""
    active_task_id: int | None = None
    theme_mode: str = "system"

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout_mode": self.layout_mode.value,
            "sidebar_visible": bool(self.sidebar_visible),
            "workspace_visible": bool(self.workspace_visible),
            "active_workspace_tab": self.active_workspace_tab,
            "sidebar_width": int(self.sidebar_width),
            "workspace_width": int(self.workspace_width),
            "splitter_sizes": [int(v) for v in self.splitter_sizes],
            "geometry_b64": self.geometry_b64,
            "window_state_b64": self.window_state_b64,
            "active_task_id": self.active_task_id,
            "theme_mode": self.theme_mode,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> ShellState:
        if not isinstance(raw, dict):
            return cls()
        mode = LayoutMode.parse(raw.get("layout_mode"), LayoutMode.STANDARD_CONVERSATION)
        tab = raw.get("active_workspace_tab")
        if not isinstance(tab, str) or tab not in WORKSPACE_TAB_KEYS:
            tab = WORKSPACE_TAB_KEYS[0]

        sidebar_w = _clamp_int(raw.get("sidebar_width"), DEFAULT_SIDEBAR_WIDTH, 160, 640)
        workspace_w = _clamp_int(raw.get("workspace_width"), DEFAULT_WORKSPACE_WIDTH, 220, 820)

        raw_sizes = raw.get("splitter_sizes")
        sizes: tuple[int, ...] = ()
        if isinstance(raw_sizes, list) and all(isinstance(x, (int, float)) and x >= 0 for x in raw_sizes):
            sizes = tuple(int(x) for x in raw_sizes)

        geometry_b64 = raw.get("geometry_b64") if isinstance(raw.get("geometry_b64"), str) else ""
        window_state_b64 = (
            raw.get("window_state_b64") if isinstance(raw.get("window_state_b64"), str) else ""
        )

        raw_task_id = raw.get("active_task_id")
        active_task_id = raw_task_id if isinstance(raw_task_id, int) and raw_task_id > 0 else None

        theme_mode = raw.get("theme_mode")
        if not isinstance(theme_mode, str) or theme_mode not in {"system", "light", "dark", "high_contrast"}:
            theme_mode = "system"

        default_sidebar = mode != LayoutMode.COMPACT_ASSISTANT
        default_workspace = mode == LayoutMode.EXPANDED_WORKSPACE
        sidebar_visible = (
            bool(raw["sidebar_visible"])
            if isinstance(raw.get("sidebar_visible"), bool)
            else default_sidebar
        )
        workspace_visible = (
            bool(raw["workspace_visible"])
            if isinstance(raw.get("workspace_visible"), bool)
            else default_workspace
        )

        return cls(
            layout_mode=mode,
            sidebar_visible=sidebar_visible,
            workspace_visible=workspace_visible,
            active_workspace_tab=tab,
            sidebar_width=sidebar_w,
            workspace_width=workspace_w,
            splitter_sizes=sizes,
            geometry_b64=geometry_b64,
            window_state_b64=window_state_b64,
            active_task_id=active_task_id,
            theme_mode=theme_mode,
        )


def _clamp_int(value: Any, default: int, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return max(minimum, min(maximum, int(value)))


def encode_qt_bytes(data: QByteArray | bytes) -> str:
    raw = bytes(data)
    return base64.b64encode(raw).decode("ascii") if raw else ""


def decode_qt_bytes(encoded: str) -> QByteArray:
    if not encoded:
        return QByteArray()
    try:
        return QByteArray(base64.b64decode(encoded.encode("ascii"), validate=True))
    except (ValueError, UnicodeEncodeError):
        return QByteArray()


def available_screen_geometries(
    screens_provider: Callable[[], Sequence[QRect]] | None = None,
) -> list[QRect]:
    """Return available geometries for all active screens, primary first."""
    if screens_provider is not None:
        return [QRect(r) for r in screens_provider() if isinstance(r, QRect) and r.isValid()]

    screens = list(QGuiApplication.screens())
    primary = QGuiApplication.primaryScreen()
    if primary is not None and primary in screens:
        screens.remove(primary)
        screens.insert(0, primary)

    geometries: list[QRect] = []
    for screen in screens:
        avail = screen.availableGeometry()
        if avail.isValid() and avail.width() > 0 and avail.height() > 0:
            geometries.append(QRect(avail))
    return geometries


def is_rect_visible_on_screens(
    rect: QRect,
    screen_geometries: Sequence[QRect],
    *,
    min_visible_width: int = 120,
    min_visible_height: int = 64,
) -> bool:
    """Return True if a usable portion of rect (including its titlebar top) is on-screen."""
    if not rect.isValid() or rect.width() <= 0 or rect.height() <= 0:
        return False
    if not screen_geometries:
        return True

    req_w = min(min_visible_width, rect.width())
    req_h = min(min_visible_height, rect.height())
    for screen_rect in screen_geometries:
        inter = rect.intersected(screen_rect)
        if not inter.isValid():
            continue
        titlebar_accessible = screen_rect.top() <= rect.top() <= screen_rect.bottom() - 32
        if inter.width() >= req_w and inter.height() >= req_h and titlebar_accessible:
            return True
    return False


def validate_rect_on_screens(
    rect: QRect,
    screen_geometries: Sequence[QRect],
    *,
    default_size: QSize = DEFAULT_WINDOW_SIZE,
    min_visible_width: int = 120,
    min_visible_height: int = 64,
) -> QRect:
    """Ensure a restored window QRect sits visibly within an active screen's availableGeometry."""
    if not screen_geometries:
        if rect.isValid() and rect.width() > 0 and rect.height() > 0:
            return QRect(rect)
        return QRect(80, 60, default_size.width(), default_size.height())

    primary = screen_geometries[0]

    if is_rect_visible_on_screens(
        rect,
        screen_geometries,
        min_visible_width=min_visible_width,
        min_visible_height=min_visible_height,
    ):
        # Find the screen with the largest intersection and ensure dimensions fit cleanly.
        best_screen = max(
            screen_geometries,
            key=lambda s: _rect_area(rect.intersected(s)),
        )
        width = min(rect.width(), best_screen.width())
        height = min(rect.height(), best_screen.height())
        x = min(max(rect.x(), best_screen.left() - width + min_visible_width), best_screen.right() - min_visible_width + 1)
        y = min(max(rect.y(), best_screen.top()), best_screen.bottom() - min(min_visible_height, height) + 1)
        return QRect(x, y, width, height)

    # Disconnected monitor or off-screen coordinates: fit & center on primary screen.
    target_w = rect.width() if rect.isValid() and rect.width() >= 320 else default_size.width()
    target_h = rect.height() if rect.isValid() and rect.height() >= 240 else default_size.height()
    width = min(target_w, primary.width())
    height = min(target_h, primary.height())
    x = primary.left() + max(0, (primary.width() - width) // 2)
    y = primary.top() + max(0, (primary.height() - height) // 2)
    return QRect(x, y, width, height)


def _rect_area(rect: QRect) -> int:
    if not rect.isValid():
        return 0
    return max(0, rect.width()) * max(0, rect.height())


class ShellStateStore:
    """Persists and restores ShellState via State.project_metadata()."""

    def __init__(self, state: Any | None) -> None:
        self._state = state

    def set_state(self, state: Any | None) -> None:
        self._state = state

    def load(self) -> ShellState:
        if self._state is None:
            return ShellState()
        try:
            info = self._state.project_metadata()
            metadata = info.get("metadata", {}) if isinstance(info, dict) else {}
            return ShellState.from_dict(metadata.get(SHELL_STATE_METADATA_KEY))
        except Exception:
            return ShellState()

    def save(self, shell_state: ShellState) -> None:
        if self._state is None:
            return
        self._state.update_project_metadata({SHELL_STATE_METADATA_KEY: shell_state.to_dict()})
