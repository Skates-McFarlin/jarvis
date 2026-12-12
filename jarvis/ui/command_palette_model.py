"""Command palette items, fuzzy matching and the list model used by the QML palette."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from PySide6.QtCore import QAbstractListModel, QModelIndex, Qt


@dataclass(frozen=True)
class PaletteItem:
    """Single actionable row in the universal command palette."""

    key: str
    title: str
    subtitle: str
    category: str
    icon_name: str
    action_kind: str
    badge: str = ""
    badge_tone: str = "neutral"
    shortcut: str = ""
    keywords: tuple[str, ...] = ()
    enabled: bool = True
    payload: Any = None
    priority: int = 0

    def search_fields(self) -> tuple[str, str, str, str]:
        return (
            self.title,
            self.subtitle,
            self.category,
            " ".join(self.keywords),
        )


def _subsequence_score(needle: str, haystack: str) -> int | None:
    """Score a case-insensitive subsequence match; returns None if not matched."""
    if not needle:
        return 0
    h_len = len(haystack)
    n_len = len(needle)
    if n_len > h_len:
        return None

    # Fast exact / prefix / substring checks first.
    if haystack == needle:
        return 1000
    if haystack.startswith(needle):
        return 850 - min(100, h_len - n_len)
    sub_idx = haystack.find(needle)
    if sub_idx >= 0:
        boundary_bonus = 60 if (sub_idx == 0 or haystack[sub_idx - 1] in " _-./:·") else 0
        return 680 + boundary_bonus - min(120, sub_idx * 2) - min(80, h_len - n_len)

    # Ordered fuzzy subsequence scoring with consecutive + word-boundary bonuses.
    score = 300
    h_idx = 0
    prev_match = -2
    for ch in needle:
        found = haystack.find(ch, h_idx)
        if found < 0:
            return None
        if found == prev_match + 1:
            score += 24
        elif found == 0 or haystack[found - 1] in " _-./:·":
            score += 18
        else:
            score -= min(8, found - max(0, prev_match))
        prev_match = found
        h_idx = found + 1
    score -= min(60, h_len - n_len)
    return max(1, score)


def score_palette_item(query: str, item: PaletteItem) -> int | None:
    """Return a relevance score for *item* against *query*, or None if no match.

    Supports multi-word queries where every whitespace-delimited token must match
    at least one field (title, subtitle, category, or keywords).
    """
    cleaned = query.strip().casefold()
    if not cleaned:
        return 100 + item.priority

    title_l, subtitle_l, category_l, keywords_l = (f.casefold() for f in item.search_fields())
    tokens = cleaned.split()

    total_score = item.priority
    for token in tokens:
        best: int | None = None
        for field_text, weight in (
            (title_l, 1.0),
            (category_l, 0.72),
            (keywords_l, 0.68),
            (subtitle_l, 0.58),
        ):
            if not field_text:
                continue
            raw = _subsequence_score(token, field_text)
            if raw is not None:
                weighted = int(raw * weight)
                if best is None or weighted > best:
                    best = weighted
        if best is None:
            return None
        total_score += best

    # Bonus if the full query string matches the title directly.
    if len(tokens) > 1:
        full_title = _subsequence_score(cleaned, title_l)
        if full_title is not None:
            total_score += full_title // 2

    if not item.enabled:
        total_score -= 120
    return total_score


def filter_palette_items(query: str, items: Sequence[PaletteItem], *, limit: int = 80) -> list[PaletteItem]:
    """Filter and rank *items* by fuzzy relevance to *query*."""
    scored: list[tuple[int, int, PaletteItem]] = []
    for idx, item in enumerate(items):
        s = score_palette_item(query, item)
        if s is not None:
            scored.append((s, -idx, item))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [row[2] for row in scored[:limit]]


class PaletteListModel(QAbstractListModel):
    """Virtualized list model backing the command palette's QListView."""

    ITEM_ROLE = int(Qt.ItemDataRole.UserRole) + 1
    KeyRole = int(Qt.ItemDataRole.UserRole) + 2
    TitleRole = int(Qt.ItemDataRole.UserRole) + 3
    SubtitleRole = int(Qt.ItemDataRole.UserRole) + 4
    CategoryRole = int(Qt.ItemDataRole.UserRole) + 5
    IconNameRole = int(Qt.ItemDataRole.UserRole) + 6
    ActionKindRole = int(Qt.ItemDataRole.UserRole) + 7
    BadgeRole = int(Qt.ItemDataRole.UserRole) + 8
    BadgeToneRole = int(Qt.ItemDataRole.UserRole) + 9
    ShortcutRole = int(Qt.ItemDataRole.UserRole) + 10
    EnabledRole = int(Qt.ItemDataRole.UserRole) + 11

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self._items: list[PaletteItem] = []

    def roleNames(self) -> dict[int, bytes]:  # type: ignore[override]
        return {
            int(Qt.ItemDataRole.DisplayRole): b"display",
            self.KeyRole: b"itemKey",
            self.TitleRole: b"title",
            self.SubtitleRole: b"subtitle",
            self.CategoryRole: b"category",
            self.IconNameRole: b"iconName",
            self.ActionKindRole: b"actionKind",
            self.BadgeRole: b"badge",
            self.BadgeToneRole: b"badgeTone",
            self.ShortcutRole: b"shortcut",
            self.EnabledRole: b"isEnabled",
        }

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # type: ignore[override]
        if parent.isValid():
            return 0
        return len(self._items)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:  # type: ignore[override]
        if not index.isValid() or not (0 <= index.row() < len(self._items)):
            return None
        item = self._items[index.row()]
        if role == self.ITEM_ROLE:
            return item
        if role == Qt.ItemDataRole.DisplayRole or role == self.TitleRole:
            return item.title
        if role == self.KeyRole:
            return item.key
        if role == self.SubtitleRole:
            return item.subtitle
        if role == self.CategoryRole:
            return item.category
        if role == self.IconNameRole:
            return item.icon_name
        if role == self.ActionKindRole:
            return item.action_kind
        if role == self.BadgeRole:
            return item.badge
        if role == self.BadgeToneRole:
            return item.badge_tone
        if role == self.ShortcutRole:
            return item.shortcut
        if role == self.EnabledRole:
            return item.enabled
        if role == Qt.ItemDataRole.ToolTipRole:
            return f"{item.title}\n{item.subtitle}"
        if role == Qt.ItemDataRole.AccessibleTextRole:
            parts = [item.title, item.category]
            if item.badge:
                parts.append(item.badge)
            if item.shortcut:
                parts.append(item.shortcut)
            return ", ".join(parts)
        return None

    def set_items(self, items: Sequence[PaletteItem]) -> None:
        self.beginResetModel()
        self._items = list(items)
        self.endResetModel()

    def item_at(self, row: int) -> PaletteItem | None:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def items(self) -> tuple[PaletteItem, ...]:
        return tuple(self._items)
