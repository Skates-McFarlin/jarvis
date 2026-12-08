"""Crisp typography resolution and text-document helpers for 100%-200% Windows DPI.

Uses point-based font sizes (setPointSizeF) so Qt scales text consistently across
100%, 125%, 150%, and 200% Windows DPI without blurry bitmap stretching.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from PySide6.QtGui import QFont, QFontDatabase, QTextBlockFormat, QTextCursor, QTextDocument

from .tokens import TypographyTokens

TextRole = Literal[
    "display",
    "title",
    "section",
    "body",
    "prose",
    "caption",
    "mono",
    "mono_small",
]


@lru_cache(maxsize=8)
def _available_families() -> frozenset[str]:
    return frozenset(QFontDatabase.families())


def resolve_font_family(fallbacks: tuple[str, ...]) -> str:
    """Pick the first installed font family from fallbacks, or the last fallback."""
    installed = _available_families()
    for family in fallbacks:
        if family in installed:
            return family
    return fallbacks[-1] if fallbacks else "Segoe UI"


def resolve_sans_family(tokens: TypographyTokens = TypographyTokens()) -> str:
    return resolve_font_family(tokens.sans_fallbacks)


def resolve_mono_family(tokens: TypographyTokens = TypographyTokens()) -> str:
    return resolve_font_family(tokens.mono_fallbacks)


def make_font(
    role: TextRole,
    tokens: TypographyTokens = TypographyTokens(),
    *,
    bold: bool | None = None,
) -> QFont:
    """Create a DPI-independent QFont for a semantic typography role."""
    is_mono = role in ("mono", "mono_small")
    family = resolve_mono_family(tokens) if is_mono else resolve_sans_family(tokens)

    size_map: dict[TextRole, float] = {
        "display": tokens.display_pt,
        "title": tokens.title_pt,
        "section": tokens.section_pt,
        "body": tokens.body_pt,
        "prose": tokens.prose_pt,
        "caption": tokens.caption_pt,
        "mono": tokens.mono_pt,
        "mono_small": tokens.mono_small_pt,
    }
    weight_map: dict[TextRole, QFont.Weight] = {
        "display": QFont.Weight.DemiBold,
        "title": QFont.Weight.DemiBold,
        "section": QFont.Weight.DemiBold,
        "body": QFont.Weight.Normal,
        "prose": QFont.Weight.Normal,
        "caption": QFont.Weight.Normal,
        "mono": QFont.Weight.Normal,
        "mono_small": QFont.Weight.Normal,
    }

    font = QFont(family)
    font.setPointSizeF(size_map[role])
    if bold is True:
        font.setWeight(QFont.Weight.DemiBold)
    elif bold is False:
        font.setWeight(QFont.Weight.Normal)
    else:
        font.setWeight(weight_map[role])

    font.setStyleHint(
        QFont.StyleHint.Monospace if is_mono else QFont.StyleHint.SansSerif
    )
    font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    font.setStyleStrategy(
        QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.PreferQuality
    )
    return font


def apply_document_line_height(
    document: QTextDocument,
    line_height_pct: float,
) -> None:
    """Apply proportional line height across all blocks of a QTextDocument."""
    cursor = QTextCursor(document)
    cursor.select(QTextCursor.SelectionType.Document)
    block_fmt = QTextBlockFormat()
    block_fmt.setLineHeight(
        line_height_pct,
        int(QTextBlockFormat.LineHeightTypes.ProportionalHeight.value),
    )
    cursor.mergeBlockFormat(block_fmt)
