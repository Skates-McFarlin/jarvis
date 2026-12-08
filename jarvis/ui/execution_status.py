"""Truthful execution status formatter and discreet status bar for the conversation pane.

Strictly reflects real Phase 2 runtime events (RunStartedEvent, PhaseChangedEvent,
ToolProgressEvent, EvidenceReadyEvent, TokenDeltaEvent, RunCanceledEvent,
RunErrorEvent, RunCompletedEvent). Never fabricates progress bars, synthetic
timers, or private chain-of-thought text.
"""

from __future__ import annotations

import re
from typing import Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QWidget

from ..runtime_events import (
    EvidenceReadyEvent,
    PhaseChangedEvent,
    RunCanceledEvent,
    RunCompletedEvent,
    RunErrorEvent,
    RunStartedEvent,
    RuntimeEvent,
    TokenDeltaEvent,
    ToolProgressEvent,
)
from .theme import repolish

StatusTone = Literal["neutral", "accent", "success", "warning", "danger"]

_COT_TAG_RE = re.compile(
    r"<(?:think|thinking|thought|reasoning|chain_of_thought)[^>]*>[\s\S]*?(?:</(?:think|thinking|thought|reasoning|chain_of_thought)>|$)",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")

_PHASE_CANONICAL: dict[str, str] = {
    "preparing": "Preparing",
    "routing": "Routing",
    "thinking": "Preparing",
    "searching": "Searching",
    "retrieving": "Retrieving",
    "generating": "Generating",
    "reviewing capture": "Reviewing capture",
    "inspecting workspace": "Inspecting workspace",
    "applying workspace edits": "Applying workspace edits",
    "inspecting app window": "Inspecting app window",
    "applying app actions": "Applying app actions",
    "syncing knowledge": "Syncing knowledge",
    "awaiting approval": "Awaiting approval",
}


def sanitize_status_text(raw: str, *, max_len: int = 72) -> str:
    """Strip any chain-of-thought blocks and collapse whitespace to one concise line."""
    if not raw:
        return ""
    cleaned = _COT_TAG_RE.sub("", raw)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


def format_runtime_status(event: RuntimeEvent) -> tuple[str, StatusTone] | None:
    """Map a real RuntimeEvent to a truthful (status_text, tone) pair, or None if no change."""
    if isinstance(event, RunStartedEvent):
        return ("Preparing", "accent")

    if isinstance(event, PhaseChangedEvent):
        phase_clean = sanitize_status_text(event.phase, max_len=40)
        if not phase_clean:
            return ("Working", "accent")
        canonical = _PHASE_CANONICAL.get(phase_clean.lower(), phase_clean)
        if canonical == "Routing" and event.detail:
            detail_clean = sanitize_status_text(event.detail, max_len=48)
            if detail_clean:
                return (f"Routing · {detail_clean}", "accent")
        return (canonical, "accent")

    if isinstance(event, EvidenceReadyEvent):
        count = len(event.links)
        if count > 0:
            noun = "source" if count == 1 else "sources"
            return (f"Retrieving · {count} {noun}", "accent")
        return ("Retrieving", "accent")

    if isinstance(event, ToolProgressEvent):
        tool = sanitize_status_text(event.tool.replace("_", " "), max_len=28) if event.tool else ""
        stage = sanitize_status_text(event.stage or event.status, max_len=24)
        if tool and stage:
            return (f"Running tool: {tool} ({stage})", "accent")
        if tool:
            return (f"Running tool: {tool}", "accent")
        if stage:
            return (f"Running tool: {stage}", "accent")
        return ("Running tool", "accent")

    if isinstance(event, TokenDeltaEvent):
        return ("Generating", "accent")

    if isinstance(event, RunCanceledEvent):
        return ("Canceled", "neutral")

    if isinstance(event, RunErrorEvent):
        msg = sanitize_status_text(event.user_message or event.message, max_len=72)
        tone: StatusTone = "warning" if event.recoverable else "danger"
        return (f"Error: {msg}" if msg else "Error", tone)

    if isinstance(event, RunCompletedEvent):
        return ("", "neutral")

    return None


class ExecutionStatusBar(QFrame):
    """Discreet execution status strip driven strictly by real RuntimeEvent updates.

    Hidden when idle so the conversation workspace stays calm; never renders a
    fabricated progress bar or synthetic timer-based status.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._status_text: str = ""
        self._tone: StatusTone = "neutral"

        self.setProperty("jarvisPrimitive", "executionStatusBar")
        self.setProperty("tone", self._tone)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 4, 12, 4)
        layout.setSpacing(8)

        self.dot_label = QLabel(self)
        self.dot_label.setProperty("jarvisRole", "statusDot")
        self.dot_label.setProperty("tone", self._tone)
        self.dot_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.dot_label, 0, Qt.AlignmentFlag.AlignVCenter)

        self.text_label = QLabel("", self)
        self.text_label.setProperty("jarvisRole", "executionStatusText")
        self.text_label.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.text_label, 1, Qt.AlignmentFlag.AlignVCenter)

        self.setVisible(False)
        repolish(self)
        repolish(self.dot_label)

    @property
    def status_text(self) -> str:
        return self._status_text

    @property
    def tone(self) -> StatusTone:
        return self._tone

    def set_status(self, text: str, tone: StatusTone = "accent") -> None:
        clean = sanitize_status_text(text)
        self._status_text = clean
        self._tone = tone
        if not clean:
            self.text_label.setText("")
            self.setVisible(False)
            return
        self.text_label.setText(clean)
        self.setProperty("tone", tone)
        self.dot_label.setProperty("tone", tone)
        self.setAccessibleName(f"Execution status: {clean}")
        self.setVisible(True)
        repolish(self)
        repolish(self.dot_label)

    def clear_status(self) -> None:
        self.set_status("", "neutral")

    def apply_event(self, event: RuntimeEvent) -> str:
        """Apply a real RuntimeEvent and return the resulting truthful status label."""
        mapped = format_runtime_status(event)
        if mapped is None:
            return self._status_text
        text, tone = mapped
        self.set_status(text, tone)
        return text
