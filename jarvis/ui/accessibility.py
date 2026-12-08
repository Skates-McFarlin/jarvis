"""Custom QAccessibleWidget adapters and UIA factory for Jarvis PySide6 controls.

Ensures Windows UI Automation (UIA) exposes semantic ControlTypes, Names,
Descriptions, Values, and States for custom-painted and composite widgets
(workspace drawer tabs, runtime status indicator, alert banners, and voice
audio level meter), resolving the legacy Tk 8.6 UIA gaps.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtGui import QAccessible, QAccessibleEvent
from PySide6.QtWidgets import QAccessibleWidget, QPushButton, QWidget


class JarvisTabButtonAccessible(QAccessibleWidget):
    """Expose checkable workspace drawer tab buttons as UIA PageTab items."""

    def __init__(self, widget: QPushButton) -> None:
        super().__init__(widget, QAccessible.Role.PageTab)

    def role(self) -> QAccessible.Role:  # type: ignore[override]
        return QAccessible.Role.PageTab

    def state(self) -> QAccessible.State:  # type: ignore[override]
        st = super().state()
        w = self.widget()
        if isinstance(w, QPushButton):
            st.selectable = True
            st.selected = w.isChecked()
            st.checkable = False
            st.checked = False
        return st

    def text(self, t: QAccessible.Text) -> str:  # type: ignore[override]
        w = self.widget()
        if isinstance(w, QPushButton):
            if t == QAccessible.Text.Name:
                return w.accessibleName() or w.text().replace("&", "").strip()
            if t == QAccessible.Text.Description:
                return w.accessibleDescription() or w.toolTip() or ""
        return super().text(t)


class JarvisStatusIndicatorAccessible(QAccessibleWidget):
    """Expose RuntimeStatusIndicator with StatusBar/Indicator semantics."""

    def __init__(self, widget: QWidget) -> None:
        super().__init__(widget, QAccessible.Role.Indicator)

    def role(self) -> QAccessible.Role:  # type: ignore[override]
        return QAccessible.Role.Indicator

    def text(self, t: QAccessible.Text) -> str:  # type: ignore[override]
        w = self.widget()
        if w is not None:
            if t == QAccessible.Text.Name:
                return w.accessibleName() or f"Runtime status: {getattr(w, 'status_text', 'Ready')}"
            if t == QAccessible.Text.Value:
                return str(getattr(w, "status_text", "Ready"))
            if t == QAccessible.Text.Description:
                return w.accessibleDescription() or w.toolTip() or ""
        return super().text(t)


class JarvisBannerAccessible(QAccessibleWidget):
    """Expose JarvisBanner notifications as UIA AlertMessage regions."""

    def __init__(self, widget: QWidget) -> None:
        super().__init__(widget, QAccessible.Role.AlertMessage)

    def role(self) -> QAccessible.Role:  # type: ignore[override]
        return QAccessible.Role.AlertMessage

    def text(self, t: QAccessible.Text) -> str:  # type: ignore[override]
        w = self.widget()
        if w is not None:
            if t == QAccessible.Text.Name:
                title_lbl = getattr(w, "title_label", None)
                title = title_lbl.text() if title_lbl is not None else ""
                return w.accessibleName() or title or "Notification banner"
            if t == QAccessible.Text.Description:
                body_lbl = getattr(w, "body_label", None)
                body = body_lbl.text() if body_lbl is not None else ""
                return w.accessibleDescription() or body or ""
        return super().text(t)


class JarvisVoiceMeterAccessible(QAccessibleWidget):
    """Expose custom-painted VoiceLevelMeter with live voice state and level."""

    def __init__(self, widget: QWidget) -> None:
        super().__init__(widget, QAccessible.Role.Indicator)

    def role(self) -> QAccessible.Role:  # type: ignore[override]
        return QAccessible.Role.Indicator

    def text(self, t: QAccessible.Text) -> str:  # type: ignore[override]
        w = self.widget()
        if w is not None:
            if t == QAccessible.Text.Name:
                return w.accessibleName() or "Voice audio level meter"
            if t == QAccessible.Text.Value:
                level_pct = int(round(float(getattr(w, "_display_level", 0.0)) * 100.0))
                vstate = str(getattr(w, "_state", "Ready"))
                return f"{vstate} ({level_pct}%)"
            if t == QAccessible.Text.Description:
                return w.accessibleDescription() or "Live microphone and speech audio level indicator"
        return super().text(t)


def _jarvis_accessible_factory(_classname: str, obj: Any) -> QAccessibleWidget | None:
    if not isinstance(obj, QWidget):
        return None
    cls_name = type(obj).__name__
    if isinstance(obj, QPushButton) and (
        cls_name == "WorkspaceTabButton" or obj.property("jarvisRole") == "tabButton"
    ):
        return JarvisTabButtonAccessible(obj)
    primitive = obj.property("jarvisPrimitive")
    if cls_name == "RuntimeStatusIndicator" or primitive == "statusPill":
        return JarvisStatusIndicatorAccessible(obj)
    if cls_name == "JarvisBanner" or primitive == "banner":
        return JarvisBannerAccessible(obj)
    if cls_name == "VoiceLevelMeter" or primitive == "voiceLevelMeter" or obj.objectName() == "JarvisVoiceLevelMeter":
        return JarvisVoiceMeterAccessible(obj)
    return None


_FACTORY_INSTALLED = False


def install_accessibility_factory() -> bool:
    """Install Jarvis's QAccessible factory at the top of Qt's LIFO factory stack."""
    global _FACTORY_INSTALLED
    if _FACTORY_INSTALLED:
        try:
            QAccessible.removeFactory(_jarvis_accessible_factory)
        except Exception:
            pass
    QAccessible.installFactory(_jarvis_accessible_factory)
    _FACTORY_INSTALLED = True
    return True


def announce_accessibility_change(
    widget: QWidget,
    event_type: QAccessible.Event = QAccessible.Event.NameChanged,
) -> None:
    """Notify active UIA clients (Narrator, NVDA, Accessibility Insights) of state changes."""
    if not QAccessible.isActive():
        return
    try:
        QAccessible.updateAccessibility(QAccessibleEvent(widget, event_type))
    except Exception:
        pass
