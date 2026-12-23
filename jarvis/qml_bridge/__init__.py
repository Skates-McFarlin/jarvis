"""PySide6 Qt Quick (QML) view-model bridge for the Jarvis desktop shell.

All UI communication with the plain-Python runtime goes strictly through
`jarvis.qt_adapter.QtRuntimeAdapter` and `jarvis.app_context.ShellContext`.
"""

from __future__ import annotations

from .app_state import AppState
from .artifact_vm import ArtifactVM
from .chat_vm import ChatVM, QmlTranscriptModel, parse_structured_blocks
from .coding_vm import CodingVM
from .composer_vm import ComposerVM
from .overlay_vm import OverlayVM
from .quick_vm import QuickVM
from .workspace_vm import WorkspaceVM

__all__ = [
    "AppState",
    "ArtifactVM",
    "ChatVM",
    "CodingVM",
    "ComposerVM",
    "OverlayVM",
    "QmlTranscriptModel",
    "QuickVM",
    "WorkspaceVM",
    "parse_structured_blocks",
]
