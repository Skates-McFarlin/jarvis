"""Keeps the knowledge index current while the desktop app is open."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from PySide6.QtCore import QObject, QTimer, Slot

from ..knowledge import SUPPORTED, Knowledge
from ..knowledge_watch import DirectoryWatch


class KnowledgeAutoSync(QObject):
    """Watch every knowledge folder and ask the view-model to sync once changes settle.

    Checking a watch never blocks, so this runs on a GUI timer. The sync itself is a normal
    background run. Work waits while a reply is being generated, because both use the CPU.
    """

    def __init__(
        self,
        workspace_vm: Any,
        state: Any,
        *,
        poll_ms: int = 500,
        startup_delay: float = 5.0,
        debounce: float = 2.0,
        burst_limit: float = 30.0,
        retry: float = 60.0,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._vm = workspace_vm
        self._excludes = Knowledge(state, enable_vectors=False).excludes
        self._startup_delay, self._debounce = startup_delay, debounce
        self._burst_limit, self._retry = burst_limit, retry
        self._watches: dict[str, DirectoryWatch] = {}
        self._retry_at: dict[str, float] = {}
        self._due: float | None = None
        self._latest: float | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(poll_ms)
        self._timer.timeout.connect(self._tick)
        workspace_vm.knowledgeAutoSyncFinished.connect(self._on_finished)

    def start(self) -> None:
        # Catch up on anything edited while Jarvis was closed.
        self._due = time.monotonic() + self._startup_delay
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        for root in list(self._watches):
            self._watches.pop(root).close()

    def _ignored(self, root: Path, path: Path) -> bool:
        # Files that are never indexed, such as logs and images, should not cause a scan.
        return self._excludes(root, path) or path.suffix.lower() not in SUPPORTED and path.is_file()

    def _update_watches(self, roots: set[str], now: float) -> bool:
        """Match watches to the configured folders. Returns True when a lost folder came back."""
        for root in set(self._watches) - roots:
            self._watches.pop(root).close()
        for root in set(self._retry_at) - roots:
            del self._retry_at[root]
        recovered = False
        for root in roots - set(self._watches):
            if now < self._retry_at.get(root, 0.0):
                continue
            try:
                self._watches[root] = DirectoryWatch(Path(root), self._ignored)
            except OSError:
                self._retry_at[root] = now + self._retry
            else:
                recovered |= self._retry_at.pop(root, None) is not None
        return recovered

    @Slot()
    def _tick(self) -> None:
        now = time.monotonic()
        changed = self._update_watches({item["path"] for item in self._vm.knowledgeRoots}, now)
        for root, watch in list(self._watches.items()):
            try:
                changed |= watch.changed()
            except OSError:
                self._watches.pop(root).close()
                self._retry_at[root] = now + self._retry
        if changed:
            self._latest = self._latest or now + self._burst_limit
            self._due = min(now + self._debounce, self._latest)
        if self._due is not None and now >= self._due and self._vm.autoSyncKnowledge():
            self._due = self._latest = None

    @Slot(bool)
    def _on_finished(self, settled: bool) -> None:
        # A missing folder syncs when it returns, so only busy files need another look.
        if not settled and self._due is None and not self._retry_at:
            self._due = time.monotonic() + self._retry
