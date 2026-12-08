"""Integrated Artifact Workbench for Jarvis's PySide6 secondary workspace.

Supports Markdown, plain text, syntax-highlighted code, structured tables
(QTableView + QAbstractTableModel), images (zoom/fit), reports, and file diffs
(side-by-side and unified via Python difflib + synced QPlainTextEdit).

Enforces zero QWebEngineView and zero inline setStyleSheet() calls.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable, Sequence

from PySide6.QtCore import QModelIndex, QRegularExpression, Qt, Signal, Slot
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPixmap,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListView,
    QPlainTextEdit,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableView,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..state import State
from .artifact_workbench_model import (
    ArtifactListModel,
    ArtifactProvenance,
    ArtifactRecord,
    ArtifactRevision,
    ArtifactStore,
    DiffComputation,
    DiffLineTag,
    ExportResult,
    OverwriteResponse,
    StructuredTableModel,
    compute_diff,
    parse_unified_diff_to_side_by_side,
    suggest_non_colliding_path,
    supported_export_formats,
    utc_now_iso,
)
from .primitives import (
    JarvisBadge,
    JarvisBanner,
    JarvisButton,
    JarvisEmptyState,
    JarvisLabel,
    JarvisLineEdit,
    JarvisSearchInput,
    JarvisSplitter,
)
from .theme import ThemeManager, repolish
from .tokens import LIGHT_THEME, ThemeTokens
from .turn_elements import ArtifactCard, ImageAttachment, ProposedFileChange
from .typography import make_font


# ---------------------------------------------------------------------------
# Lightweight theme-aware QSyntaxHighlighter (Python, JSON, Diff, Generic)
# ---------------------------------------------------------------------------

class CodeSyntaxHighlighter(QSyntaxHighlighter):
    """Theme-token-aware syntax highlighter for code, JSON, and unified diffs."""

    def __init__(
        self,
        document: QTextDocument,
        *,
        language: str = "python",
        tokens: ThemeTokens = LIGHT_THEME,
    ) -> None:
        super().__init__(document)
        self._language = language.lower()
        self._tokens = tokens
        self._rules: list[tuple[QRegularExpression, QTextCharFormat]] = []
        self._rebuild_rules()

    def set_language(self, language: str) -> None:
        lang = (language or "").lower()
        if lang != self._language:
            self._language = lang
            self._rebuild_rules()
            self.rehighlight()

    def set_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self._rebuild_rules()
        self.rehighlight()

    def _fmt(self, color_hex: str, *, bold: bool = False, italic: bool = False, bg_hex: str | None = None) -> QTextCharFormat:
        fmt = QTextCharFormat()
        fmt.setForeground(QColor(color_hex))
        if bold:
            fmt.setFontWeight(QFont.Weight.DemiBold)
        if italic:
            fmt.setFontItalic(True)
        if bg_hex:
            fmt.setBackground(QColor(bg_hex))
        return fmt

    def _rebuild_rules(self) -> None:
        c = self._tokens.colors
        kw_fmt = self._fmt(c.accent, bold=True)
        str_fmt = self._fmt(c.success_fg)
        num_fmt = self._fmt(c.info_fg)
        comment_fmt = self._fmt(c.text_muted, italic=True)
        type_fmt = self._fmt(c.warning_fg, bold=True)

        rules: list[tuple[QRegularExpression, QTextCharFormat]] = []
        if self._language == "diff":
            rules.append((QRegularExpression(r"^\+.*$"), self._fmt(c.success_fg, bg_hex=c.success_bg)))
            rules.append((QRegularExpression(r"^-.*$"), self._fmt(c.danger_fg, bg_hex=c.danger_bg)))
            rules.append((QRegularExpression(r"^@@.*@@.*$"), self._fmt(c.info_fg, bold=True, bg_hex=c.info_bg)))
            rules.append((QRegularExpression(r"^(diff --git|index |--- |\+\+\+ ).*$"), self._fmt(c.text_secondary, bold=True)))
        elif self._language == "json":
            rules.append((QRegularExpression(r'"[^"\\]*(\\.[^"\\]*)*"\s*(?=:)'), kw_fmt))
            rules.append((QRegularExpression(r':\s*"[^"\\]*(\\.[^"\\]*)*"'), str_fmt))
            rules.append((QRegularExpression(r"\b(true|false|null)\b"), type_fmt))
            rules.append((QRegularExpression(r"\b-?\d+(\.\d+)?([eE][+-]?\d+)?\b"), num_fmt))
        elif self._language in ("python", "py"):
            py_kw = (
                r"\b(False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|"
                r"except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|"
                r"return|try|while|with|yield)\b"
            )
            rules.append((QRegularExpression(py_kw), kw_fmt))
            rules.append((QRegularExpression(r"\b[A-Z][A-Za-z0-9_]*\b"), type_fmt))
            rules.append((QRegularExpression(r"\b\d+(\.\d+)?\b"), num_fmt))
            rules.append((QRegularExpression(r'"[^"\\]*(\\.[^"\\]*)*"'), str_fmt))
            rules.append((QRegularExpression(r"'[^'\\]*(\\.[^'\\]*)*'"), str_fmt))
            rules.append((QRegularExpression(r"#[^\n]*"), comment_fmt))
        else:
            generic_kw = (
                r"\b(function|const|let|var|return|if|else|for|while|class|import|export|from|"
                r"SELECT|FROM|WHERE|INSERT|UPDATE|DELETE|CREATE|TABLE|JOIN|ORDER|BY|GROUP|AS|AND|OR)\b"
            )
            rules.append((QRegularExpression(generic_kw), kw_fmt))
            rules.append((QRegularExpression(r"\b\d+(\.\d+)?\b"), num_fmt))
            rules.append((QRegularExpression(r'"[^"\\]*(\\.[^"\\]*)*"'), str_fmt))
            rules.append((QRegularExpression(r"'[^'\\]*(\\.[^'\\]*)*'"), str_fmt))
            rules.append((QRegularExpression(r"(//|#|--).*$"), comment_fmt))
        self._rules = rules

    def highlightBlock(self, text: str) -> None:
        for pattern, fmt in self._rules:
            it = pattern.globalMatch(text)
            while it.hasNext():
                m = it.next()
                self.setFormat(m.capturedStart(), m.capturedLength(), fmt)


# ---------------------------------------------------------------------------
# Diff Viewer Widget (Side-by-Side + Unified, synced scrollbars, difflib)
# ---------------------------------------------------------------------------

class _TextOnlyBrowser(QTextBrowser):
    """Never loads images or files named in a document. A network share path would send Windows credentials."""

    def loadResource(self, _kind, _url):  # type: ignore[override]
        return None


class DiffViewerWidget(QFrame):
    """Side-by-side and unified diff viewer using QPlainTextEdit + synced scrollbars."""

    mode_changed = Signal(str)  # "side_by_side" | "unified"

    def __init__(
        self,
        *,
        theme_manager: ThemeManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._tokens: ThemeTokens = theme_manager.tokens if theme_manager else LIGHT_THEME
        self._mode: str = "side_by_side"
        self._computation: DiffComputation | None = None
        self._syncing_scroll: bool = False

        self.setProperty("jarvisPrimitive", "diffViewer")
        self.setAccessibleName("Diff viewer")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Toolbar
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)

        self.title_label = JarvisLabel("Diff", role="section", parent=self)
        bar.addWidget(self.title_label, 1)

        self.stats_badge = JarvisBadge("+0 -0", tone="neutral", parent=self)
        bar.addWidget(self.stats_badge)

        self.side_by_side_button = JarvisButton(
            "Side-by-Side",
            variant="secondary",
            accessible_name="Side-by-side diff view",
            parent=self,
        )
        self.side_by_side_button.setCheckable(True)
        self.side_by_side_button.setChecked(True)
        self.side_by_side_button.clicked.connect(lambda: self.set_mode("side_by_side"))
        bar.addWidget(self.side_by_side_button)

        self.unified_button = JarvisButton(
            "Unified",
            variant="secondary",
            accessible_name="Unified diff view",
            parent=self,
        )
        self.unified_button.setCheckable(True)
        self.unified_button.clicked.connect(lambda: self.set_mode("unified"))
        bar.addWidget(self.unified_button)

        self.copy_button = JarvisButton(
            "Copy Diff",
            variant="ghost",
            icon_name="copy",
            theme_manager=theme_manager,
            accessible_name="Copy unified diff",
            parent=self,
        )
        self.copy_button.clicked.connect(self.copy_diff)
        bar.addWidget(self.copy_button)

        root.addLayout(bar)

        # Stack: index 0 = side-by-side, index 1 = unified
        self.stack = QStackedWidget(self)

        # Side-by-side page
        sbs_page = QWidget(self.stack)
        sbs_layout = QVBoxLayout(sbs_page)
        sbs_layout.setContentsMargins(0, 0, 0, 0)
        sbs_layout.setSpacing(4)

        headers_row = QHBoxLayout()
        headers_row.setContentsMargins(0, 0, 0, 0)
        headers_row.setSpacing(8)
        self.left_header = JarvisLabel("Before", role="caption", parent=sbs_page)
        self.right_header = JarvisLabel("After", role="caption", parent=sbs_page)
        headers_row.addWidget(self.left_header, 1)
        headers_row.addWidget(self.right_header, 1)
        sbs_layout.addLayout(headers_row)

        self.sbs_splitter = JarvisSplitter(Qt.Orientation.Horizontal, parent=sbs_page)
        self.left_edit = self._make_code_pane("Original content", sbs_page)
        self.right_edit = self._make_code_pane("Modified content", sbs_page)
        self.sbs_splitter.addWidget(self.left_edit)
        self.sbs_splitter.addWidget(self.right_edit)
        self.sbs_splitter.setStretchFactor(0, 1)
        self.sbs_splitter.setStretchFactor(1, 1)
        sbs_layout.addWidget(self.sbs_splitter, 1)

        # Sync vertical and horizontal scrollbars
        self.left_edit.verticalScrollBar().valueChanged.connect(
            lambda v: self._sync_scrollbar(self.right_edit.verticalScrollBar(), v)
        )
        self.right_edit.verticalScrollBar().valueChanged.connect(
            lambda v: self._sync_scrollbar(self.left_edit.verticalScrollBar(), v)
        )
        self.left_edit.horizontalScrollBar().valueChanged.connect(
            lambda v: self._sync_scrollbar(self.right_edit.horizontalScrollBar(), v)
        )
        self.right_edit.horizontalScrollBar().valueChanged.connect(
            lambda v: self._sync_scrollbar(self.left_edit.horizontalScrollBar(), v)
        )

        # Unified page
        self.unified_edit = self._make_code_pane("Unified diff output", self.stack)
        self._unified_highlighter = CodeSyntaxHighlighter(
            self.unified_edit.document(),
            language="diff",
            tokens=self._tokens,
        )

        self.stack.addWidget(sbs_page)
        self.stack.addWidget(self.unified_edit)
        root.addWidget(self.stack, 1)

        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(self._tokens)

    def _make_code_pane(self, accessible_name: str, parent: QWidget) -> QPlainTextEdit:
        edit = QPlainTextEdit(parent)
        edit.setReadOnly(True)
        edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        edit.setProperty("jarvisPrimitive", "textEdit")
        edit.setProperty("textRole", "mono")
        edit.setFont(make_font("mono", self._tokens.typography))
        edit.setAccessibleName(accessible_name)
        return edit

    def _sync_scrollbar(self, target_bar: Any, value: int) -> None:
        if self._syncing_scroll:
            return
        self._syncing_scroll = True
        try:
            if target_bar.value() != value:
                target_bar.setValue(value)
        finally:
            self._syncing_scroll = False

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def unified_text(self) -> str:
        return self._computation.unified_text if self._computation is not None else ""

    def set_mode(self, mode: str) -> None:
        target = "unified" if mode == "unified" else "side_by_side"
        self._mode = target
        self.side_by_side_button.setChecked(target == "side_by_side")
        self.unified_button.setChecked(target == "unified")
        self.stack.setCurrentIndex(0 if target == "side_by_side" else 1)
        self.mode_changed.emit(target)

    def set_texts(
        self,
        before: str,
        after: str,
        *,
        title: str = "Diff Comparison",
        left_label: str = "Before",
        right_label: str = "After",
    ) -> DiffComputation:
        self.title_label.setText(title)
        self.left_header.setText(left_label)
        self.right_header.setText(right_label)
        comp = compute_diff(before, after, from_label=left_label, to_label=right_label)
        self._render_computation(comp)
        return comp

    def set_unified_diff(
        self,
        unified_text: str,
        *,
        title: str = "Proposed File Changes",
        left_label: str = "Original",
        right_label: str = "Proposed",
    ) -> DiffComputation:
        self.title_label.setText(title)
        self.left_header.setText(left_label)
        self.right_header.setText(right_label)
        comp = parse_unified_diff_to_side_by_side(unified_text)
        self._render_computation(comp)
        return comp

    def set_proposed_changes(
        self,
        changes: Sequence[ProposedFileChange],
        *,
        title: str = "Proposed File Changes",
    ) -> DiffComputation:
        combined = "\n\n".join(ch.diff_text for ch in changes if ch.diff_text)
        return self.set_unified_diff(combined, title=title)

    def _render_computation(self, comp: DiffComputation) -> None:
        self._computation = comp
        self.stats_badge.setText(f"+{comp.added_lines} -{comp.removed_lines}")
        tone = "info" if (comp.added_lines or comp.removed_lines) else "neutral"
        self.stats_badge.set_tone(tone)

        left_lines: list[str] = []
        right_lines: list[str] = []
        for row in comp.rows:
            lno = f"{row.left_line_no:>4} | " if row.left_line_no is not None else "     | "
            rno = f"{row.right_line_no:>4} | " if row.right_line_no is not None else "     | "
            left_lines.append(f"{lno}{row.left_text}")
            right_lines.append(f"{rno}{row.right_text}")

        self.left_edit.setPlainText("\n".join(left_lines))
        self.right_edit.setPlainText("\n".join(right_lines))
        self.unified_edit.setPlainText(comp.unified_text)
        self._apply_line_highlights()

    def _apply_line_highlights(self) -> None:
        if self._computation is None:
            self.left_edit.setExtraSelections([])
            self.right_edit.setExtraSelections([])
            return
        c = self._tokens.colors
        tag_colors: dict[DiffLineTag, tuple[str, str | None]] = {
            "delete": (c.danger_bg, c.danger_fg),
            "insert": (c.success_bg, c.success_fg),
            "hunk": (c.info_bg, c.info_fg),
            "header": (c.bg_subtle, c.text_secondary),
            "empty": (c.bg_subtle, None),
        }

        def build_selections(edit: QPlainTextEdit, is_left: bool) -> list[QTextEdit.ExtraSelection]:
            selections: list[QTextEdit.ExtraSelection] = []
            doc = edit.document()
            for idx, row in enumerate(self._computation.rows):  # type: ignore[union-attr]
                tag = row.left_tag if is_left else row.right_tag
                if tag not in tag_colors:
                    continue
                block = doc.findBlockByNumber(idx)
                if not block.isValid():
                    continue
                bg_hex, fg_hex = tag_colors[tag]
                sel = QTextEdit.ExtraSelection()
                sel.format.setBackground(QColor(bg_hex))
                if fg_hex:
                    sel.format.setForeground(QColor(fg_hex))
                sel.format.setProperty(QTextCharFormat.Property.FullWidthSelection, True)
                cursor = QTextCursor(block)
                cursor.clearSelection()
                sel.cursor = cursor
                selections.append(sel)
            return selections

        self.left_edit.setExtraSelections(build_selections(self.left_edit, True))
        self.right_edit.setExtraSelections(build_selections(self.right_edit, False))

    def copy_diff(self) -> str:
        text = self.unified_text
        cb = QApplication.clipboard()
        if cb is not None and text:
            cb.setText(text)
        return text

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        mono = make_font("mono", tokens.typography)
        self.left_edit.setFont(mono)
        self.right_edit.setFont(mono)
        self.unified_edit.setFont(mono)
        self._unified_highlighter.set_tokens(tokens)
        self._apply_line_highlights()


# ---------------------------------------------------------------------------
# Image Viewer Widget (Zoom / Fit / Actual Size)
# ---------------------------------------------------------------------------

class ImageViewerWidget(QFrame):
    """DPI-aware image viewer with Zoom In, Zoom Out, Fit to View, and 100% controls."""

    def __init__(self, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap = QPixmap()
        self._zoom: float = 1.0
        self._fit_mode: bool = True

        self.setProperty("jarvisPrimitive", "imageViewer")
        self.setAccessibleName("Image artifact viewer")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)

        self.dimensions_label = JarvisLabel("No image loaded", role="caption", parent=self)
        bar.addWidget(self.dimensions_label, 1)

        self.zoom_badge = JarvisBadge("Fit", tone="neutral", parent=self)
        bar.addWidget(self.zoom_badge)

        self.zoom_out_btn = JarvisButton("-", variant="secondary", accessible_name="Zoom out", parent=self)
        self.zoom_out_btn.clicked.connect(self.zoom_out)
        bar.addWidget(self.zoom_out_btn)

        self.zoom_in_btn = JarvisButton("+", variant="secondary", accessible_name="Zoom in", parent=self)
        self.zoom_in_btn.clicked.connect(self.zoom_in)
        bar.addWidget(self.zoom_in_btn)

        self.fit_btn = JarvisButton("Fit", variant="secondary", accessible_name="Fit image to view", parent=self)
        self.fit_btn.clicked.connect(self.zoom_fit)
        bar.addWidget(self.fit_btn)

        self.actual_btn = JarvisButton("100%", variant="secondary", accessible_name="Actual size", parent=self)
        self.actual_btn.clicked.connect(self.zoom_actual)
        bar.addWidget(self.actual_btn)

        root.addLayout(bar)

        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label = QLabel(self.scroll)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setAccessibleName("Image preview canvas")
        self.scroll.setWidget(self.image_label)
        root.addWidget(self.scroll, 1)

    @property
    def zoom_factor(self) -> float:
        return self._zoom

    @property
    def is_fit_mode(self) -> bool:
        return self._fit_mode

    def load_image(self, *, image_bytes: bytes = b"", path: str = "") -> bool:
        pix = QPixmap()
        if image_bytes:
            img = QImage.fromData(image_bytes)
            if not img.isNull():
                pix = QPixmap.fromImage(img)
        if pix.isNull() and path and Path(path).is_file():
            pix = QPixmap(path)
        self._pixmap = pix
        if pix.isNull():
            self.image_label.clear()
            self.image_label.setText("Image preview unavailable.")
            self.dimensions_label.setText("No image data")
            self.zoom_badge.setText("--")
            return False
        self.dimensions_label.setText(f"{pix.width()} × {pix.height()} px")
        self._fit_mode = True
        self._render()
        return True

    def zoom_in(self) -> None:
        self._fit_mode = False
        self._zoom = min(4.0, round(self._zoom * 1.25, 2))
        self._render()

    def zoom_out(self) -> None:
        self._fit_mode = False
        self._zoom = max(0.1, round(self._zoom / 1.25, 2))
        self._render()

    def zoom_fit(self) -> None:
        self._fit_mode = True
        self._render()

    def zoom_actual(self) -> None:
        self._fit_mode = False
        self._zoom = 1.0
        self._render()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._fit_mode and not self._pixmap.isNull():
            self._render()

    def _render(self) -> None:
        if self._pixmap.isNull():
            return
        if self._fit_mode:
            vp = self.scroll.viewport().size()
            max_w = max(64, vp.width() - 16)
            max_h = max(64, vp.height() - 16)
            scaled = self._pixmap.scaled(
                max_w,
                max_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._zoom = scaled.width() / max(1, self._pixmap.width())
            self.zoom_badge.setText(f"Fit ({int(round(self._zoom * 100))}%)")
        else:
            target_w = max(1, int(round(self._pixmap.width() * self._zoom)))
            target_h = max(1, int(round(self._pixmap.height() * self._zoom)))
            scaled = self._pixmap.scaled(
                target_w,
                target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.zoom_badge.setText(f"{int(round(self._zoom * 100))}%")
        self.image_label.setPixmap(scaled)
        self.image_label.resize(scaled.size())


# ---------------------------------------------------------------------------
# Overwrite Confirmation Dialog (Cancel / Rename / Replace)
# ---------------------------------------------------------------------------

class OverwriteConfirmDialog(QDialog):
    """Explicit user confirmation before overwriting an existing file on disk."""

    def __init__(
        self,
        existing_path: Path,
        suggested_path: Path,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._existing_path = existing_path
        self._suggested_path = suggested_path
        self._response = OverwriteResponse(decision="cancel", target_path=None)

        self.setWindowTitle("File Already Exists")
        self.setModal(True)
        self.setAccessibleName("Overwrite protection confirmation")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        heading = JarvisLabel("Overwrite existing file?", role="section", parent=self)
        layout.addWidget(heading)

        detail = JarvisLabel(
            f'"{existing_path.name}" already exists in {existing_path.parent}. '
            "Choose Rename to save to a new file, Replace to overwrite atomically "
            "(preserving prior revision history), or Cancel.",
            role="body",
            parent=self,
        )
        detail.setWordWrap(True)
        layout.addWidget(detail)

        rename_label = JarvisLabel("New filename (for Rename):", role="caption", parent=self)
        layout.addWidget(rename_label)

        self.rename_input = JarvisLineEdit(
            placeholder=suggested_path.name,
            accessible_name="New export filename",
            parent=self,
        )
        self.rename_input.setText(suggested_path.name)
        layout.addWidget(self.rename_input)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        self.cancel_button = JarvisButton("Cancel", variant="ghost", parent=self)
        self.cancel_button.clicked.connect(self._choose_cancel)
        btn_row.addWidget(self.cancel_button)

        self.rename_button = JarvisButton("Rename", variant="primary", parent=self)
        self.rename_button.clicked.connect(self._choose_rename)
        btn_row.addWidget(self.rename_button)

        self.replace_button = JarvisButton("Replace", variant="danger", parent=self)
        self.replace_button.clicked.connect(self._choose_replace)
        btn_row.addWidget(self.replace_button)

        layout.addLayout(btn_row)

    @property
    def response(self) -> OverwriteResponse:
        return self._response

    def _choose_cancel(self) -> None:
        self._response = OverwriteResponse(decision="cancel", target_path=None)
        self.reject()

    def _choose_rename(self) -> None:
        raw_name = self.rename_input.text().strip() or self._suggested_path.name
        safe_name = Path(raw_name).name
        target = self._existing_path.parent / safe_name
        if target == self._existing_path:
            target = self._suggested_path
        self._response = OverwriteResponse(decision="rename", target_path=target)
        self.accept()

    def _choose_replace(self) -> None:
        self._response = OverwriteResponse(decision="replace", target_path=self._existing_path)
        self.accept()


# ---------------------------------------------------------------------------
# Integrated Artifact Workbench Panel
# ---------------------------------------------------------------------------

class ArtifactWorkbench(QFrame):
    """Integrated Artifact Workbench panel for the PySide6 secondary workspace drawer."""

    artifact_selected = Signal(object)  # emits ArtifactRecord | None
    artifact_exported = Signal(object)  # emits ExportResult
    artifact_copied = Signal(str)  # emits artifact_id

    def __init__(
        self,
        *,
        state_provider: Callable[[], State | None],
        draft_root_provider: Callable[[], Path | None] | None = None,
        specs_root_provider: Callable[[], Path | None] | None = None,
        theme_manager: ThemeManager | None = None,
        overwrite_handler: Callable[[Path, Path], OverwriteResponse] | None = None,
        export_path_provider: Callable[[ArtifactRecord, str], Path | None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme_manager = theme_manager
        self._tokens: ThemeTokens = theme_manager.tokens if theme_manager else LIGHT_THEME
        self._overwrite_handler = overwrite_handler
        self._export_path_provider = export_path_provider
        self._store = ArtifactStore(
            state_provider,
            draft_root_provider=draft_root_provider,
            specs_root_provider=specs_root_provider,
        )
        self._current_record: ArtifactRecord | None = None
        self._markdown_raw_mode: bool = False
        self._comparing_revisions: bool = False

        self.setProperty("jarvisPrimitive", "artifactWorkbench")
        self.setAccessibleName("Artifact Workbench")
        self.setAccessibleDescription(
            "Inspect, compare revisions, copy, and export Markdown, code, tables, images, reports, and file diffs."
        )

        self._build_ui()
        if self._theme_manager is not None:
            self._theme_manager.theme_changed.connect(self.apply_tokens)
        self.apply_tokens(self._tokens)
        self.refresh()
        repolish(self)

    @property
    def store(self) -> ArtifactStore:
        return self._store

    @property
    def current_record(self) -> ArtifactRecord | None:
        return self._current_record

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Status banner (hidden unless feedback needed)
        self.status_banner = JarvisBanner("", tone="info", parent=self)
        self.status_banner.setVisible(False)
        root.addWidget(self.status_banner)

        # Main vertical splitter: top = artifact list (reopen previous), bottom = viewer
        self.main_splitter = JarvisSplitter(Qt.Orientation.Vertical, parent=self)

        # --- Top: Artifact Library / Reopen Previous ---
        library_box = QWidget(self.main_splitter)
        lib_layout = QVBoxLayout(library_box)
        lib_layout.setContentsMargins(0, 0, 0, 0)
        lib_layout.setSpacing(6)

        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        filter_row.setSpacing(6)

        self.search_input = JarvisSearchInput(
            placeholder="Filter artifacts...",
            accessible_name="Filter artifacts",
            parent=library_box,
        )
        self.search_input.textChanged.connect(self._on_filter_changed)
        filter_row.addWidget(self.search_input, 1)

        self.kind_filter = QComboBox(library_box)
        self.kind_filter.setAccessibleName("Artifact kind filter")
        for key, label in (
            ("all", "All kinds"),
            ("markdown", "Markdown"),
            ("code", "Code"),
            ("table", "Tables"),
            ("image", "Images"),
            ("report", "Reports"),
            ("diff", "Diffs"),
            ("text", "Plain text"),
        ):
            self.kind_filter.addItem(label, key)
        self.kind_filter.currentIndexChanged.connect(self._on_filter_changed)
        filter_row.addWidget(self.kind_filter)

        self.refresh_button = JarvisButton(
            "Refresh",
            variant="ghost",
            icon_name="refresh",
            theme_manager=self._theme_manager,
            accessible_name="Refresh artifact list",
            parent=library_box,
        )
        self.refresh_button.clicked.connect(self.refresh)
        filter_row.addWidget(self.refresh_button)

        lib_layout.addLayout(filter_row)

        self.artifact_model = ArtifactListModel(self)
        self.artifact_list = QListView(library_box)
        self.artifact_list.setModel(self.artifact_model)
        self.artifact_list.setUniformItemSizes(True)
        self.artifact_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.artifact_list.setAccessibleName("Saved and session artifacts")
        self.artifact_list.setMaximumHeight(140)
        self.artifact_list.clicked.connect(self._on_list_clicked)
        self.artifact_list.activated.connect(self._on_list_clicked)
        lib_layout.addWidget(self.artifact_list, 1)

        self.main_splitter.addWidget(library_box)

        # --- Bottom: Inspector + Multi-Format Viewer ---
        inspector_box = QWidget(self.main_splitter)
        insp_layout = QVBoxLayout(inspector_box)
        insp_layout.setContentsMargins(0, 0, 0, 0)
        insp_layout.setSpacing(6)

        # Header + Provenance metadata
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)
        self.artifact_title = JarvisLabel("Select an artifact", role="section", parent=inspector_box)
        header_row.addWidget(self.artifact_title, 1)
        self.kind_badge = JarvisBadge("ready", tone="neutral", parent=inspector_box)
        header_row.addWidget(self.kind_badge)
        insp_layout.addLayout(header_row)

        self.provenance_label = JarvisLabel(
            "Provenance: —",
            role="caption",
            accessible_name="Artifact provenance metadata",
            parent=inspector_box,
        )
        self.provenance_label.setWordWrap(True)
        insp_layout.addWidget(self.provenance_label)

        # Action Toolbar: Copy, Export Format + Export, Raw/Rendered, Compare Revisions
        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(6)

        self.copy_button = JarvisButton(
            "Copy",
            variant="secondary",
            icon_name="copy",
            theme_manager=self._theme_manager,
            accessible_name="Copy artifact content",
            parent=inspector_box,
        )
        self.copy_button.clicked.connect(self.copy_current)
        action_row.addWidget(self.copy_button)

        self.export_format_combo = QComboBox(inspector_box)
        self.export_format_combo.setAccessibleName("Export format")
        action_row.addWidget(self.export_format_combo)

        self.export_button = JarvisButton(
            "Export...",
            variant="primary",
            accessible_name="Export artifact to disk",
            parent=inspector_box,
        )
        self.export_button.clicked.connect(self.export_current_interactive)
        action_row.addWidget(self.export_button)

        self.raw_toggle_button = JarvisButton(
            "Raw",
            variant="ghost",
            accessible_name="Toggle raw markdown source",
            parent=inspector_box,
        )
        self.raw_toggle_button.setCheckable(True)
        self.raw_toggle_button.setVisible(False)
        self.raw_toggle_button.toggled.connect(self._on_raw_toggled)
        action_row.addWidget(self.raw_toggle_button)

        self.compare_button = JarvisButton(
            "Compare Revisions",
            variant="secondary",
            accessible_name="Compare artifact revisions",
            parent=inspector_box,
        )
        self.compare_button.setCheckable(True)
        self.compare_button.setEnabled(False)
        self.compare_button.toggled.connect(self._on_compare_toggled)
        action_row.addWidget(self.compare_button)

        action_row.addStretch(1)
        insp_layout.addLayout(action_row)

        # Revision selector bar (shown only when Compare Revisions is active)
        self.revision_bar = QWidget(inspector_box)
        rev_layout = QHBoxLayout(self.revision_bar)
        rev_layout.setContentsMargins(0, 0, 0, 0)
        rev_layout.setSpacing(6)
        rev_layout.addWidget(JarvisLabel("Base:", role="caption", parent=self.revision_bar))
        self.rev_base_combo = QComboBox(self.revision_bar)
        self.rev_base_combo.setAccessibleName("Base revision")
        self.rev_base_combo.currentIndexChanged.connect(self._refresh_revision_diff)
        rev_layout.addWidget(self.rev_base_combo, 1)
        rev_layout.addWidget(JarvisLabel("Target:", role="caption", parent=self.revision_bar))
        self.rev_target_combo = QComboBox(self.revision_bar)
        self.rev_target_combo.setAccessibleName("Target revision")
        self.rev_target_combo.currentIndexChanged.connect(self._refresh_revision_diff)
        rev_layout.addWidget(self.rev_target_combo, 1)
        self.revision_bar.setVisible(False)
        insp_layout.addWidget(self.revision_bar)

        # Viewer Stack:
        # 0: Empty state
        # 1: Markdown / Report rendered (QTextBrowser)
        # 2: Code / Plain text / Raw Markdown (QPlainTextEdit + CodeSyntaxHighlighter)
        # 3: Structured Table (QTableView + StructuredTableModel)
        # 4: Image (ImageViewerWidget)
        # 5: Diff (DiffViewerWidget)
        self.viewer_stack = QStackedWidget(inspector_box)

        self.empty_view = JarvisEmptyState(
            "No artifact selected",
            "Open an artifact from the conversation, Task Workbench, or the list above to inspect, compare, or export it.",
            icon_name="artifacts",
            theme_manager=self._theme_manager,
            parent=self.viewer_stack,
        )

        self.markdown_view = _TextOnlyBrowser(self.viewer_stack)
        self.markdown_view.setOpenExternalLinks(False)
        self.markdown_view.setProperty("jarvisPrimitive", "textEdit")
        self.markdown_view.setAccessibleName("Rendered Markdown and report view")

        self.code_view = QPlainTextEdit(self.viewer_stack)
        self.code_view.setReadOnly(True)
        self.code_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.code_view.setProperty("jarvisPrimitive", "textEdit")
        self.code_view.setProperty("textRole", "mono")
        self.code_view.setAccessibleName("Code and plain text artifact view")
        self._code_highlighter = CodeSyntaxHighlighter(
            self.code_view.document(),
            language="python",
            tokens=self._tokens,
        )

        self.table_model = StructuredTableModel(self)
        self.table_view = QTableView(self.viewer_stack)
        self.table_view.setModel(self.table_model)
        self.table_view.setSortingEnabled(True)
        self.table_view.setAlternatingRowColors(True)
        self.table_view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_view.horizontalHeader().setStretchLastSection(True)
        self.table_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table_view.setAccessibleName("Structured table artifact view")

        self.image_view = ImageViewerWidget(parent=self.viewer_stack)
        self.diff_view = DiffViewerWidget(theme_manager=self._theme_manager, parent=self.viewer_stack)

        self.viewer_stack.addWidget(self.empty_view)     # 0
        self.viewer_stack.addWidget(self.markdown_view)  # 1
        self.viewer_stack.addWidget(self.code_view)      # 2
        self.viewer_stack.addWidget(self.table_view)     # 3
        self.viewer_stack.addWidget(self.image_view)     # 4
        self.viewer_stack.addWidget(self.diff_view)      # 5

        insp_layout.addWidget(self.viewer_stack, 1)
        self.main_splitter.addWidget(inspector_box)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)

        root.addWidget(self.main_splitter, 1)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        records = self._store.list_artifacts()
        self.artifact_model.set_records(records)
        if self._current_record is not None:
            row = self.artifact_model.row_for_id(self._current_record.artifact_id)
            if row >= 0:
                self.artifact_list.setCurrentIndex(self.artifact_model.index(row, 0))

    def reset_for_project_switch(self) -> None:
        self._store.clear_session_cache()
        self._current_record = None
        self.status_banner.setVisible(False)
        self.viewer_stack.setCurrentIndex(0)
        self.artifact_title.setText("Select an artifact")
        self.provenance_label.setText("Provenance: —")
        self.refresh()

    def open_artifact_card(
        self,
        card: ArtifactCard,
        *,
        turn_id: str = "",
        tool_source: str = "conversation",
        task_id: int | None = None,
        project: str = "",
    ) -> ArtifactRecord:
        record = ArtifactRecord.from_card(
            card,
            turn_id=turn_id,
            tool_source=tool_source,
            task_id=task_id,
            project=project,
        )
        stored = self._store.record_artifact(record)
        self.refresh()
        self.display_record(stored)
        return stored

    def open_record(self, record: ArtifactRecord) -> ArtifactRecord:
        stored = self._store.record_artifact(record)
        self.refresh()
        self.display_record(stored)
        return stored

    def open_image(
        self,
        attachment: ImageAttachment,
        *,
        turn_id: str = "",
        tool_source: str = "screen_review",
        task_id: int | None = None,
        project: str = "",
    ) -> ArtifactRecord:
        record = ArtifactRecord.from_image(
            attachment,
            turn_id=turn_id,
            tool_source=tool_source,
            task_id=task_id,
            project=project,
        )
        stored = self._store.record_artifact(record)
        self.refresh()
        self.display_record(stored)
        return stored

    def open_diff(
        self,
        payload: Sequence[ProposedFileChange] | str,
        *,
        title: str = "Proposed File Changes",
        before: str = "",
        after: str = "",
        turn_id: str = "",
        tool_source: str = "workspace",
        task_id: int | None = None,
        project: str = "",
    ) -> ArtifactRecord:
        if isinstance(payload, str):
            diff_text = payload
            summary = "Unified diff"
        else:
            changes = list(payload)
            diff_text = "\n\n".join(ch.diff_text for ch in changes if ch.diff_text)
            total_add = sum(ch.added_lines for ch in changes)
            total_del = sum(ch.removed_lines for ch in changes)
            summary = f"{len(changes)} file(s) · +{total_add} -{total_del}"

        record = ArtifactRecord(
            artifact_id=f"diff:{title}:{len(diff_text)}",
            title=title,
            kind="diff",
            summary=summary,
            content=diff_text,
            language="diff",
            diff_before=before,
            diff_after=after,
            diff_text=diff_text,
            provenance=ArtifactProvenance(
                turn_id=turn_id,
                tool_source=tool_source,
                timestamp=utc_now_iso(),
                task_id=task_id,
                project=project,
            ),
        )
        stored = self._store.record_artifact(record)
        self.refresh()
        self.display_record(stored)
        return stored

    def reopen_artifact(self, artifact_id: str) -> ArtifactRecord | None:
        rec = self._store.get_artifact(artifact_id)
        if rec is None:
            return None
        self.display_record(rec)
        return rec

    def display_record(self, record: ArtifactRecord) -> None:
        self._current_record = record
        self._comparing_revisions = False
        self.compare_button.blockSignals(True)
        self.compare_button.setChecked(False)
        self.compare_button.blockSignals(False)
        self.revision_bar.setVisible(False)

        self.artifact_title.setText(record.title)
        self.kind_badge.setText(record.kind)
        self.kind_badge.set_tone("info" if record.kind in ("diff", "report") else "neutral")
        self.provenance_label.setText(self._format_provenance(record))

        # Populate export formats
        self.export_format_combo.clear()
        for fmt_key, fmt_label in supported_export_formats(record):
            self.export_format_combo.addItem(fmt_label, fmt_key)

        # Revision comparison availability
        has_multi_rev = len(record.revisions) >= 2 and record.kind != "image"
        self.compare_button.setEnabled(has_multi_rev)
        if has_multi_rev:
            self._populate_revision_combos(record.revisions)

        # Raw toggle for markdown / report
        is_md = record.kind in ("markdown", "report")
        self.raw_toggle_button.setVisible(is_md)
        if not is_md:
            self._markdown_raw_mode = False
            self.raw_toggle_button.setChecked(False)

        # Select matching row in list
        row = self.artifact_model.row_for_id(record.artifact_id)
        if row >= 0:
            self.artifact_list.setCurrentIndex(self.artifact_model.index(row, 0))

        self._render_current_viewer()
        self.artifact_selected.emit(record)

    def _format_provenance(self, record: ArtifactRecord) -> str:
        prov = record.provenance
        parts: list[str] = []
        parts.append(f"Turn: {prov.turn_id or '—'}")
        parts.append(f"Source: {prov.tool_source or 'workspace'}")
        parts.append(f"Time: {prov.timestamp or '—'}")
        if prov.task_id is not None:
            parts.append(f"Task #{prov.task_id}")
        if len(record.revisions) > 0:
            parts.append(f"Revisions: {len(record.revisions)}")
        if record.path:
            parts.append(f"Path: {record.path}")
        return " · ".join(parts)

    def _populate_revision_combos(self, revisions: Sequence[ArtifactRevision]) -> None:
        self.rev_base_combo.blockSignals(True)
        self.rev_target_combo.blockSignals(True)
        self.rev_base_combo.clear()
        self.rev_target_combo.clear()
        for rev in revisions:
            label = f"v{rev.revision_number} · {rev.timestamp or rev.revision_id}"
            if rev.turn_id:
                label += f" ({rev.turn_id})"
            self.rev_base_combo.addItem(label, rev.revision_id)
            self.rev_target_combo.addItem(label, rev.revision_id)
        if len(revisions) >= 2:
            self.rev_base_combo.setCurrentIndex(len(revisions) - 2)
            self.rev_target_combo.setCurrentIndex(len(revisions) - 1)
        self.rev_base_combo.blockSignals(False)
        self.rev_target_combo.blockSignals(False)

    def _render_current_viewer(self) -> None:
        record = self._current_record
        if record is None:
            self.viewer_stack.setCurrentIndex(0)
            return

        if self._comparing_revisions and len(record.revisions) >= 2:
            self._refresh_revision_diff()
            self.viewer_stack.setCurrentIndex(5)
            return

        if record.kind == "image":
            self.image_view.load_image(image_bytes=record.resolved_image_bytes(), path=record.path)
            self.viewer_stack.setCurrentIndex(4)
            return

        if record.kind == "diff":
            if record.diff_before or record.diff_after:
                self.diff_view.set_texts(
                    record.diff_before,
                    record.diff_after,
                    title=record.title,
                )
            else:
                self.diff_view.set_unified_diff(record.resolved_content(), title=record.title)
            self.viewer_stack.setCurrentIndex(5)
            return

        content = record.resolved_content()

        if record.kind == "table":
            self.table_model.load_from_text(content, record.language)
            self.viewer_stack.setCurrentIndex(3)
            return

        if record.kind in ("markdown", "report") and not self._markdown_raw_mode:
            self.markdown_view.setMarkdown(content or record.summary or "Empty document.")
            self.viewer_stack.setCurrentIndex(1)
            return

        # Code, plain text, or raw markdown
        self._code_highlighter.set_language(record.language if record.kind == "code" else "")
        self.code_view.setPlainText(content or record.summary or "")
        self.viewer_stack.setCurrentIndex(2)

    # ------------------------------------------------------------------
    # Actions: Copy, Export with Overwrite Protection, Revision Compare
    # ------------------------------------------------------------------

    def copy_current(self) -> bool:
        record = self._current_record
        if record is None:
            return False
        cb = QApplication.clipboard()
        if cb is None:
            return False
        if record.kind == "image":
            pix = QPixmap()
            raw = record.resolved_image_bytes()
            if raw:
                pix.loadFromData(raw)
            elif record.path:
                pix = QPixmap(record.path)
            if not pix.isNull():
                cb.setPixmap(pix)
                self._show_status("Copied image to clipboard.", tone="success")
                self.artifact_copied.emit(record.artifact_id)
                return True
            return False
        text = self.diff_view.unified_text if self._comparing_revisions else record.resolved_content()
        cb.setText(text)
        self._show_status(f"Copied {record.title} to clipboard.", tone="success")
        self.artifact_copied.emit(record.artifact_id)
        return True

    def export_current_to(
        self,
        target_path: Path,
        *,
        fmt: str | None = None,
        overwrite_handler: Callable[[Path, Path], OverwriteResponse] | None = None,
    ) -> ExportResult:
        """Export current artifact atomically to target_path with overwrite protection."""
        record = self._current_record
        if record is None:
            return ExportResult(status="error", message="No artifact selected.")
        chosen_fmt = fmt or str(self.export_format_combo.currentData() or "txt")
        handler = overwrite_handler or self._overwrite_handler or self._prompt_overwrite_dialog
        result = self._store.export_artifact(
            record,
            target_path,
            chosen_fmt,
            confirm_overwrite=handler,
        )
        if result.status in ("exported", "renamed", "replaced"):
            self._show_status(result.message, tone="success")
            # Refresh revisions in case a pre-overwrite snapshot was recorded
            updated = self._store.get_artifact(record.artifact_id)
            if updated is not None:
                self._current_record = updated
                self.provenance_label.setText(self._format_provenance(updated))
                if len(updated.revisions) >= 2 and updated.kind != "image":
                    self.compare_button.setEnabled(True)
                    self._populate_revision_combos(updated.revisions)
        elif result.status == "canceled":
            self._show_status(result.message, tone="info")
        else:
            self._show_status(result.message, tone="danger")
        self.artifact_exported.emit(result)
        return result

    def export_current_interactive(self) -> ExportResult:
        record = self._current_record
        if record is None:
            return ExportResult(status="error", message="No artifact selected.")
        chosen_fmt = str(self.export_format_combo.currentData() or "txt")
        if self._export_path_provider is not None:
            dest = self._export_path_provider(record, chosen_fmt)
        else:
            safe_stem = re.sub(r"[^\w.\-]+", "_", record.title).strip("_") or "artifact"
            default_name = f"{safe_stem}.{chosen_fmt}"
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "Export Artifact",
                default_name,
                f"*.{chosen_fmt};;All Files (*)",
                options=QFileDialog.Option.DontConfirmOverwrite,
            )
            dest = Path(selected) if selected else None
        if dest is None:
            return ExportResult(status="canceled", message="Export canceled.")
        return self.export_current_to(dest, fmt=chosen_fmt)

    def _prompt_overwrite_dialog(self, existing: Path, suggested: Path) -> OverwriteResponse:
        dlg = OverwriteConfirmDialog(existing, suggested, parent=self)
        dlg.exec()
        return dlg.response

    def _show_status(self, message: str, *, tone: str = "info") -> None:
        self.status_banner.set_message(message, "", tone=tone)
        self.status_banner.setVisible(bool(message))

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    @Slot()
    def _on_filter_changed(self) -> None:
        query = self.search_input.text()
        kind = str(self.kind_filter.currentData() or "all")
        self.artifact_model.set_filter(query=query, kind=kind)

    @Slot(QModelIndex)
    def _on_list_clicked(self, index: QModelIndex) -> None:
        rec = self.artifact_model.record_at(index.row())
        if rec is not None:
            self.display_record(rec)

    @Slot(bool)
    def _on_raw_toggled(self, checked: bool) -> None:
        self._markdown_raw_mode = checked
        self._render_current_viewer()

    @Slot(bool)
    def _on_compare_toggled(self, checked: bool) -> None:
        self._comparing_revisions = checked
        self.revision_bar.setVisible(checked)
        self._render_current_viewer()

    @Slot()
    def _refresh_revision_diff(self) -> None:
        record = self._current_record
        if record is None or len(record.revisions) < 2:
            return
        base_id = self.rev_base_combo.currentData()
        target_id = self.rev_target_combo.currentData()
        by_id = {rev.revision_id: rev for rev in record.revisions}
        base_rev = by_id.get(base_id) or record.revisions[-2]
        target_rev = by_id.get(target_id) or record.revisions[-1]
        self.diff_view.set_texts(
            base_rev.content,
            target_rev.content,
            title=f"{record.title} (v{base_rev.revision_number} → v{target_rev.revision_number})",
            left_label=f"v{base_rev.revision_number} · {base_rev.timestamp}",
            right_label=f"v{target_rev.revision_number} · {target_rev.timestamp}",
        )

    @Slot(object)
    def apply_tokens(self, tokens: ThemeTokens) -> None:
        self._tokens = tokens
        self.code_view.setFont(make_font("mono", tokens.typography))
        self._code_highlighter.set_tokens(tokens)
        self.diff_view.apply_tokens(tokens)
