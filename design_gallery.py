"""Standalone Product Design System gallery for Jarvis (PySide6 / Qt Widgets).

Inspects all core primitives, typography (prose + monospace), SVG icons, focus
rings, High-Contrast outlines, Reduced-Motion behavior, and 150% DPI scaling
without wiring any runtime services.

Examples:
    python design_gallery.py
    python design_gallery.py --theme dark
    python design_gallery.py --theme high_contrast --reduced-motion
    python design_gallery.py --scale 1.5
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Jarvis Product Design System Gallery")
    parser.add_argument(
        "--theme",
        choices=("system", "light", "dark", "high_contrast"),
        default="system",
        help="Initial theme mode.",
    )
    motion_group = parser.add_mutually_exclusive_group()
    motion_group.add_argument(
        "--reduced-motion",
        dest="reduced_motion",
        action="store_const",
        const=True,
        default=None,
        help="Force reduced motion on.",
    )
    motion_group.add_argument(
        "--no-reduced-motion",
        dest="reduced_motion",
        action="store_const",
        const=False,
        help="Force reduced motion off.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Simulate DPI scale factor via QT_SCALE_FACTOR (e.g., 1.5 for 150%% DPI).",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Render the gallery window to a PNG path and exit.",
    )
    parser.add_argument(
        "--offscreen",
        action="store_true",
        help="Use Qt offscreen platform plugin for headless rendering.",
    )
    return parser.parse_args(argv)


def _apply_pre_app_env(args: argparse.Namespace) -> None:
    if args.scale is not None:
        os.environ["QT_SCALE_FACTOR"] = f"{args.scale:g}"
    if args.offscreen:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def build_gallery_window(theme_manager):
    """Construct the standalone DesignGalleryWindow bound to theme_manager."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QFrame,
        QHBoxLayout,
        QMainWindow,
        QScrollArea,
        QVBoxLayout,
        QWidget,
    )

    from jarvis.ui import (
        CollapsibleDrawer,
        IconButton,
        JarvisBadge,
        JarvisBanner,
        JarvisButton,
        JarvisEmptyState,
        JarvisLabel,
        JarvisLineEdit,
        JarvisListWidget,
        JarvisSearchInput,
        JarvisSplitter,
        JarvisTextEdit,
        ThemeMode,
    )

    class DesignGalleryWindow(QMainWindow):
        def __init__(self) -> None:
            super().__init__()
            self.theme_manager = theme_manager
            self.setWindowTitle("Jarvis — Product Design System Gallery")
            self.resize(1040, 740)
            self.setMinimumSize(760, 520)

            root = QWidget(self)
            root.setProperty("surface", "canvas")
            self.setCentralWidget(root)

            root_layout = QVBoxLayout(root)
            root_layout.setContentsMargins(0, 0, 0, 0)
            root_layout.setSpacing(0)

            # Top control bar
            toolbar = QWidget(root)
            toolbar.setProperty("surface", "panel")
            tb_layout = QHBoxLayout(toolbar)
            tb_layout.setContentsMargins(16, 10, 16, 10)
            tb_layout.setSpacing(12)

            title = JarvisLabel("Design System", role="title", parent=toolbar)
            tb_layout.addWidget(title)

            self.theme_badge = JarvisBadge("", tone="accent", parent=toolbar)
            tb_layout.addWidget(self.theme_badge)

            self.dpi_badge = JarvisBadge("", tone="neutral", parent=toolbar)
            tb_layout.addWidget(self.dpi_badge)

            tb_layout.addStretch(1)

            theme_label = JarvisLabel("Theme", role="caption", parent=toolbar)
            tb_layout.addWidget(theme_label)

            self.theme_combo = QComboBox(toolbar)
            self.theme_combo.setAccessibleName("Theme mode")
            self.theme_combo.setAccessibleDescription(
                "Switch between System, Light, Dark, and High-Contrast themes"
            )
            self.theme_combo.addItem("System", ThemeMode.SYSTEM.value)
            self.theme_combo.addItem("Light", ThemeMode.LIGHT.value)
            self.theme_combo.addItem("Dark", ThemeMode.DARK.value)
            self.theme_combo.addItem("High-Contrast", ThemeMode.HIGH_CONTRAST.value)
            current_idx = self.theme_combo.findData(self.theme_manager.mode.value)
            if current_idx >= 0:
                self.theme_combo.setCurrentIndex(current_idx)
            self.theme_combo.currentIndexChanged.connect(self._on_theme_combo_changed)
            tb_layout.addWidget(self.theme_combo)

            self.reduced_motion_check = QCheckBox("Reduced motion", toolbar)
            self.reduced_motion_check.setAccessibleName("Reduced motion")
            self.reduced_motion_check.setAccessibleDescription(
                "Disable or instant-complete property animations"
            )
            self.reduced_motion_check.setChecked(self.theme_manager.reduced_motion)
            self.reduced_motion_check.toggled.connect(
                lambda checked: self.theme_manager.set_reduced_motion_override(checked)
            )
            tb_layout.addWidget(self.reduced_motion_check)

            self.dpi_150_button = JarvisButton(
                "150% DPI",
                variant="ghost",
                size="sm",
                icon_name="settings",
                theme_manager=self.theme_manager,
                accessible_name="Launch gallery at 150 percent DPI",
                accessible_description="Opens a new gallery window with QT_SCALE_FACTOR=1.5",
                parent=toolbar,
            )
            self.dpi_150_button.clicked.connect(self._launch_150_dpi)
            tb_layout.addWidget(self.dpi_150_button)

            root_layout.addWidget(toolbar)

            divider = QFrame(root)
            divider.setProperty("divider", "horizontal")
            root_layout.addWidget(divider)

            # Main split view: navigation list + scrollable primitive showcase
            self.splitter = JarvisSplitter(
                Qt.Orientation.Horizontal,
                accessible_name="Gallery layout splitter",
                parent=root,
            )
            root_layout.addWidget(self.splitter, 1)

            nav_pane = QWidget(self.splitter)
            nav_pane.setProperty("surface", "panel")
            nav_layout = QVBoxLayout(nav_pane)
            nav_layout.setContentsMargins(12, 14, 12, 14)
            nav_layout.setSpacing(10)

            self.nav_search = JarvisSearchInput(
                placeholder="Filter sections...",
                accessible_name="Filter gallery sections",
                theme_manager=self.theme_manager,
                parent=nav_pane,
            )
            nav_layout.addWidget(self.nav_search)

            self.nav_list = JarvisListWidget(
                accessible_name="Design system sections",
                theme_manager=self.theme_manager,
                parent=nav_pane,
            )
            nav_layout.addWidget(self.nav_list, 1)

            self.scroll_area = QScrollArea(self.splitter)
            self.scroll_area.setWidgetResizable(True)

            canvas = QWidget(self.scroll_area)
            canvas.setProperty("surface", "canvas")
            self.canvas_layout = QVBoxLayout(canvas)
            self.canvas_layout.setContentsMargins(28, 24, 28, 32)
            self.canvas_layout.setSpacing(24)
            self.scroll_area.setWidget(canvas)

            self._sections: dict[str, QWidget] = {}
            self._build_sections(canvas)

            self.splitter.setSizes([230, 810])

            self.nav_list.currentRowChanged.connect(self._scroll_to_selected_section)
            self.nav_search.textChanged.connect(self._filter_nav_items)

            self.theme_manager.theme_changed.connect(self._sync_status_badges)
            self.theme_manager.reduced_motion_changed.connect(self._sync_motion_checkbox)
            self._sync_status_badges()

        def _add_section(self, parent: QWidget, key: str, title: str, icon_name: str) -> QVBoxLayout:
            container = QWidget(parent)
            container.setProperty("surface", "canvas")
            layout = QVBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(12)

            heading = JarvisLabel(title, role="section", parent=container)
            layout.addWidget(heading)

            self.canvas_layout.addWidget(container)
            self._sections[key] = container
            self.nav_list.add_entry(title, icon_name=icon_name, data=key)
            return layout

        def _build_sections(self, parent: QWidget) -> None:
            # 1. Typography (Prose + Monospace)
            typo = self._add_section(parent, "typography", "Typography", "code")
            typo.addWidget(
                JarvisLabel(
                    "Display heading — Quiet productivity",
                    role="display",
                    word_wrap=True,
                    parent=parent,
                )
            )
            typo.addWidget(
                JarvisLabel(
                    "Title heading — Section overview",
                    role="title",
                    word_wrap=True,
                    parent=parent,
                )
            )
            typo.addWidget(
                JarvisLabel(
                    "Long-form prose is set at a comfortable point size with generous line height "
                    "so dense technical explanations stay readable at 100%, 125%, and 150% DPI.",
                    role="prose",
                    word_wrap=True,
                    parent=parent,
                )
            )
            typo.addWidget(
                JarvisLabel(
                    "Caption metadata — Fusion style · Zero inline QSS · DPI-independent SVG icons",
                    role="caption",
                    word_wrap=True,
                    parent=parent,
                )
            )

            self.prose_editor = JarvisTextEdit(
                role="prose",
                read_only=False,
                accessible_name="Prose specimen",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.prose_editor.setPlainText(
                "Jarvis keeps surfaces calm and typography crisp. Focus rings remain clearly "
                "visible when navigating with Tab, and High-Contrast mode adds 2px outlines "
                "around every interactive boundary."
            )
            self.prose_editor.setFixedHeight(84)
            typo.addWidget(self.prose_editor)

            self.code_editor = JarvisTextEdit(
                role="mono",
                read_only=True,
                accessible_name="Monospace code specimen",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.code_editor.setPlainText(
                "def resolve_theme(mode: ThemeMode, prefs: SystemPreferences) -> ResolvedTheme:\n"
                "    if mode == ThemeMode.SYSTEM and prefs.high_contrast:\n"
                "        return ResolvedTheme.HIGH_CONTRAST\n"
                "    return prefs.color_scheme"
            )
            self.code_editor.setFixedHeight(96)
            typo.addWidget(self.code_editor)

            # 2. Buttons
            buttons = self._add_section(parent, "buttons", "Buttons & Icons", "sparkle")
            btn_row = QHBoxLayout()
            btn_row.setSpacing(10)
            self.primary_btn = JarvisButton(
                "Primary Action",
                variant="primary",
                icon_name="send",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.secondary_btn = JarvisButton(
                "Secondary",
                variant="secondary",
                icon_name="filter",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.ghost_btn = JarvisButton(
                "Ghost",
                variant="ghost",
                icon_name="plus",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.danger_btn = JarvisButton(
                "Delete",
                variant="danger",
                icon_name="close",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.disabled_btn = JarvisButton(
                "Disabled",
                variant="secondary",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.disabled_btn.setEnabled(False)
            self.icon_btn = IconButton(
                "sidebar",
                accessible_name="Toggle sidebar",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            for widget in (
                self.primary_btn,
                self.secondary_btn,
                self.ghost_btn,
                self.danger_btn,
                self.disabled_btn,
                self.icon_btn,
            ):
                btn_row.addWidget(widget)
            btn_row.addStretch(1)
            buttons.addLayout(btn_row)

            # 3. Inputs
            inputs = self._add_section(parent, "inputs", "Inputs", "search")
            input_row = QHBoxLayout()
            input_row.setSpacing(12)

            self.default_input = JarvisLineEdit(
                placeholder="Workspace name...",
                accessible_name="Workspace name",
                parent=parent,
            )
            self.error_input = JarvisLineEdit(
                placeholder="Invalid endpoint URL",
                accessible_name="Endpoint URL",
                parent=parent,
            )
            self.error_input.setText("htp://invalid")
            self.error_input.set_invalid(True, error_message="URL must start with http:// or https://")

            self.search_input = JarvisSearchInput(
                placeholder="Search commands (Esc clears)...",
                accessible_name="Command search",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            input_row.addWidget(self.default_input, 1)
            input_row.addWidget(self.error_input, 1)
            input_row.addWidget(self.search_input, 1)
            inputs.addLayout(input_row)

            # 4. Badges & Banners
            feedback = self._add_section(parent, "feedback", "Badges & Banners", "info")
            badge_row = QHBoxLayout()
            badge_row.setSpacing(8)
            for text, tone in (
                ("Neutral", "neutral"),
                ("Accent", "accent"),
                ("Ready", "success"),
                ("Attention", "warning"),
                ("Blocked", "danger"),
            ):
                badge_row.addWidget(JarvisBadge(text, tone=tone, parent=parent))
            badge_row.addStretch(1)
            feedback.addLayout(badge_row)

            self.info_banner = JarvisBanner(
                "System theme active",
                "Jarvis automatically tracks Windows Light, Dark, High-Contrast, and Reduced-Motion preferences.",
                tone="info",
                action_label="Refresh",
                dismissible=True,
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.info_banner.action_triggered.connect(self.theme_manager.refresh_system_preferences)
            feedback.addWidget(self.info_banner)

            self.warning_banner = JarvisBanner(
                "Confirmation required",
                "High-impact actions remain paused until explicitly approved.",
                tone="warning",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            feedback.addWidget(self.warning_banner)

            # 5. Collapsible Drawers
            drawers = self._add_section(parent, "drawers", "Collapsible Drawers", "chevron_right")
            self.drawer_primary = CollapsibleDrawer(
                "Inspection details",
                expanded=True,
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.drawer_primary.content_layout().addWidget(
                JarvisLabel(
                    "Toggle this drawer with Space, Enter, or click. When Reduced Motion is active, "
                    "the drawer snaps immediately (0 ms) without animating maximumHeight.",
                    role="secondary",
                    word_wrap=True,
                    parent=self.drawer_primary,
                )
            )
            drawers.addWidget(self.drawer_primary)

            self.drawer_secondary = CollapsibleDrawer(
                "Keyboard focus checklist",
                expanded=False,
                theme_manager=self.theme_manager,
                parent=parent,
            )
            self.drawer_secondary.content_layout().addWidget(
                JarvisLabel(
                    "Press Tab to move sequentially through toolbar controls, navigation, inputs, "
                    "buttons, and drawers. Every interactive element shows a 2px focus ring.",
                    role="secondary",
                    word_wrap=True,
                    parent=self.drawer_secondary,
                )
            )
            drawers.addWidget(self.drawer_secondary)

            # 6. Empty State
            empty_sec = self._add_section(parent, "empty", "Empty State", "folder")
            self.empty_state = JarvisEmptyState(
                "No saved items yet",
                "Items you pin or bookmark appear here for quick keyboard access.",
                icon_name="folder",
                action_label="Create first item",
                theme_manager=self.theme_manager,
                parent=parent,
            )
            empty_sec.addWidget(self.empty_state)

            self.canvas_layout.addStretch(1)
            if self.nav_list.count() > 0:
                self.nav_list.setCurrentRow(0)

        def _on_theme_combo_changed(self, index: int) -> None:
            mode_val = self.theme_combo.itemData(index)
            if mode_val:
                self.theme_manager.set_mode(mode_val)

        def _sync_motion_checkbox(self, reduced: bool) -> None:
            if self.reduced_motion_check.isChecked() != reduced:
                self.reduced_motion_check.blockSignals(True)
                self.reduced_motion_check.setChecked(reduced)
                self.reduced_motion_check.blockSignals(False)
            self._sync_status_badges()

        def _sync_status_badges(self, *_args: object) -> None:
            resolved = self.theme_manager.resolved_theme.value.replace("_", " ").title()
            motion = "Reduced" if self.theme_manager.reduced_motion else "Standard"
            self.theme_badge.setText(f"{resolved} · Motion: {motion}")
            dpr = self.devicePixelRatioF() or 1.0
            self.dpi_badge.setText(f"DPI {int(round(dpr * 100))}%")

        def _scroll_to_selected_section(self, row: int) -> None:
            item = self.nav_list.item(row)
            if item is None:
                return
            key = item.data(Qt.ItemDataRole.UserRole)
            widget = self._sections.get(key)
            if widget is not None:
                self.scroll_area.ensureWidgetVisible(widget, 0, 24)

        def _filter_nav_items(self, query: str) -> None:
            needle = query.strip().lower()
            for idx in range(self.nav_list.count()):
                item = self.nav_list.item(idx)
                item.setHidden(bool(needle) and needle not in item.text().lower())

        def _launch_150_dpi(self) -> None:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--theme",
                self.theme_manager.mode.value,
                "--scale",
                "1.5",
            ]
            if self.theme_manager.reduced_motion:
                cmd.append("--reduced-motion")
            subprocess.Popen(cmd)

    return DesignGalleryWindow()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _apply_pre_app_env(args)

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from jarvis.ui import ThemeManager, ThemeMode

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv[:1])
    theme_manager = ThemeManager(
        app,
        initial_mode=ThemeMode(args.theme),
        reduced_motion_override=args.reduced_motion,
    )

    window = build_gallery_window(theme_manager)
    window.show()

    if args.snapshot is not None:
        app.processEvents()
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        pixmap = window.grab()
        pixmap.save(str(args.snapshot))
        window.close()
        return 0

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
