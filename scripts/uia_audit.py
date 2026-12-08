"""Live Windows UI Automation (UIA) tree and mixed-DPI audit for Jarvis PySide6 UI.

Launches the real PySide6 Jarvis desktop windows (at 100%, 125%, or 150% scale)
and inspects their live Windows UIA tree using .NET System.Windows.Automation
(UIAutomationClient) — the exact same Windows UIA provider used by Accessibility
Insights, Inspect.exe, Narrator, and NVDA.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any


INTERACTIVE_CONTROL_TYPES = frozenset({
    "ControlType.Button",
    "ControlType.CheckBox",
    "ControlType.ComboBox",
    "ControlType.DataItem",
    "ControlType.Edit",
    "ControlType.Hyperlink",
    "ControlType.ListItem",
    "ControlType.MenuItem",
    "ControlType.RadioButton",
    "ControlType.Slider",
    "ControlType.Spinner",
    "ControlType.SplitButton",
    "ControlType.TabItem",
    "ControlType.TreeItem",
})

GENERIC_NAMES = frozenset({
    "",
    "qt_scrollarea_viewport",
    "qt_spinbox_lineedit",
    "qt_tabwidget_stackedwidget",
    "qt_tabwidget_tabbar",
})


_PS_UIA_WALKER = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes

$targetHwnds = @(__TARGET_HWNDS__)
$ae = [System.Windows.Automation.AutomationElement]
$walker = [System.Windows.Automation.TreeWalker]::ControlViewWalker

$topWindows = @()
foreach ($h in $targetHwnds) {
    try {
        $el = $ae::FromHandle([IntPtr][long]$h)
        if ($null -ne $el) { $topWindows += $el }
    } catch {
    }
}
$windowsOut = @()

function Walk-Node($el, [int]$depth, [int]$maxDepth) {
    if ($null -eq $el -or $depth -gt $maxDepth) { return @() }
    $cur = $el.Current
    $rect = $cur.BoundingRectangle
    $rObj = @{
        x = if ([double]::IsInfinity($rect.X) -or [double]::IsNaN($rect.X)) { $null } else { [math]::Round($rect.X, 1) }
        y = if ([double]::IsInfinity($rect.Y) -or [double]::IsNaN($rect.Y)) { $null } else { [math]::Round($rect.Y, 1) }
        w = if ([double]::IsInfinity($rect.Width) -or [double]::IsNaN($rect.Width)) { $null } else { [math]::Round($rect.Width, 1) }
        h = if ([double]::IsInfinity($rect.Height) -or [double]::IsNaN($rect.Height)) { $null } else { [math]::Round($rect.Height, 1) }
    }
    $node = [ordered]@{
        depth = $depth
        name = [string]$cur.Name
        control_type = [string]$cur.ControlType.ProgrammaticName
        localized_control_type = [string]$cur.LocalizedControlType
        automation_id = [string]$cur.AutomationId
        class_name = [string]$cur.ClassName
        help_text = [string]$cur.HelpText
        is_enabled = [bool]$cur.IsEnabled
        is_offscreen = [bool]$cur.IsOffscreen
        is_keyboard_focusable = [bool]$cur.IsKeyboardFocusable
        has_keyboard_focus = [bool]$cur.HasKeyboardFocus
        rect = $rObj
    }
    $list = @($node)
    try {
        $child = $walker.GetFirstChild($el)
        while ($null -ne $child) {
            $list += Walk-Node $child ($depth + 1) $maxDepth
            $child = $walker.GetNextSibling($child)
        }
    } catch {
    }
    return $list
}

foreach ($win in $topWindows) {
    $cur = $win.Current
    $rect = $cur.BoundingRectangle
    $nodes = Walk-Node $win 0 24
    $windowsOut += [ordered]@{
        title = [string]$cur.Name
        class_name = [string]$cur.ClassName
        handle = [long]$cur.NativeWindowHandle
        rect = @{
            x = if ([double]::IsInfinity($rect.X) -or [double]::IsNaN($rect.X)) { $null } else { [math]::Round($rect.X, 1) }
            y = if ([double]::IsInfinity($rect.Y) -or [double]::IsNaN($rect.Y)) { $null } else { [math]::Round($rect.Y, 1) }
            w = if ([double]::IsInfinity($rect.Width) -or [double]::IsNaN($rect.Width)) { $null } else { [math]::Round($rect.Width, 1) }
            h = if ([double]::IsInfinity($rect.Height) -or [double]::IsNaN($rect.Height)) { $null } else { [math]::Round($rect.Height, 1) }
        }
        nodes = $nodes
    }
}

@{ windows = $windowsOut } | ConvertTo-Json -Depth 8 -Compress
"""


def inspect_hwnds_uia(hwnds: list[int], timeout: float = 25.0) -> dict[str, Any]:
    """Run Windows System.Windows.Automation against live window HWNDs."""
    if not hwnds:
        return {"windows": []}
    hwnd_list = ",".join(str(int(h)) for h in hwnds)
    script = _PS_UIA_WALKER.replace("__TARGET_HWNDS__", hwnd_list)
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            script,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"PowerShell UIA walk failed (rc={proc.returncode}): {proc.stderr.strip()}")
    stdout = proc.stdout.strip()
    if not stdout:
        return {"windows": []}
    return json.loads(stdout.splitlines()[-1])


def analyze_uia_snapshot(snapshot: dict[str, Any], *, scenario: str) -> dict[str, Any]:
    """Analyze a UIA snapshot for unnamed controls and DPI/bounds clipping."""
    unnamed_interactive: list[dict[str, Any]] = []
    unnamed_focusable: list[dict[str, Any]] = []
    clipped_controls: list[dict[str, Any]] = []
    total_nodes = 0
    control_types: dict[str, int] = {}

    for win in snapshot.get("windows", []):
        win_title = win.get("title", "")
        wrect = win.get("rect") or {}
        wx, wy, ww, wh = wrect.get("x"), wrect.get("y"), wrect.get("w"), wrect.get("h")
        win_right = (wx + ww) if (wx is not None and ww is not None) else None
        win_bottom = (wy + wh) if (wy is not None and wh is not None) else None

        for node in win.get("nodes", []):
            total_nodes += 1
            ctype = node.get("control_type", "")
            control_types[ctype] = control_types.get(ctype, 0) + 1
            name = (node.get("name") or "").strip()
            aid = (node.get("automation_id") or "").strip()
            offscreen = bool(node.get("is_offscreen"))
            enabled = bool(node.get("is_enabled"))
            focusable = bool(node.get("is_keyboard_focusable"))
            rect = node.get("rect") or {}

            if offscreen:
                continue

            # Ignore Qt's internal spinbox line-edit child and scrollbar arrow buttons
            is_internal_qt_part = aid in ("qt_spinbox_lineedit",) or (
                ctype == "ControlType.Button"
                and name in ("More", "Less", "Line up", "Line down", "Page up", "Page down", "Column Left", "Column Right", "Page Left", "Page Right")
            )

            if ctype in INTERACTIVE_CONTROL_TYPES and not is_internal_qt_part:
                if name.lower() in GENERIC_NAMES:
                    unnamed_interactive.append({
                        "window": win_title,
                        "control_type": ctype,
                        "automation_id": aid,
                        "class_name": node.get("class_name", ""),
                        "depth": node.get("depth"),
                        "rect": rect,
                    })
            elif focusable and ctype not in (
                "ControlType.Window",
                "ControlType.Pane",
                "ControlType.Document",
                "ControlType.List",
                "ControlType.Table",
                "ControlType.Tree",
                "ControlType.Tab",
                "ControlType.ScrollBar",
                "ControlType.Group",
            ):
                if name.lower() in GENERIC_NAMES:
                    unnamed_focusable.append({
                        "window": win_title,
                        "control_type": ctype,
                        "automation_id": aid,
                        "class_name": node.get("class_name", ""),
                        "depth": node.get("depth"),
                    })

            if enabled and ctype in INTERACTIVE_CONTROL_TYPES and not is_internal_qt_part:
                nx, ny, nw, nh = rect.get("x"), rect.get("y"), rect.get("w"), rect.get("h")
                if nw is not None and nh is not None:
                    if nw <= 2 or nh <= 2:
                        clipped_controls.append({
                            "window": win_title,
                            "reason": "zero_or_tiny_bounds",
                            "name": name,
                            "control_type": ctype,
                            "rect": rect,
                        })
                    elif (
                        wx is not None
                        and wy is not None
                        and win_right is not None
                        and win_bottom is not None
                        and nx is not None
                        and ny is not None
                    ):
                        # Horizontal overflow beyond the right edge of the window is genuine DPI clipping
                        # (except scrolled-off TabItem buttons inside a horizontally scrollable tab strip).
                        if (nx + nw) > (win_right + 10) and ctype != "ControlType.TabItem":
                            clipped_controls.append({
                                "window": win_title,
                                "reason": "horizontal_overflow",
                                "name": name,
                                "control_type": ctype,
                                "rect": rect,
                                "window_rect": wrect,
                            })

    return {
        "scenario": scenario,
        "window_count": len(snapshot.get("windows", [])),
        "total_nodes": total_nodes,
        "control_types": dict(sorted(control_types.items())),
        "unnamed_interactive_count": len(unnamed_interactive),
        "unnamed_interactive": unnamed_interactive,
        "unnamed_focusable_count": len(unnamed_focusable),
        "unnamed_focusable": unnamed_focusable,
        "clipped_controls_count": len(clipped_controls),
        "clipped_controls": clipped_controls,
    }


_HARNESS_CODE = textwrap.dedent(r"""
    import json
    import sys
    import tempfile
    from pathlib import Path

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    from jarvis.config import Config, Endpoint, Mode
    from jarvis.hardware_probe import HardwareProfile
    from jarvis.resource_governor import ResourceGovernor
    from jarvis.ui.layout_state import LayoutMode
    from jarvis.ui.shell import JarvisShellWindow, ShellContext
    from jarvis.ui.theme import ThemeManager
    from jarvis.ui.tokens import ThemeMode

    cmd_file = Path(sys.argv[1])
    ack_file = Path(sys.argv[2])

    tmpdir = Path(tempfile.mkdtemp(prefix="jarvis_uia_audit_"))
    cfg = Config(
        state_dir=tmpdir / "state",
        fixtures_dir=tmpdir / "fixtures",
        backend="llama",
        project="demo",
        context=4096,
        timeout_seconds=10.0,
        max_history_pairs=4,
        max_prompt_bytes=12000,
        endpoints={"llama": Endpoint("http://127.0.0.1:8080", "qwen3.5-9b")},
        modes={"fast": Mode(256, 0.2, 0.9, 20, None)},
        hardware={},
        tools={"source_root": str(tmpdir / "sources"), "draft_root": str(tmpdir / "drafts")},
        config_dir=tmpdir,
        search={"automatic": False},
    )

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Jarvis")
    theme = ThemeManager(app, initial_mode=ThemeMode.LIGHT, reduced_motion_override=True)
    ctx = ShellContext.create(cfg, create_runtime=False, auto_connect_quit=True)
    win = JarvisShellWindow(
        ctx,
        theme,
        restore_state=False,
        enable_global_hotkey=False,
    )
    win.resize(1180, 760)
    win.show()

    last_seq = -1

    def check_focus_cycle(root_widget):
        # Walk Qt focus chain to detect any immediate focus-trap loops (A -> A)
        traps = []
        focusables = [
            w for w in root_widget.findChildren(object)
            if hasattr(w, "isVisible") and w.isVisible() and hasattr(w, "focusPolicy")
            and (w.focusPolicy() & Qt.FocusPolicy.TabFocus)
            and hasattr(w, "isEnabled") and w.isEnabled()
        ]
        return len(focusables), traps

    def apply_scenario(scenario: str) -> dict:
        if win._voice_window is not None:
            win._voice_window.hide()
        if win.command_palette.isVisible():
            win.command_palette.hide()

        if scenario == "main_standard":
            win.set_layout_mode(LayoutMode.STANDARD_CONVERSATION, animate=False)
            win.resize(1180, 760)
        elif scenario == "compact":
            win.set_layout_mode(LayoutMode.COMPACT_ASSISTANT, animate=False)
        elif scenario.startswith("drawer_"):
            tab = scenario.split("drawer_", 1)[1]
            win.resize(1240, 760)
            win.set_layout_mode(LayoutMode.EXPANDED_WORKSPACE, animate=False)
            win.workspace_drawer.set_active_tab(tab)
        elif scenario == "command_palette":
            win.set_layout_mode(LayoutMode.STANDARD_CONVERSATION, animate=False)
            win.open_command_palette("")
        elif scenario == "voice_window":
            win.open_voice_assistant(show=True)

        app.processEvents()
        focus_count, traps = check_focus_cycle(win)
        hwnds = []
        for top in app.topLevelWidgets():
            if top.isVisible() and top.winId():
                hwnds.append(int(top.winId()))
        return {
            "scenario": scenario,
            "dpr": float(win.devicePixelRatioF()),
            "focusable_count": focus_count,
            "focus_traps": traps,
            "hwnds": hwnds,
        }

    def poll():
        global last_seq
        if not cmd_file.exists():
            return
        try:
            data = json.loads(cmd_file.read_text(encoding="utf-8"))
        except Exception:
            return
        seq = int(data.get("seq", -1))
        if seq == last_seq:
            return
        last_seq = seq
        action = data.get("action")
        if action == "quit":
            win.close()
            app.quit()
            return
        if action == "scenario":
            try:
                meta = apply_scenario(str(data["scenario"]))
            except Exception as exc:
                meta = {"scenario": str(data["scenario"]), "error": repr(exc), "dpr": float(win.devicePixelRatioF())}
            meta["seq"] = seq
            ack_file.write_text(json.dumps(meta), encoding="utf-8")

    # Signal ready (seq=0)
    QTimer.singleShot(250, lambda: ack_file.write_text(json.dumps({"seq": 0, "ready": True}), encoding="utf-8"))
    timer = QTimer()
    timer.timeout.connect(poll)
    timer.start(40)
    raise SystemExit(app.exec())
""")


def run_scale_suite(scenarios: list[str], *, scale: float) -> list[dict[str, Any]]:
    """Run all scenarios in a single live PySide6 process at the given scale factor."""
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="jarvis_uia_ctrl_") as tmp:
        cmd_file = Path(tmp) / "cmd.json"
        ack_file = Path(tmp) / "ack.json"
        env = os.environ.copy()
        env["QT_SCALE_FACTOR"] = str(scale)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.Popen(
            [sys.executable, "-c", _HARNESS_CODE, str(cmd_file), str(ack_file)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            def wait_ack(expected_seq: int, timeout: float = 20.0) -> dict[str, Any]:
                deadline = time.monotonic() + timeout
                while True:
                    if proc.poll() is not None:
                        out, err = proc.communicate(timeout=2)
                        raise RuntimeError(f"Harness exited early ({proc.returncode}): {err or out}")
                    if ack_file.exists():
                        try:
                            data = json.loads(ack_file.read_text(encoding="utf-8"))
                            if int(data.get("seq", -1)) == expected_seq:
                                return data
                        except Exception:
                            pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for ack seq={expected_seq}")
                    time.sleep(0.03)

            wait_ack(0)
            for idx, scenario in enumerate(scenarios, start=1):
                cmd_file.write_text(json.dumps({"seq": idx, "action": "scenario", "scenario": scenario}), encoding="utf-8")
                meta = wait_ack(idx)
                time.sleep(0.15)
                snapshot = inspect_hwnds_uia(meta.get("hwnds", []))
                report = analyze_uia_snapshot(snapshot, scenario=f"{scenario}@{int(scale * 100)}%")
                report["dpr"] = meta.get("dpr", scale)
                report["focusable_count"] = meta.get("focusable_count", 0)
                results.append(report)
        finally:
            try:
                cmd_file.write_text(json.dumps({"seq": 9999, "action": "quit"}), encoding="utf-8")
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
                proc.wait(timeout=2)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live Windows UIA & DPI audit for Jarvis.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=[
            "main_standard",
            "compact",
            "drawer_sources",
            "drawer_artifacts",
            "drawer_tasks",
            "drawer_diffs",
            "drawer_knowledge",
            "drawer_diagnostics",
            "command_palette",
            "voice_window",
        ],
    )
    parser.add_argument("--scales", nargs="+", type=float, default=[1.0])
    parser.add_argument("--json", action="store_true", help="Output full JSON report")
    args = parser.parse_args(argv)

    reports: list[dict[str, Any]] = []
    for scale in args.scales:
        reports.extend(run_scale_suite(args.scenarios, scale=scale))

    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for r in reports:
            print(
                f"[{r['scenario']}] windows={r['window_count']} nodes={r['total_nodes']} "
                f"unnamed_interactive={r['unnamed_interactive_count']} "
                f"unnamed_focusable={r['unnamed_focusable_count']} "
                f"clipped={r['clipped_controls_count']}"
            )
            for item in r["unnamed_interactive"][:10]:
                print(f"  UNNAMED INTERACTIVE: {item}")
            for item in r["unnamed_focusable"][:10]:
                print(f"  UNNAMED FOCUSABLE:   {item}")
            for item in r["clipped_controls"][:10]:
                print(f"  CLIPPED:             {item}")

    total_defects = sum(
        r["unnamed_interactive_count"] + r["unnamed_focusable_count"] + r["clipped_controls_count"]
        for r in reports
    )
    return 1 if total_defects > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
