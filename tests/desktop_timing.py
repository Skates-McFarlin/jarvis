"""Measure visible Tk operations separately from local fixture generation."""

import argparse
import ctypes
import json
import statistics
import tempfile
import time
from ctypes import wintypes
from pathlib import Path

from PIL import ImageGrab


class ProcessMemory(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
        *((name, ctypes.c_size_t) for name in ("peak_set", "working_set", "peak_paged", "paged",
                                               "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")),
    ]


class QuietTray:
    def __init__(self, _events):
        self.status = ("", False)

    def close(self):
        pass


def resident_mib():
    memory = ProcessMemory()
    memory.cb = ctypes.sizeof(memory)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD)
    if not query(kernel.GetCurrentProcess(), ctypes.byref(memory), memory.cb):
        raise ctypes.WinError()
    return round(memory.working_set / (1024 ** 2), 2)


def elapsed(start):
    return round((time.perf_counter() - start) * 1000, 2)


def screenshot(window, path):
    window.update()
    hwnd = int(window.wm_frame(), 0)
    shot = ImageGrab.grab(window=hwnd)
    if shot.width > 0 and shot.height > 0 and shot.convert("L").getextrema()[0] != shot.convert("L").getextrema()[1]:
        shot.save(path)


def run(args, folder, started):
    import tkinter as tk
    from dataclasses import replace

    from jarvis.config import Config
    from jarvis.runtime import Result

    class StreamingFixture:
        def health(self):
            return {}

        def diagnostics(self):
            return {"model": "fixture"}

        def generate(self, _messages, *_args, cancel=None, **_kwargs):
            on_text = _args[2] if len(_args) > 2 else None
            combined = ""
            start = time.perf_counter()
            first = None
            if "simple agenda" in _messages[-1]["content"]:
                paragraphs = [
                    "A 45-minute workshop agenda\n\n",
                    "1. Set the goal · 5 minutes\nAgree on the decision the group needs to make by the end.\n\n",
                    "2. Collect ideas · 10 minutes\nGive everyone time to write down one or two ideas before sharing.\n\n",
                    "3. Choose what to try · 20 minutes\nCompare ideas against the goal and pick one to test.\n\n",
                    "4. Confirm next steps · 10 minutes\nAssign the first action, name its owner, and set a review date.",
                ]
            else:
                paragraphs = [f"Step {i + 1} · Review the current plan and write down the next action.\n"
                              for i in range(150)]
            for chunk in paragraphs:
                if cancel.wait(0.022):
                    return Result(text=combined, canceled=True, first_text_ms=first)
                if first is None:
                    first = elapsed(start)
                combined += chunk
                if on_text:
                    on_text(chunk)
            return Result(text=combined, finish_reason="stop", first_text_ms=first)

    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    root.withdraw()
    root.tk.call("tk", "scaling", 96 / 72 * args.scale)
    config = replace(Config.load(args.source / "jarvis.toml"), state_dir=folder, project="Workshop")
    metrics = {"variant": args.variant, "requested_scale": args.scale,
               "tk_scale": float(root.tk.call("tk", "scaling"))}

    def until(condition):
        end = time.perf_counter() + 12
        while not condition():
            if time.perf_counter() > end:
                raise TimeoutError("Timed out waiting for the desktop fixture")
            root.update()
            time.sleep(0.004)
        root.update()

    if args.variant == "before":
        from jarvis.tray import VoiceWindow
        app = VoiceWindow(root, config, create_icon=QuietTray)
    else:
        from jarvis.desktop_app import DesktopApp
        from jarvis.desktop_settings import DesktopSettings
        DesktopSettings(folder).set("setup_seen", True)
        app = DesktopApp(root, config, make_icon=QuietTray, runtime=StreamingFixture())
    root.update()
    metrics["launch_ms"] = elapsed(started)
    hwnd = int(root.wm_frame(), 0)
    metrics["window_dpi"] = ctypes.windll.user32.GetDpiForWindow(hwnd)
    # Let startup probes and initial paint settle before measuring an untouched window.
    root.after(2400, root.quit)
    root.mainloop()
    cpu, wall = time.process_time(), time.perf_counter()
    root.after(5000, root.quit)
    root.mainloop()
    metrics["idle_cpu_single_core_percent"] = round((time.process_time() - cpu) / (time.perf_counter() - wall) * 100, 2)
    metrics["idle_working_set_mib"] = resident_mib()
    reopen = []
    for _ in range(7):
        root.withdraw()
        root.update()
        start = time.perf_counter()
        app.events.put(("show", None))
        until(root.winfo_viewable)
        reopen.append(elapsed(start))
    metrics["tray_dispatch_to_ready_ms"] = round(statistics.median(reopen), 2)
    if args.variant == "before":
        app.open_knowledge()
        until(app.knowledge.winfo_viewable)
        app.knowledge.attributes("-topmost", True)
        if args.screens:
            screenshot(app.knowledge, args.out / "Before-Knowledge.png")
        app.knowledge.withdraw()
    else:
        app.open_knowledge()
        until(app.knowledge_window.winfo_viewable)
        app.knowledge_window.attributes("-topmost", True)
        if args.screens:
            screenshot(app.knowledge_window, args.out / "After-Knowledge.png")
        app.knowledge_window.withdraw()
    root.attributes("-topmost", True)
    if args.screens and args.variant == "before":
        screenshot(root, args.out / "Before-Voice.png")
    if args.variant == "after":
        app.composer.insert("1.0", "Help me plan a small workshop.")
        root.update()
        app.send_button.invoke()
        turn = app.turn
        until(lambda: "Step 1" in app.transcript.get("1.0", "end"))
        metrics["submit_to_painted_text_ms"] = elapsed(turn.started)
        metrics["submit_to_worker_text_ms"] = round(turn.first_text_ms, 2)
        samples = []
        for _ in range(24):
            then = time.perf_counter()
            app.composer.insert("end", "x")
            root.update()
            samples.append(elapsed(then))
            root.after(12)
        metrics["typing_callback_median_ms"] = round(statistics.median(samples), 2)
        metrics["typing_callback_worst_ms"] = max(samples)
        cancel_start = time.perf_counter()
        app.stop_button.invoke()
        until(lambda: app.turn is None)
        metrics["stop_to_ready_ms"] = elapsed(cancel_start)
        app._set_draft("")
        app.new_chat()
        app.composer.insert("1.0", "Build a simple agenda for a workshop.")
        root.update()
        app.send_button.invoke()
        until(lambda: app.turn is None)
        app.transcript.yview_moveto(0)
        if args.screens:
            screenshot(root, args.out / "After-Conversation.png")
        min_width, min_height = root.minsize()
        root.geometry(f"{min_width}x{min_height}")
        root.update()
        metrics["compact_geometry"] = [root.winfo_width(), root.winfo_height()]
        metrics["compact_controls_visible"] = all(
            control.winfo_viewable() and control.winfo_rooty() + control.winfo_height()
            <= root.winfo_rooty() + root.winfo_height()
            for control in (app.composer, app.send_button, app.stop_button, app.talk, app.projects)
        )
        if args.screens:
            screenshot(root, args.out / "After-Compact.png")
    app.close()
    return metrics


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["before", "after"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scale", type=float, default=1)
    parser.add_argument("--screens", action="store_true")
    args = parser.parse_args()
    args.source, args.out = args.source.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source))
    with tempfile.TemporaryDirectory(prefix="jarvis-ui-") as folder:
        result = run(args, Path(folder), time.perf_counter())
    file = args.out / f"{args.variant}-{args.scale}.json"
    file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
