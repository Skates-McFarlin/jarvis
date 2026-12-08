"""Desktop screenshot controls and an explicit, system-wide Windows hotkey."""

import ctypes as ct
import sqlite3
import threading
import tkinter as tk
from ctypes import wintypes as w
from queue import Empty, Queue
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from .config import JarvisError
from .desktop_style import fit_window
from .screen_capture import Capture, DesktopCapture, Rect, windows_api
from .screen_review import DEFAULT_QUESTION, ScreenReview, capture_before, fit
from .tool_schema import ToolError
from .turns import Turns


HOTKEYS = (
    (0x0001 | 0x0002 | 0x0004, ord("S"), "Ctrl+Alt+Shift+S"),
    (0x0002 | 0x0004, 0x79, "Ctrl+Shift+F10"),
)


class Hotkey:
    """Own the Windows thread message queue without interfering with Tk's event loop."""

    def __init__(self, events, stop):
        self.events, self.stop = events, stop
        self.thread = threading.Thread(target=self.listen, name="jarvis-screenshot-hotkey", daemon=True)
        self.thread.start()

    def listen(self):
        user = windows_api()
        hotkey = 1
        for modifiers, key, label in HOTKEYS:
            if user.RegisterHotKey(None, hotkey, modifiers | 0x4000, key):  # MOD_NOREPEAT
                self.events.put(("hotkey_ready", label))
                break
        else:
            self.events.put(("hotkey_status", f"Windows hotkey unavailable (error {ct.get_last_error()}). Use Review screenshot."))
            return
        try:
            msg = w.MSG()
            while not self.stop.is_set():
                while user.PeekMessageW(ct.byref(msg), None, 0x0312, 0x0312, 1):  # WM_HOTKEY
                    if msg.wParam == hotkey:
                        self.events.put(("hotkey", user.GetForegroundWindow()))
                self.stop.wait(0.035)
        finally:
            user.UnregisterHotKey(None, hotkey)


class ScreenWindow:
    def __init__(self, parent, config, state, *, preview=False):
        self.parent, self.config, self.state = parent, config, state
        self.events, self.stop = Queue(), threading.Event()
        self.cancel = None
        self.preview_enabled = preview
        self.preview = None
        self.preview_photo = None
        self.targets = [("Foreground window", Capture())]

        self.window = tk.Toplevel(parent)
        self.window.withdraw()
        self.window.title("Jarvis Screenshot")
        fit_window(self.window, 770, 565)
        self.window.minsize(620, 450)
        self.window.protocol("WM_DELETE_WINDOW", self.hide)
        self.target = tk.StringVar(master=self.window, value=self.targets[0][0])
        self.question = tk.StringVar(master=self.window, value=DEFAULT_QUESTION)
        self.status = tk.StringVar(master=self.window)
        self.shortcut_name = HOTKEYS[0][2]
        self.shortcut = tk.StringVar(master=self.window, value=self.shortcut_text())
        self.crop = tk.StringVar(master=self.window)
        self.audit = tk.BooleanVar(master=self.window)
        self.ocr_only = tk.BooleanVar(master=self.window)
        self._build()
        try:
            windows_api()
        except ToolError:
            self.shortcut.set("Global screenshot hotkey requires Windows.")
        else:
            self.hotkey = Hotkey(self.events, self.stop)
        self.poll_id = parent.after(85, self.poll)
        parent.bind("<Destroy>", self._destroyed, add=True)

    def _build(self):
        pane = ttk.Frame(self.window, padding=16)
        pane.pack(fill="both", expand=True)
        pane.columnconfigure(1, weight=1)
        pane.rowconfigure(6, weight=1)
        ttk.Label(pane, textvariable=self.shortcut).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 10))
        ttk.Label(pane, text="Capture target").grid(row=1, column=0, sticky="w")
        self.picker = ttk.Combobox(pane, textvariable=self.target, state="readonly", values=[self.targets[0][0]])
        self.picker.grid(row=1, column=1, sticky="ew", padx=8)
        ttk.Button(pane, text="Refresh", command=self.refresh).grid(row=1, column=2, sticky="ew")
        ttk.Label(pane, text="Question").grid(row=2, column=0, sticky="w")
        ttk.Entry(pane, textvariable=self.question).grid(row=2, column=1, columnspan=2, sticky="ew", pady=7, padx=(8, 0))
        ttk.Label(pane, text="Native crop (x, y, w, h)").grid(row=3, column=0, sticky="w")
        crop_frame = ttk.Frame(pane)
        crop_frame.grid(row=3, column=1, columnspan=2, sticky="ew", padx=8)
        ttk.Entry(crop_frame, textvariable=self.crop, width=23).pack(side="left")
        ttk.Label(crop_frame, text="Blank for overview", style="Meta.TLabel").pack(side="left", padx=8)
        actions = ttk.Frame(pane)
        actions.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(11, 6))
        self.review = ttk.Button(actions, text="Preview capture" if self.preview_enabled else "Review screenshot",
                                 command=self.start)
        self.review.pack(side="left")
        if self.preview_enabled:
            self.analyze = ttk.Button(actions, text="Use this capture", command=self.use_preview, state="disabled")
            self.analyze.pack(side="left", padx=(7, 0))
        self.cancel_button = ttk.Button(actions, text="Cancel", command=self.cancel_current, state="disabled")
        self.cancel_button.pack(side="left", padx=7)
        choices = ttk.Frame(pane)
        choices.grid(row=5, column=0, columnspan=3, sticky="ew")
        ttk.Checkbutton(choices, text="OCR only", variable=self.ocr_only).pack(side="left", padx=(0, 7))
        ttk.Checkbutton(choices, text="Save audit for this capture", variable=self.audit).pack(side="left")
        ttk.Label(pane, textvariable=self.status, wraplength=710).grid(row=6, columnspan=3, sticky="w", pady=(0, 7))
        self.answer = ScrolledText(pane, wrap="word", state="disabled", font=("Segoe UI", 10))
        pane.rowconfigure(6, weight=0)
        pane.rowconfigure(7, weight=1)
        self.answer.grid(row=7, column=0, columnspan=3, sticky="nsew")
        self.image = ttk.Label(pane, anchor="center", takefocus=True)
        self.window.bind("<Escape>", lambda _event: self.cancel_current())
        self.picker.bind("<<ComboboxSelected>>", lambda _event: self.clear_preview())
        self.crop.trace_add("write", lambda *_args: self.clear_preview())

    def shortcut_text(self):
        action = "previews the selected target" if self.preview_enabled else "reviews the selected target"
        return f"{self.shortcut_name} {action}."

    def show(self):
        self.window.deiconify()
        self.window.lift()
        self.refresh()

    def show_target(self, request):
        self.show()
        selected = next((label for label, target in self.targets if target == request), None)
        if selected is None:
            self.status.set("The selected app window is unavailable for capture.")
            return
        self.clear_preview()
        self.target.set(selected)
        self.ocr_only.set(True)

    def refresh(self):
        selected = self.current_target()
        options = [self.targets[0]]
        try:
            desktop = DesktopCapture()
            own = self.root_handle()
            parent = self.root_handle(self.parent)
            options.extend((f"Window {handle:#x} | {title}", Capture("window", window=handle))
                           for handle, title in desktop.choices() if handle not in {own, parent})
            options.extend((f"Monitor {index} | ({rect.x}, {rect.y}) {rect.width} x {rect.height}",
                            Capture("monitor", monitor=index))
                           for index, rect in enumerate(desktop.monitor_choices(), 1))
        except (ToolError, OSError, ValueError) as exc:
            self.status.set(str(exc))
        self.targets = options
        self.picker.configure(values=[label for label, _ in options])
        match = next((label for label, request in options if request == selected), options[0][0])
        self.target.set(match)

    def root_handle(self, widget=None):
        return int((widget or self.window).wm_frame(), 0)

    def current_target(self):
        return next((request for label, request in self.targets if label == self.target.get()), Capture())

    def hide(self):
        self.cancel_current()
        self.clear_preview()
        self.window.withdraw()

    def cancel_current(self):
        if self.cancel is not None:
            self.cancel.set()
            self.status.set("Canceling screenshot review...")
        elif self.preview:
            self.clear_preview()
            self.status.set("Capture discarded.")

    def clear_preview(self):
        self.preview = self.preview_photo = None
        self.image.configure(image="")
        self.image.grid_remove()
        self.answer.grid()
        if self.preview_enabled:
            self.analyze.state(["disabled"])

    def use_preview(self):
        if self.preview is None or self.cancel is not None:
            return
        request, frame = self.preview
        self.clear_preview()
        self._run(request, frame=frame)

    def start(self, foreground=None):
        if self.cancel is not None:
            self.cancel_current()
            return
        selected = self.current_target()
        try:
            crop = Rect(*(int(value) for value in self.crop.get().replace(",", " ").split())) if self.crop.get().strip() else None
        except (TypeError, ValueError):
            self.status.set("Enter four crop values, x, y, width, and height.")
            self.window.deiconify()
            return
        if selected.target == "foreground":
            if not foreground or foreground in {self.root_handle(), self.root_handle(self.parent)}:
                self.status.set(f"Focus the target and press {self.shortcut_name}, or select a specific window or monitor.")
                self.window.deiconify()
                return
            selected = Capture("window", window=foreground)
        request = Capture(selected.target, selected.monitor, selected.window, crop)
        self.clear_preview()
        self._run(request, grab_only=self.preview_enabled)

    def _run(self, request, *, frame=None, grab_only=False):
        cancel = self.cancel = threading.Event()
        audit, ocr_only, question = self.audit.get(), self.ocr_only.get(), self.question.get()
        if not grab_only:
            self.audit.set(False)
        self.review.state(["disabled"])
        self.cancel_button.state(["!disabled"])
        self.status.set("Reviewing approved capture locally…" if frame else "Capturing visible pixels…")
        self.set_answer("")
        if frame is None:
            self.window.withdraw()
        config, state = self.config, self.state

        def work():
            try:
                if grab_only:
                    import time
                    captured = capture_before(DesktopCapture, request, time.monotonic() + 8, cancel)
                    self.events.put(("preview", (request, captured, fit(captured.pixels, 520))))
                    return

                class ApprovedCapture:
                    def grab(self, _request):
                        return frame

                service = ScreenReview(config, state, capture=ApprovedCapture() if frame else None,
                                       on_capture=lambda: self.events.put(("captured", None)))
                result = Turns(config, state, None, screen=service).review_screen(
                    None, question, request, audit=audit, cancel=cancel, ocr_only=ocr_only,
                )
                self.events.put(("finished", result))
            except (ToolError, JarvisError, OSError, ValueError, sqlite3.Error) as exc:
                self.events.put(("failure", str(exc)))

        # Allow Windows to remove this window from the compositor before reading pixels.
        self.parent.after(85 if frame is None else 0,
                          lambda: threading.Thread(target=work, name="jarvis-screenshot", daemon=True).start())

    def set_answer(self, value):
        self.answer.configure(state="normal")
        self.answer.delete("1.0", "end")
        self.answer.insert("end", value)
        self.answer.configure(state="disabled")

    def poll(self):
        try:
            while True:
                event, value = self.events.get_nowait()
                if event == "hotkey":
                    self.start(foreground=value)
                elif event == "hotkey_ready":
                    self.shortcut_name = value
                    self.shortcut.set(self.shortcut_text())
                elif event == "hotkey_status":
                    self.shortcut.set(value)
                elif event == "captured":
                    if self.cancel is not None and not self.cancel.is_set():
                        self.window.deiconify()
                        self.status.set("Reviewing locally...")
                else:
                    self.window.deiconify()
                    canceled = self.cancel is not None and self.cancel.is_set()
                    self.cancel = None
                    self.review.state(["!disabled"])
                    self.cancel_button.state(["disabled"])
                    if canceled:
                        self.status.set("Screenshot review canceled.")
                    elif event == "preview":
                        from PIL import ImageTk
                        request, frame, thumbnail = value
                        self.preview = request, frame
                        self.preview_photo = ImageTk.PhotoImage(thumbnail, master=self.window)
                        self.image.configure(image=self.preview_photo)
                        self.answer.grid_remove()
                        self.image.grid(row=7, column=0, columnspan=3, sticky="nsew")
                        self.status.set("Preview ready. Use this capture to review these exact pixels locally.")
                        self.analyze.state(["!disabled"])
                        self.analyze.focus_set()
                    elif event == "failure":
                        self.status.set(value)
                    elif value.canceled:
                        self.status.set("Screenshot review canceled.")
                    else:
                        status = f"Evidence supplied by {value.source.upper()}." if value.source != "none" else "No readable evidence."
                        if value.audit_path:
                            status += f" Audit saved to {value.audit_path}"
                        self.status.set(status)
                        self.set_answer(value.text)
        except Empty:
            self.poll_id = self.parent.after(35 if self.cancel else 85, self.poll)

    def _destroyed(self, event):
        if event.widget is self.parent:
            self.stop.set()
            self.parent.after_cancel(self.poll_id)
            if self.cancel is not None:
                self.cancel.set()
