"""The Windows desktop and tray entry point."""

import argparse
import ctypes
import logging
import os
import sqlite3
import subprocess
import tkinter as tk
import webbrowser
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from tkinter import filedialog, messagebox, simpledialog, ttk

from .config import Config, JarvisError
from .desktop import KnowledgePanel
from .desktop_settings import DesktopSettings, SettingsWindow, check_model, search_status
from .desktop_style import ACCENT, INK, MUTED, SOFT, fit_window, install, text_area
from .desktop_turn import DesktopTurn, restore_links
from .handoff import export_spec
from .review_desktop import AppWindow, WorkspaceWindow
from .runtime import make_runtime
from .screen_desktop import ScreenWindow
from .screen_review import DEFAULT_QUESTION, INTENT
from .state import State
from .tool_flow import Receipt, ToolFlow
from .turns import Turns
from .voice import TERMINAL
from .voice_devices import local_voice
from .windows_tray import TrayIcon


NEW = "New conversation"
SEARCH = {"Automatic": None, "Search the web": True, "Offline": False}
ROLES = {"General assistant": "admin", "Marketing": "marketing", "Screen review": "vision",
         "Write a specification": "spec_prep"}


def open_document(path):
    """Open a document in its app. Windows would run scripts such as .bat, .js and .py, so show those as text."""
    if path.suffix.lower() in {".pdf", ".docx", ".md", ".markdown", ".txt", ".rst", ".csv"}:
        os.startfile(path)
    else:
        subprocess.Popen([str(Path(os.environ["SystemRoot"]) / "System32" / "notepad.exe"), str(path)])


class DesktopApp:
    def __init__(self, root, config, *, make_icon=TrayIcon, make_voice=local_voice, runtime=None):
        self.root, self.make_voice, self.runtime = root, make_voice, runtime
        self.events = SimpleQueue()
        self.settings = DesktopSettings(config.state_dir)
        self.base = config
        self.config = config
        self.icon = make_icon(self.events)
        self.turn = self.held = self.hold_source = None
        self.voice = self.voice_previous = self.voice_pending = None
        self.voice_busy = False
        self.voice_shortcut = "Checking shortcut"
        self.task = None
        self.rows = []
        self.links = []
        self.last_reply = ""
        self.response_start = None
        self.draft_timer = None
        self.model = "Checking model"
        self.tray_available = True
        self.settings_window = None
        self.exporting = False
        self.notice = tk.StringVar(root)
        self.activity = tk.StringVar(root, "Ready · mic off")
        self.project = tk.StringVar(root)
        self.objective = tk.StringVar(root)
        self.tools_summary = tk.StringVar(root)
        self.search = tk.StringVar(root, self.settings.get("search", "Automatic"))
        if self.search.get() not in SEARCH:
            self.search.set("Automatic")
        self.use_knowledge = tk.BooleanVar(root)
        self.knowledge_status = tk.StringVar(root)
        self.role = tk.StringVar(root, next(iter(ROLES)))
        install(root)
        self._build()
        self._open_project(config.project)
        self.check_connection()
        self.show()
        self.poll_id = root.after(30, self.poll)

    def _build(self):
        root = self.root
        root.title("Jarvis")
        fit_window(root, 970, 700)
        scale = float(root.tk.call("tk", "scaling")) / (96 / 72)
        root.minsize(max(680, round(530 * scale)), round(455 * scale))
        root.protocol("WM_DELETE_WINDOW", self.hide)

        frame = ttk.Frame(root, padding=(20, 14))
        frame.pack(fill="both", expand=True)
        head = ttk.Frame(frame)
        head.pack(fill="x")
        ttk.Label(head, text="Jarvis", style="Title.TLabel").pack(side="left")
        ttk.Button(head, text="Settings", command=self.open_settings).pack(side="right")
        ttk.Label(head, textvariable=self.activity, style="Meta.TLabel").pack(side="right", padx=12)

        selectors = ttk.Frame(frame)
        selectors.pack(fill="x", pady=(8, 6))
        selectors.columnconfigure(3, weight=1)
        ttk.Label(selectors, text="Project").grid(row=0, column=0, sticky="w")
        self.projects = ttk.Combobox(selectors, textvariable=self.project, width=11, state="readonly")
        self.projects.grid(row=0, column=1, padx=(7, 14), sticky="ew")
        self.projects.bind("<<ComboboxSelected>>", self._project_selected)
        ttk.Label(selectors, text="History").grid(row=0, column=2, sticky="w")
        self.history = ttk.Combobox(selectors, textvariable=self.objective, width=17, state="readonly")
        self.history.grid(row=0, column=3, sticky="ew", padx=7)
        self.history.bind("<<ComboboxSelected>>", self._task_selected)
        self.new_button = ttk.Button(selectors, text="New", width=5, command=self.new_chat)
        self.new_button.grid(row=0, column=4)

        nav = ttk.Frame(frame)
        nav.pack(fill="x", pady=(0, 6))
        for label, fn in (("Knowledge", self.open_knowledge), ("Screen", self.open_screen),
                          ("Workspace", self.open_workspace), ("Windows apps", self.open_apps),
                          ("Artifacts", self.open_artifacts)):
            ttk.Button(nav, text=label, width=0, command=fn).pack(side="left", padx=(0, 5))

        body = ttk.Frame(frame, style="Card.TFrame")
        body.pack(fill="both", expand=True)
        self.transcript = text_area(body, state="disabled", width=1, height=1)
        scrollbar = ttk.Scrollbar(body, orient="vertical", command=self.transcript.yview)
        self.transcript.configure(yscrollcommand=scrollbar.set, spacing1=3, spacing3=4)
        scrollbar.pack(side="right", fill="y")
        self.transcript.pack(side="left", fill="both", expand=True)
        self.transcript.tag_configure("speaker", foreground=ACCENT, font=("Segoe UI", 11, "bold"),
                                      spacing1=9, spacing3=1)
        self.transcript.tag_configure("intro", foreground=INK, font=("Segoe UI", 16, "bold"), spacing1=10)
        self.transcript.tag_configure("hint", foreground=MUTED, spacing3=6)
        self.transcript.tag_configure("user", background=SOFT, spacing1=4, spacing3=4, lmargin1=8, lmargin2=8)

        follow = ttk.Frame(frame)
        follow.pack(fill="x", pady=(4, 5))
        self.copy_button = ttk.Button(follow, text="Copy reply", width=0, command=self.copy)
        self.copy_button.pack(side="left")
        self.sources_button = ttk.Button(follow, text="Sources", width=0, command=self.open_sources)
        self.sources_button.pack(side="left", padx=5)
        self.complete_button = ttk.Button(follow, text="Mark complete", width=0, command=self.complete)
        self.complete_button.pack(side="right")
        self.retry_button = ttk.Button(follow, text="Restore failed draft", command=self._restore_failed)

        self.notice_label = ttk.Label(frame, textvariable=self.notice, style="Meta.TLabel",
                                      wraplength=root.minsize()[0] - 45)
        self.message_label = ttk.Label(frame, text="Message", style="Heading.TLabel")
        self.message_label.pack(anchor="w", pady=(4, 0))
        self.notice.trace_add("write", self._notice_changed)
        self.composer = text_area(frame, width=1, height=3)
        self.composer.pack(fill="x", pady=(3, 5))
        self.composer.bind("<<Modified>>", self._draft_changed)
        self.composer.bind("<Tab>", self._focus_next)
        self.composer.bind("<Shift-Tab>", self._focus_previous)
        self.composer.bind("<Control-Return>", self._send_key)

        actions = ttk.Frame(frame)
        actions.pack(fill="x")
        self.send_button = ttk.Button(actions, text="Send", width=6, style="Primary.TButton", command=self.send)
        self.send_button.pack(side="right")
        self.stop_button = ttk.Button(actions, text="Stop", width=6, style="Stop.TButton", command=self.stop)
        self.stop_button.pack(side="right", padx=5)
        self.talk = ttk.Button(actions, text="Talk", width=0, command=self.toggle_talk)
        self.talk.pack(side="left")
        self.search_mode = ttk.Combobox(actions, textvariable=self.search, values=list(SEARCH),
                                        width=14, state="readonly")
        self.search_mode.pack(side="left", padx=5)
        self.search_mode.bind("<<ComboboxSelected>>", self._search_changed)
        self.document = ttk.Checkbutton(actions, text="Use knowledge", variable=self.use_knowledge)
        self.document.pack(side="left")
        ttk.Label(frame, textvariable=self.tools_summary, style="Meta.TLabel").pack(anchor="w", pady=(5, 0))
        for key, fn in (("<Escape>", self.stop), ("<Control-Return>", self.send),
                        ("<Control-l>", self.composer.focus_set), ("<Control-n>", self.new_chat),
                        ("<F6>", self.history.focus_set)):
            root.bind(key, lambda _e, callback=fn: (callback(), "break")[1])
        root.bind("<Configure>", self._resize)

    def _notice_changed(self, *_args):
        if self.notice.get():
            if not self.notice_label.winfo_manager():
                self.notice_label.pack(anchor="w", fill="x", before=self.message_label)
        else:
            self.notice_label.pack_forget()

    def _resize(self, event):
        if event.widget is self.root:
            lines = 2 if event.height <= self.root.minsize()[1] + 55 else 3
            if int(self.composer.cget("height")) != lines:
                self.composer.configure(height=lines)

    def _open_project(self, name):
        if self.voice is not None:
            self.voice.close()
        if hasattr(self, "knowledge_window"):
            self.knowledge_window.destroy()
            self.workspace.window.destroy()
            self.apps.window.destroy()
        self.config = config = replace(self.base, project=name,
                                       knowledge_root=self.base.knowledge_root if name == self.base.project else None)
        self.state = State(config.state_dir / "jarvis.sqlite3", name)
        self.turns = Turns(config, self.state, self.runtime or make_runtime(config, config.backend))
        self.voice = None
        self.voice_previous = None
        self.project.set(name)
        self.root.title(f"Jarvis — {name}")
        self.projects["values"] = [*self.state.list_projects(), "Add project…"]
        self.knowledge_window = tk.Toplevel(self.root)
        self.knowledge_window.withdraw()
        self.knowledge_window.title(f"Knowledge — {name}")
        fit_window(self.knowledge_window, 770, 570)
        self.knowledge_window.protocol("WM_DELETE_WINDOW", self.knowledge_window.withdraw)
        self.knowledge = KnowledgePanel(self.knowledge_window, config, on_status=self._knowledge_status)
        self.knowledge.pack(fill="both", expand=True)
        if hasattr(self, "screen"):
            self.screen.hide()
            self.screen.clear_preview()
            self.screen.config, self.screen.state = config, self.state
        else:
            self.screen = ScreenWindow(self.root, config, self.state, preview=True)
        self.workspace = WorkspaceWindow(self.root, config, self.state)
        self.apps = AppWindow(self.root, config, self.screen)
        self.use_knowledge.set(False)
        self._set_draft(self.settings.draft(name))
        self._restore_visibility()
        self.new_chat()
        if self.settings_window and self.settings_window.window.winfo_exists():
            self.settings_window.window.withdraw()

    def _knowledge_status(self, info):
        self.knowledge_status.set(f"{info['document_count']} documents" if info["indexed_root"] else "Choose a folder in Knowledge")
        if info["status"] == "syncing":
            self.knowledge_status.set("Knowledge syncing")
        self._summary()

    def _summary(self):
        self.tools_summary.set(f"{self.model}   ·   {search_status(self.config)}   ·   {self.knowledge_status.get()}")

    def _project_selected(self, _event):
        name = self.project.get()
        if self._busy() or self.screen.cancel or any(w.cancel or w.preview for w in (self.workspace, self.apps)):
            self.project.set(self.config.project)
            self.notice.set("Finish or stop current work before switching projects.")
            return
        if name == "Add project…":
            name = simpledialog.askstring("New project", "Project name", parent=self.root)
        name = (name or "").strip()
        if not name or name == self.config.project or name == "Add project…":
            self.project.set(self.config.project)
            return
        if len(name) > 40 or any(ord(c) < 32 for c in name):
            self.project.set(self.config.project)
            self.notice.set("Use a project name of up to 40 characters.")
            return
        self.save_draft()
        self._open_project(name)
        self.settings.set("project", name)

    def _refresh_tasks(self):
        self.rows = list(reversed(self.state.list_tasks()))
        values = [NEW] + [f"{row['goal'][:78]}  ·  {row['status'].capitalize()}" for row in self.rows]
        self.history.configure(values=values)
        self.history.current(next((i for i, row in enumerate(self.rows, 1) if row["id"] == self.task), 0))

    def _task_selected(self, _event):
        index = self.history.current() - 1
        self._load_task(self.rows[index]["id"] if index >= 0 else None)

    def _load_task(self, task):
        if self._busy():
            self._refresh_tasks()
            return
        if self.voice and self.voice.wake_info()[0]:
            self.voice.set_wake()
            self.notice.set("Wake word paused. Enable it in Settings for this conversation.")
        self.task = task
        self.last_reply, self.links = "", []
        self.response_start = None
        self._refresh_tasks()
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", "end")
        if task is None:
            self.transcript.insert("end", "Start a conversation\n", "intro")
            self.transcript.insert("end", "Type a message or select Talk to use your microphone.\n", "hint")
            self.transcript.insert("end", "Use knowledge to ask about indexed files, or choose Screen to review a capture.\n", "hint")
        else:
            for turn in self.state.history(task):
                self.transcript.insert("end", "You\n", "speaker")
                self.transcript.insert("end", turn["user_text"] + "\n", "user")
                self.transcript.insert("end", "Jarvis\n", "speaker")
                self.transcript.insert("end", turn["final_text"] + "\n\n")
                self.last_reply = turn["final_text"]
                self.links = restore_links(turn["links"])
        self.transcript.configure(state="disabled")
        self.transcript.see("end")
        self._controls()

    def new_chat(self):
        if not self._busy():
            self.notice.set("")
            self._load_task(None)
            self.composer.focus_set()

    def _create_task(self, title):
        existing = next((r for r in self.rows if r["id"] == self.task), None)
        if existing is None or existing["status"] in {"completed", "canceled"}:
            if existing is not None:
                self._load_task(None)
            self.task = self.state.create(ROLES[self.role.get()], title)
            self.transcript.configure(state="normal")
            self.transcript.delete("1.0", "end")
            self.transcript.configure(state="disabled")
            self._refresh_tasks()
        return self.task

    def _draft(self):
        return self.composer.get("1.0", "end-1c")

    def _set_draft(self, value):
        self.composer.delete("1.0", "end")
        self.composer.insert("1.0", value)
        self.composer.edit_modified(False)

    def _draft_changed(self, _event):
        if not self.composer.edit_modified():
            return
        self.composer.edit_modified(False)
        if self.draft_timer is not None:
            self.root.after_cancel(self.draft_timer)
        self.draft_timer = self.root.after(250, self.save_draft)
        self._controls()

    def save_draft(self):
        if self.draft_timer is not None:
            self.root.after_cancel(self.draft_timer)
            self.draft_timer = None
        self.settings.store_draft(self.config.project, self._draft())

    def _restore_visibility(self):
        if self.settings.draft(self.config.project, failed=True):
            self.retry_button.pack(side="left")
        else:
            self.retry_button.pack_forget()

    def _restore_failed(self):
        failed = self.settings.draft(self.config.project, failed=True)
        if failed:
            current = self._draft()
            self._set_draft(f"{failed}\n\n{current}".rstrip() if current else failed)
            self.settings.store_draft(self.config.project, "", failed=True)
            self.save_draft()
            self._restore_visibility()
            self._controls()
            self.composer.focus_set()

    @staticmethod
    def _focus_next(event):
        event.widget.tk_focusNext().focus_set()
        return "break"

    @staticmethod
    def _focus_previous(event):
        event.widget.tk_focusPrev().focus_set()
        return "break"

    def _send_key(self, _event):
        self.send()
        return "break"

    def _busy(self):
        return self.turn is not None or self.voice_busy

    def _controls(self):
        busy = self._busy()
        self.send_button.state(["!disabled" if not busy and self._draft().strip() else "disabled"])
        self.stop_button.state(["!disabled" if busy else "disabled"])
        self.copy_button.state(["!disabled" if self.last_reply else "disabled"])
        self.sources_button.configure(text=f"Sources ({len(self.links)})" if self.links else "Sources")
        self.sources_button.state(["!disabled" if self.links else "disabled"])
        self.history.configure(state="disabled" if busy else "readonly")
        self.projects.configure(state="disabled" if busy else "readonly")
        self.new_button.state(["disabled" if busy else "!disabled"])
        self.talk.state(["disabled" if self.turn else "!disabled"])
        active = any(r["id"] == self.task and r["status"] == "active" for r in self.rows)
        self.complete_button.state(["!disabled" if active and not busy else "disabled"])

    def _insert(self, text, tag=()):
        follow = self.transcript.yview()[1] >= 0.997
        self.transcript.configure(state="normal")
        self.transcript.insert("end", text, tag)
        self.transcript.configure(state="disabled")
        if follow:
            self.transcript.see("end")

    def _begin_reply(self, prompt):
        self._insert("You\n", "speaker")
        self._insert(prompt, "user")
        self._insert("\n")
        self._insert("Jarvis\n", "speaker")
        self.response_start = self.transcript.index("end-1c")
        self.last_reply, self.links = "", []
        self.transcript.see("end")

    def _replace_reply(self, answer):
        follow = self.transcript.yview()[1] >= 0.997
        self.transcript.configure(state="normal")
        self.transcript.replace(self.response_start, "end-1c", answer)
        self.transcript.configure(state="disabled")
        if follow:
            self.transcript.see("end")

    def send(self):
        prompt = self._draft()
        if self._busy() or not prompt.strip():
            return
        capture = INTENT.match(prompt)
        if capture:
            self.screen.question.set(prompt[capture.end():].strip() or DEFAULT_QUESTION)
            self.open_screen()
            return
        evidence = prompt.strip() if self.use_knowledge.get() else None
        if evidence and self.search.get() == "Search the web":
            self.notice.set("Choose Automatic or Offline to ask about your knowledge folder.")
            return
        try:
            task = self._create_task(" ".join(prompt.split())[:74])
        except (JarvisError, sqlite3.Error) as exc:
            self.notice.set(str(exc))
            return
        if self.voice:
            self.voice.set_wake()
        self._begin_reply(prompt)
        self.turn = DesktopTurn(self.turns, task, prompt, online=SEARCH[self.search.get()], evidence_query=evidence)
        self._set_draft("")
        # Keep the submitted text recoverable if the app exits before the worker finishes.
        self.settings.store_draft(self.config.project, prompt, failed=True)
        self.save_draft()
        self.notice.set("")
        self.activity.set("Preparing · mic off")
        self._controls()

    def _text_update(self):
        turn = self.turn
        phase, delta, done = turn.drain()
        if not turn.cancel.is_set():
            self.activity.set(f"{phase} · mic off")
            if delta:
                self._insert(delta)
        if not done:
            return
        result = turn.result
        canceled = turn.cancel.is_set() or getattr(result, "canceled", False)
        incomplete = (not isinstance(result, Receipt) and not getattr(result, "usable", False)
                      or getattr(result, "answer_status", "") == "unavailable")
        if canceled:
            self.notice.set("Canceled. Any actions already completed are kept.")
        elif turn.error:
            if "local model server" in turn.error or "connection" in turn.error.lower():
                self.notice.set("The local model didn’t answer. Start it, then use Settings → Check model and resend.")
                self.model = "Model unavailable"
                self._summary()
            elif "BRAVE_SEARCH_API_KEY" in turn.error:
                self.notice.set("Web search needs a Brave key. See Settings → Setup or choose Offline and resend.")
            else:
                self.notice.set(turn.error)
        elif getattr(result, "answer_status", "") == "unavailable":
            self.notice.set("Web evidence was unavailable. Check search setup or choose Offline and retry.")
        elif incomplete:
            self.notice.set("The reply could not be completed. Check Settings or retry in Offline mode.")
        if canceled or turn.error or incomplete:
            if not self._draft():
                self._set_draft(turn.prompt)
                self.save_draft()
                self.settings.store_draft(self.config.project, "", failed=True)
        else:
            self.settings.store_draft(self.config.project, "", failed=True)
        if not canceled:
            self.links = turn.links
            if result is not None and not isinstance(result, Receipt):
                self._replace_reply(result.text)
                self.last_reply = result.text
            elif isinstance(result, Receipt):
                self.last_reply = self.transcript.get(self.response_start, "end-1c")
        self._insert("\n\n")
        self.turn = None
        self.activity.set("Canceled · mic off" if canceled else "Error · mic off" if turn.error or incomplete else "Ready · mic off")
        self._restore_visibility()
        self._controls()

    def complete(self):
        if self._busy() or not self.task:
            return
        if not messagebox.askyesno("Complete conversation", "Mark this objective complete and keep its history?",
                                   parent=self.root):
            return
        try:
            result = self.state.complete(self.task)
            self._refresh_tasks()
            self.notice.set("Objective completed. A fresh sprint is ready." if result["reset"] else "Objective completed.")
            self._controls()
        except (JarvisError, sqlite3.Error) as exc:
            self.notice.set(str(exc))

    def copy(self):
        if self.last_reply:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.last_reply)
            self.notice.set("Reply copied.")

    def _search_changed(self, _event=None):
        self.settings.set("search", self.search.get())

    def show(self):
        self.root.deiconify()
        self.root.lift()
        self.composer.focus_set()

    def hide(self):
        if not self.tray_available:
            self.close()
            return
        self.save_draft()
        self.root.withdraw()

    def open_knowledge(self):
        self.knowledge_window.deiconify()
        self.knowledge_window.lift()
        self.knowledge.pick.focus_set()

    def open_screen(self):
        self.screen.show()

    def open_workspace(self):
        self.workspace.show()

    def open_apps(self):
        self.apps.show()

    def open_settings(self):
        if self.settings_window is None or not self.settings_window.window.winfo_exists():
            self.settings_window = SettingsWindow(self)
        self.settings_window.show()

    def check_connection(self):
        self.model = "Checking model"
        self._summary()
        runtime = self.turns.runtime
        backend = self.config.backend
        Thread(target=lambda: self.events.put(("model", check_model(runtime, backend))),
               name="jarvis-model-check", daemon=True).start()

    def _ensure_voice(self):
        if self.voice is None:
            options = self.config.voice.copy()
            for field in ("input_device", "output_device"):
                if field in self.settings.values:
                    options[field] = self.settings.get(field)
            self.voice = self.make_voice(replace(self.config, voice=options), self.turns)
        return self.voice

    def update_audio(self, options):
        if self._busy():
            raise JarvisError("Stop the current turn before changing audio devices.")
        if self.voice:
            self.voice.close()
            self.voice = self.voice_previous = None
        self.settings.update(options)

    def toggle_wake(self, enabled):
        if self._busy():
            raise JarvisError("Stop the current turn before changing wake detection.")
        voice = self._ensure_voice()
        voice.set_wake(self._create_task("Voice conversation") if enabled else None)

    def _press(self, source):
        if self.turn or self.held:
            return
        try:
            voice = self._ensure_voice()
            if self.voice_busy:
                voice.stop(background=True)
            online = SEARCH[self.search.get()]
            self.held = voice.start(self._create_task("Voice conversation"),
                                    offline=online is False, online=online)
            self.hold_source = source
            self.voice_busy = True
            self.voice_pending = None
            self.voice_previous = None
            self.notice.set("")
            self.talk.configure(text="Finish recording")
            self._controls()
        except (JarvisError, OSError, ValueError, sqlite3.Error) as exc:
            self.notice.set(str(exc))

    def _release(self, source):
        if self.hold_source == source:
            self.voice.release(self.held)
            self.held = self.hold_source = None
            self.talk.configure(text="Talk")

    def toggle_talk(self):
        if self.held:
            self._release(self.hold_source)
        else:
            self._press("button")

    def stop(self):
        if self.turn:
            self.turn.cancel.set()
            self.activity.set("Canceling · mic off")
        if self.voice and (self.voice_busy or self.voice.wake_info()[0]):
            self.held = self.hold_source = None
            self.talk.configure(text="Talk")
            self.voice.set_wake()
            self.voice.stop(background=True)
        if self.screen.cancel:
            self.screen.cancel_current()
        for window in (self.workspace, self.apps):
            if window.cancel:
                window.stop()

    def _voice_update(self):
        voice = self.voice
        if voice is None:
            return
        ident, phase, detail, prompt, reply = now = voice.snapshot()
        enabled, wake_status, microphone = voice.wake_info()
        if not self.turn and (now != self.voice_previous or enabled or microphone or self.voice_busy):
            label = "Listening" if phase == "Recording" or microphone and not self.voice_busy else phase
            self.activity.set(f"{label} · mic {'on' if microphone else 'off'}")
        self.icon.status = (self.activity.get(), microphone)
        if self.settings_window and self.settings_window.window.winfo_exists():
            self.settings_window.wake.set(enabled)
        if now != self.voice_previous:
            self.voice_busy = phase not in TERMINAL
            if prompt and ident != self.voice_pending:
                self._begin_reply(prompt)
                self.voice_pending = ident
            if reply and self.voice_pending == ident:
                previous = self.voice_previous[4] if self.voice_previous and self.voice_previous[0] == ident else ""
                if reply.startswith(previous):
                    self._insert(reply[len(previous):])
                else:
                    self._replace_reply(reply)
                self.last_reply = reply
            if detail:
                self.notice.set(detail)
            if phase in TERMINAL and self.held:
                self.held = self.hold_source = None
                self.talk.configure(text="Talk")
            if phase in TERMINAL and self.voice_pending == ident and ident is not None:
                self._insert("\n\n")
            self.voice_previous = now
            self._controls()
        if enabled and not self.voice_busy and wake_status not in {
            "Wake word on", "Listening for Hey Jarvis",
        }:
            self.notice.set(wake_status)

    def export(self):
        self.show()
        if self.exporting:
            return
        path = filedialog.askopenfilename(parent=self.root, title="Choose an approved specification",
                                           filetypes=[("Specification JSON", "*.json")])
        if not path:
            return
        self.exporting = True
        config = self.config

        def work():
            try:
                self.events.put(("export", f"Antigravity export saved to {export_spec(config, path)}"))
            except (JarvisError, OSError, ValueError) as exc:
                self.events.put(("export", str(exc)))

        Thread(target=work, name="jarvis-spec-export", daemon=True).start()

    def _list_window(self, title, rows, open_row, empty):
        window = tk.Toplevel(self.root)
        window.title(f"{title} — {self.config.project}")
        fit_window(window, 650, 365)
        panel = ttk.Frame(window, padding=16)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text=title, style="Heading.TLabel").pack(anchor="w", pady=(0, 6))
        box = tk.Listbox(panel, height=6, exportselection=False)
        scroll = ttk.Scrollbar(panel, orient="horizontal", command=box.xview)
        box.configure(xscrollcommand=scroll.set)
        box.pack(fill="both", expand=True)
        scroll.pack(fill="x")
        for label, _ in rows:
            box.insert("end", label)
        if not rows:
            box.insert("end", empty)

        def use(_event=None):
            selected = box.curselection()
            if rows and selected:
                try:
                    open_row(rows[selected[0]][1])
                except (OSError, ValueError) as exc:
                    messagebox.showerror(title, str(exc), parent=window)

        ttk.Button(panel, text="Open selected", command=use, state="normal" if rows else "disabled").pack(anchor="e", pady=(8, 0))
        box.bind("<Return>", use)
        box.bind("<Double-1>", use)
        if rows:
            box.selection_set(0)
        box.focus_set()

    @staticmethod
    def open_link(link):
        if isinstance(link.target, Path):
            if not link.target.is_file():
                raise OSError("The document moved or is unavailable. Sync Knowledge and try again.")
            page = link.location.lower().removeprefix("page ")
            if link.target.suffix.lower() == ".pdf" and page.isdecimal():
                if webbrowser.open(f"{link.target.as_uri()}#page={page}"):
                    return
            open_document(link.target)
        elif not webbrowser.open(link.target):
            raise OSError("Windows could not open the browser. Copy the link from the answer.")

    def open_sources(self):
        self._list_window("Sources", [(link.label, link) for link in self.links], self.open_link,
                          "Sources will appear after a grounded answer.")

    def open_artifacts(self):
        flow = ToolFlow(self.config, self.state, self.turns.runtime)
        folders = [flow.draft_root, self.config.config_dir / "docs" / "specs"]
        rows = []
        for folder in folders:
            if folder.is_dir():
                base = folder.resolve()
                rows.extend((p.name, p.resolve()) for p in sorted(folder.iterdir()) if p.is_file()
                            and p.resolve().is_relative_to(base) and not p.name.startswith("."))
        self._list_window("Saved artifacts", rows, open_document,
                          "Ask Jarvis to save a draft, or export an approved specification from Settings.")

    def poll(self):
        actions = {"show": self.show, "press": lambda: self._press("global"),
                   "release": lambda: self._release("global"), "cancel": self.stop,
                   "knowledge": self.open_knowledge, "export": self.export, "quit": self.close}
        for _ in range(40):
            try:
                event, value = self.events.get_nowait()
            except Empty:
                break
            if event in actions:
                actions[event]()
                if event == "quit":
                    return
            elif event == "shortcut":
                self.voice_shortcut = value or "Unavailable · use Talk"
            elif event == "tray_error":
                self.tray_available = False
                self.notice.set(value)
            elif event == "model":
                self.model = value
                self._summary()
                if self.settings_window and self.settings_window.window.winfo_exists():
                    self.settings_window.connection.set(value)
                if not self.settings.get("setup_seen", False):
                    self.settings.set("setup_seen", True)
                    self.open_settings()
            elif event == "export":
                self.exporting = False
                self.notice.set(value)
        if self.turn:
            self._text_update()
        self._voice_update()
        if not self.voice:
            self.icon.status = (self.activity.get(), False)
        self.poll_id = self.root.after(30 if self._busy() else 45, self.poll)

    def close(self):
        self.save_draft()
        self.stop()
        self.root.after_cancel(self.poll_id)
        if self.voice:
            self.voice.close()
        self.icon.close()
        self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--knowledge", action="store_true", help="Open the Knowledge panel at launch")
    args = parser.parse_args(argv)
    folder = Path(__file__).resolve().parent.parent
    local = folder / "jarvis.local.toml"
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    root.withdraw()
    try:
        dpi = ctypes.windll.user32.GetDpiForSystem()
        if dpi:
            root.tk.call("tk", "scaling", dpi / 72)
    except (AttributeError, OSError):
        pass
    try:
        config = Config.load(args.config or (local if local.is_file() else folder / "jarvis.toml"))
        desktop = DesktopApp(root, config)
        if not args.config:
            project = desktop.settings.get("project")
            if project and project != config.project and project in desktop.state.list_projects():
                desktop._open_project(project)
        if args.knowledge:
            desktop.open_knowledge()
        root.mainloop()
    except (JarvisError, OSError, ValueError, KeyError, sqlite3.Error, tk.TclError) as exc:
        logging.getLogger(__name__).error("Jarvis could not launch: %s", exc)
        messagebox.showerror("Jarvis", str(exc), parent=root)
        root.destroy()
        return 1
    return 0
