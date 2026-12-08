"""Standalone Knowledge window and entry point for a future Windows tray app."""

import argparse
import sqlite3
import tkinter as tk
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from .config import Config, JarvisError
from .core import section_evidence
from .knowledge import Knowledge
from .knowledge_watch import KnowledgeSync
from .review_desktop import AppWindow, WorkspaceWindow
from .screen_desktop import ScreenWindow
from .state import State


class KnowledgePanel(ttk.Frame):
    def __init__(self, parent, config, *, on_status=None):
        super().__init__(parent, padding=20)
        self.state = State(config.state_dir / "jarvis.sqlite3", config.project)
        self.knowledge = Knowledge(self.state)
        self.worker = KnowledgeSync(self.knowledge, config.knowledge_root)
        self.info = self.knowledge.status(config.knowledge_root)
        self.on_status = on_status
        self.search_revision = 0
        self.search_events = SimpleQueue()
        self.summary = tk.StringVar(master=self)
        self.folder = tk.StringVar(master=self)
        self.active = tk.StringVar(master=self)
        self.status = tk.StringVar(master=self)
        self.query = tk.StringVar(master=self)
        self.searched = None
        self.after_id = None
        self._build(config.project)
        self._show_status(self.info)
        self.bind("<Destroy>", self._destroyed, add=True)
        self.worker.start()
        self._poll()

    def _build(self, project):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(6, weight=1)
        ttk.Label(self, text="Knowledge", font=("Segoe UI", 20, "bold")).grid(sticky="w")
        ttk.Label(self, text=f"Project: {project}", font=("Segoe UI", 10)).grid(sticky="w", pady=(2, 14))

        source = ttk.LabelFrame(self, text="Reference folder", padding=12)
        source.grid(sticky="ew")
        source.columnconfigure(0, weight=1)
        ttk.Label(source, textvariable=self.folder, wraplength=650).grid(columnspan=3, sticky="w")
        ttk.Label(source, textvariable=self.active, wraplength=650).grid(columnspan=3, sticky="w")
        ttk.Label(source, textvariable=self.summary).grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.pick = ttk.Button(source, text="Choose folder…", command=self._pick_folder)
        self.pick.grid(row=2, column=1, padx=(8, 6), pady=(8, 0))
        self.sync_button = ttk.Button(source, text="Sync now", command=self._sync)
        self.sync_button.grid(row=2, column=2, pady=(8, 0))
        ttk.Label(self, textvariable=self.status, wraplength=690).grid(sticky="w", pady=(8, 10))

        self.issues = ScrolledText(self, height=4, wrap="word", font=("Segoe UI", 10), state="disabled")
        self.issues.grid(row=4, sticky="ew", pady=(0, 10))
        self.issues.grid_remove()
        search = ttk.Frame(self)
        search.grid(row=5, sticky="ew", pady=(0, 8))
        search.columnconfigure(1, weight=1)
        ttk.Label(search, text="Search knowledge").grid(row=0, column=0, padx=(0, 8))
        field = ttk.Entry(search, textvariable=self.query)
        field.grid(row=0, column=1, sticky="ew")
        field.bind("<Return>", self._search)
        ttk.Button(search, text="Search", command=self._search).grid(row=0, column=2, padx=(8, 0))
        self.results = ScrolledText(self, height=12, wrap="word", font=("Segoe UI", 11), state="disabled")
        self.results.tag_configure("citation", font=("Segoe UI", 10, "bold"))
        self.results.grid(row=6, sticky="nsew")

    def _pick_folder(self):
        selected = self.info["selected_root"]
        options = {"initialdir": selected} if selected else {}
        folder = filedialog.askdirectory(parent=self.winfo_toplevel(), title="Choose a Jarvis reference folder",
                                         mustexist=True, **options)
        if folder:
            self._sync(Path(folder))

    def _sync(self, folder=None):
        self._show_sync(str(folder or self.info["selected_root"]))
        self.worker.request(folder)

    def _show_sync(self, folder):
        self.folder.set(folder)
        self.status.set("Syncing folder…")
        self.pick.state(["disabled"])
        self.sync_button.state(["disabled"])
        if self.on_status:
            self.on_status(self.info | {"status": "syncing"})

    def _show_status(self, info):
        self.info = info
        selected, indexed = info["selected_root"], info["indexed_root"]
        self.folder.set(selected or "No folder selected")
        self.active.set(f"Search currently uses {indexed}" if indexed and indexed != selected else "")
        when = (datetime.fromisoformat(info["last_success"]).astimezone().strftime("%Y-%m-%d %H:%M:%S")
                if info["last_success"] else "Never")
        self.summary.set(f"Indexed documents: {info['document_count']}    Last successful sync: {when}")
        status = info["detail"] or {
            "ready": "Up to date",
            "warnings": f"Sync complete with {len(info['issues'])} file issue(s).",
            "idle": "Choose a folder to start indexing.",
        }.get(info["status"], info["status"])
        self.status.set(" ".join(filter(None, (status, info.get("watch_message")))))
        self.pick.state(["!disabled"])
        self.sync_button.state(["!disabled" if selected else "disabled"])
        self._clear(self.issues)
        self.issues.insert("end", "\n".join(f"{issue['path']} · {issue['detail']}" for issue in info["issues"]))
        self.issues.configure(state="disabled")
        if info["issues"]:
            self.issues.grid()
        else:
            self.issues.grid_remove()
        if self.searched is not None:
            self._search()
        if self.on_status:
            self.on_status(info)

    def _search(self, event=None):
        self.searched = self.query.get().strip() or None
        self.search_revision += 1
        revision, query = self.search_revision, self.searched
        self._render_results({}, "Searching indexed documents…" if query else "")
        if not query:
            return

        def search():
            try:
                with self.state.transaction("BEGIN") as db:
                    results = section_evidence(self.knowledge.search(db, query, limit=10))
                self.search_events.put((revision, results, "" if results else "No matching passages."))
            except sqlite3.Error:
                self.search_events.put((revision, {}, "Search is temporarily unavailable. Try again in a moment."))

        Thread(target=search, name="jarvis-knowledge-search", daemon=True).start()

    def _render_results(self, results, message):
        self._clear(self.results)
        if message:
            self.results.insert("end", message)
        for item in results.values():
            location = item.get("location")
            if location is None:
                first, last = item["lines"]
                location = f"line {first}" if first == last else f"lines {first}–{last}"
            labels = [item["path"], item["section"]]
            if location.casefold() != item["section"].casefold():
                labels.append(location)
            citation = " · ".join(labels)
            self.results.insert("end", f"{citation}\n", "citation")
            self.results.insert("end", f"{item['text']}\n\n")
        self.results.configure(state="disabled")

    @staticmethod
    def _clear(widget):
        widget.configure(state="normal")
        widget.delete("1.0", "end")

    def _poll(self):
        while not self.search_events.empty():
            revision, results, message = self.search_events.get_nowait()
            if revision == self.search_revision:
                self._render_results(results, message)
        try:
            while True:
                event, value = self.worker.events.get_nowait()
                if event == "syncing":
                    self._show_sync(value)
                elif event == "error":
                    self._show_status(self.info | {"status": "retrying", "detail": f"Sync will retry. {value}"})
                else:
                    self._show_status(value)
        except Empty:
            self.after_id = self.after(100, self._poll)

    def _destroyed(self, event):
        if event.widget is self:
            if self.after_id is not None:
                self.after_cancel(self.after_id)
            self.worker.close()


def open_knowledge_window(parent, config):
    """Open the Knowledge window from an existing Tk desktop or tray UI."""
    window = tk.Toplevel(parent)
    try:
        _mount(window, config)
    except BaseException:
        window.destroy()
        raise
    return window


def _mount(window, config):
    window.title("Jarvis — Knowledge")
    window.geometry("760x610")
    window.minsize(695, 490)
    panel = KnowledgePanel(window, config)
    panel.pack(fill="both", expand=True)
    screenshots = ScreenWindow(window, config, panel.state)
    workspace = WorkspaceWindow(window, config, panel.state)
    apps = AppWindow(window, config, screenshots)
    actions = ttk.Frame(panel)
    actions.grid(row=0, column=0, sticky="e")
    for label, command in (("Workspace", workspace.show), ("Windows apps", apps.show),
                           ("Screenshot", screenshots.show)):
        ttk.Button(actions, text=label, command=command).pack(side="left", padx=(6, 0))


def main(argv=None):
    cli = argparse.ArgumentParser(description="Open the Jarvis Knowledge desktop window.")
    cli.add_argument("--config", type=Path, help="Project configuration to open.")
    args = cli.parse_args(argv)
    project_dir = Path(__file__).resolve().parent.parent
    local = project_dir / "jarvis.local.toml"
    root = tk.Tk()
    root.withdraw()
    try:
        config = Config.load(args.config or (local if local.is_file() else project_dir / "jarvis.toml"))
        _mount(root, config)
        root.deiconify()
        root.mainloop()
    except (JarvisError, OSError, ValueError, KeyError, sqlite3.Error) as exc:
        messagebox.showerror("Jarvis — Knowledge", str(exc), parent=root)
        root.destroy()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
