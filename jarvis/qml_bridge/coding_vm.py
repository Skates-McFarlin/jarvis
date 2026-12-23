"""The one coding agent of the desktop window: its session, undo, approval rules, and what it is connected to."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Callable

from PySide6.QtCore import Property, QObject, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtQml import QmlElement, QmlSingleton

from ..agent_session import list_agent_sessions, load_agent_session
from ..agent_steps import rule_label
from ..app_context import ShellContext
from ..config import JarvisError
from ..mcp_client import McpManager
from ..mcp_config import mcp_limits
from ..tool_schema import ToolError
from .app_state import format_relative_time
from .artifact_vm import diff_text

QML_IMPORT_NAME = "Jarvis.Bridge"
QML_IMPORT_MAJOR_VERSION = 1

TAB = "agent"
MODES = ("plan", "ask", "auto_edit")
EXTENSION_DIR = Path(__file__).resolve().parents[2] / "extension"
REFRESH_MS = 2000
SESSIONS_SHOWN = 12
TABS_TIMEOUT = 5.0


@QmlElement
@QmlSingleton
class CodingVM(QObject):
    """Owns the coding agent that Code mode in the chat runs, and lists its connections for the Coding agent panel.

    The agent keeps its messages, edits, approval rules and background processes between turns. It belongs to one
    chat and one project folder, and closes when either changes. Its folder and permission mode are in WorkspaceVM.
    """

    changed = Signal()  # the session: folder, mode, edits, rules, running
    connectionsChanged = Signal()  # MCP servers, Chrome, saved sessions
    processesChanged = Signal()
    pageErrorsChanged = Signal()
    diffRequested = Signal(str, str)  # title, text
    windowRequested = Signal()
    _consoleReported = Signal(object)
    _agentReady = Signal(str, object)
    _workDone = Signal(object)

    def __init__(self, context: ShellContext | None = None, app_state: Any | None = None, chat_vm: Any | None = None,
                 workspace_vm: Any | None = None, composer_vm: Any | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._context, self._app_state = context, app_state
        self._chat_vm, self._workspace_vm, self._composer_vm = chat_vm, workspace_vm, composer_vm
        self._agent: Any | None = None
        self._agent_key: tuple[int, str] | None = None
        # The chat and folder of each turn that is running.
        self._turns: dict[str, tuple[int, str]] = {}
        # A saved session the next message continues, with the chat it was opened in.
        self._resume: dict[str, Any] | None = None
        # Console errors sent from Chrome, which go with the next message.
        self._page_errors: dict[str, Any] | None = None
        self._diffs: dict[str, tuple[int, dict[str, Any] | None]] = {}
        self._files: list[dict[str, Any]] = []
        self._sessions: list[dict[str, Any]] = []
        self._processes: list[dict[str, Any]] = []
        self._servers: list[dict[str, Any]] = []
        self._server_errors: dict[str, str] = {}
        self._found_tools: dict[str, list[dict[str, Any]]] = {}
        self._mcp_error = ""
        self._mcp_checking = False
        self._tab_count = -1
        self._chrome_live = False
        self._agentReady.connect(self._take_agent)
        self._workDone.connect(self._finish_work)
        self._consoleReported.connect(self._take_console_report)
        if self._bridge is not None:
            self._bridge.on_console_report = self._consoleReported.emit  # Called on the bridge's thread.

        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self._refresh_live)
        if app_state is not None:
            app_state.drawerOpenChanged.connect(self._on_panel_shown)
            app_state.activeWorkspaceTabChanged.connect(self._on_panel_shown)
        if chat_vm is not None:
            chat_vm.activeTaskIdChanged.connect(self._on_chat_changed)
            chat_vm.conversationDeleted.connect(self._on_conversation_deleted)
        if workspace_vm is not None:
            workspace_vm.codeEditChanged.connect(self._on_folder_changed)
        if composer_vm is not None:
            composer_vm.planModeChanged.connect(self.changed.emit)
            composer_vm.set_coding_vm(self)
        if context is not None:
            context.adapter.tool_progress.connect(self._on_tool_progress)
            for ended in (context.adapter.run_completed, context.adapter.run_canceled, context.adapter.run_error):
                ended.connect(self._on_run_ended)

    # -- The session -------------------------------------------------------

    @Property(bool, notify=changed)
    def running(self) -> bool:
        return bool(self._turns)

    @Property(bool, notify=changed)
    def hasSession(self) -> bool:
        return self._agent is not None or self._resume is not None

    @Property(str, notify=changed)
    def permissionMode(self) -> str:
        """The mode of the next turn. A chat in plan mode only reads, whatever is chosen for coding."""
        if self._composer_vm is not None and self._composer_vm.planMode:
            return "plan"
        return self._workspace_vm.codePermissionMode if self._workspace_vm is not None else "ask"

    @Property(bool, notify=changed)
    def canUndo(self) -> bool:
        return self._agent is not None and not self._turns and bool(self._agent.workspace.checkpoints)

    @Property("QVariantList", notify=changed)
    def changedFiles(self) -> list[dict[str, Any]]:
        """Each file this session changed, with the difference from before its first edit."""
        return list(self._files)

    @Property("QVariantList", notify=changed)
    def rules(self) -> list[dict[str, str]]:
        rules = sorted(self._agent.always_allow.copy()) if self._agent is not None else []
        return [{"id": rule, "label": rule_label(rule)} for rule in rules]

    @Slot(str)
    def setPermissionMode(self, mode: str) -> None:
        if mode not in MODES or self._refuse_while_running():
            return
        if mode != "plan" and self._composer_vm is not None and self._composer_vm.planMode:
            self._composer_vm.setPlanMode(False)
        self._workspace_vm.setCodePermissionMode(mode)

    @property
    def folder(self) -> str:
        """The project folder, or an empty string when none is chosen or it is gone."""
        folder = self._workspace_vm.codeFolder if self._workspace_vm is not None else ""
        return folder if folder and Path(folder).is_dir() else ""

    @Slot()
    def chooseFolder(self) -> None:
        if not self._refuse_while_running():
            self._workspace_vm.chooseCodeFolder()

    @Slot()
    def startCoding(self) -> None:
        """Turn on Code mode, which asks for a folder when none is chosen, and put the cursor in the message box."""
        self._composer_vm.setCodeMode(True)
        self._composer_vm.focusRequested.emit()

    @Slot()
    def startChromeInspection(self) -> None:
        """Draft a request about the open Chrome tab, or show how to connect Chrome."""
        if self._bridge is None or not self._bridge.dev_bridge.is_connected():
            self._app_state.showWorkspaceTab(TAB)
            return
        self._composer_vm.setCodeMode(True)
        self._composer_vm.draft("Inspect the active Chrome tab and tell me about any problems.")

    def submit(self, task_id: int, prompt: str, turn_id: str, runtime_mode: str) -> None:
        """Run one chat message through the coding agent of this chat and folder."""
        key = (task_id, self.folder)
        if self._agent_key != key:
            self._close_agent()
        resume, self._resume = self._resume, None
        page_errors, self._page_errors = self._page_errors, None
        self.pageErrorsChanged.emit()
        self._turns[turn_id] = key
        self._context.adapter.submit_coding_agent(
            self._context.config, self._context.state, self._context.runtime, Path(key[1]), prompt,
            permission_mode=self.permissionMode, mode=runtime_mode,
            bridge_server=getattr(self._context, "bridge_server", None), existing_agent=self._agent, keep_alive=True,
            surface_kind="chat", task_id=task_id, auto_save_session=True, turn_id=turn_id,
            resume_session=resume["session_id"] if resume is not None and self._agent is None else "",
            page_errors=page_errors,
            on_agent=lambda agent: self._agentReady.emit(turn_id, agent))
        self.changed.emit()

    @Slot(str, object)
    def _take_agent(self, turn_id: str, agent: Any) -> None:
        key = self._turns.get(turn_id)
        if key is None:  # The window closed or the chat was deleted meanwhile.
            self._close(agent)
            return
        self._agent, self._agent_key = agent, key
        self.changed.emit()

    @Slot(object)
    def _on_tool_progress(self, event: Any) -> None:
        if event.turn_id in self._turns and event.status != "running":
            self._session_changed()

    @Slot(object)
    def _on_run_ended(self, event: Any) -> None:
        if self._turns.pop(event.turn_id, None) is not None:
            self._session_changed()
            if self._panel_shown():
                self.refresh()

    def _session_changed(self) -> None:
        checkpoints = list(self._agent.workspace.checkpoints) if self._agent is not None else []
        by_path: dict[str, list[Any]] = {}
        for checkpoint in checkpoints:
            by_path.setdefault(checkpoint.path, []).append(checkpoint)
        self._diffs = {path: found for path, found in self._diffs.items() if path in by_path}
        for path, edits in by_path.items():
            if self._diffs.get(path, (0,))[0] != len(edits):
                self._diffs[path] = (len(edits), self._file_row(path, edits))
        self._files = [row for path in by_path if (row := self._diffs[path][1]) is not None]
        self.changed.emit()

    @staticmethod
    def _file_row(path: str, edits: list[Any]) -> dict[str, Any] | None:
        before, after = edits[0].previous_bytes, edits[-1].new_bytes
        if before == after:
            return None
        texts = [(data or b"").decode("utf-8", "replace").replace("\r\n", "\n") for data in (before, after)]
        diff = diff_text({"path": path, "before": texts[0]}, texts[1])
        lines = diff.splitlines()[2:]
        return {"path": path, "diff": diff or "Only line endings changed.",
                "change": "new" if before is None else ("deleted" if after is None else ""),
                "stats": f"+{sum(line[:1] == '+' for line in lines)} −{sum(line[:1] == '-' for line in lines)}"}

    @Slot()
    def showDiff(self) -> None:
        """Open everything this session changed as one diff."""
        if not self._files:
            self._banner("This coding session has not changed any files.", "info")
            return
        self.diffRequested.emit("Changes in this session", "\n".join(row["diff"].rstrip("\n") for row in self._files))
        self._app_state.showWorkspaceTab("artifacts")

    # -- Console errors from Chrome ----------------------------------------

    @Property("QVariantMap", notify=pageErrorsChanged)
    def pageErrors(self) -> dict[str, Any]:
        """The console errors that go with the next message, or an empty map."""
        if self._page_errors is None:
            return {}
        errors, url = self._page_errors["errors"], self._page_errors["url"]
        return {"label": f"{len(errors)} console error{'' if len(errors) == 1 else 's'} · {QUrl(url).authority()}",
                "text": "\n".join([url, *errors])}

    @Slot(object)
    def _take_console_report(self, report: dict[str, Any]) -> None:
        """Keep a page's errors for the user's next message. Nothing is sent until the user sends it."""
        self._page_errors = report
        self._composer_vm.showCodeMode()
        if not self._composer_vm.text.strip():
            self._composer_vm.draft("Fix the console errors on this page.")
        self.pageErrorsChanged.emit()
        self.windowRequested.emit()

    @Slot()
    def clearPageErrors(self) -> None:
        self._page_errors = None
        self.pageErrorsChanged.emit()

    @Slot()
    def undoLastEdit(self) -> None:
        """Put back the file as it was before the agent's latest edit."""
        if self._refuse_while_running():
            return
        if not self.canUndo:
            self._banner("There is no edit to undo in this coding session.", "info")
            return
        try:
            undone = self._agent.workspace.undo_last_checkpoint()
        except (ToolError, JarvisError, OSError) as exc:
            self._banner(f"The edit could not be undone: {exc}", "warning")
        else:
            self._banner(f"Undid the last edit to {undone['path']}.", "info")
        # A failed undo also uses up its checkpoint.
        self._diffs.clear()
        self._session_changed()

    @Slot()
    def compactContext(self) -> None:
        """Shorten earlier tool results so a long session has room to go on."""
        if self._refuse_while_running():
            return
        if self._agent is None:
            self._banner("There is no coding session to compact yet.", "info")
            return
        count = self._agent.compact()
        self._banner(f"Shortened {count} earlier tool result{'' if count == 1 else 's'}." if count
                     else "The session is already short, so nothing was compacted.", "info")

    @Slot()
    def newSession(self) -> None:
        """Start again with an empty chat and a fresh agent. Files already written are kept."""
        if self._refuse_while_running():
            return
        self._close_agent()
        self._resume = None
        if self._chat_vm is not None and self._chat_vm.messageCount:
            self._chat_vm.startNewConversation()
        self.changed.emit()

    @Slot(str)
    def resumeSession(self, session_id: str) -> None:
        """Open a saved session's chat and folder. The next message continues it."""
        if self._context is None or self._refuse_while_running():
            return
        folder = self.folder
        try:
            data = load_agent_session(self._context.config.state_dir, session_id,
                                      workspace_root=Path(folder) if folder else None)
        except (ToolError, JarvisError) as exc:
            self._banner(str(exc), "warning")
            return
        root = str(data.get("workspace_root") or "")
        if not root or not Path(root).is_dir():
            self._banner(f"The project folder of this session is gone: {root}", "warning")
            return
        self._close_agent()
        self._resume = None
        self._workspace_vm.setCodeFolder(root)
        self._composer_vm.setCodeMode(True)
        task_id = data.get("task_id")
        if isinstance(task_id, int) and any(row["id"] == task_id for row in self._context.state.list_tasks()):
            self._chat_vm.openConversation(task_id)
        else:
            self._chat_vm.startNewConversation()
        self._resume = {"session_id": str(data["session_id"]), "root": self._workspace_vm.codeFolder,
                        "task": self._chat_vm.activeTaskId}
        self._banner(f"Your next message continues “{data.get('title') or 'Coding session'}”.", "info")
        self.changed.emit()

    @Slot()
    def resumeLastSession(self) -> None:
        self.resumeSession("last")

    @Slot(str)
    def copyResumeCommand(self, session_id: str) -> None:
        row = next((row for row in self._sessions if row["id"] == session_id), None)
        if row is not None:
            self._copy(f'python -m jarvis agent "{row["folder"]}" --resume {session_id}',
                       "Copied. Run it from the Jarvis folder.")

    @Slot(str)
    def removeRule(self, rule: str) -> None:
        if self._agent is not None:
            self._agent.always_allow.discard(rule)
            self.changed.emit()

    @Slot()
    def clearRules(self) -> None:
        if self._agent is not None:
            self._agent.always_allow.clear()
            self.changed.emit()

    def _refuse_while_running(self) -> bool:
        if self._turns:
            self._banner("Wait for the coding agent to finish, or stop it, then try again.", "warning")
        return bool(self._turns)

    @Slot()
    def _on_chat_changed(self) -> None:
        resume, chat = self._resume, self._chat_vm
        if resume is None or chat.activeTaskId == resume["task"]:
            return
        # Sending the first message saves the new chat, which is still the one the session was opened in.
        if resume["task"] != -1 or chat.messageCount:
            self._resume = None
            self.changed.emit()

    @Slot()
    def _on_folder_changed(self) -> None:
        if self._resume is not None and self._workspace_vm.codeFolder != self._resume["root"]:
            self._resume = None
        self.changed.emit()

    @Slot(int)
    def _on_conversation_deleted(self, task_id: int) -> None:
        if self._agent_key is not None and self._agent_key[0] == task_id:
            self._close_agent()
            self.changed.emit()

    def _close_agent(self) -> None:
        agent, self._agent, self._agent_key = self._agent, None, None
        self._diffs, self._files = {}, []
        self._close(agent)
        if self._processes:
            self._processes = []
            self.processesChanged.emit()

    @staticmethod
    def _close(agent: Any | None) -> None:
        if agent is not None:
            try:
                agent.close()
            except Exception:
                pass

    def shutdown(self) -> None:
        self._timer.stop()
        if self._bridge is not None:
            self._bridge.on_console_report = None
        self._turns.clear()
        self._close_agent()

    # -- Connections -------------------------------------------------------

    @Property("QVariantList", notify=connectionsChanged)
    def mcpServers(self) -> list[dict[str, Any]]:
        return list(self._servers)

    @Property(str, notify=connectionsChanged)
    def mcpError(self) -> str:
        return self._mcp_error

    @Property(bool, notify=connectionsChanged)
    def mcpChecking(self) -> bool:
        return self._mcp_checking

    @Property("QVariantMap", notify=connectionsChanged)
    def chrome(self) -> dict[str, Any]:
        server = self._bridge
        if server is None:
            state, note = "off", "Turned off. Set enabled = true under [bridge] in the configuration, then restart Jarvis."
        elif not server.is_running:
            state, note = "off", f"Not running. Another program may be using port {server.port}."
        elif server.dev_bridge.is_connected():
            tabs = self._tab_count
            state = "live"
            note = "Connected" + (f" · {tabs} open tab{'' if tabs == 1 else 's'}" if tabs >= 0 else "")
        else:
            state = "waiting"
            note = "Waiting for Chrome. Open it with the Jarvis extension, paired with the token below."
        return {"state": state, "note": note, "port": server.bound_port if server is not None else 0,
                "hasExtension": EXTENSION_DIR.is_dir()}

    @Property("QVariantList", notify=processesChanged)
    def processes(self) -> list[dict[str, Any]]:
        return list(self._processes)

    @Property("QVariantList", notify=connectionsChanged)
    def sessions(self) -> list[dict[str, Any]]:
        return list(self._sessions)

    @property
    def _bridge(self) -> Any | None:
        return getattr(self._context, "bridge_server", None) if self._context is not None else None

    def _panel_shown(self) -> bool:
        return (self._app_state is not None and self._app_state.drawerOpen
                and self._app_state.activeWorkspaceTab == TAB)

    @Slot()
    def _on_panel_shown(self) -> None:
        if not self._panel_shown():
            self._timer.stop()
        elif not self._timer.isActive():
            self._timer.start()
            self.refresh()

    @Slot()
    def refresh(self) -> None:
        """Read everything the panel shows. Starts no MCP server."""
        if self._context is None:
            return
        self._list_servers()
        self._refresh_live()
        state_dir, bridge = self._context.config.state_dir, self._bridge

        def read() -> Callable[[], None]:
            rows = list_agent_sessions(state_dir, limit=SESSIONS_SHOWN)
            tabs = -1
            if bridge is not None and bridge.dev_bridge.is_connected():
                try:
                    tabs = len(bridge.dev_bridge.dispatch("list_tabs", timeout=TABS_TIMEOUT).get("tabs") or ())
                except ToolError:
                    pass

            def show() -> None:
                self._sessions = [self._session_row(row) for row in rows]
                self._tab_count = tabs
                self.connectionsChanged.emit()

            return show

        self._work(read)

    @staticmethod
    def _session_row(row: dict[str, Any]) -> dict[str, Any]:
        files = len(row["modified_files"])
        when = format_relative_time(datetime.fromtimestamp(row["updated_at"], timezone.utc).isoformat())
        return {"id": row["session_id"], "title": row["title"], "folder": row["workspace_root"],
                "detail": " · ".join([Path(row["workspace_root"]).name, when,
                                      f"{files} file{'' if files == 1 else 's'} changed"])}

    @Slot()
    def _refresh_live(self) -> None:
        """What changes by itself while the panel is open."""
        rows = self._agent.bg_processes.list_processes() if self._agent is not None else []
        shown = [{
            "id": row["id"], "command": row["command"], "running": row["running"],
            "state": f"Running for {self._duration(row['uptime_s'])}" if row["running"]
            else f"Ended with exit code {row['exit_code']}",
            "output": "\n".join(row["output"].strip().splitlines()[-4:])} for row in rows]
        if shown != self._processes:  # An unchanged list would only make its rows flicker.
            self._processes = shown
            self.processesChanged.emit()
        connected = self._bridge is not None and self._bridge.dev_bridge.is_connected()
        if connected != self._chrome_live:
            self._chrome_live = connected
            self.connectionsChanged.emit()

    @staticmethod
    def _duration(seconds: float) -> str:
        minutes = int(seconds) // 60
        return "less than a minute" if minutes < 1 else (f"{minutes} min" if minutes < 60
                                                       else f"{minutes // 60} h {minutes % 60} min")

    @Slot(str)
    def stopProcess(self, process_id: str) -> None:
        manager = self._agent.bg_processes if self._agent is not None else None
        if manager is None:
            return

        def stop() -> Callable[[], None]:
            try:
                manager.stop(process_id)
            except ToolError:
                pass  # It was stopped meanwhile.
            return self._refresh_live

        self._work(stop)

    def _manager(self) -> tuple[Any | None, bool]:
        """The agent's MCP connections, or new ones that the caller must close."""
        if self._agent is not None:
            return self._agent.mcp, False
        config = self._context.config
        text_bytes, frame_bytes = mcp_limits(config)
        return McpManager.from_tools(config.tools, config.config_dir, float(config.tools.get("timeout_seconds", 2.0)),
                                     max_text_bytes=text_bytes, max_frame_bytes=frame_bytes), True

    def _list_servers(self) -> None:
        self._mcp_error, rows = "", []
        try:
            manager, own = self._manager()
            if manager is not None:
                rows = manager.overview()
                if own:
                    manager.close()
        except (JarvisError, ToolError) as exc:
            self._mcp_error = str(exc)
        self._servers = [self._server_row(row) for row in rows]

    def _server_row(self, row: dict[str, Any]) -> dict[str, Any]:
        name = row["name"]
        if row["tools"] is not None:
            self._found_tools[name] = row["tools"]
        tools, error = self._found_tools.get(name), self._server_errors.get(name, "")
        parts = [row["transport"], f"{row['allowed']} tool{'' if row['allowed'] == 1 else 's'} allowed"]
        if row["resources"]:
            parts.append(f"{row['resources']} source{'' if row['resources'] == 1 else 's'}")
        return {"name": name, "detail": " · ".join(parts), "error": error,
                "state": "error" if error else ("ready" if tools is not None else "unchecked"),
                "tools": [{"name": tool["name"], "readOnly": bool(tool.get("read_only"))} for tool in tools or ()]}

    @Slot()
    def checkMcpServers(self) -> None:
        """Connect to each MCP server and list its tools. This starts the servers that run on this computer."""
        if self._context is None or self._mcp_checking:
            return
        try:
            manager, own = self._manager()
        except (JarvisError, ToolError) as exc:
            self._mcp_error = str(exc)
            self.connectionsChanged.emit()
            return
        if manager is None:
            return
        self._mcp_checking = True
        self.connectionsChanged.emit()

        def check() -> Callable[[], None]:
            found, errors = {}, {}
            try:
                for name in manager.server_names():
                    try:
                        found[name] = manager.list_tools(name)
                    except Exception as exc:  # One bad server must not hide the others.
                        errors[name] = str(exc)
            finally:
                if own:
                    manager.close()

            def show() -> None:
                self._mcp_checking = False
                self._found_tools, self._server_errors = found, errors
                self._list_servers()
                self.connectionsChanged.emit()

            return show

        self._work(check)

    @Slot()
    def copyPairingToken(self) -> None:
        """Put the token the Chrome extension asks for on the clipboard. It is never shown."""
        if self._bridge is None:
            return
        try:
            token = self._bridge.auth.ensure()["token"]
        except JarvisError as exc:
            self._banner(str(exc), "warning")
            return
        self._copy(token, "Pairing token copied. Paste it in the Jarvis side panel in Chrome, then press Save & Connect.")

    @Slot()
    def openExtensionFolder(self) -> None:
        if EXTENSION_DIR.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(EXTENSION_DIR)))

    # -- Helpers -----------------------------------------------------------

    def _work(self, job: Callable[[], Callable[[], None]]) -> None:
        """Run *job* off the window's thread, then call what it returns on the window's thread."""

        def run() -> None:
            done = job()
            try:
                self._workDone.emit(done)
            except RuntimeError:
                pass  # The window closed meanwhile.

        threading.Thread(target=run, name="jarvis-coding-panel", daemon=True).start()

    @Slot(object)
    def _finish_work(self, done: Callable[[], None]) -> None:
        done()

    def _copy(self, text: str, message: str) -> None:
        clipboard = QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
            self._banner(message, "info")

    def _banner(self, text: str, tone: str) -> None:
        if self._app_state is not None:
            self._app_state.showBanner(text, tone)
