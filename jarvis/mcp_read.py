"""A narrow MCP stdio client for one operator-configured resource."""

import json
import queue
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ValidationError

from .config import JarvisError
from .tool_io import utf8_bytes
from .tool_schema import McpRead, ToolError, strict_json
from .win_job import KillOnCloseJob


VERSION = "2025-11-25"
MAX_FRAME = 65536
# Starting a server, such as a Python one, can take longer than the read deadline. The deadline starts
# once the server has answered initialize; until then this longer allowance applies.
STARTUP_SECONDS = 15.0
_STARTED = object()


class McpResource:
    def __init__(self, opts, cwd, timeout):
        if not isinstance(opts, dict) or set(opts) != {"command", "alias", "uri"}:
            raise JarvisError("Set tools.mcp.command, tools.mcp.alias and tools.mcp.uri.")
        command, uri = opts["command"], opts["uri"]
        try:
            alias = McpRead.model_validate({"source": opts["alias"]}).source
            valid_uri = (isinstance(uri, str) and len(uri) <= 1024 and not any(c.isspace() for c in uri)
                         and urlsplit(uri).scheme and not any(ord(c) < 32 for c in uri))
        except (ValidationError, ValueError):
            valid_uri = False
        if not valid_uri:
            raise JarvisError("Set a valid MCP resource alias and absolute URI.")
        if (not isinstance(command, list) or not command or len(command) > 12 or
                any(not isinstance(arg, str) or not arg or "\0" in arg or len(arg) > 2048 for arg in command)):
            raise JarvisError("Set tools.mcp.command to an executable and fixed argument list.")
        executable = sys.executable if command[0] == "python" else command[0]
        if not Path(executable).is_absolute() or Path(executable).suffix.lower() != ".exe":
            raise JarvisError("Set the MCP executable to an absolute Windows .exe path or python.")
        self.command = [executable, *command[1:]]
        self.cwd, self.timeout, self.alias, self.uri = cwd, timeout, alias, uri

    def read(self, alias):
        if alias != self.alias:
            raise ToolError("permission_denied", "That MCP source alias is outside the configured scope.")
        output = queue.Queue()
        # Processes the server starts join its job, so closing the job stops all of them.
        job = KillOnCloseJob()
        try:
            process = subprocess.Popen(
                self.command, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError:
            job.close()
            raise ToolError("mcp_unavailable", "The configured MCP process could not be started.") from None
        job.assign(process)

        def exchange():
            with process.stdin, process.stdout:
                try:
                    result = self.exchange(process.stdin, process.stdout, started=lambda: output.put(_STARTED))
                except ToolError as exc:
                    output.put(exc)
                except (OSError, ValueError):
                    output.put(ToolError("mcp_protocol", "The MCP server returned an invalid or incomplete response."))
                else:
                    output.put(result)

        worker = threading.Thread(target=exchange, name="jarvis-mcp-read", daemon=True)
        worker.start()
        try:
            try:
                result = output.get(timeout=max(self.timeout, STARTUP_SECONDS))
            except queue.Empty:
                raise ToolError("timeout", "The MCP server did not start before its deadline.") from None
            if result is _STARTED:
                try:
                    result = output.get(timeout=self.timeout)
                except queue.Empty:
                    raise ToolError("timeout", "MCP resource read exceeded its deadline.") from None
            if isinstance(result, ToolError):
                raise result
            return result
        finally:
            # Stop only the processes started for this request; no process is chosen by a proposal.
            job.close()
            if process.poll() is None:
                process.kill()
            process.wait(timeout=2)
            worker.join(timeout=0.25)

    def exchange(self, stdin, stdout, started=None):
        def send(method, params, request_id=None):
            message = {"jsonrpc": "2.0", "method": method, "params": params}
            if request_id is not None:
                message["id"] = request_id
            stdin.write(json.dumps(message).encode("utf-8") + b"\n")
            stdin.flush()

        def response(request_id):
            for _ in range(16):
                line = stdout.readline(MAX_FRAME + 1)
                if not line.endswith(b"\n") or len(line) > MAX_FRAME:
                    break
                try:
                    frame = strict_json(line.decode("utf-8"))
                except (ToolError, UnicodeError):
                    break
                if not isinstance(frame, dict) or frame.get("jsonrpc") != "2.0":
                    break
                if "method" in frame:
                    method = frame["method"]
                    if "id" not in frame and isinstance(method, str) and method.startswith("notifications/"):
                        continue
                    break  # No server-initiated requests, prompts, roots, or sampling.
                if type(frame.get("id")) is not int or frame["id"] != request_id:
                    break
                if "error" in frame:
                    raise ToolError("mcp_read_failed", "The MCP server rejected the configured resource request.")
                if isinstance(frame.get("result"), dict):
                    return frame["result"]
                break
            raise ToolError("mcp_protocol", "The MCP server returned an unexpected JSON-RPC response.")

        send("initialize", {"protocolVersion": VERSION, "capabilities": {},
                            "clientInfo": {"name": "Jarvis", "version": "1.0"}}, 1)
        init = response(1)
        capabilities = init.get("capabilities")
        if (init.get("protocolVersion") != VERSION or not isinstance(capabilities, dict)
                or not isinstance(capabilities.get("resources"), dict)):
            raise ToolError("mcp_protocol", "The MCP server must support the configured protocol and resources.")
        if started is not None:
            started()
        send("notifications/initialized", {})
        send("resources/read", {"uri": self.uri}, 2)
        contents = response(2).get("contents")
        if not isinstance(contents, list) or len(contents) != 1 or not isinstance(contents[0], dict):
            raise ToolError("mcp_protocol", "Expected one text response for the configured MCP resource.")
        content = contents[0]
        mime = content.get("mimeType", "text/plain")
        if (content.get("uri") != self.uri or not isinstance(content.get("text"), str) or "blob" in content
                or not isinstance(mime, str) or not mime.lower().startswith("text/")):
            raise ToolError("mcp_scope", "MCP returned a different resource or a non-text result.")
        utf8_bytes(content["text"])
        return content["text"]
