"""Backward-compatible single-resource MCP stdio wrapper backed by jarvis.mcp_client."""

from pathlib import Path

from .mcp_client import (
    DEFAULT_MAX_FRAME_BYTES as MAX_FRAME,
    DEFAULT_MAX_TEXT_BYTES,
    STARTUP_SECONDS,
    SUPPORTED_VERSIONS,
    VERSION,
    McpSession,
    parse_legacy_mcp,
)
from .tool_schema import ToolError


class McpResource:
    """Operator-configured single MCP resource ([tools.mcp])."""

    def __init__(self, opts, cwd, timeout, *, max_text_bytes=DEFAULT_MAX_TEXT_BYTES, max_frame_bytes=MAX_FRAME):
        self.config = parse_legacy_mcp(
            opts,
            Path(cwd),
            timeout,
            max_text_bytes=max_text_bytes,
            max_frame_bytes=max_frame_bytes,
        )
        self.command = list(self.config.command)
        self.cwd = self.config.cwd
        self.timeout = self.config.timeout
        self.alias, self.uri = next(iter(self.config.resources.items()))
        self._session = McpSession(self.config)

    def read(self, alias, *, cancel=None):
        if alias != self.alias:
            raise ToolError("permission_denied", "That MCP source alias is outside the configured scope.")
        try:
            return self._session.read_resource(self.uri, cancel=cancel)
        finally:
            self._session.close()

    def close(self):
        self._session.close()
