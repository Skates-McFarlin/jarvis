"""Keeps the whole output of a coding session's long commands, so the model can look at what its result left out."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from .tool_schema import ToolError

HEAD_CHARS = 1000
MAX_OUTPUTS = 20
MAX_TOTAL_CHARS = 16 * 1024 * 1024
MAX_LINES = 200
MAX_MATCHES = 40
LINE_CHARS = 500
PAGE_CHARS = 12000


class OutputStore:
    """Outputs live in memory and end with the session. They can hold private text, so nothing is written to disk."""

    def __init__(self) -> None:
        self._outputs: OrderedDict[str, str] = OrderedDict()
        self._count = 0

    def shorten(self, result: dict[str, Any]) -> dict[str, Any]:
        """Take full_output out of a command's result. When output shows only part of it, keep it and say how to read on."""
        full = result.pop("full_output", "")
        shown = result.get("output", "")
        if len(full) <= len(shown) + HEAD_CHARS:
            if full:
                result["output"] = full
            return result
        self._count += 1
        key = f"out{self._count}"
        self._outputs[key] = full
        while len(self._outputs) > MAX_OUTPUTS or (
                len(self._outputs) > 1 and sum(map(len, self._outputs.values())) > MAX_TOTAL_CHARS):
            self._outputs.popitem(last=False)
        head = full[:HEAD_CHARS].rsplit("\n", 1)[0]
        note = f"[Shortened. read_output with output_id {key} shows any of the {len(full.splitlines())} lines.]"
        # The id comes first, because the start of an old result is what stays when a session is shortened.
        return {"output_id": key, **result, "output": f"{head}\n\n{note}\n\n{shown}"}

    def read(self, key: str, start: int = 1, count: int = 100, find: str = "") -> dict[str, Any]:
        text = self._outputs.get(key)
        if text is None:
            raise ToolError("not_found", f"There is no saved output {key!r}. Only the latest long outputs of this "
                                         "session are kept. Run the command again.")
        lines = text.splitlines()
        if find:
            wanted = find.casefold()
            numbers = [number for number, line in enumerate(lines, 1) if wanted in line.casefold()]
            return {"output_id": key, "lines": len(lines), "matches": len(numbers), "output": "\n".join(
                f"{number}: {lines[number - 1][:LINE_CHARS]}" for number in numbers[:MAX_MATCHES])}
        first = max(1, min(len(lines), start))
        shown, used = [], 0
        for number, line in enumerate(lines[first - 1:first - 1 + max(1, min(MAX_LINES, count))], first):
            shown.append(f"{number}: {line[:LINE_CHARS]}")
            used += len(shown[-1])
            if used > PAGE_CHARS:
                break
        return {"output_id": key, "lines": len(lines), "first": first, "last": first + len(shown) - 1,
                "output": "\n".join(shown)}

    def clear(self) -> None:
        self._outputs.clear()
