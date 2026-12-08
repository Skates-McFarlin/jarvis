from .tool_schema import ToolError


def check_turn(cancel):
    if cancel is not None and cancel.is_set():
        raise ToolError("canceled", "Turn canceled.")
