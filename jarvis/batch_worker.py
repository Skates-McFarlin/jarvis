"""Runs one batch script in its own process. Started by batch_flow.py as `python -I -S batch_worker.py`.

The script is a small part of Python: no attributes except the methods in METHODS, and only the functions in FUNCTIONS
plus the tools Jarvis names. Import lines are removed, so they load nothing. Every tool call goes back to Jarvis over stdout, which decides whether to
run it. This process never opens a file or a connection, and an audit hook refuses if anything tries. Jarvis also puts
it in a Windows job with memory, CPU and process limits.

This file must import only the standard library, because the process runs without site-packages.
"""

import ast
import json
import sys

METHODS = frozenset({
    # str. format and format_map are left out because they can read attributes.
    "strip", "lstrip", "rstrip", "split", "rsplit", "splitlines", "partition", "rpartition", "join", "replace", "lower",
    "upper", "title", "capitalize", "casefold", "startswith", "endswith", "removeprefix", "removesuffix", "find",
    "isdigit", "isalpha", "isalnum", "isspace", "isnumeric", "zfill", "ljust", "rjust", "center",
    # list, dict and set.
    "append", "extend", "insert", "pop", "remove", "reverse", "sort", "index", "count", "copy", "clear", "get", "items",
    "keys", "values", "setdefault", "update", "add", "discard", "union", "intersection", "difference",
})
FUNCTIONS = {item.__name__: item for item in (
    abs, all, any, bool, dict, enumerate, filter, float, int, isinstance, len, list, map, max, min, range, reversed,
    round, set, sorted, str, sum, tuple, zip, Exception, IndexError, KeyError, TypeError, ValueError)}
NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.While, ast.If, ast.Break, ast.Continue,
    ast.Pass, ast.FunctionDef, ast.Return, ast.arguments, ast.arg, ast.Lambda, ast.Try, ast.ExceptHandler, ast.Raise,
    ast.Call, ast.keyword, ast.Name, ast.Constant, ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Compare, ast.IfExp,
    ast.Subscript, ast.Slice, ast.Attribute, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.SetComp,
    ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.JoinedStr, ast.FormattedValue, ast.Starred,
    ast.expr_context, ast.operator, ast.boolop, ast.unaryop, ast.cmpop,
)
MAX_PRINT = 8000


class ScriptError(Exception):
    """Why a script cannot run, or where it stopped."""


class ToolFailed(Exception):
    """A tool call that Jarvis refused or that failed. The script may catch it as Exception."""


class DropImports(ast.NodeTransformer):
    """Small models start most scripts with an import they never use. Without it the script still works."""

    def visit_Import(self, node):
        return ast.copy_location(ast.Pass(), node)

    visit_ImportFrom = visit_Import


def check(script):
    """Return the compiled script without its imports, or raise ScriptError naming the lines that are not allowed."""
    try:
        tree = DropImports().visit(ast.parse(script, "script"))
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ScriptError(f"Line {getattr(exc, 'lineno', None) or '?'}: {getattr(exc, 'msg', 'invalid script')}.") from None

    problems = {}

    def refuse(node, text):
        problems.setdefault(f"Line {getattr(node, 'lineno', '?')}: {text}")

    for node in ast.walk(tree):
        if not isinstance(node, NODES):
            refuse(node, f"{type(node).__name__} is not available in a batch script.")
        if isinstance(node, ast.Attribute) and (node.attr not in METHODS or not isinstance(node.ctx, ast.Load)):
            refuse(node, f".{node.attr} is not available."
                   + (" Use an f-string." if node.attr in {"format", "format_map"} else " Modules cannot be used."
                      if isinstance(node.value, ast.Name) else ""))
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            refuse(node, "decorators are not available.")
        for name in (getattr(node, "id", None), getattr(node, "arg", None), getattr(node, "name", None)):
            if isinstance(name, str) and name.startswith("__"):
                refuse(node, f"{name} is not available.")
    if problems:
        raise ScriptError(" ".join(list(problems)[:5]))
    try:
        return compile(tree, "script", "exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ScriptError(f"Line {getattr(exc, 'lineno', None) or '?'}: {getattr(exc, 'msg', 'invalid script')}.") from None


def failed_line(exc):
    """The last line of the script that the error passed through."""
    line, trace = "?", exc.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code.co_filename == "script":
            line = trace.tb_lineno
        trace = trace.tb_next
    return line


def main():
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    request = json.loads(source.readline())
    printed, size = [], 0

    def send(value):
        sink.write(json.dumps(value).encode("ascii") + b"\n")
        sink.flush()

    def show(*values, sep=" ", end="\n"):
        nonlocal size
        text = str(sep).join(map(str, values)) + str(end)
        if size < MAX_PRINT:
            printed.append(text[:MAX_PRINT - size])
            if size + len(text) > MAX_PRINT:
                printed.append("\n[more output not shown]")
        size += len(text)

    def tool(name):
        def call(*args, **kwargs):
            try:
                send({"call": name, "args": args, "kwargs": kwargs})
            except (TypeError, ValueError):
                raise ToolFailed(f"{name} takes only text, numbers, lists and dicts.") from None
            answer = json.loads(source.readline())
            if "error" in answer:
                raise ToolFailed(answer["error"])
            return answer["result"]
        return call

    try:
        code = check(request["script"])
    except ScriptError as exc:
        send({"failed": str(exc)})
        return
    scope = {"__builtins__": {**FUNCTIONS, "print": show, **{name: tool(name) for name in request["tools"]}}}
    locked = False

    def audit(event, _args):
        # Nothing a script can reach raises one of these. If that is ever wrong, the action is refused here.
        if locked and event != "exec":
            raise RuntimeError("Not available in a batch script.")

    sys.addaudithook(audit)
    problem = None
    locked = True
    try:
        exec(code, scope)
    except BaseException as exc:
        problem = exc
    locked = False
    if problem is None:
        send({"done": "".join(printed)})
    else:
        detail = str(problem) if isinstance(problem, ToolFailed) else f"{type(problem).__name__}: {problem}"
        if isinstance(problem, NameError):
            detail += ". Assign it first, or use one of the listed functions. Imports do nothing here."
        line, lines = failed_line(problem), request["script"].splitlines()
        shown = f" ({lines[line - 1].strip()[:120]})" if isinstance(line, int) and 0 < line <= len(lines) else ""
        send({"failed": f"Line {line}{shown}: {detail}"[:600]})


if __name__ == "__main__":
    main()
