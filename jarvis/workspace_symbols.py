"""Zero-dependency AST and structural symbol outline extractor for workspace files."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any


_PYTHON_SUFFIXES = frozenset({".py", ".pyw", ".pyi"})
_JS_TS_SUFFIXES = frozenset({".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"})
_RUST_SUFFIXES = frozenset({".rs"})
_GO_SUFFIXES = frozenset({".go"})
_QML_SUFFIXES = frozenset({".qml"})
_MD_SUFFIXES = frozenset({".md", ".markdown"})
_C_LIKE_SUFFIXES = frozenset({".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".cs", ".java", ".kt", ".swift"})

_PY_FALLBACK_RE = re.compile(r"^([ \t]*)(async\s+def|def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\([^)]*\))?")
_JS_CLASS_RE = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?(class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)")
_JS_FUNC_RE = re.compile(r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(\([^)]*\))?")
_JS_CONST_FN_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
)
_RUST_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(fn|struct|enum|trait|impl|mod|type)\s+([A-Za-z_][A-Za-z0-9_:<>, ]*)"
)
_GO_RE = re.compile(r"^\s*(func(?:\s*\([^)]*\))?|type)\s+([A-Za-z_][A-Za-z0-9_]*)")
_QML_COMP_RE = re.compile(r"^\s*(?:component\s+([A-Z][A-Za-z0-9_]*)\s*:|([A-Z][A-Za-z0-9_.]*)\s*\{|function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(|signal\s+([A-Za-z_][A-Za-z0-9_]*))")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_C_LIKE_RE = re.compile(
    r"^\s*(?:public|private|protected|internal|static|final|abstract|virtual|override|async|extern|inline|\s)*"
    r"(class|struct|interface|enum|namespace|record)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def _format_py_args(args: ast.arguments) -> str:
    names: list[str] = []
    for arg in getattr(args, "posonlyargs", ()):
        names.append(arg.arg)
    if getattr(args, "posonlyargs", ()):
        names.append("/")
    for arg in args.args:
        names.append(arg.arg)
    if args.vararg:
        names.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        names.append("*")
    for arg in args.kwonlyargs:
        names.append(arg.arg)
    if args.kwarg:
        names.append("**" + args.kwarg.arg)
    joined = ", ".join(names)
    return f"({joined[:90]}{'...' if len(joined) > 90 else ''})"


def _extract_python_ast(content: str, max_symbols: int) -> list[dict[str, Any]]:
    tree = ast.parse(content)
    symbols: list[dict[str, Any]] = []

    def visit_body(body: list[ast.stmt], prefix: str = "") -> None:
        for node in body:
            if len(symbols) >= max_symbols:
                return
            if isinstance(node, ast.ClassDef):
                full_name = f"{prefix}.{node.name}" if prefix else node.name
                symbols.append({
                    "name": full_name,
                    "kind": "class",
                    "line": int(node.lineno),
                    "end_line": int(getattr(node, "end_lineno", node.lineno) or node.lineno),
                })
                visit_body(node.body, full_name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                full_name = f"{prefix}.{node.name}" if prefix else node.name
                is_async = isinstance(node, ast.AsyncFunctionDef)
                if prefix:
                    kind = "async_method" if is_async else "method"
                else:
                    kind = "async_function" if is_async else "function"
                symbols.append({
                    "name": full_name,
                    "kind": kind,
                    "line": int(node.lineno),
                    "end_line": int(getattr(node, "end_lineno", node.lineno) or node.lineno),
                    "signature": f"{'async def' if is_async else 'def'} {node.name}{_format_py_args(node.args)}",
                })

    visit_body(tree.body)
    return symbols


def _extract_regex_lines(content: str, suffix: str, max_symbols: int) -> list[dict[str, Any]]:
    symbols: list[dict[str, Any]] = []
    lines = content.splitlines()
    for idx, line in enumerate(lines, 1):
        if len(symbols) >= max_symbols:
            break
        if suffix in _PYTHON_SUFFIXES:
            m = _PY_FALLBACK_RE.match(line)
            if m:
                kw, name = m.group(2), m.group(3)
                symbols.append({
                    "name": name,
                    "kind": "class" if kw == "class" else ("async_function" if kw.startswith("async") else "function"),
                    "line": idx,
                })
        elif suffix in _JS_TS_SUFFIXES:
            if m := _JS_CLASS_RE.match(line):
                symbols.append({"name": m.group(2), "kind": m.group(1), "line": idx})
            elif m := _JS_FUNC_RE.match(line):
                symbols.append({"name": m.group(1), "kind": "function", "line": idx})
            elif m := _JS_CONST_FN_RE.match(line):
                symbols.append({"name": m.group(1), "kind": "function", "line": idx})
        elif suffix in _RUST_SUFFIXES:
            if m := _RUST_RE.match(line):
                symbols.append({"name": m.group(2).strip()[:80], "kind": m.group(1), "line": idx})
        elif suffix in _GO_SUFFIXES:
            if m := _GO_RE.match(line):
                kind = "function" if m.group(1).startswith("func") else "type"
                symbols.append({"name": m.group(2), "kind": kind, "line": idx})
        elif suffix in _QML_SUFFIXES:
            if m := _QML_COMP_RE.match(line):
                if m.group(1):
                    symbols.append({"name": m.group(1), "kind": "component", "line": idx})
                elif m.group(2) and idx <= 20:
                    symbols.append({"name": m.group(2), "kind": "root_item", "line": idx})
                elif m.group(3):
                    symbols.append({"name": m.group(3), "kind": "function", "line": idx})
                elif m.group(4):
                    symbols.append({"name": m.group(4), "kind": "signal", "line": idx})
        elif suffix in _MD_SUFFIXES:
            if m := _MD_HEADING_RE.match(line):
                symbols.append({"name": m.group(2).strip()[:100], "kind": f"h{len(m.group(1))}", "line": idx})
        elif suffix in _C_LIKE_SUFFIXES:
            if m := _C_LIKE_RE.match(line):
                symbols.append({"name": m.group(2), "kind": m.group(1), "line": idx})
    return symbols


def extract_symbols(path: str, content: str, *, max_symbols: int = 120) -> list[dict[str, Any]]:
    """Return a compact structural symbol outline for *path*."""
    suffix = Path(path).suffix.lower()
    if suffix in _PYTHON_SUFFIXES:
        try:
            return _extract_python_ast(content, max_symbols)
        except SyntaxError:
            return _extract_regex_lines(content, suffix, max_symbols)
    return _extract_regex_lines(content, suffix, max_symbols)
