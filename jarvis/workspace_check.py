"""Trusted Python source check. It parses snapshots and never imports project code."""

import ast
import json
import sys
import symtable


def check(sources):
    problems = []
    parsed = {}
    exports = {}
    for path, source in sources.items():
        module = path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        try:
            compile(source, path, "exec", dont_inherit=True)
            parsed[path] = ast.parse(source, filename=path)
            table = symtable.symtable(source, path, "exec")
            exports[module] = {symbol.get_name() for symbol in table.get_symbols()
                               if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()}
        except (SyntaxError, RecursionError, ValueError) as exc:
            problems.append(f"{path}:{getattr(exc, 'lineno', '?') or '?'}: {getattr(exc, 'msg', str(exc))}")

    for path, tree in parsed.items():
        package = path.replace("/", ".").split(".")[:-2]
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.module:
                continue
            prefix = package[:len(package) - node.level + 1] if node.level else []
            if node.level > len(package) + 1:
                continue
            module = ".".join([*prefix, node.module])
            if module not in exports or "__getattr__" in exports[module]:
                continue
            for alias in node.names:
                if (alias.name != "*" and alias.name not in exports[module]
                        and module + "." + alias.name not in exports):
                    problems.append(f"{path}:{node.lineno}: {module} has no static binding for {alias.name}")
            if len(problems) >= 30:
                break
        if len(problems) >= 30:
            break
    return problems[:30]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sources = json.load(sys.stdin.buffer)
    problems = check(sources)
    print("\n".join(problems) if problems else f"Checked {len(sources)} Python sources.")
    raise SystemExit(int(bool(problems)))
