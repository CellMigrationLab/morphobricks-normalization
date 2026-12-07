"""List every name of ``morphobricks_normalization`` that a calling brick uses, by module path.

The scan behind ``tests/test_brick_api_surface.py``: an AST scan of every ``.py`` file and the
code cells of every notebook of a checkout, for ``import`` and ``from ... import`` statements,
``importlib.import_module`` calls, attribute reads on the imported package or one of its
submodules (``mbn.fit``), and dotted names in strings (``monkeypatch.setattr`` targets). It
prints one line per ``module name`` pair (``-`` for a module imported as such).

Usage::

    python tools/api_surface_scan.py <checkout> [<checkout> ...]
"""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path

PACKAGE = "morphobricks_normalization"
_DOTTED = re.compile(rf"\b{PACKAGE}(?:\.[A-Za-z_][A-Za-z0-9_]*)+")


def sources(root: Path) -> Iterator[tuple[Path, str]]:
    """Yield the Python source of every ``.py`` file and notebook code cell under ``root``."""
    for path in sorted(root.rglob("*.py")):
        if ".git" not in path.parts:
            yield path, path.read_text(errors="replace")
    for path in sorted(root.rglob("*.ipynb")):
        if ".git" in path.parts:
            continue
        cells = json.loads(path.read_text(errors="replace")).get("cells", [])
        for cell in cells:
            if cell.get("cell_type") == "code":
                text = "".join(cell.get("source", []))
                # IPython magics and shell lines are not Python.
                yield (
                    path,
                    "\n".join(
                        line
                        for line in text.splitlines()
                        if not line.lstrip().startswith(("%", "!"))
                    ),
                )


def uses(source: str) -> set[tuple[str, str | None]]:
    """Return the ``(module, name)`` pairs a source uses (name None: the module itself)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    found: set[tuple[str, str | None]] = set()
    aliases: dict[str, str] = {}  # local name -> module path
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom | ast.Import):
            _imports(node, found, aliases)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for dotted in _DOTTED.findall(node.value):
                module, _, name = dotted.rpartition(".")
                found.add((dotted, None) if _is_module(dotted) else (module, name))
    for node in ast.walk(tree):
        path = _dotted(node) if isinstance(node, ast.Attribute) else None
        if path and path[0] in aliases:
            module = aliases[path[0]]
            for part in path[1:]:
                if not _is_module(f"{module}.{part}"):
                    found.add((module, part))
                    break
                module = f"{module}.{part}"
                found.add((module, None))
    return found


def _imports(
    node: ast.Import | ast.ImportFrom,
    found: set[tuple[str, str | None]],
    aliases: dict[str, str],
) -> None:
    """Add what an import statement takes from the package, and the module names it binds."""
    if isinstance(node, ast.ImportFrom):
        if not (node.module or "").startswith(PACKAGE):
            return
        for alias in node.names:
            submodule = f"{node.module}.{alias.name}"
            if _is_module(submodule):  # ``from pkg import module``: the module itself
                found.add((submodule, None))
                aliases[alias.asname or alias.name] = submodule
            else:
                found.add((node.module, alias.name))
        return
    for alias in node.names:
        if alias.name.startswith(PACKAGE):
            found.add((alias.name, None))
            bound = alias.asname or alias.name.split(".")[0]
            aliases[bound] = alias.name if alias.asname else PACKAGE


def _is_module(name: str) -> bool:
    """Whether ``name`` is a module of the package (as installed where the scan runs)."""
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _dotted(node: ast.AST) -> list[str] | None:
    """Return ``a.b.c`` of an attribute chain as ``["a", "b", "c"]`` (None if not names)."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return [node.id, *reversed(parts)]


def main(argv: list[str]) -> int:
    """Print the names each checkout uses."""
    for root in map(Path, argv):
        found: set[tuple[str, str | None]] = set()
        for _, source in sources(root):
            found |= uses(source)
        for module, name in sorted(found, key=lambda pair: (pair[0], pair[1] or "")):
            print(f"{root.name} {module} {name or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
