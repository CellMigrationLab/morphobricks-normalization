"""Compare two dumps of ``tools/dump_outputs.py`` field by field (L40).

``dump_outputs.py`` writes every output as one line, ``<label> <fields>``, the fields nested in
parentheses, brackets and braces with floats as :meth:`float.hex`. A digest says only *whether*
two dumps differ; this splits every line into its leaf fields and reports, for every kind of line
(the label's first part: a histogram's pixel type and range, ``pooled``, ``summary``,
``checks``, ``fit``, ``table``, ``read``), how many lines and which fields changed, with the
first few raw values before and after. A histogram line's fields are named as
``histogram_text`` writes them (``max_representative_error``, ``counts``, ...).

Usage::

    python tools/compare_dumps.py BEFORE AFTER [--examples N]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

HISTOGRAM_FIELDS = (
    "dtype",
    "bin_count",
    "binning_min",
    "binning_max",
    "counts",
    "total_pixel_count",
    "valid_pixel_count",
    "pixel_min",
    "pixel_max",
    "underflow",
    "overflow",
    "representatives",
    "max_representative_error",
    "is_exact",
)
_OPEN, _CLOSE = "([{", ")]}"


def leaves(text: str, path: str = "") -> Iterator[tuple[str, str]]:
    """Yield ``(path, leaf)`` for every comma-separated leaf of a nested field text."""
    opener = next((i for i, c in enumerate(text) if c in _OPEN), None)
    if opener is None or not text.endswith(tuple(_CLOSE)):
        yield path, text
        return
    head, body = text[:opener], text[opener:]
    if head:  # an array: its dtype and shape, then its elements
        yield f"{path}.type", head
    depth, start, items = 0, 1, []
    for i, char in enumerate(body):
        if char in _OPEN:
            depth += 1
        elif char in _CLOSE:
            depth -= 1
            if depth == 0:
                items.append(body[start:i])
        elif char == "," and depth == 1:
            items.append(body[start:i])
            start = i + 1
    for k, item in enumerate(items):
        if item:
            yield from leaves(item, f"{path}[{k}]")


def fields(line: str) -> tuple[str, str, dict[str, str]]:
    """Return a line's label, kind and leaves by path (histogram fields by name)."""
    label, _, rest = line.rstrip("\n").partition(" ")
    if label in ("pooled", "summary", "checks", "table", "read") or label.startswith("fit"):
        kind = label
    else:
        kind = "histogram " + label.split("/")[0].split("[")[0]
    if label == "read":  # ``read <plane_id> <histogram>``
        words = rest.split(" ", 1)
        rest = words[1] if len(words) > 1 else ""
    found = dict(leaves(rest)) if label != "table" else {"": rest}
    for path, value in list(found.items()):  # a dictionary's ``key:value``: named by its key
        key, colon, item = value.partition(":")
        if colon and key.isidentifier():
            del found[path]
            found[f"{path}.{key}"] = item
    if kind.startswith("histogram") or kind == "read":
        named = {}
        for path, value in found.items():
            index = int(path[1:].split("]")[0]) if path.startswith("[") else -1
            name = HISTOGRAM_FIELDS[index] if 0 <= index < len(HISTOGRAM_FIELDS) else path
            named[name + path[len(f"[{index}]") :] if index >= 0 else path] = value
        found = named
    return label, kind, found


def compare(before: Path, after: Path, examples: int) -> Iterator[str]:
    """Yield the report: lines and fields changed per kind, with raw examples."""
    old, new = before.read_text().splitlines(), after.read_text().splitlines()
    if len(old) != len(new):
        yield f"different line counts: {len(old)} and {len(new)}"
    lines, changed, total = Counter(), Counter(), Counter()
    shown: dict[tuple[str, str], list[str]] = defaultdict(list)
    for a, b in zip(old, new, strict=False):
        label_a, kind, leaves_a = fields(a)
        label_b, _, leaves_b = fields(b)
        total[kind] += 1
        if label_a != label_b:
            yield f"labels differ: {label_a!r} and {label_b!r}"
            continue
        if a == b:
            continue
        lines[kind] += 1
        for path in sorted(leaves_a.keys() | leaves_b.keys()):
            x, y = leaves_a.get(path), leaves_b.get(path)
            if x != y:
                field = re.sub(r"\[\d+\]$", "", path.split(".")[0]) if "." not in path else path
                field = field.split("[")[0] or path
                changed[kind, field] += 1
                if len(shown[kind, field]) < examples:
                    shown[kind, field].append(f"{label_a} {path}: {x} -> {y}")
    for kind in sorted(total):
        yield f"{kind}: {lines[kind]} of {total[kind]} lines changed"
        for (k, field), n in sorted(changed.items()):
            if k == kind:
                yield f"  {field}: {n} values changed"
                for example in shown[k, field]:
                    yield f"    {example}"


def main(argv: list[str] | None = None) -> int:
    """Print the field-by-field comparison of two dumps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--examples", type=int, default=3, help="raw values shown per field")
    args = parser.parse_args(argv)
    for line in compare(args.before, args.after, args.examples):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
