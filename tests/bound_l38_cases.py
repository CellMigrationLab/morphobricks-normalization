"""Record the float bounds that L38 moved on the v0.7.0 parity planes (owner decision 38).

``max_representative_error`` of float planes became the exact largest distance from a float64
in a bin to its rounded centre, rounded up, and the tails' distance became exact and rounded
up too (L38). Up to v0.10.0 the bins' part was ``(hi / 2 - lo / 2) / n`` and the tails' a
float64 subtraction, which can lie a few float steps below the true distance (``lo=1, hi=2,
n=3``). ``tests/data/bound_l38_before_after.json`` lists every histogram of
``tests/histogram_parity_cases.py`` whose bound moved: its identity (pixel type, bin count,
limits, extrema, tails, as raw float64 bits), the bound before (the base commit's, which is
v0.7.0's) and after, and the float steps between them. ``tests/test_histogram_parity.py``
puts the "before" bits back where the bound is the recorded "after", so every other field
stays bitwise v0.7.0's and every moved bound is pinned. To record it again::

    git worktree add /tmp/base 24773f1
    PYTHONPATH=/tmp/base/src <venv>/bin/python tests/bound_l38_cases.py before > /tmp/before.json
    git worktree remove /tmp/base
    <venv>/bin/python tests/bound_l38_cases.py after /tmp/before.json \\
        > tests/data/bound_l38_before_after.json

The script prints the path of the ``histogram`` module it used on standard error.
"""

from __future__ import annotations

import json
import struct
import sys
from collections.abc import Iterator
from typing import Any

import numpy as np

from histogram_parity_cases import planes, variants
from morphobricks_normalization import histogram as H
from morphobricks_normalization.dtypes import is_integer
from morphobricks_normalization.ranges import HistogramSettings

BASE_COMMIT = "24773f1"


def bits(x: Any) -> str:
    """Return a float64's raw bits as hexadecimal text (``None`` for an empty plane's limit)."""
    if x is None:
        return "none"
    return struct.pack("<d", float(x)).hex()


def identity(h: H.PlaneHistogram) -> str:
    """Return the fields that fix a histogram's bound (everything but the bound itself)."""
    tails = [bits(v) for t in (h.underflow, h.overflow) for v in (t.count, t.mean, t.std)]
    limits = (h.binning_min, h.binning_max, h.pixel_min, h.pixel_max)
    return "|".join([h.dtype.str, repr(h.bin_count), *map(bits, limits), *tails])


def float_histograms() -> Iterator[H.PlaneHistogram]:
    """Yield every histogram the parity test makes of a float plane (both routes)."""
    for _, plane, bin_counts in planes():
        if is_integer(plane.dtype):
            continue
        for bins, robust, blocks in variants(plane, bin_counts):
            parts = np.array_split(plane.ravel(), blocks)
            settings = HistogramSettings(histogram_range="robust") if robust else None
            yield H.compute_block_histogram(
                lambda p=parts: iter(p), plane.dtype, bins, settings=settings
            )
            yield H.histogram_with_range_check(
                lambda p=parts: iter(p), plane.dtype, bins, settings=settings
            )[0]


def bounds() -> dict[str, str]:
    """Return the bound's bits of every distinct float histogram, by identity."""
    return {identity(h): bits(h.max_representative_error) for h in float_histograms()}


def steps(before: float, after: float) -> int:
    """Return the float64 steps from ``before`` to ``after`` (both non-negative)."""
    as_int = np.array([before, after], dtype=np.float64).view(np.int64)
    return int(as_int[1] - as_int[0])


def changed(before: dict[str, str], after: dict[str, str]) -> list[dict[str, Any]]:
    """Return one entry per histogram whose bound moved, sorted by identity."""
    rows = []
    for key in sorted(after):
        old, new = before[key], after[key]
        if old == new:
            continue
        old_value = struct.unpack("<d", bytes.fromhex(old))[0]
        new_value = struct.unpack("<d", bytes.fromhex(new))[0]
        rows.append(
            {
                "identity": key,
                "before": old,
                "after": new,
                "before_value": repr(old_value),
                "after_value": repr(new_value),
                "steps": steps(old_value, new_value),
            }
        )
    return rows


if __name__ == "__main__":
    print(H.__file__, file=sys.stderr)
    if sys.argv[1] == "before":
        json.dump(bounds(), sys.stdout, indent=0, sort_keys=True)
    else:
        with open(sys.argv[2]) as handle:
            base = json.load(handle)
        now = bounds()
        rows = changed(base, now)
        record = {
            "base_commit": BASE_COMMIT,
            "numpy": np.__version__,
            "float_histograms": len(now),
            "unchanged": len(now) - len(rows),
            "changed": rows,
        }
        json.dump(record, sys.stdout, indent=0, sort_keys=True)
    sys.stdout.write("\n")
