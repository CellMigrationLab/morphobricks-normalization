"""Fits that move between two versions on the exact ranks of ``pooling="conditions"`` (L37, #128).

Fits 401 designed and seeded random uint8 experiments (issue #128's, then 400 from seed 11) with
the four methods, ``scope="biological_repeat"`` and ``pooling="conditions"``, in each of two git
refs (each exported with ``git archive`` and run in a subprocess with ``PYTHONPATH=<export>/src``),
and lists every fit whose offset or scale differs. It uses only API that exists on v0.10.0.

Usage::

    python tools/rank_fit_before_after.py v0.10.0 HEAD --out tests/data/rank_fit_l37.json
    python tools/rank_fit_before_after.py origin/main HEAD
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

_DUMP = r"""
import hashlib, json, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
from morphobricks_normalization import (
    NormalizationSettings, PlaneRecord, compute_plane_histogram, fit)


def record(c, px, rep="rep1"):
    return PlaneRecord(f"{c}/{rep}/img.tif", c, rep, "single",
                       [compute_plane_histogram(np.asarray(px))], position_id="p",
                       channels=("DNA",))


out = []
a = np.array([0, 1, 4, 3, 0, 5], np.uint8)
b = np.array([4, 3, 2, 0, 3, 3, 0, 1, 1, 0], np.uint8)
cases = [("issue128", [("A", a), ("B", b)])]
rng = np.random.default_rng(11)
for i in range(400):
    k = int(rng.integers(2, 4))
    cases.append((f"rand{i}", [
        (f"C{j}", rng.integers(0, int(rng.choice([3, 6, 20])),
                               size=int(rng.integers(1, 25))).astype(np.uint8))
        for j in range(k)]))
for name, parts in cases:
    for m in ("percentile", "robust_zscore", "minmax", "zscore"):
        try:
            p = fit([record(c, x) for c, x in parts],
                    NormalizationSettings(method=m, scope="biological_repeat",
                                          pooling="conditions"), group="rep1")
        except ValueError as e:
            out.append([name, m, "refused", str(e)[:60]])
            continue
        out.append([name, m, [float(v) for v in np.atleast_1d(p.offset)],
                    [float(v) for v in np.atleast_1d(p.scale)]])
json.dump(out, open(sys.argv[1], "w"))
"""


def dump(ref: str, work: Path) -> list:
    """Return the fits of the package at git ``ref``."""
    root = work / ref.replace("/", "_")
    root.mkdir()
    archive = subprocess.run(
        ["git", "-C", str(REPO), "archive", "--format=tar", ref, "src"],
        check=True,
        capture_output=True,
    ).stdout
    tar = work / "src.tar"
    tar.write_bytes(archive)
    with tarfile.open(tar) as handle:
        handle.extractall(root, filter="data")
    target = root / "fits.json"
    subprocess.run(
        [sys.executable, "-c", _DUMP, str(target)],
        check=True,
        env={"PYTHONPATH": str(root / "src"), "PATH": "/usr/bin:/bin"},
    )
    return json.loads(target.read_text())


def moved(before: list, after: list) -> list[dict]:
    """Return the fits that differ, one dict each."""
    rows = []
    for old, new in zip(before, after, strict=True):
        if old != new:
            rows.append(
                {
                    "case": old[0],
                    "method": old[1],
                    "before_offset": old[2],
                    "before_scale": old[3],
                    "after_offset": new[2],
                    "after_scale": new[3],
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    """Print the fits that move from one ref to the other; optionally write them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before", help="git ref of the older version, for example v0.10.0")
    parser.add_argument("after", help="git ref of the newer version, for example HEAD")
    parser.add_argument("--out", type=Path, help="write the moved fits as JSON here")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "a").mkdir()
        (work / "b").mkdir()
        before, after = dump(args.before, work / "a"), dump(args.after, work / "b")
    rows = moved(before, after)
    print(f"{len(rows)} of {len(before)} fits move from {args.before} to {args.after}")
    for r in rows:
        print(
            f"| {r['case']} | {r['method']} | {r['before_offset']} -> {r['after_offset']} | "
            f"{r['before_scale']} -> {r['after_scale']} |"
        )
    if args.out:
        summary = {
            "before": args.before,
            "after": args.after,
            "fits": len(before),
            "moved": rows,
        }
        args.out.write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
