"""Fits and applied pixels that move between two versions on exact ranks (L37, bt B2/B3).

Fits designed and seeded random experiments in each of two git refs (each exported with
``git archive`` and run in a subprocess with ``PYTHONPATH=<export>/src``) and compares, fit by
fit, the offset and scale, ``Parameters.exact``, the issue codes, and the ``apply()`` output of
every condition's pixels: its dtype and its bit patterns (ChatGPT bt B3). The experiments:

- ``issue128`` and 400 random uint8 experiments from seed 11 (``RANK_SEED``), the four
  methods, ``scope="biological_repeat"``, ``pooling="conditions"`` (as in PR #137);
- ``tie/*``: decimal ties of the percentile rank (ChatGPT bt B2), percentiles (7, 99.9), both
  poolings: condition pixel counts 25 and 50 (whole weights 2 and 1, total 100), and 100 or
  1000 values;
- ``narrow/*``: 60 float32 and float64 experiments from seed 20261208 (``NARROW_SEED``) whose
  values lie a few float steps apart (L38: bounds that become 0 make planes exact), the four
  methods and both poolings.

It uses only API that exists on v0.10.0. The output records both refs' commit and ``src`` tree
SHAs, the Python and NumPy versions each side ran with, the seeds, a SHA-256 of each side's
full dump, and every moved fit with its raw before and after values.

Usage::

    python tools/rank_fit_before_after.py v0.10.0 HEAD --out tests/data/rank_fit_l37.json
    python tools/rank_fit_before_after.py c6a3f65 HEAD --out tests/data/rank_fit_l37_main.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RANK_SEED = 11
NARROW_SEED = 20261208

_DUMP = r"""
import json, platform, sys, warnings
import numpy as np
warnings.simplefilter("ignore")
from morphobricks_normalization import (
    NormalizationSettings, PlaneRecord, compute_plane_histogram, fit)

RANK_SEED, NARROW_SEED = int(sys.argv[2]), int(sys.argv[3])
METHODS = ("percentile", "robust_zscore", "minmax", "zscore")


def record(c, px, rep="rep1"):
    return PlaneRecord(f"{c}/{rep}/img.tif", c, rep, "single",
                       [compute_plane_histogram(np.asarray(px))], position_id="p",
                       channels=("DNA",))


def applied(p, parts):
    out = []
    for _, x in parts:
        y = p.apply(np.asarray(x))
        out.append([str(y.dtype), y.tobytes().hex()])
    return out


cases = []  # (name, parts, pooling, percentile or None)
a = np.array([0, 1, 4, 3, 0, 5], np.uint8)
b = np.array([4, 3, 2, 0, 3, 3, 0, 1, 1, 0], np.uint8)
cases.append(("issue128", [("A", a), ("B", b)], "conditions", None))
rng = np.random.default_rng(RANK_SEED)
for i in range(400):
    k = int(rng.integers(2, 4))
    cases.append((f"rand{i}", [
        (f"C{j}", rng.integers(0, int(rng.choice([3, 6, 20])),
                               size=int(rng.integers(1, 25))).astype(np.uint8))
        for j in range(k)], "conditions", None))
first = np.full(25, 5, np.uint8)
second = np.concatenate([np.zeros(7, np.uint8), np.full(43, 9, np.uint8)])
hundred = np.arange(1, 101, dtype=np.uint8)
thousand = (np.arange(1000) % 251).astype(np.uint8)
for pooling in ("conditions", "pixels"):
    cases.append((f"tie/25-50/{pooling}", [("A", first), ("B", second)], pooling, (7.0, 99.9)))
    cases.append((f"tie/100/{pooling}", [("A", hundred[::2]), ("B", hundred[1::2])], pooling,
                  (7.0, 99.9)))
    cases.append((f"tie/1000/{pooling}", [("A", thousand[:500]), ("B", thousand[500:])],
                  pooling, (7.0, 99.9)))
narrow = np.random.default_rng(NARROW_SEED)
for i in range(60):
    dtype = np.float32 if i % 2 else np.float64
    base = dtype(narrow.uniform(-100, 100))
    parts = []
    for j in range(int(narrow.integers(2, 4))):
        steps = narrow.integers(0, int(narrow.choice([2, 4, 40])), size=int(narrow.integers(1, 20)))
        values = np.array([base], dtype)
        out = []
        for s in steps:
            v = values[0]
            for _ in range(int(s)):
                v = np.nextafter(v, dtype(np.inf))
            out.append(v)
        parts.append((f"C{j}", np.array(out, dtype)))
    for pooling in ("conditions", "pixels"):
        cases.append((f"narrow/{i:02d}/{np.dtype(dtype).name}/{pooling}", parts, pooling, None))

rows = []
for name, parts, pooling, percentile in cases:
    for m in METHODS:
        extra = {} if percentile is None or m != "percentile" else {"percentile": percentile}
        try:
            p = fit([record(c, x) for c, x in parts],
                    NormalizationSettings(method=m, scope="biological_repeat",
                                          pooling=pooling, **extra), group="rep1")
        except ValueError as e:
            rows.append([name, m, "refused", str(e)[:60]])
            continue
        rows.append([name, m, [float(v) for v in np.atleast_1d(p.offset)],
                     [float(v) for v in np.atleast_1d(p.scale)], bool(p.exact),
                     sorted(i.code for i in p.issues), applied(p, parts)])
json.dump({"python": platform.python_version(), "numpy": np.__version__, "rows": rows},
          open(sys.argv[1], "w"))
"""


def dump(ref: str, work: Path) -> dict:
    """Return the fits, the applied pixels and the versions of the package at git ``ref``."""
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
        [sys.executable, "-c", _DUMP, str(target), str(RANK_SEED), str(NARROW_SEED)],
        check=True,
        env={"PYTHONPATH": str(root / "src"), "PATH": "/usr/bin:/bin"},
    )
    found = json.loads(target.read_text())
    found["sha256"] = hashlib.sha256(json.dumps(found["rows"]).encode()).hexdigest()
    return found


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def provenance(ref: str, side: dict) -> dict:
    """Return ``ref``'s commit and ``src`` tree SHAs and the versions its dump ran with."""
    return {
        "ref": ref,
        "commit": _git("rev-parse", f"{ref}^{{commit}}"),
        "src_tree": _git("rev-parse", f"{ref}^{{commit}}:src"),
        "python": side["python"],
        "numpy": side["numpy"],
        "dump_sha256": side["sha256"],
    }


def moved(before: list, after: list) -> list[dict]:
    """Return the fits that differ, one dict each, with every raw field before and after."""
    rows = []
    for old, new in zip(before, after, strict=True):
        if old[:2] != new[:2]:
            raise SystemExit(f"the two dumps list different fits: {old[:2]} and {new[:2]}")
        if old == new:
            continue
        fields = ("offset", "scale", "exact", "issues", "applied")
        row = {"case": old[0], "method": old[1]}
        for side, values in (("before", old[2:]), ("after", new[2:])):
            if values[0] == "refused":
                row[side] = {"refused": values[1]}
            else:
                row[side] = dict(zip(fields, values, strict=True))
        row["changed"] = [
            f
            for f in fields
            if row["before"].get(f) != row["after"].get(f)
            or "refused" in row["before"]
            or "refused" in row["after"]
        ]
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    """Print the fits that move from one ref to the other; optionally write them as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before", help="git ref of the older version, for example v0.10.0")
    parser.add_argument("after", help="git ref of the newer version, for example HEAD")
    parser.add_argument("--out", type=Path, help="write the provenance and moved fits as JSON")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "a").mkdir()
        (work / "b").mkdir()
        before, after = dump(args.before, work / "a"), dump(args.after, work / "b")
    rows = moved(before["rows"], after["rows"])
    print(f"{len(rows)} of {len(before['rows'])} fits move from {args.before} to {args.after}")
    for r in rows:
        changes = ", ".join(
            f"{f} {r['before'].get(f)} -> {r['after'].get(f)}"
            for f in r["changed"]
            if f != "applied"
        )
        print(
            f"| {r['case']} | {r['method']} | {changes} | applied moved: "
            f"{'applied' in r['changed']} |"
        )
    if args.out:
        summary = {
            "before": provenance(args.before, before),
            "after": provenance(args.after, after),
            "seeds": {"rank": RANK_SEED, "narrow": NARROW_SEED},
            "settings": 'scope="biological_repeat", group="rep1"; tie cases percentile (7, 99.9)',
            "fits": len(before["rows"]),
            "moved": rows,
        }
        args.out.write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
