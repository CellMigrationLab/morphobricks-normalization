"""Ledger of the intensity checks' issues on a fixed set of experiments, for before/after.

Runs :func:`intensity_checks` on designed and seeded random experiments (several pixel types,
both histogram ranges, saturated images, missing channels, shifted repeats and images, unequal
image counts, tied and exactly equal values, values near the float64 limits) and writes one JSON
line per experiment: its name and every issue (severity, code, items, channel, message). It uses
only the public API that exists on older commits, so it runs on a base commit
(``PYTHONPATH=<base>/src``) and on the change; ``--compare`` then lists every experiment whose
issues differ, issue by issue (L39: the ledger against ``5a95c31``, the main before #134).

Usage::

    PYTHONPATH=<base>/src python tools/intensity_ledger.py --out base.jsonl
    python tools/intensity_ledger.py --out head.jsonl
    python tools/intensity_ledger.py --compare base.jsonl head.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np

from morphobricks_normalization import (
    HistogramSettings,
    PlaneRecord,
    compute_plane_histogram,
    image_summaries,
    intensity_checks,
)

SEED = 20261207
RANDOM_EXPERIMENTS = 300
SIDE = 24
Design = dict[tuple[str, str], list[object]]  # (condition, repeat) -> one entry per image


def plane(level: object, dtype: str, rng: np.random.Generator) -> np.ndarray:
    """Return an image around ``level`` (a pixel array is returned as it is)."""
    if isinstance(level, np.ndarray):
        return level
    ramp = np.linspace(-0.2, 0.2, SIDE * SIDE).reshape(SIDE, SIDE) * float(level)
    pixels = float(level) + ramp + rng.normal(0, 0.01 * abs(float(level)) + 0.5, (SIDE, SIDE))
    if np.dtype(dtype).kind in "iu":
        info = np.iinfo(dtype)
        return np.clip(np.rint(pixels), info.min, info.max).astype(dtype)
    return pixels.astype(dtype)


def records(
    design: Design, dtype: str, robust: bool, rng: np.random.Generator, bins: int | None = None
) -> list[PlaneRecord]:
    """Return one record per image of ``design``; a tuple entry holds one level per channel."""
    settings = HistogramSettings(histogram_range="robust") if robust else None
    found = []
    for (condition, repeat), images in design.items():
        for index, entry in enumerate(images):
            levels = entry if isinstance(entry, tuple) else (entry,)
            channels = tuple(f"C{c}" for c, level in enumerate(levels) if level is not None)
            hists = [
                compute_plane_histogram(plane(level, dtype, rng), bins, settings=settings)
                for level in levels
                if level is not None
            ]
            found.append(
                PlaneRecord(
                    f"{condition}/{repeat}/img_{index:02d}.tif",
                    condition,
                    repeat,
                    "single",
                    hists,
                    position_id=f"p{index}",
                    channels=channels,
                )
            )
    return found


def constant(value: float, dtype: str = "float64") -> np.ndarray:
    """Return a constant image: its median is ``value`` exactly."""
    return np.full((SIDE, SIDE), value, dtype=dtype)


def designed() -> Iterator[tuple]:
    """Yield ``(name, design, pixel type, robust range[, bin count])`` of the experiments."""
    repeats = [f"r{k}" for k in range(6)]
    spread = np.linspace(0.9, 1.1, 6)
    factors = (1.0, 0.92, 1.06, 0.97)  # each biological repeat a little brighter or dimmer
    base = {
        ("c", r): list(100 * factors[k] * np.roll(spread, k)) for k, r in enumerate(repeats[:4])
    }
    for dtype in ("uint8", "uint16", "float32"):
        for robust in (False, True):
            tag = f"{dtype}-{'robust' if robust else 'minmax'}"
            yield f"balanced/{tag}", base, dtype, robust
            shifted = {**base, ("c", "r2"): [v * 1.6 for v in base["c", "r2"]]}
            yield f"shifted-repeat/{tag}", shifted, dtype, robust
            outlier = {**base, ("c", "r1"): [*base["c", "r1"][:5], 230.0]}
            yield f"outlier-image/{tag}", outlier, dtype, robust
            uneven = {("c", r): [100.0 + k] * (2 + k) for k, r in enumerate(repeats)}
            yield f"uneven-image-counts/{tag}", uneven, dtype, robust
            three = {key: v for key, v in base.items() if key[1] != "r3"}
            yield f"three-repeats/{tag}", three, dtype, robust
            saturated = {**base, ("c", "r0"): [255.0] * 6}
            yield f"saturated-repeat/{tag}", saturated, dtype, robust
            two = {
                k: [(v, v * 0.5 if i % 2 else None) for i, v in enumerate(vs)]
                for k, vs in base.items()
            }
            yield f"missing-channel/{tag}", two, dtype, robust
    # Saturation: coarse bins of 16-bit images, and robust tails holding the type's maximum.
    bright = {("c", r): [60000.0 + 900 * i for i in range(6)] for r in repeats[:4]}
    for robust in (False, True):
        tag = "robust" if robust else "minmax"
        yield f"saturated-coarse-bins/uint16-64/{tag}", bright, "uint16", robust, 64
        yield f"saturated-tails/uint8/{tag}", {**base, ("c", "r1"): [240.0] * 6}, "uint8", robust
        yield f"saturated-tails/uint16/{tag}", bright, "uint16", robust
    for n in (3, 6, 7, 12, 13, 16):
        yield (
            f"exact-0.1-repeats/{n}",
            {("c", f"r{k}"): [constant(0.1)] for k in range(n)},
            "",
            False,
        )
    uneven = {("c", f"r{k}"): [constant(0.1)] * (3 if k == 0 else 2) for k in range(16)}
    yield "exact-0.1-uneven-counts/16", uneven, "", False
    images = {("c", "r0"): [constant(0.1)] * 6 + [constant(0.2)]}
    yield "exact-0.1-others-image", images, "", False
    huge = [-1e308, -1.0000001e308, -1.0000002e308, -0.9999999e308, 1.7e308]
    yield (
        "repeat-distance-overflow",
        {("c", f"r{k}"): [constant(v)] for k, v in enumerate(huge)},
        "",
        False,
    )
    tiny = [5e-324, -5e-324, 5e-324, -5e-324, 5e-324, -5e-324, 1.0]
    yield (
        "repeat-distance-ratio-overflow",  # finite difference and deviation, ratio inf: flagged
        {("c", f"r{k}"): [constant(v)] for k, v in enumerate(tiny)},
        "",
        False,
    )
    medians = [-1.7e308, 1.7e308, 0.0, 0.0, 0.0, 0.0]
    yield "image-spread-overflow", {("c", "r0"): [constant(v) for v in medians]}, "", False
    yield from _stable_spread_edges()
    yield from _subnormal_spread_edges()


def _stable_spread_edges() -> Iterator[tuple]:
    """ChatGPT bt B1: tiny spreads, an overflowing gap beside a shift, equal huge values."""
    tiny_spread = [0.0] * 15 + [1e-200]
    yield (
        "repeat-tiny-spread",
        {("c", f"r{k:02d}"): [constant(v)] for k, v in enumerate(tiny_spread)},
        "",
        False,
    )
    medians = [0.0] * 15 + [1e-200, 1e-199]
    yield "image-tiny-spread", {("c", "r0"): [constant(v) for v in medians]}, "", False
    mixed = [-1e308, -1.0000001e308, -1.0000002e308, -0.9999999e308, -0.9999998e308]
    mixed += [-0.99999e308, 1.7e308]
    yield (
        "repeat-gap-overflow-beside-a-shift",
        {("c", f"r{k}"): [constant(v)] for k, v in enumerate(mixed)},
        "",
        False,
    )
    for n in (4, 6):
        equal = {("c", f"r{k}"): [constant(1e308)] for k in range(n)}
        yield f"equal-huge-repeats/{n}", equal, "", False
    medians = [1e308] * 4 + [1.0]
    yield "image-among-equal-huge", {("c", "r0"): [constant(v) for v in medians]}, "", False


def _subnormal_spread_edges() -> Iterator[tuple]:
    """ChatGPT bz B1: spreads below float64's normal range, a repeat mean whose sum overflows."""
    m = 5e-324  # 2**-1074
    for k in (1, 2, 3):
        values = [0.0] * 15 + [k * m]
        yield (
            f"repeat-subnormal-spread/{k}m",
            {("c", f"r{j:02d}"): [constant(v)] for j, v in enumerate(values)},
            "",
            False,
        )
    medians = [0.0] * 15 + [m, 2 * m]
    yield "image-subnormal-spread", {("c", "r0"): [constant(v) for v in medians]}, "", False
    yield (
        "equal-subnormal-repeats",
        {("c", f"r{j:02d}"): [constant(m)] for j in range(16)},
        "",
        False,
    )
    # Review of #140: subnormal deviations that still hold many significant digits.
    for name, values in (
        ("repeat-subnormal-mad", [1e-310, -1e-310] * 3 + [1e-300]),
        ("repeat-subnormal-sd", [0.0] * 14 + [m, 2 * m, 1e-320]),
        ("repeat-mad-one-step", [0.0, m, -m, m, -m, 0.0, 0.0, 10 * m]),
    ):
        yield name, {("c", f"r{j:02d}"): [constant(v)] for j, v in enumerate(values)}, "", False
    medians = [1e-310, -1e-310] * 4 + [1e-300]
    yield "image-subnormal-mad", {("c", "r0"): [constant(v) for v in medians]}, "", False
    means = {("c", "r0"): [constant(1e308), constant(1.1e308)]}
    for j, v in enumerate([1.0500001e308, 1.0499999e308, 1.0500002e308], start=1):
        means["c", f"r{j}"] = [constant(v)]
    yield "repeat-mean-sum-overflow", means, "", False
    yield from _ca_edges()


def _ca_edges() -> Iterator[tuple]:
    """ChatGPT ca B1, B2: a cancelling mean of huge medians, a deviation rounded up to 2**-1022."""
    m, big, tiny = 5e-324, sys.float_info.max, 2.2250738585072014e-308  # 2**-1074, max, 2**-1022
    means = {("c", f"r{j:02d}"): [constant(0.0)] for j in range(15)}
    means["c", "r15"] = [constant(v) for v in (big, big, -big, -big, 32 * m)]
    yield "repeat-mean-cancelling-huge-medians", means, "", False
    a = 3037631787648292 * m  # 1.482602218505602 * a is just below 2**-1022, rounded up to it
    values = [-a, -a, -a, 0.0, a, a, 3 * tiny]
    yield (
        "repeat-deviation-rounded-up-to-normal",
        {("c", f"r{j:02d}"): [constant(v)] for j, v in enumerate(values)},
        "",
        False,
    )
    medians = [-a, -a, -a, 0.0, a, a, a, 3 * tiny]
    yield (
        "image-deviation-rounded-up-to-normal",
        {("c", "r0"): [constant(v) for v in medians]},
        "",
        False,
    )
    values = [-0.0, -0.0, -m, 1e-300]  # re-review of #140: a MAD that float64 rounds to 0
    yield (
        "repeat-mad-rounded-to-zero",
        {("c", f"r{j:02d}"): [constant(v)] for j, v in enumerate(values)},
        "",
        False,
    )


def random_designs(rng: np.random.Generator) -> Iterator[tuple[str, Design, str, bool]]:
    """Yield seeded random experiments: shifted repeats and images, uneven counts, saturation."""
    for k in range(RANDOM_EXPERIMENTS):
        dtype = str(rng.choice(["uint8", "uint16", "float32"]))
        design: Design = {}
        for c in range(int(rng.integers(1, 3))):
            level = float(rng.uniform(20, 180))
            for r in range(int(rng.integers(2, 9))):
                factor = float(rng.choice([1.0, 1.0, 1.0, rng.uniform(0.4, 1.8)]))
                factor *= float(rng.normal(1, 0.05))
                n = int(rng.integers(1, 9))
                levels = [level * factor * float(rng.normal(1, 0.08)) for _ in range(n)]
                if rng.random() < 0.15:
                    levels[0] *= float(rng.uniform(1.5, 3.0))
                if rng.random() < 0.05:
                    levels = [255.0] * n
                design[f"c{c}", f"r{r}"] = levels
        yield f"random/{k:03d}/{dtype}", design, dtype, bool(rng.random() < 0.5)


def ledger() -> Iterator[dict[str, object]]:
    """Yield every experiment's name and issues."""
    rng = np.random.default_rng(SEED)
    for name, design, dtype, robust, *bins in [*designed(), *random_designs(rng)]:
        summaries = image_summaries(records(design, dtype or "float64", robust, rng, *bins))
        with np.errstate(all="ignore"):
            issues = intensity_checks(summaries)
        yield {"experiment": name, "issues": [_issue(asdict(issue)) for issue in issues]}


def _issue(issue: dict[str, object]) -> dict[str, object]:
    """Return an issue's fields as JSON values (items as a list)."""
    return {key: list(value) if isinstance(value, tuple) else value for key, value in issue.items()}


def _keyed(issues: list[dict]) -> dict[tuple, dict]:
    """Return the issues by (code, items, channel, n): n counts earlier issues of that key."""
    keyed: dict[tuple, dict] = {}
    for issue in issues:
        base = (issue["code"], tuple(issue["items"]), issue["channel"])
        n = sum(1 for k in keyed if k[:3] == base)
        keyed[(*base, n)] = issue
    return keyed


def compare(before: Path, after: Path) -> Iterator[str]:
    """Yield, for every experiment whose issues differ, what was removed, added or reworded."""
    old = {row["experiment"]: row["issues"] for row in map(json.loads, before.open())}
    new = {row["experiment"]: row["issues"] for row in map(json.loads, after.open())}
    assert list(old) == list(new), "the two ledgers hold different experiments"
    for name in old:
        if old[name] == new[name]:
            continue
        was, now = _keyed(old[name]), _keyed(new[name])
        for k in was.keys() - now.keys():
            yield f"{name}: removed {k[0]} {list(k[1])} {k[2]}: {was[k]['message']}"
        for k in now.keys() - was.keys():
            yield f"{name}: added {k[0]} {list(k[1])} {k[2]}: {now[k]['message']}"
        for k in was.keys() & now.keys():
            if was[k] != now[k]:
                yield f"{name}: reworded {k[0]} {list(k[1])} {k[2]}: {was[k]} -> {now[k]}"
        if [k for k in was if k in now] != [k for k in now if k in was]:
            yield f"{name}: reordered"


def main(argv: list[str] | None = None) -> int:
    """Write the ledger, or compare two."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, help="where to write the ledger (JSON lines)")
    parser.add_argument("--compare", nargs=2, type=Path, help="two ledgers: before, after")
    args = parser.parse_args(argv)
    if args.compare:
        lines = list(compare(*args.compare))
        print("\n".join(lines) if lines else "no experiment's issues differ")
        return 0
    out = args.out.open("w") if args.out else sys.stdout
    for row in ledger():
        out.write(json.dumps(row, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
