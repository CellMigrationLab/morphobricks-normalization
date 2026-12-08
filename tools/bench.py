"""Time the brick's kernels and end-to-end steps on seeded simulated data (issue #60).

A reproducible benchmark, NumPy and the standard library only (``pyarrow`` for the table
step, as the brick itself needs). Every input comes from fixed seeds, every case is timed
``--repeat`` times (default 5) and the best and median wall times are printed, with the
package's commit, path and version, Python, NumPy and pyarrow versions, the platform and the
CPU count, so two runs can be compared:

- plane histograms of every wide-enough pixel type (uint8/16/32/64, int64, float32/64), min-max
  and robust range, the whole plane and the plane in blocks of rows;
- sparse wide-integer planes (a few distinct values over a span of 2**16 to 2**32, #29);
- pooling of many plane histograms (:class:`PooledHistogram`, its mean, std and percentiles);
- ``fit`` for each method at the FOV and biological-repeat scopes;
- ``image_summaries`` and ``intensity_checks`` of 100, 1000 and 3000 images;
- writing and reading ``plane_histograms.parquet`` of 1k and 10k rows.

Timings are of one process on one machine and are advisory: compare a base and a change
on the same machine, one after the other (``PYTHONPATH=<base>/src python tools/bench.py``,
then the change), never against numbers from another machine. A speed-up only counts when
the outputs are identical: every case prints (and ``--json`` records) a SHA-256 of its output
(:func:`output_digest`), to compare between the two runs, and ``tools/dump_outputs.py``
compares every output field.

Usage::

    python tools/bench.py [--quick] [--repeat N] [--budget SECONDS] [--groups G,...]
                          [--only TEXT] [--json FILE]

``--quick`` runs small sizes (well under a minute); ``--budget`` stops repeating a case once its
calls took that long (default 60 s; the ``runs`` column says how many were made); ``--groups``
runs only these groups (plane, sparse, pooling, fit, summaries, parquet); ``--only`` runs the
cases whose group or name contains TEXT; ``--json`` also writes the results, with the
environment, to FILE.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path

import numpy as np

import morphobricks_normalization as package
from morphobricks_normalization import (
    HistogramSettings,
    NormalizationSettings,
    PlaneHistogram,
    PlaneRecord,
    PooledHistogram,
    compute_block_histogram,
    compute_plane_histogram,
    content_sha256,
    fit,
    image_summaries,
    intensity_checks,
    read_plane_histograms,
    write_plane_histograms,
)

SEED = 20261206
ROBUST = HistogramSettings(histogram_range="robust")
METHODS = ("minmax", "percentile", "zscore", "robust_zscore")
CHANNELS = ("C0",)
PLANE_DTYPES = ("uint8", "uint16", "uint32", "uint64", "int64", "float32", "float64")
# (full, quick) sizes of every group.
PLANE_SIDE = (2048, 256)
BLOCK_ROWS = (256, 64)
POOLED_PLANES = ((100, 1000), (50, 200))
FIT_IMAGES = (1000, 100)
SUMMARY_IMAGES = ((100, 1000, 3000), (100, 300))
TABLE_ROWS = ((1000, 10_000), (200, 1000))

Case = tuple[str, str, Callable[[], object]]


def simulated_plane(dtype: str, side: int, rng: np.random.Generator) -> np.ndarray:
    """Return a square plane of ``dtype``: a normal spread with a few bright outliers.

    Parameters
    ----------
    dtype
        The pixel type.
    side
        Rows and columns.
    rng
        The seeded generator.

    Returns
    -------
    numpy.ndarray
        The plane.
    """
    dt = np.dtype(dtype)
    if dt.kind == "f":
        plane = rng.normal(100.0, 15.0, (side, side))
        plane[:: max(side // 23, 1), :: max(side // 29, 1)] = 1e5
        return plane.astype(dt)
    top = min(int(np.iinfo(dt).max), 2**40)
    centre, spread = top // 4, top // 32
    plane = np.clip(rng.normal(centre, spread, (side, side)), 0, top)
    plane[:: max(side // 23, 1), :: max(side // 29, 1)] = top
    return plane.astype(dt)


def row_blocks(plane: np.ndarray, rows: int) -> Callable[[], list[np.ndarray]]:
    """Return the blocks callable of a plane cut into bands of ``rows`` rows.

    Parameters
    ----------
    plane
        The plane.
    rows
        Rows per block.

    Returns
    -------
    callable
        Returns the list of blocks on every call.
    """
    blocks = [plane[top : top + rows] for top in range(0, plane.shape[0], rows)]
    return lambda: blocks


def plane_cases(quick: bool, rng: np.random.Generator) -> Iterator[Case]:
    """Yield the plane histogram cases: every pixel type, both ranges, whole and in blocks.

    Parameters
    ----------
    quick
        Use the small sizes.
    rng
        The seeded generator.

    Yields
    ------
    tuple
        Group, case name and the timed callable.
    """
    side, rows = PLANE_SIDE[quick], BLOCK_ROWS[quick]
    for dtype in PLANE_DTYPES:
        plane = simulated_plane(dtype, side, rng)
        blocks = row_blocks(plane, rows)
        for label, settings in (("minmax", None), ("robust", ROBUST)):
            name = f"{dtype} {side}x{side} {label}"
            yield "plane", f"{name} whole", _plane(plane, settings)
            yield "plane", f"{name} blocks of {rows}", _blocks(blocks, plane.dtype, settings)


def _plane(plane: np.ndarray, settings: HistogramSettings | None) -> Callable[[], object]:
    """Return a call of compute_plane_histogram on ``plane``."""
    return lambda: compute_plane_histogram(plane, settings=settings)


def _blocks(
    blocks: Callable[[], list[np.ndarray]], dtype: np.dtype, settings: HistogramSettings | None
) -> Callable[[], object]:
    """Return a call of compute_block_histogram on ``blocks``."""
    return lambda: compute_block_histogram(blocks, dtype, settings=settings)


def sparse_cases(quick: bool, rng: np.random.Generator) -> Iterator[Case]:
    """Yield wide-integer planes with 16 distinct values over a wide span (#29).

    Parameters
    ----------
    quick
        Use the small sizes.
    rng
        The seeded generator.

    Yields
    ------
    tuple
        Group, case name and the timed callable.
    """
    side = PLANE_SIDE[quick]
    for dtype in ("uint32", "int64"):
        for bits in (16, 24, 32):
            span = 2**bits
            plane = rng.choice(rng.integers(0, span, 16), (side, side))
            plane.flat[:2] = (0, span - 1)
            plane = plane.astype(dtype)
            yield "sparse", f"{dtype} {side}x{side} span 2**{bits}", _plane(plane, None)


def histograms(count: int, dtype: str, rng: np.random.Generator) -> list[PlaneHistogram]:
    """Return ``count`` histograms of small simulated planes of ``dtype`` (not timed).

    Parameters
    ----------
    count
        Number of planes.
    dtype
        Pixel type.
    rng
        The seeded generator.

    Returns
    -------
    list of PlaneHistogram
        One per plane.
    """
    return [compute_plane_histogram(simulated_plane(dtype, 64, rng)) for _ in range(count)]


def pooling_cases(quick: bool, rng: np.random.Generator) -> Iterator[Case]:
    """Yield the pooling of many plane histograms and its statistics.

    Parameters
    ----------
    quick
        Use the small sizes.
    rng
        The seeded generator.

    Yields
    ------
    tuple
        Group, case name and the timed callable.
    """
    for dtype in ("uint16", "float32"):
        for count in POOLED_PLANES[quick]:
            hists = histograms(count, dtype, rng)
            yield "pooling", f"{count} {dtype} planes", _pool(hists)


def _pool(hists: list[PlaneHistogram]) -> Callable[[], object]:
    """Return a call pooling ``hists`` and asking its mean, std and percentiles."""

    def pool() -> object:
        pooled = PooledHistogram(hists)
        return pooled.mean, pooled.std, pooled.percentile(1.0), pooled.percentile(99.8)

    return pool


def records(count: int, dtype: str, rng: np.random.Generator) -> list[PlaneRecord]:
    """Return ``count`` one-channel records over 2 conditions and 3 repeats (not timed).

    Parameters
    ----------
    count
        Number of images, one plane each.
    dtype
        Pixel type.
    rng
        The seeded generator.

    Returns
    -------
    list of PlaneRecord
        One record per image.
    """
    return [
        PlaneRecord(
            f"c{i % 2}/r{i % 3}/img{i}.tif",
            f"c{i % 2}",
            f"r{i % 3}",
            "t",
            [hist],
            position_id=f"img{i}",
            channels=CHANNELS,
        )
        for i, hist in enumerate(histograms(count, dtype, rng))
    ]


def fit_cases(quick: bool, rng: np.random.Generator) -> Iterator[Case]:
    """Yield ``fit`` of every method at the FOV and biological-repeat scopes.

    Parameters
    ----------
    quick
        Use the small sizes.
    rng
        The seeded generator.

    Yields
    ------
    tuple
        Group, case name and the timed callable.
    """
    count = FIT_IMAGES[quick]
    rows = records(count, "uint16", rng)
    for method in METHODS:
        for scope in ("fov", "biological_repeat"):
            settings = NormalizationSettings(method=method, scope=scope)
            yield "fit", f"{method} {scope} {count} images", _fit(rows, settings)
    # Float planes after the uint16 ones (their inputs stay as they were): fit reads each
    # pooled histogram's float bound, computed exactly since L38.
    rows = records(count, "float32", rng)
    for scope in ("fov", "biological_repeat"):
        settings = NormalizationSettings(method="percentile", scope=scope)
        yield "fit", f"percentile {scope} {count} float32 images", _fit(rows, settings)


def _fit(rows: list[PlaneRecord], settings: NormalizationSettings) -> Callable[[], object]:
    """Return a call of fit on ``rows``."""
    return lambda: fit(rows, settings)


def summary_cases(quick: bool, rng: np.random.Generator) -> Iterator[Case]:
    """Yield ``image_summaries`` followed by ``intensity_checks``.

    Parameters
    ----------
    quick
        Use the small sizes.
    rng
        The seeded generator.

    Yields
    ------
    tuple
        Group, case name and the timed callable.
    """
    for count in SUMMARY_IMAGES[quick]:
        rows = records(count, "uint16", rng)
        yield "summaries", f"{count} images", _summaries(rows)


def _summaries(rows: list[PlaneRecord]) -> Callable[[], object]:
    """Return a call of image_summaries and intensity_checks on ``rows``."""
    return lambda: intensity_checks(image_summaries(rows))


def table_cases(quick: bool, rng: np.random.Generator, folder: Path) -> Iterator[Case]:
    """Yield writing and reading ``plane_histograms.parquet``.

    Parameters
    ----------
    quick
        Use the small sizes.
    rng
        The seeded generator.
    folder
        A temporary folder for the tables.

    Yields
    ------
    tuple
        Group, case name and the timed callable.
    """
    for count in TABLE_ROWS[quick]:
        rows = records(count, "uint16", rng)
        path = folder / f"plane_histograms_{count}.parquet"
        write = _write(rows, path)
        write()
        yield "parquet", f"write {count} rows", write
        yield "parquet", f"read {count} rows", lambda path=path: read_plane_histograms(path)


def _write(rows: list[PlaneRecord], path: Path) -> Callable[[], object]:
    """Return a call writing ``rows`` to ``path``."""
    return lambda: write_plane_histograms(rows, path, channel_ids=CHANNELS)


def output_digest(value: object) -> str:
    """Return a SHA-256 of a case's output, so that two runs can be checked for equal outputs.

    Dataclasses by their fields, floats by their bits (:meth:`float.hex`), arrays by their type,
    shape and bytes, a written table by its ``content_sha256``; derived properties (such as
    ``max_representative_error``) are not read, so the digest is of what the call computed.
    """
    digest = hashlib.sha256()
    for part in _output_parts(value):
        digest.update(part.encode() + b"\n")
    return digest.hexdigest()


def _output_parts(value: object) -> Iterator[str]:
    """Yield the bit-exact text of ``value``'s parts (:func:`output_digest`)."""
    if isinstance(value, float | np.floating):
        yield float(value).hex()
    elif isinstance(value, np.ndarray):
        yield f"{value.dtype.str}{value.shape}"
        if value.dtype == object:
            for item in value.ravel():
                yield from _output_parts(item)
        else:
            yield hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    elif isinstance(value, Path):
        yield content_sha256(value)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        yield type(value).__name__
        for field in dataclasses.fields(value):
            yield field.name
            yield from _output_parts(getattr(value, field.name))
    elif isinstance(value, list | tuple):
        yield f"{type(value).__name__}[{len(value)}]"
        for item in value:
            yield from _output_parts(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield repr(key)
            yield from _output_parts(item)
    else:
        yield repr(value)


def timed(call: Callable[[], object], repeat: int, budget: float) -> list[float]:
    """Return the wall times of up to ``repeat`` calls, in seconds.

    Parameters
    ----------
    call
        The timed callable.
    repeat
        Number of calls.
    budget
        Seconds after which no further call starts (at least one call is made), so that a
        slow case (``image_summaries`` of 3000 images) does not run for many minutes; the
        table shows how many calls were made.

    Returns
    -------
    list of float
        One time per call.
    """
    times: list[float] = []
    while len(times) < repeat and sum(times) < budget:
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return times


def package_commit() -> str:
    """Return the git commit of the imported package's checkout, or ``"unknown"``.

    Returns
    -------
    str
        The commit, with ``+dirty`` when the checkout has uncommitted changes.
    """
    folder = Path(package.__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=folder, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "."],
            cwd=folder,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return commit + ("+dirty" if dirty else "")


def environment(args: argparse.Namespace) -> dict[str, object]:
    """Return what a timing depends on: code, versions, machine and settings.

    Parameters
    ----------
    args
        The parsed command line.

    Returns
    -------
    dict
        Names and values.
    """
    try:
        import pyarrow

        arrow = pyarrow.__version__
    except ImportError:
        arrow = "not installed"
    return {
        "package_commit": package_commit(),
        "package_path": str(Path(package.__file__).resolve().parent),
        "package_version": package.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pyarrow": arrow,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "mode": "quick" if args.quick else "full",
        "repeat": args.repeat,
        "budget_seconds": args.budget,
        "seed": SEED,
    }


GROUPS = ("plane", "sparse", "pooling", "fit", "summaries", "parquet")


def cases(quick: bool, folder: Path, groups: Iterable[str] = GROUPS) -> Iterator[Case]:
    """Yield the cases of ``groups``, each group from its own seeded generator.

    Parameters
    ----------
    quick
        Use the small sizes.
    folder
        A temporary folder for the tables.
    groups
        The groups to run (their inputs are made only for these).

    Yields
    ------
    tuple
        Group, case name and the timed callable.
    """
    makers = (plane_cases, sparse_cases, pooling_cases, fit_cases, summary_cases)
    makers += (partial(table_cases, folder=folder),)
    for offset, (name, maker) in enumerate(zip(GROUPS, makers, strict=True)):
        if name in groups:
            yield from maker(quick, np.random.default_rng(SEED + offset))


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark and print its table.

    Parameters
    ----------
    argv
        Command-line arguments; None reads ``sys.argv``.

    Returns
    -------
    int
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small sizes (under a minute)")
    parser.add_argument("--repeat", type=int, default=5, help="timed calls per case (best of)")
    parser.add_argument("--budget", type=float, default=60.0, help="seconds per case (min. 1 run)")
    parser.add_argument("--groups", default=",".join(GROUPS), help="groups to run, comma-separated")
    parser.add_argument("--only", default="", help="run the cases whose group or name has this")
    parser.add_argument("--json", type=Path, help="also write the results to this file")
    args = parser.parse_args(argv)
    groups = args.groups.split(",")
    if args.repeat < 1 or not set(groups) <= set(GROUPS):
        parser.error(f"--repeat must be at least 1 and --groups among {', '.join(GROUPS)}")
    env = environment(args)
    for key, value in env.items():
        print(f"# {key}: {value}")
    print(f"{'group':10} {'case':44} {'best ms':>10} {'median ms':>10} {'runs':>4} output")
    results = []
    with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for group, name, call in cases(args.quick, Path(folder), groups):
            if args.only not in f"{group} {name}":
                continue
            times = timed(call, args.repeat, args.budget)
            best, median = min(times) * 1e3, statistics.median(times) * 1e3
            output = output_digest(call())  # what the timed call gives (L40), after the timing
            print(
                f"{group:10} {name:44} {best:10.2f} {median:10.2f} {len(times):4} {output[:12]}",
                flush=True,
            )
            results.append({"group": group, "case": name, "seconds": times, "output": output})
    if args.json:
        args.json.write_text(json.dumps({"environment": env, "results": results}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
