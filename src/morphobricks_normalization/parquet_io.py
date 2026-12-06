"""Read and write ``plane_histograms.parquet``, schema version 6 (MorphoBricks-Spec ADR 0008).

One row per XYC plane: every channel of one image at one Z and T position (contract §6.2,
N41), in the layout of :mod:`~morphobricks_normalization.table_format`. A measured channel
stores the indices of its non-zero bins and their counts (``Histogram_Bins_<ID>``,
``Histogram_Counts_<ID>``); an absent channel (one its row's ``channels`` does not list) has
all 13 of its columns null; a measured channel with no pixel in a bin has two empty lists
(PQ3). A failed measurement is not a state of the table: the writer refuses to write it at
all (HV3). A table of an earlier schema version, a ``plane_histograms.csv`` of version 5
included, is refused by its ``schema_version`` value, with the fix; it is never converted
(PQ7).

The bins stay exact and :class:`~morphobricks_normalization.histogram.PlaneHistogram` keeps
its dense counts: only the storage changed. The writer is vectorised (``np.flatnonzero`` on
the dense counts, list columns from offsets, PQ5); the reader fills the dense counts from the
two lists after every check of :mod:`~morphobricks_normalization.table_rows` (PQ4).

``pyarrow`` (``pyarrow>=18``, PQ8) is imported inside the functions that read or write a
table, never when the package is imported.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import numpy as np

from .channels import check_channel_ids
from .content_digest import content_sha256_of
from .dtypes import bit_depth, is_integer
from .float_text import canonical_zero, float_text
from .histogram import PlaneHistogram
from .records import (
    ChannelMeasurementError,
    ChannelMeasurementFailure,
    PlaneRecord,
    check_measurements,
    check_universe,
    duplicate_planes,
    same_channels_per_image,
)
from .table_format import (
    BINS_FEATURE,
    CHANNEL_SEPARATOR,
    CHANNELS_COLUMN,
    COUNTS_FEATURE,
    EARLIER_VERSIONS,
    OUTPUT_FILENAME,
    PYARROW_REQUIREMENT,
    ROW_GROUP_ROWS,
    SCHEMA_VERSION,
    WRITER_PROFILE,
    PlaneHistogramsError,
    channel_column,
    column_types,
    earlier_version_message,
)
from .table_rows import check_table

PARQUET_MAGIC = b"PAR1"


class PlaneHistogramTable(NamedTuple):
    """A ``plane_histograms.parquet`` read back: the header's channel IDs and the rows.

    Attributes
    ----------
    channel_ids
        Every channel ID of the header (the experiment's), sorted.
    records
        One :class:`~morphobricks_normalization.records.PlaneRecord` per row, in file
        order; each holds the channels its row lists as present.
    """

    channel_ids: tuple[str, ...]
    records: list[PlaneRecord]


def pyarrow_modules() -> tuple[ModuleType, ModuleType]:
    """Import ``pyarrow`` and ``pyarrow.parquet``, or say which requirement is missing (PQ8)."""
    try:
        import pyarrow
        import pyarrow.parquet
    except ImportError as error:
        raise ImportError(
            f"Reading or writing {OUTPUT_FILENAME} needs {PYARROW_REQUIREMENT}, which is not "
            f"installed ({error}). Install it (pip install '{PYARROW_REQUIREMENT}'); it is a "
            "required dependency of morphobricks-normalization."
        ) from error
    return pyarrow, pyarrow.parquet


def write_plane_histograms(
    records: Iterable[PlaneRecord],
    path: str | Path,
    *,
    channel_ids: Iterable[str],
    failures: Iterable[ChannelMeasurementFailure] = (),
) -> Path:
    """Write records to a Parquet table, replacing the file only once writing succeeded.

    Parameters
    ----------
    records
        Plane records, in the order to write; all use the same bin count. Their
        channels may differ (ADR 0003 HV1).
    path
        Destination file (``plane_histograms.parquet`` in a run).
    channel_ids
        Every channel ID of the experiment, from the confirmed description; the columns
        list them sorted. Give every shard of a run the same list, so shards share one
        header. Each record's channels must be among them.
    failures
        The run's failed channel measurements (HV3). When there is any, nothing is
        written, and a file already at ``path`` (an earlier run's table) is removed, so
        that no out-of-date table is left that looks current (contract §6.2).

    Returns
    -------
    pathlib.Path
        The written file.

    Raises
    ------
    ChannelMeasurementError
        When ``failures`` is not empty, naming each failing plane and channel and the
        earlier table it removed (``removed``); checked before anything else.
    ValueError
        If there are no records, two records have the same ``plane_id``, their bin
        counts differ, ``channel_ids`` is not a list of distinct channel IDs, a record
        has a channel that is not in ``channel_ids``, the planes of one image list
        different channels, or a plane's label is not text, its ``position_id`` is blank
        or a coordinate is above the ``int64`` limit; nothing is written then.
    ImportError
        If ``pyarrow`` is not installed.
    """
    _refuse_failures(failures, Path(path))
    universe = check_channel_ids(channel_ids, "The table's channel IDs")
    if not universe:
        raise ValueError("Give the experiment's channel IDs (channel_ids); the list is empty.")
    records = list(records)
    if not records:
        raise ValueError("There are no planes to write.")
    bin_counts = {r.histograms[0].bin_count for r in records}
    if len(bin_counts) != 1:
        raise ValueError(
            f"All planes in one table must use the same bin count; found {sorted(bin_counts)}."
        )
    _check_plane_labels(records)
    check_universe(records, set(universe))
    duplicate_planes(records, "The planes to write")
    same_channels_per_image(records, "The planes to write")
    pa, pq = pyarrow_modules()
    table = arrow_table(records, tuple(sorted(universe)))
    path = Path(path)
    temporary = _new_temporary(path)
    try:
        pq.write_table(table, temporary, **WRITER_PROFILE)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def _new_temporary(path: Path) -> str:
    """Create an empty temporary file beside ``path`` with the umask's default mode (#129).

    ``tempfile.mkstemp`` makes the file owner-only (0600), and ``os.replace`` keeps that mode,
    so other users of a shared run folder could not read the table. Here the file is created
    with mode 0666 and the kernel applies the process umask, as for any new file (0644 with
    umask 022): no umask is read or changed, so nothing races with other threads.
    """
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    for _ in range(100):
        name = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
        try:
            os.close(os.open(name, flags, 0o666))
        except FileExistsError:
            continue
        return str(name)
    raise FileExistsError(f"Could not create a temporary file beside {path}.")


_LABELS = (
    "source_relative_path",
    "position_id",
    "condition",
    "biological_repeat",
    "technical_repeat",
)
_INT64_MAX = 2**63 - 1


def _check_plane_labels(records: list[PlaneRecord]) -> None:
    """Refuse a label or coordinate the table cannot hold, before anything is written.

    The labels are text and the coordinates fit ``int64`` (PQ2 types), so the writer never
    replaces an earlier table with one its own reader refuses, or fails halfway in pyarrow.
    """
    for index, record in enumerate(records):
        for name in _LABELS:
            value = getattr(record, name)
            if not isinstance(value, str):
                raise ValueError(f"Plane {index} to write: its {name} must be text; got {value!r}.")
        if not record.position_id.strip():
            raise ValueError(
                f"Plane of {record.source_relative_path} to write has no position_id: every "
                "plane needs the XY position of its image within its technical repeat."
            )
        for name in ("z", "t"):
            if getattr(record, name) > _INT64_MAX:
                raise ValueError(
                    f"Plane of {record.source_relative_path} to write: its {name} coordinate "
                    f"{getattr(record, name)} is above the table's limit {_INT64_MAX}."
                )


def arrow_table(records: list[PlaneRecord], ids: tuple[str, ...]) -> object:
    """Return the ``pyarrow.Table`` of ``records`` with the columns of ``ids`` (sorted).

    The rows are cut into chunks of at most :data:`ROW_GROUP_ROWS`, so that every list
    column's offsets fit ``int32`` (PQ5).
    """
    pa, _ = pyarrow_modules()
    types = {
        "string": pa.string(),
        "int64": pa.int64(),
        "double": pa.float64(),
        "list<int32>": pa.list_(pa.int32()),
        "list<int64>": pa.list_(pa.int64()),
    }
    schema = pa.schema([(name, types[kind]) for name, kind in column_types(ids)])
    batches = [
        pa.record_batch(
            _batch_arrays(pa, records[start : start + ROW_GROUP_ROWS], ids, schema), schema=schema
        )
        for start in range(0, len(records), ROW_GROUP_ROWS)
    ]
    return pa.Table.from_batches(batches, schema=schema)


def _batch_arrays(
    pa: ModuleType, records: list[PlaneRecord], ids: tuple[str, ...], schema: object
) -> list[object]:
    """Return one Arrow array per column of ``schema`` for ``records``."""
    values = _plane_values(records)
    for channel in ids:
        hists = [r.channel_histogram(channel) if r.has_channel(channel) else None for r in records]
        values.update(_channel_values(hists, channel))
        bins, counts = _list_arrays(pa, hists)
        values[channel_column(BINS_FEATURE, channel)] = bins
        values[channel_column(COUNTS_FEATURE, channel)] = counts
    return [
        values[field.name]
        if isinstance(values[field.name], pa.Array)
        else pa.array(values[field.name], type=field.type)
        for field in schema
    ]


def _plane_values(records: list[PlaneRecord]) -> dict[str, list]:
    """Return the 15 plane columns and ``channels`` of ``records`` as Python lists."""
    first = [r.histograms[0] for r in records]
    return {
        "position_id": [r.position_id for r in records],
        "image_file": [r.image_file for r in records],
        "z": [r.z for r in records],
        "t": [r.t for r in records],
        "condition": [r.condition for r in records],
        "biological_repeat": [r.biological_repeat for r in records],
        "technical_repeat": [r.technical_repeat for r in records],
        "source_relative_path": [r.source_relative_path for r in records],
        "plane_id": [r.plane_id for r in records],
        "dtype": [h.dtype.name for h in first],
        "bit_depth": [bit_depth(h.dtype) for h in first],
        "channel_count": [r.channel_count for r in records],
        "total_pixel_count": [int(h.total_pixel_count) for h in first],
        "bin_count": [int(h.bin_count) for h in first],
        "schema_version": [SCHEMA_VERSION] * len(records),
        CHANNELS_COLUMN: [CHANNEL_SEPARATOR.join(r.channels) for r in records],
    }


def _channel_values(hists: list[PlaneHistogram | None], channel: str) -> dict[str, list]:
    """Return the 11 feature columns of one channel; None (null) where it is absent."""
    columns: dict[str, list] = {}

    def put(feature: str, value: object) -> None:
        columns.setdefault(channel_column(feature, channel), []).append(value)

    for hist in hists:
        present = hist is not None
        put("Intensity_MinIntensity", limit_text(hist.pixel_min, hist.dtype) if present else None)
        put("Intensity_MaxIntensity", limit_text(hist.pixel_max, hist.dtype) if present else None)
        put("Histogram_ValidPixelCount", int(hist.valid_pixel_count) if present else None)
        put("Histogram_BinningMin", limit_text(hist.binning_min, hist.dtype) if present else None)
        put("Histogram_BinningMax", limit_text(hist.binning_max, hist.dtype) if present else None)
        for side in ("Underflow", "Overflow"):
            tail = (hist.underflow if side == "Underflow" else hist.overflow) if present else None
            put(f"Histogram_{side}Count", int(tail.count) if present else None)
            put(f"Histogram_{side}Mean", canonical_zero(tail.mean) if present else None)
            put(f"Histogram_{side}Std", canonical_zero(tail.std) if present else None)
    return columns


def _list_arrays(pa: ModuleType, hists: list[PlaneHistogram | None]) -> tuple[object, object]:
    """Return the bins and counts list arrays of one channel, from the dense counts (PQ5).

    Per plane, ``np.flatnonzero`` of the dense counts and the counts there; the lists are
    built from the concatenated values and their offsets, with no loop over bins. An
    absent channel is null, a measured one with no pixel in a bin ``[]`` (PQ3).
    """
    index_parts, count_parts = [], []
    lengths = np.zeros(len(hists), dtype=np.int64)
    absent = np.zeros(len(hists), dtype=bool)
    for row, hist in enumerate(hists):
        if hist is None:
            absent[row] = True
            continue
        index = np.flatnonzero(hist.counts)
        index_parts.append(index.astype(np.int32))
        count_parts.append(hist.counts[index].astype(np.int64))
        lengths[row] = index.size
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    bins = np.concatenate(index_parts) if index_parts else np.zeros(0, np.int32)
    counts = np.concatenate(count_parts) if count_parts else np.zeros(0, np.int64)
    mask = pa.array(absent) if absent.any() else None
    offsets_array = pa.array(offsets, type=pa.int32())
    return (
        pa.ListArray.from_arrays(offsets_array, pa.array(bins, type=pa.int32()), mask=mask),
        pa.ListArray.from_arrays(offsets_array, pa.array(counts, type=pa.int64()), mask=mask),
    )


def limit_text(value: int | float | None, dtype: np.dtype) -> str | None:
    """Return a limit's text as version 5 wrote it: None (null) when there is none.

    An integer dtype: the decimal integer. A float dtype: the shortest round-trip ``repr`` of
    the float64 value, ``0.0`` for a zero of either sign (#105). The reader refuses any other
    spelling, so one value has one text and one content digest (PQ2 types).
    """
    if value is None:
        return None
    if is_integer(dtype):
        return str(int(value))
    return float_text(float(value))


def _refuse_failures(failures: Iterable[ChannelMeasurementFailure], path: Path) -> None:
    """Raise for failed measurements, after removing an earlier table at ``path`` (HV3).

    An earlier run's table left in place would read as this run's, so it is removed and
    the error names it (``ChannelMeasurementError.removed``).
    """
    try:
        check_measurements(failures)
    except ChannelMeasurementError as error:
        if not path.is_file():
            raise
        path.unlink()
        raise ChannelMeasurementError(error.failures, removed=str(path)) from None


def read_plane_histograms(path: str | Path) -> list[PlaneRecord]:
    """Read the rows of a table written by :func:`write_plane_histograms`.

    The records of :func:`read_plane_histogram_table`; use that function for the
    header's channel IDs as well.

    Raises
    ------
    PlaneHistogramsError
        As :func:`read_plane_histogram_table`.
    """
    return read_plane_histogram_table(path).records


def read_plane_histogram_table(path: str | Path) -> PlaneHistogramTable:
    """Read and check a ``plane_histograms.parquet``: its channel IDs and its rows.

    Every rule of ADR 0008 PQ4 is a refusal, never a repair: the column names, order and
    types; the schema version; the plane columns, ``channels`` and one bin count per table;
    absent channels all null and listed channels never null (PQ3); for every listed channel,
    two lists of equal length without nulls, bin indices strictly increasing in
    ``[0, bin_count)``, positive counts summing to valid minus underflow minus overflow;
    finite tail moments that are never ``-0.0``; limits in version 5's text; and every check
    of version 5 (the rebuilt :class:`PlaneRecord` and :class:`PlaneHistogram`).

    Raises
    ------
    PlaneHistogramsError
        If the file breaks a rule; ``reason`` names the rule. A table of schema version 1
        to 5 (a ``plane_histograms.csv``, or a Parquet file holding that value) is refused
        by that value alone, naming version 6 and how to recompute it (PQ7).
    ImportError
        If ``pyarrow`` is not installed.
    """
    table = _read_arrow(path)
    ids, records = check_table(table, path)
    return PlaneHistogramTable(ids, records)


def content_sha256(path: str | Path) -> str:
    """Return the table's content digest (ADR 0008 PQ6): its identity, not its bytes.

    The SHA-256 (lowercase hex) of the canonical serialisation of the decoded table, after
    every check of :func:`read_plane_histogram_table`. Compression, encodings, row groups,
    statistics, key-value metadata and the writer's name do not enter it, so tables written
    with other ``pyarrow`` versions or writer settings share it; row order does.

    Raises
    ------
    PlaneHistogramsError
        As :func:`read_plane_histogram_table`: a table that fails a check has no digest.
    """
    table = _read_arrow(path)
    check_table(table, path)
    return content_sha256_of(table)


def read_with_content_sha256(path: str | Path) -> tuple[PlaneHistogramTable, str]:
    """Read and check a table once: :func:`read_plane_histogram_table` and its digest."""
    table = _read_arrow(path)
    ids, records = check_table(table, path)
    return PlaneHistogramTable(ids, records), content_sha256_of(table)


def _read_arrow(path: str | Path) -> object:
    """Return the file's ``pyarrow.Table``; refuse a file that is not Parquet (PQ7)."""
    with open(path, "rb") as handle:
        head = handle.read(len(PARQUET_MAGIC))
    if head != PARQUET_MAGIC:
        _refuse_text_table(path)
    pa, pq = pyarrow_modules()
    try:
        return pq.read_table(path)
    except (pa.ArrowException, OSError, ValueError) as error:
        raise PlaneHistogramsError(
            f"{path} is not a readable Parquet file ({error}). The table is damaged or was not "
            f"written completely; run the preprocessing brick again on this experiment to "
            f"rewrite {OUTPUT_FILENAME}.",
            "not_parquet",
        ) from None


def _refuse_text_table(path: str | Path) -> None:
    """Refuse a file that is not Parquet: by its ``schema_version`` if it is an earlier table.

    Reads the header line and the first row only, never the whole file (a version 5 header
    alone has 131,110 columns for two 16-bit channels).
    """
    import csv

    version = None
    try:
        with open(path, "rb") as handle:
            rows = csv.reader(line.decode("utf-8") for line in _first_lines(handle))
            header, first = next(rows), next(rows)
        version = first[header.index("schema_version")]
    except (UnicodeDecodeError, StopIteration, ValueError, IndexError, csv.Error):
        pass
    if version in EARLIER_VERSIONS:
        raise PlaneHistogramsError(earlier_version_message(path, version), "schema_version_refused")
    raise PlaneHistogramsError(
        f"{path} is not a Parquet file: schema version {SCHEMA_VERSION} of the plane-histogram "
        f"table is a Parquet table ({OUTPUT_FILENAME}), and no other file is read. Run the "
        "preprocessing brick again on this experiment to write it.",
        "not_parquet",
    )


def _first_lines(handle: object) -> Iterator[bytes]:
    """Yield the first two lines of a binary file, nothing after them."""
    for count, line in enumerate(handle):
        if count == 2:
            return
        yield line
