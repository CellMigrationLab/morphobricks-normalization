"""Check a decoded ``plane_histograms.parquet`` and rebuild its records (ADR 0008 PQ4).

Every rule is a refusal, never a repair. The column names, order and types and the schema
version are checked on the whole table; the plane columns, ``channels`` and each channel's
scalar columns row by row; the two list columns of every channel at once, with NumPy over
their offsets and values (no loop over bins, PQ5). Then each row is rebuilt as version 5's
:class:`~morphobricks_normalization.records.PlaneRecord` with one
:class:`~morphobricks_normalization.histogram.PlaneHistogram` (dense counts) per listed
channel, which runs every invariant of version 5 as well (contract §1.2.2).

The table is given as a ``pyarrow.Table``; this module calls its methods but never imports
``pyarrow`` and does no I/O.

:class:`TableCheckState` and :func:`check_batch_records` are the row checks of
:func:`check_table` for one record batch at a time, public so that a brick reading the table
in parts (morphobricks-preprocessing) runs the same checks without reaching into this module's
private helpers (roadmap GR1).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import NoReturn

import numpy as np

from .channels import CHANNEL_ID_PATTERN
from .dtypes import FLOAT_DTYPES, INTEGER_DTYPES, bit_depth, is_integer, validate_bin_count
from .histogram import EMPTY_TAIL, HistogramTail, PlaneHistogram
from .records import PlaneRecord, make_plane_id
from .table_format import (
    BINS_FEATURE,
    CHANNEL_FEATURES,
    CHANNEL_SEPARATOR,
    CHANNELS_COLUMN,
    COUNTS_FEATURE,
    EARLIER_VERSIONS,
    LIMIT_FEATURES,
    METADATA_COLUMNS,
    OUTPUT_FILENAME,
    SCHEMA_VERSION,
    PlaneHistogramsError,
    channel_column,
    column_types,
    earlier_version_message,
    header_channels,
)

_SUPPORTED = {dtype.name: dtype for dtype in (*INTEGER_DTYPES, *FLOAT_DTYPES)}
_INTEGER_TEXT = re.compile(r"-?(0|[1-9][0-9]*)")
_SCALARS = CHANNEL_FEATURES[:-2]
_TAIL_FLOATS = tuple(
    f"Histogram_{side}{part}" for side in ("Underflow", "Overflow") for part in ("Mean", "Std")
)
_REQUIRED = (
    "Histogram_ValidPixelCount",
    "Histogram_UnderflowCount",
    "Histogram_OverflowCount",
    *_TAIL_FLOATS,
)
_FIX = f"Run the preprocessing brick again on this experiment to rewrite {OUTPUT_FILENAME}."


__all__ = ["TableCheckState", "check_batch_records", "check_table", "type_name"]


@dataclass
class TableCheckState:
    """What the rows checked so far fix: the bin count, the planes and each image's channels.

    Start a table with an empty state and pass the same one to :func:`check_batch_records` for
    every batch, in file order, so later rows are checked against earlier ones (one bin count,
    no repeated ``plane_id``, one channel list per image).
    """

    bin_count: int | None = None
    planes: dict[str, int] = field(default_factory=dict)
    images: dict[str, str] = field(default_factory=dict)


_TableState = TableCheckState  # The old private name, kept for bricks pinned to v0.12.0 (GR1).


def _refuse(path: object, reason: str, message: str, row: int | None = None) -> NoReturn:
    where = f"{path}, row {row + 1}" if row is not None else f"{path}"
    raise PlaneHistogramsError(f"{where}: {message} {_FIX}", reason)


def type_name(arrow_type: object) -> str:
    """Return the format's name of an Arrow type: ``list<int32>`` for a list of int32.

    Only ``list`` is named ``list<...>``: ``large_list`` and ``fixed_size_list`` keep their
    own names and are refused (PQ2 types).
    """
    text = str(arrow_type)
    if text.startswith("list<"):
        return f"list<{arrow_type.value_type}>"
    return text


def check_table(table: object, path: object) -> tuple[tuple[str, ...], list[PlaneRecord]]:
    """Check every rule of ADR 0008 PQ4; return the header's channel IDs and the records.

    Raises
    ------
    PlaneHistogramsError
        At the first rule broken, its ``reason`` naming the rule and the message the file,
        the row (counted from 1) and the column.
    """
    names = table.column_names
    if "schema_version" in names and table.num_rows:
        first = table.column("schema_version")[0].as_py()
        if str(first) in EARLIER_VERSIONS:
            raise PlaneHistogramsError(
                earlier_version_message(path, str(first)), "schema_version_refused"
            )
    ids = header_channels(names)
    if ids is None:
        _refuse(
            path,
            "header",
            "the columns are not those of schema version 6: the 15 plane columns, "
            f"'{CHANNELS_COLUMN}', then for every channel ID in sorted order its 13 columns, "
            "ending with Histogram_Bins_<ID> and Histogram_Counts_<ID>.",
        )
    for (name, kind), column in zip(column_types(ids), table.schema, strict=True):
        if type_name(column.type) != kind:
            _refuse(path, "column_type", f"column {name} is {column.type}; version 6 has {kind}.")
    bad = [channel for channel in ids if not CHANNEL_ID_PATTERN.fullmatch(channel)]
    if bad:
        _refuse(
            path,
            "channel_id",
            f"its columns name channel(s) {', '.join(map(repr, bad))}, which are not canonical "
            "channel IDs (a letter, then letters and digits, with single '_' between parts).",
        )
    if table.num_rows == 0:
        _refuse(path, "no_rows", "the table has its columns but no rows, so it holds no planes.")
    state, records, start = TableCheckState(), [], 0
    for batch in table.to_batches():
        records.extend(check_batch_records(batch, ids, path, start, state))
        start += batch.num_rows
    return ids, records


class _Lists:
    """One list column of a record batch as NumPy arrays (absolute offsets into ``values``)."""

    def __init__(self, array: object) -> None:
        self.null = np.asarray(array.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        self.offsets = np.asarray(array.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
        values = array.values
        self.element_null = np.asarray(values.is_null().to_numpy(zero_copy_only=False), dtype=bool)
        self.values = np.asarray(values.fill_null(0).to_numpy(zero_copy_only=False))
        self.lengths = np.diff(self.offsets)

    def row(self, index: int) -> np.ndarray:
        """Return the values of one row."""
        return self.values[self.offsets[index] : self.offsets[index + 1]]

    def element_rows(self) -> tuple[np.ndarray, slice]:
        """Return the row of every element of the batch's rows, and their slice of values."""
        rows = np.repeat(np.arange(self.lengths.size), self.lengths)
        return rows, slice(int(self.offsets[0]), int(self.offsets[-1]))


def check_batch_records(
    batch: object, ids: tuple[str, ...], path: object, start: int, state: TableCheckState
) -> list[PlaneRecord]:
    """Check the rows of one record batch and rebuild them as records.

    The row checks of :func:`check_table`, which runs this on every batch of the table; the
    header (column names, order and types, schema version) is checked by :func:`check_table`
    alone, so check it first, for instance on the table's first row.

    Parameters
    ----------
    batch : pyarrow.RecordBatch
        Consecutive rows of a table whose header passed :func:`check_table`.
    ids : tuple of str
        The header's channel IDs, as :func:`check_table` returns them.
    path : object
        The file, named in refusals.
    start : int
        The index of the batch's first row in the table, named in refusals.
    state : TableCheckState
        The state of the rows before this batch; updated with this batch's rows.

    Returns
    -------
    list of PlaneRecord
        One record per row, in order.

    Raises
    ------
    PlaneHistogramsError
        For the first row that breaks a rule of the table.
    """
    plane = {name: batch.column(name).to_pylist() for name in (*METADATA_COLUMNS, CHANNELS_COLUMN)}
    scalars = {
        channel: {f: batch.column(channel_column(f, channel)).to_pylist() for f in _SCALARS}
        for channel in ids
    }
    lists = {
        channel: (
            _Lists(batch.column(channel_column(BINS_FEATURE, channel))),
            _Lists(batch.column(channel_column(COUNTS_FEATURE, channel))),
        )
        for channel in ids
    }
    rows = []
    for local in range(batch.num_rows):
        meta = {name: values[local] for name, values in plane.items()}
        present = _check_plane(meta, ids, path, start + local, state)
        for channel in ids:
            values = {feature: scalars[channel][feature][local] for feature in _SCALARS}
            bins, counts = lists[channel]
            nulls = (bins.null[local], counts.null[local])
            _check_scalars(values, nulls, channel in present, channel, path, start + local, meta)
        rows.append((meta, present))
    for channel in ids:
        expected = np.array(
            [_in_bins(scalars[channel], local) for local in range(batch.num_rows)], dtype=object
        )
        listed = np.array([channel in present for _, present in rows], dtype=bool)
        _check_lists(*lists[channel], listed, expected, (path, start, channel, state.bin_count))
    return [
        _record(meta, present, scalars, lists, local, (path, start + local))
        for local, (meta, present) in enumerate(rows)
    ]


_batch_records = check_batch_records  # The old private name, kept for v0.12.0's callers (GR1).


def _check_plane(
    meta: dict, ids: tuple[str, ...], path: object, row: int, state: TableCheckState
) -> tuple[str, ...]:
    """Check one row's plane columns and ``channels``; return the listed channel IDs."""
    nulls = [name for name, value in meta.items() if value is None]
    if nulls:
        _refuse(path, "plane_value", f"plane column(s) {', '.join(nulls)} are null.", row)
    version = meta["schema_version"]
    if version != SCHEMA_VERSION:
        if str(version) in EARLIER_VERSIONS:
            raise PlaneHistogramsError(
                earlier_version_message(path, str(version)), "schema_version_refused"
            )
        _refuse(
            path,
            "schema_version_unknown",
            f"schema version {version} is not supported (this version reads {SCHEMA_VERSION}).",
            row,
        )
    dtype = _SUPPORTED.get(meta["dtype"])
    if dtype is None or meta["bit_depth"] != bit_depth(dtype):
        _refuse(
            path,
            "dtype",
            f"dtype {meta['dtype']!r} with bit_depth {meta['bit_depth']}: the dtype must be one "
            f"of {', '.join(sorted(_SUPPORTED))} and bit_depth its storage bits.",
            row,
        )
    try:
        validate_bin_count(dtype, meta["bin_count"])
    except ValueError as error:
        _refuse(path, "bin_count_range", str(error), row)
    _check_identity(meta, path, row)
    present = _present_channels(meta, ids, path, row)
    _check_against_earlier_rows(meta, path, row, state)
    return present


def _check_identity(meta: dict, path: object, row: int) -> None:
    """Refuse a negative coordinate, a blank position, or a plane_id path, z and t do not give."""
    if meta["z"] < 0 or meta["t"] < 0:
        _refuse(
            path,
            "plane_value",
            f"its z ({meta['z']}) and t ({meta['t']}) coordinates must be whole numbers 0 or "
            "above (coordinates count from 0).",
            row,
        )
    if not meta["position_id"].strip():
        _refuse(
            path,
            "plane_value",
            f"plane of {meta['source_relative_path']} has no position_id: every plane needs "
            "the XY position of its image within its technical repeat.",
            row,
        )
    source = meta["source_relative_path"]
    for column, implied in (
        ("plane_id", make_plane_id(source, z=meta["z"], t=meta["t"])),
        ("image_file", source.rsplit("/", 1)[-1]),
    ):
        if meta[column] != implied:
            _refuse(
                path,
                "plane_id",
                f"its {column} is {meta[column]!r}, but its other columns give {implied!r}. "
                "The table was changed after it was written.",
                row,
            )


def _present_channels(meta: dict, ids: tuple[str, ...], path: object, row: int) -> tuple[str, ...]:
    """Return the row's ``channels``: present IDs in source order, checked against the header."""
    text = meta[CHANNELS_COLUMN]
    present = tuple(text.split(CHANNEL_SEPARATOR)) if text else ()
    problem = None
    if not present:
        problem = "is blank: every plane has at least one channel, listed by channel ID"
    elif len(set(present)) != len(present):
        problem = "lists a channel more than once"
    elif any(channel not in ids for channel in present):
        unknown = [channel for channel in present if channel not in ids]
        problem = f"lists {', '.join(unknown)}, which the header does not have ({', '.join(ids)})"
    elif meta["channel_count"] != len(present):
        problem = f"lists {len(present)} channel(s), but channel_count is {meta['channel_count']}"
    if problem is not None:
        _refuse(path, "channels_cell", f"its {CHANNELS_COLUMN} cell {text!r} {problem}.", row)
    return present


def _check_against_earlier_rows(meta: dict, path: object, row: int, state: TableCheckState) -> None:
    """Refuse a second bin count, a repeated plane, or an image listing other channels."""
    if state.bin_count is None:
        state.bin_count = meta["bin_count"]
    elif meta["bin_count"] != state.bin_count:
        _refuse(
            path,
            "bin_count_differs",
            f"its bin_count is {meta['bin_count']}, but row 1 has {state.bin_count}: all "
            "planes of one table use the same bin count.",
            row,
        )
    plane_id = meta["plane_id"]
    if plane_id in state.planes:
        _refuse(
            path,
            "duplicate_plane",
            f"plane {plane_id} is already in row {state.planes[plane_id] + 1}. Every plane (an "
            "image at one Z and T position) has one row; a repeated row would count its pixels "
            "twice.",
            row,
        )
    state.planes[plane_id] = row
    source, channels = meta["source_relative_path"], meta[CHANNELS_COLUMN]
    if state.images.setdefault(source, channels) != channels:
        _refuse(
            path,
            "image_channels",
            f"image {source} lists {state.images[source]!r} on one plane and {channels!r} on "
            "another; the planes of one image list the same channels.",
            row,
        )


def _check_scalars(
    values: dict,
    list_nulls: tuple[bool, bool],
    present: bool,
    channel: str,
    path: object,
    row: int,
    meta: dict,
) -> None:
    """Check one channel's 11 scalar columns and the nullness of its lists (PQ3)."""
    if not present:
        filled = [channel_column(f, channel) for f, value in values.items() if value is not None]
        filled += [
            channel_column(feature, channel)
            for feature, null in zip((BINS_FEATURE, COUNTS_FEATURE), list_nulls, strict=True)
            if not null
        ]
        if filled:
            _refuse(
                path,
                "absent_has_value",
                f"channel {channel} is absent from this plane (its {CHANNELS_COLUMN} cell does "
                f"not list it), but {', '.join(filled)} hold a value. An absent channel has "
                "null columns: it is not measured, and is never [], 0 or NaN.",
                row,
            )
        return
    nulls = [channel_column(f, channel) for f in _REQUIRED if values[f] is None]
    nulls += [
        channel_column(feature, channel)
        for feature, null in zip((BINS_FEATURE, COUNTS_FEATURE), list_nulls, strict=True)
        if null
    ]
    if nulls:
        _refuse(
            path,
            "present_null",
            f"channel {channel} is listed, but {', '.join(nulls)} are null (a measured channel "
            "with no pixel in a bin has two empty lists, never null ones).",
            row,
        )
    for feature in _REQUIRED[:3]:
        if values[feature] < 0:
            _refuse(path, "plane_value", f"{channel_column(feature, channel)} is negative.", row)
    for feature in _TAIL_FLOATS:
        value = values[feature]
        if not math.isfinite(value) or (value == 0.0 and math.copysign(1.0, value) < 0):
            _refuse(
                path,
                "float_value",
                f"{channel_column(feature, channel)} is {value!r}: a tail mean or standard "
                "deviation is finite, and a zero is written 0.0, never -0.0.",
                row,
            )
    blank = [channel_column(f, channel) for f in LIMIT_FEATURES if values[f] is None]
    if blank and values["Histogram_ValidPixelCount"] > 0:
        _refuse(
            path,
            "histogram",
            f"{', '.join(blank)} {'is' if len(blank) == 1 else 'are'} null, but channel "
            f"{channel} has {values['Histogram_ValidPixelCount']} valid pixel(s): a plane with "
            "valid pixels needs its four finite intensity limits, and none is filled in from "
            "another.",
            row,
        )
    for feature in LIMIT_FEATURES:
        if values[feature] is not None:
            _limit(values[feature], meta["dtype"], (path, row, channel_column(feature, channel)))


def _limit(text: str, dtype_name: str, where: tuple) -> int | float:
    """Parse a limit's text as version 5 writes it; refuse any other spelling (PQ2 types)."""
    dtype = _SUPPORTED[dtype_name]
    if is_integer(dtype):
        info = np.iinfo(dtype)
        # At most 20 digits and a sign: int() of a longer text may exceed Python's limit on
        # digits and raise a ValueError of its own instead of this refusal.
        if (
            len(text) <= 21
            and _INTEGER_TEXT.fullmatch(text)
            and text != "-0"
            and info.min <= int(text) <= info.max
        ):
            return int(text)
        expected = f"a decimal integer in {info.min}..{info.max}, no leading zero or '+'"
    else:
        try:
            value = float(text)
        except ValueError:
            value = None
        if value is not None and text != "-0.0" and repr(value) == text:
            return value
        expected = "the shortest round-trip text of a float64, 0.0 for zero"
    path, row, column = where
    _refuse(
        path,
        "limit_text",
        f"{column} is {text!r}, which is not a {dtype_name} value as the writer writes it "
        f"({expected}); two spellings of one value would give two content digests.",
        row,
    )


def _in_bins(values: dict, local: int) -> int | None:
    """Return valid - underflow - overflow of one row (what its counts must sum to)."""
    valid = values["Histogram_ValidPixelCount"][local]
    if valid is None:
        return None
    return (
        valid - values["Histogram_UnderflowCount"][local] - values["Histogram_OverflowCount"][local]
    )


def _check_lists(
    bins: _Lists, counts: _Lists, listed: np.ndarray, expected: np.ndarray, where: tuple
) -> None:
    """Check the two lists of one channel over a batch's listed rows, with NumPy (PQ4)."""
    path, start, channel, bin_count = where

    def first_bad(rows: np.ndarray, reason: str, message: str) -> None:
        if rows.size:
            _refuse(path, reason, f"channel {channel}: {message}", start + int(rows[0]))

    first_bad(
        np.flatnonzero(listed & (bins.lengths != counts.lengths)),
        "lists_length",
        "Histogram_Bins and Histogram_Counts have different lengths.",
    )
    for lists in (bins, counts):
        rows, span = lists.element_rows()
        first_bad(
            np.unique(rows[lists.element_null[span] & listed[rows]]),
            "null_element",
            "a null inside Histogram_Bins or Histogram_Counts.",
        )
    rows, span = bins.element_rows()
    keep, index = listed[rows], bins.values[span].astype(np.int64)
    same_row = (rows[1:] == rows[:-1]) & keep[1:]
    first_bad(
        np.unique(rows[1:][same_row & (np.diff(index) <= 0)]),
        "bins_order",
        "the bin indices are not strictly increasing.",
    )
    first_bad(
        np.unique(rows[keep & ((index < 0) | (index >= bin_count))]),
        "bins_range",
        f"a bin index is outside [0, {bin_count}).",
    )
    rows, span = counts.element_rows()
    keep, values = listed[rows], counts.values[span].astype(np.int64)
    first_bad(
        np.unique(rows[keep & (values <= 0)]),
        "counts_not_positive",
        "a count is 0 or below (bins with no pixel are not written).",
    )
    totals = np.concatenate(([0], np.cumsum(np.where(keep, values, 0))))
    ends = np.cumsum(counts.lengths)
    sums = totals[ends] - totals[ends - counts.lengths]
    wrong = [r for r in np.flatnonzero(listed) if int(sums[r]) != expected[r]]
    first_bad(
        np.array(wrong, dtype=np.int64),
        "counts_sum",
        "the counts do not sum to valid - underflow - overflow pixels.",
    )


def _record(
    meta: dict, present: tuple[str, ...], scalars: dict, lists: dict, local: int, where: tuple
) -> PlaneRecord:
    """Rebuild one row as version 5's PlaneRecord, with dense counts (its checks run too)."""
    path, row = where
    dtype, bin_count = _SUPPORTED[meta["dtype"]], meta["bin_count"]
    histograms = []
    for channel in present:
        values = {feature: scalars[channel][feature][local] for feature in _SCALARS}
        bins, counts = lists[channel]
        dense = np.zeros(bin_count, dtype=np.int64)
        dense[bins.row(local).astype(np.int64)] = counts.row(local)
        limits = [
            None if values[f] is None else _limit(values[f], meta["dtype"], (path, row, f))
            for f in LIMIT_FEATURES
        ]
        try:
            histograms.append(
                PlaneHistogram(
                    dtype=dtype,
                    bin_count=bin_count,
                    binning_min=limits[2],
                    binning_max=limits[3],
                    counts=dense,
                    total_pixel_count=meta["total_pixel_count"],
                    valid_pixel_count=values["Histogram_ValidPixelCount"],
                    pixel_min=limits[0],
                    pixel_max=limits[1],
                    underflow=_tail(values, "Underflow"),
                    overflow=_tail(values, "Overflow"),
                )
            )
        except ValueError as error:
            _refuse(
                path, "histogram", f"the histogram of channel {channel} is refused: {error}", row
            )
    try:
        return PlaneRecord(
            source_relative_path=meta["source_relative_path"],
            condition=meta["condition"],
            biological_repeat=meta["biological_repeat"],
            technical_repeat=meta["technical_repeat"],
            histograms=histograms,
            z=meta["z"],
            t=meta["t"],
            position_id=meta["position_id"],
            channels=present,
        )
    except ValueError as error:
        _refuse(path, "histogram", str(error), row)


def _tail(values: dict, side: str) -> HistogramTail:
    """Rebuild a tail; an empty one is the shared empty tail."""
    tail = HistogramTail(
        values[f"Histogram_{side}Count"],
        values[f"Histogram_{side}Mean"],
        values[f"Histogram_{side}Std"],
    )
    return EMPTY_TAIL if tail.is_empty else tail
