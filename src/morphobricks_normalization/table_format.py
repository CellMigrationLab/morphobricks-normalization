"""The layout of ``plane_histograms.parquet``, schema version 6 (MorphoBricks-Spec ADR 0008).

One row per XYC plane (N41): the 15 plane columns, the presence column ``channels`` (HV1),
then for every channel ID of the experiment, sorted, its 11 feature columns of version 5 and
two list columns, ``Histogram_Bins_<ID>`` (the indices of the non-zero bins) and
``Histogram_Counts_<ID>`` (their counts): ``16 + 13 x (number of IDs)`` columns, whatever the
bin count (PQ2). The column types are fixed (:data:`PLANE_TYPES`, :data:`CHANNEL_TYPES`).

This module holds the names, types and refusal of the format; it imports nothing beyond the
standard library, so the reader, the writer and the content digest share one definition.
"""

from __future__ import annotations

from collections.abc import Iterable

from .channels import check_channel_ids

SCHEMA_VERSION = 6
OUTPUT_FILENAME = "plane_histograms.parquet"
# The file name of versions 1 to 5, refused by its schema_version value (PQ7).
EARLIER_FILENAME = "plane_histograms.csv"
EARLIER_VERSIONS = ("1", "2", "3", "4", "5")

# The Arrow types of the format, by name (``string`` is not ``large_string``, ``list`` is not
# ``large_list``; ADR 0008 PQ2 types).
STRING, INT64, DOUBLE, BINS_TYPE, COUNTS_TYPE = (
    "string",
    "int64",
    "double",
    "list<int32>",
    "list<int64>",
)

PLANE_TYPES = (
    ("position_id", STRING),
    ("image_file", STRING),
    ("z", INT64),
    ("t", INT64),
    ("condition", STRING),
    ("biological_repeat", STRING),
    ("technical_repeat", STRING),
    ("source_relative_path", STRING),
    ("plane_id", STRING),
    ("dtype", STRING),
    ("bit_depth", INT64),
    ("channel_count", INT64),
    ("total_pixel_count", INT64),
    ("bin_count", INT64),
    ("schema_version", INT64),
)
METADATA_COLUMNS = tuple(name for name, _ in PLANE_TYPES)
# The presence column (HV1), right after the plane columns.
CHANNELS_COLUMN = "channels"
CHANNEL_SEPARATOR = ";"
BINS_FEATURE = "Histogram_Bins"
COUNTS_FEATURE = "Histogram_Counts"
LIMIT_FEATURES = (
    "Intensity_MinIntensity",
    "Intensity_MaxIntensity",
    "Histogram_BinningMin",
    "Histogram_BinningMax",
)
CHANNEL_TYPES = (
    ("Intensity_MinIntensity", STRING),
    ("Intensity_MaxIntensity", STRING),
    ("Histogram_ValidPixelCount", INT64),
    ("Histogram_BinningMin", STRING),
    ("Histogram_BinningMax", STRING),
    ("Histogram_UnderflowCount", INT64),
    ("Histogram_UnderflowMean", DOUBLE),
    ("Histogram_UnderflowStd", DOUBLE),
    ("Histogram_OverflowCount", INT64),
    ("Histogram_OverflowMean", DOUBLE),
    ("Histogram_OverflowStd", DOUBLE),
    (BINS_FEATURE, BINS_TYPE),
    (COUNTS_FEATURE, COUNTS_TYPE),
)
CHANNEL_FEATURES = tuple(feature for feature, _ in CHANNEL_TYPES)
# The parameter-less feature whose columns name the table's channel IDs (HV2).
ID_FEATURE = "Histogram_ValidPixelCount"
LEADING = len(PLANE_TYPES) + 1

# Writer profile (PQ5): one environment writes the same bytes for the same rows. A row group
# holds at most 32,767 rows, so one row group's list column (at most 65,536 elements a row)
# always fits list's int32 offsets.
ROW_GROUP_ROWS = 32_767
WRITER_PROFILE = {
    "compression": "zstd",
    "compression_level": 3,
    "use_dictionary": True,
    "write_statistics": False,
    "write_page_checksum": True,
    "store_schema": False,
    "row_group_size": ROW_GROUP_ROWS,
}
PYARROW_REQUIREMENT = "pyarrow>=18"

# Why a table is refused (``PlaneHistogramsError.reason``): the reasons of the Spec's reference
# checker (``tools/plane_histograms_v6.py``) for what this reader checks itself, and
# ``histogram`` for an invariant of contract §1.2.2 that the rebuilt PlaneHistogram refuses
# (the reference's ``pixel_counts``, ``limits`` and ``tail_moments``).
REASONS = (
    "not_parquet",
    "schema_version_refused",
    "schema_version_unknown",
    "header",
    "column_type",
    "no_rows",
    "plane_value",
    "dtype",
    "bin_count_range",
    "plane_id",
    "channel_id",
    "channels_cell",
    "image_channels",
    "bin_count_differs",
    "duplicate_plane",
    "absent_has_value",
    "present_null",
    "float_value",
    "limit_text",
    "lists_length",
    "null_element",
    "bins_order",
    "bins_range",
    "counts_not_positive",
    "counts_sum",
    "histogram",
)


class PlaneHistogramsError(ValueError):
    """Raised when a file is not a valid ``plane_histograms.parquet`` (schema version 6).

    Attributes
    ----------
    reason
        Which rule the table breaks, one of :data:`REASONS`.
    """

    def __init__(self, message: str, reason: str = "header") -> None:
        if reason not in REASONS:
            raise AssertionError(f"unknown reason {reason!r}")
        super().__init__(message)
        self.reason = reason


# The name of the error before schema version 6. Kept as the same class, so the calling bricks
# that catch it keep working until they name PlaneHistogramsError.
CsvFormatError = PlaneHistogramsError


def channel_column(feature: str, channel: str) -> str:
    """Column name of a per-channel feature, e.g. ``Intensity_MinIntensity_DNA``."""
    return f"{feature}_{channel}"


def channel_columns(channel: str) -> list[str]:
    """Return the 13 columns of ``channel``, in table order."""
    return [channel_column(feature, channel) for feature in CHANNEL_FEATURES]


def column_types(channel_ids: Iterable[str]) -> list[tuple[str, str]]:
    """Return ``(name, type)`` of every column of a table of these channel IDs (sorted here)."""
    columns = [*PLANE_TYPES, (CHANNELS_COLUMN, STRING)]
    for channel in sorted(channel_ids):
        columns.extend((channel_column(feature, channel), kind) for feature, kind in CHANNEL_TYPES)
    return columns


def table_header(channel_ids: Iterable[str]) -> list[str]:
    """Return the column names of a table of these channel IDs, sorted here.

    Every writer of a parallel shard gives the experiment's full list, so shards share one
    header (ADR 0003, details). The names do not depend on the bin count (PQ2).
    """
    ids = check_channel_ids(channel_ids, "The table's channel IDs")
    return [name for name, _ in column_types(ids)]


def header_channels(header: list[str]) -> tuple[str, ...] | None:
    """Return the channel IDs (sorted) a version 6 header names, or None.

    The IDs are the tokens of the ``Histogram_ValidPixelCount_<ID>`` columns (HV2), never a
    split on ``_``; the header must then be exactly the columns of those IDs. Whether each ID
    is a canonical channel ID is checked apart (reason ``channel_id``).
    """
    if header[:LEADING] != [*METADATA_COLUMNS, CHANNELS_COLUMN]:
        return None
    prefix = f"{ID_FEATURE}_"
    ids = [name[len(prefix) :] for name in header[LEADING:] if name.startswith(prefix)]
    if not ids or len(set(ids)) != len(ids) or any(not i for i in ids):
        return None
    if header != [name for name, _ in column_types(ids)]:
        return None
    return tuple(sorted(ids))


def earlier_version_message(path: object, version: str) -> str:
    """Return the refusal of a table of an earlier schema version (PQ7, contract §9.1).

    A table is recomputed, never converted (ADR 0002 AR10): there is no reader of an earlier
    layout and no converter.
    """
    what = {
        "5": "one text column per histogram bin in plane_histograms.csv",
        "4": "its channels named by their index in the image (C0, C1, ...)",
        "3": "its channels named by index and without the underflow and overflow columns",
    }.get(version, "one row per channel")
    return (
        f"{path}: This plane-histogram table was written with schema version {version}, {what}. "
        f"This version reads schema version {SCHEMA_VERSION} only ({OUTPUT_FILENAME}, one "
        "Parquet table); old tables are not converted. Run the preprocessing brick again on "
        f"this experiment: it recomputes the table as {OUTPUT_FILENAME} (schema version "
        f"{SCHEMA_VERSION})."
    )
