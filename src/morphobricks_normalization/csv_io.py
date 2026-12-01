"""The former module of the plane-histogram table, kept so the calling bricks' imports work.

Since schema version 6 (MorphoBricks-Spec ADR 0008) the table is ``plane_histograms.parquet``,
read and written by :mod:`~morphobricks_normalization.parquet_io`, with its layout in
:mod:`~morphobricks_normalization.table_format`. This module re-exports their public names
under the old import path (``from morphobricks_normalization.csv_io import ...``), including
``CsvFormatError``, the same class as ``PlaneHistogramsError``. It holds no reader or writer of
its own: there is no CSV reader of any version (PQ7). New code imports from the package or
from :mod:`~morphobricks_normalization.parquet_io`; this module goes once the calling bricks
have moved.
"""

from __future__ import annotations

from .parquet_io import (
    PlaneHistogramTable,
    content_sha256,
    read_plane_histogram_table,
    read_plane_histograms,
    read_with_content_sha256,
    write_plane_histograms,
)
from .table_format import (
    CHANNEL_FEATURES,
    CHANNEL_SEPARATOR,
    CHANNELS_COLUMN,
    METADATA_COLUMNS,
    OUTPUT_FILENAME,
    SCHEMA_VERSION,
    CsvFormatError,
    PlaneHistogramsError,
    channel_column,
    channel_columns,
    header_channels,
    table_header,
)

__all__ = [
    "CHANNELS_COLUMN",
    "CHANNEL_FEATURES",
    "CHANNEL_SEPARATOR",
    "METADATA_COLUMNS",
    "OUTPUT_FILENAME",
    "SCHEMA_VERSION",
    "CsvFormatError",
    "PlaneHistogramTable",
    "PlaneHistogramsError",
    "channel_column",
    "channel_columns",
    "content_sha256",
    "header_channels",
    "read_plane_histogram_table",
    "read_plane_histograms",
    "read_with_content_sha256",
    "table_header",
    "write_plane_histograms",
]
