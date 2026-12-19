"""The content digest of a plane-histogram table (MorphoBricks-Spec ADR 0008 PQ6).

``content_sha256`` is the lowercase hex SHA-256 of a canonical serialisation of the decoded,
checked table, every integer little-endian:

1. the ASCII preamble ``MorphoBricks plane_histograms schema_version 6 content`` and a newline;
2. ``u64`` row count, ``u64`` column count;
3. for every column in file order: ``u64`` byte length and the UTF-8 name, a ``u8`` type code
   (``string`` 1, ``int64`` 2, ``double`` 3, ``list<int32>`` 4, ``list<int64>`` 5); then for
   every row ``u8 0`` for null, or ``u8 1`` and the value: a string as ``u64`` byte length and
   UTF-8; an ``int64`` as ``i64``; a ``double`` as its IEEE 754 binary64 bits; a list as
   ``u64`` length and its elements as ``i32`` (bins) or ``i64`` (counts).

Compression, encodings, page and row-group boundaries, statistics, key-value metadata and the
writer's name never enter it; row order does. It reproduces the digests of the Spec's golden
tables (``tools/plane_histograms_v6/README.md``). Numbers and lists are serialised with NumPy,
a column at a time; only strings and list rows are visited one row at a time, never a bin.

The table is a ``pyarrow.Table`` that passed :func:`~morphobricks_normalization.table_rows.
check_table`; this module never imports ``pyarrow`` and does no I/O.

:func:`column_chunk_bytes` is the serialisation of step 3 for one chunk of one column, public
so that a brick reading the table in parts (morphobricks-preprocessing) hashes the same bytes
without reaching into this module's private helpers (roadmap GR1).
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np

from .table_format import BINS_TYPE, COUNTS_TYPE, DOUBLE, INT64, STRING
from .table_rows import type_name

CONTENT_PREAMBLE = b"MorphoBricks plane_histograms schema_version 6 content\n"
TYPE_CODES = {STRING: 1, INT64: 2, DOUBLE: 3, BINS_TYPE: 4, COUNTS_TYPE: 5}
_NUMBERS = {INT64: "<i8", DOUBLE: "<f8"}
_ELEMENTS = {BINS_TYPE: "<i4", COUNTS_TYPE: "<i8"}

__all__ = ["CONTENT_PREAMBLE", "TYPE_CODES", "column_chunk_bytes", "content_sha256_of"]


def content_sha256_of(table: object) -> str:
    """Return the content digest of a checked ``pyarrow.Table`` (ADR 0008 PQ6)."""
    digest = hashlib.sha256(CONTENT_PREAMBLE)
    digest.update(struct.pack("<QQ", table.num_rows, table.num_columns))
    for column in table.schema:
        kind = type_name(column.type)
        name = column.name.encode("utf-8")
        digest.update(struct.pack("<Q", len(name)) + name + struct.pack("<B", TYPE_CODES[kind]))
        for chunk in table.column(column.name).chunks:
            digest.update(column_chunk_bytes(chunk, kind))
    return digest.hexdigest()


def column_chunk_bytes(chunk: object, kind: str) -> bytes:
    """Return the bytes of one chunk of a column as :func:`content_sha256_of` hashes them.

    Parameters
    ----------
    chunk : pyarrow.Array
        Consecutive rows of one column of a checked table (a chunk of a ``pyarrow.Table``
        column, or the column of a record batch).
    kind : str
        The column's type name, as :func:`~morphobricks_normalization.table_rows.type_name`
        gives it: ``string``, ``int64``, ``double``, ``list<int32>`` or ``list<int64>``.

    Returns
    -------
    bytes
        For every row, ``u8 0`` for null or ``u8 1`` and the value (module docstring, step 3).
        The column's name and type code are not included. Concatenating the bytes of
        consecutive chunks gives the bytes of the whole column, so a table may be hashed one
        part at a time.

    Raises
    ------
    KeyError
        For a ``kind`` that is none of the five.
    """
    if kind in _NUMBERS:
        return _number_bytes(chunk, _NUMBERS[kind])
    if kind == STRING:
        return _string_bytes(chunk.to_pylist())
    return _list_bytes(chunk, _ELEMENTS[kind])


def _nulls(chunk: object) -> np.ndarray:
    return np.asarray(chunk.is_null().to_numpy(zero_copy_only=False), dtype=bool)


def _number_bytes(chunk: object, element: str) -> bytes:
    """Serialise an ``int64`` or ``double`` column: a flag byte, then the value unless null."""
    null = _nulls(chunk)
    values = np.asarray(chunk.fill_null(0).to_numpy(zero_copy_only=False)).astype(element)
    cells = np.empty((null.size, 9), dtype=np.uint8)
    cells[:, 0] = ~null
    cells[:, 1:] = values.view(np.uint8).reshape(-1, 8)
    keep = np.ones(cells.shape, dtype=bool)
    keep[:, 1:] = ~null[:, None]
    return cells[keep].tobytes()


def _string_bytes(values: list[str | None]) -> bytes:
    """Serialise a ``string`` column: a flag byte, then the length and UTF-8 unless null."""
    out = []
    for value in values:
        if value is None:
            out.append(b"\x00")
            continue
        text = value.encode("utf-8")
        out.append(b"\x01" + struct.pack("<Q", len(text)) + text)
    return b"".join(out)


def _list_bytes(chunk: object, element: str) -> bytes:
    """Serialise a list column: a flag byte, then the length and elements unless null."""
    null = _nulls(chunk)
    offsets = np.asarray(chunk.offsets.to_numpy(zero_copy_only=False), dtype=np.int64)
    values = np.asarray(chunk.values.to_numpy(zero_copy_only=False)).astype(element)
    out = []
    for row, is_null in enumerate(null.tolist()):
        if is_null:
            out.append(b"\x00")
            continue
        start, end = offsets[row], offsets[row + 1]
        out.append(b"\x01" + struct.pack("<Q", end - start) + values[start:end].tobytes())
    return b"".join(out)
