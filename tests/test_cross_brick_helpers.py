"""The public names of the helpers another brick used by their private names (roadmap GR1).

morphobricks-preprocessing reads ``plane_histograms.parquet`` in parts and pools histograms a
few at a time. At normalization v0.12.0 it reached six private names for that:
``content_digest._number_bytes``, ``_string_bytes`` and ``_list_bytes`` (with the tables
``_NUMBERS`` and ``_ELEMENTS``), ``pooling._merge``, ``table_rows._TableState`` and
``table_rows._batch_records``. They are public now as ``content_digest.column_chunk_bytes``,
``pooling.merge_counts``, ``table_rows.TableCheckState`` and ``table_rows.check_batch_records``.
The private names stay as aliases until preprocessing has moved, so a release of it pinned to
v0.12.0 keeps working. Here: the public names are exported, and each gives what the private
route gives, byte for byte, on the Spec's golden tables and on simulated pools.
"""

import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import morphobricks_normalization as package
from morphobricks_normalization import content_digest, count_merge, pooling, table_rows
from morphobricks_normalization.table_format import PlaneHistogramsError

GOLDEN = Path(__file__).parent / "spec_plane_histograms_v6"
VALID = sorted((GOLDEN / "valid").iterdir())
INVALID_PARQUET = sorted(p for p in (GOLDEN / "invalid").iterdir() if p.suffix == ".parquet")

PUBLIC = {
    content_digest: ("column_chunk_bytes",),
    pooling: ("merge_counts",),
    table_rows: ("TableCheckState", "check_batch_records"),
}


@pytest.mark.parametrize(("module", "name"), [(m, n) for m, ns in PUBLIC.items() for n in ns])
def test_the_public_names_are_in_their_module_and_the_package(module, name):
    assert name in module.__all__
    assert name in package.__all__
    assert getattr(package, name) is getattr(module, name)
    assert getattr(module, name).__doc__


def test_the_private_names_of_v0_12_0_still_work():
    assert pooling._merge is pooling.merge_counts is count_merge.merge_counts
    assert table_rows._TableState is table_rows.TableCheckState
    assert table_rows._batch_records is table_rows.check_batch_records
    for name in ("_number_bytes", "_string_bytes", "_list_bytes", "_NUMBERS", "_ELEMENTS"):
        assert hasattr(content_digest, name)


def _private_chunk_bytes(chunk, kind):
    # preprocessing's histogram_parts._column_bytes, word for word, on the private names.
    if kind in content_digest._NUMBERS:
        return content_digest._number_bytes(chunk, content_digest._NUMBERS[kind])
    if kind == content_digest.STRING:
        return content_digest._string_bytes(chunk.to_pylist())
    return content_digest._list_bytes(chunk, content_digest._ELEMENTS[kind])


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.stem)
@pytest.mark.parametrize("rows", [1, 2, 1000])
def test_column_chunk_bytes_is_the_private_serialisation_in_every_part(path, rows):
    file = pq.ParquetFile(path)
    whole = pq.read_table(path)
    for column in whole.schema:
        kind = table_rows.type_name(column.type)
        public, private = [], []
        for batch in file.iter_batches(batch_size=rows, columns=[column.name]):
            public.append(content_digest.column_chunk_bytes(batch.column(0), kind))
            private.append(_private_chunk_bytes(batch.column(0), kind))
        assert public == private
        joined = b"".join(
            content_digest.column_chunk_bytes(chunk, kind)
            for chunk in whole.column(column.name).chunks
        )
        assert b"".join(public) == joined


def test_column_chunk_bytes_covers_nulls_of_every_kind():
    chunks = {
        "string": pa.array(["a", None, "é"], pa.string()),
        "int64": pa.array([1, None, -(2**63)], pa.int64()),
        "double": pa.array([0.5, None, -0.0], pa.float64()),
        "list<int32>": pa.array([[0, 3], None, []], pa.list_(pa.int32())),
        "list<int64>": pa.array([[7, 2**40], None, []], pa.list_(pa.int64())),
    }
    for kind, chunk in chunks.items():
        assert table_rows.type_name(chunk.type) == kind
        assert content_digest.column_chunk_bytes(chunk, kind) == _private_chunk_bytes(chunk, kind)
    with pytest.raises(KeyError):
        content_digest.column_chunk_bytes(chunks["string"], "bool")


def _parts(path, rows, state_type, check):
    """Check a table batch by batch as preprocessing does; the records, or the refusal."""
    try:
        file = pq.ParquetFile(path)
        first = next(file.iter_batches(batch_size=1), None)
        head = pa.Table.from_batches([first] if first else [], schema=file.schema_arrow)
        ids, _ = table_rows.check_table(head, path)
        state, start, records = state_type(), 0, []
        for batch in file.iter_batches(batch_size=rows):
            records.extend(check(batch, ids, path, start, state))
            start += batch.num_rows
    except PlaneHistogramsError as exc:
        return ("refused", exc.reason, str(exc))
    except pa.ArrowException as exc:  # a file pyarrow cannot read (pi24_truncated_file)
        return ("unreadable", type(exc).__name__, str(exc))
    return ("records", pickle.dumps(records))


@pytest.mark.parametrize("path", VALID + INVALID_PARQUET, ids=lambda p: p.stem)
@pytest.mark.parametrize("rows", [1, 3])
def test_check_batch_records_is_the_private_row_check(path, rows):
    public = _parts(path, rows, table_rows.TableCheckState, table_rows.check_batch_records)
    private = _parts(path, rows, table_rows._TableState, table_rows._batch_records)
    assert public == private


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.stem)
def test_valid_tables_checked_in_parts_are_the_whole_tables_records(path):
    _, whole = table_rows.check_table(pq.read_table(path), path)
    parts = _parts(path, 1, table_rows.TableCheckState, table_rows.check_batch_records)
    assert parts == ("records", pickle.dumps(whole))


def _pools(seed):
    rng = np.random.default_rng(seed)
    integer = [np.unique(rng.integers(-50, 500, size=n)).astype(float) for n in (40, 1, 90, 0)]
    floats = [np.unique(rng.normal(size=n)) for n in (30, 60)]
    wide = [np.array([-(2.0**60), 3.0]), np.array([3.0, 2.0**60])]
    for values in (integer, floats, wide, integer + floats):
        counts = [rng.integers(1, 2**40, size=v.size, dtype=np.int64) for v in values]
        yield values, counts


@pytest.mark.parametrize("seed", range(3))
def test_merge_counts_is_the_private_merge(seed):
    for values, counts in _pools(seed):
        public = pooling.merge_counts(values, counts)
        private = pooling._merge(values, counts)
        for got, expected in zip(public, private, strict=True):
            assert got.dtype == expected.dtype
            assert got.tobytes() == expected.tobytes()
