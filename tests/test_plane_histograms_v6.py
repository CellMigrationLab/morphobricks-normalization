"""The Spec's golden tables of ``plane_histograms.parquet`` schema version 6 (ADR 0008).

``tests/spec_plane_histograms_v6`` is a byte-exact copy of MorphoBricks-Spec
``tools/plane_histograms_v6`` (its tables and catalogue; ``PIN.toml``). Every valid table is
read with its dense counts and its catalogue ``content_sha256`` and written back with the same
content; every invalid table is refused, with no content digest, for the rule the catalogue
names (PQ4, PQ6). Also: the writer profile and row groups (PQ5), the import that leaves
``pyarrow`` unloaded and the missing-``pyarrow`` error (PQ8), and the version 5 refusal (PQ7).
"""

import hashlib
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from morphobricks_normalization import (
    CsvFormatError,
    PlaneHistogramsError,
    PlaneRecord,
    compute_plane_histogram,
    content_sha256,
    parquet_io,
    read_plane_histogram_table,
    read_with_content_sha256,
    table_format,
    write_plane_histograms,
)

GOLDEN = Path(__file__).parent / "spec_plane_histograms_v6"
CATALOGUE = (GOLDEN / "README.md").read_text(encoding="utf-8")
DIGESTS = dict(re.findall(r"^\| `(pv\d\d_\w+)` \|.*\| `([0-9a-f]{64})` \|$", CATALOGUE, re.M))
REASONS = dict(re.findall(r"^\| `(pi\d\d_\w+)` \|.*\| `(\w+)`[^|]*\|$", CATALOGUE, re.M))
VALID = sorted((GOLDEN / "valid").iterdir())
INVALID = sorted((GOLDEN / "invalid").iterdir())
# The reference checker's rules that this reader leaves to the rebuilt PlaneHistogram (the
# invariants of contract §1.2.2), which refuses them with the reason "histogram".
HISTOGRAM_RULES = {"pixel_counts", "limits", "tail_moments"}


def git_tree_id(folder):
    """The git tree-object ID of a folder of plain files (``git write-tree``)."""
    entries = []
    for path in sorted(folder.iterdir()):
        data = path.read_bytes()
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).digest()
        entries.append(b"100644 " + path.name.encode() + b"\0" + blob)
    body = b"".join(entries)
    return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()


def test_the_golden_tables_are_the_pinned_spec_copy():
    pin = tomllib.loads((GOLDEN / "PIN.toml").read_text(encoding="utf-8"))
    readme = (GOLDEN / "README.md").read_bytes()
    assert (
        hashlib.sha1(b"blob %d\0" % len(readme) + readme).hexdigest() == pin["hashes"]["README.md"]
    )
    for folder in ("valid", "invalid"):
        assert git_tree_id(GOLDEN / folder) == pin["hashes"][folder], folder
    assert len(VALID) == 6 and len(INVALID) == 36
    assert set(DIGESTS) == {p.stem for p in VALID} and set(REASONS) == {p.stem for p in INVALID}


def expected_dense(path):
    """``{(plane_id, channel): dense counts or None}`` built directly from the two lists."""
    table = pq.read_table(path)
    ids = table_format.header_channels(table.column_names)
    out = {}
    for row in range(table.num_rows):
        plane, bins = table.column("plane_id")[row].as_py(), table.column("bin_count")[row].as_py()
        for channel in ids:
            index = table.column(f"Histogram_Bins_{channel}")[row].as_py()
            counts = table.column(f"Histogram_Counts_{channel}")[row].as_py()
            dense = None
            if index is not None:
                dense = [0] * bins
                for i, c in zip(index, counts, strict=True):
                    dense[i] = c
            out[plane, channel] = dense
    return out


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.stem)
def test_valid_tables_are_read_with_their_dense_counts_and_digest(path):
    table, digest = read_with_content_sha256(path)
    assert digest == content_sha256(path) == DIGESTS[path.stem]
    dense = expected_dense(path)
    assert len(table.records) == pq.read_metadata(path).num_rows
    for record in table.records:
        for channel in table.channel_ids:
            want = dense[record.plane_id, channel]
            if want is None:
                assert not record.has_channel(channel)
            else:
                assert record.channel_histogram(channel).counts.tolist() == want


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.stem)
def test_the_writer_rewrites_each_valid_table_with_the_same_content(tmp_path, path):
    table = read_plane_histogram_table(path)
    out = write_plane_histograms(
        table.records, tmp_path / "t.parquet", channel_ids=table.channel_ids
    )
    assert content_sha256(out) == DIGESTS[path.stem]
    # One environment writes the same bytes for the same rows (PQ5).
    again = write_plane_histograms(
        table.records, tmp_path / "u.parquet", channel_ids=table.channel_ids
    )
    assert again.read_bytes() == out.read_bytes()


@pytest.mark.parametrize("path", INVALID, ids=lambda p: p.stem)
def test_invalid_tables_are_refused_with_no_digest_for_the_catalogue_rule(path):
    with pytest.raises(PlaneHistogramsError) as error:
        read_plane_histogram_table(path)
    expected = REASONS[path.stem]
    assert error.value.reason == ("histogram" if expected in HISTOGRAM_RULES else expected)
    assert str(path) in str(error.value)
    with pytest.raises(PlaneHistogramsError):
        content_sha256(path)


def test_a_version_5_table_is_refused_naming_version_6_and_the_fix():
    path = GOLDEN / "invalid" / "pi01_schema_version_5.csv"
    with pytest.raises(CsvFormatError) as error:  # the old name is the same class
        read_plane_histogram_table(path)
    assert error.value.reason == "schema_version_refused"
    assert str(error.value) == (
        f"{path}: This plane-histogram table was written with schema version 5, one text column "
        "per histogram bin in plane_histograms.csv. This version reads schema version 6 only "
        "(plane_histograms.parquet, one Parquet table); old tables are not converted. Run the "
        "preprocessing brick again on this experiment: it recomputes the table as "
        "plane_histograms.parquet (schema version 6)."
    )


def test_import_leaves_pyarrow_unloaded():
    code = "import sys, morphobricks_normalization; print('pyarrow' in sys.modules)"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert done.stdout.strip() == "False"


def record(name, z=0, values=None):
    pixels = values if values is not None else np.arange(16, dtype=np.uint8).reshape(4, 4) + z
    return PlaneRecord(
        f"c/{name}.tif",
        "c",
        "r",
        "t",
        compute_plane_histogram(pixels),
        z=z,
        position_id=name,
        channels=("DNA",),
    )


def test_a_missing_pyarrow_is_an_installation_error_naming_the_requirement(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match=r"needs pyarrow>=18, which is not installed"):
        write_plane_histograms([record("a")], tmp_path / "t.parquet", channel_ids=["DNA"])
    assert not (tmp_path / "t.parquet").exists()


def test_the_writer_profile_and_row_groups(tmp_path, monkeypatch):
    records = [record(f"a{i}", z=i % 3) for i in range(5)]
    one = write_plane_histograms(records, tmp_path / "one.parquet", channel_ids=["DNA"])
    meta = pq.read_metadata(one)
    assert meta.num_row_groups == 1 and meta.metadata is None  # no key-value metadata
    column = meta.row_group(0).column(0)
    assert column.compression == "ZSTD" and not column.is_stats_set
    # Beyond the row-group limit the rows are split (here a limit of 2: 2 + 2 + 1); the
    # content digest ignores row groups, and the reader reads the rows back in order.
    monkeypatch.setattr(parquet_io, "ROW_GROUP_ROWS", 2)
    monkeypatch.setitem(parquet_io.WRITER_PROFILE, "row_group_size", 2)
    split = write_plane_histograms(records, tmp_path / "split.parquet", channel_ids=["DNA"])
    assert pq.read_metadata(split).num_row_groups == 3
    assert content_sha256(split) == content_sha256(one)
    assert [r.plane_id for r in read_plane_histogram_table(split).records] == [
        r.plane_id for r in records
    ]


def test_64_bit_integer_limits_read_back_exactly(tmp_path):
    # Above 2**53 a float64 would round them; the limits are text (PQ2 types).
    pixels = np.array([2**64 - 1, 2**64 - 3, 2**63 + 1, 2**53 + 1], dtype=np.uint64)
    original = record("w", values=pixels)
    path = write_plane_histograms([original], tmp_path / "t.parquet", channel_ids=["DNA"])
    (back,) = read_plane_histogram_table(path).records
    a, b = original.histograms[0], back.histograms[0]
    assert (b.pixel_min, b.pixel_max) == (a.pixel_min, a.pixel_max) == (2**53 + 1, 2**64 - 1)
    assert (b.binning_min, b.binning_max) == (a.binning_min, a.binning_max)
    assert b.counts.tolist() == a.counts.tolist()


def test_a_full_range_uint16_plane_round_trips_with_sixteen_columns_plus_thirteen(tmp_path):
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 65536, (64, 64), dtype=np.uint16)
    pixels[0, :2] = (0, 65535)
    original = record("f", values=pixels)
    path = write_plane_histograms([original], tmp_path / "t.parquet", channel_ids=["DNA"])
    assert pq.read_metadata(path).num_columns == 16 + 13
    (back,) = read_plane_histogram_table(path).records
    np.testing.assert_array_equal(back.histograms[0].counts, original.histograms[0].counts)
    assert back.histograms[0].bin_count == 65536
