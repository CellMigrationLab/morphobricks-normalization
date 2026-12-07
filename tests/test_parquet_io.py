"""The writer and reader of plane_histograms.parquet, schema version 6 (ADR 0008, contract §6)."""

import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from morphobricks_normalization import (
    ChannelMeasurementError,
    ChannelMeasurementFailure,
    CsvFormatError,
    PlaneHistogramsError,
    PlaneRecord,
    compute_plane_histogram,
    csv_io,
    make_plane_id,
    parquet_io,
    parse_plane_id,
    read_plane_histogram_table,
    read_plane_histograms,
    write_plane_histograms,
)
from morphobricks_normalization.table_format import (
    METADATA_COLUMNS,
    channel_columns,
    column_types,
    header_channels,
    table_header,
)
from morphobricks_normalization.table_rows import type_name
from table_edit import edit_table

rng = np.random.default_rng(7)
DATA = Path(__file__).parent / "data"
# Contract §6.1 (N42 as amended by ADR 0003 HV2): <Category>_<Feature>_<channel ID>[_<parameter>].
TOKEN = r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*"
PER_CHANNEL_NAME = re.compile(rf"[A-Z][A-Za-z]*_[A-Z][A-Za-z]*_{TOKEN}")
IDS = ("DNA", "ACTIN")  # source order C0, C1; sorted they are ACTIN, DNA
UNIVERSE = ("DNA", "ACTIN", "PHASE")


def record(
    path="control/bio_rep1/tech_rep1/img.tif",
    labels=("control", "bio_rep1", "tech_rep1"),
    channels=None,
    bin_count=None,
    position_id="p",
    ids=None,
    **coords,
):
    if channels is None:
        channels = [rng.integers(0, 4000, (16, 16)).astype(np.uint16) for _ in range(2)]
    if ids is None:
        ids = IDS[: len(channels)] if len(channels) <= 2 else UNIVERSE[: len(channels)]
    histograms = [compute_plane_histogram(pixels, bin_count) for pixels in channels]
    return PlaneRecord(
        path, *labels, histograms=histograms, position_id=position_id, channels=ids, **coords
    )


def write(records, path, channel_ids=UNIVERSE, **kwargs):
    return write_plane_histograms(records, path, channel_ids=channel_ids, **kwargs)


def assert_same(a, b):
    for field in (
        "source_relative_path",
        "condition",
        "biological_repeat",
        "technical_repeat",
        "z",
        "t",
        "position_id",
        "plane_id",
        "image_file",
        "channel_count",
        "channels",
    ):
        assert getattr(a, field) == getattr(b, field)
    for ha, hb in zip(a.histograms, b.histograms, strict=True):
        assert ha.dtype == hb.dtype and ha.bin_count == hb.bin_count
        assert (ha.binning_min, ha.binning_max) == (hb.binning_min, hb.binning_max)
        assert (ha.total_pixel_count, ha.valid_pixel_count) == (
            hb.total_pixel_count,
            hb.valid_pixel_count,
        )
        np.testing.assert_array_equal(ha.counts, hb.counts)


def test_integer_round_trip(tmp_path):
    three = [rng.integers(0, 4000, (16, 16)).astype(np.uint16) for _ in range(3)]
    records = [
        record(channels=three),
        record("single/single/single/b.tif", ("single",) * 3, channels=three[::-1], z=0, t=5),
    ]
    path = write(records, tmp_path / "plane_histograms.parquet")
    for a, b in zip(records, read_plane_histograms(path), strict=True):
        assert_same(a, b)


def test_float_round_trip_keeps_full_precision(tmp_path):
    pixels = rng.normal(0, 1, (16, 16)) * np.pi
    pixels[0, 0] = np.nan
    original = [
        record(channels=[pixels, -pixels], bin_count=128),
        # A channel without finite pixels next to one with them.
        record(
            "x/a.tif",
            ("x", "single", "single"),
            channels=[np.full(4, np.nan), np.arange(4.0)],
            bin_count=128,
        ),
    ]
    path = write(original, tmp_path / "t.parquet")
    for a, b in zip(original, read_plane_histograms(path), strict=True):
        assert_same(a, b)


@pytest.mark.parametrize("label", ["NA", "nan", "None", "001", "TRUE", "1e3", "a,b", 'say "hi"'])
def test_labels_are_kept_as_text(tmp_path, label):
    original = record(f"{label}/img.tif", (label, "single", "single"))
    (back,) = read_plane_histograms(write([original], tmp_path / "t.parquet"))
    assert back.condition == label and back.source_relative_path == f"{label}/img.tif"


def test_header_follows_the_contract(tmp_path):
    path = write([record(bin_count=3)], tmp_path / "t.parquet")
    schema = pq.read_schema(path)
    header = schema.names
    assert tuple(header[: len(METADATA_COLUMNS)]) == METADATA_COLUMNS
    assert header[:9] == [
        "position_id",
        "image_file",
        "z",
        "t",
        "condition",
        "biological_repeat",
        "technical_repeat",
        "source_relative_path",
        "plane_id",
    ]
    assert "c" not in header and "failed_channels" not in header
    # HV1: one presence column right after the plane columns.
    assert header[len(METADATA_COLUMNS)] == "channels"
    per_channel = header[len(METADATA_COLUMNS) + 1 :]
    expected = []
    for c in ("ACTIN", "DNA", "PHASE"):  # every ID of the experiment, sorted; 13 columns each
        expected += [
            f"Intensity_MinIntensity_{c}",
            f"Intensity_MaxIntensity_{c}",
            f"Histogram_ValidPixelCount_{c}",
            f"Histogram_BinningMin_{c}",
            f"Histogram_BinningMax_{c}",
            f"Histogram_UnderflowCount_{c}",
            f"Histogram_UnderflowMean_{c}",
            f"Histogram_UnderflowStd_{c}",
            f"Histogram_OverflowCount_{c}",
            f"Histogram_OverflowMean_{c}",
            f"Histogram_OverflowStd_{c}",
            f"Histogram_Bins_{c}",
            f"Histogram_Counts_{c}",
        ]
    assert per_channel == expected
    assert len(header) == 16 + 13 * 3  # whatever the bin count (PQ2)
    assert all(PER_CHANNEL_NAME.fullmatch(name) for name in per_channel)
    assert header == table_header(["PHASE", "DNA", "ACTIN"])
    # The types are fixed (PQ2 types); a list item's field name carries no meaning.
    assert [type_name(field.type) for field in schema] == [
        kind for _, kind in column_types(["PHASE", "DNA", "ACTIN"])
    ]


def test_rows_hold_every_channel_side_by_side_by_id(tmp_path):
    channels = [np.array([[3, 5], [5, 9]], np.uint16), np.array([[0, 0], [1, 2]], np.uint16)]
    path = write([record(channels=channels, bin_count=8, z=2)], tmp_path / "t.parquet")
    (row,) = pq.read_table(path).to_pylist()
    assert row["plane_id"] == "control/bio_rep1/tech_rep1/img.tif::z=2,t=0"
    assert (row["dtype"], row["bit_depth"], row["channel_count"]) == ("uint16", 16, 2)
    assert (row["total_pixel_count"], row["bin_count"], row["schema_version"]) == (4, 8, 6)
    # Source order in the presence column: C0 is DNA, C1 is ACTIN.
    assert row["channels"] == "DNA;ACTIN"
    # Limits keep version 5's text (PQ2 types).
    assert (row["Intensity_MinIntensity_DNA"], row["Intensity_MaxIntensity_DNA"]) == ("3", "9")
    assert (row["Histogram_BinningMin_ACTIN"], row["Histogram_BinningMax_ACTIN"]) == ("0", "2")
    assert row["Histogram_ValidPixelCount_ACTIN"] == 4
    # The min-max range leaves no pixel outside the bins (contract §1.4).
    assert [
        row[f"Histogram_{tail}{what}_DNA"]
        for tail in ("Underflow", "Overflow")
        for what in ("Count", "Mean", "Std")
    ] == [0, 0.0, 0.0] * 2
    # Dense DNA counts 1, 0, 2, 0, 0, 0, 1, 0: only the non-zero bins and their counts.
    assert (row["Histogram_Bins_DNA"], row["Histogram_Counts_DNA"]) == ([0, 2, 6], [1, 2, 1])
    assert (row["Histogram_Bins_ACTIN"], row["Histogram_Counts_ACTIN"]) == ([0, 1, 2], [2, 1, 1])
    # PHASE is in the experiment but absent from this plane: every column null, never zero.
    assert all(row[name] is None for name in channel_columns("PHASE"))


def test_a_measured_channel_without_pixels_in_bins_has_two_empty_lists(tmp_path):
    # PQ3: measured and empty is [] (not null); absent is null.
    empty = [np.full((2, 2), np.nan), np.arange(4.0).reshape(2, 2)]
    path = write([record(channels=empty, bin_count=4)], tmp_path / "t.parquet")
    (row,) = pq.read_table(path).to_pylist()
    assert (row["Histogram_Bins_DNA"], row["Histogram_Counts_DNA"]) == ([], [])
    assert row["Histogram_ValidPixelCount_DNA"] == 0 and row["Intensity_MinIntensity_DNA"] is None
    assert row["Histogram_Bins_PHASE"] is None
    (back,) = read_plane_histograms(path)
    assert back.channel_histogram("DNA").is_empty


def test_plane_id_has_both_coordinates_and_no_channel(tmp_path):
    assert record().plane_id == "control/bio_rep1/tech_rep1/img.tif::z=0,t=0"
    assert record(z=3, t=1).plane_id == "control/bio_rep1/tech_rep1/img.tif::z=3,t=1"
    # An axis the image does not have is coordinate 0, also when given as None.
    assert (record(z=None).z, record(z=None).plane_id) == (0, record().plane_id)
    assert make_plane_id("img.tif", z=None, t=2) == "img.tif::z=0,t=2"


@pytest.mark.parametrize(
    ("path", "z", "t"),
    [
        ("img.tif", -1, 0),
        ("img.tif", True, 0),
        ("img.tif", 2.0, 0),
        ("img.tif", 0, -3),
        ("img.tif", 0, "1"),
        ("img.tif", np.True_, 0),
        ("", 0, 0),
        (None, 0, 0),
    ],
)
def test_make_plane_id_refuses_what_parse_plane_id_refuses(path, z, t):
    # L42: "img.tif::z=-1,t=0", "img.tif::z=True,t=0", "img.tif::z=2.0,t=0" and "::z=0,t=0"
    # were written, and parse_plane_id refused to read them back.
    with pytest.raises(ValueError, match="plane coordinate|source_relative_path"):
        make_plane_id(path, z=z, t=t)


@pytest.mark.parametrize(
    ("z", "t"), [(0, 0), (None, None), (np.int64(4), np.uint16(7)), (10**6, 1)]
)
def test_every_plane_id_made_is_read_back(z, t):
    plane_id = make_plane_id("a/b::c.tif", z=z, t=t)
    assert parse_plane_id(plane_id) == ("a/b::c.tif", int(z or 0), int(t or 0))
    path, z_read, t_read = parse_plane_id(plane_id)
    assert make_plane_id(path, z=z_read, t=t_read) == plane_id


def test_mixed_bin_counts_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="same bin count"):
        write([record(bin_count=10), record(bin_count=20)], tmp_path / "t.parquet")


def test_images_with_different_channels_are_written_with_blank_absent_cells(tmp_path):
    # ADR 0003 HV1 replaces N43: rows may have different channels.
    one = [rng.integers(0, 10, (4, 4)).astype(np.uint16)]
    planes = [record("a/1.tif"), record("a/2.tif", channels=one, ids=("PHASE",))]
    table = read_plane_histogram_table(write(planes, tmp_path / "t.parquet"))
    assert table.channel_ids == ("ACTIN", "DNA", "PHASE")
    assert [r.channels for r in table.records] == [("DNA", "ACTIN"), ("PHASE",)]
    for a, b in zip(planes, table.records, strict=True):
        assert_same(a, b)


def test_a_record_channel_outside_the_experiment_is_refused(tmp_path):
    with pytest.raises(ValueError, match=r"not in the experiment's channel IDs.*PAX_488"):
        write([record(ids=("DNA", "PAX_488"))], tmp_path / "t.parquet")
    assert not (tmp_path / "t.parquet").exists()


@pytest.mark.parametrize("ids", [[], ["DNA", "DNA"], ["0"], [0, 1], "DNA"])
def test_the_experiment_channel_ids_must_be_ids(tmp_path, ids):
    with pytest.raises(ValueError):
        write([record()], tmp_path / "t.parquet", channel_ids=ids)


def test_planes_of_one_image_with_different_channels_are_refused(tmp_path):
    planes = [record("a/1.tif", t=0), record("a/1.tif", ids=("ACTIN", "DNA"), t=1)]
    with pytest.raises(ValueError, match=r"a/1\.tif \(DNA;ACTIN in .*ACTIN;DNA in"):
        write(planes, tmp_path / "t.parquet")


def test_a_failed_measurement_writes_nothing(tmp_path):
    # HV3: the table is not written, and the run is told which plane and channel failed.
    path = tmp_path / "t.parquet"
    failure = ChannelMeasurementFailure(record("a/2.tif").plane_id, "ACTIN", "read error")
    with pytest.raises(ChannelMeasurementError) as error:
        write([record("a/1.tif"), record("a/2.tif")], path, failures=[failure])
    assert error.value.failures == (failure,) and error.value.removed is None
    assert "plane a/2.tif::z=0,t=0, channel ACTIN: read error" in str(error.value)
    assert "plane_histograms.parquet was not written" in str(error.value)
    assert "earlier run" not in str(error.value)
    assert list(tmp_path.iterdir()) == []


def test_a_failed_measurement_removes_an_earlier_table_so_none_looks_current(tmp_path):
    # Open question 5 of PR #90: an earlier run's table left in place would read as this
    # run's, so the writer removes it and says so; nothing else in the folder is touched.
    path = write([record()], tmp_path / "t.parquet")
    other = tmp_path / "other.csv"
    other.write_text("kept", encoding="utf-8")
    failure = ChannelMeasurementFailure(record("a/2.tif").plane_id, "ACTIN", "read error")
    with pytest.raises(ChannelMeasurementError) as error:
        write([record("a/1.tif"), record("a/2.tif")], path, failures=[failure])
    assert error.value.removed == str(path) and error.value.failures == (failure,)
    assert f"The table of an earlier run, {path}, was removed" in str(error.value)
    assert [p.name for p in tmp_path.iterdir()] == ["other.csv"]
    assert other.read_text(encoding="utf-8") == "kept"


def test_the_channels_of_a_plane_share_type_bins_and_size():
    a = compute_plane_histogram(np.arange(16, dtype=np.uint16).reshape(4, 4))
    two = {"position_id": "p", "channels": ("DNA", "ACTIN")}
    with pytest.raises(ValueError, match="channel ACTIN has pixel type uint8, but channel DNA"):
        PlaneRecord(
            "p.tif", "c", "r", "t", (a, compute_plane_histogram(np.zeros(16, np.uint8))), **two
        )
    with pytest.raises(ValueError, match="channel ACTIN has bin count 4"):
        PlaneRecord(
            "p.tif", "c", "r", "t", (a, compute_plane_histogram(np.zeros(16, a.dtype), 4)), **two
        )
    with pytest.raises(ValueError, match="channel ACTIN has number of pixels 9"):
        PlaneRecord(
            "p.tif", "c", "r", "t", (a, compute_plane_histogram(np.zeros(9, a.dtype))), **two
        )
    with pytest.raises(ValueError, match="has no channels"):
        PlaneRecord("p.tif", "c", "r", "t", (), position_id="p", channels=())
    single = PlaneRecord("p.tif", "c", "r", "t", a, position_id="p", channels=("DNA",))
    assert single.histograms == (a,) and single.channel_count == 1
    assert single.channel_histogram("DNA") is a
    with pytest.raises(ValueError, match="channel ACTIN is absent from it"):
        single.channel_histogram("ACTIN")
    with pytest.raises(ValueError, match="never by its position"):
        single.channel_histogram(0)


@pytest.mark.parametrize(
    "ids, match",
    [
        (("DNA",), "2 histogram\\(s\\) but 1 channel ID"),
        (("DNA", "DNA"), "listed more than once"),
        (("DNA", "C 1"), "is not a canonical channel ID"),
        ((0, 1), "never by its position"),
        ("DNA", "expected a list of channel IDs"),
    ],
)
def test_a_record_needs_one_channel_id_per_histogram(ids, match):
    a = compute_plane_histogram(np.arange(16, dtype=np.uint16))
    with pytest.raises(ValueError, match=match):
        PlaneRecord("p.tif", "c", "r", "t", (a, a), position_id="p", channels=ids)


def test_channels_have_no_default_and_are_keyword_only():
    histogram = compute_plane_histogram(np.arange(6))
    with pytest.raises(TypeError, match="channels"):
        PlaneRecord("c/a.tif", "c", "r", "t", histogram, position_id="p")


def test_failed_write_leaves_previous_file_untouched(tmp_path, monkeypatch):
    path = write([record()], tmp_path / "t.parquet")
    before = path.read_bytes()

    def failing(*args):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(parquet_io, "_batch_arrays", failing)
    with pytest.raises(RuntimeError):
        # Two different planes: one plane twice is refused before writing (issue #43).
        write([record("a/1.tif"), record("a/2.tif")], path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["t.parquet"]  # no temporary files left


def table_with(tmp_path, column, value):
    """Write a one-row table, then set ``column`` of its row to ``value``."""
    path = write([record(bin_count=2)], tmp_path / "t.parquet")
    return edit_table(path, {column: value})


def refused(path, reason, match="row 1"):
    with pytest.raises(PlaneHistogramsError, match=match) as error:
        read_plane_histograms(path)
    assert error.value.reason == reason
    return str(error.value)


def test_null_coordinates_are_rejected(tmp_path):
    refused(table_with(tmp_path, "z", None), "plane_value", "row 1: plane column\\(s\\) z are null")


def test_unknown_schema_version_is_rejected(tmp_path):
    refused(table_with(tmp_path, "schema_version", 99), "schema_version_unknown", "version 99")


@pytest.mark.parametrize(
    "column, value, reason",
    [
        ("Histogram_ValidPixelCount_ACTIN", 1, "counts_sum"),
        ("Histogram_Counts_DNA", [999], "lists_length"),
        ("Intensity_MaxIntensity_ACTIN", "0", "histogram"),
    ],
)
def test_inconsistent_channel_columns_are_rejected(tmp_path, column, value, reason):
    channel = "ACTIN" if "ACTIN" in column else "DNA"
    refused(table_with(tmp_path, column, value), reason, f"row 1: .*channel {channel}")


@pytest.mark.parametrize(
    "column, value",
    [
        ("Histogram_ValidPixelCount_PHASE", 0),  # a fabricated zero
        ("Histogram_Bins_PHASE", []),  # a fabricated empty histogram
        ("Intensity_MinIntensity_PHASE", "nan"),  # a fabricated NaN
        ("Histogram_UnderflowMean_PHASE", 0.0),
    ],
)
def test_a_value_in_an_absent_channel_is_refused(tmp_path, column, value):
    path = table_with(tmp_path, column, value)
    refused(path, "absent_has_value", f"row 1: channel PHASE is absent .*{column}")


def test_a_listed_channel_with_null_columns_is_refused(tmp_path):
    # Listing a channel claims a measured histogram; null counts are not one (PQ3).
    path = write([record(bin_count=2)], tmp_path / "t.parquet")
    edit_table(path, dict.fromkeys(channel_columns("ACTIN")))
    refused(path, "present_null")


@pytest.mark.parametrize(
    "value, match",
    [
        ("", "is blank"),
        ("DNA;DNA", "lists a channel more than once"),
        ("DNA;PAX", "lists PAX, which the header does not have"),
        ("DNA", "lists 1 channel\\(s\\), but channel_count is 2"),
        ("DNA ;ACTIN", "lists DNA , which the header does not have"),
        ("DNA,ACTIN", "which the header does not have"),
    ],
)
def test_a_bad_presence_cell_is_refused(tmp_path, value, match):
    refused(table_with(tmp_path, "channels", value), "channels_cell", f"row 1: .*{match}")


def test_listing_an_absent_channel_as_present_is_refused(tmp_path):
    # PHASE's columns are null, so claiming it present (with a matching count) is refused.
    path = table_with(tmp_path, "channels", "DNA;ACTIN;PHASE")
    edit_table(path, {"channel_count": 3})
    refused(path, "present_null")


def test_rows_of_one_image_with_different_channels_are_refused(tmp_path):
    planes = [record("a/1.tif", t=0), record("a/1.tif", t=1)]
    path = write(planes, tmp_path / "t.parquet")
    # Each row is valid on its own, but one image cannot have two channel orders.
    edit_table(path, {"channels": "ACTIN;DNA"}, row=1)
    refused(path, "image_channels", "row 2: image a/1.tif lists 'DNA;ACTIN' on one plane")


@pytest.mark.parametrize(
    "old, new",
    [
        ("Histogram_BinningMax_ACTIN", "Histogram_BinningMax_ACTINX"),  # broken group
        ("channels", "presence"),  # no presence column
        ("Histogram_Counts_DNA", "Histogram_Count_DNA_00000"),  # a version 5 bin column
    ],
)
def test_unexpected_channel_columns_are_rejected(tmp_path, old, new):
    path = write([record(bin_count=2)], tmp_path / "t.parquet")
    table = pq.read_table(path)
    pq.write_table(table.rename_columns([new if n == old else n for n in table.column_names]), path)
    refused(path, "header", "the columns are not those of schema version 6")


def test_header_channels_follow_the_id_token_rule():
    # HV2: IDs come from Histogram_ValidPixelCount_<ID>, never from a split on "_".
    ids = ["PAX_488", "DNA", "DNA_00001", "A_B_C"]
    assert header_channels(table_header(ids)) == tuple(sorted(ids))
    header = table_header(ids)
    assert header.index("Histogram_Counts_DNA") < header.index(
        "Histogram_ValidPixelCount_DNA_00001"
    )
    unsorted = table_header(["B"]) + channel_columns("A")
    assert header_channels(unsorted) is None
    missing = [name for name in table_header(["A"]) if name != "Histogram_BinningMin_A"]
    assert header_channels(missing) is None


def test_the_old_module_and_error_name_stay_importable():
    # Consumers import morphobricks_normalization.csv_io and catch CsvFormatError until they
    # move; both name the version 6 reader and its error.
    assert CsvFormatError is PlaneHistogramsError is csv_io.CsvFormatError
    assert csv_io.read_plane_histograms is read_plane_histograms
    assert csv_io.OUTPUT_FILENAME == "plane_histograms.parquet" and csv_io.SCHEMA_VERSION == 6


def test_writing_is_byte_deterministic_and_shards_share_one_header(tmp_path):
    planes = [record(f"a/{i}.tif") for i in range(4)]
    one = write(planes, tmp_path / "one.parquet").read_bytes()
    assert write(planes, tmp_path / "two.parquet").read_bytes() == one
    # Two shards given the same experiment IDs have the same columns; their rows, merged in
    # path order and written again, give the serial table byte for byte.
    first = write(planes[2:], tmp_path / "s1.parquet")
    second = write(planes[:2], tmp_path / "s2.parquet")
    assert (
        pq.read_schema(first) == pq.read_schema(second) == pq.read_schema(tmp_path / "one.parquet")
    )
    merged = read_plane_histograms(second) + read_plane_histograms(first)
    assert write(merged, tmp_path / "merged.parquet").read_bytes() == one


@pytest.mark.parametrize(
    "column, value, implied, reason",
    [
        (
            "plane_id",
            "control/bio_rep1/tech_rep1/other.tif::z=0,t=0",
            "control/bio_rep1/tech_rep1/img.tif::z=0,t=0",
            "plane_id",
        ),
        ("plane_id", "control/bio_rep1/tech_rep1/img.tif::z=1,t=0", None, "plane_id"),
        ("image_file", "other.tif", "img.tif", "plane_id"),
        ("bit_depth", 8, None, "dtype"),
    ],
)
def test_derived_plane_columns_must_match_the_row(tmp_path, column, value, implied, reason):
    # plane_id, image_file and bit_depth follow from source_relative_path, z, t and dtype;
    # a row that disagrees is refused, not silently recomputed (preprocessing#39).
    message = refused(table_with(tmp_path, column, value), reason, f"row 1: .*{column}")
    if implied is not None:
        assert repr(implied) in message


@pytest.mark.parametrize("value", [None, "", "  ", 7])
def test_a_record_without_a_position_id_is_refused(value):
    histogram = compute_plane_histogram(np.arange(6))
    with pytest.raises(ValueError, match=r"c/a\.tif.*no position_id.*preprocessing brick"):
        PlaneRecord("c/a.tif", "c", "r", "t", histogram, position_id=value, channels=("DNA",))


def test_position_id_has_no_default_and_is_keyword_only():
    histogram = compute_plane_histogram(np.arange(6))
    with pytest.raises(TypeError, match="position_id"):
        PlaneRecord("c/a.tif", "c", "r", "t", histogram, channels=("DNA",))
    with pytest.raises(TypeError):
        PlaneRecord("c/a.tif", "c", "r", "t", histogram, 0, 0, "p", channels=("DNA",))


def test_a_row_with_a_blank_position_id_is_refused_not_filled(tmp_path):
    path = write([record()], tmp_path / "t.parquet")
    edit_table(path, {"position_id": "  "})
    refused(path, "plane_value", r"row 1: .*no position_id")


def test_position_id_round_trips_as_written(tmp_path):
    original = record(position_id="NA")
    (back,) = read_plane_histograms(write([original], tmp_path / "t.parquet"))
    assert back.position_id == "NA"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"labels": (None, "bio_rep1", "tech_rep1")}, "condition must be text; got None"),
        ({"labels": ("control", 1, "tech_rep1")}, "biological_repeat must be text; got 1"),
        ({"path": None}, "source_relative_path must be text; got None"),
        ({"z": 2**63}, "z coordinate 9223372036854775808 is above the table's limit"),
    ],
)
def test_a_plane_the_table_cannot_hold_is_refused_before_anything_is_written(
    tmp_path, kwargs, message
):
    # The audit of 6 December 2026: such a plane replaced an earlier valid table with one the
    # reader refuses (a null label), or failed in pyarrow (a number as label, z above int64).
    path = tmp_path / "plane_histograms.parquet"
    write_plane_histograms([record()], path, channel_ids=IDS)
    before = path.read_bytes()
    with pytest.raises(ValueError, match=re.escape(message)):
        write_plane_histograms([record(**kwargs)], path, channel_ids=IDS)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_an_overlong_integer_limit_is_refused_with_its_reason(tmp_path):
    # The audit of 6 December 2026: a limit text of 5,001 digits exceeded Python's int() digit
    # limit, so the reader raised a bare ValueError instead of PlaneHistogramsError.
    path = tmp_path / "plane_histograms.parquet"
    write_plane_histograms([record()], path, channel_ids=IDS)
    edit_table(path, {"Intensity_MaxIntensity_DNA": "1" + "0" * 5000})
    for read in (read_plane_histograms, parquet_io.content_sha256):
        with pytest.raises(PlaneHistogramsError) as caught:
            read(path)
        assert caught.value.reason == "limit_text"
