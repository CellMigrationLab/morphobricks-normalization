"""Regression tests for the integrity of the statistics (issues #25, #26, #31, #43-#48)."""

from dataclasses import fields, replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from morphobricks_normalization import (
    HistogramSettings,
    HistogramTail,
    NormalizationSettings,
    PlaneHistogram,
    PlaneHistogramsError,
    PlaneRecord,
    PooledHistogram,
    compute_block_histogram,
    compute_plane_histogram,
    fit,
    histogram_with_range_check,
    image_summaries,
    read_plane_histograms,
    scope_groups,
)
from morphobricks_normalization import (
    write_plane_histograms as write_table,
)
from morphobricks_normalization.integrity import LIMIT_NAMES
from table_edit import cell, edit_table

ROBUST = HistogramSettings(histogram_range="robust")
rng = np.random.default_rng(44)


def assert_same(a, b):
    assert a.dtype == b.dtype and a.bin_count == b.bin_count
    assert (a.pixel_min, a.binning_min, a.binning_max, a.pixel_max) == (
        b.pixel_min,
        b.binning_min,
        b.binning_max,
        b.pixel_max,
    )
    assert (a.total_pixel_count, a.valid_pixel_count) == (b.total_pixel_count, b.valid_pixel_count)
    np.testing.assert_array_equal(a.counts, b.counts)
    assert (a.underflow, a.overflow) == (b.underflow, b.overflow)


def plane_of(dtype):
    if np.dtype(dtype).kind == "f":
        plane = rng.normal(-3, 50, (40, 30)).astype(dtype)
        plane.ravel()[:3] = [np.nan, -1e6, 1e6]
        return plane
    info = np.iinfo(dtype)
    plane = rng.integers(max(info.min, -3000), min(info.max, 3000), (40, 30)).astype(dtype)
    plane.ravel()[:2] = [info.min, info.max]
    return plane


def blocks_of(plane):
    return lambda: (plane[:7], plane[7:20, ::2], plane[7:20, 1::2], plane[20:])


# --- Pixel blocks (#25, #26) -------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"])
@pytest.mark.parametrize("settings", [None, ROBUST])
def test_other_byte_order_gives_the_histogram_of_the_values(dtype, settings):
    native = plane_of(np.dtype(dtype))
    for order in "<>":
        swapped = native.astype(np.dtype(dtype).newbyteorder(order))
        np.testing.assert_array_equal(swapped, native)  # same values, other bytes
        expected = compute_plane_histogram(native, 50, settings=settings)
        assert_same(compute_plane_histogram(swapped, 50, settings=settings), expected)
        blockwise = compute_block_histogram(
            blocks_of(swapped), swapped.dtype, 50, settings=settings
        )
        assert_same(blockwise, expected)
        checked, check = histogram_with_range_check(blocks_of(swapped), swapped.dtype, 50)
        assert_same(checked, compute_plane_histogram(native, 50))
        assert check == histogram_with_range_check(blocks_of(native), native.dtype, 50)[1]


def test_big_endian_uint16_values_are_not_reinterpreted():
    histogram = compute_plane_histogram(np.array([1, 2, 3], dtype=">u2"))
    assert (histogram.pixel_min, histogram.pixel_max) == (1, 3)
    assert histogram.counts[:3].tolist() == [1, 1, 1]


@pytest.mark.parametrize(
    "blocks, declared, observed",
    [
        ((np.array([1, 2], np.uint8),), np.uint16, "uint8"),
        ((np.array([1.5], np.float64),), np.float32, "float64"),
        ((np.array([-1, 2], np.int16),), np.uint16, "int16"),
        ((np.array([1], np.uint32),), np.int32, "uint32"),
        ((np.array([1, 2], np.uint16), np.array([3], np.int64)), np.uint16, "int64"),
    ],
)
def test_blocks_of_another_pixel_type_are_refused(blocks, declared, observed):
    index = len(blocks) - 1
    message = f"Block {index} of the plane holds {observed} pixels, but the plane's pixel type"
    with pytest.raises(ValueError, match=message):
        compute_block_histogram(lambda: blocks, declared)
    with pytest.raises(ValueError, match=message):
        histogram_with_range_check(lambda: blocks, declared, settings=ROBUST)


def test_empty_blocks_of_any_type_are_skipped():
    blocks = (np.array([], np.float64), np.array([1, 2], np.uint16))
    histogram = compute_block_histogram(lambda: blocks, np.uint16)
    assert histogram.valid_pixel_count == int(histogram.counts.sum()) == 2


def same_histogram(a, b):
    return all(
        np.array_equal(getattr(a, f.name), getattr(b, f.name))
        if isinstance(getattr(a, f.name), np.ndarray)
        else getattr(a, f.name) == getattr(b, f.name)
        for f in fields(a)
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.uint16])
@pytest.mark.parametrize("empty", [np.array([], object), np.array([], "<U1")])
def test_an_empty_block_of_a_non_numeric_type_is_skipped(dtype, empty):
    # The audit of 6 December 2026: float planes passed it to np.isfinite (TypeError).
    pixels = np.array([1, 2, 2, 5], dtype)
    histogram = compute_block_histogram(lambda: (empty, pixels, empty), np.dtype(dtype))
    assert same_histogram(histogram, compute_plane_histogram(pixels))


def test_a_histogram_in_the_other_byte_order_is_the_same_integer_histogram():
    # The audit of 6 December 2026: a '>u2' dtype was not an integer type, so its bins were
    # read as float bins (representatives 4.5 and 7.5 instead of 5.0 and 8.0).
    native = compute_plane_histogram(np.arange(10, dtype=np.uint16), 3)
    swapped = replace(native, dtype=np.dtype(">u2"))
    assert swapped.dtype == np.dtype(np.uint16) and same_histogram(swapped, native)
    assert swapped.representatives.tolist() == native.representatives.tolist() == [1.5, 5.0, 8.0]
    assert swapped.integer_bin_limits() == native.integer_bin_limits()


# --- Pooled counts (#31) -----------------------------------------------------------------------


def singleton(count, value=0):
    counts = np.array([count], dtype=np.int64)
    return PlaneHistogram(
        np.dtype(np.uint8), 1, value, value, counts, count, count, pixel_min=value, pixel_max=value
    )


def test_pooled_counts_stay_exact_above_2_to_the_53():
    big = 2**53 + 1
    pooled = PooledHistogram([singleton(big)])
    assert pooled.pixel_count == big and pooled.counts.tolist() == [big]
    overlapping = PooledHistogram([singleton(big), singleton(big), singleton(3, 7)])
    assert overlapping.counts.tolist() == [2 * big, 3]
    assert overlapping.pixel_count == 2 * big + 3
    assert overlapping.percentile(100) == 7.0 and overlapping.percentile(0) == 0.0


def test_pooled_counts_beyond_int64_are_refused():
    with pytest.raises(ValueError, match="more than 2\\*\\*63 - 1 finite pixels"):
        PooledHistogram([singleton(2**62), singleton(2**62)])


# --- Histogram invariants (#45, #47) -----------------------------------------------------------


def histogram(**changes):
    fields = dict(
        dtype=np.dtype(np.uint8),
        bin_count=2,
        binning_min=0,
        binning_max=1,
        counts=np.array([1, 1], np.int64),
        total_pixel_count=2,
        valid_pixel_count=2,
        pixel_min=0,
        pixel_max=1,
    )
    return PlaneHistogram(**{**fields, **changes})


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"counts": np.array([3, -1], np.int64)}, "cannot be negative"),
        ({"counts": np.array([1.0, 1.0])}, "int64 array"),
        ({"counts": np.array([[1, 1]], np.int64)}, "int64 array"),
        ({"counts": np.array([2], np.int64)}, "1 bin counts for a bin count of 2"),
        ({"valid_pixel_count": 3}, "3 valid pixels but only 2"),
        ({"valid_pixel_count": -1}, "between 0 and 2"),
        ({"total_pixel_count": 2.0}, "whole number"),
        ({"valid_pixel_count": True}, "whole number"),
        ({"total_pixel_count": 3, "valid_pixel_count": 3}, "hold 2 pixel"),
        ({"binning_min": None, "binning_max": None}, "four finite intensity limits"),
        ({"binning_max": None, "pixel_max": None}, "four finite intensity limits"),
        ({"binning_min": 1, "binning_max": 0}, "must be ordered"),
        ({"binning_max": float("nan")}, "whole number"),
        ({"pixel_min": -1}, "outside the uint8 range"),
        (
            {"pixel_min": 0, "binning_min": 1},
            "differ exactly when",
        ),
    ],
)
def test_impossible_histograms_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        histogram(**changes)


@pytest.mark.parametrize("field", LIMIT_NAMES)
def test_a_single_missing_limit_is_refused_not_filled_in(field):
    # Before #47 was fixed, a missing pixel_min or pixel_max was taken from the binning limit.
    with pytest.raises(ValueError, match=f"four finite intensity limits .*; {field} is missing"):
        histogram(**{field: None})


@pytest.mark.parametrize("field", ["pixel_min", "pixel_max"])
def test_a_missing_extremum_of_a_robust_histogram_is_refused(field):
    good = robust_plane_histogram()
    fields = {name: getattr(good, name) for name in good.__dataclass_fields__}
    with pytest.raises(ValueError, match=f"{field} is missing"):
        PlaneHistogram(**{**fields, field: None})


def test_computed_min_max_histograms_give_their_extrema():
    for plane in (np.array([3, 9, 4], np.uint8), np.array([1.5, -2.0, np.nan], np.float32)):
        hist = compute_plane_histogram(plane, 4)
        assert (hist.pixel_min, hist.pixel_max) == (hist.binning_min, hist.binning_max)
        assert (hist.pixel_min, hist.pixel_max) == (np.nanmin(plane), np.nanmax(plane))


def test_wrapping_int64_sum_is_refused():
    # The int64 sum of these counts wraps to 3 (issue #45).
    counts = np.array([2**62] * 4 + [3], np.int64)
    assert int(counts.sum()) == 3
    with pytest.raises(ValueError, match=f"bins hold {2**64 + 3} pixel"):
        histogram(
            bin_count=5, binning_max=4, counts=counts, total_pixel_count=3, valid_pixel_count=3
        )


def test_a_plane_without_valid_pixels_has_no_limits():
    empty = dict(counts=np.zeros(2, np.int64), valid_pixel_count=0)
    no_limits = dict.fromkeys(LIMIT_NAMES)
    assert histogram(**empty, **no_limits).is_empty
    with pytest.raises(ValueError, match="without valid pixels can have no intensity range"):
        histogram(**empty)


# --- Tails (#46) -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tail, message",
    [
        ((2, float("nan"), 1.0), "the mean must be finite"),
        ((2, float("inf"), 1.0), "the mean must be finite"),
        ((2, 1.0, -1.0), "standard deviation a finite number 0 or above"),
        ((2, 1.0, float("nan")), "standard deviation a finite number 0 or above"),
        ((2, 1.0, float("inf")), "standard deviation a finite number 0 or above"),
        ((-1, 0.0, 0.0), "between 0 and 2"),
        ((0, 1.0, 0.0), "empty underflow or overflow must have mean and std 0"),
        ((0, 0.0, 1.0), "empty underflow or overflow must have mean and std 0"),
    ],
)
def test_impossible_tail_moments_are_refused(tail, message):
    with pytest.raises(ValueError, match=message):
        HistogramTail(*tail)


def test_signed_and_constant_tails_are_accepted():
    assert HistogramTail(2, -3.0, 0.0).mean == -3.0
    assert HistogramTail(3, 0.1 + 0.2, 0.0).count == 3


def robust_plane_histogram(dtype=np.float64, outliers=(-1e6, 1e6)):
    # Ten distinct outliers at each end, so the robust limits leave some below and above.
    plane = rng.normal(0, 1, 40_000).astype(dtype)
    plane[:10] = np.linspace(outliers[0], outliers[0] / 10, 10)
    plane[10:20] = np.linspace(outliers[1] / 10, outliers[1], 10)
    return compute_plane_histogram(plane, 100, settings=ROBUST)


def test_tails_must_fit_their_range():
    good = robust_plane_histogram()
    assert not good.underflow.is_empty and not good.overflow.is_empty
    lo, above = good.underflow, good.binning_min + 1.0
    half_range = (good.binning_min - good.pixel_min) / 2
    for bad in (
        HistogramTail(lo.count, above, lo.std),  # mean above the limit
        HistogramTail(lo.count, good.pixel_min - 1.0, lo.std),  # mean below the minimum
        HistogramTail(lo.count, lo.mean, half_range * 1.001),  # wider than its range
    ):
        with pytest.raises(ValueError, match="which values in that range cannot have"):
            PlaneHistogram(
                good.dtype,
                good.bin_count,
                good.binning_min,
                good.binning_max,
                good.counts,
                good.total_pixel_count,
                good.valid_pixel_count,
                good.pixel_min,
                good.pixel_max,
                bad,
                good.overflow,
            )


def test_tails_of_values_whose_squares_overflow_float64_stay_finite():
    # Values near 1e200 overflowed the raw sums of squares of the draft format (issue #33);
    # the centred moments are exact and finite.
    result = robust_plane_histogram(outliers=(-1e200, 1e200))
    assert result.overflow.count >= 1
    for tail in (result.underflow, result.overflow):
        assert np.isfinite([tail.mean, tail.std]).all() and tail.std > 1e198


# --- The statistics file (#43, #44, #45, #46, #47, #48) ----------------------------------------


def record(path="c/r/a.tif", histograms=None, **coords):
    if histograms is None:
        histograms = [compute_plane_histogram(np.array([[0, 1], [1, 255]], np.uint8), 2)]
    # A channel named C0: a legal channel ID (ADR 0003), so the columns keep their old names.
    return PlaneRecord(path, "c", "r", "t", histograms, **coords, position_id="p", channels=("C0",))


def write_plane_histograms(records, path):
    return write_table(records, path, channel_ids=("C0",))


def edited(tmp_path, records, changes, row=0):
    path = write_plane_histograms(records, tmp_path / "plane_histograms.parquet")
    return edit_table(path, changes, row)


LIMITS = (
    "Intensity_MinIntensity_C0",
    "Intensity_MaxIntensity_C0",
    "Histogram_BinningMin_C0",
    "Histogram_BinningMax_C0",
)
# The default record: uint8 pixels 0, 1, 1, 255 in 2 bins, so bins [0, 1] hold 3 and 1.


def test_the_default_record_holds_three_and_one(tmp_path):
    path = write_plane_histograms([record()], tmp_path / "t.parquet")
    assert (cell(path, "Histogram_Bins_C0"), cell(path, "Histogram_Counts_C0")) == ([0, 1], [3, 1])


@pytest.mark.parametrize(
    "changes, reason, message",
    [
        ({"Histogram_Counts_C0": [4, -1]}, "counts_not_positive", "a count is 0 or below"),
        ({"Histogram_Counts_C0": [3, 2]}, "counts_sum", "do not sum to valid"),
        (
            {"Histogram_ValidPixelCount_C0": -3, "total_pixel_count": -3},
            "plane_value",
            "Histogram_ValidPixelCount_C0 is negative",
        ),
        (
            {"Histogram_ValidPixelCount_C0": 5, "Histogram_Counts_C0": [4, 1]},
            "histogram",
            "5 valid pixels but only 4",
        ),
        (dict.fromkeys(LIMITS), "histogram", "four finite intensity limits"),
        (
            {"Intensity_MaxIntensity_C0": None, "Histogram_BinningMax_C0": None},
            "histogram",
            "four finite",
        ),
    ],
)
def test_impossible_counts_and_limits_in_the_file_are_refused(tmp_path, changes, reason, message):
    path = edited(tmp_path, [record()], changes)
    with pytest.raises(PlaneHistogramsError, match=f"row 1: .*{message}") as error:
        read_plane_histograms(path)
    assert error.value.reason == reason


@pytest.mark.parametrize("column", LIMITS)
def test_a_single_null_limit_in_the_file_is_refused(tmp_path, column):
    # The default record's limits are min-max, so a missing extremum equals its binning limit
    # and was silently filled in from it before #47 was fixed.
    path = edited(tmp_path, [record()], {column: None})
    message = f"row 1: {column} is null, but channel C0 has 4 valid pixel"
    with pytest.raises(PlaneHistogramsError, match=message):
        read_plane_histograms(path)


def test_blank_limits_of_a_channel_without_valid_pixels_are_read(tmp_path):
    empty = compute_plane_histogram(np.full((2, 2), np.nan, np.float32), 2)
    path = write_plane_histograms(
        [record(histograms=[empty])], tmp_path / "plane_histograms.parquet"
    )
    (back,) = read_plane_histograms(path)
    assert back.histograms[0].is_empty
    assert [getattr(back.histograms[0], name) for name in LIMIT_NAMES] == [None] * 4


def test_wrapping_counts_in_the_file_are_refused(tmp_path):
    # Four counts of 2**62 and a 3 wrap to 3 in int64: the rebuilt histogram sums them exactly.
    histograms = [compute_plane_histogram(np.arange(5, dtype=np.uint8), 5)]
    changes = {"Histogram_Counts_C0": [2**62] * 4 + [3], "Histogram_ValidPixelCount_C0": 3}
    path = edited(tmp_path, [record(histograms=histograms)], changes | {"total_pixel_count": 3})
    with pytest.raises(PlaneHistogramsError, match=f"bins hold {2**64 + 3} pixel") as error:
        read_plane_histograms(path)
    assert error.value.reason == "histogram"


@pytest.mark.parametrize(
    "column, value, reason",
    [
        ("Histogram_UnderflowMean_C0", float("nan"), "float_value"),
        ("Histogram_UnderflowStd_C0", -1.0, "histogram"),
        ("Histogram_UnderflowStd_C0", float("inf"), "float_value"),
        ("Histogram_OverflowMean_C0", float("inf"), "float_value"),
        ("Histogram_OverflowMean_C0", 0.0, "histogram"),
    ],
)
def test_impossible_sums_of_a_populated_tail_are_refused(tmp_path, column, value, reason):
    path = edited(tmp_path, [record(histograms=[robust_plane_histogram()])], {column: value})
    with pytest.raises(PlaneHistogramsError, match="row 1: ") as error:
        read_plane_histograms(path)
    assert error.value.reason == reason


def test_populated_tails_of_huge_values_round_trip(tmp_path):
    records = [
        record("c/r/a.tif", [robust_plane_histogram()]),
        record("c/r/b.tif", [robust_plane_histogram(outliers=(-1e200, 1e200))]),
    ]
    back = read_plane_histograms(write_plane_histograms(records, tmp_path / "t.parquet"))
    for a, b in zip(records, back, strict=True):
        assert_same(a.histograms[0], b.histograms[0])


def test_a_table_without_rows_is_refused(tmp_path):
    path = write_plane_histograms([record()], tmp_path / "plane_histograms.parquet")
    pq.write_table(pq.read_table(path).slice(0, 0), path)
    with pytest.raises(PlaneHistogramsError, match="has its columns but no rows") as error:
        read_plane_histograms(path)
    assert error.value.reason == "no_rows"


@pytest.mark.parametrize("conflicting", [False, True])
def test_a_repeated_plane_row_is_refused(tmp_path, conflicting):
    a, b = record("c/r/a.tif"), record("c/r/b.tif")
    path = write_plane_histograms([a, b], tmp_path / "plane_histograms.parquet")
    table = pq.read_table(path)
    repeated = table.slice(1, 1)
    if conflicting:  # same plane, other counts: still one plane twice
        other = [compute_plane_histogram(np.array([[9, 9], [9, 200]], np.uint8), 2)]
        written = write_plane_histograms([record("c/r/b.tif", other)], tmp_path / "o.parquet")
        repeated = pq.read_table(written)
        assert repeated.to_pylist() != table.slice(1, 1).to_pylist()
    pq.write_table(pa.concat_tables([table, repeated]), path)
    with pytest.raises(
        PlaneHistogramsError, match="row 3: plane c/r/b.tif::z=0,t=0 is already in row 2"
    ):
        read_plane_histograms(path)


def test_planes_that_differ_in_z_t_or_folder_are_not_repeats(tmp_path):
    records = [
        record("c/r/a.tif"),
        record("c/r/a.tif", t=1),
        record("c/r/a.tif", z=2, t=1),
        record("c/s/a.tif"),
    ]
    back = read_plane_histograms(write_plane_histograms(records, tmp_path / "t.parquet"))
    assert [r.plane_id for r in back] == [r.plane_id for r in records]


def test_repeated_planes_are_refused_by_every_entry_point(tmp_path):
    a, b = record("c/r/a.tif"), record("c/r/b.tif")
    message = "more than once: c/r/b.tif::z=0,t=0 \\(2 times\\)"
    with pytest.raises(ValueError, match=message):
        write_plane_histograms([a, b, b], tmp_path / "t.parquet")
    assert not (tmp_path / "t.parquet").exists()
    with pytest.raises(ValueError, match=message):
        scope_groups([a, b, b], NormalizationSettings())
    with pytest.raises(ValueError, match=message):
        fit([a, b, b], NormalizationSettings(method="minmax"))
    with pytest.raises(ValueError, match=message):
        image_summaries([a, b, b])


@pytest.mark.parametrize("value", [-1, True, 1.5, 1.0, "1", np.float64(2.0), np.bool_(True)])
@pytest.mark.parametrize("name", ["z", "t"])
def test_plane_coordinates_must_be_whole_numbers_from_zero(name, value):
    with pytest.raises(
        ValueError, match=f"its {name} coordinate must be a whole number 0 or above"
    ):
        record(**{name: value})


def test_valid_plane_coordinates():
    plane = record(z=np.int64(3), t=None)
    assert (plane.z, plane.t) == (3, 0) and type(plane.z) is int
    assert record(z=2**40, t=7).plane_id == f"c/r/a.tif::z={2**40},t=7"


@pytest.mark.parametrize("column", ["z", "t"])
def test_negative_coordinates_in_the_file_are_refused(tmp_path, column):
    path = edited(tmp_path, [record()], {column: -1})
    with pytest.raises(PlaneHistogramsError, match="row 1: its z .* coordinates must be") as error:
        read_plane_histograms(path)
    assert error.value.reason == "plane_value"


# --- The reader's rules for in-memory histograms (#106) ----------------------------------------


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"dtype": np.dtype(bool)}, "not supported"),
        ({"dtype": np.dtype(np.float16)}, "not supported"),
        ({"bin_count": 2.0}, "whole number"),
        ({"bin_count": 0}, "between 1 and 256"),
        ({"bin_count": True}, "whole number"),
        ({"binning_min": 0.5, "pixel_min": 0.5}, "whole number"),
        ({"binning_max": 1.5}, "whole number"),
        ({"binning_max": "1", "pixel_max": "1"}, "whole number"),
        ({"pixel_max": 300, "binning_max": 300}, "outside the uint8 range"),
        ({"pixel_min": np.int64(-1), "binning_min": -1}, "outside the uint8 range"),
    ],
)
def test_in_memory_histograms_follow_the_reader_rules(changes, message):
    with pytest.raises(ValueError, match=message):
        histogram(**changes)


def test_bin_count_of_a_wide_type_is_checked():
    counts = np.zeros(70_000, np.int64)
    counts[0] = 1
    with pytest.raises(ValueError, match="between 1 and 65,536"):
        PlaneHistogram(np.dtype(np.uint16), 70_000, 0, 0, counts, 1, 1, 0, 0)


def test_numpy_integer_limits_become_python_integers_exactly():
    built = histogram(
        binning_min=np.uint8(0),
        binning_max=np.int64(1),
        pixel_min=np.uint64(0),
        bin_count=np.int16(2),
    )
    plain = histogram()
    assert [getattr(built, name) for name in LIMIT_NAMES] == [
        getattr(plain, name) for name in LIMIT_NAMES
    ]
    for name in ("binning_min", "binning_max", "pixel_min", "pixel_max", "bin_count"):
        assert type(getattr(built, name)) is int
    big = np.uint64(2**64 - 1)
    counts = np.zeros(65_536, np.int64)
    counts[-1] = 1
    wide = PlaneHistogram(np.dtype(np.uint64), 65_536, big, big, counts, 1, 1, big, big)
    assert wide.pixel_max == 2**64 - 1 and type(wide.pixel_max) is int


def test_float_limits_must_be_numbers():
    fields = dict(
        dtype=np.dtype(np.float64),
        bin_count=2,
        counts=np.array([1, 1], np.int64),
        total_pixel_count=2,
        valid_pixel_count=2,
    )
    good = PlaneHistogram(
        binning_min=np.float32(0), binning_max=1, pixel_min=0, pixel_max=1.0, **fields
    )
    assert all(type(v) is float for v in (good.binning_min, good.binning_max, good.pixel_min))
    with pytest.raises(ValueError, match="must be a number"):
        PlaneHistogram(binning_min="0", binning_max=1.0, pixel_min="0", pixel_max=1.0, **fields)
    with pytest.raises(ValueError, match="beyond the float64 range"):
        PlaneHistogram(
            binning_min=0.0, binning_max=2**1100, pixel_min=0.0, pixel_max=2**1100, **fields
        )


@pytest.mark.parametrize(
    "mean, std, message",
    [
        (None, 0, "must be a number"),
        ("x", 0, "must be a number"),
        (2**1100, 0, "beyond the float64 range"),
        (1.0, 2**1100, "beyond the float64 range"),
        (1.0, True, "must be a number"),
    ],
)
def test_tail_values_are_refused_with_value_error(mean, std, message):
    with pytest.raises(ValueError, match=message):
        HistogramTail(1, mean, std)
