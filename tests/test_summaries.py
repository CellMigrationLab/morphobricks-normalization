"""Per-image intensity summaries from plane_histograms.parquet rows (contract §7.1, N50)."""

import gc
import re
import weakref

import numpy as np
import pytest

from morphobricks_normalization import (
    SINGLE,
    HistogramSettings,
    IncompatibleSummariesError,
    PlaneRecord,
    compute_plane_histogram,
    image_summaries,
    iter_image_summaries,
    read_plane_histograms,
    saturated_count,
    summary_columns,
    write_plane_histograms,
)
from simulation import cached_design, channel_ids, simulate_plane

CHANNEL_COLUMN = re.compile(
    r"^[A-Z][A-Za-z]*_[A-Z][A-Za-z]*_[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*$"
)


def record(path, planes, z=0, t=0, bin_count=None, labels=("control", "rep1", SINGLE), ids=None):
    """One XYC plane of ``path``; ``planes`` holds one array per channel (``ch0``, ``ch1``...)."""
    histograms = [compute_plane_histogram(p, bin_count) for p in planes]
    ids = channel_ids(len(planes)) if ids is None else ids
    return PlaneRecord(
        path, *labels, histograms=histograms, z=z, t=t, position_id="p", channels=ids
    )


def direct(pixels, low=1.0, high=99.8):
    """Contract §7.1 on the pixels: inverse-CDF percentiles, fraction at the type's maximum."""
    x = np.asarray(pixels)
    finite = x[np.isfinite(x)]
    saturated = None
    if x.dtype.kind in "iu":
        saturated = np.count_nonzero(finite == np.iinfo(x.dtype).max) / finite.size
    return (
        np.percentile(finite, 50, method="inverted_cdf"),
        np.percentile(finite, low, method="inverted_cdf"),
        np.percentile(finite, high, method="inverted_cdf"),
        saturated,
    )


def test_summaries_match_numpy_on_the_pixels_for_exact_histograms():
    planes, records = cached_design(seed=10, n_times=2)
    summaries = image_summaries(records)
    pixels = {}
    for labels, path, c, _, plane in planes:
        pixels.setdefault((labels, path), {}).setdefault(c, []).append(plane)
    assert len(summaries) == len(pixels) == 16
    for summary in summaries:
        labels = (summary.condition, summary.biological_repeat, summary.technical_repeat)
        channels = pixels[labels, summary.source_relative_path]
        assert summary.channel_count == len(channels) == 2
        for c, stack in channels.items():
            median, low, high, saturated = direct(np.stack(stack))
            assert summary.median[c] == median
            assert summary.p_low[c] == low
            assert summary.p_high[c] == high
            assert summary.saturated_fraction[c] == saturated == 0.0
            assert summary.exact[c] is True


def test_one_row_per_image_sorted_by_labels_with_z_and_t_pooled():
    rng = np.random.default_rng(1)
    planes = {}
    records = []
    for path, labels in (
        ("treated/rep1/b.tif", ("treated", "rep1", SINGLE)),
        ("control/rep2/a.tif", ("control", "rep2", SINGLE)),
        ("control/rep1/c.tif", ("control", "rep1", SINGLE)),
    ):
        for z in range(3):
            for t in range(2):
                plane = simulate_plane(rng, np.uint16, (12, 12), brightness=1 + z + t)
                planes.setdefault(path, []).append(plane)
                records.append(record(path, [plane], z=z, t=t, labels=labels))
    summaries = image_summaries(records[::-1])
    assert [s.source_relative_path for s in summaries] == [
        "control/rep1/c.tif",
        "control/rep2/a.tif",
        "treated/rep1/b.tif",
    ]
    for summary in summaries:
        median, low, high, _ = direct(np.stack(planes[summary.source_relative_path]))
        assert (summary.median, summary.p_low, summary.p_high) == ((median,), (low,), (high,))
        assert summary.image_file == summary.source_relative_path.rsplit("/", 1)[-1]


def test_other_percentiles():
    rng = np.random.default_rng(2)
    plane = simulate_plane(rng, np.uint16, (20, 20))
    (summary,) = image_summaries([record("a.tif", [plane])], percentile=(5, 95))
    _, low, high, _ = direct(plane, 5, 95)
    assert summary.percentile == (5.0, 95.0)
    assert (summary.p_low, summary.p_high) == ((low,), (high,))


@pytest.mark.parametrize("percentile", [(99.8, 1.0), (-1, 50), (1, 101), (50, 50)])
def test_invalid_percentiles_are_refused(percentile):
    with pytest.raises(ValueError, match="0 <= low < high <= 100"):
        image_summaries([], percentile=percentile)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int8, np.int16])
def test_saturated_fraction_counts_the_type_maximum(dtype):
    rng = np.random.default_rng(3)
    top = np.iinfo(dtype).max
    planes = []
    for k in range(3):
        plane = rng.integers(np.iinfo(dtype).min, top, size=(16, 16), endpoint=False).astype(dtype)
        plane.flat[: 7 * k] = top  # 0, 7 and 14 saturated pixels
        planes.append(plane)
    records = [record("a.tif", [p], z=z) for z, p in enumerate(planes)]
    (summary,) = image_summaries(records)
    assert summary.saturated_fraction == (21 / (3 * 256),)
    assert summary.saturated_fraction[0] == direct(np.stack(planes))[3]


def test_saturated_fraction_with_coarse_bins():
    rng = np.random.default_rng(4)
    # 64 bins over the values 65436 to 65535 (100 values): bins of one or two
    # values, the last one holding only 65535.
    alone = rng.integers(65436, 65535, size=(16, 16), endpoint=True).astype(np.uint16)
    alone.flat[:2] = (65436, 65535)
    histogram = compute_plane_histogram(alone, 64)
    assert histogram.integer_bin_limits()[-1] == (65535, 65535)
    assert not histogram.is_exact
    # 64 bins over 0 to 65535: the last bin holds 1024 values.
    shared = rng.integers(0, 60000, size=(16, 16)).astype(np.uint16)
    shared[0, :3] = 65535
    below = rng.integers(0, 60000, size=(16, 16)).astype(np.uint16)

    (summary,) = image_summaries([record("a.tif", [alone], bin_count=64)])
    assert summary.saturated_fraction == (np.count_nonzero(alone == 65535) / 256,)
    assert summary.exact == (False,)
    # The maximum shares its bin with other values: unknown, so blank.
    (summary,) = image_summaries([record("a.tif", [shared], bin_count=64)])
    assert summary.saturated_fraction == (None,)
    # Bins of many values, but no pixel at the type's maximum: none saturated.
    (summary,) = image_summaries([record("a.tif", [below], bin_count=64)])
    assert summary.saturated_fraction == (0.0,)
    # One plane with an unknown count makes the image's fraction unknown.
    records = [record("a.tif", [alone], bin_count=64), record("a.tif", [shared], z=1, bin_count=64)]
    (summary,) = image_summaries(records)
    assert summary.saturated_fraction == (None,)


def test_float_images_have_no_saturated_fraction():
    rng = np.random.default_rng(5)
    plane = simulate_plane(rng, np.float32, (20, 20))
    (summary,) = image_summaries([record("a.tif", [plane], bin_count=4096)])
    median, low, high, saturated = direct(plane)
    assert saturated is None and summary.saturated_fraction == (None,)
    assert summary.exact == (False,)
    bound = compute_plane_histogram(plane, 4096).max_representative_error
    for value, expected in ((summary.median, median), (summary.p_low, low), (summary.p_high, high)):
        # In float64: NumPy 2 would subtract a Python float from a float32 in float32.
        assert abs(value[0] - float(expected)) <= bound * (1 + 1e-9)


def test_a_channel_without_finite_pixels_is_blank():
    rng = np.random.default_rng(6)
    good = simulate_plane(rng, np.float32, (8, 8))
    empty = np.full((8, 8), np.nan, np.float32)
    (summary,) = image_summaries([record("a.tif", [good, empty], bin_count=100)])
    assert summary.median[0] is not None
    assert (summary.median[1], summary.p_low[1], summary.p_high[1]) == (None, None, None)
    assert summary.saturated_fraction == (None, None)
    row = summary.to_row()
    assert row["Intensity_MedianIntensity_ch1"] is None


def test_images_with_different_channels_are_summarized_by_channel_id():
    # ADR 0003 replaces N43: each summary holds its image's channels, by ID.
    rng = np.random.default_rng(7)
    plane = simulate_plane(rng, np.uint16, (8, 8))
    other = simulate_plane(rng, np.uint16, (8, 8))
    records = [
        record("a.tif", [plane], ids=("DNA",)),
        record("b.tif", [other, plane], ids=("PHASE", "DNA")),
    ]
    a, b = image_summaries(records)
    assert (a.channels, b.channels) == (("DNA",), ("DNA", "PHASE"))
    assert a.median == (b.median[0],)  # DNA is the same pixels in both, whatever its index
    assert b.median[1] == image_summaries([record("c.tif", [other], ids=("PHASE",))])[0].median[0]
    assert "Intensity_MedianIntensity_PHASE" not in a.to_row()  # absent: no value, not zero
    columns = summary_columns(["PHASE", "DNA"])
    assert [c for c in columns if c.startswith("Intensity_MedianIntensity")] == [
        "Intensity_MedianIntensity_DNA",
        "Intensity_MedianIntensity_PHASE",
    ]


def test_planes_of_one_image_with_different_channels_are_refused():
    plane = simulate_plane(np.random.default_rng(8), np.uint16, (8, 8))
    records = [
        record("a.tif", [plane], ids=("DNA",)),
        record("a.tif", [plane], z=1, ids=("PHASE",)),
    ]
    with pytest.raises(ValueError, match="planes list different channels"):
        image_summaries(records)
    with pytest.raises(ValueError, match="planes list different channels"):
        list(iter_image_summaries(records))


def test_rows_have_the_contract_columns():
    _, records = cached_design(seed=10, n_times=2)
    summaries = image_summaries(records)
    columns = summary_columns(channel_ids(2))
    assert columns == [
        "source_relative_path",
        "condition",
        "biological_repeat",
        "technical_repeat",
        "image_file",
        "Intensity_MedianIntensity_ch0",
        "Intensity_LowPercentile_ch0",
        "Intensity_HighPercentile_ch0",
        "Intensity_SaturatedFraction_ch0",
        "Histogram_Exact_ch0",
        "Intensity_MedianIntensity_ch1",
        "Intensity_LowPercentile_ch1",
        "Intensity_HighPercentile_ch1",
        "Intensity_SaturatedFraction_ch1",
        "Histogram_Exact_ch1",
    ]
    assert all(CHANNEL_COLUMN.match(name) for name in columns[5:])
    summary = summaries[0]
    row = summary.to_row()
    assert list(row) == columns
    assert row["image_file"] == summary.image_file
    assert row["Intensity_MedianIntensity_ch1"] == summary.median[1]
    assert row["Intensity_HighPercentile_ch0"] == summary.p_high[0]
    assert row["Histogram_Exact_ch1"] is True


def test_summaries_from_the_written_table_equal_those_from_the_records(tmp_path):
    _, records = cached_design(seed=10, n_times=2)
    path = write_plane_histograms(
        records, tmp_path / "plane_histograms.parquet", channel_ids=channel_ids(2)
    )
    assert image_summaries(read_plane_histograms(path)) == image_summaries(records)


def test_no_records_no_summaries():
    assert image_summaries([]) == []


@pytest.mark.parametrize("first_is_small", [True, False])
@pytest.mark.parametrize(
    ("small", "large"), [(np.uint8, np.uint16), (np.uint16, np.int16), (np.uint8, np.int8)]
)
def test_planes_of_one_image_with_different_pixel_types_are_refused(small, large, first_is_small):
    """Issue #54: no pixel is at either type's maximum, yet the first dtype used to decide."""
    a = record("a.tif", [np.full((8, 8), 100, dtype=small)], z=0)
    b = record("a.tif", [np.full((8, 8), 100, dtype=large)], z=1)
    with pytest.raises(IncompatibleSummariesError, match=r"a\.tif.*different pixel types") as info:
        image_summaries([a, b] if first_is_small else [b, a])
    assert str(np.dtype(small)) in str(info.value) and str(np.dtype(large)) in str(info.value)


def test_same_pixel_type_with_varying_planes_is_accepted():
    records = [record("a.tif", [np.full((8, 8), 10 * (z + 1), np.uint16)], z=z) for z in range(3)]
    (summary,) = image_summaries(records)
    assert summary.saturated_fraction == (0.0,)


def test_different_images_may_differ_in_pixel_type():
    records = [
        record("a.tif", [np.full((8, 8), 5, np.uint8)]),
        record("b.tif", [np.full((8, 8), 5, np.uint16)]),
    ]
    assert [s.dtype for s in image_summaries(records)] == [np.uint8, np.uint16]


# --- streaming API (issue #58) -------------------------------------------------------------


def grouped_records(n_images=4, planes_per_image=3, channels=1, seed=20):
    """Rows grouped by image and sorted as image_summaries sorts its output."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_images):
        labels = ("control", "rep1", SINGLE)
        for z in range(planes_per_image):
            planes = [simulate_plane(rng, np.uint16, (10, 10)) for _ in range(channels)]
            rows.append(record(f"img{i}.tif", planes, z=z, labels=labels))
    return rows


def test_streaming_summaries_equal_the_eager_ones():
    rows = grouped_records(channels=2)
    assert list(iter_image_summaries(rows)) == image_summaries(rows)
    assert list(iter_image_summaries(rows, (5, 95))) == image_summaries(rows, (5, 95))


def test_streaming_emits_one_image_at_a_time_and_drops_its_histograms():
    rows = grouped_records(n_images=3)
    pulled = []
    first_hist = weakref.ref(rows[0].histograms[0])

    def source():
        for row in rows:
            pulled.append(row.plane_id)
            yield row

    stream = iter_image_summaries(source())
    next(stream)
    # The first summary is out once the second image has started, not after all rows.
    assert len(pulled) == 4 < len(rows)
    del rows[:3]  # the caller's own list drops image 0; the stream must not keep it
    gc.collect()
    next(stream)
    gc.collect()
    assert first_hist() is None


def test_streaming_refuses_rows_that_are_not_together():
    rows = grouped_records(n_images=2)
    mixed = [rows[0], rows[3], rows[1], rows[4], rows[2], rows[5]]
    with pytest.raises(ValueError, match="not together"):
        list(iter_image_summaries(mixed))
    # The eager API still accepts any order.
    assert len(image_summaries(mixed)) == 2


def test_streaming_refuses_a_file_under_two_label_sets():
    plane = simulate_plane(np.random.default_rng(1), np.uint16, (8, 8))
    rows = [
        record("a.tif", [plane], z=0, labels=("control", "rep1", SINGLE)),
        record("a.tif", [plane], z=1, labels=("treated", "rep1", SINGLE)),
    ]
    with pytest.raises(ValueError, match="different condition or repeat labels"):
        list(iter_image_summaries(rows))


def test_streaming_refuses_repeated_planes_and_accepts_different_channels_per_image():
    rows = grouped_records(n_images=1)
    with pytest.raises(ValueError, match="more than once"):
        list(iter_image_summaries([*rows, rows[0]]))
    one = grouped_records(n_images=1, channels=1)
    two = [
        r for r in grouped_records(n_images=2, channels=2) if r.source_relative_path == "img1.tif"
    ]
    assert list(iter_image_summaries([*one, *two])) == image_summaries([*one, *two])


def test_streaming_validates_percentiles_at_the_call():
    with pytest.raises(ValueError, match="0 <= low < high <= 100"):
        iter_image_summaries([], percentile=(99.8, 1.0))


def test_streaming_no_records_no_summaries():
    assert list(iter_image_summaries([])) == []


# --- saturated_count (issue #120) ------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "bits"),
    [
        (dtype, bits)
        for dtype in (np.uint8, np.uint16, np.int8, np.int16, np.uint32, np.int32)
        for bits in (None, 1, 5, 8, 12, 16)
        if bits is None or bits <= np.iinfo(dtype).bits
    ],
)
def test_saturated_count_on_exact_histograms_is_morphorelates_count(dtype, bits):
    """At or above 2**bits - 1 (capped at the type's maximum), else at the type's maximum."""
    info = np.iinfo(dtype)
    level = info.max if bits is None else min(2**bits - 1, info.max)
    rng = np.random.default_rng(bits or 0)
    low = max(info.min, level - 200)
    plane = rng.integers(low, level, size=300, endpoint=True).astype(dtype)
    plane[:7] = level
    histogram = compute_plane_histogram(plane, 256)
    assert histogram.is_exact
    assert saturated_count(histogram, bits) == np.count_nonzero(plane >= level) >= 7


def test_saturated_count_counts_values_above_the_significant_bits_level():
    """A 12-bit camera in uint16: 4095 and anything above it are saturated."""
    plane = np.array([0, 100, 4094, 4095, 4095, 5000, 65535], np.uint16)
    histogram = compute_plane_histogram(plane)
    assert saturated_count(histogram, 12) == 4
    assert saturated_count(histogram) == saturated_count(histogram, 16) == 1
    assert saturated_count(histogram, np.int64(12)) == 4


def test_saturated_count_is_zero_below_the_level_whatever_the_bins():
    plane = np.arange(0, 60000, 7).astype(np.uint16)
    histogram = compute_plane_histogram(plane, 16)
    assert saturated_count(histogram) == 0
    nothing = compute_plane_histogram(np.zeros(0, np.uint16))
    assert saturated_count(nothing) == 0


def test_saturated_count_is_none_when_the_level_shares_a_bin():
    plane = np.array([0, 65000, 65535, 65535], np.uint16)
    histogram = compute_plane_histogram(plane, 16)
    assert histogram.integer_bin_limits()[-1][0] < 65535
    assert saturated_count(histogram) is None
    # 4095 falls inside a bin of many values, with pixels on both sides of it.
    plane = np.array([0, 4000, 4090, 4100, 65535], np.uint16)
    assert saturated_count(compute_plane_histogram(plane, 16), 12) is None


def test_saturated_count_with_robust_range_tails():
    robust = HistogramSettings(histogram_range="robust", robust_quantiles=(1.0, 99.0))
    # The overflow holds only 65535, one above the binning maximum: exact.
    plane = np.concatenate([np.arange(1000, 1990), np.full(10, 65535)]).astype(np.uint16)
    plane[:5] = 65534
    histogram = compute_plane_histogram(plane, 64, settings=robust)
    assert (histogram.binning_max, histogram.overflow.count) == (65534, 10)
    assert saturated_count(histogram) == 10
    # The overflow runs from 1990 to 65535: how many of its pixels are 65535 is unknown.
    plane = np.concatenate([np.arange(1000, 1990), np.full(10, 65535)]).astype(np.uint16)
    histogram = compute_plane_histogram(plane, 64, settings=robust)
    assert histogram.binning_max < 65534 and not histogram.overflow.is_empty
    assert saturated_count(histogram) is None
    # Every pixel at or above the level, tails included.
    plane = np.arange(5000, 7000).astype(np.uint16)
    histogram = compute_plane_histogram(plane, 64, settings=robust)
    assert histogram.has_tails
    assert saturated_count(histogram, 12) == plane.size
    # The level lies in the underflow, which also holds lower values.
    plane = np.arange(1000, 3000).astype(np.uint16)
    histogram = compute_plane_histogram(
        plane, 64, settings=HistogramSettings(histogram_range="robust", robust_quantiles=(5, 99))
    )
    assert histogram.binning_min > 1023 > histogram.pixel_min
    assert saturated_count(histogram, 10) is None


@pytest.mark.parametrize("seed", range(30))
def test_saturated_count_is_exact_or_none(seed):
    """Never a guess: the count is the pixels' own count whenever it is given."""
    rng = np.random.default_rng(seed)
    dtype = (np.uint16, np.int16, np.uint32)[seed % 3]
    info = np.iinfo(dtype)
    width = int(rng.integers(2, 5000))
    low = int(info.max) - width
    plane = rng.integers(low, info.max, size=400, endpoint=True).astype(dtype)
    plane[: int(rng.integers(0, 40))] = info.max
    settings = HistogramSettings(histogram_range=("minmax", "robust")[seed % 2])
    histogram = compute_plane_histogram(plane, int(rng.integers(2, 300)), settings=settings)
    bits = (None, 12, 15, info.bits)[seed % 4]
    level = info.max if bits is None else min(2**bits - 1, info.max)
    count = saturated_count(histogram, bits)
    assert count is None or count == np.count_nonzero(plane >= level)
    if histogram.is_exact:
        assert count is not None


def _count_or_none(plane, histogram, level):
    """The pixels at or above ``level``, or None where contract §7.1 makes them unknown."""
    if plane.max() < level or plane.min() >= level:
        return np.count_nonzero(plane >= level)
    if histogram.overflow.count and histogram.binning_max + 1 < level:
        return None
    if histogram.underflow.count and histogram.binning_min > level:
        return None
    for (first, last), count in zip(
        histogram.integer_bin_limits(), histogram.counts.tolist(), strict=True
    ):
        if count and first < level <= last:
            return None
    return np.count_nonzero(plane >= level)


SATURATION_DTYPES = [np.dtype(f"{kind}{size}") for kind in "iu" for size in (1, 2, 4, 8)]


@pytest.mark.parametrize("dtype", SATURATION_DTYPES, ids=str)
@pytest.mark.parametrize("histogram_range", ["minmax", "robust"])
def test_saturated_count_equals_the_direct_count_or_none(dtype, histogram_range):
    """Every pixel type, narrow to full spans, tails, coarse bins and significant bits."""
    rng = np.random.default_rng(11)
    info = np.iinfo(dtype)
    top = int(info.max)
    settings = HistogramSettings(histogram_range=histogram_range, robust_quantiles=(5.0, 95.0))
    outcomes = set()
    for bits in (None, info.bits - 1, info.bits // 2):
        level = top if bits is None else min(2**bits - 1, top)
        for span in (3, 100, 2 ** (info.bits // 2), 2 ** (info.bits - 2), 2**info.bits):
            low = max(int(info.min), level - span)
            high = min(top, level + span // 3)
            for saturated in (0, 1, 30, 300):
                plane = rng.integers(low, high, 300, dtype=dtype, endpoint=True)
                if saturated == 0:
                    plane = np.minimum(plane, np.array(level - 1, dtype))
                plane[:saturated] = level
                for bin_count in (2, 7, 256):
                    histogram = compute_plane_histogram(plane, bin_count, settings=settings)
                    count = saturated_count(histogram, bits)
                    assert count == _count_or_none(plane, histogram, level)
                    assert count is None or type(count) is int
                    outcomes.add("unknown" if count is None else min(count, 1))
    assert outcomes == {"unknown", 0, 1}


@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
def test_saturated_count_of_a_wide_64_bit_range_is_exact(dtype):
    """The limits are Python integers there: values float64 or int64 cannot tell apart."""
    info = np.iinfo(dtype)
    top = int(info.max)
    plane = np.array([int(info.min), 5, top - 1, top, top], dtype)
    histogram = compute_plane_histogram(plane, 256)
    assert isinstance(histogram._integer_bin_limits[0], list)
    assert saturated_count(histogram) is None
    # 2**60 values from level - 2**59: the level is the first value of bin 128, and the value
    # one below it (the same float64) is in bin 127, so the count is known.
    level = 2**62 - 1
    low = level - 2**59
    plane = np.array([low, level - 1, level, level, low + 2**60 - 1], dtype)
    histogram = compute_plane_histogram(plane, 256)
    assert isinstance(histogram._integer_bin_limits[0], list)
    assert histogram.integer_bin_limits()[128][0] == level
    assert saturated_count(histogram, 62) == 3
    robust = HistogramSettings(histogram_range="robust", robust_quantiles=(1.0, 90.0))
    plane = np.array([int(info.min)] * 10 + [top - 1] * 85 + [top] * 5, dtype)
    histogram = compute_plane_histogram(plane, 256, settings=robust)
    assert (histogram.binning_max, histogram.overflow.count) == (top - 1, 5)
    assert saturated_count(histogram) == 5


def test_saturated_count_builds_no_list_of_every_bin(monkeypatch):
    """The int64 limits are searched; the 65,536 Python pairs are only for wide 64-bit ranges."""
    histogram = compute_plane_histogram(np.array([0, 4095, 65535, 65535], np.uint16))
    monkeypatch.setattr(
        type(histogram), "integer_bin_limits", lambda self: pytest.fail("a list of every bin")
    )
    assert saturated_count(histogram) == 2
    assert saturated_count(histogram, 12) == 3


@pytest.mark.parametrize("bits", [0, 17, -1, True, 12.0, "12"])
def test_saturated_count_refuses_bits_outside_the_pixel_type(bits):
    histogram = compute_plane_histogram(np.array([1, 2, 3], np.uint16))
    with pytest.raises(ValueError, match="significant_bits must be a whole number from 1 to 16"):
        saturated_count(histogram, bits)


def test_saturated_count_refuses_float_histograms():
    histogram = compute_plane_histogram(np.array([0.0, 1.0, 2.0], np.float32), 8)
    with pytest.raises(ValueError, match="floating-point pixels have no saturation level"):
        saturated_count(histogram)


def test_saturated_fraction_is_saturated_count_over_the_valid_pixels():
    rng = np.random.default_rng(7)
    planes = [rng.integers(0, 65535, size=(16, 16), endpoint=True).astype(np.uint16) for _ in "ab"]
    planes[0].flat[:9] = 65535
    (summary,) = image_summaries([record("a.tif", [p], z=z) for z, p in enumerate(planes)])
    counts = [saturated_count(compute_plane_histogram(p)) for p in planes]
    assert summary.saturated_fraction == (sum(counts) / 512,)
