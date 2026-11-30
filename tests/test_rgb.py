"""RGB images: StarDist's percentile normalization (contract §3.3, §5, N33, N39, N40, N48, N49)."""

import numpy as np
import pytest

from morphobricks_normalization import (
    IncompatibleSummariesError,
    MethodNotAllowedError,
    NormalizationSettings,
    NoValidPixelsError,
    Parameters,
    PlaneRecord,
    PooledHistogram,
    WeightedHistogram,
    check_settings,
    compute_plane_histogram,
    fit,
    group_name,
    rgb_percentile,
    scope_groups,
)
from morphobricks_normalization import fitting as fitting_module
from morphobricks_normalization.fitting import offset_column, scale_column
from morphobricks_normalization.rgb import EPSILON, apply_rgb, check_rgb
from simulation import cached_rgb_design, make_rgb_records, simulate_rgb_design

RGB = ("R", "G", "B")
RGB_SORTED = ("B", "G", "R")
RGB_MESSAGE = (
    "RGB normalization needs images with exactly three 8- or 16-bit colour channels, but these "
    "images have {} channels of type {}. Check the axis mapping (the samples axis must be the "
    "channel axis), or choose image type 'fluorescence'."
)
DTYPES = {"uint8": {"dtype": np.uint8}, "uint16": {"dtype": np.uint16, "top": 4095}}


def rgb(**changes):
    # The FOV scope, the default before v0.9.0 (biological_repeat since: ADR 0011).
    return NormalizationSettings(image_type="rgb", **{"scope": "fov", **changes})


def direct(pixels, low=1.0, high=99.8):
    """Contract §3.3 on the pixels: np.percentile, then CSBDeep's float32 arithmetic."""
    x = np.asarray(pixels)
    mi, ma = np.percentile(x, low), np.percentile(x, high)
    x32, mi32, ma32 = x.astype(np.float32), np.float32(mi), np.float32(ma)
    return mi, ma - mi + 1e-20, (x32 - mi32) / (ma32 - mi32 + np.float32(1e-20))


def assert_rgb(parameters, offset, scale):
    assert parameters.channels == ("B", "G", "R")
    assert parameters.offset == (offset,) * 3
    assert parameters.scale == (scale,) * 3


def group_pixels(images, members):
    lookup = {(path, t): pixels for _, path, t, pixels in images}
    return np.stack([lookup[r.source_relative_path, r.t] for r in members])


@pytest.mark.parametrize("kind", DTYPES)
def test_image_scope_matches_the_direct_formula_from_pixels_and_from_the_file(kind):
    images, records = cached_rgb_design(seed=30, n_times=2, **DTYPES[kind])
    settings = rgb()
    groups, _ = scope_groups(records, settings)
    assert len(groups) == 8
    for key, members in groups.items():
        pixels = group_pixels(images, members)  # (T, Y, X, 3)
        offset, scale, expected = direct(pixels)
        from_file = fit(members, settings, group=group_name(key))
        from_pixels = fit(pixels, settings, group=group_name(key), channel_axis=-1)
        assert from_file == from_pixels
        assert_rgb(from_file, offset, scale)
        assert from_file.exact and from_file.issues == ()
        assert from_file.method == "rgb percentile 1-99.8"
        normalized = from_file.apply(pixels, channel_axis=-1)
        assert normalized.dtype == np.float32
        np.testing.assert_array_equal(normalized, expected)


@pytest.mark.parametrize("kind", DTYPES)
def test_matches_csbdeep_normalize_bit_for_bit(kind):
    utils = pytest.importorskip("csbdeep.utils")
    images, _ = cached_rgb_design(seed=31, **DTYPES[kind])
    for _, _, _, pixels in images:
        expected = utils.normalize(pixels, 1, 99.8, axis=(0, 1, 2))
        parameters = fit(pixels, rgb(scope="patch"), channel_axis=-1)
        assert parameters.offset[0] == np.percentile(pixels, 1)
        normalized = parameters.apply(pixels, channel_axis=-1)
        assert normalized.dtype == expected.dtype == np.float32
        np.testing.assert_array_equal(normalized, expected)


def test_percentiles_other_than_the_default():
    images, records = cached_rgb_design(seed=32)
    settings = rgb(percentile=(0.5, 95))
    assert settings.method_name == "rgb percentile 0.5-95"
    pixels = images[0][3]
    offset, scale, expected = direct(pixels, 0.5, 95)
    parameters = fit(records[:1], settings)
    assert_rgb(parameters, offset, scale)
    np.testing.assert_array_equal(parameters.apply(pixels, channel_axis=2), expected)


@pytest.mark.parametrize("pooling", ["pixels", "conditions"])
def test_biological_repeat_pools_red_green_and_blue_of_the_repeat_group(pooling):
    images, records = cached_rgb_design(seed=33)
    settings = rgb(scope="biological_repeat", pooling=pooling)
    groups, _ = scope_groups(records, settings)
    assert sorted(groups) == [("2024_05_01",), ("2024_05_02",)]
    for key, members in groups.items():
        assert {r.condition for r in members} == {"control", "treated"}
        offset, scale, _ = direct(group_pixels(images, members))
        # Both conditions have the same pixel count, so every weight is 1 (N49).
        parameters = fit(members, settings, group=group_name(key))
        assert_rgb(parameters, offset, scale)
        assert parameters.scope == "biological_repeat"


def test_pooling_weights_agree_for_a_single_condition():
    images = simulate_rgb_design(seed=34, design={"control": ("r1", "r2")}, n_images=3)
    records = make_rgb_records(images)
    by_pixels = fit(records, rgb(scope="biological_repeat", pooling="pixels"))
    by_conditions = fit(records, rgb(scope="biological_repeat", pooling="conditions"))
    assert by_pixels == by_conditions
    offset, scale, _ = direct(np.stack([pixels for *_, pixels in images]))
    assert_rgb(by_pixels, offset, scale)


def test_condition_weights_count_as_repeated_pixels():
    # Contract §4.3 and N49: with whole-number weights, the weighted linear
    # percentile is np.percentile of the pixels repeated by their weight.
    images = simulate_rgb_design(seed=35, design={"a": ("r1",)}, n_images=3)
    # Condition b is darker, so weighting it more moves the percentiles.
    images += simulate_rgb_design(seed=36, design={"b": ("r1",)}, n_images=1, top=150)
    records = make_rgb_records(images)
    a = np.stack([p for labels, *_, p in images if labels[0] == "a"])
    b = np.stack([p for labels, *_, p in images if labels[0] == "b"])
    assert a.size == 3 * b.size
    parameters = fit(records, rgb(scope="biological_repeat", pooling="conditions"))
    offset, scale, _ = direct(np.concatenate([a.ravel(), np.tile(b.ravel(), 3)]))
    assert_rgb(parameters, offset, scale)
    by_pixels = fit(records, rgb(scope="biological_repeat"))
    assert_rgb(by_pixels, *direct(np.concatenate([a.ravel(), b.ravel()]))[:2])
    assert by_pixels.offset != parameters.offset or by_pixels.scale != parameters.scale


def test_per_time_point_groups():
    images, records = cached_rgb_design(seed=37, n_times=2)
    settings = rgb(per_time_point=True)
    groups, _ = scope_groups(records, settings)
    for key, members in groups.items():
        assert {r.t for r in members} == {key[1]}
        offset, scale, _ = direct(group_pixels(images, members))
        assert_rgb(fit(members, settings, group=group_name(key)), offset, scale)


def test_patch_scope_from_pixels_in_any_axis_order():
    images, _ = cached_rgb_design(seed=38)
    pixels = images[0][3][3:15, 5:20]
    offset, scale, expected = direct(pixels)
    channels_first = np.moveaxis(pixels, -1, 0)
    parameters = fit(channels_first, rgb(scope="patch"), group="img::p1", channel_axis=0)
    assert_rgb(parameters, offset, scale)
    assert (parameters.scope, parameters.group) == ("patch", "img::p1")
    normalized = parameters.apply(channels_first, channel_axis=0)
    np.testing.assert_array_equal(normalized, np.moveaxis(expected, -1, 0))


def test_a_constant_image_gives_zeros_not_an_error():
    pixels = np.full((5, 6, 3), 200, np.uint8)
    parameters = fit(pixels, rgb(scope="patch"), channel_axis=-1)
    assert_rgb(parameters, 200.0, EPSILON)
    normalized = parameters.apply(pixels, channel_axis=-1)
    np.testing.assert_array_equal(normalized, np.zeros(pixels.shape, np.float32))
    np.testing.assert_array_equal(normalized, direct(pixels)[2])
    # Read back from its columns, the 1e-20 scale gives the same zeros.
    again = Parameters.from_columns(parameters.to_columns(), rgb(scope="patch"))
    assert again == parameters
    np.testing.assert_array_equal(again.apply(pixels, channel_axis=-1), normalized)
    # A constant colour (different R, G and B) still spreads its three values.
    colour = np.empty((4, 4, 3), np.uint8)
    colour[...] = (10, 20, 30)
    offset, scale, expected = direct(colour)
    parameters = fit(colour, rgb(scope="patch"), channel_axis=-1)
    assert_rgb(parameters, offset, scale)
    np.testing.assert_array_equal(parameters.apply(colour, channel_axis=-1), expected)


def test_fluorescence_still_refuses_zero_spread():
    pixels = np.full((5, 6, 3), 200, np.uint8)
    with pytest.raises(ValueError, match="intensity spread is zero"):
        fit(pixels, NormalizationSettings(scope="patch"), channel_axis=-1, channels=("A", "B", "C"))


def test_columns_hold_the_shared_value_and_round_trip_exactly():
    _, records = cached_rgb_design(seed=39, **DTYPES["uint16"])
    settings = rgb()
    parameters = fit(records[:2], settings, group="control/2024_05_01/img_01.tif")
    columns = parameters.to_columns()
    for c in ("R", "G", "B"):
        assert columns[offset_column(c)] == repr(parameters.offset[0])
        assert columns[scale_column(c)] == repr(parameters.scale[0])
    assert columns["normalization_method"] == "rgb percentile 1-99.8"
    assert offset_column("C0") not in columns
    again = Parameters.from_columns(columns, settings)
    assert again == parameters
    assert (again.offset, again.scale, again.channels) == (
        parameters.offset,
        parameters.scale,
        parameters.channels,
    )


def test_from_columns_refuses_incomplete_or_different_rgb_values():
    parameters = Parameters(
        "rgb percentile 1-99.8", "fov", "g", True, (2.0,) * 3, (5.0,) * 3, RGB_SORTED
    )
    columns = parameters.to_columns()
    with pytest.raises(ValueError, match="Normalization_Offset_B, Normalization_Scale_B"):
        Parameters.from_columns({**columns, offset_column("B"): "", scale_column("B"): ""}, rgb())
    with pytest.raises(ValueError, match="also holds channel"):
        Parameters.from_columns(
            {**columns, offset_column("C3"): "1.0", scale_column("C3"): "2.0"}, rgb()
        )
    with pytest.raises(ValueError, match="the same offset and scale"):
        Parameters.from_columns({**columns, offset_column("G"): "2.5"}, rgb())
    with pytest.raises(ValueError, match="the settings use 'percentile 1-99.8'"):
        Parameters.from_columns(columns, NormalizationSettings())


@pytest.mark.parametrize("shape", [(6, 6, 2), (6, 6, 4), (6, 6, 1)])
def test_wrong_channel_counts_are_refused(shape):
    with pytest.raises(ValueError) as error:
        fit(np.zeros(shape, np.uint8), rgb(scope="patch"), channel_axis=-1)
    assert str(error.value) == RGB_MESSAGE.format(shape[-1], "uint8")
    with pytest.raises(ValueError, match="have 1 channels of type uint16"):
        fit(np.zeros((6, 6), np.uint16), rgb(scope="patch"))
    histogram = compute_plane_histogram(np.arange(10, dtype=np.uint8))
    row = PlaneRecord(
        "c/r/a.tif",
        "c",
        "r",
        "single",
        (histogram,) * shape[-1],
        position_id="p",
        channels=("R", "G", "B", "PHASE")[: shape[-1]],
    )
    with pytest.raises(ValueError) as error:
        fit([row], rgb())
    assert str(error.value) == RGB_MESSAGE.format(shape[-1], "uint8")


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_float_rgb_is_refused(dtype):
    pixels = np.random.default_rng(40).random((6, 6, 3)).astype(dtype)
    with pytest.raises(ValueError) as error:
        fit(pixels, rgb(scope="patch"), channel_axis=-1)
    assert str(error.value) == RGB_MESSAGE.format(3, np.dtype(dtype).name)
    rows = make_rgb_records([(("c", "r", "single"), "c/r/a.tif", 0, pixels)])
    with pytest.raises(ValueError, match=f"3 channels of type {np.dtype(dtype).name}"):
        fit(rows, rgb())


def test_wrong_choices_are_refused_before_any_pixel_is_read():
    with pytest.raises(MethodNotAllowedError, match="StarDist's percentile method only"):
        rgb(method="zscore")
    with pytest.raises(MethodNotAllowedError, match="needs the preprocessing brick"):
        check_settings(rgb(scope="biological_repeat"), statistics_file=False)
    assert check_settings(rgb(scope="patch"), statistics_file=False) == []
    with pytest.raises(ValueError, match="0 <= low < high <= 100"):
        rgb(percentile=(99.8, 1))


def test_approximate_histograms_stay_within_their_bound():
    images, records = cached_rgb_design(seed=41, bin_count=16)
    parameters = fit(records[:2], rgb(), group="g")
    assert not parameters.exact
    assert [issue.code for issue in parameters.issues] == ["approximate_parameters"]
    pixels = group_pixels(images, records[:2])
    bound = max(h.max_representative_error for r in records[:2] for h in r.histograms)
    offset, scale, _ = direct(pixels)
    assert abs(parameters.offset[0] - offset) <= bound
    assert abs(parameters.offset[0] + parameters.scale[0] - (offset + scale)) <= bound


def test_a_group_without_pixels_names_the_three_channels():
    empty = compute_plane_histogram(np.zeros((0, 0), np.uint8))
    row = PlaneRecord("c/r/a.tif", "c", "r", "single", (empty,) * 3, position_id="p", channels=RGB)
    with pytest.raises(NoValidPixelsError, match="Group 'g', channels R, G and B"):
        fit([row], rgb(), group="g")


def test_apply_returns_a_new_array_and_never_changes_the_input():
    pixels = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    before = pixels.copy()
    parameters = fit(pixels, rgb(scope="patch"), channel_axis=-1)
    normalized = parameters.apply(pixels, channel_axis=-1)
    np.testing.assert_array_equal(pixels, before)
    assert not np.shares_memory(normalized, pixels)
    with pytest.raises(ValueError, match="give channels"):
        parameters.apply(pixels)
    float_pixels = pixels.astype(np.float32)
    again = parameters.apply(float_pixels, channel_axis=-1)
    assert not np.shares_memory(again, float_pixels)
    np.testing.assert_array_equal(again, normalized)


def test_apply_rgb_rebuilds_csbdeeps_upper_percentile():
    # offset + scale - 1e-20 rounds to the same float32 as the high percentile.
    offset, scale, expected = direct(np.array([[[3, 7, 250]]], np.uint8), 1, 99.8)
    np.testing.assert_array_equal(
        apply_rgb(np.array([[[3, 7, 250]]], np.uint8), offset, scale), expected
    )


def test_rgb_percentile_uses_linear_interpolation():
    pooled = PooledHistogram([compute_plane_histogram(np.array([0, 10], np.uint8))])
    assert rgb_percentile(pooled, 25, 75) == (2.5, 7.5 - 2.5 + EPSILON)
    with pytest.raises(ValueError, match="0 <= low < high <= 100"):
        rgb_percentile(pooled, 50, 50)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16])
def test_linear_percentile_equals_numpy_percentile(dtype):
    rng = np.random.default_rng(42)
    info = np.iinfo(dtype)
    for size in (1, 2, 3, 7, 100, 999, 1500):
        x = rng.integers(max(info.min, -3000), min(info.max, 3000), size, endpoint=True)
        x = x.astype(dtype)
        parts = [part for part in np.array_split(x, 3) if part.size]
        pooled = PooledHistogram([compute_plane_histogram(part) for part in parts])
        unit = WeightedHistogram([pooled], [1.0])
        for q in (0, 0.1, 1, 25, 33.3, 50, 66.7, 99, 99.8, 100, *rng.uniform(0, 100, 10)):
            assert pooled.linear_percentile(q) == np.percentile(x, q), (size, q)
            assert unit.linear_percentile(q) == pooled.linear_percentile(q)
    with pytest.raises(ValueError, match="between 0 and 100"):
        pooled.linear_percentile(101)
    with pytest.raises(ValueError, match="between 0 and 100"):
        unit.linear_percentile(-1)


@pytest.mark.parametrize("axis", [-1, 2])
@pytest.mark.parametrize(
    ("shape", "dtype"),
    [((6, 6, 4), np.uint16), ((6, 6, 2), np.uint8), ((6, 6, 3), np.float32)],
)
def test_invalid_rgb_pixels_are_refused_before_any_histogram_is_built(
    monkeypatch, shape, dtype, axis
):
    """Issue #52: the channel count and pixel type are checked before the histograms."""
    calls = []
    original = fitting_module.compute_plane_histogram
    monkeypatch.setattr(
        fitting_module,
        "compute_plane_histogram",
        lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs),
    )
    with pytest.raises(ValueError, match="exactly three 8- or 16-bit colour channels"):
        fit(np.zeros(shape, dtype), rgb(scope="patch"), channel_axis=axis)
    with pytest.raises(ValueError, match="exactly three 8- or 16-bit colour channels"):
        fit(np.zeros(shape[:2], dtype), rgb(scope="patch"))
    assert calls == []
    # A valid array still builds its three histograms, also for a non-contiguous view.
    view = np.zeros((3, 6, 12), np.uint8)[:, :, ::2].transpose(1, 2, 0)
    fit(view + 1, rgb(scope="patch"), channel_axis=axis)
    assert len(calls) == 3


def test_rgb_images_with_different_pixel_types_are_refused_before_pooling(monkeypatch):
    """Issue #51: uint8 and uint16 images are not pooled into one shared normalization."""
    rows = []
    for kind, path in (("uint8", "c/r/a8.tif"), ("uint16", "c/r/b16.tif")):
        images = simulate_rgb_design(seed=51, n_images=1, **DTYPES[kind])
        rows += make_rgb_records([(labels, path, t, px) for labels, _, t, px in images[:1]])
    monkeypatch.setattr(
        PooledHistogram, "__init__", lambda *a, **k: pytest.fail("histograms were pooled")
    )
    with pytest.raises(IncompatibleSummariesError, match="uint16: c/r/b16.tif; uint8: c/r/a8.tif"):
        fit(rows, rgb(scope="biological_repeat"), group="r")
    with pytest.raises(ValueError, match="one pixel type"):
        fit(rows, rgb(scope="biological_repeat", pooling="conditions"))


@pytest.mark.parametrize("kind", DTYPES)
def test_rgb_images_with_one_pixel_type_and_several_times_are_pooled(kind):
    images, records = cached_rgb_design(seed=51, n_times=2, **DTYPES[kind])
    parameters = fit(records[:4], rgb(scope="biological_repeat"))
    assert parameters.channels == RGB_SORTED


@pytest.mark.parametrize("subset", [["B"], ["R", "G"], ["G", "B"], ["R", "B"]])
def test_rgb_parameters_refuse_a_channel_subset(subset):
    """Issue #50: a subset could not be read back by from_columns."""
    p = Parameters("rgb percentile 1-99.8", "fov", "g", True, (1.0,) * 3, (4.0,) * 3, RGB_SORTED)
    with pytest.raises(ValueError, match="three colour channels together"):
        p.select(subset)


def test_rgb_parameters_select_all_channels_unchanged_and_fluorescence_subsets_work():
    p = Parameters("rgb percentile 1-99.8", "fov", "g", True, (1.0,) * 3, (4.0,) * 3, RGB_SORTED)
    assert p.select(["B", "G", "R"]) == p
    settings = rgb()
    assert Parameters.from_columns(p.select(["R", "G", "B"]).to_columns(), settings) == p
    pixels = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
    assert np.array_equal(
        p.select(RGB).apply(pixels, channel_axis=0), p.apply(pixels, channel_axis=0)
    )
    assert np.array_equal(
        p.apply(pixels, channel_axis=0, channels=RGB), p.apply(pixels, channel_axis=0)
    )
    with pytest.raises(ValueError, match="channels R, G and B of an RGB imaging unit"):
        p.apply(pixels, channel_axis=0, channels=["B", "G", "R"])
    fluorescence = Parameters(
        "percentile 1-99.8", "fov", "g", True, (1.0, 2.0, 3.0), (4.0,) * 3, ("A", "B", "C")
    )
    assert fluorescence.select(["C"]).channels == ("C",)


def test_rgb_rows_need_the_rgb_channel_ids_in_order():
    _, records = cached_rgb_design(seed=52)
    row = records[0]
    swapped = PlaneRecord(
        row.source_relative_path,
        row.condition,
        row.biological_repeat,
        row.technical_repeat,
        row.histograms,
        position_id="p",
        channels=("B", "G", "R"),
    )
    with pytest.raises(ValueError, match="R, G and B of an RGB imaging unit, in this order"):
        fit([swapped], rgb())
    with pytest.raises(ValueError, match="R, G and B of an RGB imaging unit, in this order"):
        fit(
            np.zeros((4, 4, 3), np.uint8),
            rgb(scope="patch"),
            channel_axis=-1,
            channels=("B", "G", "R"),
        )


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("layout", ["last", "first", "view"])
def test_apply_rgb_is_bitwise_the_csbdeep_arithmetic_and_never_shares_the_input(dtype, layout):
    """Issue #53: the in-place steps give the same bits as the direct float32 expression."""
    rng = np.random.default_rng(53)
    base = rng.integers(0, 250, (3, 20, 24)).astype(dtype)
    pixels = {
        "last": np.ascontiguousarray(np.moveaxis(base, 0, -1)),
        "first": base,
        "view": np.moveaxis(base, 0, -1),
    }[layout]
    axis = 0 if layout == "first" else -1
    shape = [1, 1, 1]
    shape[axis] = 3
    offset, scale = np.array([3.3, 3.3, 3.3]).reshape(shape), np.full(shape, 90.1)
    before = pixels.copy()
    out = apply_rgb(pixels, offset, scale)
    mi = offset.astype(np.float32)
    ma = (offset + scale - EPSILON).astype(np.float32)
    expected = (pixels.astype(np.float32) - mi) / (ma - mi + np.float32(EPSILON))
    assert out.dtype == np.float32
    assert out.tobytes() == expected.astype(np.float32).tobytes()
    assert not np.shares_memory(out, pixels)
    assert np.array_equal(pixels, before)
    zero = apply_rgb(np.full((4, 4, 3), 7, dtype), 7.0, EPSILON)  # no spread: zeros, not an error
    assert not zero.any()


def test_apply_rgb_allocates_one_array_beyond_its_input():
    """Issue #53: the peak is the float32 result, not a copy plus two temporaries."""
    import tracemalloc

    pixels = np.random.default_rng(53).integers(0, 4096, (512, 512, 3)).astype(np.uint16)
    tracemalloc.start()
    try:
        out = apply_rgb(pixels, 10.0, 1000.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1.5 * out.nbytes


WIDE_INTEGERS = [np.int32, np.uint32, np.int64, np.uint64]


@pytest.mark.parametrize("dtype", WIDE_INTEGERS)
def test_32_and_64_bit_rgb_is_refused_as_the_message_says(dtype):
    # Issue #23: the message asks for 8- or 16-bit channels, but any integer type was
    # accepted, and CSBDeep's float32 arithmetic cannot hold every value above 2**24.
    name = np.dtype(dtype).name
    with pytest.raises(ValueError) as error:
        check_rgb(3, [dtype])
    assert str(error.value) == RGB_MESSAGE.format(3, name)
    pixels = np.full((6, 6, 3), 2**24 + 1, dtype)
    pixels[0, 0] = 0
    with pytest.raises(ValueError) as error:
        fit(pixels, rgb(scope="patch"), channel_axis=-1)
    assert str(error.value) == RGB_MESSAGE.format(3, name)
    rows = make_rgb_records([(("c", "r", "single"), "c/r/a.tif", 0, pixels)])
    with pytest.raises(ValueError) as error:
        fit(rows, rgb())
    assert str(error.value) == RGB_MESSAGE.format(3, name)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int8, np.int16])
def test_8_and_16_bit_rgb_is_accepted(dtype):
    check_rgb(3, [dtype])
    check_rgb(3, [np.dtype(dtype).newbyteorder(">")])


def test_a_wide_type_among_8_bit_types_is_named():
    with pytest.raises(ValueError, match="3 channels of type int64 and uint8"):
        check_rgb(3, [np.uint8, np.int64])
