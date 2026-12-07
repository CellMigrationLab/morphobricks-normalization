"""Parameters.unapply and Parameters.apply(clip=) (#119).

CellPatcher (``src/cellpatcher/patch_normalization.py`` at ``67909b2``) kept both itself:
``PatchNormalization.unapply`` (lines 124-145: ``array.astype(np.float64) * scale + offset``
per channel, cast to float32) and the clip after ``Parameters.apply`` (line 184:
``np.clip(out, np.float32(low), np.float32(high), out=out)``). The brick's methods must give
exactly those numbers, so CellPatcher can call them and drop its copies.
"""

from __future__ import annotations

import numpy as np
import pytest

from morphobricks_normalization import NormalizationParameters, Parameters

FLUO = Parameters(
    method="percentile 1-99.8",
    scope="fov",
    group="g",
    exact=True,
    offset=(-3.25, 100.0, 7.0),
    scale=(0.7, 4095.0, 1e-3),
    channels=("ACTIN", "DNA", "GFP"),
)
RGB = Parameters(
    method="rgb percentile 1-99.8",
    scope="fov",
    group="g",
    exact=True,
    offset=(12.0,) * 3,
    scale=(200.5,) * 3,
    channels=("B", "G", "R"),
)
ORDER = ("DNA", "GFP", "ACTIN")  # a patch's own C order, not the parameters' sorted order


def pixels(dtype=np.uint16, shape=(3, 17, 19), seed=0):
    rng = np.random.default_rng(seed)
    if np.dtype(dtype).kind == "f":
        return (rng.normal(500.0, 300.0, size=shape)).astype(dtype)
    return rng.integers(0, np.iinfo(dtype).max, size=shape, dtype=dtype)


def cellpatcher_unapply(parameters, array, channel_axis, order):
    """patch_normalization.py:124-145 (CellPatcher 67909b2), with the channel order given."""
    if channel_axis is None:
        position = parameters.channels.index(order[0])
        scale, offset = parameters.scale[position], parameters.offset[position]
        return (array.astype(np.float64) * scale + offset).astype(np.float32)
    out = np.empty(array.shape, dtype=np.float32)
    for channel, channel_id in enumerate(order):
        position = parameters.channels.index(channel_id)
        index = (slice(None),) * channel_axis + (channel,)
        scale, offset = parameters.scale[position], parameters.offset[position]
        out[index] = array[index].astype(np.float64) * scale + offset
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint16])
@pytest.mark.parametrize("axis", [0, 2, -1])
def test_unapply_equals_cellpatchers_formula_bit_for_bit(dtype, axis):
    values = np.moveaxis(pixels(np.float64), 0, axis).astype(dtype) / 1000
    before = values.copy()
    found = FLUO.unapply(values, channel_axis=axis, channels=ORDER)
    expected = cellpatcher_unapply(FLUO, values, axis % values.ndim, ORDER)
    assert found.dtype == np.float32 and found.shape == values.shape
    np.testing.assert_array_equal(found.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(values, before)  # the input is never modified
    assert not np.shares_memory(found, values)


def test_unapply_of_one_channel_and_of_rgb_parameters():
    plane = pixels(np.float32, shape=(9, 11)) / 1000
    found = FLUO.unapply(plane, channels=["GFP"])
    expected = cellpatcher_unapply(FLUO, plane, None, ["GFP"])
    np.testing.assert_array_equal(found.view(np.uint32), expected.view(np.uint32))
    single = FLUO.select(["DNA"])
    np.testing.assert_array_equal(
        single.unapply(plane), cellpatcher_unapply(single, plane, None, ["DNA"])
    )
    rgb = pixels(np.float32, shape=(5, 7, 3)) / 1000
    found = RGB.unapply(rgb, channel_axis=-1)  # R, G, B by default, as for apply
    expected = cellpatcher_unapply(RGB, rgb, 2, ("R", "G", "B"))
    np.testing.assert_array_equal(found.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
def test_apply_then_unapply_returns_the_pixels_within_float32_rounding(dtype):
    raw = pixels(dtype)
    normalized = FLUO.apply(raw, channel_axis=0, channels=ORDER)
    back = FLUO.unapply(normalized, channel_axis=0, channels=ORDER)
    order = [FLUO.channels.index(c) for c in ORDER]
    offset = np.asarray([FLUO.offset[k] for k in order]).reshape(3, 1, 1)
    x = raw.astype(np.float64)
    # Two float32 roundings (the normalized value, then the pixel), each within 2**-24.
    bound = (np.abs(x - offset) + np.abs(x)) * 2.0**-23 + 1e-30
    assert np.all(np.abs(back - x) <= bound)
    again = FLUO.apply(back, channel_axis=0, channels=ORDER)
    assert np.all(np.abs(again - normalized) <= (np.abs(normalized) + 1) * 2.0**-20)


def test_rgb_apply_then_unapply_within_float32_rounding():
    raw = pixels(np.uint8, shape=(13, 15, 3))
    back = RGB.unapply(RGB.apply(raw, channel_axis=-1), channel_axis=-1)
    x = raw.astype(np.float64)
    bound = (np.abs(x) + RGB.offset[0] + RGB.scale[0]) * 4 * 2.0**-24
    assert np.all(np.abs(back - x) <= bound)


def test_unapply_keeps_non_finite_values_and_refuses_like_apply():
    values = np.array([[np.nan, np.inf, -np.inf, 0.5]])
    back = FLUO.unapply(values, channel_axis=0, channels=["DNA"])
    assert np.isnan(back[0, 0]) and back[0, 1] == np.inf and back[0, 2] == -np.inf
    with pytest.raises(ValueError, match="give channels"):
        FLUO.unapply(values, channel_axis=0)
    with pytest.raises(ValueError, match="not PHASE"):
        FLUO.unapply(values, channel_axis=0, channels=["PHASE"])
    with pytest.raises(ValueError, match="1 channel"):
        FLUO.unapply(values, channel_axis=0, channels=["DNA", "GFP"])


def cellpatcher_clip(normalized, clip):
    """patch_normalization.py:184 (CellPatcher 67909b2)."""
    out = normalized.copy()
    with np.errstate(over="ignore"):
        np.clip(out, np.float32(clip[0]), np.float32(clip[1]), out=out)
    return out


@pytest.mark.parametrize("clip", [(0, 1), (-0.1, 1.1), (0.2, 0.3), (-1e300, 1e300)])
@pytest.mark.parametrize("parameters", [FLUO, RGB], ids=["fluorescence", "rgb"])
def test_clip_equals_cellpatchers_clip_after_apply(parameters, clip):
    raw = pixels(np.uint16) if parameters is FLUO else pixels(np.uint8, shape=(3, 8, 9))
    options = {"channel_axis": 0, "channels": ORDER if parameters is FLUO else None}
    plain = parameters.apply(raw, **options)
    clipped = parameters.apply(raw, clip=clip, **options)
    assert clipped.dtype == np.float32
    expected = cellpatcher_clip(plain, clip)
    np.testing.assert_array_equal(clipped.view(np.uint32), expected.view(np.uint32))


def test_no_clip_is_todays_result_bit_for_bit():
    raw = pixels(np.float64)
    raw[0, 0, :3] = (np.nan, np.inf, -np.inf)
    plain = FLUO.apply(raw, channel_axis=0, channels=ORDER)
    none = FLUO.apply(raw, channel_axis=0, channels=ORDER, clip=None)
    np.testing.assert_array_equal(plain.view(np.uint32), none.view(np.uint32))
    # The formula of contract §3.2, computed directly.
    order = [FLUO.channels.index(c) for c in ORDER]
    offset = np.asarray([FLUO.offset[k] for k in order]).reshape(3, 1, 1)
    scale = np.asarray([FLUO.scale[k] for k in order]).reshape(3, 1, 1)
    direct = ((raw - offset) / scale).astype(np.float32)
    np.testing.assert_array_equal(plain.view(np.uint32), direct.view(np.uint32))


def test_one_clip_rule_with_the_single_method_parameters():
    # NormalizationParameters clips in float64 before the cast; equal values, as the cast to
    # float32 keeps the order of values (the two routes give the same bits).
    raw = pixels(np.float64, shape=(40, 50))
    legacy = NormalizationParameters("min-max", 450.0, 120.0)
    channel = Parameters("min-max", "fov", None, True, (450.0,), (120.0,), ("DNA",))
    for clip in [(0, 1), (-0.3, 0.7), (0.1, 0.10000001)]:
        a = legacy.apply(raw, clip=clip)
        b = channel.apply(raw, clip=clip)
        np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


def test_clip_keeps_nan_limits_infinities_and_never_modifies_the_input():
    raw = np.array([np.nan, np.inf, -np.inf, 1e9, -1e9, 450.0])
    before = raw.copy()
    channel = Parameters("min-max", "fov", None, True, (450.0,), (120.0,), ("DNA",))
    result = channel.apply(raw, clip=(0, 1))
    assert np.isnan(result[0])
    assert result[1:].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0]
    np.testing.assert_array_equal(raw, before)


@pytest.mark.parametrize(
    ("clip", "message"),
    [
        ((1, 0), "low < high"),
        ((0.5, 0.5), "low < high"),
        ((0, np.inf), "finite"),
        ((np.nan, 1), "finite"),
        ("01", "two numbers"),
        ((0,), "two numbers"),
        (None, None),
    ],
)
def test_clip_limits_are_refused_as_by_the_single_method_parameters(clip, message):
    channel = Parameters("min-max", "fov", None, True, (0.0,), (1.0,), ("DNA",))
    if message is None:
        channel.apply(np.zeros(3), clip=clip)
        return
    with pytest.raises(ValueError, match=message) as raised:
        channel.apply(np.zeros(3), clip=clip)
    with pytest.raises(ValueError) as legacy:
        NormalizationParameters("min-max", 0.0, 1.0).apply(np.zeros(3), clip=clip)
    assert str(raised.value) == str(legacy.value)
