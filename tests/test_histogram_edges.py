"""Edge numbers of the histograms and the range check (#129)."""

from fractions import Fraction

import numpy as np
import pytest

from morphobricks_normalization import (
    HistogramSettings,
    compute_plane_histogram,
    histogram_with_range_check,
)
from morphobricks_normalization import histogram as histogram_module
from morphobricks_normalization.bin_reachability import float_bin_indices

U = 5e-324


@pytest.mark.parametrize("histogram_range", ["minmax", "robust"])
def test_negative_zero_is_not_outside_a_zero_limit(histogram_range):
    # 5,000 x -0.0 and 4,990 x +0.0: the robust low limit is 0.0, and only the largest value
    # lies outside (60, 99.99); the radix keys put -0.0 below +0.0 (5,001 before).
    pixels = np.concatenate([np.full(5000, -0.0), np.full(4990, 0.0), np.linspace(1, 2, 10)])
    settings = HistogramSettings(histogram_range=histogram_range, robust_quantiles=(60.0, 99.99))
    histogram, check = histogram_with_range_check(
        lambda: (pixels,), pixels.dtype, settings=settings
    )
    low, high = check.robust_limits
    by_value = int((pixels < low).sum() + (pixels > high).sum())
    assert check.outside_robust_count == by_value == 1
    if histogram_range == "robust":
        assert histogram.underflow.count + histogram.overflow.count == 1


def test_a_negative_zero_high_limit_does_not_count_positive_zeros_above_it():
    pixels = np.concatenate([np.linspace(-2, -1, 10), np.full(4990, -0.0), np.full(5000, 0.0)])
    settings = HistogramSettings(robust_quantiles=(0.01, 40.0))
    _, check = histogram_with_range_check(lambda: (pixels,), pixels.dtype, settings=settings)
    low, high = check.robust_limits
    assert high == 0
    # By value no pixel lies outside; the keys put the 5,000 +0.0 above -0.0 (5,000 before).
    assert check.outside_robust_count == int((pixels < low).sum() + (pixels > high).sum()) == 0


def test_the_float_bound_at_subnormal_limits_holds_every_pixel():
    # Issue #129: with 2 bins over [-6U, -4U] a pixel is U from its representative; the halved
    # arithmetic gave a bound of 0.
    pixels = np.array([-3e-323, -2.5e-323, -2e-323] * 10)
    histogram = compute_plane_histogram(pixels, 2)
    assert histogram.max_representative_error == U
    wrong = []
    for a in range(-6, 6):
        for b in range(a + 1, 12):
            values = np.arange(a, b + 1) * U
            for n in range(2, 9):
                histogram = compute_plane_histogram(values, n)
                index = float_bin_indices(values, histogram.binning_min, histogram.binning_max, n)
                distance = np.abs(histogram.representatives[index] - values).max()
                if distance > histogram.max_representative_error:
                    wrong.append((a, b, n))
    assert wrong == []


def test_the_float_bound_of_ordinary_ranges_is_unchanged():
    rng = np.random.default_rng(2)
    pixels = rng.normal(size=1000)
    histogram = compute_plane_histogram(pixels, 100)
    lo, hi = histogram.binning_min, histogram.binning_max
    assert histogram.max_representative_error == (hi * 0.5 - lo * 0.5) / 100


def test_integer_tail_bound_is_exact_below_2_51():
    # Issue #129: the float64 subtraction of a tail's mean near 2**50 could be up to half a
    # step below the exact distance.
    rng = np.random.default_rng(5)
    settings = HistogramSettings(histogram_range="robust", robust_quantiles=(10.0, 90.0))
    low = 0
    for _ in range(300):
        pixels = np.concatenate(
            [
                rng.integers(0, 10**6, size=80),
                rng.integers(-(2**50), -(2**49), size=int(rng.integers(2, 12))),
                rng.integers(2**49, 2**50, size=int(rng.integers(2, 12))),
            ]
        ).astype(np.int64)
        histogram = compute_plane_histogram(pixels, 7, settings=settings)
        worst = Fraction(0)
        for tail, first, last in (
            (histogram.underflow, histogram.pixel_min, histogram.binning_min),
            (histogram.overflow, histogram.binning_max, histogram.pixel_max),
        ):
            if tail.count:
                mean = Fraction(tail.mean)
                worst = max(worst, abs(mean - first), abs(mean - last))
        low += Fraction(histogram.max_representative_error) < worst
    assert low == 0


def test_an_integer_value_above_hi_is_in_the_last_bin():
    # The docstring now says what the code does: like float planes, the last bin n - 1, also
    # when the W <= n values of the range are one per bin (#129).
    dtype = np.dtype(np.uint32)
    assert histogram_module._bin_index(10**6, dtype, 65536, 100, 102) == 65535
    assert histogram_module._bin_index(0, dtype, 65536, 100, 102) == 0
    assert histogram_module._bin_index(101, dtype, 65536, 100, 102) == 1


def test_block_and_whole_planes_agree_on_zero_limits():
    pixels = np.concatenate([np.full(500, -0.0), np.full(499, 0.0), [5.0]])
    settings = HistogramSettings(robust_quantiles=(60.0, 99.99))
    whole = histogram_with_range_check(lambda: (pixels,), pixels.dtype, settings=settings)
    blocks = histogram_with_range_check(
        lambda: (pixels[:300], pixels[300:]), pixels.dtype, settings=settings
    )
    # The extrema's zero sign follows NumPy's min of each block (#105); the check does not.
    assert whole[1] == blocks[1]
    low, high = whole[1].robust_limits
    assert whole[1].outside_robust_count == int((pixels < low).sum() + (pixels > high).sum())
