"""Edge numbers of the histograms and the range check (#129), and true float bounds (L38)."""

import math
from fractions import Fraction

import numpy as np
import pytest

from morphobricks_normalization import (
    HistogramSettings,
    compute_plane_histogram,
    histogram_with_range_check,
)
from morphobricks_normalization import histogram as histogram_module
from morphobricks_normalization.bin_centres import float_bin_centres
from morphobricks_normalization.bin_reachability import (
    _first_keys,
    _from_ordered_key,
    _ordered_key,
    float_bin_bound,
    float_bin_indices,
)
from morphobricks_normalization.integer_representatives import exact_distance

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


def _true_bound(lo, hi, n):
    """The exact largest distance from a float64 in a reachable bin to its centre, rounded up.

    Written directly: every bin's first float64 by a plain bisection over the whole range,
    distances with fractions.
    """
    keys = [_bisect_first_key(lo, hi, n, b) for b in range(n)]
    lasts = [k - 1 for k in keys[1:]] + [int(_ordered_key(hi))]
    centres = float_bin_centres(lo, hi, n)
    worst = Fraction(0)
    for b in range(n):
        first = float(_from_ordered_key(np.array([keys[b]]))[0])
        if float_bin_indices(first, lo, hi, n) != b:
            continue  # no float64 falls in this bin
        last = float(_from_ordered_key(np.array([lasts[b]]))[0])
        for edge in (first, last):
            worst = max(worst, abs(Fraction(float(centres[b])) - Fraction(edge)))
    nearest = float(worst)
    return nearest if Fraction(nearest) >= worst else math.nextafter(nearest, math.inf)


def _bisect_first_key(lo, hi, n, b):
    left, right = int(_ordered_key(lo)), int(_ordered_key(hi))
    while left < right:
        middle = (left + right) // 2
        if float_bin_indices(_from_ordered_key(np.array([middle]))[0], lo, hi, n) >= b:
            right = middle
        else:
            left = middle + 1
    return left


def test_the_bp_review_case_is_a_true_bound():
    # L38 (bp B2): over [1, 2] with 3 bins the first centre rounds to 1.1666666666666667, which
    # is farther from 1 than the half-width 1/6 that v0.10.0 returned.
    lo, hi, n = 1.0, 2.0, 3
    centre = float(float_bin_centres(lo, hi, n)[0])
    assert Fraction(centre) - 1 > Fraction(1, 6) > Fraction((hi * 0.5 - lo * 0.5) / n)
    histogram = compute_plane_histogram(np.array([1.0, 1.5, 2.0]), n)
    bound = histogram.max_representative_error
    assert Fraction(bound) >= Fraction(centre) - 1
    assert bound == float_bin_bound(lo, hi, n) == _true_bound(lo, hi, n) == 0.16666666666666674


def _ranges():
    rng = np.random.default_rng(38)
    found = [(1.0, 2.0, 3), (-1e6, 3e6, 7), (0.1, 0.7, 5), (-1.7e308, 1.7e308, 3)]
    found += [(1e308, 1.7976931348623157e308, 6), (-2.2e-308, 2.2e-308, 5), (-3e-323, 5e-323, 4)]
    while len(found) < 60:
        magnitude = 10.0 ** int(rng.integers(-300, 300))
        lo = float(rng.normal()) * magnitude
        hi = lo + abs(float(rng.normal())) * max(abs(lo), magnitude) * 10.0 ** int(
            rng.integers(-14, 2)
        )
        if lo < hi < np.inf:
            found.append((lo, hi, int(rng.integers(2, 40))))
    return found


@pytest.mark.parametrize(("lo", "hi", "n"), _ranges())
def test_the_float_bound_is_the_exact_largest_distance_rounded_up(lo, hi, n):
    # Owner decision 38: ordinary, mixed-sign, near-maximum and subnormal ranges alike, the
    # bound is the smallest float64 at least as large as every float64's distance to its bin's
    # centre: a true bound, and no larger than it needs to be.
    assert float_bin_bound(lo, hi, n) == _true_bound(lo, hi, n)


def test_first_keys_from_the_guess_equal_a_plain_bisection():
    # The bracket around the ideal bin start only speeds the search up: on ranges crossing 0
    # (where float64 values are dense) and ordinary ones the keys are the plain bisection's.
    for lo, hi, n in [(-3.2, 17.9, 50), (-1e-300, 1.0, 9), (1.0, 2.0, 3), (-5e-324, 1e-323, 6)]:
        assert _first_keys(lo, hi, n).tolist() == [
            _bisect_first_key(lo, hi, n, b) for b in range(n)
        ]


def test_float_tail_bound_is_exact():
    # L38: the float64 subtraction of a tail's mean, ``mean - pixel_min``, rounded below the
    # exact distance on these planes (932 of 2,000 tails up to v0.10.0); now exact, rounded up.
    rng = np.random.default_rng(3)
    settings = HistogramSettings(histogram_range="robust", robust_quantiles=(10.0, 90.0))
    low = tails = 0
    for _ in range(300):
        pixels = np.concatenate(
            [rng.normal(size=50) * 10.0 ** int(rng.integers(-3, 3)), rng.normal(size=5) * 1e3]
        )
        histogram = compute_plane_histogram(pixels, 7, settings=settings)
        worst = Fraction(0)
        for tail, first, last in (
            (histogram.underflow, histogram.pixel_min, histogram.binning_min),
            (histogram.overflow, histogram.binning_max, histogram.pixel_max),
        ):
            if tail.count:
                tails += 1
                mean = Fraction(tail.mean)
                worst = max(worst, abs(mean - Fraction(first)), abs(mean - Fraction(last)))
        low += Fraction(histogram.max_representative_error) < worst
    assert tails > 100 and low == 0


def test_exact_distance_reads_float_ends_exactly():
    # 1 + 1e-17 rounds to 1 in float64; the exact distance is above 1, so the bound is the next
    # float64. ``int()`` would have truncated a float end; a distance past float64 is inf.
    assert exact_distance(1.0, -1e-17, 0.5) == math.nextafter(1.0, math.inf)
    assert exact_distance(0.0, 0.25, -0.5) == 0.5
    assert exact_distance(1.7e308, -1.7e308, 0.0) == math.inf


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
