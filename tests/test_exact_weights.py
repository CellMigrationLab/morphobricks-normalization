"""Exact weights for the order statistics of pooling="conditions" (#128, contract §4.3)."""

import math
from fractions import Fraction

import numpy as np
import pytest

from morphobricks_normalization import (
    NormalizationSettings,
    PlaneHistogram,
    PlaneRecord,
    PooledHistogram,
    WeightedHistogram,
    compute_plane_histogram,
    fit,
)
from morphobricks_normalization.weighted_ranks import whole_weights


def record(condition, pixels):
    return PlaneRecord(
        f"{condition}/rep1/img.tif",
        condition,
        "rep1",
        "single",
        [compute_plane_histogram(np.asarray(pixels))],
        position_id="p",
        channels=("DNA",),
    )


def exact_values(parts_pixels):
    """Each value's exact weight: a pixel of condition c weighs reference / n_c (Fraction)."""
    reference = max(p.size for p in parts_pixels)
    weights = {}
    for pixels in parts_pixels:
        for value in pixels.tolist():
            weights[value] = weights.get(value, 0) + Fraction(reference, pixels.size)
    return sorted(weights), weights


def exact_percentile(keys, weights, q):
    # q is the declared decimal (ChatGPT bt B2): Fraction(repr(q)), not binary64's q / 100.
    target = Fraction(repr(float(q))) / 100 * sum(weights.values())
    cumulative = 0
    for key in keys:
        cumulative += weights[key]
        if cumulative >= target:
            return key
    return keys[-1]


def exact_linear(keys, weights, q):
    total = sum(weights.values())

    def at(i):
        cumulative = 0
        for key in keys:
            cumulative += weights[key]
            if cumulative > i:
                return key
        return keys[-1]

    h = (total - 1) * Fraction(q / 100)
    if h >= total - 1:
        return float(keys[-1])
    k = math.floor(h)
    return float(at(k) + (at(k + 1) - at(k)) * (h - k))


def test_a_cumulative_weight_exactly_at_the_median_is_not_rounded_past_it():
    # Issue #128: A weighs 10/6 per pixel, B 1; the values <= 1 hold exactly half the weight.
    a = np.array([0, 1, 4, 3, 0, 5], np.uint8)
    b = np.array([4, 3, 2, 0, 3, 3, 0, 1, 1, 0], np.uint8)
    settings = NormalizationSettings(
        method="robust_zscore", scope="biological_repeat", pooling="conditions"
    )
    parameters = fit([record("A", a), record("B", b)], settings, group="rep1")
    expanded = np.concatenate([np.repeat(a, 5), np.repeat(b, 3)])
    assert parameters.offset[0] == np.percentile(expanded, 50, method="inverted_cdf") == 1.0


def test_exact_weights_match_rational_arithmetic():
    rng = np.random.default_rng(3)
    wrong = 0
    for _ in range(600):
        pixels = [
            rng.integers(0, 6, size=rng.integers(1, 30)).astype(np.uint8)
            for _ in range(rng.integers(2, 4))
        ]
        parts = [PooledHistogram([compute_plane_histogram(p)]) for p in pixels]
        reference = max(p.pixel_count for p in parts)
        weighted = WeightedHistogram(parts, [Fraction(reference, p.pixel_count) for p in parts])
        keys, weights = exact_values(pixels)
        for q in (1, 5, 25, 50, 75, 95, 99.8):
            wrong += weighted.percentile(q) != exact_percentile(keys, weights, q)
            wrong += abs(weighted.linear_percentile(q) - exact_linear(keys, weights, q)) > 1e-12
    assert wrong == 0


def test_exact_weights_beyond_int64_use_python_integers():
    # Seven prime pixel counts: their lcm is about 8e20, so the whole weights add past 2**63.
    rng = np.random.default_rng(7)
    pixels = [
        rng.integers(0, 50, size=n).astype(np.uint8) for n in (997, 991, 983, 977, 971, 967, 953)
    ]
    parts = [PooledHistogram([compute_plane_histogram(p)]) for p in pixels]
    reference = max(p.pixel_count for p in parts)
    weights = [Fraction(reference, p.pixel_count) for p in parts]
    whole, _ = whole_weights(weights)
    assert sum(k * p.pixel_count for k, p in zip(whole, parts, strict=True)) > 2**63
    weighted = WeightedHistogram(parts, weights)
    keys, exact = exact_values(pixels)
    for q in (0, 1, 33.3, 50, 99.8, 100):
        assert weighted.percentile(q) == exact_percentile(keys, exact, q)
        assert weighted.linear_percentile(q) == pytest.approx(exact_linear(keys, exact, q))
    deviations = {}
    for key in keys:
        distance = abs(key - weighted.median)
        deviations[distance] = deviations.get(distance, 0) + exact[key]
    assert weighted.mad == exact_percentile(sorted(deviations), deviations, 50)


@pytest.mark.parametrize("weight", [1, Fraction(3), Fraction(2, 7)])
def test_equal_exact_weights_give_the_pooled_histogram_exactly(weight):
    rng = np.random.default_rng(11)
    planes = [
        compute_plane_histogram(rng.integers(0, 300, 137).astype(np.uint16)) for _ in range(4)
    ]
    planes.append(compute_plane_histogram(rng.normal(size=(40, 40))))
    pooled = PooledHistogram(planes)
    weighted = WeightedHistogram(
        [PooledHistogram(planes[:2]), PooledHistogram(planes[2:])], [weight, weight]
    )
    qs = (0, 0.1, 1, 7, 37.5, 50, 99.8, 100)
    assert [weighted.percentile(q) for q in qs] == [pooled.percentile(q) for q in qs]
    assert (weighted.median, weighted.mad) == (pooled.median, pooled.mad)
    if weight == 1:
        assert [weighted.linear_percentile(q) for q in qs] == [
            pooled.linear_percentile(q) for q in qs
        ]


def test_mean_and_std_keep_their_float_weights():
    rng = np.random.default_rng(5)
    parts = [
        PooledHistogram([compute_plane_histogram(rng.normal(size=n))]) for n in (300, 700, 1100)
    ]
    exact = WeightedHistogram(parts, [Fraction(1100, p.pixel_count) for p in parts])
    floats = WeightedHistogram(parts, [1100 / p.pixel_count for p in parts])
    assert (exact.mean, exact.std) == (floats.mean, floats.std)
    assert exact.weights.tolist() == floats.weights.tolist()


def test_a_total_past_2_53_keeps_an_exact_tie_at_the_median():
    # Review of #136: two prime pixel counts give whole weights k = lcm / n whose total, about
    # 2e18, float64 rounds; the rank then moved past the exact half and the median was 20.
    n_a, n_b = 1_000_000_007, 999_999_937
    parts = [
        PooledHistogram(
            [PlaneHistogram(np.dtype(np.uint8), 1, v, v, np.array([n], np.int64), n, n, v, v)]
        )
        for v, n in ((10, n_a), (20, n_b))
    ]
    weights = [Fraction(n_a, n_a), Fraction(n_a, n_b)]
    whole, _ = whole_weights(weights)
    assert 2**53 < whole[0] * n_a + whole[1] * n_b < 2**63
    weighted = WeightedHistogram(parts, weights)
    assert weighted.percentile(50) == weighted.median == 10.0


def _counted(value, count):
    """A pooled histogram of ``count`` pixels at one uint8 ``value``, without the pixels."""
    histogram = PlaneHistogram(
        np.dtype(np.uint8), 1, value, value, np.array([count], np.int64), count, count, value, value
    )
    return PooledHistogram([histogram])


@pytest.mark.parametrize(
    "n_a, n_b",
    [
        (2**25 - 1, 2**25 + 1),  # total 2 * (2**50 - 1): below 2**53, float64 holds it exactly
        (2**26 - 1, 2**26 + 1),  # total 2 * (2**52 - 1): just below 2**53
        (2**27 - 1, 2**27 + 1),  # the bp review's case: total 2**55 - 2, float64 rounds it to 2**55
        (2**31 - 1, 2**31 + 1),  # total 2 * (2**62 - 1): the last int64 octave
    ],
)
def test_two_equal_condition_masses_tie_exactly_at_the_median(n_a, n_b):
    # L37 (bp B1): coprime pixel counts give whole weights k = L / n, so each condition weighs L
    # and the total is 2L. The median's rank is L exactly: the first value. One more unit of q
    # (the next float64 above 50) asks for a rank past L: the second value.
    weights = [Fraction(n_b, n_a), Fraction(n_b, n_b)]
    weighted = WeightedHistogram([_counted(0, n_a), _counted(1, n_b)], weights)
    whole, _ = whole_weights(weights)
    total = whole[0] * n_a + whole[1] * n_b
    assert total == 2 * n_a * n_b
    assert weighted.percentile(50) == weighted.median == 0.0
    above = float(np.nextafter(50.0, 100.0))
    assert math.ceil(Fraction(above / 100) * total) > total // 2
    assert weighted.percentile(above) == 1.0  # the exact rank at every total (ChatGPT bt B2)
    assert weighted.percentile(float(np.nextafter(50.0, 0.0))) == 0.0


@pytest.mark.parametrize(
    "weight",
    [
        # positive, but its float64 is 0: it would vanish from the mean
        pytest.param(Fraction(1, 10**400), id="fraction-float-zero"),
        # past float64's range: float() overflows
        pytest.param(Fraction(10**400), id="fraction-overflow"),
        pytest.param(10**400, id="int-overflow"),
        pytest.param(Fraction(-1, 3), id="negative"),
        pytest.param(0, id="zero"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="inf"),
    ],
)
def test_a_weight_whose_float_is_zero_or_not_finite_is_refused(weight):
    # Owner decision 40 (L37): the mean and spread use each weight's float64, so a weight whose
    # float64 is 0 or not finite is refused with a message, never a bare OverflowError.
    with pytest.raises(ValueError, match="Weights must be positive and finite"):
        WeightedHistogram([_counted(0, 4), _counted(1, 4)], [weight, 1])


@pytest.mark.parametrize("weight", [Fraction(10**300), 1e300])
def test_weights_whose_weighted_count_passes_float64_are_refused(weight):
    # Each weight is finite, but 10**10 pixels times 1e300 is not: the mean and spread would be
    # NaN. Refused (decision 40, L37) rather than returned as NaN.
    with pytest.raises(ValueError, match="weighted pixel count is past float64's range"):
        WeightedHistogram([_counted(0, 10**10), _counted(1, 4)], [weight, 1])


def test_the_smallest_and_largest_float_weights_are_still_accepted():
    # The refusal is at float64's limits, not before them: a subnormal float weight and a large
    # one that keeps the weighted count finite are kept (their statistics are well defined).
    tiny = WeightedHistogram([_counted(0, 4), _counted(1, 4)], [Fraction(5e-324), 1])
    assert tiny.median == 1.0
    assert tiny.mean == 1.0
    large = WeightedHistogram([_counted(0, 4), _counted(1, 4)], [Fraction(1e300), 1])
    assert large.median == 0.0


# ChatGPT bt B2: the rank is ceil(q · T / 100) in exact integer arithmetic, q the declared decimal.


def test_a_decimal_tie_of_unequal_condition_weights_keeps_its_rank():
    # Pixel counts 25 and 50 give whole weights 2 and 1, total T = 100. Seven pixels of the second
    # condition at the lowest value make its cumulative weight exactly 7 = 7 % of T. binary64's
    # (7 / 100) * 100 is 7.000000000000001, so the rank was 8 and the 7th percentile skipped it.
    first = np.full(25, 5, np.uint8)
    second = np.concatenate([np.zeros(7, np.uint8), np.full(43, 9, np.uint8)])
    parts = [PooledHistogram([compute_plane_histogram(x)]) for x in (first, second)]
    weights = [Fraction(50, 25), Fraction(50, 50)]
    assert whole_weights(weights)[0] == [2, 1]
    weighted = WeightedHistogram(parts, weights)
    assert weighted.percentile(7) == 0.0
    assert weighted.percentile(float(np.nextafter(7.0, 100.0))) == 5.0
    keys, exact = exact_values([first, second])
    assert exact_percentile(keys, exact, 7) == 0


@pytest.mark.parametrize(
    "q, total, rank",
    [(7, 100, 7), (99.9, 1000, 999), (0, 10, 1), (100, 10, 10), (0.1, 10, 1), (50, 1, 1)],
)
def test_inverse_cdf_rank_is_the_exact_decimal_rank(q, total, rank):
    from morphobricks_normalization.radix_selection import inverse_cdf_rank

    assert inverse_cdf_rank(q, total) == rank


@pytest.mark.parametrize("side", [-1, 1])
def test_decimal_ties_on_both_sides_of_2_53_take_the_exact_rank(side):
    from morphobricks_normalization.weighted_ranks import rank_index

    total = 2**53 - 2**53 % 1000 + (1000 if side > 0 else 0)  # multiples of 1000 around 2**53
    for q in (7, 99.9, 0.1, 50):
        exact = Fraction(repr(float(q))) * total / 100
        assert exact.denominator == 1
        cumulative = np.array([int(exact) - 1, int(exact), total], dtype=object)
        assert rank_index(cumulative, total, q) == 1  # the entry that reaches the tie exactly
    assert rank_index(np.array([1, total], dtype=object), total, 0) == 0
    assert rank_index(np.array([total - 1, total], dtype=object), total, 100) == 1


def test_equal_weights_and_pixels_pooling_agree_at_a_decimal_tie():
    # PooledHistogram takes the same exact rank, so equal weights still give its numbers; NumPy's
    # inverted_cdf takes binary64's rank 8 here (a documented departure, owner sign-off).
    pixels = np.arange(1, 101, dtype=np.uint8)
    pooled = PooledHistogram([compute_plane_histogram(pixels)])
    halves = [PooledHistogram([compute_plane_histogram(x)]) for x in (pixels[::2], pixels[1::2])]
    assert pooled.percentile(7) == 7.0
    assert np.percentile(pixels, 7, method="inverted_cdf") == 8
    assert WeightedHistogram(halves, [Fraction(1), Fraction(1)]).percentile(7) == 7.0
    assert WeightedHistogram(halves, [1.0, 1.0]).percentile(7) == 7.0  # float weights too
    assert pooled.percentile(99.9) == 100.0  # 99.9 % of 100 is 99.9: rank 100
