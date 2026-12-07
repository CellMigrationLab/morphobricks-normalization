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
    target = Fraction(q / 100) * sum(weights.values())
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
