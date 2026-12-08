"""Exact ranks of weighted histograms: the order statistics of :class:`WeightedHistogram` (#128).

With ``pooling="conditions"`` each condition's pixels weigh ``reference / n_c`` (contract §4.3).
Those weights are fractions; added as float64 they are rounded, so a cumulative weight that is
exactly ``q / 100`` of the total can land just below or above it, and an inverse-CDF percentile
moves to the next value: a whole value on integer data. Here the weights are exact: every
weight is written as ``k_i * scale`` with ``k_i`` whole numbers whose greatest common divisor is
1 (for ``n_c`` pixel counts, ``k_c = L / n_c`` with ``L`` their least common multiple) and
``scale`` a fraction. Ranks are then integer sums: int64 when the total fits, Python integers
beyond, and the rank ``ceil(q · T / 100)`` is exact integer arithmetic with ``q`` the declared
decimal (ChatGPT bt B2). The mean and standard deviation keep their float64 weights (their
bits do not change).

With all weights equal every ``k_i`` is 1, so the cumulative counts, and so every rank, are those
of :class:`PooledHistogram` exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from numbers import Rational

import numpy as np

from .integrity import INT64_MAX
from .radix_selection import inverse_cdf_rank, percent_fraction


def is_exact_weight(weight: object) -> bool:
    """Return whether ``weight`` is a whole number or a fraction (not a float or a bool)."""
    return isinstance(weight, Rational) and not isinstance(weight, bool | np.bool_)


def check_weights(weights: Sequence[float | Rational], pixel_counts: Sequence[int]) -> None:
    """Refuse a weight that is not positive, or whose float64 is 0 or not finite.

    The mean and standard deviation weigh each part by the weight's float64, the order
    statistics by the exact weight (#128): a positive Fraction whose float64 is 0 would count
    in the percentiles but vanish from the mean, and one past float64's range has no mean at all
    (owner decision 40, L37). Both are refused rather than rescaled, and so are weights whose
    weighted pixel count passes float64's range (the moments would be NaN).
    """
    for weight in weights:
        value = _float_weight(weight)
        if not weight > 0 or not (math.isfinite(value) and value > 0):
            raise ValueError(
                "Weights must be positive and finite, and each weight's float64 must be "
                f"positive and finite too (the mean and spread use it); got {weight!r} among "
                f"{len(weights)} weights. Rescale the weights so that each lies within float64's "
                "range (above 0, at most about 1.8e308)."
            )
    # Python floats overflow to inf without a NumPy warning; every weighted count is at most
    # this sum, so a finite sum keeps the weights, tails and moments finite.
    if not math.isfinite(sum(n * float(w) for n, w in zip(pixel_counts, weights, strict=True))):
        raise ValueError(
            f"The weighted pixel count is past float64's range (weights {list(weights)}), so "
            "the mean and spread cannot be computed. Rescale the weights to smaller values."
        )


def _float_weight(weight: float | Rational) -> float:
    """Return ``weight`` as the float64 the mean and spread use; ``inf`` past its range."""
    try:
        return float(weight)
    except OverflowError:  # a Fraction or integer past float64's range (decision 40, L37)
        return math.inf


def whole_weights(weights: Sequence[Rational]) -> tuple[list[int], Fraction]:
    """Return ``(k, scale)``, ``weights[i] = k[i] * scale`` with ``k`` whole numbers of gcd 1.

    For weights ``reference / n_c`` the whole numbers are ``L / n_c``, ``L`` the lcm of the ``n_c``.
    """
    exact = [Fraction(int(w.numerator), int(w.denominator)) for w in weights]
    denominator = math.lcm(*(w.denominator for w in exact))
    whole = [int(w * denominator) for w in exact]
    divisor = math.gcd(*whole)
    return [k // divisor for k in whole], Fraction(divisor, denominator)


def whole_frequencies(
    values: Sequence[np.ndarray], counts: Sequence[np.ndarray], whole: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the sorted distinct values and the exact sum of ``counts * whole`` at each.

    The frequencies are int64 when their total fits, else an object array of Python integers.
    """
    merged, inverse = np.unique(np.concatenate(values), return_inverse=True)
    total = sum(int(c.sum()) * k for c, k in zip(counts, whole, strict=True))
    if total <= INT64_MAX:
        frequencies = np.zeros(merged.size, dtype=np.int64)
        scaled = np.concatenate(
            [c.astype(np.int64) * k for c, k in zip(counts, whole, strict=True)]
        )
    else:
        frequencies = np.zeros(merged.size, dtype=object)
        scaled = np.concatenate(
            [
                np.array([int(x) * k for x in c], dtype=object)
                for c, k in zip(counts, whole, strict=True)
            ]
        )
    np.add.at(frequencies, inverse.ravel(), scaled)
    return merged, frequencies


def rank_index(cumulative: np.ndarray, total: int, q: float) -> int:
    """Return the first entry whose integer cumulative weight reaches ``ceil(q · total / 100)``.

    The rank is :func:`~morphobricks_normalization.radix_selection.inverse_cdf_rank`, exact
    integer arithmetic with ``q`` the declared decimal, at every total (ChatGPT bt B2): the
    float64 ``q / 100 * total`` of earlier versions gave rank 8 for ``q = 7`` and a total of 100.
    It is :class:`PooledHistogram`'s rank, so unit weights give its numbers exactly.
    """
    return min(_search(cumulative, inverse_cdf_rank(q, total), side="left"), len(cumulative) - 1)


def linear_from_ranks(
    values: np.ndarray, cumulative: np.ndarray, total: int, scale: Fraction, q: float
) -> tuple[float, float, float]:
    """Return ``(below, above, gamma)`` of NumPy's linear rule with the exact weights.

    The positions are the cumulative weights ``cumulative * scale`` and the total weight
    ``W = total * scale`` takes the place of the pixel count (contract §3.3, N49). When ``W`` is
    a whole number float64 holds exactly, ``h = (W - 1) * (q / 100)`` is computed as NumPy and
    :class:`PooledHistogram` compute it, so unit weights give their numbers bit for bit; any
    other ``W`` takes the exact ``h``, with ``q`` the declared decimal (ChatGPT bt B2), and
    rounds ``gamma = h - floor(h)`` once.
    """
    weight = total * scale
    if weight.denominator == 1 and weight <= 2**53:
        h = (float(weight) - 1) * (q / 100)
        if h >= float(weight) - 1:
            return float(values[-1]), float(values[-1]), 0.0
        k = math.floor(h)
        gamma = h - k
    else:
        exact = (weight - 1) * percent_fraction(q) / 100
        if exact >= weight - 1:
            return float(values[-1]), float(values[-1]), 0.0
        k = math.floor(exact)
        gamma = float(exact - k)
    last = len(values) - 1
    # The value at position i is the first whose cumulative weight exceeds i: with whole
    # cumulative counts c, ``c * scale > i`` is ``c > floor(i / scale)``.
    below, above = (
        values[min(_search(cumulative, math.floor(i / scale), side="right"), last)]
        for i in (k, k + 1)
    )
    return float(below), float(above), gamma


def _search(cumulative: np.ndarray, key: int, side: str) -> int:
    """Return where the exact integer ``key`` goes in the running sums (``np.searchsorted``)."""
    return int(np.searchsorted(cumulative, key, side=side))
