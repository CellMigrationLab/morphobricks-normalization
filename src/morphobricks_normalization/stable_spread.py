"""Medians and means that do not overflow, for the intensity checks (ChatGPT bt B1, bz B1).

The outlier detector (:mod:`.checks`) measures distances in robust deviations: the MAD around the
median, the sample SD where the MAD is 0. Computed directly in float64 these can round a tiny
non-zero spread to 0 (squares that underflow) or a finite median or spread to inf (sums past
float64). Here the median is computed on values scaled by a power of two, which is exact, so
wherever the direct computation does not overflow the result is its bits exactly. The sample SD,
whose home is :mod:`.checks` (the gates' register), is scaled there the same way. A non-zero
spread below float64's normal range is never "all equal" (ChatGPT bz B1): :func:`needs_exact`
says when float64 cannot hold it, and :func:`exact_comparison` judges it in rational arithmetic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import NamedTuple

import numpy as np


def median(values: np.ndarray) -> float:
    """``np.median`` of ``values``; of finite values whose middle sum overflows, of a quarter, x4.

    The median of finite values is finite (``np.median([1e308, 1e308])`` is inf). Dividing by 4
    is exact for such values, so the result is the one float64 gives without the overflow; any
    other input gives ``np.median``'s result bit for bit.
    """
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        middle = float(np.median(values))
        if math.isfinite(middle) or not np.isfinite(values).all():
            return middle
        return float(np.float64(np.median(values * 0.25)) * 4)


def medians_without(values: np.ndarray, left_out: np.ndarray) -> np.ndarray:
    """``np.median`` of ``values`` without ``values[i]``, for every index ``i`` of ``left_out``."""
    order = np.argsort(values, kind="stable")
    rank = np.empty(values.size, dtype=np.intp)
    rank[order] = np.arange(values.size)
    ordered, removed = values[order], rank[left_out]

    def element(j: int) -> np.ndarray:
        # Element j of the sorted values once the removed one is taken out.
        return ordered[j + (j >= removed)]

    half, odd = divmod(values.size - 1, 2)
    return element(half) if odd else (element(half - 1) + element(half)) / 2


def mean(values: list[float]) -> float:
    """``np.mean`` of ``values``; of finite values whose sum overflows, their exact mean rounded.

    The mean of finite values lies between their minimum and maximum, so it is finite, while
    ``np.mean([1e308, 1.1e308])`` is inf (ChatGPT bz B1). There the values are summed exactly as
    fractions, divided by their count and rounded once to float64 (round half to even), so a
    representable mean is never lost: ``[M, M, -M, -M, 32 * 2**-1074]`` (M the largest float64)
    has the mean ``6 * 2**-1074``, where scaling the values down first rounded it to 0 (ChatGPT
    ca B1). Wherever ``np.mean``'s result is finite, or a value is not, it is that result.
    """
    mean = float(np.mean(values))
    if math.isfinite(mean) or not all(math.isfinite(v) for v in values):
        return mean
    return float(sum(map(Fraction, values)) / len(values))


# The robust SD of values not all equal that float64 cannot give (an SD rounded to 0, or a MAD
# of 0 that is only rounding): never a real deviation; judged by :func:`exact_comparison`.
LOST = -1.0
# The smallest normal float64 (2**-1022); below it float64 holds fewer significant bits.
_TINY = float(np.finfo(np.float64).tiny)


class Exact(NamedTuple):
    """An exact judgement: beyond the limit, the distance, the deviation as text, SD used."""

    beyond: bool
    distance: float
    deviation_text: str
    from_sd: bool


def needs_exact(deviation: float, values: Callable[[], np.ndarray], consistency: float) -> bool:
    """Whether the robust deviation of ``values`` (not all equal) is below float64's normal range.

    There float64 holds it with fewer significant bits, or rounds it to 0 (:data:`LOST`), so
    the comparison is judged by :func:`exact_comparison` instead (review of #140, bz B1). The
    float64 ``deviation`` decides for itself below 2**-1022 and from 2 * 2**-1022 up. Between, its
    rounding (of the median, the MAD, the product by ``consistency`` or the SD) may have carried
    an exact deviation just below 2**-1022 up to it (ChatGPT ca B2), so the exact deviation of
    ``values()`` decides; ``values`` is called only there, so ordinary inputs never pay for it.
    """
    if deviation == LOST or 0 < deviation < _TINY:
        return True
    if not deviation < 2 * _TINY:  # float64's error near 2**-1022 is far below 2**-1022
        return False
    _, mad, variance = _exact_spread(values())
    if mad > 0:
        return Fraction(float(consistency)) * mad < _TINY
    return variance < Fraction(_TINY) ** 2


def mad_lost(values: np.ndarray, centre: float) -> bool:
    """Whether a float64 MAD of 0 around ``centre`` may be rounding of an exact MAD above 0.

    A MAD of 0 is exact unless a non-zero absolute deviation lies below 2 * 2**-1022: there the
    median's average of two deviations (``(0 + 2**-1074) / 2``) or the median of subnormal values
    rounds, e.g. ``[-0.0, -0.0, -2**-1074, 1e-300]`` (review of #140). Ordinary values never are.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        gaps = np.abs(np.asarray(values, dtype=np.float64) - centre)
    return bool(np.any((gaps > 0) & (gaps < 2 * _TINY)))


def exact_comparison(value: float, values: np.ndarray, limit: float, consistency: float) -> Exact:
    """Judge ``value`` against ``values`` (not all equal) in exact rational arithmetic.

    The reference is the exact median of ``values``; the robust deviation ``consistency`` times
    their exact MAD, or where that is 0 their exact sample SD (``ddof=1``): the detector rule of
    :mod:`.checks` without rounding. ``value`` is beyond ``limit`` when its distance from the
    reference exceeds ``limit`` deviations (for the SD, compared squared, so no square root is
    rounded). The distance and the deviation are given rounded only for the message.
    """
    centre, mad, variance = _exact_spread(values)
    gap = abs(Fraction(float(value)) - centre)
    bound = Fraction(float(limit))
    with localcontext() as context:
        context.prec = 30
        if mad > 0:
            deviation = Fraction(float(consistency)) * mad
            beyond = gap > bound * deviation
            ratio = _decimal(gap / deviation)
            shown = _decimal(deviation)
        else:
            beyond = gap * gap > bound * bound * variance
            ratio = _decimal(gap * gap / variance).sqrt()
            shown = _decimal(variance).sqrt()
        context.prec = 6
        text = f"{(+shown).normalize():g}".replace("E", "e")
    return Exact(beyond, float(ratio), text, mad == 0)


def _exact_spread(values: np.ndarray) -> tuple[Fraction, Fraction, Fraction]:
    """Return the exact median, MAD and sample variance of ``values``."""
    exact = sorted(Fraction(float(v)) for v in values)
    centre, average = _exact_median(exact), sum(exact) / len(exact)
    variance = sum((x - average) ** 2 for x in exact) / (len(exact) - 1)
    return centre, _exact_median(sorted(abs(x - centre) for x in exact)), variance


def _exact_median(ordered: list[Fraction]) -> Fraction:
    half, odd = divmod(len(ordered), 2)
    return ordered[half] if odd else (ordered[half - 1] + ordered[half]) / 2


def _decimal(value: Fraction) -> Decimal:
    return Decimal(value.numerator) / Decimal(value.denominator)
