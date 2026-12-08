"""Medians and means that do not overflow, for the intensity checks (ChatGPT bt B1, bz B1).

The outlier detector (:mod:`.checks`) measures distances in robust deviations: the MAD around the
median, the sample SD where the MAD is 0. Computed directly in float64 these can round a tiny
non-zero spread to 0 (squares that underflow) or a finite median or spread to inf (sums past
float64). Here the median is computed on values scaled by a power of two, which is exact, so
wherever the direct computation does not overflow the result is its bits exactly. The sample SD,
whose home is :mod:`.checks` (the gates' register), is scaled there the same way. A non-zero
spread below float64's normal range cannot be measured precisely: :func:`below_precision` says
when, so that it is reported as such and never as "all equal" (ChatGPT bz B1).
"""

from __future__ import annotations

import math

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
    """``np.mean`` of ``values``; of finite values whose sum overflows, scaled down and back.

    The mean of finite values lies between their minimum and maximum, so it is finite, while
    ``np.mean([1e308, 1.1e308])`` is inf (ChatGPT bz B1). There the values are divided by a power
    of two at least twice their count (exact but for values that become subnormal, far below the
    largest), averaged and multiplied back. Any other input gives ``np.mean``'s result.
    """
    mean = float(np.mean(values))
    if math.isfinite(mean) or not all(math.isfinite(v) for v in values):
        return mean
    shift = math.frexp(len(values))[1] + 1
    return math.ldexp(float(np.mean(np.ldexp(values, -shift))), shift)


# A comparison of values not all equal whose robust deviation is below float64's normal range,
# where float64 rounds it to 0 or to a few multiples of 2**-1074: not assessable (ChatGPT bz B1).
IMPRECISE = "imprecise"
# The robust SD of values not all equal whose SD float64 rounds to 0: never a real deviation.
LOST = -1.0
# The smallest normal float64 (2**-1022); below it float64 holds fewer significant bits.
_TINY = float(np.finfo(np.float64).tiny)


def below_precision(deviation: float, gap: float) -> bool:
    """Whether ``deviation``, of values not all equal, is too small for float64 to judge ``gap``.

    True for :data:`LOST`, and for a deviation below the smallest normal float64 unless the
    ratio ``gap / deviation`` overflows: then the value is beyond any limit whatever the
    rounding of the deviation (ChatGPT bt), and it is judged.
    """
    if deviation == LOST:
        return True
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return 0 < deviation < _TINY and math.isfinite(gap / deviation)
