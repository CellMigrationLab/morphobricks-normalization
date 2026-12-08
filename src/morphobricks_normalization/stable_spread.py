"""Medians and sample SDs that do not underflow or overflow, for the intensity checks (bt B1).

The outlier detector (:mod:`.checks`) measures distances in robust deviations: the MAD around the
median, the sample SD where the MAD is 0. Computed directly in float64 these can round a tiny
non-zero spread to 0 (squares that underflow) or a finite median or spread to inf (sums past
float64). Here they are computed on values scaled by a power of two, which is exact, so wherever
the direct computation neither underflows nor overflows the result is its bits exactly.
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


def sample_sd(values: np.ndarray) -> float:
    """Return the sample SD (``ddof=1``) of values not all equal, without underflow or overflow.

    The values are scaled by the power of two that brings the largest magnitude into
    ``[0.5, 1)`` (exact), ``np.std`` is taken and scaled back: ``np.std`` of
    ``[0] * 15 + [1e-200]`` squares its deviations to 0, while the SD is 2.5e-201. Where
    ``np.std`` neither underflows nor overflows the result is its bits exactly (scaling by a
    power of two commutes with every step). Not all finite: ``np.std`` as it is (not a number).
    An SD past float64 is inf.
    """
    values = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if not np.isfinite(values).all():
            return float(np.std(values, ddof=1))
        exponent = math.frexp(float(np.max(np.abs(values))))[1]
        scaled = np.ldexp(values, -exponent)
        return float(np.ldexp(np.std(scaled, ddof=1), exponent))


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
