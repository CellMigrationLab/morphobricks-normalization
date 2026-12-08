"""Medians that do not overflow, for the intensity checks (ChatGPT bt B1).

The outlier detector (:mod:`.checks`) measures distances in robust deviations: the MAD around the
median, the sample SD where the MAD is 0. Computed directly in float64 these can round a tiny
non-zero spread to 0 (squares that underflow) or a finite median or spread to inf (sums past
float64). Here the median is computed on values scaled by a power of two, which is exact, so
wherever the direct computation does not overflow the result is its bits exactly. The sample SD,
whose home is :mod:`.checks` (the gates' register), is scaled there the same way.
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
