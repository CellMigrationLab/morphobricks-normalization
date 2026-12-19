"""Merge (value, count) pairs exactly: the pooled counts of several histograms.

Moved from :mod:`~morphobricks_normalization.pooling` (where it was the private ``_merge``)
when it became public for the bricks that pool histograms a few at a time (roadmap GR1);
:mod:`~morphobricks_normalization.pooling` re-exports it, unchanged.
"""

from __future__ import annotations

import numpy as np

__all__ = ["merge_counts"]


def merge_counts(
    values: list[np.ndarray], counts: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Merge (value, int64 count) pairs: sorted distinct values and their exact count sums.

    The merge :class:`~morphobricks_normalization.pooling.PooledHistogram` makes of its
    histograms' pairs, public so that a brick pooling histograms a few at a time
    (morphobricks-preprocessing) gets the same arrays without a private name (roadmap GR1).

    Whole-number values, each part's strictly increasing (the bins of integer planes), are
    added into a table indexed by value without sorting (issue #34); the result is the same
    arrays as sorting all of them. The table is used only when its span is small next to the
    values merged, so its memory stays near theirs.

    Parameters
    ----------
    values : list of numpy.ndarray
        Each part's float64 values, distinct within the part (a histogram's representatives).
    counts : list of numpy.ndarray
        Each part's int64 counts, one per value.

    Returns
    -------
    tuple of numpy.ndarray
        The sorted distinct values and, for each, the exact int64 sum of its counts.
    """
    parts = [(v, c) for v, c in zip(values, counts, strict=True) if v.size]
    entries = sum(v.size for v, _ in parts)
    lo = min((float(v[0]) for v, _ in parts), default=0.0)
    hi = max((float(v[-1]) for v, _ in parts), default=np.inf)
    if hi - lo < max(2**16, 4 * entries) and all(_whole_and_increasing(v) for v, _ in parts):
        table = np.zeros(int(hi - lo) + 1, dtype=np.int64)
        for part, part_counts in parts:
            # Distinct indices within a part, so each count is added once, as an integer.
            table[(part - lo).astype(np.intp)] += part_counts
        occupied = np.flatnonzero(table)
        return occupied + lo, table[occupied]
    merged, inverse = np.unique(np.concatenate(values), return_inverse=True)
    total = np.zeros(merged.size, dtype=np.int64)
    # Integer addition, never float64 weights: counts above 2**53 stay exact.
    np.add.at(total, inverse.ravel(), np.concatenate(counts))
    return merged, total


def _whole_and_increasing(values: np.ndarray) -> bool:
    """Whole numbers below 2**53 in magnitude, strictly increasing, without -0.0."""
    return bool(
        (values[1:] > values[:-1]).all()
        and (np.trunc(values) == values).all()
        and (np.abs(values) < 2**53).all()
        and not (np.signbit(values) & (values == 0)).any()
    )
