"""Which float bins a representable value can fall in, and whether centres map back to them.

When ``[lo, hi]`` holds fewer float64 values than there are bins (for example
``[0, 5e-324]`` with 4 bins), some bins can hold no value at all. Those bins may share a
representative centre; the invariant is for the others. This module states it as code:

- :func:`float_bin_indices` is the binning of the histograms, as a function;
- :func:`reachable_float_bins` marks the bins some float64 value in the range falls in;
- :func:`centres_map_back` marks the bins whose centre falls in that same bin.

Every reachable bin must be one whose centre maps back to it. Nothing here changes how
pixels are binned or where centres are placed.
"""

from __future__ import annotations

import numpy as np

from .bin_centres import float_bin_centres, float_bin_position
from .integer_representatives import exact_distance

_SIGN_BIT = np.uint64(1) << np.uint64(63)
_MAGNITUDE = ~_SIGN_BIT


def float_bin_indices(values: np.ndarray | float, lo: float, hi: float, n: int) -> np.ndarray:
    """Bin of each value, ``n`` bins over ``[lo, hi]``, as the histograms bin pixels.

    Parameters
    ----------
    values
        Finite values; values outside the range are clipped to the first or last bin.
    lo, hi
        The binning range, ``lo <= hi``. A constant range puts every value in bin 0.
    n
        Number of bins.

    Returns
    -------
    numpy.ndarray
        ``int64`` bin index of every value.
    """
    values = np.asarray(values, dtype=np.float64)
    if lo == hi:
        return np.zeros(values.shape, dtype=np.int64)
    index = np.floor(float_bin_position(values, lo, hi, n)).astype(np.int64)
    return np.clip(index, 0, n - 1)


def reachable_float_bins(lo: float, hi: float, n: int) -> np.ndarray:
    """Mark the bins that some float64 value in ``[lo, hi]`` falls in.

    The bin position is non-decreasing in the value, so the first value that reaches bin
    ``b`` is found by bisection over the ordered float64 values, and bin ``b`` is reachable
    when that value falls in ``b`` itself and not beyond it. This is exact and takes about
    64 vectorised steps for any range.

    Parameters
    ----------
    lo, hi
        The binning range, ``lo <= hi``.
    n
        Number of bins.

    Returns
    -------
    numpy.ndarray
        Boolean array of length ``n``, True for a bin that can hold a value.
    """
    first = _first_keys(lo, hi, n)
    return float_bin_indices(_from_ordered_key(first), lo, hi, n) == np.arange(n)


def float_bin_bound(lo: float, hi: float, n: int) -> float:
    """Return the bins' part of ``max_representative_error``: ``n`` float bins over ``[lo, hi]``.

    The bound is the exact largest distance from a float64 in a reachable bin to that bin's
    centre, rounded up to a float64 (owner decision 38, L38): the smallest float64 at least as
    large as every such distance. A bin's extreme pixels are its first and last float64
    (:func:`_first_keys`), and the centre is :func:`float_bin_centres`' rounded value, which can
    lie farther from a bin edge than half the ideal width (``lo=1, hi=2, n=3``: the first centre
    is ``1.1666666666666667``, more than ``1/6`` above ``lo``). Up to v0.10.0 ordinary ranges
    returned ``(hi / 2 - lo / 2) / n``, which can be a few float steps below the true bound.
    A constant range has one value, its own centre: 0.
    """
    if lo == hi:
        return 0.0
    first = _first_keys(lo, hi, n)
    reachable = float_bin_indices(_from_ordered_key(first), lo, hi, n) == np.arange(n)
    last = np.append(first[1:] - 1, _ordered_key(hi))
    centres = float_bin_centres(lo, hi, n)[reachable]
    edges = (_from_ordered_key(first)[reachable], _from_ordered_key(last)[reachable])
    return float(max(_distance_up(centres, edge).max() for edge in edges))


def _distance_up(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return ``|a - b|`` rounded up to a float64, element by element.

    The rounded difference ``s`` and its exact error ``t`` (Knuth's TwoSum, exact without
    overflow, ``a - b = s + t``) say whether ``|s|`` lies below the exact distance; then the next
    float64 up is the smallest one above it. If a difference overflows, each is computed with
    fractions instead (:func:`exact_distance`).
    """
    with np.errstate(over="ignore", invalid="ignore"):
        s = a - b  # TwoSum of a and -b
        a_part = s + b
        b_part = s - a_part
        t = (a - a_part) - (b + b_part)  # a - b - s, exactly
    if not (np.isfinite(s).all() and np.isfinite(t).all()):
        return np.array([exact_distance(x, y, y) for x, y in zip(a, b, strict=True)])
    distance = np.abs(s)
    below = (t != 0) & (np.signbit(t) == np.signbit(s))  # |a - b| = |s| + |t| > |s|
    return np.where(below, np.nextafter(distance, np.inf), distance)


def _first_keys(lo: float, hi: float, n: int) -> np.ndarray:
    """Return, for every bin ``b``, the ordered key of the first float64 in bin ``b`` or above.

    A bisection over the ordered float64 keys, the smallest key whose bin is ``b`` or more
    (``hi``'s key if none is). It starts from a bracket of :data:`_GUESS_STEPS` keys around the
    ideal bin start, which holds the answer for ordinary ranges, so only a few halvings are
    needed; a bin whose bracket does not hold it searches the whole range. Exact either way.
    """
    wanted = np.arange(n, dtype=np.int64)
    low_key, high_key = _ordered_key(lo), _ordered_key(hi)
    with np.errstate(over="ignore", invalid="ignore"):
        guess = lo + (hi * 0.5 - lo * 0.5) * (wanted * (2.0 / n))
    guess = np.clip(np.nan_to_num(guess, nan=lo), lo, hi)
    centre = _ordered_keys(guess)
    left = np.clip(centre - _GUESS_STEPS, low_key, high_key)
    right = np.clip(centre + _GUESS_STEPS, low_key, high_key)
    # The answer is at or above ``left`` when ``left`` is lo's key or not yet in bin b, and at
    # or below ``right`` when ``right`` is hi's key or already in bin b or above.
    holds_left = (left == low_key) | (_bins_of_keys(left, lo, hi, n) < wanted)
    holds_right = (right == high_key) | (_bins_of_keys(right, lo, hi, n) >= wanted)
    left = np.where(holds_left, left, low_key)
    right = np.where(holds_right, right, high_key)
    active = np.flatnonzero(left < right)
    while active.size:
        a, b = left[active], right[active]
        middle = (a >> 1) + (b >> 1) + (a & b & 1)  # floor mean, no overflow
        reaches = _bins_of_keys(middle, lo, hi, n) >= wanted[active]
        right[active] = np.where(reaches, middle, b)
        left[active] = np.where(reaches, a, middle + 1)
        active = active[left[active] < right[active]]
    return left


_GUESS_STEPS = 64  # float64 steps on each side of the ideal bin start


def _bins_of_keys(keys: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    """Return the bin of the float64 of each ordered key."""
    return float_bin_indices(_from_ordered_key(keys), lo, hi, n)


def centres_map_back(lo: float, hi: float, n: int) -> np.ndarray:
    """Mark the bins whose centre falls in that same bin.

    Parameters
    ----------
    lo, hi
        The binning range, ``lo <= hi``.
    n
        Number of bins.

    Returns
    -------
    numpy.ndarray
        Boolean array of length ``n``.
    """
    centres = float_bin_centres(lo, hi, n)
    return float_bin_indices(centres, lo, hi, n) == np.arange(n)


def _ordered_key(value: float) -> np.int64:
    """Integer that grows with the float (``-0.0`` and ``0.0`` share key 0)."""
    bits = np.array(value, dtype=np.float64).view(np.uint64)
    magnitude = np.int64(bits & _MAGNITUDE)
    return -magnitude if bits & _SIGN_BIT else magnitude


def _ordered_keys(values: np.ndarray) -> np.ndarray:
    """Ordered keys of an array of float64 values (:func:`_ordered_key`, element by element)."""
    bits = np.asarray(values, dtype=np.float64).view(np.uint64)
    magnitude = (bits & _MAGNITUDE).astype(np.int64)
    return np.where((bits & _SIGN_BIT) != 0, -magnitude, magnitude)


def _from_ordered_key(keys: np.ndarray) -> np.ndarray:
    """Float64 values of integer keys made by :func:`_ordered_key`."""
    negative = keys < 0
    bits = np.abs(keys).astype(np.uint64) | np.where(negative, _SIGN_BIT, np.uint64(0))
    return bits.view(np.float64)
