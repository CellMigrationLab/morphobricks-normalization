"""Invariants of the statistics: pixel blocks, bin counts, ranges and tails (contract §1.2, §6.2).

:class:`~morphobricks_normalization.histogram.PlaneHistogram` and
:class:`~morphobricks_normalization.histogram.HistogramTail` check these rules
when they are made, so a histogram computed from pixels, built by a calling
brick or read from ``plane_histograms.parquet`` obeys the same ones. A statistic
that breaks a rule is refused with a ``ValueError``; nothing is clipped,
rounded or filled in.

A tail holds its pixels' count, mean and population standard deviation, each the
float64 nearest its exact value (:mod:`~morphobricks_normalization.tail_moments`), so
both are finite for finite pixels: the mean lies between the tail's extremum and its
binning limit, and the standard deviation is at most half that range (with a rounding
slack of ``MOMENT_TOLERANCE`` relative and one float64 step).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import numpy as np

from .dtypes import check_supported, is_integer, validate_bin_count

if TYPE_CHECKING:  # the histogram module imports this one
    from .histogram import HistogramTail, PlaneHistogram

INT64_MAX = 2**63 - 1
# Relative rounding slack of a tail's half range against its standard deviation, each
# rounded once from exact values (a few 2.2e-16 relative at most).
MOMENT_TOLERANCE = 1e-9
# Below this float64 estimate, the int64 sum of non-negative counts cannot have
# wrapped (its rounding is far smaller than the 2**62 left before 2**63).
_SAFE_FLOAT_TOTAL = 2.0**62
# The four intensity limits of a histogram, in the order they must be in.
LIMIT_NAMES = ("pixel_min", "binning_min", "binning_max", "pixel_max")


def checked_blocks(blocks: Iterable[np.ndarray], dtype: np.dtype) -> Iterator[np.ndarray]:
    """Yield every block flattened, as values of ``dtype`` in native byte order.

    Parameters
    ----------
    blocks
        The blocks of one plane.
    dtype
        The plane's pixel type, in native byte order.

    Yields
    ------
    numpy.ndarray
        The block's pixels, one dimension. A block stored in the other byte
        order is converted by value; empty blocks, of any type, are skipped.

    Raises
    ------
    ValueError
        If a non-empty block holds another pixel type: reading its bytes as
        ``dtype`` would change its values and its number of pixels.
    """
    for index, block in enumerate(blocks):
        values = np.asarray(block).ravel()
        if values.size == 0:
            continue
        if values.dtype.newbyteorder("=") != dtype:
            raise ValueError(
                f"Block {index} of the plane holds {values.dtype.name} pixels, but the plane's "
                f"pixel type is {dtype.name}. Give every block in the plane's pixel type; "
                "converting it would change the pixel values."
            )
        if not values.dtype.isnative:
            values = values.astype(dtype)
        yield values


def finite_values(values: np.ndarray) -> np.ndarray:
    """Return the finite values of a float block: the block itself, uncopied, if all are.

    The result can be the caller's own pixels, so it is only read, never written to.
    """
    finite = np.isfinite(values)
    return values if finite.all() else values[finite]


def pixel_count(value: object, name: str) -> int:
    """Return ``value`` as a Python int if it is a whole number of pixels.

    Raises
    ------
    ValueError
        For booleans, fractions, text, negative numbers and numbers above
        ``2**63 - 1`` (the int64 counts of the statistics).
    """
    if isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Integral):
        raise ValueError(f"The {name} must be a whole number of pixels; got {value!r}.")
    number = int(value)
    if not 0 <= number <= INT64_MAX:
        raise ValueError(f"The {name} must be between 0 and 2**63 - 1 pixels; got {number}.")
    return number


def exact_total(counts: np.ndarray) -> int:
    """Return the exact sum of non-negative int64 counts, as a Python int (never wrapped)."""
    if float(np.sum(counts, dtype=np.float64)) < _SAFE_FLOAT_TOTAL:
        return int(counts.sum())
    return sum(counts.tolist())


def check_tail(count: object, mean: object, std: object) -> tuple[int, float, float]:
    """Check one tail's count, mean and standard deviation; return them as int and floats.

    Raises
    ------
    ValueError
        For a count that is not a whole number of pixels, a mean or standard deviation that
        is not a real number float64 can hold (None, text, 2**1100: #106), an empty tail
        whose mean or
        standard deviation is not zero, or a populated tail whose mean is not finite or
        whose standard deviation is not a finite number 0 or above.
    """
    count = pixel_count(count, "pixel count of an underflow or overflow")
    mean, std = (
        _real(value, f"{name} of an underflow or overflow")
        for value, name in (
            (mean, "mean"),
            (std, "standard deviation"),
        )
    )
    if count == 0:
        if mean != 0 or std != 0:
            raise ValueError("an empty underflow or overflow must have mean and std 0.")
        return count, mean, std
    if not (math.isfinite(mean) and math.isfinite(std) and std >= 0):
        raise ValueError(
            f"an underflow or overflow of {count} pixel(s) has mean {mean!r} and standard "
            f"deviation {std!r}; the mean must be finite and the standard deviation a finite "
            "number 0 or above."
        )
    return count, mean, std


def check_histogram(histogram: PlaneHistogram) -> None:
    """Check a :class:`~morphobricks_normalization.histogram.PlaneHistogram`'s invariants.

    The counts are a one-dimensional int64 array of ``bin_count`` non-negative
    values; the total and valid pixel counts are whole numbers with ``valid <=
    total``; the bins and tails hold exactly the valid pixels. A histogram
    without valid pixels has no limits, empty bins and empty tails; one with
    valid pixels has four finite limits ``pixel_min <= binning_min <=
    binning_max <= pixel_max``, each given (none is filled in from another), a
    limit inside its extremum exactly where a tail lies beyond it, and tails
    whose sums fit their range. A pixel type in the other byte order is set to
    the native one, the same type: otherwise an integer histogram of a
    big-endian image would be binned as a float one.

    The reader's rules apply to every histogram (#106): a supported pixel type (bool,
    float16 and complex refused), a bin count :func:`~morphobricks_normalization.dtypes.
    validate_bin_count` allows (a Python or NumPy integer, not ``2.0``), integer limits that
    are whole numbers (Python or NumPy integers, converted exactly to ``int``) within the
    pixel type's range, and float limits that are real numbers (converted to ``float``).

    Raises
    ------
    ValueError
        Naming the rule that is broken and the values that break it.
    """
    try:
        dtype = check_supported(histogram.dtype)
    except TypeError as error:
        raise ValueError(f"The pixel type {histogram.dtype!r} is not a dtype: {error}") from None
    object.__setattr__(histogram, "dtype", dtype)
    object.__setattr__(histogram, "bin_count", validate_bin_count(dtype, histogram.bin_count))
    for name in LIMIT_NAMES:
        value = getattr(histogram, name)
        if value is not None:
            object.__setattr__(histogram, name, _checked_limit(value, name, dtype))
    counts = histogram.counts
    if not isinstance(counts, np.ndarray) or counts.dtype != np.int64 or counts.ndim != 1:
        raise ValueError("The bin counts must be a one-dimensional int64 array.")
    if counts.size != histogram.bin_count:
        raise ValueError(
            f"There are {counts.size} bin counts for a bin count of {histogram.bin_count}."
        )
    if counts.size and int(counts.min()) < 0:
        raise ValueError(f"A bin count cannot be negative; got {int(counts.min())}.")
    total = pixel_count(histogram.total_pixel_count, "total pixel count")
    valid = pixel_count(histogram.valid_pixel_count, "valid pixel count")
    if valid > total:
        raise ValueError(f"The plane has {valid} valid pixels but only {total} pixels in all.")
    under, over = histogram.underflow, histogram.overflow
    in_bins = exact_total(counts)
    if in_bins + under.count + over.count != valid:
        raise ValueError(
            f"The bins hold {in_bins} pixel(s) and the tails {under.count + over.count}, but "
            f"the plane has {valid} valid pixel(s)."
        )
    limits = (
        histogram.pixel_min,
        histogram.binning_min,
        histogram.binning_max,
        histogram.pixel_max,
    )
    if valid == 0:
        if any(limit is not None for limit in limits) or not (under.is_empty and over.is_empty):
            raise ValueError("A plane without valid pixels can have no intensity range or tails.")
        return
    _check_range(limits, under, over)


def _check_range(
    limits: tuple[int | float | None, ...], under: HistogramTail, over: HistogramTail
) -> None:
    """Check the four limits of a histogram with valid pixels, and its tails against them."""
    bad = [
        name
        for name, limit in zip(LIMIT_NAMES, limits, strict=True)
        if limit is None or not math.isfinite(float(limit))
    ]
    if bad:
        raise ValueError(
            "A plane with valid pixels needs its four finite intensity limits (minimum, binning "
            f"minimum, binning maximum, maximum); {', '.join(bad)} "
            f"{'is' if len(bad) == 1 else 'are'} missing or not finite, got {list(limits)}."
        )
    pixel_min, binning_min, binning_max, pixel_max = limits
    if not pixel_min <= binning_min <= binning_max <= pixel_max:
        raise ValueError(
            "The intensity limits must be ordered minimum <= binning minimum <= binning maximum "
            f"<= maximum; got {list(limits)}."
        )
    for name, tail, extremum, limit in (
        ("underflow", under, pixel_min, binning_min),
        ("overflow", over, pixel_max, binning_max),
    ):
        if (extremum == limit) != tail.is_empty:
            raise ValueError(
                f"The binning limit {limit!r} and the extremum {extremum!r} differ exactly when "
                f"pixels lie beyond the limit, but the {name} holds {tail.count} pixel(s)."
            )
        if not tail.is_empty:
            _check_tail_range(name, tail, *sorted((float(extremum), float(limit))))


def _check_tail_range(name: str, tail: HistogramTail, low: float, high: float) -> None:
    """Check that a tail's mean and spread are possible for values in ``[low, high]``."""
    # Values in [low, high] have a mean in it and a standard deviation of at most half of it.
    largest = 0.5 * high - 0.5 * low
    slack = math.ulp(max(abs(low), abs(high)))
    if not (low <= tail.mean <= high and tail.std <= largest * (1 + MOMENT_TOLERANCE) + slack):
        raise ValueError(
            f"The {name} of {tail.count} pixel(s) between {low!r} and {high!r} has mean "
            f"{tail.mean!r} and standard deviation {tail.std!r}, which values in that range "
            "cannot have."
        )


def _real(value: object, name: str) -> float:
    """Return a real number (not bool or text) as a float64, or refuse it with ``ValueError``."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Real):
        raise ValueError(f"The {name} must be a number; got {value!r}.")
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"The {name} {value!r} is beyond the float64 range.") from None


def _checked_limit(value: object, name: str, dtype: np.dtype) -> int | float:
    """Return an intensity limit as the reader gives it: ``int`` in the dtype's range, or float."""
    if not is_integer(dtype):
        return _real(value, name)
    if isinstance(value, bool | np.bool_) or not isinstance(value, numbers.Integral):
        raise ValueError(
            f"The {name} of a {dtype.name} plane must be a whole number (a Python or NumPy "
            f"integer); got {value!r}."
        )
    info = np.iinfo(dtype)
    number = int(value)
    if not info.min <= number <= info.max:
        raise ValueError(
            f"The {name} {number} is outside the {dtype.name} range {info.min}..{info.max}."
        )
    return number
