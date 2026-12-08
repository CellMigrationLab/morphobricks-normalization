"""Exact order statistics of a plane's pixels by radix selection (contract §1.4, N58).

The pixels' bit patterns are mapped to unsigned keys that sort as the values do, and the
keys are selected 16 bits per pass, so whole planes and planes read in blocks give the same
order statistics. Key order is value order except that ``-0.0`` sorts just below ``+0.0``;
:func:`outside_count` counts by value, so the two zeros are equal there (#129).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from fractions import Fraction
from numbers import Rational
from typing import NamedTuple

import numpy as np

from .integrity import checked_blocks

# Radix selection resolves this many bits of the ordered pixel bits per pass.
DIGIT_BITS = 16
DIGIT_VALUES = 1 << DIGIT_BITS


class Order(NamedTuple):
    """An order statistic: its value, and how many pixels are below and equal to it."""

    value: int | float
    below: int
    equal: int


def percent_fraction(q: float | Rational) -> Fraction:
    """Return the percentage ``q`` as the exact decimal it was declared as (L37, ChatGPT bt B2).

    A whole number or a :class:`~fractions.Fraction` is taken as it is; a float as the shortest
    decimal that reads back as it (``repr``), so ``7.0`` is 7 and ``99.9`` is 999/10, never the
    binary64 neighbour ``99.900000000000005684...``.
    """
    if isinstance(q, Rational) and not isinstance(q, bool | np.bool_):
        return Fraction(int(q.numerator), int(q.denominator))
    return Fraction(repr(float(q)))


def inverse_cdf_rank(q: float | Rational, total: int) -> int:
    """One-based rank of the inverse-CDF ``q`` percentile among ``total`` values (§1.2.3).

    ``max(1, ceil(q · total / 100))`` in exact integer arithmetic, ``q`` the declared decimal
    (:func:`percent_fraction`). binary64's ``q / 100 * total`` can round past a whole number
    (``7 / 100 * 100`` is 7.000000000000001, NumPy's ``inverted_cdf`` rank 8), so it is not
    used (ChatGPT bt B2).
    """
    percent = percent_fraction(q)
    numerator, denominator = percent.numerator * int(total), percent.denominator * 100
    return max(1, -(-numerator // denominator))


def ordered_keys(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Unsigned integers of the width of ``dtype`` that sort as the (finite) values do."""
    values = values.astype(dtype, copy=False)
    unsigned = np.dtype(f"u{values.dtype.itemsize}")
    raw = values.view(unsigned)
    top = unsigned.type(1 << (values.dtype.itemsize * 8 - 1))
    if values.dtype.kind == "u":
        return raw
    if values.dtype.kind == "i":
        return raw ^ top
    # Floats: setting the sign bit of positive numbers and flipping every bit
    # of negative ones gives keys in the order of the values.
    return np.where((raw & top) != 0, ~raw, raw | top)


def key_value(key: int, dtype: np.dtype) -> int | float:
    """Return the pixel value of ``dtype`` whose ordered key is ``key``."""
    bits = dtype.itemsize * 8
    top = 1 << (bits - 1)
    if dtype.kind == "u":
        raw = key
    elif dtype.kind == "i":
        raw = key ^ top
    else:
        raw = key ^ top if key & top else ~key & ((1 << bits) - 1)
    return np.array([raw], dtype=f"u{dtype.itemsize}").view(dtype)[0].item()


class RadixSelection:
    """Exact order statistics of keys seen in several passes, 16 bits per pass.

    Every pass feeds the same keys, block by block. The first pass counts the
    keys' top 16 bits; :meth:`start` then fixes the wanted ranks and the top
    digit of each wanted key. Each later pass counts the next 16 bits of the
    keys that share every digit found so far with a wanted key, until every
    bit is known. A key of ``b`` bits needs ``b / 16`` passes.
    """

    def __init__(self, key_bits: int) -> None:
        self._key_bits = key_bits
        self._resolved = 0
        self._tables = {0: np.zeros(DIGIT_VALUES, dtype=np.int64)}
        # Per wanted key: [digits found, rank among the keys sharing them,
        # keys below, keys equal to it once complete].
        self._targets: list[list[int]] = []

    @property
    def rounds_left(self) -> int:
        """Passes still needed."""
        return (self._key_bits - self._resolved) // DIGIT_BITS

    def feed(self, keys: np.ndarray) -> None:
        """Count the digit of this pass of every key that can still hold a wanted one."""
        kind = keys.dtype.type
        shift = self._key_bits - self._resolved - DIGIT_BITS
        digits = ((keys >> kind(shift)) & kind(DIGIT_VALUES - 1)).astype(np.intp)
        if self._resolved == 0:
            self._tables[0] += np.bincount(digits, minlength=DIGIT_VALUES)
            return
        high = keys >> kind(shift + DIGIT_BITS)
        for prefix, table in self._tables.items():
            table += np.bincount(digits[high == prefix], minlength=DIGIT_VALUES)

    def start(self, ranks: list[int]) -> None:
        """Fix the one-based ranks wanted, after the first pass, and resolve its digit."""
        self._targets = [[0, rank, 0, 0] for rank in ranks]
        self.end_round()

    def end_round(self) -> None:
        """Resolve the digit of every wanted key counted in this pass."""
        for target in self._targets:
            prefix, rank, below, _ = target
            table = self._tables[prefix]
            cumulative = np.cumsum(table)
            digit = int(np.searchsorted(cumulative, rank, side="left"))
            before = int(cumulative[digit - 1]) if digit else 0
            target[:] = [(prefix << DIGIT_BITS) | digit, rank - before, below + before]
            target.append(int(table[digit]))
        self._resolved += DIGIT_BITS
        self._tables = {
            target[0]: np.zeros(DIGIT_VALUES, dtype=np.int64)
            for target in self._targets
            if self.rounds_left
        }

    def orders(self, dtype: np.dtype) -> list[Order]:
        """Return the wanted order statistics as pixel values, in the order of the ranks."""
        return [
            Order(key_value(key, dtype), below, equal) for key, _, below, equal in self._targets
        ]


def signed_zero_counts(
    blocks: Callable[[], Iterable[np.ndarray]], dtype: np.dtype
) -> tuple[int, int]:
    """Return how many pixels of a float plane are ``-0.0`` and how many ``+0.0`` (one pass)."""
    negative = positive = 0
    for values in checked_blocks(blocks(), dtype):
        zeros = values[values == 0]
        signs = int(np.signbit(zeros).sum())
        negative, positive = negative + signs, positive + int(zeros.size) - signs
    return negative, positive


def outside_count(valid: int, low: Order, high: Order, zeros: tuple[int, int]) -> int:
    """Return the pixels below ``low`` or above ``high`` by value, ``-0.0`` equal to ``+0.0``.

    ``below`` and ``equal`` count keys, where ``-0.0`` is below ``+0.0``: a limit of ``+0.0``
    has the ``-0.0`` pixels below it and a limit of ``-0.0`` the ``+0.0`` pixels above it,
    though they are equal by value, as the histogram's tails compare them. ``zeros`` is
    :func:`signed_zero_counts`, needed only when a limit is a zero (``(0, 0)`` otherwise).
    """
    negative, positive = zeros
    below = low.below - (negative if low.value == 0 and not np.signbit(low.value) else 0)
    above = valid - high.below - high.equal
    above -= positive if high.value == 0 and np.signbit(high.value) else 0
    return below + above
