"""Radix selection of exact order statistics (contract §1.4, N58; issue #30).

The quantiles of the robust range and the range check are compared with ``np.sort`` of the
pixels and with the digit scan used before #30, which took the digits of every key.
"""

import numpy as np
import pytest

from morphobricks_normalization import histogram as histogram_module


class _V0Selection(histogram_module._RadixSelection):
    """The radix selection with the digit scan used before #30: digits of every key."""

    def feed(self, keys):
        kind = keys.dtype.type
        shift = self._key_bits - self._resolved - 16
        digits = ((keys >> kind(shift)) & kind(65_535)).astype(np.intp)
        if self._resolved == 0:
            self._tables[0] += np.bincount(digits, minlength=65_536)
            return
        high = keys >> kind(shift + 16)
        for prefix, table in self._tables.items():
            table += np.bincount(digits[high == prefix], minlength=65_536)


def _select(selection, blocks, dtype, ranks):
    for keys in blocks:
        selection.feed(keys)
    selection.start(ranks)
    while selection.rounds_left:
        for keys in blocks:
            selection.feed(keys)
        selection.end_round()
    return selection.orders(np.dtype(dtype))


@pytest.mark.parametrize("dtype", ["uint32", "int32", "uint64", "int64", "float32", "float64"])
def test_radix_selection_matches_sorting_and_the_previous_digit_scan(dtype):
    # #30: only the digits of keys sharing a wanted prefix are taken; the order
    # statistics stay those of np.sort and of the scan of every key's digits.
    generator = np.random.default_rng(30)
    dt = np.dtype(dtype)
    for case in range(12):
        size = int(generator.integers(1, 5000))
        if dt.kind == "f":
            values = generator.normal(100, 10 ** int(generator.integers(-3, 6)), size)
        else:
            info = np.iinfo(dt)
            span = 2 ** int(generator.integers(1, dt.itemsize * 8))
            choices = int(info.max) - int(info.min) - span + 2
            low = int(info.min) + int.from_bytes(generator.bytes(8)) % choices
            offsets = generator.integers(0, span, size, dtype=np.uint64)
            values = np.array([low + int(v) for v in offsets], dtype=object)
        values = np.asarray(values).astype(dt)
        if case % 3 == 0:  # repeated keys
            values = generator.choice(values[: max(1, size // 50)], size)
        if case % 4 == 1:  # hot pixels
            values[:: max(1, size // 7)] = values.max()
        keys = histogram_module._ordered_keys(values, dt)
        cuts = np.sort(generator.integers(0, size, int(generator.integers(0, 5))))
        blocks = np.split(keys, cuts)
        quantiles = (0.1, 99.9, 1.0, 99.8) if case % 2 else (1.0, 1.0, 50.0, 50.0)
        ranks = [max(1, int(np.ceil(q / 100 * size))) for q in quantiles]
        bits = dt.itemsize * 8
        orders = _select(histogram_module._RadixSelection(bits), blocks, dt, ranks)
        assert orders == _select(_V0Selection(bits), blocks, dt, ranks)
        ordered = np.sort(keys)
        for order, rank in zip(orders, ranks, strict=True):
            key = ordered[rank - 1]
            assert order.value == np.sort(values)[rank - 1]
            assert (order.below, order.equal) == (int((keys < key).sum()), int((keys == key).sum()))
