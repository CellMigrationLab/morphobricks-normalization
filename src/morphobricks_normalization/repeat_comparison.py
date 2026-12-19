"""Compare the biological repeats of each condition with each other (contract §7.2).

The ratios behind the ``repeat_intensity_shift`` warning of :mod:`.checks`, given as data so that
a brick can show every comparison, reported or not. No spread among repeats is estimated: two or
three values cannot give one.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import partial

import numpy as np

from .check_texts import FEW_REPEATS, NOT_ABOVE_0, OVERFLOW
from .stable_spread import mean
from .summaries import ImageSummary, check_same_percentiles, summary_order

# Fewest biological repeats with a channel that can be compared with each other (owner decision
# of 15 December 2026: most experiments have two or three).
MIN_REPEATS_JUDGED = 2
ROUNDING = 1e-12
"""The relative difference between a ratio and the limit put down to float64 rounding."""


@dataclass(frozen=True)
class RepeatComparison:
    """The biological repeats of one condition compared in one channel (:func:`compare_repeats`).

    Attributes
    ----------
    condition, channel
        The condition label and the channel ID.
    statistic
        ``"median"`` or ``"p_high"``, the :class:`~.summaries.ImageSummary` value compared.
    values
        Each biological repeat's value: the mean of its images' values.
    lowest, highest
        The dimmest and the brightest repeat; None when they cannot be ordered or only one
        repeat has the channel. With equal values, the first repeat for both: such a comparison
        has the fold 1.0 and reaches no limit (:meth:`reaches`), so no warning names it.
    fold
        The brightest value divided by the dimmest (1.0 for equal values; ``inf`` when the ratio
        itself is past float64); None when there is no ratio, which ``reason`` then explains.
    reason
        ``""``, ``"fewer than 2 biological repeats"``, ``"not above 0"`` or ``"overflow"``.
    """

    condition: str
    channel: str
    statistic: str
    values: Mapping[str, float]
    lowest: str | None = None
    highest: str | None = None
    fold: float | None = None
    reason: str = ""

    def reaches(self, limit: float) -> bool:
        """Return whether the repeats differ ``limit``-fold or more.

        A ratio above 1 that equals ``limit`` but for rounding reaches it: the repeats' means are
        rounded before they are divided (108.4 and 162.6 give 1.4999999999999998). A fold of
        exactly 1.0, equal repeats, is never put down to rounding: equal repeats do not differ,
        so they reach no limit above 1, however close (review fl B1; the limits of
        :class:`~.intensity_settings.IntensityCheckSettings` are above 1). A comparison that
        reaches a limit above 1 therefore names two different repeats.
        """
        if self.fold is None:
            return False
        if self.fold >= limit:
            return True
        return self.fold > 1 and math.isclose(self.fold, limit, rel_tol=ROUNDING)


def compare_repeats(summaries: Iterable[ImageSummary]) -> list[RepeatComparison]:
    """Compare the biological repeats of each condition with each other (contract §7.2).

    One :class:`RepeatComparison` per condition, channel ID and statistic (the median, then the
    high percentile, which shows a stain that covers less than half of the image), in that order;
    none where no image of the condition has finite pixels in the channel. Each repeat's value is
    the mean of its images' values (images without the channel left out), whatever their number.
    No limit is applied: :func:`.checks.intensity_checks` reports the ratios from
    ``repeat_fold_limit``.

    The result does not depend on the order of the summaries or of the images' files: a repeat's
    images are averaged in the order of their values, and a repeat with a NaN image value has the
    value NaN, which has no order, so its comparisons have no ratio (``reason`` ``"overflow"``,
    as for any repeat value past float64; review fl B2).

    Known limitation: means and ratios are computed in float64, also for values below its normal
    range (subnormal, below 2**-1022), where float64 holds fewer significant bits. There a mean
    or a fold may be further from the exact one than :data:`ROUNDING`, so a fold at the limit may
    be judged on either side of it; exact arithmetic is not attempted (review fl B3).
    """
    summaries = sorted(summaries, key=summary_order)
    check_same_percentiles(summaries)
    conditions: dict[str, dict[str, list[ImageSummary]]] = {}
    for summary in summaries:
        repeats = conditions.setdefault(summary.condition, {})
        repeats.setdefault(summary.biological_repeat, []).append(summary)
    return [
        _comparison(condition, channel, statistic, values)
        for condition, repeats in conditions.items()
        for channel in channel_ids([s for members in repeats.values() for s in members])
        for statistic in ("median", "p_high")
        if (values := _repeat_values(repeats, channel, statistic))
    ]


def _comparison(
    condition: str, channel: str, statistic: str, values: dict[str, float]
) -> RepeatComparison:
    """Return the comparison of one condition's repeats, with the reason when no ratio exists."""
    found = partial(RepeatComparison, condition, channel, statistic, values)
    if len(values) < MIN_REPEATS_JUDGED:
        return found(reason=FEW_REPEATS)
    if not all(map(math.isfinite, values.values())):  # first: a NaN has no order
        return found(reason=OVERFLOW)
    low, top = min(values, key=values.__getitem__), max(values, key=values.__getitem__)
    if values[low] == values[top]:
        return found(low, top, 1.0)  # exactly the same, whatever their sign
    if values[low] <= 0:
        return found(low, top, reason=NOT_ABOVE_0)
    with np.errstate(over="ignore"):  # past float64: inf, beyond any limit
        return found(low, top, float(np.float64(values[top]) / np.float64(values[low])))


def _repeat_values(
    repeats: dict[str, list[ImageSummary]], channel: str, statistic: str
) -> dict[str, float]:
    """Return each repeat's mean of its images' ``statistic`` in ``channel``.

    Repeats without the channel are left out. Equal values give that value exactly, not their
    rounded mean (``np.mean([0.1] * 3)`` is 0.10000000000000002; L39), and +0.0 where 0.0 and
    -0.0 meet. Finite values give a finite mean (:func:`.mean`, ca B1); an infinite one gives inf
    or NaN: not assessable. A NaN value gives NaN, wherever it comes among the images. The values
    are averaged in ascending order, so the mean's rounding does not depend on the order of the
    images' files (review fl B2).
    """
    values: dict[str, float] = {}
    for repeat, members in repeats.items():
        found = [v for s in members if (v := summary_value(s, statistic, channel)) is not None]
        if not found:
            continue
        if any(math.isnan(v) for v in found):  # first: a NaN has no order (min, max, sorted)
            values[repeat] = math.nan
            continue
        ordered = sorted(found, key=_total_order)
        if ordered[0] == ordered[-1]:  # exactly that value, unrounded (L39)
            values[repeat] = float(ordered[-1])
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                values[repeat] = float(mean(ordered))
    return values


def _total_order(value: float) -> tuple[float, float]:
    """Order ``value`` (not NaN) with -0.0 before +0.0, so that equal values sort one way."""
    return value, math.copysign(1.0, value)


def channel_ids(summaries: list[ImageSummary]) -> list[str]:
    """Return every channel ID of ``summaries``, sorted."""
    return sorted({channel for s in summaries for channel in s.channels})


def summary_value(summary: ImageSummary, statistic: str, channel: str) -> float | None:
    """Return ``summary``'s value of ``statistic`` for ``channel``; None when absent or blank."""
    if channel not in summary.channels:
        return None
    return getattr(summary, statistic)[summary.channels.index(channel)]
