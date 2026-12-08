"""Intensity checks on per-image summaries (contract §7.2, N38).

Four warnings, computed from :class:`~morphobricks_normalization.summaries.ImageSummary`
objects alone:

``image_intensity_outlier``
    An image's median or high percentile in a channel is far from the other
    images of its condition and biological repeat.
``repeat_intensity_shift``
    A biological repeat's value (the mean of its image medians) stands out from
    the values of all the repeats of its condition (issue #21).
``saturated_image``
    Too many pixels at the pixel type's maximum.
``no_intensity_spread``
    The low and high percentiles are equal.

Images are compared only within one condition, so a treatment effect is never
reported. "Far" is measured in robust deviations, ``MAD × 1.482602218505602``
of the values compared with, around their median, and their standard deviation
(``ddof=1``) where the MAD is 0 (:func:`_robust_sd`, issue #22). An image
is compared with the other images of its group, and a group with fewer than
``min_images`` images is skipped (N53). The repeat check mirrors MorphoCoverage's
rules (commit 3173588; owner decision of 6 December 2026): the biological repeat
is the unit of replication, its value the mean of its images' medians, and a
repeat is judged among all the repeats of its condition (the Hampel identifier
of ``retrospective.inspection.stands_out``), only with at least ``MIN_REPEATS_JUDGED``
(4) repeats having the channel. Each finding is one
:class:`~morphobricks_normalization.issues.Issue` naming the image or repeat,
the channel by its canonical ID (also in ``Issue.channel``), the value and the
group value (N52).

A check that cannot be made is said so, as an ``"info"`` issue, never left
silent (owner decision of 6 December 2026):

``image_outlier_not_assessable``
    The other images of a group all have the same value (MAD and SD 0), so an
    image cannot be judged; no scale is invented (issue #22).
``repeat_shift_not_assessable``
    Fewer than ``MIN_REPEATS_JUDGED`` biological repeats of a condition have the
    channel, or all have the same value, so no repeat is judged.
``saturation_not_assessable``
    An integer image's saturated fraction is unknown because the pixel type's
    maximum shares a bin with lower values (issue #112). Float images have no
    saturation level and get no note.

Images may have different channels (ADR 0003): a channel is compared only among
the images that have it, by channel ID, never by position in the image, and an
image without the channel is neither compared nor counted.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from functools import partial
from typing import NamedTuple

import numpy as np

from .check_texts import (
    OUTLIER_ACTION,
    SATURATED_ACTION,
    SATURATION_UNKNOWN_ACTION,
    SPREAD_ACTION,
    UNASSESSED_ACTION,
    few_repeats,
    number_text,
    ordinal,
    overflowing_images,
    overflowing_repeat_gaps,
    overflowing_repeats,
    repeat_shift,
    zero_spread_images,
    zero_spread_repeats,
)
from .dtypes import is_integer
from .intensity_settings import IntensityCheckSettings
from .issues import (
    CHANNEL_WITHOUT_FINITE_PIXELS,
    IMAGE_INTENSITY_OUTLIER,
    INFO,
    NO_INTENSITY_SPREAD,
    SATURATED_IMAGE,
    SATURATION_NOT_ASSESSABLE,
    WARNING,
    Issue,
)
from .normalization import NORMAL_CONSISTENCY
from .stable_spread import LOST, exact_comparison, mad_lost, mean, needs_exact
from .stable_spread import median as _median
from .stable_spread import medians_without as _medians_without
from .summaries import ImageSummary, check_same_percentiles, summary_order

# Fewest biological repeats with a channel among which a shifted repeat is looked for: with fewer,
# one of the two others sets the spread. MorphoCoverage's INFLUENCE_MIN_FIELDS (commit 3173588,
# retrospective/inspection.py), mirrored here (owner decision of 6 December 2026).
MIN_REPEATS_JUDGED = 4


def intensity_checks(
    summaries: Iterable[ImageSummary], settings: IntensityCheckSettings | None = None
) -> list[Issue]:
    """Return the warnings of contract §7.2 for the images of ``summaries``.

    Parameters
    ----------
    summaries
        One summary per image, from
        :func:`~morphobricks_normalization.summaries.image_summaries`.
    settings
        The limits; None uses the defaults.

    Returns
    -------
    list of Issue
        One per finding, in this order: image outliers, repeat shifts, saturated
        images, images without spread; each sorted by condition, biological
        repeat, image and channel. Then the ``"info"`` issues of the checks that
        could not be made, in the same order: images and repeats whose comparison has
        zero spread, conditions and channels with too few biological repeats, then
        images of unknown saturation.
        Empty when nothing is found and every check could be made.
    """
    settings = IntensityCheckSettings() if settings is None else settings
    summaries = sorted(summaries, key=summary_order)
    check_same_percentiles(summaries)
    outliers, outlier_notes = _image_outliers(summaries, settings)
    shifts, shift_notes = _repeat_shifts(summaries, settings)
    return [
        *outliers,
        *shifts,
        *_saturated_images(summaries, settings),
        *_no_spread(summaries),
        *outlier_notes,
        *shift_notes,
        *_saturation_not_assessable(summaries),
    ]


def unchecked_channels(summaries: Iterable[ImageSummary]) -> list[Issue]:
    """Return a ``channel_without_finite_pixels`` warning per image channel that was not checked.

    A channel without finite pixels (all NaN or infinite) has blank summaries,
    so :func:`intensity_checks` cannot check it and stays silent about it; this
    names it instead, so that silence is not read as a healthy channel (issue
    #57). It is separate from :func:`intensity_checks`, whose four codes the
    calling bricks list.

    Parameters
    ----------
    summaries
        One summary per image, from
        :func:`~morphobricks_normalization.summaries.image_summaries`.

    Returns
    -------
    list of Issue
        One per image and channel without finite pixels, sorted by condition,
        biological repeat, image and channel; ``Issue.channel`` is set.
    """
    return [
        Issue(
            WARNING,
            CHANNEL_WITHOUT_FINITE_PIXELS,
            f"Image {summary.source_relative_path}, channel {channel}: it has no finite pixels "
            "(every value is NaN or infinite), so its intensities were not checked.",
            items=(summary.source_relative_path,),
            action=UNASSESSED_ACTION,
            channel=channel,
        )
        for summary in sorted(summaries, key=summary_order)
        for channel, median in zip(summary.channels, summary.median, strict=True)
        if median is None
    ]


def _image_outliers(
    summaries: list[ImageSummary], settings: IntensityCheckSettings
) -> tuple[list[Issue], list[Issue]]:
    """Return the ``image_intensity_outlier`` warnings and ``image_outlier_not_assessable`` notes.

    Per condition and biological repeat, each image is compared with the other images that have
    the channel. Images whose others all have one value are named in one note per group,
    channel and statistic (issue #22).
    """
    groups: dict[tuple[str, str], list[ImageSummary]] = {}
    for summary in summaries:
        groups.setdefault((summary.condition, summary.biological_repeat), []).append(summary)
    found, notes = [], []
    for (condition, repeat), members in groups.items():
        high = f"{ordinal(members[0].percentile[1])} percentile"
        for channel in _channel_ids(members):
            for order, (statistic, name) in enumerate(
                (("median", "median intensity"), ("p_high", high))
            ):
                present = [
                    (s, value)
                    for s in members
                    if (value := _value(s, statistic, channel)) is not None
                ]
                if len(present) < settings.min_images:
                    continue
                values = [value for _, value in present]
                where = (condition, repeat, channel, name, len(values))
                unassessed: dict[str, list[str]] = {
                    _ZERO_SPREAD: [],
                    _OVERFLOW: [],
                }
                for (summary, value), comparison in zip(
                    present, _leave_one_out(values, settings.outlier_limit), strict=True
                ):
                    if isinstance(comparison, str):
                        unassessed[comparison].append(summary.source_relative_path)
                    elif comparison is not None:
                        issue = _outlier(summary, value, comparison, where, settings)
                        found.append(((summary.source_relative_path, channel, order), issue))
                if unassessed[_ZERO_SPREAD]:
                    notes.append(zero_spread_images(where, unassessed[_ZERO_SPREAD]))
                if unassessed[_OVERFLOW]:
                    notes.append(overflowing_images(where, unassessed[_OVERFLOW]))
    # Within a group, every finding of one image together, channel by channel.
    keys = {s.source_relative_path: i for i, s in enumerate(summaries)}
    found.sort(key=lambda item: (keys[item[0][0]], *item[0][1:]))
    return [issue for _, issue in found], notes


def _outlier(
    summary: ImageSummary,
    value: float,
    comparison: _Beyond,
    where: tuple[str, str, str, str, int],
    settings: IntensityCheckSettings,
) -> Issue:
    """Return the ``image_intensity_outlier`` warning of one image, channel and statistic."""
    condition, repeat, channel, name, n = where
    scale = (
        ", the standard deviation of the others, since their median absolute deviation is 0"
        if comparison.from_sd
        else ""
    )
    message = (
        f"Image {summary.source_relative_path}, channel {channel}: its {name} "
        f"{number_text(value)} is {comparison.distance:.3g} robust deviations from "
        f"{number_text(comparison.reference)}, the median of the other {n - 1} images of "
        f"condition '{condition}', biological repeat '{repeat}' (robust "
        f"deviation {comparison.deviation_text or number_text(comparison.deviation)}{scale}; "
        f"limit {settings.outlier_limit:g})."
    )
    return Issue(
        WARNING,
        IMAGE_INTENSITY_OUTLIER,
        message,
        items=(summary.source_relative_path,),
        action=OUTLIER_ACTION,
        channel=channel,
    )


def _repeat_values(
    repeats: dict[str, list[ImageSummary]], channel: str
) -> dict[str, tuple[float, int]]:
    """Return each repeat's mean of its image medians in ``channel`` and its image count.

    Repeats without the channel are left out. Equal medians give that median exactly, not their
    rounded mean (``np.mean([0.1] * 3)`` is 0.10000000000000002; L39). Finite medians give a finite
    mean (:func:`.mean`, ca B1); an inf median inf or NaN: not assessable (:func:`_repeat_shifts`).
    """
    values: dict[str, tuple[float, int]] = {}
    for repeat, members in repeats.items():
        medians = [v for s in members if (v := _value(s, "median", channel)) is not None]
        if medians and min(medians) == max(medians):  # exactly that value, unrounded (L39)
            values[repeat] = (float(medians[0]), len(medians))
        elif medians:
            with np.errstate(over="ignore"):
                values[repeat] = (mean(medians), len(medians))
    return values


def _repeat_shifts(
    summaries: list[ImageSummary], settings: IntensityCheckSettings
) -> tuple[list[Issue], list[Issue]]:
    """Return the ``repeat_intensity_shift`` warnings and the ``repeat_shift_not_assessable`` notes.

    The biological repeat is the unit of replication (MorphoCoverage commit 3173588,
    ``sampling_unit/contrast_repeats.py``): per condition and channel ID, each repeat's value is
    the mean of its images' medians (images without the channel left out), and a repeat is
    reported when its value stands out from all the repeats' values of the condition, as
    MorphoCoverage's ``retrospective.inspection.stands_out`` judges it: more than
    ``outlier_limit`` times their robust SD (:func:`_robust_sd`) from their median. With fewer
    than ``MIN_REPEATS_JUDGED`` repeats having the channel, no repeat is judged and one note says
    so.
    """
    conditions: dict[str, dict[str, list[ImageSummary]]] = {}
    for summary in summaries:
        repeats = conditions.setdefault(summary.condition, {})
        repeats.setdefault(summary.biological_repeat, []).append(summary)
    issues, notes = [], []
    for order, (condition, repeats) in enumerate(conditions.items()):
        channels = _channel_ids([s for members in repeats.values() for s in members])
        for channel in channels:
            values = _repeat_values(repeats, channel)
            if not values:
                continue  # No image of the condition has finite pixels in it: unchecked_channels.
            if len(values) < MIN_REPEATS_JUDGED:
                notes.append(few_repeats(condition, channel, list(values), MIN_REPEATS_JUDGED))
                continue
            array = np.array([value for value, _ in values.values()])
            with np.errstate(over="ignore", invalid="ignore"):
                deviation, from_sd = _robust_sd(array)
            if not (np.isfinite(array).all() and np.isfinite(deviation)):
                notes.append(overflowing_repeats(condition, channel, list(values)))
                continue
            if deviation == 0:  # every value exactly the same (:func:`_robust_sd`)
                notes.append(zero_spread_repeats(condition, channel, list(values), array[0]))
                continue
            typical = _median(array)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                gaps = np.abs(array - typical)
                distances = gaps / deviation
            # A difference past float64 makes only that repeat not assessable; the others are
            # judged (ChatGPT bt B1). An overflowing ratio of a finite gap is still flagged.
            unassessable = [r for r, gap in zip(values, gaps, strict=True) if not np.isfinite(gap)]
            if unassessable:
                notes.append(
                    overflowing_repeat_gaps(
                        condition, channel, unassessable, len(values), number_text(typical)
                    )
                )
            stands_out = np.isfinite(gaps) & (distances > settings.outlier_limit)
            below_normal = needs_exact(deviation, partial(np.asarray, array), NORMAL_CONSISTENCY)
            for (repeat, (value, n)), flagged in zip(values.items(), stands_out, strict=True):
                exact = None  # a deviation below float64's normal range: judged exactly (bz, ca)
                if below_normal and math.isfinite(abs(value - typical)):
                    exact = exact_comparison(
                        value, array, settings.outlier_limit, NORMAL_CONSISTENCY
                    )
                    flagged = exact.beyond
                if not flagged:
                    continue
                where = (condition, channel, len(values), settings.outlier_limit)
                issue = repeat_shift(where, repeat, value, n, typical, deviation, from_sd, exact)
                issues.append(((order, list(repeats).index(repeat), channel), issue))
    # Condition by condition, repeat by repeat, then channel by channel.
    issues.sort(key=lambda item: item[0])
    return [issue for _, issue in issues], notes


def _saturated_images(
    summaries: list[ImageSummary], settings: IntensityCheckSettings
) -> list[Issue]:
    """Return a ``saturated_image`` warning per image channel above ``saturation_limit``."""

    def describe(summary: ImageSummary, k: int) -> str | None:
        fraction = summary.saturated_fraction[k]
        if fraction is None or not fraction > settings.saturation_limit:
            return None
        return (
            f"Image {summary.source_relative_path}, channel {summary.channels[k]}: "
            f"{100 * fraction:.3g} % of its pixels are at the maximum of its pixel type, "
            f"{np.iinfo(summary.dtype).max} ({summary.dtype}), above the limit of "
            f"{100 * settings.saturation_limit:g} %."
        )

    return _image_channel_issues(summaries, WARNING, SATURATED_IMAGE, SATURATED_ACTION, describe)


def _no_spread(summaries: list[ImageSummary]) -> list[Issue]:
    """Return a ``no_intensity_spread`` warning per image channel whose percentiles are equal."""

    def describe(summary: ImageSummary, k: int) -> str | None:
        p_low = summary.p_low[k]
        if p_low is None or p_low != summary.p_high[k]:
            return None
        low, high = (ordinal(q) for q in summary.percentile)
        return (
            f"Image {summary.source_relative_path}, channel {summary.channels[k]}: its {low} and "
            f"{high} percentiles are both {number_text(p_low)}, so this channel has no "
            "intensity spread "
            "and cannot be normalized at the fov scope with a percentile method."
        )

    return _image_channel_issues(summaries, WARNING, NO_INTENSITY_SPREAD, SPREAD_ACTION, describe)


def _saturation_not_assessable(summaries: list[ImageSummary]) -> list[Issue]:
    """Return a ``saturation_not_assessable`` note per integer image channel of unknown saturation.

    The saturated fraction of an integer image is None when its maximum shares a bin with
    lower values (issue #112); a channel without finite pixels is named by
    :func:`unchecked_channels` instead, and float images have no saturation level.
    """

    def describe(summary: ImageSummary, k: int) -> str | None:
        if not is_integer(summary.dtype) or summary.median[k] is None:
            return None
        if summary.saturated_fraction[k] is not None:
            return None
        return (
            f"Image {summary.source_relative_path}, channel {summary.channels[k]}: saturation "
            "cannot be assessed from this histogram, because the maximum of its pixel type, "
            f"{np.iinfo(summary.dtype).max} ({summary.dtype}), shares a bin (or a robust-range "
            "tail) with lower values, so how many pixels are at it is not known. Exact "
            "histograms (one bin per value) make it assessable."
        )

    return _image_channel_issues(
        summaries, INFO, SATURATION_NOT_ASSESSABLE, SATURATION_UNKNOWN_ACTION, describe
    )


def _image_channel_issues(
    summaries: list[ImageSummary],
    severity: str,
    code: str,
    action: str,
    describe: Callable[[ImageSummary, int], str | None],
) -> list[Issue]:
    """Return one issue per image and channel index ``k`` that ``describe`` gives a message for."""
    return [
        Issue(
            severity,
            code,
            message,
            items=(summary.source_relative_path,),
            action=action,
            channel=channel,
        )
        for summary in summaries
        for k, channel in enumerate(summary.channels)
        if (message := describe(summary, k)) is not None
    ]


def _robust_sd(values: np.ndarray) -> tuple[float, bool]:
    """Return the robust SD of ``values`` under the "detector" rule, and whether the SD gave it.

    ``NORMAL_CONSISTENCY`` (1.482602218505602) times the median absolute deviation around the
    median; where that is 0 (most values tied), the standard deviation (``ddof=1``; 0 for a
    single value). Mirrors ``robust_sd(values, "detector")`` of MorphoCoverage commit 3173588,
    ``src/morphocoverage/_robust_sd.py`` (owner decision of 6 December 2026), without importing
    MorphoCoverage, which is downstream of this brick (ADR 0004). A rule shared by two bricks:
    it should later move to one shared home named by MorphoBricks-Spec.

    A ratio to the SD would hide the value to flag (it inflates the SD), so the SD is used only
    where the MAD is no scale at all. A result of 0 means every value is exactly the same: that
    is tested first, before any median or spread arithmetic (L39, ChatGPT bt B1), where
    MorphoCoverage's rule takes the SD of the rounded mean. The median and MAD of finite values
    are recomputed on the values divided by 4 (exact) where float64 would overflow
    (:func:`_median`), and the SD is computed on the values scaled by a power of two
    (:func:`_sample_sd`), so a tiny or huge finite spread is never 0 or infinite by rounding. An
    SD that float64 still rounds to 0 (of [0] * 15 + [2**-1074]) is ``LOST`` (ChatGPT bz B1), and
    so is a MAD of 0 that is only float64's rounding (:func:`.stable_spread.mad_lost`).
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2 or values.min() == values.max():
        # Exactly equal values (L39): np.std of 0.1 repeated 3, 6 or 7 times is about 1.5e-17
        # from its rounded mean, a scale that would judge rounding. Exactly 0 instead.
        return 0.0, True
    centre = _median(values)
    with np.errstate(over="ignore", invalid="ignore"):
        mad = float(np.median(np.abs(values - centre)))
        if not math.isfinite(mad) and math.isfinite(centre) and np.isfinite(values).all():
            # Differences past float64 (ChatGPT bt B1): a quarter of each, exactly, then back.
            quarter = float(np.median(np.abs(values * 0.25 - centre * 0.25)))
            mad = float(np.float64(quarter) * 4)
    deviation = NORMAL_CONSISTENCY * mad
    if deviation > 0:
        return deviation, False
    if mad_lost(values, centre):  # the exact MAD may be > 0: judged exactly (review of #140)
        return LOST, False
    sd = _sample_sd(values)
    return (LOST if sd == 0 else sd), True  # values not all equal: never 0 (ChatGPT bz B1)


def _sample_sd(values: np.ndarray) -> float:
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


# A comparison whose robust deviation is 0: every value compared with is the same (issue #22).
_ZERO_SPREAD = "zero spread"
# A comparison whose robust deviation or distance is past float64 (or NaN): not assessable (L39).
_OVERFLOW = "overflow"


class _Beyond(NamedTuple):
    """A value beyond the limit: the reference, the robust deviation, the distance in it."""

    reference: float
    deviation: float
    distance: float
    from_sd: bool  # the SD stood in for a MAD of 0 (:func:`_robust_sd`)
    deviation_text: str = ""  # an exact deviation below float64's normal range (bz B1)


def _compare(value: float, others: list[float], limit: float) -> _Beyond | str | None:
    """Return :class:`_Beyond` if ``value`` is more than ``limit`` robust deviations off.

    The reference is the median of ``others`` and the robust deviation their
    :func:`_robust_sd` (the SD where their MAD is 0, issue #22). ``_ZERO_SPREAD`` when that
    is 0 too (all others equal): no distance can be measured, and no scale is invented. None
    when ``value`` is within the limit, or the deviation is not a number.
    """
    values = np.asarray(others, dtype=np.float64)
    return _beyond(value, _median(values), *_robust_sd(values), limit, lambda: values)


def _beyond(
    value: float,
    reference: float,
    deviation: float,
    from_sd: bool,
    limit: float,
    others: Callable[[], np.ndarray],
) -> _Beyond | str | None:
    """:func:`_compare`'s result from the median and the robust deviation of the others.

    A deviation below float64's normal range is judged exactly on ``others()`` (bz B1).
    """
    if deviation == 0:
        return _ZERO_SPREAD
    with np.errstate(over="ignore", invalid="ignore"):
        gap = abs(value - reference)
        distance = gap / deviation
    if not (math.isfinite(deviation) and math.isfinite(gap)):
        return _OVERFLOW  # a scale or difference past float64 (L39): said, never silent
    if needs_exact(deviation, others, NORMAL_CONSISTENCY):
        exact = exact_comparison(value, others(), limit, NORMAL_CONSISTENCY)
        found = _Beyond(reference, deviation, exact.distance, exact.from_sd, exact.deviation_text)
        return found if exact.beyond else None
    return _Beyond(reference, deviation, distance, from_sd) if distance > limit else None


def _leave_one_out(values: list[float], limit: float) -> list[_Beyond | str | None]:
    """:func:`_compare` of every value with all the others; past float64 is said (L39)."""
    with np.errstate(over="ignore", invalid="ignore"):
        return _leave_one_out_sorted(values, limit)


def _leave_one_out_sorted(values: list[float], limit: float) -> list[_Beyond | str | None]:
    """:func:`_compare` of every value with all the others, in O(N log N) (issue #24).

    Each value's reference and MAD are read from the sorted values (and the sorted
    absolute deviations) with that value left out: the same elements and the same
    float operations as ``np.median`` of the others, so the result is identical.
    Where that MAD is 0, the others' SD is computed directly (:func:`_robust_sd`).
    Values that are not all finite, or that hold -0.0 (``np.median`` may return
    either zero), take the direct route.
    """
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all() or (np.signbit(array) & (array == 0)).any():
        return [
            _compare(value, values[:index] + values[index + 1 :], limit)
            for index, value in enumerate(values)
        ]
    reference = _medians_without(array, np.arange(array.size))
    absolute_deviation = np.empty(array.size)
    for centre in np.unique(reference):
        members = np.flatnonzero(reference == centre)
        absolute_deviation[members] = _medians_without(np.abs(array - centre), members)
    if not (np.isfinite(reference).all() and np.isfinite(absolute_deviation).all()):
        # A median or deviation past float64 (ChatGPT bt B1): the direct route's stable median.
        return [
            _compare(value, values[:index] + values[index + 1 :], limit)
            for index, value in enumerate(values)
        ]
    found = []
    for i, value in enumerate(values):
        deviation, from_sd = NORMAL_CONSISTENCY * float(absolute_deviation[i]), False
        if not deviation > 0:
            deviation, from_sd = _robust_sd(np.delete(array, i))
        others = partial(np.delete, array, i)
        found.append(_beyond(value, float(reference[i]), deviation, from_sd, limit, others))
    return found


def _channel_ids(summaries: list[ImageSummary]) -> list[str]:
    """Every channel ID of ``summaries``, sorted."""
    return sorted({channel for s in summaries for channel in s.channels})


def _value(summary: ImageSummary, statistic: str, channel: str) -> float | None:
    """``summary``'s value of ``statistic`` for ``channel``; None when absent or blank."""
    if channel not in summary.channels:
        return None
    return getattr(summary, statistic)[summary.channels.index(channel)]
