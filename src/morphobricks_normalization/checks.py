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
of the values compared with, around their median (:func:`_robust_sd`). An image
is compared with the other images of its group, and a group with fewer than
``min_images`` images is skipped (N53). The repeat check mirrors MorphoCoverage's
rules (commit 3173588; owner decision of 6 December 2026): the biological repeat
is the unit of replication, its value the mean of its images' medians, and a
repeat is judged among all the repeats of its condition (the Hampel identifier
of ``retrospective.inspection.stands_out``), only with at least ``MIN_REPEATS``
(4) repeats having the channel. Each finding is one
:class:`~morphobricks_normalization.issues.Issue` naming the image or repeat,
the channel by its canonical ID (also in ``Issue.channel``), the value and the
group value (N52).

A check that cannot be made is said so, as an ``"info"`` issue, never left
silent (owner decision of 6 December 2026):

``repeat_shift_not_assessable``
    Fewer than ``MIN_REPEATS`` biological repeats of a condition have the
    channel, so no repeat is judged.
``saturation_not_assessable``
    An integer image's saturated fraction is unknown because the pixel type's
    maximum shares a bin with lower values (issue #112). Float images have no
    saturation level and get no note.

Images may have different channels (ADR 0003): a channel is compared only among
the images that have it, by channel ID, never by position in the image, and an
image without the channel is neither compared nor counted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from .dtypes import is_integer
from .intensity_settings import IntensityCheckSettings
from .issues import (
    CHANNEL_WITHOUT_FINITE_PIXELS,
    IMAGE_INTENSITY_OUTLIER,
    INFO,
    NO_INTENSITY_SPREAD,
    REPEAT_INTENSITY_SHIFT,
    REPEAT_SHIFT_NOT_ASSESSABLE,
    SATURATED_IMAGE,
    SATURATION_NOT_ASSESSABLE,
    WARNING,
    Issue,
)
from .normalization import NORMAL_CONSISTENCY
from .summaries import ImageSummary, IncompatibleSummariesError

# Fewest biological repeats with a channel among which a shifted repeat is looked for: with fewer,
# one of the two others sets the spread. MorphoCoverage's INFLUENCE_MIN_FIELDS (commit 3173588,
# retrospective/inspection.py), mirrored here (owner decision of 6 December 2026).
MIN_REPEATS = 4

_OUTLIER_ACTION = (
    "Look at the image: an image far from the others of its biological repeat may be out of "
    "focus, contain debris or bubbles, or have been acquired with other settings. If it is "
    "faulty, remove it from the experiment and run the preprocessing brick again; if the "
    "difference is real, no action is needed."
)
_SHIFT_ACTION = (
    "Check whether this biological repeat was prepared or acquired differently from the others "
    "(staining, exposure, laser power, microscope settings). Normalizing at the biological-"
    "repeat scope removes intensity differences between repeats; if the repeat cannot be "
    "compared with the others, exclude it. If the difference is expected, no action is needed."
)
_FEW_REPEATS_ACTION = (
    f"No action is needed to continue. The biological repeats of a condition are compared once "
    f"at least {MIN_REPEATS} of them have the channel; until then, compare the repeats' image "
    "summaries by eye, and acquire more biological repeats if the repeats must be checked."
)
_SATURATED_ACTION = (
    "Saturated pixels have lost their true intensity, so intensities in those regions are "
    "underestimated. Check the exposure, gain or laser power, and consider excluding the image "
    "or its saturated regions from intensity measurements."
)
_UNASSESSED_ACTION = (
    "Check the image: this channel is empty or holds only NaN or infinite values, so it was not "
    "checked and cannot be normalized from its own pixels. Exclude the image, or fix the channel "
    "in the source data and run the preprocessing brick again."
)
_SATURATION_UNKNOWN_ACTION = (
    "No action is needed to continue. To have saturation checked, compute the histograms with "
    "one bin per value (exact histograms: the default for 8- and 16-bit images; for wider pixel "
    "types, planes whose range of values fits in the bin count, with the min-max range), or "
    "check the image's pixels at the type's maximum directly."
)
_SPREAD_ACTION = (
    "Check whether the channel is empty or the image is blank. Exclude the image, or normalize "
    "it at the biological-repeat scope, which pools it with the other images of its repeat."
)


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
        could not be made, in the same order: conditions and channels with too few
        biological repeats, then images of unknown saturation.
        Empty when nothing is found and every check could be made.
    """
    settings = IntensityCheckSettings() if settings is None else settings
    summaries = sorted(summaries, key=_order)
    _check_same_percentiles(summaries)
    shifts, shift_notes = _repeat_shifts(summaries, settings)
    return [
        *_image_outliers(summaries, settings),
        *shifts,
        *_saturated_images(summaries, settings),
        *_no_spread(summaries),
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
            action=_UNASSESSED_ACTION,
            channel=channel,
        )
        for summary in sorted(summaries, key=_order)
        for channel, median in zip(summary.channels, summary.median, strict=True)
        if median is None
    ]


def _image_outliers(summaries: list[ImageSummary], settings: IntensityCheckSettings) -> list[Issue]:
    """Return an ``image_intensity_outlier`` warning per image, channel and statistic far off.

    Per condition and biological repeat, each image is compared with the other images that have
    the channel.
    """
    groups: dict[tuple[str, str], list[ImageSummary]] = {}
    for summary in summaries:
        groups.setdefault((summary.condition, summary.biological_repeat), []).append(summary)
    found = []
    for (condition, repeat), members in groups.items():
        high = f"{_ordinal(members[0].percentile[1])} percentile"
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
                for (summary, value), comparison in zip(
                    present, _leave_one_out(values, settings.outlier_limit), strict=True
                ):
                    if comparison is None:
                        continue
                    reference, deviation, distance = comparison
                    message = (
                        f"Image {summary.source_relative_path}, channel {channel}: its {name} "
                        f"{_text(value)} is {distance:.3g} robust deviations from "
                        f"{_text(reference)}, the median of the other {len(values) - 1} images of "
                        f"condition '{condition}', biological repeat '{repeat}' (robust "
                        f"deviation {_text(deviation)}; limit {settings.outlier_limit:g})."
                    )
                    issue = Issue(
                        WARNING,
                        IMAGE_INTENSITY_OUTLIER,
                        message,
                        items=(summary.source_relative_path,),
                        action=_OUTLIER_ACTION,
                        channel=channel,
                    )
                    found.append(((summary.source_relative_path, channel, order), issue))
    # Within a group, every finding of one image together, channel by channel.
    keys = {s.source_relative_path: i for i, s in enumerate(summaries)}
    found.sort(key=lambda item: (keys[item[0][0]], *item[0][1:]))
    return [issue for _, issue in found]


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
    than ``MIN_REPEATS`` repeats having the channel, no repeat is judged and one note says so.
    """
    conditions: dict[str, dict[str, list[ImageSummary]]] = {}
    for summary in summaries:
        repeats = conditions.setdefault(summary.condition, {})
        repeats.setdefault(summary.biological_repeat, []).append(summary)
    issues, notes = [], []
    for order, (condition, repeats) in enumerate(conditions.items()):
        channels = _channel_ids([s for members in repeats.values() for s in members])
        for channel in channels:
            values: dict[str, tuple[float, int]] = {}
            for repeat, members in repeats.items():
                medians = [v for s in members if (v := _value(s, "median", channel)) is not None]
                if medians:
                    values[repeat] = (float(np.mean(medians)), len(medians))
            if not values:
                continue  # No image of the condition has finite pixels in it: unchecked_channels.
            if len(values) < MIN_REPEATS:
                notes.append(_few_repeats(condition, channel, list(values)))
                continue
            array = np.array([value for value, _ in values.values()])
            typical = float(np.median(array))
            deviation, from_sd = _robust_sd(array)
            stands_out = np.abs(array - typical) > settings.outlier_limit * deviation
            for (repeat, (value, n)), flagged in zip(values.items(), stands_out, strict=True):
                if not flagged:
                    continue
                scale = (
                    ", the standard deviation of the repeats' values, since their median absolute "
                    "deviation is 0"
                    if from_sd
                    else ""
                )
                message = (
                    f"Biological repeat '{repeat}' of condition '{condition}', channel {channel}: "
                    f"the mean of its {n} image medians, {_text(value)}, is "
                    f"{abs(value - typical) / deviation:.3g} robust deviations from "
                    f"{_text(typical)}, the median of the {len(values)} biological repeats of "
                    f"'{condition}' with this channel, each the mean of its image medians (robust "
                    f"deviation {_text(deviation)}{scale}; limit {settings.outlier_limit:g})."
                )
                issue = Issue(
                    WARNING,
                    REPEAT_INTENSITY_SHIFT,
                    message,
                    items=(f"{condition}/{repeat}",),
                    action=_SHIFT_ACTION,
                    channel=channel,
                )
                issues.append(((order, list(repeats).index(repeat), channel), issue))
    # Condition by condition, repeat by repeat, then channel by channel.
    issues.sort(key=lambda item: item[0])
    return [issue for _, issue in issues], notes


def _few_repeats(condition: str, channel: str, repeats: list[str]) -> Issue:
    """Return the note that a condition has fewer than ``MIN_REPEATS`` repeats with ``channel``."""
    n = len(repeats)
    return Issue(
        INFO,
        REPEAT_SHIFT_NOT_ASSESSABLE,
        f"Condition '{condition}', channel {channel}: whether a biological repeat is shifted "
        f"cannot be assessed (fewer than {MIN_REPEATS} biological repeats): only {n} biological "
        f"repeat{'s' if n != 1 else ''} of the condition {'have' if n != 1 else 'has'} this "
        "channel. The biological repeat is the unit of replication; the images of one repeat "
        "do not count as repeats.",
        items=tuple(f"{condition}/{repeat}" for repeat in repeats),
        action=_FEW_REPEATS_ACTION,
        channel=channel,
    )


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

    return _image_channel_issues(summaries, WARNING, SATURATED_IMAGE, _SATURATED_ACTION, describe)


def _no_spread(summaries: list[ImageSummary]) -> list[Issue]:
    """Return a ``no_intensity_spread`` warning per image channel whose percentiles are equal."""

    def describe(summary: ImageSummary, k: int) -> str | None:
        p_low = summary.p_low[k]
        if p_low is None or p_low != summary.p_high[k]:
            return None
        low, high = (_ordinal(q) for q in summary.percentile)
        return (
            f"Image {summary.source_relative_path}, channel {summary.channels[k]}: its {low} and "
            f"{high} percentiles are both {_text(p_low)}, so this channel has no intensity spread "
            "and cannot be normalized at the fov scope with a percentile method."
        )

    return _image_channel_issues(summaries, WARNING, NO_INTENSITY_SPREAD, _SPREAD_ACTION, describe)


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
        summaries, INFO, SATURATION_NOT_ASSESSABLE, _SATURATION_UNKNOWN_ACTION, describe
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
    where the MAD is no scale at all. A result of 0 means every value is the same.
    """
    values = np.asarray(values, dtype=np.float64)
    deviation = NORMAL_CONSISTENCY * float(np.median(np.abs(values - np.median(values))))
    if deviation > 0:
        return deviation, False
    return (float(np.std(values, ddof=1)) if values.size > 1 else 0.0), True


def _compare(value: float, others: list[float], limit: float) -> tuple[float, float, float] | None:
    """Return ``(reference, robust deviation, distance)`` if ``value`` is beyond ``limit``.

    None when it is within the limit, or the robust deviation is zero.

    The reference is the median of ``others`` and the robust deviation their
    MAD around it times ``NORMAL_CONSISTENCY``.
    """
    values = np.asarray(others, dtype=np.float64)
    reference = float(np.median(values))
    return _beyond(value, reference, float(np.median(np.abs(values - reference))), limit)


def _beyond(
    value: float, reference: float, absolute_deviation: float, limit: float
) -> tuple[float, float, float] | None:
    """:func:`_compare`'s result from the median and the MAD of the others."""
    deviation = NORMAL_CONSISTENCY * absolute_deviation
    if not deviation > 0:
        return None
    distance = abs(value - reference) / deviation
    return (reference, deviation, distance) if distance > limit else None


def _leave_one_out(values: list[float], limit: float) -> list[tuple[float, float, float] | None]:
    """:func:`_compare` of every value with all the others, in O(N log N) (issue #24).

    Each value's reference and MAD are read from the sorted values (and the sorted
    absolute deviations) with that value left out: the same elements and the same
    float operations as ``np.median`` of the others, so the result is identical.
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
    return [
        _beyond(value, float(reference[i]), float(absolute_deviation[i]), limit)
        for i, value in enumerate(values)
    ]


def _medians_without(values: np.ndarray, left_out: np.ndarray) -> np.ndarray:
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


def _channel_ids(summaries: list[ImageSummary]) -> list[str]:
    """Every channel ID of ``summaries``, sorted."""
    return sorted({channel for s in summaries for channel in s.channels})


def _value(summary: ImageSummary, statistic: str, channel: str) -> float | None:
    """``summary``'s value of ``statistic`` for ``channel``; None when absent or blank."""
    if channel not in summary.channels:
        return None
    return getattr(summary, statistic)[summary.channels.index(channel)]


def _check_same_percentiles(summaries: list[ImageSummary]) -> None:
    """Refuse summaries computed with different percentile definitions (issue #55)."""
    by_definition: dict[tuple[float, float], list[str]] = {}
    for s in summaries:
        by_definition.setdefault(tuple(s.percentile), []).append(s.source_relative_path)
    if len(by_definition) > 1:
        parts = []
        for (low, high), names in sorted(by_definition.items()):
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
            parts.append(f"percentiles ({low:g}, {high:g}): {shown}")
        raise IncompatibleSummariesError(
            f"These images have summaries with different percentile definitions "
            f"({'; '.join(parts)}). Values at different percentiles are different measurements and "
            "cannot be compared. Summarize every "
            "image with one percentile pair, with image_summaries(records, percentile=...)."
        )


def _order(summary: ImageSummary) -> tuple[str, ...]:
    # The order of image_summaries: labels from the top down, then the path.
    return (
        summary.condition,
        summary.biological_repeat,
        summary.technical_repeat,
        summary.source_relative_path,
    )


def _ordinal(q: float) -> str:
    # "1st", "2nd", "99.8th": a suffix after the last digit of whole numbers only.
    text = f"{q:g}"
    if not text.isdigit():
        return f"{text}th"
    number = int(text)
    if number % 100 in (11, 12, 13):
        return f"{text}th"
    return text + {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")


def _text(value: float) -> str:
    return f"{value:.6g}"
