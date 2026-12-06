"""Intensity checks on per-image summaries (contract §7.2, N38).

Four warnings, computed from :class:`~morphobricks_normalization.summaries.ImageSummary`
objects alone:

``image_intensity_outlier``
    An image's median or high percentile in a channel is far from the other
    images of its condition and biological repeat.
``repeat_intensity_shift``
    The median of a biological repeat's image medians is far from the image
    medians of the other repeats of its condition.
``saturated_image``
    Too many pixels at the pixel type's maximum.
``no_intensity_spread``
    The low and high percentiles are equal.

Images are compared only within one condition, so a treatment effect is never
reported. "Far" is measured in robust deviations, ``MAD × 1.482602218505602``
of the values compared with, around their median; a zero robust deviation
(identical values) skips the comparison instead of firing. A comparison with
fewer than ``min_images`` values is skipped (N53). Each finding is one
:class:`~morphobricks_normalization.issues.Issue` naming the image or repeat,
the channel by its canonical ID (also in ``Issue.channel``), the value and the
group value (N52).

A check that cannot be made is said so, as an ``"info"`` issue, never left
silent (owner decision of 6 December 2026):

``saturation_not_assessable``
    An integer image's saturated fraction is unknown because the pixel type's
    maximum shares a bin with lower values (issue #112). Float images have no
    saturation level and get no note.

Images may have different channels (ADR 0003): a channel is compared only among
the images that have it, by channel ID, never by position in the image, and an
image without the channel is neither compared nor counted.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._version import __version__
from .dtypes import is_integer
from .float_text import positive_zero
from .issues import (
    CHANNEL_WITHOUT_FINITE_PIXELS,
    IMAGE_INTENSITY_OUTLIER,
    INFO,
    NO_INTENSITY_SPREAD,
    REPEAT_INTENSITY_SHIFT,
    SATURATED_IMAGE,
    SATURATION_NOT_ASSESSABLE,
    WARNING,
    Issue,
)
from .normalization import NORMAL_CONSISTENCY
from .parameter_checks import checked_number
from .summaries import ImageSummary, IncompatibleSummariesError

_KEYS = ("library_version", "outlier_limit", "saturation_limit", "min_images")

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


@dataclass(frozen=True)
class IntensityCheckSettings:
    """Limits of the intensity checks (contract §7.2, N51).

    Attributes
    ----------
    outlier_limit
        Robust deviations beyond which an image or biological repeat is
        reported; default 3.0.
    saturation_limit
        Fraction of saturated pixels above which an image is reported, from 0
        (any saturated pixel) to below 1; default 0.01.
    min_images
        Fewest values a comparison needs: the images of a condition and
        biological repeat for the outlier check, the images of the other
        repeats for the repeat check; default 5 (**Provisional**, plan §13).

    Raises
    ------
    ValueError
        For a limit outside its range.
    """

    outlier_limit: float = 3.0
    saturation_limit: float = 0.01
    min_images: int = 5

    def __post_init__(self) -> None:
        outlier_limit = checked_number(self.outlier_limit, "outlier_limit")
        if not outlier_limit > 0:
            raise ValueError(
                f"outlier_limit must be a positive number of robust deviations; got "
                f"{self.outlier_limit!r}."
            )
        saturation_limit = checked_number(self.saturation_limit, "saturation_limit")
        if not 0 <= saturation_limit < 1:
            raise ValueError(
                "saturation_limit must be a fraction of the pixels, at least 0 and below 1 "
                f"(0.01 is 1 %); got {self.saturation_limit!r}."
            )
        min_images = self.min_images
        if isinstance(min_images, bool) or not isinstance(min_images, (int, np.integer)):
            raise ValueError(f"min_images must be a whole number; got {min_images!r}.")
        if min_images < 2:
            raise ValueError(
                f"min_images must be at least 2, since an image is compared with the others; "
                f"got {min_images}."
            )
        object.__setattr__(self, "outlier_limit", outlier_limit)
        object.__setattr__(self, "saturation_limit", saturation_limit)
        object.__setattr__(self, "min_images", int(min_images))

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible limits, for the calling brick's run configuration (``-0.0`` as 0.0)."""
        return {
            "library_version": __version__,
            "outlier_limit": self.outlier_limit,
            "saturation_limit": positive_zero(self.saturation_limit),
            "min_images": self.min_images,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IntensityCheckSettings:
        """Read limits written by :meth:`to_dict`; missing keys take their defaults.

        ``library_version`` is the version that wrote the limits and is not checked.

        Raises
        ------
        ValueError
            For an unknown key, or a value outside its range.
        """
        unknown = sorted(set(data) - set(_KEYS))
        if unknown:
            raise ValueError(
                f"Unknown intensity check setting(s): {', '.join(unknown)}. Known settings: "
                f"{', '.join(_KEYS)}. Check the spelling in the run configuration."
            )
        return cls(**{key: data[key] for key in _KEYS[1:] if key in data})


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
        could not be made, in the same order: images of unknown saturation.
        Empty when nothing is found and every check could be made.
    """
    settings = IntensityCheckSettings() if settings is None else settings
    summaries = sorted(summaries, key=_order)
    _check_same_percentiles(summaries)
    return [
        *_image_outliers(summaries, settings),
        *_repeat_shifts(summaries, settings),
        *_saturated_images(summaries, settings),
        *_no_spread(summaries),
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


def _repeat_shifts(summaries: list[ImageSummary], settings: IntensityCheckSettings) -> list[Issue]:
    """Return a ``repeat_intensity_shift`` warning per repeat and channel ID far from the rest.

    Per condition, each channel is compared among the images that have it.
    """
    conditions: dict[str, dict[str, list[ImageSummary]]] = {}
    for summary in summaries:
        repeats = conditions.setdefault(summary.condition, {})
        repeats.setdefault(summary.biological_repeat, []).append(summary)
    issues = []
    for condition, repeats in conditions.items():
        if len(repeats) < 2:
            continue
        for repeat in repeats:
            for channel in _channel_ids([s for members in repeats.values() for s in members]):
                medians = {
                    label: [
                        value
                        for s in members
                        if (value := _value(s, "median", channel)) is not None
                    ]
                    for label, members in repeats.items()
                }
                own = medians[repeat]
                others = [v for label, values in medians.items() if label != repeat for v in values]
                if not own or len(others) < settings.min_images:
                    continue
                value = float(np.median(own))
                comparison = _compare(value, others, settings.outlier_limit)
                if comparison is None:
                    continue
                reference, deviation, distance = comparison
                message = (
                    f"Biological repeat '{repeat}' of condition '{condition}', channel "
                    f"{channel}: the median of its {len(own)} image medians, {_text(value)}, is "
                    f"{distance:.3g} robust deviations from {_text(reference)}, the median of "
                    f"the {len(others)} image medians of the other biological repeats of "
                    f"'{condition}' (robust deviation {_text(deviation)}; limit "
                    f"{settings.outlier_limit:g})."
                )
                issues.append(
                    Issue(
                        WARNING,
                        REPEAT_INTENSITY_SHIFT,
                        message,
                        items=(f"{condition}/{repeat}",),
                        action=_SHIFT_ACTION,
                        channel=channel,
                    )
                )
    return issues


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
