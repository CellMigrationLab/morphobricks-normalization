"""Messages and suggested actions of the intensity checks (contract §7.2), for :mod:`.checks`."""

from __future__ import annotations

from collections.abc import Mapping

from .issues import (
    IMAGE_OUTLIER_NOT_ASSESSABLE,
    INFO,
    REPEAT_INTENSITY_SHIFT,
    REPEAT_SHIFT_NOT_ASSESSABLE,
    WARNING,
    Issue,
)

OUTLIER_ACTION = (
    "Look at the image: an image far from the others of its biological repeat may be out of "
    "focus, contain debris or bubbles, or have been acquired with other settings. If it is "
    "faulty, remove it from the experiment and run the preprocessing brick again; if the "
    "difference is real, no action is needed."
)
SHIFT_ACTION = (
    "Check whether the biological repeats were prepared or acquired differently (staining, "
    "exposure, laser power, microscope settings). If the same repeat differs in every condition, "
    "the day or the staining is more likely than the treatment. The biological-repeat scope "
    "applies one rescaling per biological repeat, shared by its conditions, which reduces "
    "intensity differences between repeats but does not guarantee they vanish. Exclude a "
    "repeat only for a technical fault you can name, and report it. If the difference is "
    "expected, no action is needed."
)
ZEROSPREAD_ACTION = (
    "No action is needed if the values are expected to be identical (a blank or clamped "
    "channel, or copies of one image). The check needs some spread among the values compared to "
    "judge one of them; look at the images named if one of them could differ."
)
SATURATED_ACTION = (
    "Saturated pixels have lost their true intensity, so intensities in those regions are "
    "underestimated. Check the exposure, gain or laser power, and consider excluding the image "
    "or its saturated regions from intensity measurements."
)
UNASSESSED_ACTION = (
    "Check the image: this channel is empty or holds only NaN or infinite values, so it was not "
    "checked and cannot be normalized from its own pixels. Exclude the image, or fix the channel "
    "in the source data and run the preprocessing brick again."
)
SATURATION_UNKNOWN_ACTION = (
    "No action is needed to continue. To have saturation checked, compute the histograms with "
    "one bin per value (exact histograms: the default for 8- and 16-bit images; for wider pixel "
    "types, planes whose range of values fits in the bin count, with the min-max range), or "
    "check the image's pixels at the type's maximum directly."
)
SPREAD_ACTION = (
    "Check whether the channel is empty or the image is blank. Exclude the image, or normalize "
    "it at the biological-repeat scope, which pools it with the other images of its repeat."
)


def zero_spread_images(where: tuple[str, str, str, str, int], paths: list[str]) -> Issue:
    """Return the note naming the images whose others in the group all have one value."""
    return _unassessed_images(
        where,
        paths,
        "(zero spread): for each, the other images all have the same value (median absolute "
        "deviation and standard deviation both 0), so there is no spread to measure a distance in.",
    )


def overflowing_images(where: tuple[str, str, str, str, int], paths: list[str]) -> Issue:
    """Return the note naming the images whose distance or others' spread overflow (L39)."""
    return _unassessed_images(
        where,
        paths,
        "(overflow): for each, the spread of the other images' values, or its distance from their "
        "median, exceeds the largest float64, so no distance can be measured.",
    )


def _unassessed_images(where: tuple[str, str, str, str, int], paths: list[str], why: str) -> Issue:
    """Return an ``image_outlier_not_assessable`` note naming ``paths``, for the reason ``why``."""
    condition, repeat, channel, name, n = where
    k = len(paths)
    return Issue(
        INFO,
        IMAGE_OUTLIER_NOT_ASSESSABLE,
        f"Condition '{condition}', biological repeat '{repeat}', channel {channel}: whether "
        f"{k} of its {n} images {'is an outlier' if k == 1 else 'are outliers'} in their {name} "
        f"cannot be assessed {why}",
        items=tuple(paths),
        action=ZEROSPREAD_ACTION,
        channel=channel,
    )


FEW_REPEATS = "fewer than 2 biological repeats"
NOT_ABOVE_0 = "not above 0"
OVERFLOW = "overflow"
# Why the repeats of a condition have no ratio (``RepeatComparison.reason``), as the notes say it.


def repeat_shift(
    where: tuple[str, str, str, float],
    values: Mapping[str, float],
    named: tuple[str, str],
    fold: float,
) -> Issue:
    """Return the ``repeat_intensity_shift`` warning of one condition, channel and statistic.

    ``where`` is the condition, channel, statistic and limit; ``values`` each repeat's value;
    ``named`` the dimmest and the brightest repeat.
    """
    condition, channel, name, limit = where
    low, top = named
    every = ", ".join(f"'{repeat}' {number_text(value)}" for repeat, value in values.items())
    return Issue(
        WARNING,
        REPEAT_INTENSITY_SHIFT,
        f"Condition '{condition}', channel {channel}: the {name} differs {fold:.3g}-fold between "
        f"biological repeats, from {number_text(values[low])} in '{low}' to "
        f"{number_text(values[top])} in '{top}' (limit {limit:g}-fold). Each is the mean of its "
        f"images' values: {every}.",
        items=(f"{condition}/{low}", f"{condition}/{top}"),
        action=SHIFT_ACTION,
        channel=channel,
    )


def unmeasured_repeats(
    condition: str, channel: str, name: str, values: Mapping[str, float], reason: str
) -> Issue:
    """Return the note that repeats have no ratio, ``reason`` ``not above 0`` or ``overflow``."""
    why = (
        "the mean of a repeat's images exceeds the largest float64"
        if reason == OVERFLOW
        else "a repeat's value is 0 or negative, and a ratio needs values above 0"
    )
    return Issue(
        INFO,
        REPEAT_SHIFT_NOT_ASSESSABLE,
        f"Condition '{condition}', channel {channel}: whether the {name} differs between the "
        f"{len(values)} biological repeats cannot be assessed ({reason}): {why}.",
        items=tuple(f"{condition}/{repeat}" for repeat in values),
        action=(
            "No action is needed to continue. Compare the repeats' image summaries by eye. Values "
            "of 0 or below are expected after a background subtraction, or where most of an image "
            "is empty."
        ),
        channel=channel,
    )


def few_repeats(condition: str, channel: str, repeats: list[str]) -> Issue:
    """Return the note that only one biological repeat of a condition has ``channel``."""
    return Issue(
        INFO,
        REPEAT_SHIFT_NOT_ASSESSABLE,
        f"Condition '{condition}', channel {channel}: biological repeats cannot be compared "
        f"({FEW_REPEATS}): only '{repeats[0]}' has values in this channel. The images of "
        "one repeat do not count as repeats.",
        items=tuple(f"{condition}/{repeat}" for repeat in repeats),
        action=(
            "No action is needed to continue. With one biological repeat, a difference between "
            "conditions cannot be shown to be reproducible."
        ),
        channel=channel,
    )


def ordinal(q: float) -> str:
    """Return ``q`` as an ordinal: "1st", "2nd", "99.8th" (a suffix after whole numbers only)."""
    text = f"{q:g}"
    if not text.isdigit():
        return f"{text}th"
    number = int(text)
    if number % 100 in (11, 12, 13):
        return f"{text}th"
    return text + {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")


def number_text(value: float) -> str:
    """Return ``value`` with six significant digits, as the messages show values."""
    return f"{value:.6g}"
