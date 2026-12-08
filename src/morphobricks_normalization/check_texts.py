"""Messages and suggested actions of the intensity checks (contract §7.2), for :mod:`.checks`."""

from __future__ import annotations

from .issues import IMAGE_OUTLIER_NOT_ASSESSABLE, INFO, REPEAT_SHIFT_NOT_ASSESSABLE, Issue

OUTLIER_ACTION = (
    "Look at the image: an image far from the others of its biological repeat may be out of "
    "focus, contain debris or bubbles, or have been acquired with other settings. If it is "
    "faulty, remove it from the experiment and run the preprocessing brick again; if the "
    "difference is real, no action is needed."
)
SHIFT_ACTION = (
    "Check whether this biological repeat was prepared or acquired differently from the others "
    "(staining, exposure, laser power, microscope settings). Normalizing at the biological-"
    "repeat scope removes intensity differences between repeats; if the repeat cannot be "
    "compared with the others, exclude it. If the difference is expected, no action is needed."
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


def zero_spread_repeats(condition: str, channel: str, repeats: list[str], value: float) -> Issue:
    """Return the note that every repeat of a condition has the same value (issue #22)."""
    return Issue(
        INFO,
        REPEAT_SHIFT_NOT_ASSESSABLE,
        f"Condition '{condition}', channel {channel}: whether a biological repeat is shifted "
        f"cannot be assessed (zero spread): the {len(repeats)} biological repeats with this "
        f"channel all have the value {number_text(value)} (the mean of their image medians), so "
        "there is no spread to measure a shift in (median absolute deviation and standard "
        "deviation both 0).",
        items=tuple(f"{condition}/{repeat}" for repeat in repeats),
        action=ZEROSPREAD_ACTION,
        channel=channel,
    )


def overflowing_repeats(condition: str, channel: str, repeats: list[str]) -> Issue:
    """Return the note that a condition's repeat values or their spread overflow float64."""
    return Issue(
        INFO,
        REPEAT_SHIFT_NOT_ASSESSABLE,
        f"Condition '{condition}', channel {channel}: whether a biological repeat is shifted "
        f"cannot be assessed (overflow): for the {len(repeats)} biological repeats with this "
        "channel, the mean of a repeat's image medians, the spread of those means or a repeat's "
        "distance from their median exceeds the largest float64, so no deviation can be measured.",
        items=tuple(f"{condition}/{repeat}" for repeat in repeats),
        action=ZEROSPREAD_ACTION,
        channel=channel,
    )


def few_repeats(condition: str, channel: str, repeats: list[str], minimum: int) -> Issue:
    """Return the note that a condition has fewer than ``minimum`` repeats with ``channel``."""
    n = len(repeats)
    return Issue(
        INFO,
        REPEAT_SHIFT_NOT_ASSESSABLE,
        f"Condition '{condition}', channel {channel}: whether a biological repeat is shifted "
        f"cannot be assessed (fewer than {minimum} biological repeats): only {n} biological "
        f"repeat{'s' if n != 1 else ''} of the condition {'have' if n != 1 else 'has'} this "
        "channel. The biological repeat is the unit of replication; the images of one repeat "
        "do not count as repeats.",
        items=tuple(f"{condition}/{repeat}" for repeat in repeats),
        action=(
            "No action is needed to continue. The biological repeats of a condition are compared "
            f"once at least {minimum} of them have the channel; until then, compare the repeats' "
            "image summaries by eye, and acquire more biological repeats if the repeats must be "
            "checked."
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
