"""Messages and suggested actions of the intensity checks (contract §7.2), for :mod:`.checks`."""

from __future__ import annotations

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
# The smallest normal float64, 2**-1022, as the notes write it.
_TINY_TEXT = "2.22507e-308"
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


def imprecise_spread_images(where: tuple[str, str, str, str, int], paths: list[str]) -> Issue:
    """Return the note naming the images whose others' non-zero spread float64 cannot hold."""
    return _unassessed_images(
        where,
        paths,
        "(spread below float64 precision): for each, the other images' values are not all "
        f"equal, but their robust deviation is below the smallest normal float64 ({_TINY_TEXT}), "
        "where float64 rounds it to 0 or to a few multiples of 4.94066e-324, so no distance can "
        "be measured in it.",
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
        "channel, the mean of a repeat's image medians or the spread of those means exceeds the "
        "largest float64, so no deviation can be measured.",
        items=tuple(f"{condition}/{repeat}" for repeat in repeats),
        action=ZEROSPREAD_ACTION,
        channel=channel,
    )


def repeat_shift(
    where: tuple[str, str, int, float],
    repeat: str,
    value: float,
    n: int,
    typical: float,
    deviation: float,
    from_sd: bool,
) -> Issue:
    """Return the ``repeat_intensity_shift`` warning of one repeat.

    ``where`` is the condition, channel, number of repeats and limit; ``n`` the repeat's image
    count; ``typical`` the median of the repeats' values.
    """
    condition, channel, count, limit = where
    scale = (
        ", the standard deviation of the repeats' values, since their median absolute deviation "
        "is 0"
        if from_sd
        else ""
    )
    return Issue(
        WARNING,
        REPEAT_INTENSITY_SHIFT,
        f"Biological repeat '{repeat}' of condition '{condition}', channel {channel}: the mean of "
        f"its {n} image medians, {number_text(value)}, is "
        f"{abs(value - typical) / deviation:.3g} robust deviations from {number_text(typical)}, "
        f"the median of the {count} biological repeats of '{condition}' with this channel, each "
        f"the mean of its image medians (robust deviation {number_text(deviation)}{scale}; limit "
        f"{limit:g}).",
        items=(f"{condition}/{repeat}",),
        action=SHIFT_ACTION,
        channel=channel,
    )


def overflowing_repeat_gaps(
    condition: str, channel: str, repeats: list[str], n: int, typical: str
) -> Issue:
    """Return the note naming the repeats whose distance from the median is past float64.

    Only these repeats are not assessable; the other repeats of the condition are judged
    (ChatGPT bt B1).
    """
    k = len(repeats)
    return Issue(
        INFO,
        REPEAT_SHIFT_NOT_ASSESSABLE,
        f"Condition '{condition}', channel {channel}: whether {k} of its {n} biological repeats "
        f"{'is' if k == 1 else 'are'} shifted cannot be assessed (overflow): the distance of "
        f"{'its value' if k == 1 else 'their values'} (the mean of the image medians) from "
        f"{typical}, the median of the repeats' values, exceeds the largest float64, so it "
        "cannot be measured in robust deviations. The other repeats are judged.",
        items=tuple(f"{condition}/{repeat}" for repeat in repeats),
        action=ZEROSPREAD_ACTION,
        channel=channel,
    )


def imprecise_spread_repeats(condition: str, channel: str, repeats: list[str], n: int) -> Issue:
    """Return the note naming the repeats whose distance a non-zero subnormal spread cannot give.

    The repeats' values are not all equal (ChatGPT bz B1): never the zero-spread note.
    """
    k = len(repeats)
    others = "" if k == n else " The other repeats are judged."
    return Issue(
        INFO,
        REPEAT_SHIFT_NOT_ASSESSABLE,
        f"Condition '{condition}', channel {channel}: whether {k} of its {n} biological repeats "
        f"{'is' if k == 1 else 'are'} shifted cannot be assessed (spread below float64 "
        "precision): the repeats' values (the mean of their image medians) are not all equal, "
        f"but their robust deviation is below the smallest normal float64 ({_TINY_TEXT}), where "
        "float64 rounds it to 0 or to a few multiples of 4.94066e-324, so no distance can be "
        f"measured in it.{others}",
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
