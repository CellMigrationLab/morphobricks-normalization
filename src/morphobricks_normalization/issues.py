"""Warnings returned to the calling brick (contract §9.2).

The library never prints. Errors are raised as exceptions; warnings are
returned as :class:`Issue` objects, and the calling brick shows them to the
user and writes them to its log.
"""

from __future__ import annotations

from dataclasses import dataclass

WARNING = "warning"
# A check that could not be made, said so rather than left silent (contract §7.2); never a finding.
INFO = "info"

# Warning codes of contract §9.2 produced in Milestone 2.
BIOLOGICAL_REPEAT_SCOPE = "biological_repeat_scope"
REPEAT_MISSING_CONDITIONS = "repeat_missing_conditions"
APPROXIMATE_PARAMETERS = "approximate_parameters"
PLANES_WITHOUT_FINITE_PIXELS = "planes_without_finite_pixels"
# A channel only some planes of a fitted group have (ADR 0003): pooled over those planes.
CHANNEL_PARTIALLY_PRESENT = "channel_partially_present"

# Intensity checks of contract §7.2, Milestone 4.
IMAGE_INTENSITY_OUTLIER = "image_intensity_outlier"
REPEAT_INTENSITY_SHIFT = "repeat_intensity_shift"
SATURATED_IMAGE = "saturated_image"
NO_INTENSITY_SPREAD = "no_intensity_spread"
# Intensity checks that could not be made (contract §7.2, severity INFO, owner decision of
# 6 December 2026): silence is never read as a check passed.
IMAGE_OUTLIER_NOT_ASSESSABLE = "image_outlier_not_assessable"
REPEAT_SHIFT_NOT_ASSESSABLE = "repeat_shift_not_assessable"
SATURATION_NOT_ASSESSABLE = "saturation_not_assessable"
# Channels whose intensities could not be checked (issue #57); not among the four of §7.2.
CHANNEL_WITHOUT_FINITE_PIXELS = "channel_without_finite_pixels"

# Histogram range check of contract §1.4, Milestone 5; reported by the preprocessing brick.
NARROW_HISTOGRAM_RANGE = "narrow_histogram_range"


@dataclass(frozen=True)
class Issue:
    """One warning or note for the calling brick to report.

    Attributes
    ----------
    severity
        ``"warning"``: processing continues. ``"info"``: a check that could not be made
        (contract §7.2), so that its silence is not read as a check passed.
    code
        Stable identifier of the situation (contract §9.2), for filtering and tests.
    message
        Plain-language description of what happened.
    items
        The affected images, planes or groups.
    action
        What the user can do about it.
    channel
        The canonical channel ID the warning is about (ADR 0003 HV2), for the
        intensity checks (N52), the range check and ``channel_partially_present``,
        so a calling brick can mark the image in that channel's plots; None for
        warnings about whole images or groups.
    """

    severity: str
    code: str
    message: str
    items: tuple[str, ...] = ()
    action: str = ""
    channel: str | None = None
