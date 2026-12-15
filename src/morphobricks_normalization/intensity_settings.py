"""Limits of the intensity checks (contract §7.2, N51), re-exported by :mod:`.checks`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._version import __version__
from .float_text import positive_zero
from .parameter_checks import checked_number

_KEYS = ("library_version", "outlier_limit", "saturation_limit", "min_images", "repeat_fold_limit")


@dataclass(frozen=True)
class IntensityCheckSettings:
    """Limits of the intensity checks (contract §7.2, N51).

    Attributes
    ----------
    outlier_limit
        Robust deviations beyond which an image is reported; default 3.0 (MorphoCoverage's
        ``INFLUENCE_SPREAD``).
    saturation_limit
        Fraction of saturated pixels above which an image is reported, from 0
        (any saturated pixel) to below 1; default 0.01.
    min_images
        Fewest images of a condition and biological repeat the outlier check
        needs; default 5 (**Provisional**, plan §13). The repeat check needs two
        biological repeats instead, whatever their images.
    repeat_fold_limit
        Brightest biological repeat of a condition divided by the dimmest, from which
        the two are reported; above 1; default 1.5 (owner decision of 15 December 2026).

    Raises
    ------
    ValueError
        For a limit outside its range.
    """

    outlier_limit: float = 3.0
    saturation_limit: float = 0.01
    min_images: int = 5
    repeat_fold_limit: float = 1.5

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
        repeat_fold_limit = checked_number(self.repeat_fold_limit, "repeat_fold_limit")
        if not repeat_fold_limit > 1:
            raise ValueError(
                "repeat_fold_limit must be above 1 (1.5 reports a repeat 1.5 times as bright as "
                f"another); got {self.repeat_fold_limit!r}."
            )
        object.__setattr__(self, "outlier_limit", outlier_limit)
        object.__setattr__(self, "saturation_limit", saturation_limit)
        object.__setattr__(self, "min_images", int(min_images))
        object.__setattr__(self, "repeat_fold_limit", repeat_fold_limit)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible limits, for the calling brick's run configuration (``-0.0`` as 0.0)."""
        return {
            "library_version": __version__,
            "outlier_limit": self.outlier_limit,
            "saturation_limit": positive_zero(self.saturation_limit),
            "min_images": self.min_images,
            "repeat_fold_limit": self.repeat_fold_limit,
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
