"""Normalization settings: the dataclass, its checks, and loading, editing and saving them.

A :class:`NormalizationSettings` holds every choice of a run: image type,
method and its options, scope, pooling weight and per-time-point groups
(contract §8.3). Its defaults are declared once, in the package's ``defaults.toml``
(MorphoBricks-Spec ADR 0011; a test keeps the dataclass equal to it).

Settings are loaded, modified and saved as plain mappings with the five functions every
MorphoBricks brick exposes under the same names (ADR 0011), built on the vendored
``_brick_settings`` module::

    settings = load_settings("normalization.toml")      # or None: the defaults
    settings = update_settings(settings, {"common": {"scope": "fov"}})
    save_settings(settings, "settings_used/normalization.toml")
    run = NormalizationSettings(**request_parameters(settings))

Every value is checked by :class:`NormalizationSettings` when settings are loaded, updated
or saved. The old scope word ``image`` is read as ``fov`` with a :class:`DeprecationWarning`
and never written. The flat mapping of ``to_dict()`` (v0.8.0 and earlier) stays readable by
:func:`load_settings`; ``to_dict`` and ``from_dict`` are deprecated and removed in v0.10.0.

Options that have no effect for the chosen method or scope (for example the
percentiles of a z-score, or the pooling weight of the FOV scope) are reset to
their defaults, so settings that normalize the same way compare equal and round-trip exactly.
"""

from __future__ import annotations

import copy
import functools
import math
import os
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path
from typing import Any

from . import _brick_settings
from ._version import __version__
from .float_text import positive_zero
from .issues import BIOLOGICAL_REPEAT_SCOPE, WARNING, Issue
from .normalization import NORMAL_CONSISTENCY, percentile_name
from .scope_words import DEFAULT_SCOPE, SCOPES, canonical_scope

IMAGE_TYPES = ("fluorescence", "rgb")
FLUORESCENCE_METHODS = ("minmax", "percentile", "zscore", "robust_zscore")
RGB_METHODS = ("percentile",)
POOLING_WEIGHTS = ("pixels", "conditions")
# What a fit does with a channel that only some planes of its group have (ADR 0003; Spec
# experiment-v1 §8, A_SCOPE_INCOMPLETE): refuse (default), or pool the planes that have it,
# the user's recorded choice of that subset.
PARTIAL_CHANNELS = ("refuse", "planes_with_channel")
DEFAULT_PERCENTILE = (1.0, 99.8)
"""The percentile method's default; other bricks keep copies held equal by their own tests."""
DEFAULTS_FILE = "defaults.toml"
"""The package-data file that declares every setting and its default (ADR 0011)."""

# Written names of the methods without options (contract §3.1); the same names
# the functions of ``normalization.py`` give their parameters.
_METHOD_NAMES = {"minmax": "min-max", "zscore": "z-score", "robust_zscore": "robust z-score"}

_KEYS = (
    "library_version",
    "image_type",
    "method",
    "percentile",
    "consistency",
    "scope",
    "pooling",
    "per_time_point",
    "partial_channels",
)


_RGB_METHOD_MESSAGE = (
    "RGB images are normalized with StarDist's percentile method only, which scales the three "
    "colour channels together. Use method 'percentile'."
)


class MethodNotAllowedError(ValueError):
    """Raised for a method the image type does not allow, or a scope the statistics cannot give."""


@dataclass(frozen=True)
class NormalizationSettings:
    """Every normalization choice of one run (contract §8.3).

    Attributes
    ----------
    image_type
        ``"fluorescence"`` (default): each channel separately; ``"rgb"``: R, G and B
        together, with StarDist's percentile normalization (contract §3.3).
    method
        ``"minmax"``, ``"percentile"`` (default), ``"zscore"`` or ``"robust_zscore"``;
        ``"percentile"`` only for RGB images.
    percentile
        ``(low, high)`` in percent for the percentile method, ``0 <= low < high <= 100``;
        default ``(1.0, 99.8)``.
    consistency
        Factor applied to the MAD by the robust z-score; default ``NORMAL_CONSISTENCY``.
    scope
        ``"biological_repeat"`` (default: one repeat group across all conditions),
        ``"fov"`` (one field of view: all Z and T planes of one image), ``"plane"`` (one Z
        and T of one image) or ``"patch"`` (contract §4.1). The old word ``"image"`` is read
        as ``"fov"`` with a :class:`DeprecationWarning`.
    pooling
        At the biological-repeat scope, how much each condition weighs: ``"pixels"``
        (default, each pixel once) or ``"conditions"`` (each condition equally).
    per_time_point
        Whether each time point is a group of its own (default False: time points pooled).
        Reset to False at the plane scope, whose group is one time point already.
    partial_channels
        What :func:`~morphobricks_normalization.fitting.fit` does with a channel that only
        some planes of the group have: ``"refuse"`` (default; the Spec's
        ``A_SCOPE_INCOMPLETE``, never a fit over part of a group without the user's choice)
        or ``"planes_with_channel"`` (the user selects that subset: the channel is pooled
        over the planes that have it, the others are named in a
        ``channel_partially_present`` warning, and the choice is stored with the settings).
        Fluorescence only: RGB rows always hold R, G and B.

    Raises
    ------
    MethodNotAllowedError
        For an RGB image type with a method other than ``"percentile"``.
    ValueError
        For an unknown image type, method, scope or pooling weight, or invalid
        percentiles or consistency factor.
    """

    image_type: str = "fluorescence"
    method: str = "percentile"
    percentile: tuple[float, float] = DEFAULT_PERCENTILE
    consistency: float = NORMAL_CONSISTENCY
    scope: str = DEFAULT_SCOPE
    pooling: str = "pixels"
    per_time_point: bool = False
    partial_channels: str = "refuse"

    def __post_init__(self) -> None:
        if self.image_type not in IMAGE_TYPES:
            raise ValueError(
                f"Image type {self.image_type!r} does not exist. Choose 'fluorescence' "
                "(each channel normalized separately) or 'rgb' (colour images)."
            )
        if self.method not in FLUORESCENCE_METHODS:
            raise ValueError(
                f"Method {self.method!r} does not exist. Choose 'minmax', 'percentile', "
                "'zscore' or 'robust_zscore' for fluorescence images, or 'percentile' for "
                "RGB images."
            )
        if self.image_type == "rgb" and self.method not in RGB_METHODS:
            raise MethodNotAllowedError(_RGB_METHOD_MESSAGE)
        # The old word "image" is read as "fov", never kept (ADR 0011).
        object.__setattr__(self, "scope", canonical_scope(self.scope, "The settings", stacklevel=4))
        if self.scope not in SCOPES:
            raise ValueError(
                f"Scope '{self.scope}' does not exist. Choose 'biological_repeat' (one "
                "biological repeat across all conditions), 'fov' (all Z and T planes of one "
                "image), 'plane' (one Z and T of one image) or 'patch'."
            )
        if self.scope == "biological_repeat" and self.pooling not in POOLING_WEIGHTS:
            raise ValueError(
                f"Pooling {self.pooling!r} does not exist. Choose 'pixels' (each pixel counts "
                "once) or 'conditions' (each condition weighs the same)."
            )
        if self.partial_channels not in PARTIAL_CHANNELS:
            raise ValueError(
                f"partial_channels {self.partial_channels!r} does not exist. Choose 'refuse' "
                "(a channel some planes of a group lack is refused) or 'planes_with_channel' "
                "(it is fitted from the planes that have it, and the others are reported)."
            )
        if not isinstance(self.per_time_point, bool):
            raise ValueError(f"per_time_point must be true or false; got {self.per_time_point!r}.")
        percentile = DEFAULT_PERCENTILE
        if self.method == "percentile":
            percentile = _percentile_pair(self.percentile)
        consistency = NORMAL_CONSISTENCY
        if self.method == "robust_zscore":
            consistency = _positive_number(self.consistency, "consistency")
        object.__setattr__(self, "percentile", percentile)
        object.__setattr__(self, "consistency", consistency)
        if self.scope != "biological_repeat":
            object.__setattr__(self, "pooling", "pixels")
        if self.scope == "plane":  # a plane is one time point: nothing to split
            object.__setattr__(self, "per_time_point", False)
        if self.image_type == "rgb":  # RGB rows always hold R, G and B: no partial channel
            object.__setattr__(self, "partial_channels", "refuse")

    @property
    def method_name(self) -> str:
        """Written name of the method, as in ``normalization_method`` (contract §3.1).

        The percentiles are written exactly (:func:`~.normalization.percentile_name`), so
        the name identifies the settings that change the fitted parameters (issue #35).
        """
        if self.method == "percentile":
            name = percentile_name(*self.percentile)
            return f"rgb {name}" if self.image_type == "rgb" else name
        return _METHOD_NAMES[self.method]

    def to_settings(self) -> dict[str, Any]:
        """Return these settings as an ADR 0011 settings mapping, every key written.

        ``{"settings_version": 1, "common": {...}}``, for :func:`save_settings`; it loads back
        equal: ``NormalizationSettings(**request_parameters(s.to_settings())) == s``. A
        percentile of ``-0.0`` is written ``0.0`` (#105).
        """
        common = {field.name: getattr(self, field.name) for field in fields(self)}
        common["percentile"] = [positive_zero(value) for value in self.percentile]
        return {"settings_version": _brick_settings.SETTINGS_VERSION, "common": common}

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible settings for the run configuration, without options that do not apply.

        .. deprecated:: 0.9.0
            Removed in v0.10.0. Use :meth:`to_settings` and :func:`save_settings`, which write
            the ADR 0011 settings file every brick shares. What ``to_dict`` wrote stays
            readable by :func:`load_settings`.

        A percentile of ``-0.0`` is written ``0.0`` (#105).
        """
        _deprecated("NormalizationSettings.to_dict()", "to_settings() and save_settings()")
        data: dict[str, Any] = {
            "library_version": __version__,
            "image_type": self.image_type,
            "method": self.method,
        }
        if self.method == "percentile":
            data["percentile"] = [positive_zero(value) for value in self.percentile]
        if self.method == "robust_zscore":
            data["consistency"] = self.consistency
        data["scope"] = self.scope
        if self.scope == "biological_repeat":
            data["pooling"] = self.pooling
        data["per_time_point"] = self.per_time_point
        if self.partial_channels != "refuse":  # the user's recorded choice of a subset
            data["partial_channels"] = self.partial_channels
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NormalizationSettings:
        """Read settings written by :meth:`to_dict`; missing keys take their defaults.

        .. deprecated:: 0.9.0
            Removed in v0.10.0. Use ``NormalizationSettings(**request_parameters(
            load_settings(data)))``: :func:`load_settings` reads this flat mapping too.

        ``library_version`` is the version that wrote the settings and is not
        checked. A missing ``scope`` is ``"fov"``, the default of the versions that wrote
        this mapping (``"image"`` then).

        Raises
        ------
        ValueError
            For an unknown key, or a value the settings do not accept.
        """
        _deprecated(
            "NormalizationSettings.from_dict()",
            "NormalizationSettings(**request_parameters(load_settings(data)))",
        )
        settings = _brick_settings.load_settings(_from_flat(data), _defaults())
        return cls(**request_parameters(settings))


def check_settings(settings: NormalizationSettings, *, statistics_file: bool) -> list[Issue]:
    """Check the settings before any image is read (contract §2.2).

    Parameters
    ----------
    settings
        The run's settings.
    statistics_file
        Whether the preprocessing brick's ``plane_histograms.parquet`` is available.

    Returns
    -------
    list of Issue
        Warnings about the choice, for the calling brick to show
        (``biological_repeat_scope``).

    Raises
    ------
    MethodNotAllowedError
        If the image type does not allow the method, or the scope needs the
        statistics file and it is not available.
    """
    if settings.image_type == "rgb" and settings.method not in RGB_METHODS:
        raise MethodNotAllowedError(_RGB_METHOD_MESSAGE)
    if settings.scope == "biological_repeat" and not statistics_file:
        raise MethodNotAllowedError(
            "The biological-repeat scope needs the preprocessing brick's plane_histograms.parquet, "
            "which was not given. Run the preprocessing brick on this experiment, or use the "
            "fov, plane or patch scope."
        )
    issues = []
    if settings.scope == "biological_repeat":
        issues.append(
            Issue(
                WARNING,
                BIOLOGICAL_REPEAT_SCOPE,
                "Each biological repeat is normalized with the pixels of all its conditions "
                "together: intensity differences between biological repeats are removed, "
                "differences between conditions within a repeat are kept.",
                action="Use this scope only when the biological repeats were prepared and "
                "acquired under the same circumstances, as confirmed in the preprocessing brick.",
            )
        )
    return issues


# ADR 0011: load, modify, save; the same five names in every brick's ``<package>.settings``.


def default_settings() -> dict[str, Any]:
    """Return the settings at their defaults: ``{"settings_version": 1, "common": {...}}``."""
    return _brick_settings.default_settings(_defaults())


def load_settings(path_or_mapping: str | os.PathLike | Mapping | None = None) -> dict[str, Any]:
    """Return a settings file or mapping merged onto the defaults, every value checked.

    Parameters
    ----------
    path_or_mapping
        A TOML settings file (JSON by its ``.json`` suffix) or a mapping of the same shape
        (``{"common": {"scope": "fov"}}``); it may set only what it changes. None gives
        :func:`default_settings`. The flat mapping of ``to_dict()`` (v0.8.0 and earlier, with
        ``library_version``) is read too, with a :class:`DeprecationWarning`; a missing
        ``scope`` in it is ``"fov"``, the default of the versions that wrote it.

    Returns
    -------
    dict
        The whole effective settings, for :func:`update_settings`, :func:`save_settings` and
        :func:`request_parameters`. The old scope word ``image`` is returned as ``fov``.

    Raises
    ------
    ValueError
        A ``SettingsError`` for an unknown section or key or another ``settings_version``;
        otherwise the message of :class:`NormalizationSettings` for a value it refuses.
    """
    if path_or_mapping is None:
        return default_settings()
    data = _brick_settings._read(path_or_mapping)  # one reader of files: the vendored module's
    if _is_flat(data):
        _deprecated("A flat normalization settings mapping (to_dict(), v0.8.0)", "save_settings()")
        data = _from_flat(data)
    return _checked(_brick_settings.load_settings(data, _defaults()))


def update_settings(settings: Mapping, changes: Mapping) -> dict[str, Any]:
    """Return ``settings`` with ``changes`` merged in (the "modify" step), every value checked.

    ``changes`` has the shape of a settings file, ``{"common": {"scope": "fov"}}``. The same
    refusals as :func:`load_settings`; ``settings`` itself is left unchanged.
    """
    return _checked(_brick_settings.update_settings(settings, changes, _defaults()))


def save_settings(settings: Mapping, path: str | os.PathLike) -> Path:
    """Write the whole settings to ``path`` (TOML, or JSON by suffix), atomically; return it.

    Every section, key and value is checked first, a setting ``settings`` lacks is written
    with its default, and the old scope word ``image`` is written ``fov``: a file this
    function writes never holds ``image``.
    """
    whole = _brick_settings.update_settings(default_settings(), settings, _defaults())
    return _brick_settings.save_settings(_checked(whole), path)


def request_parameters(settings: Mapping, section: str | None = None) -> dict[str, Any]:
    """Return the flat parameters of one run: ``common`` overlaid with ``section``.

    ``NormalizationSettings(**request_parameters(settings))`` gives the run's settings; the
    same values whether normalization runs alone or through MorphoFeature (ADR 0011).
    """
    return _brick_settings.request_parameters(settings, section)


@functools.cache
def _defaults() -> dict[str, dict[str, _brick_settings.Entry]]:
    """Return the declared settings of the package's ``defaults.toml`` (read once)."""
    with resources.as_file(resources.files(__package__) / DEFAULTS_FILE) as path:
        return _brick_settings.read_defaults(path)


def _checked(settings: Mapping) -> dict[str, Any]:
    """Return ``settings`` with the scope word canonical, if NormalizationSettings accepts it."""
    out = copy.deepcopy(dict(settings))
    common = out.get(_brick_settings.COMMON)
    if isinstance(common, Mapping) and "scope" in common:
        common = dict(common)
        common["scope"] = canonical_scope(common["scope"], "The settings", stacklevel=4)
        out[_brick_settings.COMMON] = common
    NormalizationSettings(**request_parameters(out))
    return out


def _is_flat(data: Mapping) -> bool:
    """Return whether ``data`` is the flat mapping of ``to_dict()`` rather than ADR 0011's."""
    if "settings_version" in data or _brick_settings.COMMON in data:
        return False
    return any(key in _KEYS for key in data)


def _from_flat(data: Mapping) -> dict[str, Any]:
    """Return the flat mapping of ``to_dict()`` as an ADR 0011 settings mapping.

    ``library_version`` was not checked and is dropped. A missing ``scope`` is ``fov``, the
    default when the mapping was written, so an old file keeps its meaning.
    """
    common = {key: value for key, value in data.items() if key != "library_version"}
    common.setdefault("scope", "fov")
    return {"settings_version": _brick_settings.SETTINGS_VERSION, "common": common}


def _deprecated(old: str, new: str) -> None:
    """Warn that ``old`` is deprecated and removed in v0.10.0, naming ``new``."""
    warnings.warn(
        f"{old} is deprecated and will be removed in normalization v0.10.0; use {new} "
        "(MorphoBricks-Spec ADR 0011). Files it wrote stay readable by load_settings().",
        DeprecationWarning,
        stacklevel=3,
    )


def _percentile_pair(value: Any) -> tuple[float, float]:
    try:
        if isinstance(value, str):
            raise TypeError
        low, high = (float(number) for number in value)
    except (TypeError, ValueError):
        raise ValueError(f"percentile must be two numbers, [low, high]; got {value!r}.") from None
    if not 0 <= low < high <= 100:
        raise ValueError(f"Expected 0 <= low < high <= 100; got low={low}, high={high}.")
    return low, high


def _positive_number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a positive number; got {value!r}.")
    return number
