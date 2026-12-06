"""One resolver of a normalization request's settings (#118; contract §8.4).

CellPatcher, MorphoEmbed and MorphoFeature each took a ``normalization`` request (``method``,
``percentiles``, ``clip``, ``scope``) and checked and completed it by hand, with different
defaults and rules, so one request could be accepted by one brick and refused by another, or
give other numbers. :func:`resolve_normalization_request` decides it once, here: the request's
values are checked by :class:`~morphobricks_normalization.settings.NormalizationSettings` (its
refusals and messages), the missing ones are this brick's defaults (``defaults.toml``, MorphoBricks
Spec ADR 0011), and ``clip`` is checked by the one clip rule of
:meth:`~morphobricks_normalization.parameters.Parameters.apply`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from .normalization import clip_limits
from .settings import NormalizationSettings, load_settings, request_parameters

__all__ = ["REQUEST_KEYS", "NormalizationRequest", "resolve_normalization_request"]

_SETTING_KEYS = tuple(field.name for field in fields(NormalizationSettings))
_PERCENTILES = "percentiles"  # the request spelling of MorphoEmbed and MorphoFeature
REQUEST_KEYS = (*_SETTING_KEYS, _PERCENTILES, "clip")
"""The keys a request may hold: the settings' names, ``percentiles`` and ``clip``."""


@dataclass(frozen=True)
class NormalizationRequest:
    """A resolved normalization request: the run's settings and the clip of ``apply``.

    Attributes
    ----------
    settings
        Every setting, with this brick's default for each one the request left out.
    clip
        ``(low, high)`` for :meth:`~morphobricks_normalization.parameters.Parameters.apply`,
        or None (the default: nothing is clipped, N19).
    """

    settings: NormalizationSettings
    clip: tuple[float, float] | None = None


def resolve_normalization_request(request: Mapping[str, Any] | None) -> NormalizationRequest:
    """Check a normalization request and complete it with this brick's defaults.

    Parameters
    ----------
    request
        A mapping of some of :data:`REQUEST_KEYS`, as a calling brick receives it (a provider
        request's ``normalization``, a config section), or None for every default. The keys
        are the settings' own (``image_type``, ``method``, ``percentile``, ``consistency``,
        ``scope``, ``pooling``, ``per_time_point``, ``partial_channels``), ``percentiles`` as
        another spelling of ``percentile``, and ``clip``. A key of the calling brick's own
        (for example ``patch_region``) is removed by the caller first.

    Returns
    -------
    NormalizationRequest
        The settings, each missing value at its ``defaults.toml`` default (method
        ``percentile`` with ``(1.0, 99.8)``, scope ``biological_repeat``, ...), and ``clip``,
        None unless the request gives one. Options the method or scope does not use are
        reset as :class:`~morphobricks_normalization.settings.NormalizationSettings` resets
        them, so requests that normalize alike resolve equal.

    Raises
    ------
    ValueError
        If the request is not a mapping, holds a key that is not a normalization setting,
        gives both ``percentile`` and ``percentiles``, or holds a ``clip`` that is not two
        finite numbers with ``low < high``; otherwise with the message of
        :class:`~morphobricks_normalization.settings.NormalizationSettings` for a value it
        refuses (an unknown method or scope, percentiles outside ``0 <= low < high <= 100``,
        a method RGB images do not allow, ...).

    Warns
    -----
    DeprecationWarning
        For the old scope word ``image``, read as ``fov``.
    """
    given = {} if request is None else request
    if not isinstance(given, Mapping):
        raise ValueError(
            "A normalization request is a mapping of settings, for example "
            f"{{'method': 'percentile', 'scope': 'fov'}}; got {type(given).__name__} {given!r}."
        )
    unknown = sorted(str(key) for key in given if key not in REQUEST_KEYS)
    if unknown:
        raise ValueError(
            f"The normalization request holds {', '.join(map(repr, unknown))}, which "
            f"normalization does not have. Its settings are {', '.join(REQUEST_KEYS)}; remove "
            "the calling brick's own keys before resolving the request."
        )
    common = {key: value for key, value in given.items() if key not in (_PERCENTILES, "clip")}
    if _PERCENTILES in given:
        if "percentile" in given:
            raise ValueError(
                "The normalization request gives both 'percentile' and 'percentiles'; give the "
                "low and high percentiles once."
            )
        common["percentile"] = given[_PERCENTILES]
    clip = given.get("clip")
    # The defaults are defaults.toml's: the same values as a settings file without the keys.
    settings = NormalizationSettings(**request_parameters(load_settings({"common": common})))
    return NormalizationRequest(settings, None if clip is None else clip_limits(clip))
