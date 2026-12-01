"""The shared scope words of every MorphoBricks brick (Spec ADR 0011, owner decision 4).

``biological_repeat`` (default)
    One repeat group: one biological repeat in every condition, all technical repeats.
``fov``
    One field of view: all Z and T planes of one image. It was called ``image`` before
    v0.9.0.
``plane``
    One plane: one Z and one T of one image (one row of ``plane_histograms.parquet``).
``patch``
    The pixels of one patch, cut by the calling brick.

``image`` stays readable forever as ``fov``, with a :class:`DeprecationWarning`, and is never
written: every reader of a scope word goes through :func:`canonical_scope`.
"""

from __future__ import annotations

import warnings

SCOPES = ("biological_repeat", "fov", "plane", "patch")
DEFAULT_SCOPE = "biological_repeat"
# Old words read as their new word, never written (ADR 0011: "image stays readable as fov").
LEGACY_SCOPES = {"image": "fov"}


def canonical_scope(scope: object, where: str, *, stacklevel: int = 3) -> object:
    """Return the scope word ``scope`` is read as: ``"fov"`` for the old ``"image"``.

    Any other value is returned unchanged, for the caller to check against :data:`SCOPES`
    with its own message.

    Parameters
    ----------
    scope
        A scope word as given or read from a file.
    where
        Names what held the old word in the deprecation notice, e.g. ``"The settings"``.
    stacklevel
        As for :func:`warnings.warn`, so the notice points at the caller's line.

    Warns
    -----
    DeprecationWarning
        When ``scope`` is ``"image"``.
    """
    if isinstance(scope, str) and scope in LEGACY_SCOPES:
        new = LEGACY_SCOPES[scope]
        warnings.warn(
            f"{where}: scope {scope!r} is now called {new!r} (one field of view: all Z and T "
            f"planes of one image) and is read as {new!r}. Write {new!r} instead: {scope!r} "
            "stays readable but is no longer written.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return new
    return scope
