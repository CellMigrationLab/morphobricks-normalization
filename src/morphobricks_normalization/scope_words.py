"""The shared scope words of every MorphoBricks brick (Spec ADR 0011, owner decision 4).

``biological_repeat`` (default)
    One repeat group: one biological repeat in every condition, all technical repeats.
``fov``
    One field of view: all Z and T planes of one image.
``plane``
    One plane: one Z and one T of one image (one row of ``plane_histograms.parquet``).
``patch``
    The pixels of one patch, cut by the calling brick.
"""

from __future__ import annotations

SCOPES = ("biological_repeat", "fov", "plane", "patch")
DEFAULT_SCOPE = "biological_repeat"
