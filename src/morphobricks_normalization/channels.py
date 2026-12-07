"""Canonical channel IDs: the channel token of every per-channel column (ADR 0003 HV2).

A channel is named by its canonical channel ID from the confirmed experiment description
(MorphoBricks experiment-v1 §3.1, §4.3), never by its index in the image: the same index can
name different stains in two imaging units (Spec fixture ``v04``), and a unit can lack a
channel another unit has (``v05``, ``v17``). An ID follows the Spec's Token rule
(experiment-v1 §3.2), ``^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*$``; it may contain ``_``
(``PAX_488``), so column names are never split on ``_``
(:mod:`~morphobricks_normalization.table_format`).

An ID that follows the Token rule is still refused when readers would turn it into a missing
value or a reserved column (issue #122), exactly as the Spec's rules for a channel ID
(experiment-v1 §3.2, MorphoBricks-Spec ``1167108``, vendored in ``tests/spec_fixtures``): the
Label rule's missing-value words (``NA``, ``nan``, ``none``, ``null`` in any case: a column
``..._NA`` reads back as missing; ``E_ID_TEXT``) and the reserved list, compared case-folded
(``cell``, ``Z``, ``t``, ``label_id``, ...; ``E_ID_RESERVED``). ``R``, ``G`` and ``B`` are not
reserved: they are the channel IDs of RGB units.

IDs are compared exactly: nothing is trimmed, re-cased or normalized (experiment-v1 §3.3).
Which IDs exist and which channel of a file each one names is the calling brick's knowledge
(the description); this module only checks that a value is a well-formed ID.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# experiment-v1 §3.2, the Token rule. It also keeps ``;`` (the separator of the ``channels``
# cell) and ``,`` out of an ID.
CHANNEL_ID_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*")
# experiment-v1 §3.2, the Label rule (E_ID_TEXT): text readers take for a missing value, in any
# case. Only the words a Token can spell can reach the check; the list is the Spec's, whole.
MISSING_VALUE_WORDS = ("", "na", "nan", "none", "null", "n/a", "<na>")
# experiment-v1 §3.2, the reserved list (E_ID_RESERVED), one list for channel and mask IDs,
# compared case-folded; closed (a new entry needs a new schema_version of the description).
RESERVED_IDS = (
    # MorphoRelate compartment names
    "whole",
    "cell",
    "nucleus",
    "cytoplasm",
    "ring",
    "expanded_nucleus",
    # MorphoRelate reserved column names
    "condition",
    "biological_repeat",
    "repeat",
    "technical_repeat",
    "position_id",
    "image_file",
    "image_path",
    "mask_file",
    "patch_file",
    "patch_id",
    "label_id",
    "z",
    "z0",
    "z1",
    "c",
    "t",
)


def check_channel_id(channel: object, where: str = "") -> str:
    """Return ``channel`` if it is a canonical channel ID, else refuse it.

    Parameters
    ----------
    channel
        The value to check.
    where
        Starts the message, e.g. ``"Plane a.tif::z=0,t=0"``; may be empty.

    Returns
    -------
    str
        ``channel``, unchanged.

    Raises
    ------
    ValueError
        For an index (an int), a value that is not text, text that is not a Token, or a
        Token the Spec reserves: a missing-value word (``NA``, ``nan``, ``none``, ``null``)
        or a name of :data:`RESERVED_IDS`, in any case (experiment-v1 §3.2).
    """
    prefix = f"{where}: " if where else ""
    if isinstance(channel, str) and CHANNEL_ID_PATTERN.fullmatch(channel):
        _check_not_reserved(channel, prefix)
        return channel
    if not isinstance(channel, str):
        raise ValueError(
            f"{prefix}a channel is named by its canonical channel ID from the experiment "
            f"description (for example 'DNA'), never by its position in the image; got "
            f"{channel!r}. Give the channel IDs of the imaging unit the image belongs to."
        )
    raise ValueError(
        f"{prefix}{channel!r} is not a canonical channel ID: an ID starts with a letter and "
        "holds letters and digits, with single '_' between parts (for example 'DNA' or "
        "'PAX_488'). Use the channel IDs of the confirmed experiment description."
    )


def _check_not_reserved(channel: str, prefix: str) -> None:
    """Refuse a Token the Spec's Label rule or reserved list forbids (experiment-v1 §3.2)."""
    folded = channel.casefold()
    if folded in MISSING_VALUE_WORDS:
        raise ValueError(
            f"{prefix}{channel!r} is not a channel ID: tables and their readers take "
            "NA, nan, none and null (in any case) for a missing value, so a column named after "
            "it would read back as missing (experiment-v1 §3.2, E_ID_TEXT). Give the channel "
            "another ID in the experiment description."
        )
    if folded in RESERVED_IDS:
        raise ValueError(
            f"{prefix}{channel!r} is a reserved name, not a channel ID: the reserved names, "
            f"compared in any case, are {', '.join(RESERVED_IDS)} (compartments and column "
            "names of other bricks; experiment-v1 §3.2, E_ID_RESERVED). Give the channel "
            "another ID in the experiment description."
        )


def check_channel_ids(channels: Iterable[object], where: str = "") -> tuple[str, ...]:
    """Return channel IDs as a tuple, in the given order, refusing bad or repeated IDs.

    Parameters
    ----------
    channels
        The IDs to check; text, not a single string.
    where
        Starts the message; may be empty.

    Returns
    -------
    tuple of str
        The IDs, unchanged and in order.

    Raises
    ------
    ValueError
        For a single string instead of a list, an ID that :func:`check_channel_id`
        refuses, or an ID given twice.
    """
    prefix = f"{where}: " if where else ""
    if isinstance(channels, str):
        raise ValueError(
            f"{prefix}expected a list of channel IDs, got the text {channels!r}; give "
            f"[{channels!r}] for one channel."
        )
    ids = tuple(check_channel_id(channel, where) for channel in channels)
    repeated = sorted({channel for channel in ids if ids.count(channel) > 1})
    if repeated:
        raise ValueError(
            f"{prefix}channel(s) {', '.join(repeated)} are listed more than once; each "
            "channel of an image has one ID, and each ID names one channel."
        )
    return ids
