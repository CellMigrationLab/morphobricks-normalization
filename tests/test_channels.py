"""Canonical channel IDs: the Token rule plus experiment-v1 §3.2's missing-value words and
reserved list (#122, MorphoBricks-Spec#66 B1)."""

from __future__ import annotations

import numpy as np
import pytest

from morphobricks_normalization import (
    PlaneRecord,
    check_channel_id,
    check_channel_ids,
    compute_plane_histogram,
)
from morphobricks_normalization.channels import CHANNEL_ID_PATTERN

MISSING_WORDS = ("NA", "nan", "none", "null")
RESERVED = (
    "whole",
    "cell",
    "nucleus",
    "cytoplasm",
    "ring",
    "expanded_nucleus",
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


def _cases(word: str) -> set[str]:
    """The word as listed, lower case, upper case and capitalized."""
    return {word, word.lower(), word.upper(), word.capitalize()}


@pytest.mark.parametrize("word", MISSING_WORDS)
def test_missing_value_words_are_refused_in_any_case(word):
    for channel in _cases(word):
        with pytest.raises(ValueError, match="reads as a missing value"):
            check_channel_id(channel)
        with pytest.raises(ValueError, match="reads as a missing value"):
            check_channel_ids(["DNA", channel])


@pytest.mark.parametrize("name", RESERVED)
def test_reserved_names_are_refused_case_folded(name):
    for channel in _cases(name):
        with pytest.raises(ValueError, match="is a reserved name"):
            check_channel_id(channel, "Plane a.tif::z=0,t=0")


@pytest.mark.parametrize("text", ["", "n/a", "<NA>", "N/A"])
def test_missing_words_outside_the_token_rule_keep_their_message(text):
    with pytest.raises(ValueError, match="is not a canonical channel ID"):
        check_channel_id(text)


@pytest.mark.parametrize("channel", ["DNA\n", "DNA ", " DNA", "R\n"])
def test_outer_whitespace_and_a_trailing_newline_are_refused(channel):
    with pytest.raises(ValueError, match="is not a canonical channel ID"):
        check_channel_id(channel)


@pytest.mark.parametrize(
    "channel",
    [
        "R",
        "G",
        "B",
        "DNA",
        "dna",
        "ACTIN",
        "PHASE",
        "PAX_488",
        "C0",
        "C1",
        "Z2",  # only z, z0 and z1 are reserved
        "T1",
        "Nan2",  # a missing word only when it is the whole ID
        "NA_488",
        "cells",  # reserved names are whole IDs, not parts or prefixes
        "cell_body",
        "Ring1",
        "in_situ",  # the `in` part rule is for mask IDs (object sets), not channels
        "single",
    ],
)
def test_valid_ids_are_accepted_unchanged(channel):
    assert check_channel_id(channel) == channel


def test_rgb_ids_are_valid_together():
    assert check_channel_ids(["R", "G", "B"]) == ("R", "G", "B")


def test_the_token_pattern_other_bricks_import_is_unchanged():
    assert CHANNEL_ID_PATTERN.pattern == r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*"
    for word in ("NA", "nan", "cell", "z", "Z"):
        assert CHANNEL_ID_PATTERN.fullmatch(word)


def test_public_records_refuse_forbidden_channel_ids_and_keep_other_labels():
    histogram = compute_plane_histogram(np.arange(10, dtype=np.uint8))
    for channel in ("NA", "Null", "cell", "Z"):
        with pytest.raises(ValueError, match="cannot be a channel ID"):
            PlaneRecord(
                "c/r/a.tif", "c", "r", "t", (histogram,), position_id="p", channels=(channel,)
            )
    # Condition, repeat, technical-repeat and position labels are not channel IDs: the reserved
    # list and the channel rules do not apply to them.
    record = PlaneRecord(
        "cell/z/a.tif", "cell", "z", "t", (histogram,), position_id="c", channels=("DNA",)
    )
    assert (record.condition, record.biological_repeat, record.technical_repeat) == (
        "cell",
        "z",
        "t",
    )
    assert record.position_id == "c"
    assert record.channels == ("DNA",)
