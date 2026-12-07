"""scope_incomplete: fit's A_SCOPE_INCOMPLETE refusal, decided without pooling (#96).

A calling brick (CellPatcher's ``scope_check.py``, MorphoFeature, MorphoRelate, fiberfeatures)
decides before reading any image whether a group of rows is scope-complete. The helper must
agree with :func:`fit` exactly: the same refusal, message and ``channels`` mapping, the same
earlier refusals, and None where ``fit`` does not refuse the channel presence.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from morphobricks_normalization import (
    ChannelScopeIncompleteError,
    NormalizationSettings,
    PlaneRecord,
    compute_plane_histogram,
    fit,
    scope_incomplete,
)
from morphobricks_normalization import fitting as fitting_module
from simulation import cached_rgb_design

IDS = ("ACTIN", "DNA", "GFP", "PHASE")
SPREAD = compute_plane_histogram(np.arange(10.0))
EMPTY = compute_plane_histogram(np.full(10, np.nan))


def row(path, channels, *, t=0, empty=()):
    histograms = tuple(EMPTY if c in empty else SPREAD for c in channels)
    return PlaneRecord(
        path, "c", "r", "single", histograms, t=t, position_id="p", channels=tuple(channels)
    )


def outcome(call):
    """What a call does: ("ok", None), ("refused", the error) or ("raised", the exception)."""
    try:
        result = call()
    except Exception as exc:  # noqa: BLE001 - every outcome is compared
        return "raised", exc
    return ("refused", result) if isinstance(result, Exception) else ("ok", result)


def assert_agrees(rows, settings, **options):
    kind, found = outcome(lambda: scope_incomplete(rows, settings, **options))
    fitted, error = outcome(lambda: fit(rows, settings, **options))
    if kind == "raised":  # an earlier refusal: fit raises the same one
        assert fitted == "raised" and type(error) is type(found) and str(error) == str(found)
    elif kind == "refused":
        assert fitted == "raised" and type(error) is ChannelScopeIncompleteError
        assert type(found) is ChannelScopeIncompleteError and found.code == "A_SCOPE_INCOMPLETE"
        assert str(found) == str(error) and found.channels == error.channels
    else:  # fit is not refused for channel presence (it may fail later, e.g. no valid pixel)
        assert found is None
        assert not isinstance(error, ChannelScopeIncompleteError)
    return kind


def random_case(rng):
    count = rng.randint(1, 6)
    rows = []
    for index in range(count):
        channels = sorted(rng.sample(IDS, rng.randint(1, len(IDS))))
        empty = set(rng.sample(channels, 1)) if rng.random() < 0.1 else set()
        path = f"c/r/img{index if rng.random() > 0.05 else 0}.tif"  # sometimes a repeated plane
        rows.append(row(path, rng.sample(channels, len(channels)), empty=empty))
    settings = NormalizationSettings(
        method=rng.choice(["minmax", "percentile", "zscore", "robust_zscore"]),
        scope=rng.choice(["biological_repeat", "fov", "plane"]),
        partial_channels=rng.choice(["refuse", "planes_with_channel"]),
    )
    options = {}
    if rng.random() < 0.5:
        options["group"] = rng.choice(["g1", "cond/rep 2"])
    if rng.random() < 0.4:
        options["channels"] = rng.sample(IDS, rng.randint(1, 2))  # may name an absent channel
    return rows, settings, options


def test_scope_incomplete_agrees_with_fit_on_many_groups():
    rng = random.Random(96)
    kinds = [assert_agrees(*case[:2], **case[2]) for case in map(random_case, [rng] * 400)]
    # Every outcome is exercised: refused, accepted and an earlier refusal.
    assert {"refused", "ok", "raised"} <= set(kinds)
    assert kinds.count("refused") >= 50 and kinds.count("ok") >= 50


def test_the_refusal_is_fits_own_and_is_returned_not_raised():
    rows = [row("c/r/a.tif", ("DNA", "PHASE")), row("c/r/b.tif", ("DNA",))]
    refusal = scope_incomplete(rows, NormalizationSettings(method="minmax"), group="r")
    assert isinstance(refusal, ChannelScopeIncompleteError)
    assert refusal.channels == {"PHASE": ("c/r/b.tif::z=0,t=0",)}
    assert str(refusal).startswith(
        "A_SCOPE_INCOMPLETE: in group 'r', channel PHASE is present in 1 of 2 planes"
    )
    with pytest.raises(ChannelScopeIncompleteError) as raised:
        fit(rows, NormalizationSettings(method="minmax"), group="r")
    assert str(raised.value) == str(refusal)


@pytest.mark.parametrize(
    ("settings", "options", "expected"),
    [
        (NormalizationSettings(partial_channels="planes_with_channel"), {}, None),
        (NormalizationSettings(), {"channels": ["DNA"]}, None),  # the shared channel only
        (NormalizationSettings(), {"channels": ["PHASE"]}, {"PHASE"}),
        (NormalizationSettings(), {}, {"PHASE"}),
    ],
)
def test_partial_channels_and_requested_channels_decide_as_in_fit(settings, options, expected):
    rows = [row("c/r/a.tif", ("DNA", "PHASE")), row("c/r/b.tif", ("DNA",))]
    refusal = scope_incomplete(rows, settings, **options)
    assert (None if refusal is None else set(refusal.channels)) == expected
    assert_agrees(rows, settings, **options)


def test_complete_groups_give_none():
    rows = [row("c/r/a.tif", ("DNA", "PHASE")), row("c/r/b.tif", ("PHASE", "DNA"))]
    assert scope_incomplete(rows, NormalizationSettings()) is None


def test_rgb_rows_are_exempt_as_in_fit():
    _, records = cached_rgb_design()
    settings = NormalizationSettings(image_type="rgb")
    assert scope_incomplete(records, settings) is None
    assert_agrees(records, settings)


@pytest.mark.parametrize(
    ("rows", "options", "error", "match"),
    [
        ([], {}, ValueError, "No plane_histograms.parquet rows"),
        (["not a row"], {}, TypeError, "fit expects"),
        ([row("c/r/a.tif", ("DNA",)), row("c/r/a.tif", ("DNA",))], {}, ValueError, "a.tif"),
        ([row("c/r/a.tif", ("DNA",))], {"channels": ["GFP"]}, ValueError, "No plane of"),
        ([row("c/r/a.tif", ("DNA",))], {"channels": ["0"]}, ValueError, "canonical channel ID"),
    ],
)
def test_earlier_refusals_are_raised_as_by_fit(rows, options, error, match):
    with pytest.raises(error, match=match):
        scope_incomplete(rows, NormalizationSettings(), **options)
    assert_agrees(rows, NormalizationSettings(), **options)


def test_nothing_is_pooled(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("scope_incomplete pooled a histogram")

    monkeypatch.setattr(fitting_module, "PooledHistogram", refuse)
    monkeypatch.setattr(fitting_module, "WeightedHistogram", refuse)
    rows = [row("c/r/a.tif", ("DNA", "PHASE")), row("c/r/b.tif", ("DNA",))]
    assert scope_incomplete(rows, NormalizationSettings()) is not None
    assert scope_incomplete(rows[:1], NormalizationSettings()) is None
