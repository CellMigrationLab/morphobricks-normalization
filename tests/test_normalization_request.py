"""resolve_normalization_request: one resolver of a request's settings (#118, contract §8.4).

CellPatcher (``config.py``, ``setting_checks.py``), MorphoEmbed (``provider_normalization.py``)
and MorphoFeature (``scaling.py``) each completed and checked a ``normalization`` request by
hand. The resolver decides it here: NormalizationSettings' refusals, defaults.toml's defaults and
the one clip rule of Parameters.apply.
"""

from __future__ import annotations

import pytest

from morphobricks_normalization import (
    MethodNotAllowedError,
    NormalizationRequest,
    NormalizationSettings,
    resolve_normalization_request,
)
from morphobricks_normalization.normalization_request import REQUEST_KEYS
from morphobricks_normalization.settings import default_settings, request_parameters


@pytest.mark.parametrize("request_", [None, {}])
def test_an_empty_request_is_every_default_of_defaults_toml(request_):
    resolved = resolve_normalization_request(request_)
    assert resolved == NormalizationRequest(NormalizationSettings(), None)
    defaults = NormalizationSettings(**request_parameters(default_settings()))
    assert resolved.settings == defaults
    assert resolved.settings.scope == "biological_repeat"  # not CellPatcher's old "image"
    assert resolved.settings.percentile == (1.0, 99.8)
    assert resolved.clip is None  # never MorphoEmbed's or MorphoFeature's [0, 1]


@pytest.mark.parametrize(
    "request_",
    [
        {"method": "minmax"},
        {"method": "percentile", "percentile": (0.5, 99.5)},
        {"method": "zscore", "scope": "fov"},
        {"method": "robust_zscore", "consistency": 1.0, "scope": "plane"},
        {"scope": "patch", "per_time_point": True},
        {"scope": "biological_repeat", "pooling": "conditions", "per_time_point": True},
        {"partial_channels": "planes_with_channel"},
        {"image_type": "rgb", "method": "percentile", "percentile": [2, 98]},
    ],
)
def test_given_settings_resolve_as_normalization_settings_takes_them(request_):
    assert resolve_normalization_request(request_).settings == NormalizationSettings(**request_)


def test_percentiles_is_the_requests_spelling_of_percentile():
    by_request = resolve_normalization_request({"percentiles": [2, 98]})
    assert by_request == resolve_normalization_request({"percentile": (2.0, 98.0)})
    assert by_request.settings.percentile == (2.0, 98.0)
    with pytest.raises(ValueError, match="both 'percentile' and 'percentiles'"):
        resolve_normalization_request({"percentile": [1, 99], "percentiles": [1, 99]})


def test_options_the_method_does_not_use_are_reset_not_refused():
    # MorphoEmbed refused percentiles with another method; NormalizationSettings resets them.
    with_percentiles = resolve_normalization_request({"method": "zscore", "percentiles": [2, 98]})
    assert with_percentiles == resolve_normalization_request({"method": "zscore"})
    fov = resolve_normalization_request({"scope": "fov", "pooling": "conditions"})
    assert fov.settings.pooling == "pixels"


@pytest.mark.parametrize(
    ("request_", "clip"),
    [
        ({"clip": [0, 1]}, (0.0, 1.0)),
        ({"method": "minmax", "clip": (0, 1)}, (0.0, 1.0)),
        ({"method": "minmax"}, None),  # no default clip for any method
        ({"method": "zscore", "clip": [-3, 3]}, (-3.0, 3.0)),
        ({"method": "zscore", "clip": [0, 3]}, (0.0, 3.0)),  # accepted, as CellPatcher does
        ({"clip": None}, None),
    ],
)
def test_clip_is_the_users_choice_checked_by_the_one_clip_rule(request_, clip):
    assert resolve_normalization_request(request_).clip == clip


@pytest.mark.parametrize(
    "bad",
    [
        {"method": "foo"},
        {"method": "zscore", "image_type": "rgb"},
        {"image_type": "grey"},
        {"scope": "condition"},
        {"scope": None},
        {"pooling": "images"},
        {"partial_channels": "zero_fill"},
        {"per_time_point": "yes"},
        {"percentile": [99, 1]},
        {"percentile": [0, 101]},
        {"percentile": "1,99"},
        {"method": "robust_zscore", "consistency": 0},
    ],
)
def test_what_normalization_settings_refuses_is_refused_with_its_message(bad):
    with pytest.raises(ValueError) as settings_refusal:
        NormalizationSettings(**bad)
    with pytest.raises(ValueError) as request_refusal:
        resolve_normalization_request(bad)
    assert type(request_refusal.value) is type(settings_refusal.value)
    assert str(request_refusal.value) == str(settings_refusal.value)


def test_rgb_with_another_method_is_method_not_allowed():
    with pytest.raises(MethodNotAllowedError, match="StarDist's percentile method only"):
        resolve_normalization_request({"image_type": "rgb", "method": "minmax"})


@pytest.mark.parametrize(
    ("clip", "message"),
    [
        ([1, 0], "low < high"),
        ([0, 0], "low < high"),
        ([0, float("inf")], "finite"),
        ("01", "two numbers"),
        ([0], "two numbers"),
    ],
)
def test_bad_clips_are_refused(clip, message):
    with pytest.raises(ValueError, match=message):
        resolve_normalization_request({"clip": clip})


@pytest.mark.parametrize(
    ("request_", "match"),
    [
        ([("method", "minmax")], "is a mapping of settings"),
        ("percentile", "is a mapping of settings"),
        ({"patch_region": "bbox"}, "'patch_region', which normalization does not have"),
        ({"method": "minmax", "low": 1}, "'low'"),
    ],
)
def test_a_request_that_is_not_a_mapping_of_settings_is_refused(request_, match):
    with pytest.raises(ValueError, match=match):
        resolve_normalization_request(request_)


def test_the_old_scope_word_is_read_as_fov_with_a_warning():
    with pytest.warns(DeprecationWarning, match="now called 'fov'"):
        resolved = resolve_normalization_request({"scope": "image"})
    assert resolved.settings.scope == "fov"


def test_the_request_keys_are_the_settings_percentiles_and_clip():
    assert REQUEST_KEYS == (
        "image_type",
        "method",
        "percentile",
        "consistency",
        "scope",
        "pooling",
        "per_time_point",
        "partial_channels",
        "percentiles",
        "clip",
    )
    assert set(default_settings()["common"]) == set(REQUEST_KEYS) - {"percentiles", "clip"}
