import itertools
import json

import numpy as np
import pytest

from morphobricks_normalization import (
    MethodNotAllowedError,
    NormalizationSettings,
    PooledHistogram,
    check_settings,
    compute_plane_histogram,
    min_max,
    percentile_range,
    robust_z_score,
    z_score,
)
from morphobricks_normalization.normalization import NORMAL_CONSISTENCY
from morphobricks_normalization.settings import (
    FLUORESCENCE_METHODS,
    POOLING_WEIGHTS,
    SCOPES,
    load_settings,
    request_parameters,
)


def common(settings):
    """The ADR 0011 settings mapping's one section (to_dict() was removed in v0.10.0)."""
    return settings.to_settings()["common"]


# A flat mapping of the removed to_dict() (v0.8.0) still loads, with a DeprecationWarning.
pytestmark = pytest.mark.filterwarnings(
    "ignore:A flat normalization settings mapping:DeprecationWarning"
)


def reloaded(data):
    return NormalizationSettings(**request_parameters(load_settings(data)))


SCOPE_MESSAGE = (
    "Scope '{}' does not exist. Choose 'biological_repeat' (one biological repeat across all "
    "conditions), 'fov' (all Z and T planes of one image), 'plane' (one Z and T of one image) "
    "or 'patch'."
)
RGB_MESSAGE = (
    "RGB images are normalized with StarDist's percentile method only, which scales the three "
    "colour channels together. Use method 'percentile'."
)
NO_FILE_MESSAGE = (
    "The biological-repeat scope needs the preprocessing brick's plane_histograms.parquet, which "
    "was not given. Run the preprocessing brick on this experiment, or use the fov, plane or "
    "patch scope."
)


def all_settings():
    for method, scope, pooling, per_time_point in itertools.product(
        FLUORESCENCE_METHODS, SCOPES, POOLING_WEIGHTS, (False, True)
    ):
        yield NormalizationSettings(
            method=method,
            percentile=(0.5, 99.9),
            consistency=1.25,
            scope=scope,
            pooling=pooling,
            per_time_point=per_time_point,
        )
    yield NormalizationSettings(image_type="rgb")
    yield NormalizationSettings(scope="biological_repeat", partial_channels="planes_with_channel")


def test_defaults_are_those_of_the_contract():
    settings = NormalizationSettings()
    assert common(settings) == {
        "image_type": "fluorescence",
        "method": "percentile",
        "percentile": [1.0, 99.8],
        "consistency": NORMAL_CONSISTENCY,
        "scope": "biological_repeat",  # "image" before v0.9.0 (ADR 0011)
        "pooling": "pixels",
        "per_time_point": False,
        "partial_channels": "refuse",
    }
    assert settings.consistency == NORMAL_CONSISTENCY == 1.482602218505602
    assert settings.pooling == "pixels"
    assert settings.partial_channels == "refuse"  # A_SCOPE_INCOMPLETE unless chosen


@pytest.mark.parametrize("settings", list(all_settings()), ids=repr)
def test_to_settings_round_trips_exactly(settings):
    data = settings.to_settings()
    assert reloaded(data) == settings
    assert reloaded(data).to_settings() == data
    # JSON-compatible as well as TOML.
    assert reloaded(json.loads(json.dumps(data))) == settings


def test_to_dict_and_from_dict_are_removed():
    # Deprecated in v0.9.0, removed in v0.10.0 as announced.
    assert not hasattr(NormalizationSettings, "to_dict")
    assert not hasattr(NormalizationSettings, "from_dict")


def test_options_that_do_not_apply_are_reset():
    zscore = NormalizationSettings(method="zscore", percentile=(5, 95), consistency=2.0)
    assert zscore == NormalizationSettings(method="zscore")
    robust = NormalizationSettings(method="robust_zscore", consistency=2)
    assert robust.consistency == 2.0 and robust.percentile == NormalizationSettings().percentile
    image = NormalizationSettings(scope="fov", pooling="conditions")
    assert image.pooling == "pixels"
    repeat = NormalizationSettings(scope="biological_repeat", pooling="conditions")
    assert common(repeat)["pooling"] == "conditions"
    assert NormalizationSettings(percentile=[2, 98]).percentile == (2.0, 98.0)


def test_the_choice_of_planes_with_a_channel_is_recorded_and_refusal_is_the_default():
    chosen = NormalizationSettings(
        scope="biological_repeat", partial_channels="planes_with_channel"
    )
    assert common(chosen)["partial_channels"] == "planes_with_channel"
    assert common(NormalizationSettings())["partial_channels"] == "refuse"  # the default
    with pytest.warns(DeprecationWarning):  # a flat to_dict() mapping of v0.8.0 stays readable
        assert reloaded({"partial_channels": "refuse"}).partial_channels == "refuse"
    rgb = NormalizationSettings(image_type="rgb", partial_channels="planes_with_channel")
    assert rgb.partial_channels == "refuse"  # RGB rows always hold R, G and B
    with pytest.raises(ValueError, match="partial_channels 'pool' does not exist"):
        NormalizationSettings(partial_channels="pool")


@pytest.mark.parametrize("scope", ["condition", "technical_repeat", "experiment", "batch", ""])
def test_unknown_and_removed_scopes_are_refused(scope):
    with pytest.raises(ValueError) as error:
        NormalizationSettings(scope=scope)
    assert str(error.value) == SCOPE_MESSAGE.format(scope)
    with pytest.raises(ValueError, match="does not exist"):
        reloaded({"scope": scope})


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"image_type": "brightfield"}, "Image type 'brightfield' does not exist"),
        ({"method": "histogram_matching"}, "Method 'histogram_matching' does not exist"),
        ({"scope": "biological_repeat", "pooling": "images"}, "Pooling 'images' does not exist"),
        ({"percentile": (99, 1)}, r"Expected 0 <= low < high <= 100; got low=99.0, high=1.0."),
        ({"percentile": (1, 101)}, r"Expected 0 <= low < high <= 100"),
        ({"percentile": (1, 50, 99)}, "percentile must be two numbers"),
        ({"percentile": "1-99"}, "percentile must be two numbers"),
        ({"method": "robust_zscore", "consistency": 0}, "consistency must be a positive"),
        ({"method": "robust_zscore", "consistency": float("nan")}, "consistency must be"),
        ({"per_time_point": "yes"}, "per_time_point must be true or false"),
    ],
)
def test_invalid_values_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        NormalizationSettings(**kwargs)


def test_a_flat_mapping_refuses_unknown_keys_and_ignores_the_version():
    with pytest.raises(ValueError, match="purpose"):
        reloaded({"purpose": "segmentation"})
    # A mapping to_dict wrote (v0.8.0) keeps its meaning: a missing scope is the old default, fov.
    old_default = NormalizationSettings(scope="fov")
    assert reloaded({"library_version": "0.0.1", "method": "percentile"}) == old_default
    # An empty mapping is not a to_dict() mapping (every one held its method): the defaults.
    assert reloaded({}) == NormalizationSettings()


@pytest.mark.parametrize("method", ["minmax", "zscore", "robust_zscore"])
def test_rgb_allows_only_the_percentile_method(method):
    with pytest.raises(MethodNotAllowedError) as error:
        NormalizationSettings(image_type="rgb", method=method)
    assert str(error.value) == RGB_MESSAGE
    assert isinstance(error.value, ValueError)
    with pytest.raises(MethodNotAllowedError, match="StarDist's percentile method only"):
        reloaded({"image_type": "rgb", "method": method})
    # check_settings refuses the choice too, for settings that skipped the constructor.
    settings = NormalizationSettings(method=method)
    object.__setattr__(settings, "image_type", "rgb")
    with pytest.raises(MethodNotAllowedError) as error:
        check_settings(settings, statistics_file=True)
    assert str(error.value) == RGB_MESSAGE
    rgb = NormalizationSettings(image_type="rgb", scope="fov")
    assert check_settings(rgb, statistics_file=True) == []


def test_biological_repeat_scope_needs_the_statistics_file():
    settings = NormalizationSettings(scope="biological_repeat")
    with pytest.raises(MethodNotAllowedError) as error:
        check_settings(settings, statistics_file=False)
    assert str(error.value) == NO_FILE_MESSAGE
    issues = check_settings(settings, statistics_file=True)
    assert [issue.code for issue in issues] == ["biological_repeat_scope"]
    assert issues[0].severity == "warning"
    assert issues[0].message == (  # decision 135: reduced, never promised to vanish
        "Each biological repeat is normalized with the pixels of all its conditions together: "
        "one rescaling per biological repeat, shared by its conditions, reduces the intensity "
        "differences between repeats but does not guarantee they vanish, and differences between "
        "those conditions are not rescaled away."
    )


def test_the_repeat_shift_action_says_the_scope_reduces_differences():
    """Decision 135: the advice never says the scope removes the differences between repeats."""
    from morphobricks_normalization.check_texts import SHIFT_ACTION

    assert "removes" not in SHIFT_ACTION
    assert (
        "applies one rescaling per biological repeat, shared by its conditions, which reduces "
        "intensity differences between repeats but does not guarantee they vanish"
    ) in SHIFT_ACTION


@pytest.mark.parametrize("scope", ["fov", "plane", "patch"])
@pytest.mark.parametrize("statistics_file", [False, True])
def test_fov_plane_and_patch_scopes_work_with_or_without_the_file(scope, statistics_file):
    settings = NormalizationSettings(scope=scope)
    assert check_settings(settings, statistics_file=statistics_file) == []


def test_written_method_names_are_those_of_the_methods():
    pooled = PooledHistogram([compute_plane_histogram(np.arange(100, dtype=np.uint8))])
    expected = {
        NormalizationSettings(method="minmax"): min_max(pooled).method,
        NormalizationSettings(method="zscore"): z_score(pooled).method,
        NormalizationSettings(method="robust_zscore"): robust_z_score(pooled).method,
        NormalizationSettings(): percentile_range(pooled).method,
        NormalizationSettings(percentile=(0.5, 99)): percentile_range(pooled, 0.5, 99).method,
    }
    for settings, name in expected.items():
        assert settings.method_name == name
    assert NormalizationSettings().method_name == "percentile 1-99.8"
    assert NormalizationSettings(image_type="rgb").method_name == "rgb percentile 1-99.8"


# Pairs whose six-significant-digit names collided before issue #35.
COLLIDING_PERCENTILES = [
    ((1.000001, 99.8), (1.000002, 99.8)),
    ((1.0, 99.8), (1.0000001, 99.8)),
    ((0.5, 99.99999), (0.5, 99.999991)),
    ((1e-07, 50.0), (1.1e-07, 50.0)),
]


@pytest.mark.parametrize("image_type", ["fluorescence", "rgb"])
@pytest.mark.parametrize("first, second", COLLIDING_PERCENTILES)
def test_distinct_percentiles_have_distinct_written_names(first, second, image_type):
    # The written name is the identity from_columns checks: two settings that
    # fit different quantiles must never share it (issue #35).
    a = NormalizationSettings(image_type=image_type, percentile=first)
    b = NormalizationSettings(image_type=image_type, percentile=second)
    assert a.method_name != b.method_name


@pytest.mark.parametrize(
    "percentile",
    [
        (1.0, 99.8),
        (0.5, 99.0),
        (0.0, 100.0),
        (2.5, 97.5),
        (1.000001, 99.8),
        (1e-07, 50.0),
        (0.1 + 0.2, 99.8),
        (1 / 3, 200 / 3),
    ],
)
def test_written_percentile_name_holds_the_exact_percentiles(percentile):
    settings = NormalizationSettings(percentile=percentile)
    low, high = settings.method_name.removeprefix("percentile ").split("-", 1)
    assert (float(low), float(high)) == settings.percentile
    pooled = PooledHistogram([compute_plane_histogram(np.arange(100, dtype=np.uint8))])
    assert percentile_range(pooled, *settings.percentile).method == settings.method_name


def test_ordinary_percentile_names_are_unchanged():
    names = {
        (1.0, 99.8): "percentile 1-99.8",
        (0.5, 99.0): "percentile 0.5-99",
        (0.0, 100.0): "percentile 0-100",
        (2.5, 97.5): "percentile 2.5-97.5",
    }
    for percentile, name in names.items():
        assert NormalizationSettings(percentile=percentile).method_name == name
        rgb = NormalizationSettings(image_type="rgb", percentile=percentile)
        assert rgb.method_name == f"rgb {name}"
    # -0.0 is the same percentile as 0.0 (the settings compare equal), so the same name.
    assert NormalizationSettings(percentile=(-0.0, 100.0)).method_name == "percentile 0-100"
