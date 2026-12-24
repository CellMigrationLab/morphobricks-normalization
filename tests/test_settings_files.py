"""Load, modify, save and pass settings (MorphoBricks-Spec ADR 0011), and the scope words."""

import dataclasses
import json
import tomllib
import warnings
from importlib import resources

import numpy as np
import pytest

from morphobricks_normalization import NormalizationSettings, Parameters, fit, scope_groups
from morphobricks_normalization import settings as brick
from morphobricks_normalization._brick_settings import SettingsError, read_defaults
from morphobricks_normalization.normalization import NORMAL_CONSISTENCY
from morphobricks_normalization.scope_words import DEFAULT_SCOPE, SCOPES
from simulation import cached_design

IMAGE_NOTICE = "scope 'image' is now called 'fov'"


def declared():
    with resources.as_file(resources.files("morphobricks_normalization") / "defaults.toml") as path:
        return read_defaults(path)


def test_the_defaults_file_is_package_data_with_only_a_common_section():
    files = resources.files("morphobricks_normalization")
    assert (files / "defaults.toml").is_file()
    assert (files / "_brick_settings.PIN").is_file()
    assert list(declared()) == ["common"]


def test_the_defaults_file_equals_the_dataclass_field_defaults():
    """One source: every field is declared, with the dataclass's default, and nothing else."""
    entries = declared()["common"]
    fields = {field.name: field.default for field in dataclasses.fields(NormalizationSettings)}
    assert set(entries) == set(fields)
    for name, default in fields.items():
        entry = entries[name]
        assert entry.has_default, name
        value = tuple(entry.default) if isinstance(default, tuple) else entry.default
        assert value == default and type(value) is type(default), name
        assert entry.help.strip(), name


def test_the_copies_of_defaults_are_held_equal():
    entries = declared()["common"]
    assert tuple(entries["percentile"].default) == brick.DEFAULT_PERCENTILE == (1.0, 99.8)
    assert entries["consistency"].default == NORMAL_CONSISTENCY
    assert entries["scope"].default == DEFAULT_SCOPE == "biological_repeat"
    assert entries["percentile"].unit == "%" and entries["consistency"].unit == "1"


def test_the_scope_words_are_the_shared_ones():
    assert SCOPES == ("biological_repeat", "fov", "plane", "patch")
    assert brick.SCOPES is SCOPES
    assert NormalizationSettings().scope == "biological_repeat"


def test_default_settings_give_the_dataclass_defaults():
    settings = brick.default_settings()
    assert settings == brick.load_settings() == brick.load_settings({})
    assert settings["settings_version"] == 1
    assert NormalizationSettings(**brick.request_parameters(settings)) == NormalizationSettings()


def test_load_modify_save_load_gives_the_same_parameters(tmp_path):
    """The user story of ADR 0011: load, modify, then run (conformance item 4)."""
    path = tmp_path / "normalization.toml"
    path.write_text('settings_version = 1\n[common]\nmethod = "zscore"\n', encoding="utf-8")
    loaded = brick.load_settings(path)
    modified = brick.update_settings(loaded, {"common": {"scope": "fov", "per_time_point": True}})
    assert loaded["common"]["scope"] == "biological_repeat"  # left unchanged
    for suffix in (".toml", ".json"):
        saved = brick.save_settings(modified, tmp_path / f"settings_used{suffix}")
        again = brick.load_settings(saved)
        assert again == json.loads(json.dumps(modified))
        run = NormalizationSettings(**brick.request_parameters(again))
        assert run == NormalizationSettings(method="zscore", scope="fov", per_time_point=True)
    _, records = cached_design(n_times=2, dtype=np.uint8)
    groups, _ = scope_groups(records, run)
    key, members = next(iter(groups.items()))
    alone = fit(members, NormalizationSettings(method="zscore", scope="fov", per_time_point=True))
    assert fit(members, run) == alone and len(key) == 2


def test_to_settings_round_trips_through_a_file(tmp_path):
    for settings in (
        NormalizationSettings(),
        NormalizationSettings(method="robust_zscore", consistency=2.0, scope="plane"),
        NormalizationSettings(image_type="rgb", percentile=(-0.0, 99.0), scope="patch"),
        NormalizationSettings(pooling="conditions", partial_channels="planes_with_channel"),
    ):
        path = brick.save_settings(settings.to_settings(), tmp_path / "s.toml")
        back = NormalizationSettings(**brick.request_parameters(brick.load_settings(path)))
        assert back == settings
        assert "-0.0" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"common": {"purpose": "x"}}, "common.purpose is not a setting"),
        ({"rgb": {"method": "zscore"}}, "unknown section"),
        ({"settings_version": 2}, "settings_version 2 is not 1"),
        ({"common": {"scope": "condition"}}, "Scope 'condition' does not exist"),
        ({"common": {"image_type": "rgb", "method": "zscore"}}, "StarDist's percentile"),
        ({"common": {"percentile": [99, 1]}}, "Expected 0 <= low < high <= 100"),
    ],
)
def test_unknown_keys_and_invalid_values_are_refused_naming_them(changes, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        brick.load_settings(changes)
    with pytest.raises(ValueError, match=message):
        brick.update_settings(brick.default_settings(), changes)
    if "settings_version" not in changes and set(changes) == {"common"}:
        bad = brick.default_settings()
        bad["common"].update(changes["common"])
        with pytest.raises(ValueError, match=message):
            brick.save_settings(bad, tmp_path / "bad.toml")
        assert not (tmp_path / "bad.toml").exists()


def test_settings_errors_are_value_errors():
    assert issubclass(SettingsError, ValueError)


def test_the_old_scope_word_is_read_as_fov_and_never_written(tmp_path):
    path = tmp_path / "old.toml"
    path.write_text('[common]\nscope = "image"\n', encoding="utf-8")
    with pytest.warns(DeprecationWarning, match=IMAGE_NOTICE):
        settings = brick.load_settings(path)
    assert settings["common"]["scope"] == "fov"
    with pytest.warns(DeprecationWarning, match=IMAGE_NOTICE):
        changed = brick.update_settings(settings, {"common": {"scope": "image"}})
    assert changed["common"]["scope"] == "fov"
    raw = brick.default_settings()
    raw["common"]["scope"] = "image"
    with pytest.warns(DeprecationWarning, match=IMAGE_NOTICE):
        written = brick.save_settings(raw, tmp_path / "new.toml")
    assert tomllib.loads(written.read_text(encoding="utf-8"))["common"]["scope"] == "fov"
    assert raw["common"]["scope"] == "image"  # the caller's mapping is left unchanged
    with pytest.warns(DeprecationWarning, match=IMAGE_NOTICE):
        assert NormalizationSettings(scope="image") == NormalizationSettings(scope="fov")


def test_old_parameter_rows_with_the_image_scope_read_as_fov():
    settings = NormalizationSettings(method="zscore", scope="fov")
    with pytest.warns(DeprecationWarning, match=IMAGE_NOTICE):
        old = Parameters("z-score", "image", "a.tif", True, (1.0,), (2.0,), ("DNA",))
    columns = old.to_columns()
    assert old.scope == "fov" and columns["normalization_scope"] == "fov"
    columns["normalization_scope"] = "image"  # as written by v0.8.0 and earlier
    with pytest.warns(DeprecationWarning, match=IMAGE_NOTICE):
        back = Parameters.from_columns(columns, settings)
    assert back == old and back.scope == "fov"
    with warnings.catch_warnings(), pytest.raises(ValueError, match="settings use scope 'plane'"):
        warnings.simplefilter("ignore", DeprecationWarning)
        Parameters.from_columns(columns, NormalizationSettings(method="zscore", scope="plane"))


def test_a_flat_to_dict_mapping_stays_readable_with_its_old_meaning():
    old = {
        "library_version": "0.8.0",
        "image_type": "fluorescence",
        "method": "percentile",
        "percentile": [2.0, 98.0],
        "scope": "image",
        "per_time_point": True,
    }
    with pytest.warns(DeprecationWarning) as notices:
        settings = brick.load_settings(old)
    messages = [str(notice.message) for notice in notices]
    assert any("flat normalization settings mapping" in m for m in messages)
    assert any(IMAGE_NOTICE in m for m in messages)
    assert all(notice.filename == __file__ for notice in notices)  # points at the caller
    assert settings["common"]["scope"] == "fov" and "library_version" not in settings["common"]
    run = NormalizationSettings(**brick.request_parameters(settings))
    assert run == NormalizationSettings(percentile=(2.0, 98.0), scope="fov", per_time_point=True)
    # A missing scope was the old default, image, so the file keeps meaning fov.
    with pytest.warns(DeprecationWarning):
        assert brick.load_settings({"method": "zscore"})["common"]["scope"] == "fov"


def test_to_dict_and_from_dict_are_removed_and_their_mapping_stays_readable():
    # Removed in v0.10.0 (deprecated in v0.9.0); what to_dict() wrote still loads.
    assert not hasattr(NormalizationSettings, "to_dict")
    assert not hasattr(NormalizationSettings, "from_dict")
    flat = {"method": "minmax", "scope": "fov", "per_time_point": False}
    with pytest.warns(DeprecationWarning, match="flat normalization settings mapping"):
        loaded = brick.load_settings(flat)
    assert NormalizationSettings(**brick.request_parameters(loaded)) == NormalizationSettings(
        method="minmax", scope="fov"
    )


def test_the_plane_scope_groups_one_plane_and_ignores_per_time_point():
    plane = NormalizationSettings(method="minmax", scope="plane", per_time_point=True)
    assert plane.per_time_point is False
    _, records = cached_design(n_times=2, dtype=np.uint8)
    groups, issues = scope_groups(records, plane)
    assert issues == []
    assert sorted(key[0] for key in groups) == sorted(r.plane_id for r in records)
    assert all(len(members) == 1 for members in groups.values())
    key, (record,) = next(iter(groups.items()))
    parameters = fit([record], plane, group=key[0])
    assert parameters.scope == "plane" and parameters.group == record.plane_id
    assert parameters.to_columns()["normalization_scope"] == "plane"
    # A plane's own pixels give the same parameters as its row.
    pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
    from_pixels = fit(pixels, plane, channels=["DNA"])
    assert from_pixels.offset == (0.0,) and from_pixels.scale == (63.0,)


def test_the_new_default_needs_the_statistics_file_for_pixels():
    """The breaking change: pass scope='fov' for the behaviour of v0.8.0 and earlier."""
    pixels = np.arange(16, dtype=np.uint8).reshape(4, 4)
    with pytest.raises(ValueError, match="biological-repeat scope needs"):
        fit(pixels, NormalizationSettings(), channels=["DNA"])
    assert fit(pixels, NormalizationSettings(scope="fov"), channels=["DNA"]).scope == "fov"


def test_declared_settings_reads_the_defaults_file_of_the_named_package(tmp_path, monkeypatch):
    package = tmp_path / "another_brick"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "defaults.toml").write_text(
        'settings_version = 1\n[common.size]\ndefault = 3\nunit = "px"\nhelp = "A size."\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(tmp_path)
    assert brick.declared_settings("another_brick")["common"]["size"].default == 3
    assert brick.declared_settings("another_brick") is brick.declared_settings("another_brick")
    assert brick.declared_settings("morphobricks_normalization") == declared()
