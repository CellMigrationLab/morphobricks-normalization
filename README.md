# morphobricks-normalization

The normalization brick of MorphoBricks: one importable Python library with the
normalization methods for fluorescence and RGB microscopy images, the statistics those methods
need, intensity checks on those statistics, and the file format that carries statistics
between bricks.

- **morphobricks-preprocessing** runs this library over a dataset to write
  `plane_histograms.parquet` and to show the intensity checks in its notebook.
- **CellPatcher** reads the statistics and normalizes patches with this library.

The library has no widgets, notebooks or folder walking: it receives pixel arrays,
statistics and settings, and returns statistics, parameters, warnings and normalized arrays.
It never modifies source images. Image correction (flat-field, background, illumination) is
out of scope for now.

## Methods and scopes

| Image type | Methods |
|---|---|
| Fluorescence | min-max, percentile range (default 1–99.8), z-score, robust z-score, each channel separately |
| RGB | StarDist's percentile normalization (1–99.8), the three colour channels together |

Time series (opt-in): the brightness trend of a time series, and its correction by mean
equalisation or histogram matching against a reference time point (contract §3.7).

| Scope | Parameters from |
|---|---|
| `biological_repeat` (default) | One biological repeat across all conditions, technical repeats merged |
| `fov` | One field of view: all Z and T planes of one image (called `image` before v0.9.0) |
| `plane` | One Z and one T of one image |
| `patch` | The patch's own pixels |

These are the scope words every MorphoBricks brick shares (MorphoBricks-Spec ADR 0011). The old
word `image` is still read, as `fov`, with a `DeprecationWarning`, and is never written.

## Settings

The settings, their defaults, units and help are declared once, in the package's
`defaults.toml` (MorphoBricks-Spec ADR 0011). Load them, modify them, then run, with the same
functions every MorphoBricks brick exposes:

```python
from morphobricks_normalization import NormalizationSettings
from morphobricks_normalization.settings import (
    load_settings,
    request_parameters,
    save_settings,
    update_settings,
)

settings = load_settings()  # the defaults; or a .toml/.json file
settings = update_settings(settings, {"common": {"method": "zscore", "scope": "fov"}})
save_settings(settings, "normalization_settings.toml")  # the whole settings, next to results
run = NormalizationSettings(**request_parameters(settings))
```

A settings file may keep only what it changes; an unknown key is refused, naming it:

```toml
settings_version = 1

[common]
scope = "fov"
```

`NormalizationSettings.to_settings()` gives the mapping of existing settings for
`save_settings`. `to_dict()` and `from_dict()` were removed in v0.10.0 (deprecated in v0.9.0);
what `to_dict()` wrote stays readable by `load_settings`. Through MorphoFeature the same file
gives the same parameters, through the same `request_parameters`.

## Status

Pre-alpha; the latest release is v0.11.0. The library offers:

- supported pixel types, bin counts and per-plane histograms (`dtypes`, `histogram`), with a robust range and a range check;
- plane records, `plane_histograms.parquet` reading and writing, its content digest and pooling of group statistics (`records`, `parquet_io`, `pooling`): schema version 6 since v0.10.0, a Parquet table with the non-zero bins of each channel and their counts in two list columns (MorphoBricks-Spec ADR 0008; tables of versions 1 to 5, `plane_histograms.csv`, are refused and recomputed, see the CHANGELOG migration notes), channels named by canonical channel ID (ADR 0003);
- settings, scopes, repeat groups and `fit`, with `Parameters` (`apply`, `to_columns`, `from_columns`), for fluorescence and RGB images;
- per-image summaries and intensity checks, returned as `Issue` warnings;
- since v0.6.0, image-to-scalar stain presets (`stain`: H&E, picrosirius red, trichrome, colour
  projections and passthrough; optional extra `histology` for scikit-image; contract §3.4);
  since v0.6.1, `stain.check_options` checks a request before any pixel is read;
- since v0.7.0, the one region checker of every MorphoBricks brick (`regions.check_region`,
  `RegionEstimate` for a white or stain vector over an empty region) and the shared
  resolver-version refusal (`contracts.refuse_resolver_version`), MorphoBricks-Spec ADR 0005
  (contract §3.5);
- since v0.7.1, the optical-density helpers `optical_density.optical_density`,
  `optical_density.check_white` and `scalar_inputs.rgb_yxc` are stable API (contract §3.6), and
  the per-bin work of integer planes runs in NumPy int64 (same outputs, 1.3–1.5× faster);
  every written float writes `-0.0` as `0.0` (#105);
- since v0.8.0, the brightness of a time series (`time_series`: `frame_means`,
  `brightness_trend` and the opt-in corrections `equalise_brightness` and `match_histograms`;
  contract §3.7).

Release notes and migration notes are in [CHANGELOG.md](CHANGELOG.md).

Example:

```python
from morphobricks_normalization import NormalizationSettings, check_settings, fit, scope_groups
from morphobricks_normalization import group_name, read_plane_histograms

settings = NormalizationSettings(pooling="pixels")  # scope biological_repeat, the default
warnings = check_settings(settings, statistics_file=True)
records = read_plane_histograms("plane_histograms.parquet")
groups, group_warnings = scope_groups(records, settings, repeat_groups=None)
for key, rows in groups.items():
    parameters = fit(rows, settings, group=group_name(key))
    columns = parameters.to_columns()  # normalization_* and Normalization_*_<channel ID> columns
```

## Installation

```bash
pip install "git+https://github.com/CellMigrationLab/morphobricks-normalization.git@v0.11.0"
```

For development, from a clone:

```bash
pip install -e ".[dev]"
python -m pytest
```

## Documents

| Document | Content |
|---|---|
| [docs/developer/plan.md](docs/developer/plan.md) | Goals, milestones and the owner's decisions N1–N73 |
| [docs/advanced/contract.md](docs/advanced/contract.md) | Rules other bricks rely on: methods, scopes and repeat groups, image types, the statistics file, intensity checks, parameter columns, validation |
| [CHANGELOG.md](CHANGELOG.md) | Release notes and migration notes |
| [AGENTS.md](AGENTS.md) | Rules for anyone changing this repository |

## Related repositories

- [morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing)
- [CellPatcher](https://github.com/CellMigrationLab/CellPatcher)
