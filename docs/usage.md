# How to use morphobricks-normalization

morphobricks-normalization computes normalization parameters from per-plane intensity
statistics and applies them to pixel arrays. This guide installs the library, fits the
parameters of every biological repeat from a preprocessing run's statistics file, and shows how
to change the settings and check the result. Source images are never modified.

## Before you start

The library is a Python API: it has no widgets, notebooks, command line or folder walking. It
receives pixel arrays, statistics and settings, and returns statistics, parameters, warnings
and normalized arrays. morphobricks-preprocessing and CellPatcher call it for you; use it
directly when you fit or apply parameters in your own Python code.

**What you need.**

- Python 3.11 to 3.14, Git and an internet connection (the package is installed from GitHub,
  not from a package index).
- For the scope `biological_repeat`, the statistics file `plane_histograms.parquet` of a
  preprocessing run. The scopes `fov`, `plane` and `patch` work from pixel arrays.

**What you decide.** The method, the scope and the pooling. The default scope,
`biological_repeat`, applies one rescaling per biological repeat, shared by its conditions, to
reduce intensity differences between repeats; differences between those conditions are not
rescaled away. Choose it only when the biological repeats were prepared and acquired under the
same circumstances, as confirmed in the preprocessing brick.

## Installation

Install into a new Python virtual environment:

```bash
python -m pip install "morphobricks-normalization @ git+https://github.com/CellMigrationLab/morphobricks-normalization.git@v0.13.0"
```

The optional `histology` extra (scikit-image, for the stain presets) and the development
install are on the [advanced installation page](advanced/installation.md).

## Prepare your inputs

The statistics file is written by morphobricks-preprocessing: run it on your experiment, and
give this library the `plane_histograms.parquet` of its output folder. How to prepare and run
preprocessing is on its pages [Organise your data](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/organise-your-data.md)
and [Register your dataset](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/usage.md).
No images yet? [Example data](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/advanced/example-data.md)
gives 12 small public images and the code that makes a preprocessing run of them.
The file must be schema version 6; a table of an older version (`plane_histograms.csv`, or a
Parquet table of versions 1 to 5) is refused, not converted: run preprocessing again.

Every rule of the file, the scopes, the repeat groups and the image types is in the
[contract](advanced/contract.md).

## Your first analysis

Fit the parameters of each repeat group from the statistics file, with the percentile method and
the pixels of all its planes pooled.

**Which biological repeats belong together.** The scope `biological_repeat` fits one set of
parameters per repeat group: the biological repeats of the different conditions that were
prepared and imaged together, as you confirmed them in the preprocessing brick. Give that
pairing as `repeat_groups`, which maps each `(condition, biological_repeat)` folder pair of the
statistics file to its repeat group ([contract, section 4.2](advanced/contract.md#42-repeat-groups)).
This library never reads the experiment design itself. With a preprocessing run, take the mapping
and the statistics file from its output folder (here the one of the example data). `RunInputs`
belongs to morphobricks-preprocessing, which the command above does not install. Skip this block,
or install it first:

```bash
python -m pip install "morphobricks-preprocessing @ git+https://github.com/CellMigrationLab/morphobricks-preprocessing.git@v0.12.0"
```

```python
from morphobricks_preprocessing import RunInputs

run = "example/my_experiment_MorphoBricks_Preprocessing"
repeat_groups = RunInputs.open(run).repeat_groups().groups
statistics_file = f"{run}/plane_histograms.parquet"
```

The next example works without it: the pairing and the file name are written out for an
experiment with two conditions. For your own run, replace them with the lines above, and the group `A` and the channel `DNA` with your own (`repeat_01` and `DNA` in the example
data). With `repeat_groups=None` the repeats are paired by folder name instead: rows of different
conditions with the same `biological_repeat` folder name are one group. Use `None` only when
matching folder names are the same biological repeat. Otherwise it
splits repeats that belong together (`ctrl/rep1` and `treated/experiment_23` below) and joins
repeats that do not (a `rep1` of each condition prepared on different days), and the parameters
are fitted on the wrong pixels.

<!-- usage: first-analysis -->
```python
import numpy as np

from morphobricks_normalization import NormalizationSettings, check_settings, fit, scope_groups
from morphobricks_normalization import group_name, read_plane_histograms

# The pairing confirmed in the preprocessing brick: (condition, biological_repeat) -> group.
repeat_groups = {
    ("ctrl", "rep1"): "A",
    ("treated", "experiment_23"): "A",
    ("ctrl", "rep2"): "B",
    ("treated", "experiment_24"): "B",
}
statistics_file = "plane_histograms.parquet"
settings = NormalizationSettings(pooling="pixels")  # scope biological_repeat, the default
warnings = check_settings(settings, statistics_file=True)
records = read_plane_histograms(statistics_file)
groups, group_warnings = scope_groups(records, settings, repeat_groups=repeat_groups)
parameters = {}
for key, rows in groups.items():
    parameters[group_name(key)] = fit(rows, settings, group=group_name(key))
for name, fitted in parameters.items():
    print(name, fitted.to_columns(), [issue.code for issue in fitted.issues])

# Normalize an image of group A with group A's parameters: one 2D plane of the channel DNA,
# as your image reader returns it (here a stand-in array).
pixels = np.full((64, 64), 1500, dtype=np.uint16)
normalized = parameters["A"].apply(pixels, channels=["DNA"])
```

`warnings` holds the settings' warnings (with this scope, `biological_repeat_scope`), and
`group_warnings` those of the grouping: `repeat_missing_conditions` names a repeat group without
images of every condition, often the sign of a pairing that does not match the statistics file.
`parameters` keeps the parameters of every group by its name; `to_columns()` gives them as text
columns, for example `Normalization_Offset_DNA` and `Normalization_Scale_DNA` for a channel
`DNA`, and `issues` the fit's own warnings. `apply` returns a new float32 array and never
modifies the input: normalize each image with the parameters of its own repeat group, and give
the channel ID of each entry along `channel_axis` for an image with several channels
(`apply(pixels, channel_axis=0, channels=["DNA", "ACTIN"])`). Every function is listed in the
[contract, section 2](advanced/contract.md#2-interface).

No user-facing notebook is available.

## Change the settings

The settings, their defaults, units and help are declared once, in the package's
`defaults.toml`. Load them, modify them, then run, with the same functions every MorphoBricks
brick exposes:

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
`load_settings` refuses what `to_dict()` wrote and says what to write instead. Through
MorphoFeature the same file gives the same parameters, through the same `request_parameters`.

## Check that it worked

- `fit` returns one set of parameters per group; `group_name(key)` names it, and
  `to_columns()` gives the parameter columns other bricks store and read back with
  `from_columns`.
- Warnings are returned as `Issue` objects (`severity`, `code`, `message`, `items`, `action`):
  processing continues and the calling brick reports them. `approximate_parameters` marks
  parameters from inexact histograms (`normalization_exact = false`);
  `repeat_missing_conditions` a repeat group without images from every condition;
  `planes_without_finite_pixels` excluded planes. The intensity checks (`intensity_checks`)
  are prompts to look, not verdicts.
- Every warning code is in the [contract, section 9.2](advanced/contract.md#92-warnings).

## If something does not work

Errors are raised before any pixel is normalized, with a message that names the file, image,
group or value and suggests an action.

| Symptom | Reason | Action |
|---|---|---|
| `MethodNotAllowedError` about the biological-repeat scope | The scope `biological_repeat` needs `plane_histograms.parquet`, which was not given. | Run preprocessing on the experiment, or use the `fov`, `plane` or `patch` scope. |
| `MethodNotAllowedError` with `rgb` | RGB images are normalized with StarDist's percentile method only. | Use the method `percentile`. |
| `PlaneHistogramsError` (`schema_version_refused`) | The table was written with schema version 1 to 5. | Run preprocessing again: it recomputes the table as `plane_histograms.parquet` (schema 6). |
| `PlaneHistogramsError` (another `reason`) | The file breaks a rule of the statistics file; the message names the row, column and rule. | Run preprocessing again. |
| `ChannelScopeIncompleteError` (`A_SCOPE_INCOMPLETE`) | Only some planes of a group have a channel to fit. | Fit groups whose planes all have it, choose `channels=[...]` without it, or `partial_channels='planes_with_channel'`. |
| `ValueError` naming a missing `(condition, biological_repeat)` | A pair is missing from `repeat_groups`. | Update the experiment design in the preprocessing brick. |
| `ImportError` naming `pyarrow>=18` | pyarrow is missing when a table is read or written. | Install the package as above; it depends on pyarrow. |
| `NoValidPixelsError` | A group has no finite pixels. | Check the images of that group. |

Every error is in the [contract, section 9.1](advanced/contract.md#91-errors). The rest of the
documentation is listed in the [advanced index](advanced/README.md).
