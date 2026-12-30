# How to use morphobricks-normalization

This guide installs the library, fits the normalization parameters of every biological repeat
from a preprocessing run's statistics file, applies them to an image, and shows how to change the
settings and check the result. Every rule and function is in the [contract](advanced/contract.md).

## Before you start

The library is a Python API, without notebooks, command line or folder walking. It takes pixel
arrays, statistics and settings, and returns statistics, parameters, warnings and new arrays;
source images are never modified. morphobricks-preprocessing and CellPatcher call it for you: use
it directly to fit or apply parameters in your own code.

You need Python 3.11 to 3.14, Git and an internet connection. The scope `biological_repeat` also
needs the `plane_histograms.parquet` of a preprocessing run; the scopes `fov`, `plane` and `patch`
work from pixel arrays.

**What you decide.** The method, the scope and the pooling. The default scope,
`biological_repeat`, applies one rescaling per biological repeat, shared by its conditions, to
reduce intensity differences between repeats; differences between those conditions are not
rescaled away. Choose it only when the biological repeats were prepared and acquired under the
same circumstances, as confirmed in the preprocessing brick.

## Installation

Install into a new Python virtual environment (the package is on GitHub, not on a package index):

```bash
python -m pip install "morphobricks-normalization @ git+https://github.com/CellMigrationLab/morphobricks-normalization.git@v0.13.0"
```

The stain presets that need scikit-image ([contract, section 3.4](advanced/contract.md#34-image-to-scalar-presets-stainpy-plan-n67-n68-n69)) come with the extra `histology`:

```bash
python -m pip install "morphobricks-normalization[histology] @ git+https://github.com/CellMigrationLab/morphobricks-normalization.git@v0.13.0"
```

## Prepare your inputs

Run morphobricks-preprocessing on your experiment
([Organise your data](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/organise-your-data.md),
[Register your dataset](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/usage.md));
its output folder holds `plane_histograms.parquet`. No images yet?
[Example data](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/advanced/example-data.md)
gives 12 small public images and the code that makes a run of them. A table of an older schema
version is refused, not converted: run preprocessing again.

**Which biological repeats belong together.** The scope `biological_repeat` fits one set of
parameters per repeat group: the biological repeats of the different conditions that were prepared
and imaged together. `repeat_groups` maps each `(condition, biological_repeat)` folder pair to its
group ([contract, section 4.2](advanced/contract.md#42-repeat-groups)). Take the pairing you
confirmed in preprocessing from the run (here the one of the example data).
`RunInputs` belongs to morphobricks-preprocessing, which this package does not install. Install it first:

```bash
python -m pip install "morphobricks-preprocessing @ git+https://github.com/CellMigrationLab/morphobricks-preprocessing.git@v0.12.0"
```

```python
from morphobricks_preprocessing import RunInputs

run = "example/my_experiment_MorphoBricks_Preprocessing"
repeat_groups = RunInputs.open(run).repeat_groups().groups
statistics_file = f"{run}/plane_histograms.parquet"
```

With `repeat_groups=None` the repeats are paired by folder name. Use it only when matching folder
names are the same biological repeat: otherwise it splits repeats that belong together (`ctrl/rep1`
and `treated/experiment_23` below) and joins repeats that do not (a `rep1` of each condition
prepared on different days), and the parameters are fitted on the wrong pixels.

## Your first analysis

Fit the parameters of each repeat group with the percentile method. Here the pairing and the file
name are written out, so the example does not need preprocessing installed. For your own run, use
the lines above, and replace the group `A` and the channel `DNA` with your own (`repeat_01` and
`DNA` in the example data).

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

`parameters` holds each group's parameters by its name; `to_columns()` gives them as text columns
(`Normalization_Offset_DNA`, `Normalization_Scale_DNA`), and `issues` the fit's warnings.
`warnings` holds the settings' warnings, `group_warnings` those of the grouping.
`apply` returns a new float32 array: normalize each image with the parameters of its own group,
and give the channel ID of each entry along `channel_axis` for several channels
(`apply(pixels, channel_axis=0, channels=["DNA", "ACTIN"])`). Every function is in the
[contract, section 2](advanced/contract.md#2-interface).

No user-facing notebook is available.

## Change the settings

The settings, their defaults, units and help are declared once, in the package's `defaults.toml`
([contract, section 8.3](advanced/contract.md#83-run-level)). Every MorphoBricks brick loads,
changes and saves its settings with the same functions:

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

`NormalizationSettings.to_settings()` gives the mapping of existing settings for `save_settings`.

## Check that it worked

- `fit` returns one set of parameters per group. Another brick reads the columns of
  `to_columns()` back with `Parameters.from_columns`.
- Warnings are `Issue` objects (`severity`, `code`, `message`, `items`, `action`); processing
  continues. `repeat_missing_conditions` names a repeat group without images of every condition,
  often the sign of a wrong pairing. `approximate_parameters` marks parameters from inexact
  histograms, and `planes_without_finite_pixels` excluded planes. Every code is in the
  [contract, section 9.2](advanced/contract.md#92-warnings).
- The intensity checks (`intensity_checks`) are prompts to look, not verdicts.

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

Every error is in the [contract, section 9.1](advanced/contract.md#91-errors).
