# How to use morphobricks-normalization

For people who write Python. Every rule is in the [contract](advanced/contract.md), for developers.

## Before you start

First read [what scaling is for and when not to use it](../README.md#what-brightness-scaling-is-for).
There is no notebook or command line here.

You need Python 3.11 to 3.14, Git and an internet connection.

### Choose the scope: what happens to brightness

Differences in brightness are kept between images that share a scaling, and removed or reduced between
images that do not: [what each scope keeps](../README.md#do-you-need-this-library).

For `biological_repeat`:

- **Within each repeat, all conditions must be prepared and imaged the same way** (staining,
  exposure, laser power). Repeats may differ from each other: reducing that difference, technical or
  biological, is the purpose.
- **The repeats must be paired.** If each condition has its own repeats, every group holds one
  condition, and the difference in brightness between conditions is removed or reduced. Compare the
  values before normalization instead, if all conditions were stained and imaged with the same settings.
- **Repeats with the same name in two conditions are taken as paired.** Conditions from different
  preparations (donor, day) need different repeat names, and the unpaired design in
  [MorphoCoverage](https://github.com/CellMigrationLab/MorphoCoverage).

### Choose the method

Each channel gets an offset and a scale, and `normalized = (pixel - offset) / scale`.

| Method | Offset | Scale | Result |
|---|---|---|---|
| `percentile` (default) | 1st percentile | 99.8th percentile - 1st percentile | Mostly 0 to 1; a few very bright or dark pixels have little effect |
| `minmax` | Minimum | Maximum - minimum | 0 to 1; one extreme pixel changes everything |
| `zscore` | Mean | Standard deviation | Mean 0, standard deviation 1 |
| `robust_zscore` | Median | MAD x 1.4826 | Median 0; extreme pixels have little effect |

MAD is the median distance to the median. "Result" is for all the pixels of a group together. RGB
images take `percentile` only, with one offset and one scale for the three colours.

Offset and scale are in the pixel values of your images; normalized values have no unit. Nothing is
cut off: values below 0 or above 1 are normal (`apply(..., clip=(0, 1))` limits them).

`pooling` matters for `biological_repeat` only: with `pixels` (default) each pixel counts once, so a
condition with more images weighs more; with `conditions` each condition weighs the same.

## Installation

In a new Python environment, install morphobricks-preprocessing; it installs this library too:

```bash
python -m pip install "morphobricks-preprocessing @ git+https://github.com/CellMigrationLab/morphobricks-preprocessing.git@v0.13.0a1"
```

For arrays without a preprocessing run (scopes `fov`, `plane`, `patch`), this library alone is
enough; `[histology]` adds the
[stain presets](advanced/contract.md#34-image-to-scalar-presets-stainpy-plan-n67-n68-n69).

```bash
python -m pip install "morphobricks-normalization @ git+https://github.com/CellMigrationLab/morphobricks-normalization.git@v0.13.0"
```

## Prepare your inputs

[Organise your data](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/organise-your-data.md)
and [register your dataset](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/usage.md):
you confirm there which repeats belong together.

## Your first analysis

No run yet? In an empty folder, run the Python block of the
[example data](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/v0.13.0a1/docs/advanced/example-data.md),
then the block below from the same folder. With your own run, replace the run folder.
The pairing of the repeats is read from the run.
Z-stacks must be projected in preprocessing: a stack kept whole has no histograms to fit.

<!-- usage: first-analysis -->
```python
import csv

from morphobricks_normalization import NormalizationSettings, check_settings, fit
from morphobricks_normalization import group_name, scope_groups
from morphobricks_preprocessing import RunInputs

run = RunInputs.open("example/my_experiment_MorphoBricks_Preprocessing")
repeat_groups = run.repeat_groups().groups  # (condition, biological repeat) -> repeat group

# Fit: one offset and one scale per channel and repeat group.
settings = NormalizationSettings(scope="biological_repeat", method="percentile")
# RGB images: add image_type="rgb" above, or each colour is rescaled on its own and the colours change.
warnings = check_settings(settings, statistics_file=True)
groups, group_warnings = scope_groups(run.histograms(), settings, repeat_groups=repeat_groups)
parameters = {
    group_name(key): fit(records, settings, group=group_name(key))
    for key, records in groups.items()
}
for issue in warnings + group_warnings + [i for p in parameters.values() for i in p.issues]:
    print(issue.message, issue.action, sep="\n", end="\n\n")

# Apply: an image takes the parameters of its own repeat group.
image = run.fovs()[0]
group = repeat_groups[image.key[:2]]  # its condition and biological repeat
pixels = run.read_plane(image)  # channels, Y, X; for a time series also give t=
normalized = parameters[group].apply(pixels, channel_axis=0, channels=image.channel_ids)

# Save the offsets and scales, one row per repeat group.
rows = [fitted.to_columns() for fitted in parameters.values()]
columns = list(dict.fromkeys(name for row in rows for name in row))  # the channels of every group
with open("normalization_parameters.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
```

`normalized` is a new float32 array. The CSV file holds `Normalization_Offset_<channel>` and
`Normalization_Scale_<channel>` ([all columns](output-tables.md)); keep it outside the run folder.
`Parameters.from_columns(row, settings)` reads a row back. For scaled patches as files, use
[CellPatcher](https://github.com/CellMigrationLab/CellPatcher).

From `plane_histograms.parquet` alone (`read_plane_histograms`), give `repeat_groups` yourself: each
`(condition, biological_repeat)` to a group name. `None` pairs repeats with the same folder name.

## Change the settings

Every setting, its default and its help: [contract, section 8.3](advanced/contract.md#83-run-level).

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
normalization = NormalizationSettings(**request_parameters(settings))
```

A settings file may hold only what it changes (`settings_version` stays); an unknown key is refused.

## Check that it worked

- Read the warnings: each says what happened and what you can do; processing continues.
  `repeat_missing_conditions` means that some repeat groups lack a condition: the pairing is
  incomplete, or the repeats are not paired (see [the scope](#choose-the-scope-what-happens-to-brightness)).
  The installed v0.13.0 ends this warning with "no action is needed": not so if you compare brightness.
  Its `biological_repeat_scope` message means the conditions within each repeat, not the repeats with
  each other; "differences between those conditions are not rescaled away" holds only within one
  repeat group. Both messages are reworded in the next release.
  [Every warning](advanced/contract.md#92-warnings).
- Preprocessing runs the intensity checks for you and shows them in `report.html`. They are prompts
  to look at images, not verdicts. Exclude a repeat only for a technical fault you can name, never
  because it is brighter or dimmer, and report it.

## If something does not work

Errors are raised before any pixel is normalized, with a message that names the file, image,
group or value and suggests an action.

| Symptom | Reason | Action |
|---|---|---|
| `MethodNotAllowedError` about the biological-repeat scope | The scope `biological_repeat` needs `plane_histograms.parquet`, which was not given. | Run preprocessing on the experiment, or use the `fov`, `plane` or `patch` scope if you do not compare brightness between images. |
| `MethodNotAllowedError` with `rgb` | RGB images are normalized with StarDist's percentile method only. | Use the method `percentile`. |
| `PlaneHistogramsError` | The table is from an old version or breaks a rule; the message says which. | Run preprocessing again. |
| `ChannelScopeIncompleteError` (`A_SCOPE_INCOMPLETE`) | Only some planes of a group have a channel to fit. | Fit groups whose planes all have it, choose `channels=[...]` without it, or `partial_channels='planes_with_channel'`. |
| `ValueError` naming a missing `(condition, biological_repeat)` | A pair is missing from `repeat_groups`. | Update the experiment design in the preprocessing brick. |
| `NoValidPixelsError` | A group has no finite pixels. | Check the images of that group. |

Every error is in the [contract, section 9.1](advanced/contract.md#91-errors).
