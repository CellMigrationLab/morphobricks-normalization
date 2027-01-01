# morphobricks-normalization

Brightness scaling (normalization) and intensity checks of MorphoBricks, as one Python library.

## What brightness scaling is for

Images differ in overall brightness for technical reasons: staining, exposure, laser power, the day.
Scaling computes `(pixel - offset) / scale` for each channel (by default the offset is the 1st
percentile of the pixels and the scale the distance from it to the 99.8th), so that an image model or
a later step gets images in a similar range.

**Do not use it when brightness is your result** (how much protein, how much stain). Measure the raw
pixel values then, and compare only images taken with the same settings and staining, best within a
biological repeat. A scaled value is not an amount: twice as bright is no longer twice the number.

## Do you need this library?

Most people never call it. [CellPatcher](https://github.com/CellMigrationLab/CellPatcher) does it for
you, and so does the MorphoBricks program that runs image models; morphobricks-preprocessing uses it
for its brightness checks. Your source images are never modified. The setting that matters most is the
**scope**: which images share one scaling.

- CellPatcher: off by default. In its notebook, step 2, card **Normalization**, tick
  **Normalize the patches** and choose **Statistics from**
  ([more](https://github.com/CellMigrationLab/CellPatcher/blob/main/docs/advanced/normalization.md)).
- Image models: on by default, per biological repeat (RGB images are only divided by 255). The setting
  is `scope` under `normalization`.

| Scope | Scaled together | Brightness difference that stays | Removed or reduced |
|---|---|---|---|
| `biological_repeat` (default) | A repeat group: one biological repeat of every condition | Between the conditions and images of one group | Between groups |
| `fov` | One image (field of view): all its Z and time planes | Between its planes | Between images, so also between conditions and repeats |
| `plane` | One Z and time plane | Within the plane | As `fov`, and over depth and time |
| `patch` | One patch | Within the patch | As `fov`, and between the patches of one image |

With `per_time_point` (off by default; in CellPatcher, **Normalize each time point separately**), each
time point is scaled on its own, so differences over time are removed or reduced too.

`biological_repeat` keeps the difference between conditions only if each group holds all of them,
stained and imaged the same way. It needs paired repeats: if each condition has its own repeats, the
difference between conditions is removed or reduced.

![Input, a whole JUMP field of view or CellPatcher patches; the four recipes (minmax, percentile, zscore, robust_zscore) as histograms of the same field; the four scopes (biological repeat, FOV, plane, patch) as groups of images that share one fit; and the output, offset and scale per repeat and the normalized field](docs/images/normalization_jump_repeats.png)

*JUMP Target2 (cpg0016-jump), Mito, DMSO E08 and BI-2536 D07, field f01 of plates BR00121438, BR00121430 and BR00121427 (three biological repeats).*

## In Python

The input is a pixel array, or the `plane_histograms.parquet` of
[morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing). You get
offsets, scales, scaled arrays and warnings ([every column](docs/output-tables.md)).

```bash
python -m pip install "morphobricks-normalization @ git+https://github.com/CellMigrationLab/morphobricks-normalization.git@v0.13.0"
```

```python
import numpy as np
from morphobricks_normalization import NormalizationSettings, fit

pixels = np.random.default_rng(0).normal(500, 50, (64, 64))  # one image of the channel DNA
parameters = fit(pixels, NormalizationSettings(scope="fov"), channels=["DNA"])
normalized = parameters.apply(pixels, channels=["DNA"])
```

[The guide](docs/usage.md) goes from a preprocessing run to a scaled image.

Pre-alpha: interfaces and file formats may change. Flat-field, background and illumination correction
are not done here. Developers: [contract](docs/advanced/contract.md),
[decisions](docs/developer/plan.md), [CHANGELOG](CHANGELOG.md), [AGENTS.md](AGENTS.md).
