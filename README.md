# morphobricks-normalization

The normalization methods, statistics and intensity checks of MorphoBricks, as one Python library.

## What it does

It fits and applies min-max, percentile, z-score and robust z-score normalization to fluorescence
images, and StarDist's percentile normalization to RGB images. morphobricks-preprocessing and
[CellPatcher](https://github.com/CellMigrationLab/CellPatcher) call it; source images are never modified.

Biologists never start this library themselves: they choose the method and the scope in the
program that uses the images, such as CellPatcher
([Normalization](https://github.com/CellMigrationLab/CellPatcher/blob/main/docs/advanced/normalization.md)).

## What can you use it for?

- **To compare brightness:** one rescaling per biological repeat reduces differences between
  repeats and keeps those between the conditions of the same repeat. It needs paired repeats: if
  each condition has its own repeats, the difference between conditions is removed or reduced.
- **To prepare images for an image model:** one rescaling per field of view, plane or patch removes
  or reduces the brightness differences between images. Do not compare brightness afterwards.

![Input, a whole JUMP field of view or CellPatcher patches; the four recipes (minmax, percentile, zscore, robust_zscore) as histograms of the same field; the four scopes (biological repeat, FOV, plane, patch) as groups of images that share one fit; and the output, offset and scale per repeat and the normalized field](docs/images/normalization_jump_repeats.png)

*JUMP Target2 (cpg0016-jump), Mito, DMSO E08 and BI-2536 D07, field f01 of plates BR00121438, BR00121430 and BR00121427 (three biological repeats); made by `tools/figures/readme_figure.py`.*

## Supported inputs

Pixel arrays, or the `plane_histograms.parquet` of [morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing).

## What you get

An offset and a scale per channel and group, both in the pixel values of your images; normalized
arrays, `(pixel - offset) / scale`, without unit; and warnings.

## Get started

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

[Read the entry guide](docs/usage.md) for the biological-repeat scope, settings and checks.

## Limitations

Pre-alpha: interfaces and file formats may change. Image correction (flat-field, background,
illumination) is out of scope. Use the biological-repeat scope only when, within each repeat, all
conditions were prepared and imaged the same way.

## Documentation

[Contract](docs/advanced/contract.md): every method, scope, file format, error and warning.
[Decisions](docs/developer/plan.md), [CHANGELOG](CHANGELOG.md) and [AGENTS.md](AGENTS.md): for
anyone changing this repository.
