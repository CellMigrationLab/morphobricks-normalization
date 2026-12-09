# morphobricks-normalization

The normalization brick of MorphoBricks: one importable Python library with the
normalization methods for fluorescence and RGB microscopy images, the statistics those methods
need, intensity checks on those statistics, and the file format that carries statistics
between bricks.

## What it does

- **morphobricks-preprocessing** runs this library over a dataset to write
  `plane_histograms.parquet` and to show the intensity checks in its notebook.
- **CellPatcher** reads the statistics and normalizes patches with this library.

The library has no widgets, notebooks or folder walking: it receives pixel arrays,
statistics and settings, and returns statistics, parameters, warnings and normalized arrays.
It never modifies source images. Image correction (flat-field, background, illumination) is
out of scope for now.

### Methods and scopes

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

## What can you use it for?

Use it to make intensities comparable before a measurement depends on them: between the images
of one biological repeat, between biological repeats prepared and imaged on different days, or
within one image or patch. The scope decides which differences are removed and which are kept:
with the default `biological_repeat` scope, intensity differences between biological repeats
are removed and differences between conditions within a repeat are kept. The intensity checks
point at images or repeats that may have been stained or acquired differently, and the
time-series helpers measure, and on request correct, the brightness trend of a time-lapse.

![The Mito channel of one DMSO field from each of three JUMP Target2 biological repeats, as raw counts and after percentile normalization per biological repeat, with their pixel-intensity histograms](docs/images/normalization_jump_repeats.png)

Real data: JUMP Target2 (cpg0016-jump, source_4), DMSO well E08, field f01 of plates
BR00121438, BR00121430 and BR00121427, the biological repeats 2021_04_26, 2021_06_07 and
2021_07_26. The Mito channel (C4) is shown as raw counts on one display range (top), and
normalized (bottom) with the parameters of the [user guide](docs/usage.md)'s first analysis,
fitted per biological repeat from preprocessing's `plane_histograms.parquet`; right, the pixel
histograms of each field. The repeat imaged with the dimmest Mito staining (2021_04_26) comes
onto the same 0 to 1 range as the other two. Made by `tools/figures/readme_figure.py`.

## Supported inputs

- Pixel arrays of fluorescence images (each channel separately) or RGB images (three 8- or
  16-bit colour channels together), in the supported pixel types (`dtypes`).
- The statistics file `plane_histograms.parquet`, schema version 6, written by
  morphobricks-preprocessing; tables of versions 1 to 5 (`plane_histograms.csv`) are refused
  and recomputed by running preprocessing again.
- Settings: a settings file (TOML or JSON), a mapping, or `NormalizationSettings`.
- Optionally, region masks (`regions.check_region`) and stain options (`stain`, the
  `histology` extra).

## What you get

- Statistics: per-plane histograms with a robust range and a range check, and pooled group
  statistics.
- Normalization parameters per group (`fit`), as the `normalization_*` and
  `Normalization_*_<channel ID>` columns (`to_columns`), and normalized float arrays
  (`apply`); the input is never modified.
- Warnings and intensity checks, returned as `Issue` objects: processing continues and the
  calling brick reports them.

## Get started

[Read the entry guide](docs/usage.md): it installs the package and fits normalization
parameters from a preprocessing run's `plane_histograms.parquet` in Python. No user-facing
notebook is available: the library is used from Python, by morphobricks-preprocessing and
CellPatcher, and through MorphoFeature.

## Limitations

- Pre-alpha: interfaces and file formats may still change between releases.
- Image correction (flat-field, background, illumination) is out of scope for now.
- The `biological_repeat` scope removes intensity differences between biological repeats; use it
  only when the biological repeats were prepared and acquired under the same circumstances, as
  confirmed in the preprocessing brick.
- Intensity checks are warnings, not verdicts: they never change a result.
- Values left to measurement are marked provisional in the contract (`min_images`).

## Documentation

- [Entry guide](docs/usage.md): install, prepare your inputs, a first analysis, settings,
  checks and troubleshooting.
- [Advanced documentation](docs/advanced/README.md): the contract, the installation extras and
  the status of each release.
- [Developer documentation](docs/developer/README.md): the plan, the owner's decisions and the
  archive.
- Shared MorphoBricks documentation: not published yet.

| Document | Content |
|---|---|
| [docs/developer/plan.md](docs/developer/plan.md) | Goals, milestones and the owner's decisions N1–N73 |
| [docs/advanced/contract.md](docs/advanced/contract.md) | Rules other bricks rely on: methods, scopes and repeat groups, image types, the statistics file, intensity checks, parameter columns, validation |
| [CHANGELOG.md](CHANGELOG.md) | Release notes and migration notes |
| [AGENTS.md](AGENTS.md) | Rules for anyone changing this repository |

## Related repositories

- [morphobricks-preprocessing](https://github.com/CellMigrationLab/morphobricks-preprocessing)
- [CellPatcher](https://github.com/CellMigrationLab/CellPatcher)