# MorphoBricks Normalization Brick — Implementation Plan

> See also: [Preprocessing follow-up](archive/followup_preprocessing.md) (done) · [CellPatcher follow-up](archive/followup_cellpatcher.md) (done)

**Status:** implemented through v0.12.1 (Milestones 0 to 5 done; later changes in [CHANGELOG.md](../../CHANGELOG.md)); design brief simplified on 26 October 2026 (decisions N29–N40, §12), with
channels moved into columns on 27 October 2026 (N41–N45). The earlier
design with six modalities, two purposes, colour and stain methods and reference targets
(N4–N28) is withdrawn where §12 says so. A robust histogram range was added on 28 October
2026 (N54–N60). What is still to be measured is listed in §13.
**Scope:** one importable library with the normalization methods for fluorescence and RGB
microscopy images, the statistics they need, the intensity checks run on those statistics,
and the file formats that carry statistics between bricks.
**Out of scope:** image correction (flat-field, dark-field, background, illumination),
deferred (N3); user interfaces, which stay in the bricks that call the library.

## Instructions for implementation

Keep the library free of widgets, notebooks and file-system walking: it receives pixel arrays,
statistics and settings, and returns statistics, parameters, warnings and normalized arrays.
Never modify source images. Never apply a transformation the user did not choose. Implement
every algorithm once and reuse it for every scope and statistics source. Every error explains
in plain language what happened and what to do, in the style of the other MorphoBricks
bricks.

## 1. Role in MorphoBricks

```
morphobricks-preprocessing ──▶ plane_histograms.csv ──▶ CellPatcher ──▶ normalized patches
            │                 + experiment_design.csv        │
            └── calls ──▶ morphobricks-normalization ◀── calls
```

- **morphobricks-preprocessing** validates the input data and its balance, walks the folder
  structure, reads image metadata, asks the user to confirm the axis order, the image type,
  the biological repeats and the controls, optionally converts images to OME-Zarr, writes
  `plane_histograms.csv` and `experiment_design.csv`, and shows the intensity checks and
  plots of this library in its notebook.
- **morphobricks-normalization** (this brick) computes the statistics, owns the format of
  `plane_histograms.csv`, implements the methods and scopes, and computes the intensity
  checks.
- **CellPatcher** reads both files and normalizes patches with this library.

## 2. Concepts

| Term | Meaning |
|---|---|
| **Image type** | `fluorescence` or `rgb`, suggested from the metadata and confirmed by the user (§5). It decides the method. |
| **Method** | One normalization algorithm (§3). |
| **Scope** | Which pixels share one set of parameters: biological repeat, image or patch (§4). |
| **Repeat group** | The images of one biological repeat across every condition, technical repeats merged (§4.1). |
| **Plane** | One XYC plane: every channel of one image at one Z and T position. One row of a table (N41). |
| **Statistics** | Per-plane histograms computed once over the dataset, so parameters for any scope can be derived without rereading images (§7). |
| **Parameters** | An offset and a scale per channel (§8). |

Every method follows one interface:

- `fit(statistics, settings) → Parameters` for one group;
- `Parameters.apply(pixels) → normalized pixels`;
- `Parameters.to_columns() / from_columns()` so parameters are stored as named numeric columns
  and read back exactly (N21).

## 3. Methods

| Image type | Methods | Transform |
|---|---|---|
| `fluorescence` | min-max, percentile range (default 1–99.8), z-score, robust z-score: the four existing methods | `(x − offset) / scale`, each channel separately |
| `rgb` | StarDist percentile normalization only (N33) | `(x − P_low) / (P_high − P_low + 10⁻²⁰)`, with one `P_low` and one `P_high` for R, G and B together |

### 3.1 StarDist percentile normalization

StarDist normalizes its inputs with `csbdeep.utils.normalize`:

```python
mi = np.percentile(x, pmin, axis=axis, keepdims=True)
ma = np.percentile(x, pmax, axis=axis, keepdims=True)
x = (x - mi) / (ma - mi + 1e-20)  # float32, no clipping by default
```

Its examples use `pmin=1`, `pmax=99.8`. For RGB images they normalize "channels jointly" with
`axis=(0, 1, 2)`, so the percentiles are taken over all pixels of all three channels and every
channel gets the same offset and scale; colour ratios are kept.

In this library, `P_low` and `P_high` come from one pooled histogram of the R, G and B planes
of the group (§4), so the method works at every scope from `plane_histograms.csv` without
rereading images. It reproduces StarDist exactly (N40): the percentiles use NumPy's default
linear interpolation, computed from the cumulative counts (exact for 8- and 16-bit
histograms), and the scale includes the 10⁻²⁰ term, so a region without spread becomes 0
instead of being refused. The fluorescence methods keep the library's inverse-CDF percentiles
and zero-scale error.

Applying the parameters repeats CSBDeep's float32 arithmetic, so normalized RGB pixels are
bit-identical to StarDist's (N48). With equal weight per condition (§4.2) the same linear
rule uses the cumulative weights as positions, which gives the pixel rule exactly when every
weight is 1 (N49).

## 4. Scopes

| Scope | Pixels pooled | Removes differences between |
|---|---|---|
| `biological_repeat` | Every image of the repeat group: one biological repeat in every condition, technical repeats merged | Biological repeats; keeps the differences between conditions within a repeat |
| `fov` | One field of view: all Z and T planes of one image (`image` before v0.9.0) | Images |
| `plane` | One Z and one T of one image | Planes |
| `patch` | The patch's own pixels | Everything outside the patch |

`biological_repeat` is the default since v0.9.0 (N73; `image` was the default before).

There is no experiment, condition or technical-repeat scope (N29), no batch scope and no
per-stain scope (N12). Parameters are per channel for `fluorescence` and shared by R, G and B
for `rgb`. Time points are pooled by default, with an option to give each time point its own
group.

### 4.1 Repeat groups

- A repeat group is the same biological repeat across conditions. By default, repeats with the
  same folder name form one group (`2024_05_01` in `control` and in `treated`). When a repeat
  was acquired on different days for different conditions, the user pairs the repeats in the
  preprocessing brick (N30).
- A repeat found in only some conditions forms a group from those conditions alone, with a
  warning; the run is not blocked (N30).
- A condition without biological-repeat folders is one repeat labelled `single`. If every
  condition is like this, the user confirms that all images are one biological repeat, and
  the whole experiment is one repeat group (N31).
- Technical repeats are always merged within their biological repeat; a biological repeat
  without technical-repeat folders contributes its images directly (N31).
- The pairing and the user's confirmation are recorded in `experiment_design.csv`, written by
  the preprocessing brick (follow-up P3). The library receives the pairing as a mapping from
  `(condition, biological_repeat)` to the repeat group's label.

### 4.2 Pooling weights

At the `biological_repeat` scope a condition with more or larger images would weigh more.
Both options are kept so they can be compared later (N32):

| `pooling` | Each condition contributes |
|---|---|
| `pixels` (default) | In proportion to its valid pixels: histograms are added, as today |
| `conditions` | Equally: each condition's pooled counts are scaled to the same total before adding |

Minimum and maximum do not depend on the weights. At the `fov`, `plane` and `patch` scopes there is
one condition, so both options give the same result.

## 5. Image types

- `fluorescence` (default): any number of channels; each channel is an independent stain.
- `rgb`: exactly three channels, R, G and B; an integer pixel type (8- or 16-bit RGB).
- The preprocessing brick suggests `rgb` when the image metadata has an RGB samples axis and
  `fluorescence` otherwise; the user confirms (N34). The choice is recorded in its manifest.
  Without preprocessing outputs, the calling brick's configuration states it.

## 6. Intensity checks

From `plane_histograms.csv` alone, without reading images, the library computes per image and
channel (all Z and T planes pooled): median, 1st and 99.8th percentiles, fraction of
saturated pixels, and whether the channel has any spread. It returns warnings (N38):

| Check | Compared with | Default limit |
|---|---|---|
| Image intensity outlier | The other images of the same condition and biological repeat | Median or 99.8th percentile more than 3 robust deviations (MAD × 1.4826) away |
| Biological repeats differ | The biological repeats of the same condition with each other, from 2 on | Brightest at least 1.5 times the dimmest, in the mean of their images' medians or 99.8th percentiles (owner decision of 15 December 2026) |
| Saturated image | — | More than 1 % of the pixels at the type's maximum (integer images) |
| No intensity spread | — | 1st and 99.8th percentiles equal: the image cannot be normalized at the fov scope |

Comparisons stay within one condition, so a treatment effect is never reported as a shift.
Limits are settings; a group with fewer than 5 images is not tested for outliers (provisional).
The preprocessing notebook shows the warnings and draws the plots (follow-up P5).

## 7. Statistics

`plane_histograms.csv`, schema version 5 (N41, N56, N61–N64; version 4 until Stage 3): one row per XYC plane, that is per
image, Z and T, with every channel's exact extrema, pixel counts and binned counts side by
side in per-channel columns named as in CellProfiler (`Histogram_Count_C0_00000`, …, N42).
The histograms themselves are those of schema version 2; version 3 changed the layout and
version 4 added underflow and overflow columns. It serves both image types (an RGB plane is
one row with channels C0, C1, C2), every scope and the intensity checks. No other statistics
file is written (N33).

### 7.1 Channels across columns (every MorphoBricks table)

Every MorphoBricks table that holds values per channel puts the channels side by side in
columns, never in separate rows (N41):

- One row per plane (or image, or patch), not per channel; such tables have no `c` column.
  One exception: CellPatcher's single-channel patches for deep-learning training, one row
  per patch with its channel in `c`, for the channels the user selects (N45).
- Per-channel columns follow CellProfiler's naming, `<Category>_<Feature>_C<index>` with an
  optional `_<parameter>` after the channel, e.g. `Intensity_MinIntensity_C0`,
  `Histogram_Count_C1_00042`, `Normalization_Offset_C2`. The channel token is the zero-based
  channel index (N42); channel names stay in the metadata.
- The MorphoBricks shared columns (`condition`, `biological_repeat`, `technical_repeat`,
  `position_id`, `image_file`, `z`, `t`, `source_relative_path`, `plane_id`, …) keep their
  names and format (N44).
- Every image of an experiment has the same number of channels; a different count is an error
  (N43).
- The feature-extraction bricks follow the same rule (`Intensity_C0`, `Intensity_C1`, …).

### 7.2 Histogram range

Histograms that are not exact (float planes, and integer planes with more values than bins)
are binned in equal parts of the plane's minimum-to-maximum range by default (N54). One hot
pixel can then squeeze every other pixel into a few bins (issue #12). The statistics brick may
instead use a robust range (N55): the bins span the plane's 0.01 % and 99.99 % quantiles
(adjustable), and the pixels outside are kept as underflow and overflow counts and sums
(N56). A range check, computed with the histograms, reports planes whose central range (1st
to 99.8th percentile) covers fewer than 100 bins (N57); the preprocessing brick shows it in
its step 3.

## 8. Parameters as columns

Parameters are stored as numeric columns, never as JSON (N21); only the columns of the method
used are written (N23). The settings are written once in the run configuration of the
calling brick.

| Column | Meaning |
|---|---|
| `normalization_method` | Written name, e.g. `percentile 1-99.8`, `robust z-score`, `rgb percentile 1-99.8` |
| `normalization_scope` | `biological_repeat`, `fov`, `plane` or `patch` (`image` read as `fov`, N73) |
| `normalization_group` | Repeat group label, `source_relative_path`, `plane_id`, or `<source_relative_path>::<patch id>` |
| `normalization_exact` | Whether every pooled histogram was exact |
| `Normalization_Offset_C<i>`, `Normalization_Scale_C<i>` | One pair per channel (N41); for `rgb` the shared value in C0, C1 and C2 |

## 9. Dependencies

`numpy` only. No GPU or deep-learning dependency; StarDist and CSBDeep are not dependencies,
their formula is implemented here. The one exception is the optional extra `histology`
(`scikit-image>=0.22`) for the RGB-to-scalar stain presets of `stain.py` (N67); the core
imports and works without it.

## 10. Milestones

- **Milestone 0 — Contract:** `docs/advanced/contract.md`. *Done (October 2026); revised for the
  simplified design together with this plan.*
- **Milestone 1 — Move existing code:** histogram, bin-count, record, CSV, pooling and
  normalization code moved from `morphobricks_preprocessing` commit `fd923c9` unchanged.
  *Done; released as `v0.1.0` (22 October 2026).*
- **Milestone 2 — Settings, scopes and fitting:** `NormalizationSettings`, `fit`, `apply`,
  `to_columns`/`from_columns`; the `biological_repeat` scope with repeat groups and both
  pooling weights; the `image` and `patch` scopes; per-time-point groups. *Done (26 October
  2026): modules `settings`, `scopes`, `fitting` and `issues`, and `WeightedHistogram` in
  `pooling`; fluorescence methods only.*
- **Milestone 2b — Channels across columns:** `plane_histograms.csv` schema version 3, with
  one row per XYC plane and CellProfiler-style per-channel columns; `PlaneRecord`, the reader
  and writer, grouping and fitting move to whole planes; the parameter columns
  `Normalization_Offset_C<i>` and `Normalization_Scale_C<i>` (N41–N44). *Done (27 October
  2026): `PlaneRecord.histograms` (one per channel), schema version 3 in `csv_io` (versions
  1 and 2 refused), a channel index in `PooledHistogram` and `fit`, and `Parameters.channels`
  and `select` for single-channel patches (N46); tested against a version-2 fixture written
  by the Milestone 2 code (`tests/data`). Other bricks pin the merge commit.*
- **Milestone 3 — RGB:** the StarDist percentile method, the `rgb` image type and its checks.
  *Done (27 October 2026): module `rgb` (`rgb_percentile`, `apply_rgb` with CSBDeep's
  float32 arithmetic, `check_rgb`) and `linear_percentile` in `pooling`; every scope and both
  pooling weights, from `plane_histograms.csv` rows or pixels. Tested against
  `np.percentile` and a direct NumPy implementation on simulated 8- and 16-bit images, and
  bit for bit against `csbdeep.utils.normalize` when CSBDeep is installed (N48, N49).*
- **Milestone 4 — Intensity checks:** per-image summaries and the warnings of §6.
  *Done (27 October 2026): modules `summaries` (`image_summaries`, `ImageSummary`,
  `summary_columns`) and `checks` (`intensity_checks`, `IntensityCheckSettings`), and
  `Issue.channel` (N50–N53). Summaries tested against NumPy on simulated pixels; each check
  fires on simulated shifted, saturated and constant images, stays silent on balanced data
  with a treatment effect, and matches a direct implementation of contract §7.2.*
- **Release `v0.2.0`**, pinned by the other bricks. *Released (27 October 2026): Milestones
  2, 2b, 3 and 4.*
- **Milestone 5 — Robust histogram range (issue #12):** the robust range, the underflow and
  overflow columns (`plane_histograms.csv` schema version 4) and the range check (N54–N60).
  *Done (28 October 2026): module `ranges` (`HistogramSettings`, `RangeCheck`,
  `range_check_issues`); `histogram` takes `settings`, gains `HistogramTail`,
  `histogram_with_range_check` and exact quantiles by radix selection; schema version 4 in
  `csv_io` (version 3 refused); tails in `pooling`. Tested on the issue's reproduction, against
  `np.quantile(method="inverted_cdf")` for every wide pixel type, whole and in blocks.
  The preprocessing brick adds the setting and the warning (follow-up P6).*
- **Stage 3 S3.2 — channels by canonical channel ID (ADR 0003):** `plane_histograms.csv`
  schema version 5, `PlaneRecord.channels`, fits, parameters, summaries and checks by channel
  ID (N61–N66). *Pull request #90 (10 November 2026; rebased on #91 and #92 and finished on
  11 November 2026, the owner having decided to start Stage 3 now), merged on 11 November 2026;
  released in `v0.5.0` (CHANGELOG).*
- **Release `v0.3.1`**, pinned by the other bricks. *Released (28 October 2026): Milestone 5.
  The tag `v0.3.0` points at the same code but its package reports version 0.2.0, because
  `pyproject.toml` was not updated before tagging; `v0.3.1` corrects the version and nothing
  else.*
- **Release `v0.3.2`** (30 October 2026): the statistics reader checks the stored `plane_id`,
  `image_file` and `bit_depth` of each row against its other columns (#18, from the data-flow
  audit, preprocessing #39). Pinned by preprocessing from its `v0.3.2`.
- **Release `v0.3.3`** (3 November 2026): the bucket-A integrity fixes (#61, #62, #63):
  corrupt pixel blocks, histograms, tails, tables, plane coordinates, repeat groups,
  parameters and parameter scopes are refused; pooled counts are exact above 2**53; a channel
  without finite pixels is not marked exact and is reported by `unchecked_channels`. Valid
  inputs give bit-identical outputs. Migration notes in the README.
- **Release `v0.3.4`** (5 November 2026): `PlaneHistogram` refuses a missing `pixel_min` or
  `pixel_max` for a plane with valid pixels instead of filling it from the binning limits
  (#47, PR #65); pooled means, standard deviations and z-score fits are correctly rounded
  `math.fsum` sums, independent of the CPU thread count, so they change in their last bits
  (at most 3.7e-14 relative; #67, PR #69); and the section 9 code-standards gate is
  installed (PR #66). Every other output is bit-identical. Migration notes in the README.
- **Release `v0.4.0`** (10 November 2026): the obsolete-code sweep (SWEEP-NM). `PlaneRecord.position_id`
  is required (NM-04); the readers of schema versions 1 to 3 are removed and those tables are refused
  with the same messages (NM-01); the version-2 parity tests became fit goldens (NM-02); plus the
  numerical-range and refusal fixes merged since `v0.3.4` (CHANGELOG). Valid inputs give
  bit-identical outputs. Migration notes in the CHANGELOG.
- **Release `v0.5.0`** (11 November 2026): Stage 3 S3.2 (ADR 0003, N61–N66). `plane_histograms.csv`
  schema version 5 (one row per plane, the `channels` presence column, per-channel columns by
  canonical channel ID, tails as centred moments); version 4 tables are refused (hard cut); fits,
  parameters (columns version 2), summaries and checks by channel ID; partial presence in a fitted
  group refused by default (`A_SCOPE_INCOMPLETE`) with the recorded opt-in `partial_channels`; plus
  the #91 and #92 fixes. Planes whose channels are all present give the v0.4.0 histograms and fits
  bit for bit. Migration notes for the consuming bricks in the CHANGELOG.
- **Then:** the preprocessing follow-up, then the CellPatcher follow-up (N6). Preprocessing
  steps P2 and P3 do not depend on this brick and may start earlier; its step P3b (writing
  schema version 3) follows Milestone 2b. From `v0.2.0` on, the other bricks pin the tag
  instead of a commit.

Deferred: before/after preview helpers for notebooks; image correction (N3).

## 11. Tests and acceptance criteria

Use simulated data generated in the tests; real data only as an optional check.

- Moved code keeps giving bit-identical histograms and parameters; schema version 3 holds
  exactly the histograms of version 2, one channel group per former row.
- A table round-trips through the writer and reader; images with different channel counts are
  refused; every per-channel column name follows §7.1.
- Every method's `apply` matches a direct implementation of its formula; `to_columns` and
  `from_columns` round-trip exactly.
- `biological_repeat` pools exactly the planes of its repeat group across conditions and
  technical repeats; pairing differently named repeats changes only the grouping; a repeat
  missing from some conditions gives its warning.
- `pooling="conditions"` gives each condition equal weight; both weights agree when the
  conditions have equal pixel counts, and at the image and patch scopes.
- The RGB method gives the same offset and scale to all three channels and matches `csbdeep.utils.normalize(x, 1, 99.8, axis=(0, 1, 2))` bit for bit on 8- and 16-bit images
  (CSBDeep is used only in the tests, as an optional check).
- Each intensity check fires on simulated shifted, saturated and constant images and stays
  silent on balanced data; a difference between conditions alone never fires.
- With the default min-max range, histograms, tables and parameters are those of Milestone 4
  (the version-2 fixture still matches); exact 8- and 16-bit histograms are identical in both
  ranges. On the issue's reproduction (one 10⁶ hot pixel in a 512 × 512 normal float32
  plane) the min-max range keeps its result and the range check flags it, and the robust
  range gives percentile parameters close to the clean plane's. Robust limits equal
  `np.quantile(..., method="inverted_cdf")`; mean and standard deviation from the tails' sums
  match NumPy; schema version 4 round-trips and version 3 is refused; planes read in blocks
  give the histograms and checks of whole planes.

## 12. Decisions

Made with the project owner, October 2026. N1–N28 are kept as the record; those marked
*withdrawn* or *replaced* no longer apply.

1. **N1** Two bricks: preprocessing (data validation, metadata, axes, image type, optional
   OME-Zarr conversion, statistics files) and normalization (methods, scopes, checks).
2. **N2** The normalization brick defines and computes the statistics and owns their file
   format; preprocessing runs them over the dataset.
3. **N3** Image correction is deferred to a future implementation.
4. **N4** *Replaced by N33.* (Every modality and method for all users.)
5. **N5** *Withdrawn:* no scikit-image or scikit-learn dependency (N33).
6. **N6** Order: normalization brick first, then preprocessing, then CellPatcher.
   Preprocessing keeps deprecated re-exports of the moved code for one version.
7. **N7** Statistics files keep the shared columns. *Colour statistics withdrawn (N33).*
8. **N8** Per-channel histograms are the statistics of every method.
9. **N9** *Replaced:* the image and patch scopes work as CellPatcher implements them today
   (N29).
10. **N10** *Withdrawn:* no experiment scope (N29).
11. **N11** *Withdrawn:* no condition scope (N29).
12. **N12** No batch scope; no per-stain scope.
13. **N13–N14** *Withdrawn:* no reference images, groups or published standards (N33).
14. **N15** *Replaced by N34:* the image type instead of the modality. **N15a** *Withdrawn.*
15. **N16** *Replaced by N33:* the image type decides the method; there is no purpose
    setting. **N16a** *Withdrawn.*
16. **N17–N18** *Withdrawn* (colour methods).
17. **N19** *Replaced:* no clipping for any method, as in StarDist.
18. **N20** RGB stays RGB; *the luminance option is withdrawn.*
19. **N21** Parameters as numeric columns, not JSON; settings stored once per run.
20. **N22** *Withdrawn* (histogram matching).
21. **N23** Only the columns of the method used are written.
22. **N24–N28** *Withdrawn* (colour statistics, modality profiles, optical density,
    references, luminance).

Added with the project owner on 26 October 2026:

23. **N29** Three scopes: `biological_repeat`, `image` and `patch` (amended by N73: four
    scopes, `image` renamed `fov`). The image and patch scopes
    work as before. The condition, technical-repeat and planned experiment scopes are
    removed; CellPatcher removes its condition and technical-repeat scopes straight away,
    without a deprecation period.
24. **N30** The `biological_repeat` scope pools one biological repeat across all conditions,
    technical repeats merged. Repeats with the same name match by default; the user pairs
    differently named repeats. A repeat found in only some conditions is used as it is, with
    a warning.
25. **N31** Without biological-repeat folders, the user confirms that all images of every
    condition are one biological repeat. Without technical-repeat folders, the images of the
    biological repeat are used directly.
26. **N32** Two pooling weights, per pixel (default) and equal per condition, kept so they
    can be compared on real data later.
27. **N33** Two image types only: `fluorescence`, with the four existing per-channel methods,
    and `rgb`, with StarDist's percentile normalization of the three channels together.
    Modalities, purpose, colour and stain methods, optical density, histogram matching,
    luminance, references, colour statistics and the sample-size study are removed from the
    plan.
28. **N34** The image type is detected from the metadata and confirmed by the user.
29. **N35** Preprocessing cannot continue until the user confirms that the biological repeats
    are comparable (prepared and acquired under the same circumstances). The confirmation is
    recorded and not asked again while the repeats are unchanged.
30. **N36** The user may mark one or more conditions as controls; recorded as metadata only
    for now.
31. **N37** The folder check warns, without blocking, about unbalanced data (a condition and
    biological repeat with fewer than half or more than twice the median number of images),
    inconsistent axes, pixel types, pixel sizes, channel counts and plane counts, and
    repeats missing from some conditions.
32. **N38** After the statistics, intensity checks warn about images more than 3 robust
    deviations away and biological repeats 1.5-fold apart or more (limits adjustable; the
    repeats' rule since 15 December 2026), saturated images and images
    without spread; plots are shown in the notebook only.
33. **N39** RGB uses only the StarDist percentile method (default 1–99.8).
34. **N40** The RGB method reproduces StarDist exactly: NumPy's linear-interpolation
    percentiles and the 10⁻²⁰ term added to the scale. Fluorescence methods are unchanged.

Added with the project owner on 27 October 2026:

35. **N41** Channels go across columns, not rows, in every MorphoBricks table: a plane is XYC,
    one row per plane (image, Z, T), with each channel's values in its own columns.
    `plane_histograms.csv` becomes schema version 3; `normalization_offset` and
    `normalization_scale` become per-channel columns.
36. **N42** Per-channel columns follow CellProfiler's naming,
    `<Category>_<Feature>_C<index>[_<parameter>]`, with the zero-based channel index as the
    channel token. *Amended:* the channel token is the canonical channel ID (N62); and since
    `plane_histograms.parquet` schema version 6 (MorphoBricks-Spec ADR 0008, v0.10.0) the
    plane-histogram table has no per-bin `_<NNNNN>` columns: each channel has two list
    columns, `Histogram_Bins_<ID>` and `Histogram_Counts_<ID>` (contract §6.1, §6.2).
37. **N43** All images of an experiment must have the same number of channels; a different
    count is an error (it was a warning).
38. **N44** The MorphoBricks shared columns keep their names and format; only per-channel
    columns follow the CellProfiler pattern.
39. **N45** CellPatcher keeps single-channel patches for deep-learning training, where rows
    are patches rather than channel measurements, and lets the user choose the channels: one,
    several or all (all is the earlier `split_channels=True`). Each selected channel gives
    its own single-channel patch and row, with the channel in `c`. Feature extraction keeps
    multichannel patches with the channels in columns.

Added with the project owner on 27 October 2026, for Milestone 2b:

40. **N46** `Parameters` records the image's channel indices it holds (`channels`, by
    default all). `select([i])` gives the parameters of a single-channel patch of channel
    `i`; `to_columns` writes only those channels' pairs, and `from_columns` skips channels
    whose two columns are blank.
41. **N47** `from_columns` reads only the `Normalization_Offset_C<i>` and
    `Normalization_Scale_C<i>` columns. CellPatcher converts the `;`-separated
    `normalization_offset` and `normalization_scale` of its earlier tables itself (follow-up
    C1).

Added with the project owner on 27 October 2026, for Milestone 3:

42. **N48** RGB `apply` repeats CSBDeep's float32 arithmetic: the offset and the rebuilt
    high percentile (`offset + scale − 10⁻²⁰`) are rounded to float32 and
    `(x − mi) / (ma − mi + 10⁻²⁰)` is computed in float32, so normalized pixels are
    bit-identical to `csbdeep.utils.normalize`. Fluorescence keeps its float64 `apply`.
43. **N49** With `pooling="conditions"`, the RGB percentiles use the linear rule with the
    cumulative weights as positions: `h = (W − 1)·q/100` over the total weight `W`, with the
    weights scaled so that each pixel of the condition with the most pixels weighs 1. It
    equals the pixel rule exactly when every weight is 1 (one condition, or equal pixel
    counts).

Added with the project owner on 27 October 2026, for Milestone 4:

44. **N50** `image_summaries` returns `ImageSummary` objects with named per-channel values;
    `to_row()` gives the columns of contract §7.1 as a dictionary and `summary_columns` their
    order. The library writes no summary file, so no new file format is defined.
45. **N51** The limits are an `IntensityCheckSettings(outlier_limit, saturation_limit,
    min_images, repeat_fold_limit)` with `to_dict`/`from_dict`, passed as `intensity_checks(summaries,
    settings=None)` (the contract's `check_settings` keyword would shadow the function of that
    name).
46. **N52** One `Issue` per finding (image or repeat, channel and compared value). `Issue`
    gains an optional `channel` (None for other warnings), so plots can mark flagged images
    per channel without parsing messages.
47. **N53** The repeat-shift check also needs at least `min_images` images in the other
    repeats of the condition, like the outlier check. (Superseded: first by issue #21, then on
    15 December 2026 by the owner: repeats are compared from two on, by the ratio of the
    brightest to the dimmest, `repeat_fold_limit` 1.5; contract §7.2.)

Added with the project owner on 28 October 2026, for Milestone 5 (issue #12):

48. **N54** Default unchanged: bins span the plane's exact minimum to maximum, as before.
49. **N55** Optional robust range, a per-run setting: `HistogramSettings(histogram_range=
    "minmax" | "robust", robust_quantiles=(0.01, 99.99))`, quantiles in percent and
    adjustable. It applies only to planes whose histograms are not exact (float types, and
    integer types whose value range exceeds the bin count); exact 8- and 16-bit histograms
    never change. A channel's bins then span the plane's quantiles at those percents of its
    finite pixels (`Histogram_BinningMin/Max_C<i>`); `Intensity_Min/MaxIntensity_C<i>` stay
    the exact extrema. *Chosen in implementation:* the quantiles are inverse-CDF order
    statistics (NumPy `inverted_cdf`, the percentile rule of contract §1.2.3), so they are
    pixel values, and pixels equal to a limit are inside the bins.
50. **N56** Schema version 4: for every channel, always written (zero with the min-max range
    and for exact histograms), `Histogram_UnderflowCount_C<i>`, `Histogram_UnderflowSum_C<i>`,
    `Histogram_UnderflowSumOfSquares_C<i>`, `Histogram_OverflowCount_C<i>`,
    `Histogram_OverflowSum_C<i>` and `Histogram_OverflowSumOfSquares_C<i>`, after
    `Histogram_BinningMax_C<i>`. `Histogram_ValidPixelCount_C<i>` = bins + underflow +
    overflow. Pooled mean and standard deviation use the sums; percentiles, median and MAD
    represent each tail by its mean, and the representative-error bound covers the tails up
    to the exact extrema, so `normalization_exact` is false whenever a tail is not empty.
    Min-max parameters keep the exact extrema. The reader reads version 4 only; version 3 is
    refused with the rerun message, naming version 3. Without tails, parameters are those of
    the equivalent version-3 table.
51. **N57** Detection with the min-max range, for planes whose histograms are not exact: per
    plane and channel, the bins the central range (1st to 99.8th percentile) covers, the
    pixels outside the robust quantile limits and the bins the central range would cover
    with the robust range. The warning condition is a central range of fewer than 100 bins
    (`min_central_bins`, a setting). Only the preprocessing brick reports it (its step 3);
    `fit` gives no new warning and its zero-spread error is unchanged.
52. **N58** Planes read in blocks get their robust limits from exact extra passes (radix
    selection, 16 bits of the ordered pixel bits per pass), the same code as whole planes, so
    the limits never depend on how a plane was read. Float32 and 32-bit integers need one
    more read, 64-bit types three more, 8- and 16-bit types none. (Not a seeded sample, which
    would make rows depend on the reading.)
53. **N59** The range check is computed with the histogram, sharing its passes:
    `histogram_with_range_check(blocks, dtype, bin_count, settings)` returns the histogram and
    a `RangeCheck` (None for exact histograms). With the min-max range a float32 or 32-bit
    plane is read no more often than for the histogram alone. `compute_block_histogram`
    keeps its signature, with an added `settings` keyword.
54. **N60** `range_check_issues` gives one `narrow_histogram_range` `Issue` per channel,
    listing the affected planes in `items`, with `Issue.channel` set; the `RangeCheck`
    objects keep the per-plane numbers for tables or plots.

Added with the project owner on 10 November 2026, for Stage 3 (MorphoBricks-Spec ADR 0003,
decisions HV1-HV4, taken on the S3.1 benchmark; implemented in S3.2):

55. **N61** (HV1) `plane_histograms.csv` schema version 5 is wide: one row per XYC plane,
    per-channel columns by canonical channel ID, one presence column `channels` (the plane's IDs
    in source order, `;`-separated) and no `failed_channels` column; the header lists every
    channel ID of the experiment, taken from the description, sorted. An absent channel's cells
    are blank, never a zero or NaN histogram, and a reader refuses a value there; absent is not
    failed.
56. **N62** (HV2) N41 is kept; N42's channel token is the canonical channel ID instead of the C
    index, for every per-channel table: this table, the N46/N47 parameter columns
    (`Normalization_Offset_<ID>`), CellPatcher's patch columns and the summary columns. Names are
    not split on `_`: the IDs come from `Histogram_ValidPixelCount_<ID>`, a bin index from the
    last `_NNNNN`. N43 is replaced by per-row presence.
57. **N63** (HV3) A failed channel measurement fails the whole `plane_histograms.csv`: it is
    not written and the run reports the plane and channel. The table has no failed state.
58. **N64** (HV4) Version 4 is a hard cut: the version 5 reader refuses it, naming version 5
    and how to recompute; there is no converter (ADR 0002 AR10).

Added with the project owner on 11 November 2026, for Stage 3 (S3.2, pull request #90):

59. **N65** Schema version 5 stores each tail's **centred moments**: count, mean and
    population standard deviation (`Histogram_UnderflowMean_<ID>`, `Histogram_UnderflowStd_<ID>`
    and the same for `Overflow`), each the float64 nearest its exact value, instead of the raw
    sum and sum of squares, which cancel for large values with a small spread and overflow
    beyond about `1.3e154` (#91's question). Pooling adds `count · std²` and
    `count · (mean − pooled mean)²` (contract §1.4).
60. **N66** A channel that only some planes of a fitted group have is **refused by default**
    (`ChannelScopeIncompleteError`, the Spec's `A_SCOPE_INCOMPLETE`); the user may select the
    planes that have it with `partial_channels="planes_with_channel"`, stored with the settings
    and reported per fit (the notebook asks explicitly) (contract §1.5, §8.3).
61. **N67** (13 November 2026, issue #94) RGB-to-scalar stain presets are now in scope, H&E
    first, and normalization owns the conversion; consumers (FiberFeatures #210) call it and
    never reimplement it. This reverses the withdrawal of stain methods (N5, N17-N18, N24-N28)
    for this method family only: new module `stain.py`, `rgb_to_scalar` with a code-defined
    registry of frozen, versioned presets (P0: `he_eosin`, `he_hematoxylin`,
    `luminance_inverted`, `lab_a`; contract §3.4). scikit-image is the optional extra
    `histology` (N5 stays for the core). scikit-image's clipping in `separate_stains` is
    accepted in P0 and reported as `clipped_fraction`; `fixed_range` stays `None` until
    calibrated. The StarDist percentile normalization (`rgb.py`, §3.1) is unchanged. Later
    (not in P0): trichrome and custom stain vectors (P1), RGB colour normalization (P2).
62. **N68** (13 November 2026, issue #94, owner's preset catalogue) Presets are image
    preprocessing steps owned here: each turns one declared imaging unit into one float32
    `(Y, X)` map with provenance and carries a modality and **consumer hints** (`polarity`,
    `scaling` per image or fixed, `mask`, `measures`) that are recommendations for consumers
    (FiberFeatures #214), never applied here. New general entry point `to_scalar` (`rgb_to_scalar`
    delegates, P0 outputs bitwise unchanged). Catalogue: `fluorescence` and `shg` (passthrough
    of a `"YX"` plane as float32), `psr_brightfield`, `he_custom`, `trichrome_custom`
    (`custom_od`), `psr_polarized`, `trichrome_blue` (`bpx_from_rgb`), `trichrome_green` (minus
    CIELAB a*). `custom_od` is implemented here in NumPy, not via scikit-image: optical density
    against a **declared white** (never assumed 255; measured once with `white_from_region` and
    recorded), user-supplied stain vectors (two, the third completed by a cross product, or
    three), collinear (< 5 degrees) and ill-conditioned (condition number > 50) matrices refused,
    negative concentrations kept and reported; `stain_vectors_from_regions` derives the vectors
    from labelled regions (TWOMBLI). `psr_polarized` is luminance, not inverted, and requires a
    declared polarizer; only `"circular"` gives `orientation_valid` (linear polarizers darken
    fibres at some angles). Arguments a preset does not use are refused. Colour normalization
    stays later, with a frozen reference only (contract §3.4). Review fixes (13 November 2026, ChatGPT review of b152472): the P0 provenance key
    `clipped_fraction` is renamed `zero_fraction` (it counts pixels whose component is exactly 0,
    which includes pixels that were never clipped); masked arrays (`np.ma.MaskedArray`) and
    images with no pixels are refused for every preset; `polarity = "bright"` means the
    structure has higher values than its surroundings (the signal direction), not more stain.
63. **N69** (13 November 2026, issue #94, owner decisions "default stain vectors per preset")
    Custom-vector presets carry published **default stain vectors** where they exist, as frozen
    read-only data in the preset record (`default_stain_vectors`, with a citation): `he_custom`
    the Ruifrok & Johnston haematoxylin and eosin rows of `rgb_from_hed`, `trichrome_custom` the
    Methyl Blue (`collagen`) and Ponceau Fuchsin (`ponceau_fuchsin`) rows of `rgb_from_bpx` (the
    values of Fiji's Masson Trichrome). The numbers are copied into the code and tested equal to
    scikit-image's. `psr_brightfield` and green trichrome stay user-measured (no reliable
    published vectors). A given `stain_vectors` overrides the default; the provenance records
    `stain_vectors_source` (`"preset_default"` with the citation, or `"user"`). User vectors are
    measured in preprocessing from marked regions with a declared white and registered with the
    experiment description (MorphoBricks-Spec #36). `white` stays required for every
    `custom_od` preset. `trichrome_custom`'s exclusion stain becomes `ponceau_fuchsin` (it was
    `nuclei`): the published matrix has no nuclear stain, so the exclusion map is the red
    counterstain and the `exclude_nuclei` mask hint is met by a mask built in preprocessing.
    `luminance_inverted`, `lab_a`, `psr_polarized` and `trichrome_green` accept an optional
    declared **white**: the RGB is rescaled to `clip(rint(I * 255 / white), 0, 255)` as uint8
    before scikit-image, `white_clipped_fraction` is reported, and without `white` (or with
    255) outputs are bitwise unchanged. The `fixed_deconvolution` presets do not take `white`
    (`custom_od` is the path for deconvolution against a declared white). Masks are built in
    preprocessing, never in an analysis brick (contract §3.4).

Added with the project owner on 15 November 2026 (MorphoBricks-Spec ADR 0005, "one policy for
binary masks", accepted; decisions BM3, BM7, BM8 and BM10, step 1 of its implementation order):

64. **N70** A mask used as a region is `mask != 0` in every brick, never labelled; the one
    region checker is normalization's `regions.check_region(mask, shape, *, name)` (2-D, integer
    or boolean, never cast, thresholded, squeezed or resized), refusing with `MASK_REGION_INVALID`
    and one of five reasons, and returning an empty region instead of refusing it. `region_white`
    and `region_vectors` use it (an integer region is accepted; their region errors become
    `RegionMaskError`) and return `RegionEstimate`: the value, bitwise as before for a non-empty
    region, or `None` with the reason `empty_region` (never NaN, no exception, no warning). The
    `stain` helpers `white_from_region` and `stain_vectors_from_regions` keep their return types
    and refuse an empty region with the ADR's fixed messages, so nothing is converted with an
    undefined estimate. normalization holds the only constructor of `RESOLVER_VERSION_UNSUPPORTED`,
    `contracts.refuse_resolver_version(found, supported)`, which every consumer of
    preprocessing's resolver calls (contract §3.5).
65. **N71** (17 November 2026, issue #105, owner's choice of rule 2) Signed zero is written as
    `0.0`. Every float the package writes as text (the cells of `plane_histograms.csv`, the
    parameter columns of §8, the percentiles of a method name) goes through
    `float_text.canonical_zero`, and the values it hands a caller to write
    (`ImageSummary.to_row()` and the `to_dict()` of `NormalizationSettings`,
    `HistogramSettings` and `IntensityCheckSettings`) through `float_text.positive_zero`, which
    replaces only a float zero; so a plane whose `pixel_min` or `pixel_max` is `-0.0` on one
    platform and `+0.0` on another writes the same bytes. The computed values keep their sign;
    only what is written changes, and it reads back as an equal float. Not a format change:
    `0.0 == -0.0`, so no `schema_version` changes (contract §6.1, §8.2).
66. **N72** (23 November 2026, owner's request) The brightness of a time series moves here from
    the OpticalFlow3D Profiler (its `brightness.py`): `time_series.frame_means`,
    `brightness_trend`, `equalise_brightness` and `match_histograms`, time first, against a
    reference time point the caller chooses (contract §3.7). They are opt-in corrections for
    methods that assume constant brightness across time; nothing else in the library calls
    them, and no file format, column or existing output changes. The formulas are the
    profiler's, unchanged, so its results stay bit-identical.

Added with the project owner on 29 November 2026 (MorphoBricks-Spec ADR 0011, "one way to read,
edit, save and pass settings", accepted; owner decisions 2, 4, 6, 7 and 10 of that ADR):

67. **N73** Settings follow ADR 0011. The settings and their defaults, units and help are
    declared once, in the package data `defaults.toml` (`settings_version = 1`, one `[common]`
    section), held equal to `NormalizationSettings` by a test. `morphobricks_normalization.settings`
    exposes `default_settings`, `load_settings`, `update_settings`, `save_settings` and
    `request_parameters`, built on the module vendored byte for byte from the Spec
    (`_brick_settings.py`, pinned by `_brick_settings.PIN`). The scope words are those every
    brick shares, `biological_repeat | fov | plane | patch`, **default `biological_repeat`**
    (it was `image`): `fov` is the old `image` (all Z and T planes of one image), `plane` is new
    (one Z and T of one image, group `plane_id`, `per_time_point` reset). `image` is read as
    `fov` forever, with a `DeprecationWarning`, and never written. `to_dict` and `from_dict`
    of `NormalizationSettings` are deprecated and removed in v0.10.0. What they wrote is no
    longer read (approved by the owner on 24 December 2026): `load_settings` refuses it, saying
    what to write instead. The stain
    presets registry is data, not settings, and is unchanged. Released first, as a minor
    version, because CellPatcher and preprocessing build on the new scope words (contract
    §4.1, §8.3).

Implementation choices of S3.2 where the Spec leaves the detail open (open questions 1-7 of
pull request #90), each taken on the side the Spec states or the safer one, and listed in that
pull request for the owner's review (not numbered decisions until the owner confirms them):

- **Header IDs** are the description's declared channels (`[channels]`), never
  `used_ids.channels` (retired IDs); the calling brick passes them (contract §6.1).
- **Sort order** is code point order; the `channels` column is the last plane column, before
  every per-channel column (contract §6.1, §6.2).
- **Partial presence inside one fitted group**: confirmed by the owner, now N66.
- **Parameter columns have their own version**, `normalization_parameters_version` = `2`; a row
  without it (the C-index columns of 0.4) is refused, never read as channel `C0` (contract
  §8.1).
- **A failed measurement removes an earlier table** at the output path, so no out-of-date table
  looks current (contract §6.2).
- **Summary columns** are named by ID already in S3.2, since records are by ID (HV2).
- **RGB parameter order** follows the one rule of every per-channel table, sorted IDs (`B`, `G`,
  `R`); source order `R`, `G`, `B` is kept where order means position: a plane's `channels`
  cell, pixel arrays and `apply` (contract §8.1).

## 13. Still to measure

- **Pooling weights** on real data: whether equal weighting per condition changes the
  parameters enough to matter (N32).
- **Minimum images per group** for the outlier check (provisional 5).
