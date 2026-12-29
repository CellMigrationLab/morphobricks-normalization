# morphobricks-normalization: decisions and what is still to measure

The owner's decisions N1–N73 and the values left to measurement. The rules they gave are in the
[contract](../advanced/contract.md); this page says what was decided and why, and names the
contract section that holds the rule. Section numbers 12 and 13 are kept because the code and
the contract cite them.

Out of scope: image correction (flat-field, dark-field, background, illumination; N3) and user
interfaces, which stay in the bricks that call the library.

## 12. Decisions

A number marked *withdrawn* or *replaced* no longer applies. New decisions are added at the end.

**October 2026, first design**

- **N1** Two bricks: preprocessing (data validation, metadata, axes, image type, optional
  OME-Zarr conversion, statistics files) and normalization (methods, scopes, checks).
- **N2** The normalization brick defines and computes the statistics and owns their file
  format; preprocessing runs them over the dataset.
- **N3** Image correction is deferred.
- **N4** *Replaced by N33.*
- **N5** No scikit-image or scikit-learn dependency in the core (N67 adds the optional extra).
- **N6** *Done:* normalization first, then preprocessing, then CellPatcher.
- **N7** Statistics files keep the shared columns. *Colour statistics withdrawn (N33).*
- **N8** Per-channel histograms are the statistics of every method.
- **N9** *Replaced by N29.*
- **N10, N11** *Withdrawn:* no experiment and no condition scope (N29).
- **N12** No batch scope; no per-stain scope.
- **N13, N14** *Withdrawn:* no reference images, groups or published standards (N33).
- **N15** *Replaced by N34.* **N15a** *Withdrawn.*
- **N16** *Replaced by N33:* the image type decides the method; there is no purpose setting.
  **N16a** *Withdrawn.*
- **N17, N18** *Withdrawn* (colour methods).
- **N19** No clipping by default for any method, as in StarDist; a clip is the caller's recorded
  choice (contract §2.2, §8.4).
- **N20** RGB stays RGB.
- **N21** Parameters are numeric columns, not JSON; settings are stored once per run (§8).
- **N22** *Withdrawn* (histogram matching; the time-series one is N72).
- **N23** Only the columns of the method used are written.
- **N24–N28** *Withdrawn* (colour statistics, modality profiles, optical density, references,
  luminance; the stain presets came back as N67).

**26 October 2026, the simplified design**

- **N29** The `biological_repeat`, `image` and `patch` scopes only (amended by N73: four scopes,
  `image` renamed `fov`). No condition, technical-repeat or experiment scope, and no deprecation
  period for the removed ones (§4.1).
- **N30** The `biological_repeat` scope pools one biological repeat across all conditions,
  technical repeats merged. Repeats with the same name match by default; the user pairs
  differently named ones. A repeat found in only some conditions is used, with a warning (§4.2).
- **N31** Without biological-repeat folders, the user confirms that all images of every
  condition are one biological repeat. Without technical-repeat folders, the images of the
  biological repeat are used directly.
- **N32** Two pooling weights, per pixel (default) and equal per condition, kept so that they can
  be compared on real data (§4.3, §13 below).
- **N33** Two image types only: `fluorescence`, with four per-channel methods, and `rgb`, with
  StarDist's percentile normalization of the three channels together (§3, §5).
- **N34** The image type is detected from the metadata and confirmed by the user.
- **N35** Preprocessing cannot continue until the user confirms that the biological repeats are
  comparable (prepared and acquired under the same circumstances). The confirmation is recorded
  and not asked again while the repeats are unchanged.
- **N36** The user may mark conditions as controls; recorded as metadata only for now.
- **N37** Preprocessing's folder check warns, without blocking, about unbalanced data (a condition
  and biological repeat with fewer than half or more than twice the median number of images),
  inconsistent axes, pixel types, pixel sizes, channel counts and plane counts, and repeats
  missing from some conditions.
- **N38** After the statistics, intensity checks warn about images more than 3 robust deviations
  away, biological repeats 1.5-fold apart or more (rule of 15 December 2026), saturated images and
  images without spread (§7.2). Plots are shown in the notebook only.
- **N39** RGB uses only the StarDist percentile method (default 1–99.8).
- **N40** The RGB method reproduces StarDist exactly: NumPy's linear-interpolation percentiles and
  the 10⁻²⁰ term added to the scale (§3.3).

**27 October 2026, channels in columns; RGB; intensity checks**

- **N41** Channels go across columns, not rows, in every MorphoBricks table: one row per XYC
  plane, each channel's values in its own columns (§6.1).
- **N42** Per-channel columns follow CellProfiler's naming,
  `<Category>_<Feature>_<channel>[_<parameter>]`. The channel token was the C index and is the
  canonical channel ID since N62; the plane-histogram table has two list columns per channel
  instead of one column per bin since schema version 6 (§6.2).
- **N43** *Replaced by N62:* images may have different channels.
- **N44** The MorphoBricks shared columns keep their names and format.
- **N45** CellPatcher keeps single-channel patches for deep-learning training, for the channels
  the user selects: one patch and one row per channel, with the channel in `c`. Feature
  extraction keeps multichannel patches, with the channels in columns.
- **N46** `Parameters` records the channels it holds; `select` gives those of a single-channel
  patch; `to_columns` writes only those, and `from_columns` skips blank pairs (§2.2).
- **N47** `from_columns` reads only the per-channel `Normalization_Offset_*` and
  `Normalization_Scale_*` columns (§8.2).
- **N48** RGB `apply` repeats CSBDeep's float32 arithmetic, so normalized pixels are bit-identical
  to `csbdeep.utils.normalize`. Fluorescence keeps its float64 `apply` (§3.2, §3.3).
- **N49** With `pooling="conditions"`, the RGB percentiles use the linear rule with the cumulative
  weights as positions (§3.3).
- **N50** `image_summaries` returns objects; the library writes no summary file (§7.1).
- **N51** The limits of the checks are an `IntensityCheckSettings` (§7.2).
- **N52** One `Issue` per finding (image or repeat, channel and compared value), with an optional
  `channel`, so plots can mark flagged images without parsing messages.
- **N53** *Replaced on 15 December 2026:* biological repeats are compared from two on, by the
  ratio of the brightest to the dimmest (`repeat_fold_limit` 1.5, §7.2).

**28 October 2026, the robust histogram range (issue #12; all in §1.4)**

- **N54** Default: bins span the plane's exact minimum to maximum.
- **N55** Optional robust range, a per-run setting, for planes whose histograms are not exact. The
  quantiles are inverse-CDF order statistics, so they are pixel values, and pixels equal to a
  limit are inside the bins.
- **N56** The pixels outside are kept as underflow and overflow, always written; percentiles
  represent each tail by its mean; `normalization_exact` is false whenever a tail is not empty;
  min-max parameters keep the exact extrema. (The stored moments are N65's.)
- **N57** The range check warns when the central range (1st to 99.8th percentile) covers fewer
  than 100 bins (`min_central_bins`). Only the preprocessing brick reports it; `fit` does not.
- **N58** Planes read in blocks get their robust limits from exact extra passes (radix
  selection), so the limits never depend on how a plane was read. Not a seeded sample, which
  would make rows depend on the reading.
- **N59** The range check is computed with the histogram, sharing its passes.
- **N60** `range_check_issues` gives one `narrow_histogram_range` warning per channel, listing the
  affected planes.

**November 2026, channels by ID (MorphoBricks-Spec ADR 0003)**

- **N61** (HV1) One row per XYC plane, per-channel columns by canonical channel ID, one presence
  column `channels`. An absent channel's cells are empty, never a zero or NaN histogram; absent is
  not failed (§6.2).
- **N62** (HV2) The channel token of every per-channel table is the canonical channel ID instead
  of the C index. Names are not split on `_`. Channels are present row by row (§1.3, §6.1).
- **N63** (HV3) A failed channel measurement fails the whole table: it is not written and the run
  reports the plane and channel (§6.2).
- **N64** (HV4) Earlier schema versions are refused with how to recompute; there is no converter
  (ADR 0002 AR10; §9.1).
- **N65** Each tail stores its centred moments (count, mean, population standard deviation), each
  the float64 nearest its exact value, instead of the raw sum and sum of squares, which cancel for
  large values with a small spread and overflow beyond about `1.3e154` (§1.4).
- **N66** A channel that only some planes of a fitted group have is refused by default
  (`A_SCOPE_INCOMPLETE`); the user may select the planes that have it with
  `partial_channels="planes_with_channel"`, recorded and reported per fit (§1.3, §8.3).

**13 November 2026, stain presets (issue #94; all in §3.4)**

- **N67** RGB-to-scalar stain presets are in scope, H&E first; normalization owns the conversion
  and consumers never reimplement it. This reverses N5, N17, N18 and N24–N28 for this method
  family only. scikit-image is the optional extra `histology`. scikit-image's clipping in
  `separate_stains` is accepted and reported; `fixed_range` stays `None` until calibrated. Later:
  RGB colour normalization.
- **N68** Presets turn one declared imaging unit into one float32 `(Y, X)` map with provenance.
  Their consumer hints (`polarity`, `scaling`, `mask`, `measures`) are recommendations, never
  applied here. `custom_od` is computed here in NumPy against a **declared white**, never assumed
  to be 255; collinear (< 5 degrees) and ill-conditioned (condition number > 50) stain matrices
  are refused; negative concentrations are kept and reported. `psr_polarized` requires a declared
  polarizer. Arguments a preset does not use are refused. Colour normalization, if it comes, uses
  a frozen reference only.
- **N69** Presets carry published default stain vectors where they exist (`he_custom`,
  `trichrome_custom`), with a citation; `psr_brightfield` and green trichrome stay user-measured.
  Given vectors override the default, and the provenance says which were used. `trichrome_custom`'s
  exclusion stain is `ponceau_fuchsin`: the published matrix has no nuclear stain. The colour
  projections accept an optional declared white; the `fixed_deconvolution` presets do not. Masks
  are built in preprocessing, never in an analysis brick.

**November 2026, shared rules of the bricks**

- **N70** (ADR 0005, 15 November) A mask used as a region is `mask != 0` in every brick, never
  labelled; the one region checker is `regions.check_region`. An empty region gives an undefined
  estimate with a reason, never NaN. normalization holds the only constructor of
  `RESOLVER_VERSION_UNSUPPORTED` (§3.5).
- **N71** (issue #105, 17 November) Signed zero is written as `0.0`; the computed values keep
  their sign (§6.1, §8.2).
- **N72** (23 November) The brightness of a time series is here (moved from the OpticalFlow3D
  Profiler, formulas unchanged): opt-in corrections for methods that assume constant brightness
  across time; nothing else in the library calls them (§3.7).
- **N73** (ADR 0011, 29 November) Settings are declared once, in `defaults.toml`, and read, edited
  and saved with the functions every brick shares, on a module vendored from the Spec. The scope
  words are `biological_repeat | fov | plane | patch`, default `biological_repeat`. The former word
  `image` and the former flat dictionaries of `to_dict` are refused, saying what to write instead
  (24 and 26 December 2026). The stain presets registry is data, not settings (§4.1, §8.3).

**Choices of S3.2 not yet confirmed by the owner** (pull request #90; not numbered decisions
until confirmed; each rule is in the contract section named):

- Header IDs are the description's declared channels, never `used_ids.channels` (§6.1).
- Per-channel columns are sorted in code point order; the `channels` column is the last plane
  column (§6.1, §6.2).
- Parameter columns have their own version, `normalization_parameters_version` = `2` (§8.1).
- A failed measurement removes an earlier table at the output path (§6.2).
- Summary columns are named by channel ID (§7.1).
- RGB parameters follow the sorted order `B`, `G`, `R`; source order is kept where order means
  position (§8.1).

## 13. Still to measure

- **Pooling weights** on real data: whether equal weighting per condition changes the
  parameters enough to matter (N32).
- **Minimum images per group** for the outlier check (provisional 5).
