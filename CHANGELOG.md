# Changelog

Release notes and migration notes of `morphobricks-normalization`. Numbers are pull requests and
issues of [CellMigrationLab/morphobricks-normalization](https://github.com/CellMigrationLab/morphobricks-normalization).
The decisions are in [docs/developer/plan.md](docs/developer/plan.md) §12.

## v0.13.0 (2026-12-27)

### Added

- The package now exports the names other code imported from its submodules: `check_region`,
  `RegionMaskError`, `EMPTY_REGION`, `refuse_resolver_version`, `ResolverVersionError`,
  `check_rgb`, `is_integer`, `CHANNEL_ID_PATTERN`, `DEFAULT_PERCENTILE` and `RGB_CHANNELS`. The
  imports from the submodules still work.

### Changed

- NumPy 2.0 or newer is needed (before: 1.24). The guides name the supported Python versions,
  3.11 to 3.14.
- Faster, with less memory and the same results: pooling integer planes (`PooledHistogram`, `fit`,
  `image_summaries`), counting saturated pixels, and histograms of float planes without NaN or
  infinite pixels.

### Removed

- The old scope word `image` is refused in settings, requests and parameter rows: write `fov`.
  The function `scope_words.canonical_scope`, which translated it, is removed.
- `load_settings` refuses the flat settings that `to_dict()` wrote in v0.8.0 and earlier. Write the
  same keys in a `[common]` section without `library_version`, and add `scope = "fov"` if they
  name no scope: the values stay the same.
- The module `morphobricks_normalization.csv_io` and the error name `CsvFormatError`: import from
  `morphobricks_normalization` and catch `PlaneHistogramsError`, the same class.
- The unused names `AXES`, `PLANE_AXES` and `SAMPLE_COUNT` of `morphobricks_normalization.stain`.

## v0.12.1 (2026-12-20)

Patch release: the repeat check no longer depends on file order and equal repeats never warn
(fl B1-B3), and public names for the six helpers the preprocessing brick imported privately
(roadmap GR1). No histogram, summary, scaling or normalized value changes. The preprocessing
brick v0.11.1 pins this release.

Patch of the repeat check (`compare_repeats`, `repeat_intensity_shift`; external review fl B1-B3).
No histogram, summary, scaling, normalized value or fitted parameter changes
(`tools/dump_outputs.py --corpus` is bit-identical to v0.12.0), and no experiment of
`tools/intensity_ledger.py` changes its issues. The preprocessing brick re-pins this patch before
its v0.11.1 (fo F6).

### Added

- **Public names for the six private names morphobricks-preprocessing imports (MorphoBricks
  roadmap GR1: no brick imports another's private names).** `content_digest.column_chunk_bytes(chunk, kind)`
  replaces `_number_bytes`, `_string_bytes` and `_list_bytes` with the tables `_NUMBERS` and
  `_ELEMENTS`; `pooling.merge_counts(values, counts)` replaces `pooling._merge` (now in the new
  module `count_merge`, re-exported by `pooling`); `table_rows.TableCheckState` and
  `table_rows.check_batch_records(batch, ids, path, start, state)` replace `_TableState` and
  `_batch_records`. All are in their module's `__all__` (new in `content_digest`, `pooling` and
  `table_rows`) and the root's, documented in contract §2.3, with their signatures pinned in
  `tests/test_brick_api_surface.py`. The private names stay as aliases, so preprocessing v0.11.0
  (pinned to v0.12.0) keeps working; preprocessing switches to the public names after the next
  release. `tests/test_cross_brick_helpers.py` checks that both routes give the same digests'
  bytes, merged pools and batch records on the Spec's golden tables. No output changes
  (`tools/dump_outputs.py` digest unchanged).

### Fixed

- **Equal repeats never warn (fl B1).** The rounding tolerance of `RepeatComparison.reaches`
  (a ratio within 1e-12 of the limit reaches it) applied to a ratio of exactly 1.0, so repeats
  with identical values reached a `repeat_fold_limit` just above 1 (such as `1 + 1e-13`), and
  the warning named the same repeat twice (`lowest` and `highest` are the first repeat for equal
  values). The tolerance now applies only to a ratio above 1: equal repeats reach no limit above
  1, and every `repeat_intensity_shift` names two different repeats, the dimmest then the
  brightest. A ratio of distinct repeats rounded just below the limit is still reported.
- **The result no longer depends on the order of the files (fl B2).** A repeat's value took a
  shortcut for equal values (`min == max`) that skipped a NaN image value coming after a finite
  one, so `[1.0, NaN]` gave 1.0 and `[NaN, 1.0]` gave NaN; and its images were averaged in the
  order of their paths, so the mean's last bit (and, for cancelling values near the float64
  maximum, whether a small remainder survived) depended on file names. Now one rule: a NaN image
  value makes its repeat's value NaN, wherever it comes, and the repeat has no ratio
  (`repeat_shift_not_assessable`, reason `overflow`, as for any value past float64); other values
  are averaged in ascending order (`np.mean`, exact where its sum overflows); equal values give
  that value, +0.0 where 0.0 and -0.0 meet.

### Documentation

- **Subnormal means (fl B3).** The docstring of `compare_repeats` and contract §7.2 state the
  known limitation: means and ratios of values below float64's normal range (2**-1022) are
  computed in float64, with fewer significant bits, so a ratio at the limit may be judged either
  side; exact arithmetic is not attempted.

### Migration

- The settings are unchanged (`IntensityCheckSettings`, `repeat_fold_limit` 1.5). Saved settings
  do **not** reproduce v0.12.0's repeat warnings where B1 or B2 changed them: identical repeats
  under a limit within 1e-12 of 1 no longer warn; a repeat with a NaN image value is now always
  not assessable (v0.12.0 sometimes compared it by its finite values, depending on the order of
  its files); and a repeat mean, and so a fold, can differ in the last bit, or more for
  cancelling values near the float64 maximum, which can move a fold exactly at the limit across
  it. `RepeatComparison.values` can differ in the same way.

## v0.12.0 (2026-12-18)

Minor release with one behaviour change of the intensity checks (owner decision of 15 December
2026): biological repeats are compared from two repeats on. No histogram, summary, scaling or
normalized value changes. The preprocessing brick v0.11.0 pins this release.

### Changed

- **Biological repeats are compared from two repeats on (owner decision of 15 December 2026).**
  `repeat_intensity_shift` now fires when the brightest repeat of a condition is 1.5 times the
  dimmest or more, in the images' median or high percentile. The earlier rule needed 4 repeats,
  looked at the median only and judged a repeat by the spread of the few others. New setting
  `IntensityCheckSettings.repeat_fold_limit` (1.5, above 1), also in `to_dict`; limits saved
  without it read as 1.5. `outlier_limit` now concerns images only. The issue's `items` name two
  repeats, the dimmest and the brightest. `MIN_REPEATS_JUDGED` is 2. Equal repeats give no note
  any more. `compare_repeats(summaries)` returns every comparison
  (`RepeatComparison`: each repeat's value, the ratio, or why there is none) before any limit, for
  a brick that shows them. No histogram, summary, scaling or normalized value changes.

## v0.11.0 (2026-12-10)

This release **changes some results and refuses some inputs that v0.10.0 accepted**. Every such
change is listed under *Behaviour changes* below, with what to do. Fitted parameters, plane
histograms (counts, limits, representatives, tails) and the Parquet table of ordinary inputs are
bit-identical to v0.10.0 (`tools/dump_outputs.py`); what moves is the representative-error bound
of float histograms (and so the `exact` flags and the `approximate_parameters` warning that read
it), the intensity checks, the order statistics of `pooling="conditions"` at exact ties (and the
fitted parameters that read them), percentile ranks at decimal ties such as `q = 7` of 100 values
(ChatGPT bt B2), and the refusals.

### Documentation

- **Two-level layout (MorphoBricks-Spec ADR 0016; decisions 97-100, 89).** The README has the
  seven required sections (its Status moved to `docs/advanced/README.md#status`, its
  installation to the new entry guide and `docs/advanced/installation.md`). The new entry guide
  `docs/usage.md` installs `v0.11.0`, marked as the upcoming release, and its first analysis is
  the README's former example, which `tests/test_usage.py` runs on a written table. Moved with
  `git mv`: `docs/contract.md` to `docs/advanced/`, `docs/plan.md` and `docs/archive/` to
  `docs/developer/`. The register lists the (empty) notebook lists in `[documentation]`; the
  gates are not adopted yet (the README's application figure is to come). No code, setting,
  default or output change.
- **The first analysis gives the confirmed repeat pairing** (review ce, blocker B1). The guide's
  example passed `repeat_groups=None`, which pairs biological repeats by folder name, without
  saying so: on a design whose repeats were paired under other folder names it fitted the
  parameters of the wrong pixels. `docs/usage.md` now explains which repeats form a group, gives
  the pairing confirmed in preprocessing as `repeat_groups` (and where to get it:
  `RunInputs.repeat_groups()` of morphobricks-preprocessing), says when `None` is right, keeps
  every group's parameters and applies one group's parameters to an image.
  `tests/test_usage.py` runs it on a table whose paired repeats have different folder names.
  No code, setting, default or output change.

### Changed

- **Two message texts no longer say the scope removes repeat differences** (owner decision
  135). The `biological_repeat_scope` warning said "intensity differences between biological
  repeats are removed, differences between conditions within a repeat are kept", and the action
  of `repeat_intensity_shift` said the scope "removes intensity differences between repeats".
  Both now say that one rescaling per biological repeat, shared by its conditions, reduces those
  differences but does not guarantee they vanish (the README, `docs/usage.md` and the contract
  say the same). Codes, severities, parameters and pixels are unchanged; only the text differs.

### Behaviour changes (read before upgrading)

**Inputs refused that v0.10.0 accepted.** Each one is refused with a message that names the
value and what to do. Nothing is repaired silently.

- **Reserved channel IDs (#122, owner decision 46).** A channel ID now follows the Spec's whole
  rule (experiment-v1 §3.2), compared without regard to case. The Spec's reserved names are
  refused: `c`, `z`, `t`, `z0`, `z1`, `cell`, `nucleus`, `cytoplasm`, `expanded_nucleus`,
  `ring`, `whole`, `condition`, `biological_repeat`, `technical_repeat`, `repeat`,
  `position_id`, `label_id`, `image_file`, `image_path`, `mask_file`, `patch_file`, `patch_id`.
  So are the missing-value words (`""`, `NA`, `nan`, `none`, `null`, `n/a`, `<NA>`). A column
  such as `Histogram_*_NA` used to read back as missing. **Fix: rename the channel** (for example
  `C` → `C1`, `NA` → `NA_488`). `R`, `G`, `B` and near misses such as `c1`, `t0`, `label` and
  `NA_488` stay valid.
- **Negative stain vectors and whites below the floor (#129).** A `custom_od` stain vector with
  a negative component is refused (a negated eosin vector flipped the sign of the map).
  `stain_vectors_from_regions` refuses a region whose mean optical density is negative in a
  channel. A white below `optical_density.FLOOR` (1) is refused. **The v0.6.0 parity case
  "collinear opposite sign" is now refused** as a negative vector, not as collinear
  (`REFUSED_SINCE_129` in `tests/test_stain_check_options.py`). Negative optical density of a
  pixel brighter than the white, and negative concentrations, are still kept and counted, never
  clamped (contract §3.4).
- **`group=""` (#129).** `Parameters(group="")` and `fit(..., group="")` are refused: an empty
  group was written blank and read back as `None`, so `from_columns(to_columns(p)) != p`.
  Give a group name, or `None` for no group.
- **One source file under two labels (#129).** `image_summaries` refuses a file whose planes
  carry two sets of condition or repeat labels, as `iter_image_summaries` did. Before, it split
  the file into two images.
- **In-memory histograms follow the reader's rules (#106).** `PlaneHistogram` and
  `HistogramTail`, built by a calling brick, refuse what the Parquet reader refuses: an
  unsupported pixel type, a bin count that is not a whole number in the type's range, integer
  limits that are not whole numbers in the dtype's range, text limits, and a tail mean or std of
  `None`, text or past float64. NumPy integer limits and bin counts are stored as Python `int`.
- **Plane IDs (L42).** `make_plane_id` refuses what `parse_plane_id` refuses: a `z` or `t` that
  is negative, `bool` or not a whole number (`z=-1`, `z=True`, `z=2.0`), and a path that is not
  text or is empty. Every plane ID it makes now reads back.
- **Conditions weights whose float64 is 0 or not finite (L37, owner decision 40).**
  `WeightedHistogram` (and so `pooling="conditions"`) refuses a weight that is not positive, a
  `Fraction` or integer weight whose float64 underflows to 0 or overflows, and weights whose
  weighted pixel count passes float64's range. Their mean and standard deviation would have
  been silently wrong. The weights `fit` makes are never in this range.

**Inputs accepted that v0.10.0 refused or misread.**

- `from_columns` reads a NumPy floating NaN (`np.float32('nan')`, `np.float16`) as blank, as
  it reads Python NaN and `None` (#129). It used to refuse it as "must hold a finite number".
- A stain vector with very large finite components (1e300, 1e308) is accepted with its unit
  vector (#129): the norm is taken after an exact power-of-two division. v0.10.0 failed with
  NumPy's `LinAlgError`. A vector v0.10.0 accepted keeps its unit vector bit for bit.
- `scalar_inputs.float32_exact` compares in the input's own dtype: a `longdouble` value of
  `1 + 2**-60` now reports `float32_exact` False (#129).

**Numbers that change.**

- **`max_representative_error` of float histograms is a true upper bound (#129, L38, owner
  decision 38).** It is now the exact largest distance from a float64 of a reachable bin to its
  representative, rounded outwards, for every range (before: `(hi/2 - lo/2)/n`, which could be
  below the true distance by a few ulps; #129 fixed subnormal limits only). Tails use the exact
  distance from the mean to the tail's ends for floats as for integers. In the standard dump,
  110 float bounds rise by 1 to 256 ulps (at most 4.7e-14 relative); in the v0.7.0 parity
  corpus, 78 of 174 float bounds rise. Ranges where every reachable bin holds a single float64
  have a bound of exactly 0. No count, limit, representative, tail mean or fitted parameter
  changes from this bound. The exact bound costs about 2 ms per 10,000-bin float histogram, once, when it is
  first read (it is cached).
- **Float planes whose every reachable bin holds one float64 are now exact (#129, L38).** Their
  `max_representative_error` is `0`, so `ImageSummary.exact`, `Parameters.exact` and
  `normalization_exact` become true and the `approximate_parameters` warning is no longer raised
  for them. Example: `[1.0, nextafter(1.0)]` with 2 bins had a bound of 5.55e-17 and now has 0.0.
- **Exact ranks for `pooling="conditions"` (#128).** `fit` weights conditions by exact
  fractions, so a cumulative weight exactly at `q/100` of the total is no longer rounded past
  it. On exact integer data a percentile or median at such a tie can move by a whole value (the
  issue's example: median 2.0 → 1.0). Totals past 2**53 take an exact rational rank too. With
  equal pixel counts the ranks are `PooledHistogram`'s, as before.
- **The percentile rank is exact decimal arithmetic everywhere (ChatGPT bt B2; owner sign-off
  8 December 2026).** `max(1, ceil(q · N / 100))` is computed with integers, `q` the declared decimal
  (`repr` of the float), for `PooledHistogram`, `WeightedHistogram` (exact and float weights),
  the robust-range limits and per-plane order statistics. float64's `q / 100 * N` rounded past a
  whole number at some ties, and NumPy's `inverted_cdf` does too: `q = 7`, `N = 100` gave rank 8
  (now 7); `q = 99.9` and `N` a multiple of 1000 can give rank `N − N/1000 + 1` (now
  `N − N/1000`), though not at every multiple (at `N` = 33,000 float64 gives 32,967 too). A
  one-rank change moves the percentile to the adjacent order statistic, so its value changes by
  the difference between those two adjacent order statistics, which is not bounded in general
  (ChatGPT bz B2): it can cross an intensity gap. On a 1000 × 1000 uint16 image of 10,000 pixels
  at 0, 989,000 at 100 and 1,000 at 2000, percentile `(1, 99.9)` moves the high from 2000 (rank
  999,001) to 100 (rank 999,000): the scale falls by 95% and a pixel of 100 normalizes to 1.0
  instead of 0.05; were the lowest 10,000 pixels at 100 too, the scale becomes 0 and the fit is
  refused (`tests/test_rank_effect_bound.py`). Observed, not guaranteed: on the owner's measured
  real images (8 December 2026) only `high = 99.9` with `N` a multiple of 1000 changed, the
  scale by at most 0.11% (one grey level on those 1000 × 1000 uint16 images) and the normalized
  pixels by at most 0.0004; the owner's sign-off covers the rule and those observed changes.
  A `q` is read as the shortest decimal of its float promoted to float64: `np.float32(99.9)` is
  99.9000015258789, not 99.9. The default
  percentiles 1 and 99.8, the median and the robust range's 0.01 and 99.99 never hit such a tie
  up to 2·10⁷ values (a bounded scan; past it, e.g. `N = 2**53 + 1`, the median rank can
  change); 99.9 of
  `DEFAULT_PERCENTILES` (pooled summaries) and user-chosen percentiles such as 7 can.
- **Repeat intensity check (#134, #21, #22).** `repeat_intensity_shift` treats the biological
  repeat as the unit, as MorphoCoverage does: a repeat's value is the mean of its images'
  medians, judged against all the repeats of its condition (Hampel rule, robust SD = MAD ×
  1.482602218505602, SD where the MAD is 0). A condition with fewer than
  `checks.MIN_REPEATS_JUDGED` (4) repeats is not judged, and an info note says so. Owner-approved
  on 7 December 2026 (false flags per repeat 1.1% → 5.3% without a shift; a shifted repeat found
  in 112/127 → 103/127 cases). The messages name the repeat's mean of medians and the median of
  the repeats.
- **Image outlier check (#22, L39).** Where the MAD of the other images is 0 their SD is used
  instead (the warning says so). Where every value compared with is the same, an
  `image_outlier_not_assessable` or `repeat_shift_not_assessable` note (severity `info`) says
  so, and no scale is invented. L39 adds an exact-constant guard before the SD fallback: values
  that are all equal have zero spread before any SD is computed, and a repeat whose images all
  have the same median takes that median exactly (a mean of equal floats can round away from it,
  and that rounding noise was judged as a spread). A deviation or distance past float64's range
  is stated in the same notes ("overflow") instead of being flagged or skipped silently.
  ChatGPT bt B1 (owner sign-off 8 December 2026): equality is tested before any median, and the median,
  MAD and SD are computed with exact power-of-two scaling, so a tiny non-zero spread is no longer
  0 (fifteen repeats at 0 and one at 1e-200: a false "zero spread" note became the warning that
  the last repeat is 4 SDs away) and a finite spread of huge values is no longer `inf` (an
  "overflow" note became a judged comparison). Equal huge values are "zero spread", not
  "overflow". A repeat whose distance from the median passes float64 is named alone in the
  "overflow" note; the other repeats are judged (one overflowing repeat used to hide a shifted
  one). ChatGPT bz B1 (owner sign-off 8 December 2026): where the robust deviation of values not all
  equal is below the smallest normal float64 (2**-1022), and float64 holds it with fewer
  significant bits or rounds it to 0, the comparison is judged exactly, in rational arithmetic
  (exact median, MAD × 1.482602218505602, or the SD compared squared). Such a below-normal
  deviation is never refused as not assessable and never "zero spread"; a robust deviation or a
  gap from the median that passes float64's range is still said not assessable ("overflow"), as
  before. Fifteen repeats at 0 and one at 5e-324 gave the false note "all have the value
  0"; the last repeat is now flagged at its exact 4 SDs. A MAD of one 5e-324 step was rounded
  by float64 to a distance of 10 instead of 6.74; a MAD that float64 rounds to 0 (`[-0.0, -0.0,
  -5e-324, 1e-300]`) no longer falls back to the SD. A seeded fuzz against the exact rule finds no
  difference in that range. Outside that range nothing changes. A repeat's mean of finite image
  medians whose float64 sum overflows (1e308 and 1.1e308) is the exact mean rounded once to
  float64, and judged, no longer an "overflow" note. ChatGPT ca B1 (owner sign-off 8 December 2026): the
  first version of that fallback scaled the medians down by a power of two and could round a
  representable mean to 0 (medians `[M, M, -M, -M, 32 × 5e-324]`, M the largest float64, mean
  `6 × 5e-324`), so fifteen repeats at 0 beside it gave a false "zero spread" note; that repeat
  is now flagged at its 4 SDs. ChatGPT ca B2 (owner sign-off 8 December 2026): a robust deviation whose
  exact value is just below 2**-1022 but which float64 rounds up to 2**-1022 (MAD
  `3037631787648292 × 5e-324`) skipped the exact judgement, so a repeat or image exactly 3T away
  (T = 2**-1022), beyond the limit by the exact rule, was not flagged; a float64 deviation in
  `[2**-1022, 2**-1021)` is now checked against the exact deviation, and judged exactly where
  that is below 2**-1022. Deviations of 2**-1021 and more are untouched, bit for bit.
- **Saturation that cannot be assessed is said (#112).** An integer image whose saturated
  fraction is blank, because the dtype maximum shares a bin or tail with lower values, gets one
  `saturation_not_assessable` note (new severity `"info"`, `issues.INFO`). The info notes come
  after every warning.
- **`saturated_count` (#120)** is public. The one change in the summaries: a robust-range
  histogram whose overflow holds only the dtype maximum now has an exact saturated fraction
  instead of a blank.
- **Signed zero in the range check (#129).** `outside_robust_count` counts by value, with -0.0
  equal to +0.0, as the tails do. With a robust limit of +0.0, the -0.0 pixels no longer count
  as outside.
- **Exact integer counts at huge totals (#29/#135, owner decision 41).** Integer planes wider
  than 16 bits are binned by integer arithmetic. In v0.10.0, a plane of such a type with a
  span of at most 2**24 values and 2**52 pixels or more summed its counts in float64, which can
  round a count. The counts are now exact integers. This is a correction, kept on purpose. No
  real plane has 2**52 pixels, and below that the counts are bit-identical.
- **`estimate_histogram_memory` is lower** for 32- and 64-bit integer planes (#29): the
  2**24-entry per-value table it used to add is no longer allocated.
- **File mode of `plane_histograms.parquet` (#129).** The file is created with mode 0666 less
  the umask (0644 with umask 022), like any other file. It used to be 0600.

### Added

- **API for the calling bricks:** `Parameters.unapply` and an optional `clip` on
  `Parameters.apply` (#119; `clip=None` gives v0.10.0's bits); `resolve_normalization_request`
  (#118, contract §8.4); `scope_incomplete` (#96, fit's scope check without pooling);
  `saturated_count` (#120); `records.parse_plane_id`, the exact inverse of `make_plane_id`
  (#122); `integrity.check_histogram` (#106).
- `tests/test_brick_api_surface.py` pins every name the calling bricks import and the
  signatures of the methods they call (#123; rescanned for the release wave, L40:
  CellPatcher 814e6e7, MorphoFeature c4b4073, MorphoCoverage a3d95c8, preprocessing 2051257,
  with `tools/api_surface_scan.py`).
- Release evidence tools: `tools/bench.py` (#60; it records a digest of every case's output so
  old and new runs can be shown to agree), `tools/compare_dumps.py` (field-by-field comparison
  of two `dump_outputs` files), `tools/intensity_ledger.py` (the warnings and notes of
  `intensity_checks` on designed and random experiments, compared between two versions) and
  `tests/bound_l38_cases.py` (the before/after of every L38 bound in the parity corpus,
  `tests/data/bound_l38_before_after.json`).
- **MorphoBricks-Spec ADR 0014's shared gates** (one core, one orchestration, thin routes):
  `tools/gates/`, vendored from the Spec with `tools/vendor_gates.py` and pinned in
  `tools/gates.PIN` (checked by `tests/test_gates_pin.py` and the CI job `spec-pin`); the
  register of the canonical math, constants and primitive homes `tools/gates_register.toml`;
  the first baseline `tools/gates_baseline.json` (four G5 duplicates, from the audit of
  6 December 2026). `tools/check.py` runs the gates; the new CI job `gates` runs them on the
  test report (G1) and against the base branch (G2).

### Changed

- `tools/code_rules.py` is now the Spec's `tools/gates/code_rules.py` (same rules; only its
  docstring differs), so its SHA-256 test is replaced by the gates' pin test.
- **The gates' baseline is empty** (ADR 0014 S2, structure only: every output is bit-identical,
  `tools/dump_outputs.py` gives the same digest before and after). `PooledHistogram` and
  `WeightedHistogram` share their mean, standard deviation, percentiles, median and MAD in one
  private base class; each keeps its own rank rule and totals (pixel counts: integer rank;
  weights: float comparison). `checks.py` and `settings.py` check their numeric settings with
  one `parameter_checks.checked_number`, with the same messages.
- **The percentile default `(1.0, 99.8)` is written once**, as `ranges.DEFAULT_PERCENTILE`
  (owner decision of 6 December 2026); `settings.DEFAULT_PERCENTILE` is the same object, imported,
  and `ranges.CENTRAL_PERCENTILES` names it. `optical_density.FLOOR` and
  `ranges.DEFAULT_MIN_CENTRAL_BINS` are registered with `scan_value = false` (same decision).

### Faster, identical outputs

- **The image outlier check is O(N log N)** (#24): each image's median and MAD of the others
  are read from the sorted values with it left out, the same elements and float operations as
  `np.median`. 3,000 images in one group: 4.6 s → 0.02 s; every warning is byte-identical.
- **Integer planes pool through a table, without sorting every bin** (#34): 1,000 uint16
  planes of 256 × 256: 5.7 s → 1.1 s; pooled values, counts and statistics are byte-identical
  (floats, tail means and -0.0 keep the sorting route).
- **Wide integer planes are binned by arithmetic** (#29): no per-value table of the min..max
  span. uint32 256 × 256 with a span of 2**24: 123 ms → 0.9 ms (`tools/bench.py --quick`, best
  of 5); counts identical (the one exception at 2**52 pixels is under *Numbers that change*).
- **Radix selection takes digits only of the keys sharing a wanted prefix** (#30): robust
  ranges of 32- and 64-bit planes 1.05-1.4× faster, identical order statistics.

### Fixed (audit of 6 December 2026)

- `write_plane_histograms` refuses a plane whose label is not text, whose `position_id` is
  blank or whose `z`/`t` is above `int64`, with `ValueError`, before anything is written. A
  null label used to replace an earlier valid table with one the reader refuses; other values
  failed halfway in pyarrow.
- An integer limit text longer than 21 characters is refused with `PlaneHistogramsError`
  (`limit_text`); above 4,300 digits it raised Python's own `ValueError`.
- An empty block of any type is skipped; a non-numeric empty block crashed float planes.
- A `PlaneHistogram` given a dtype in the other byte order (`'>u2'`) takes the native one; it
  was binned as a float histogram.
- Contract §7.1: `intensity_checks` compares summaries by channel ID; the text still said it
  refuses different numbers of channels.

## v0.10.0 (2026-12-02)

Minor release with a **breaking change of file format**: the plane-histogram table is
`plane_histograms.parquet`, **schema version 6** (MorphoBricks-Spec ADR 0008, accepted
19 November 2026; contract §1.6, §6.1, §6.2, §9.1; plan N42 amended). It opens the v0.10.0
wave: every brick that reads the table pins this release. Only the storage changes: the bins
stay exact and `PlaneHistogram` keeps its dense counts, so histograms, pooled statistics,
summaries, checks and fitted numbers are bit-identical to v0.9.0 (`tools/dump_outputs.py` gives
the same dump but for the table's own line, now its content digest).

### Changed

- **`plane_histograms.parquet` replaces `plane_histograms.csv`** (`OUTPUT_FILENAME`;
  `SCHEMA_VERSION` is now the int `6`). One row per XYC plane as before; the 65,536 per-bin
  columns per 16-bit channel give way to two list columns per channel ID,
  `Histogram_Bins_<ID>` (`list<int32>`, the non-zero bins, strictly increasing) and
  `Histogram_Counts_<ID>` (`list<int64>`, their counts): 16 + 13 × IDs columns whatever the
  bin count. Fixed column types (ADR 0008 PQ2); the intensity and binning limits keep version
  5's text. An absent channel has all 13 columns null; a measured channel with no pixel in a
  bin has two empty lists (PQ3).
- The writer is vectorised (`np.flatnonzero` on the dense counts, list columns from offsets)
  and writes with a fixed profile (zstd level 3, dictionary, no statistics, page checksums, no
  stored schema, row groups of at most 32,767 rows), atomically as before (PQ5).
- The reader checks every rule of ADR 0008 PQ4 (types, nulls, list order, range, positivity and
  sums, limit text, `-0.0` in a tail) and then rebuilds version 5's `PlaneRecord` and
  `PlaneHistogram`, so every earlier check still runs. It reproduces the Spec's golden tables:
  the 6 valid ones with their dense counts and content digests, the 36 invalid ones refused
  with no digest (`tests/test_plane_histograms_v6.py`, the tables copied byte for byte and
  pinned in `tests/spec_plane_histograms_v6/`).
- **Tables of schema versions 1 to 5 are refused by their `schema_version` value**, naming
  version 6, `plane_histograms.parquet` and the fix (recompute with the preprocessing brick).
  A `plane_histograms.csv` is read only as far as its header and first row. There is no
  converter and no reader of version 5 (ADR 0008 PQ7, confirmed by the owner on
  1 December 2026).
- `CsvFormatError` is **renamed `PlaneHistogramsError`** (still a `ValueError`), with a
  `reason` attribute naming the rule broken. **`CsvFormatError` stays importable as the same
  class** (from the package and from `morphobricks_normalization.csv_io`), so the calling
  bricks that catch it keep working until they move (see Deprecated).
- Messages and file positions name rows (counted from 1) instead of CSV lines.
- `ChannelMeasurementError` and the biological-repeat-without-statistics error name
  `plane_histograms.parquet`.

### Removed

- **`NormalizationSettings.to_dict()` and `NormalizationSettings.from_dict()`**, deprecated in
  v0.9.0 with this release announced (owner decision of 1 December 2026, keeping that
  promise). Use `to_settings()` with `save_settings()`, and
  `NormalizationSettings(**request_parameters(load_settings(data)))`. What `to_dict()` wrote
  (the flat mapping of v0.8.0 and earlier) stays readable by `load_settings`, with a
  `DeprecationWarning`. `HistogramSettings` and `IntensityCheckSettings` keep their
  `to_dict()` / `from_dict()`.

### Deprecated

- `CsvFormatError` (now the same class as `PlaneHistogramsError`) and the
  `morphobricks_normalization.csv_io` import path stay as aliases in v0.10.0 and are
  **removed in the release after** CellPatcher and MorphoFeature have moved off them (owner
  decision of 1 December 2026).

### Added

- **`pyarrow>=18` is a required dependency** (PQ8), with no upper bound. It is imported only
  inside the functions that read or write the table: `import morphobricks_normalization`
  leaves it unloaded (tested). A missing `pyarrow` raises `ImportError` naming the requirement.
- `content_sha256(path)`: the table's **content digest** (PQ6), the SHA-256 of a canonical
  serialisation of the decoded, checked table. It ignores compression, encodings, row groups,
  statistics and the `pyarrow` version, so it is the table's identity for run manifests and
  provenance; the file's own SHA-256 stays its integrity check. `read_with_content_sha256(path)`
  reads, checks and digests a table once.
- Modules `table_format` (layout, types, errors), `parquet_io` (reader, writer), `table_rows`
  (the checks) and `content_digest`; `csv_io` is kept as an import path re-exporting them.

### Migration

- Runs written with version 5 are **recomputed** with the preprocessing brick (v0.10.0); a
  `plane_histograms.csv` is refused with that fix.
- Calling bricks: open `OUTPUT_FILENAME` (now `plane_histograms.parquet`); catch
  `PlaneHistogramsError` (or `CsvFormatError`, the same class, until it is removed); record
  `content_sha256` where they recorded the table's file SHA-256 as provenance; require
  `pyarrow>=18`. `bin_column`, `BIN_COLUMN_PREFIX` and the bin-count argument of
  `table_header` and `channel_columns` are gone.
- **Release gate (ADR 0008):** before tagging, run `tests/test_plane_histograms_v6.py` and the
  cross-version round trip `tools/pyarrow_gate.py` under `pyarrow` 18.x (the floor) and the
  latest `pyarrow` (the new CI job `pyarrow-gate` does both), and name both versions in the
  release notes.

### Added (since v0.9.0, unrelated to the table)

- `ChannelScopeIncompleteError.code` is `"A_SCOPE_INCOMPLETE"` (a class attribute, as on
  `RegionMaskError`), so a calling brick reads the Spec code without parsing the message
  (#121). The message and the `channels` attribute are unchanged.

## v0.9.0 (2026-11-29)

Minor release (#116) with a **breaking change of default**: the settings follow MorphoBricks-Spec
ADR 0011 (plan N73, contract §4.1, §8.3), and the scope words are those every brick shares,
`biological_repeat | fov | plane | patch`, default `biological_repeat`. Released first, because
CellPatcher and preprocessing build on the new scope words. Fitted numbers are unchanged for the
same scope: `tools/dump_outputs.py` gives byte-identical output to v0.8.0 once `image` is read
`fov` in the written `normalization_scope` and in one warning message.

### Added

- `morphobricks_normalization.settings` exposes the five ADR 0011 functions every brick shares:
  `default_settings()`, `load_settings(path_or_mapping=None)`, `update_settings(settings,
  changes)`, `save_settings(settings, path)` and `request_parameters(settings, section=None)`.
  A settings file is TOML (JSON by its `.json` suffix), `settings_version = 1` with one
  `[common]` section; it may keep only what it changes. Every value is checked by
  `NormalizationSettings` when settings are loaded, updated or saved, and an unknown section
  or key is refused, naming it.
- `defaults.toml` (package data): every setting with its default, unit and help, the one source
  of the defaults, held equal to `NormalizationSettings` by a test.
- `_brick_settings.py` and `_brick_settings.PIN`: the Spec's settings module, vendored byte for
  byte from MorphoBricks-Spec `ce7c0c7` and pinned by its git blob ID
  (`tests/test_brick_settings_pin.py`). Standard library only: still NumPy as the one
  required dependency.
- `NormalizationSettings.to_settings()`: the ADR 0011 mapping of existing settings, every key
  written.
- Scope `plane`: one Z and one T of one image, grouped by `plane_id` (group text
  `<source_relative_path>::z=<z>,t=<t>`), from `plane_histograms.csv` rows or a plane's own
  pixels; `per_time_point` is reset to false at this scope.
- `scope_words` module: `SCOPES`, `DEFAULT_SCOPE`, `LEGACY_SCOPES` and `canonical_scope`.

### Changed

- Scope `image` is renamed `fov` (one field of view: all Z and T planes of one image). The word
  `image` is read as `fov` forever, with a `DeprecationWarning`, wherever a scope is read:
  `NormalizationSettings(scope=...)`, `load_settings`, `update_settings`, `Parameters(...)` and
  the `normalization_scope` column read by `Parameters.from_columns`. It is never written:
  `to_columns`, `to_settings` and `save_settings` write `fov`.
- Messages that named the image scope now name the fov scope: the unknown-scope error, the
  biological-repeat-without-statistics error (contract §9.1) and the `no_intensity_spread`
  warning (contract §7.2).

### Deprecated

- `NormalizationSettings.to_dict()` and `NormalizationSettings.from_dict()` warn and will be
  **removed in v0.10.0**. Use `to_settings()` with `save_settings()`, and
  `NormalizationSettings(**request_parameters(load_settings(data)))`. Old files stay readable:
  `load_settings` reads the flat mapping `to_dict()` wrote (with a `DeprecationWarning`),
  dropping `library_version`; a missing `scope` there means `fov`, the default when it was
  written.

### Breaking

- **The default scope is now `biological_repeat`** (it was `image`). Code that relied on the
  default gets other parameters: pooled over the biological repeat across conditions instead of
  per image, and `fit` on a pixel array, or `check_settings(..., statistics_file=False)`, now
  raises `MethodNotAllowedError` because that scope needs `plane_histograms.csv`.

#### Migration

- For the behaviour of v0.8.0 and earlier, pass the scope explicitly:
  `NormalizationSettings(scope="fov")` (or `scope = "fov"` under `[common]` in a settings
  file). Settings that already name a scope are unaffected.
- Replace `scope="image"` with `scope="fov"`. Rows and settings written with `image` keep
  working; the `DeprecationWarning` names what to change.
- Replace `settings.to_dict()` with `save_settings(settings.to_settings(), path)`, and
  `NormalizationSettings.from_dict(data)` with
  `NormalizationSettings(**request_parameters(load_settings(data)))`.
- Calling bricks that compare a stored `normalization_scope` with a scope word should accept
  `image` as `fov` (MorphoFeature's `normalization_scope` check accepts both during the
  transition, ADR 0011).

## v0.8.0 (2026-11-23)

Minor release (#111, #113, #114, #115): a new module `time_series` for the brightness of a time
series (contract §3.7), moved from the OpticalFlow3D Profiler. Additive: every existing output,
API, message, column and `schema_version` is unchanged, and the package still imports with NumPy
only. Consumers on v0.7.1 can re-pin without code changes; the recorded `library_version`
(settings, range-check and intensity-check provenance) reads `0.8.0`.

- `time_series.equalise_brightness` refuses a positive mean ratio that rounds to 0 in float64
  (`[[1e-200], [1e200]]` with reference 0 returned a black second time point), and checks
  finiteness one time point at a time instead of over the whole result (the boolean array of a
  7 × 11 × 1840 × 1840 window was about 261 MB). Finite results are unchanged, bit for bit
  (OpticalFlow3D Profiler re-validation R5).

- `time_series.equalise_brightness` refuses a factor or scaled value that overflows float64
  (for example a time point whose mean is many orders of magnitude below the reference's)
  instead of returning infinite pixels (`TimeSeriesError`, contract §3.7). Values that were
  finite are unchanged.

- **Brightness of a time series** (plan N72, contract §3.7): new module `time_series` with
  `frame_means`, `brightness_trend`, `equalise_brightness`, `match_histograms` and
  `TimeSeriesError`, moved from the OpticalFlow3D Profiler (`brightness.py`) at the owner's
  request. Time is the first axis; corrections are against a reference time point the caller
  chooses and return new float64 arrays. Additive: no existing output, API, message, column or
  `schema_version` changes; the package still imports with NumPy only.

- Tests: the vendored Spec test material (`tests/spec_fixtures`) is re-pinned from `cc9820f` to
  MorphoBricks-Spec main `1167108`, regenerated with the Spec's `tools/vendor.py`. New fixtures
  i136–i141, t14–t15, v39–v40; i111 is now the valid fixture v38 (`parent_labels`, owner
  decision PL1); `docs/experiment-v1.md` (amendments PL1, RH1 `rgb_header_override`, BM11) and
  `tools/audit/refval.py` changed. The copy equals the Spec at `bf68d30`, the pin of
  morphobricks-preprocessing v0.7.0. Test material only: no library code, output, API, message or
  `schema_version` changes (the library reads no experiment description; `tools/dump_outputs.py`
  digests are unchanged).

## v0.7.1 (2026-11-17)

Patch release (#104, #105, #108): the per-bin work of integer planes is 1.3–1.5× faster, signed
zero is written as `0.0`, and three existing optical-density helpers are documented as stable API
(contract §3.6). Every output equals v0.7.0's, with two exceptions in written text only: a `-0.0`
is now written as `0.0` (#105), and `np.float64` histogram limits of a caller-built
`PlaneHistogram` are now written as plain numbers (`0.25`; before `np.float64(0.25)`, which no
reader could read). Every `schema_version` is unchanged, and no API or message changes; the
package still imports with NumPy only. Consumers on v0.7.0 can re-pin without code changes; the
recorded `library_version` (settings, range-check and intensity-check provenance) reads `0.7.1`.

Signed zero is written as `0.0` (#105; owner decision 17 November 2026, plan N71). Behaviour
change for written text only: no computed value, algorithm, API, schema version or message
changes.

- **Every float the package writes goes through one module**, the new `float_text`
  (`canonical_zero`, `float_text`, `positive_zero`): the float cells of `plane_histograms.csv`
  (`Intensity_Min/MaxIntensity`, `Histogram_BinningMin/Max`, the underflow and overflow means
  and standard deviations), the `Normalization_Offset/Scale_<ID>` columns of
  `Parameters.to_columns()` and the percentiles of `percentile_name` (which already wrote
  `-0.0` as `0`; now through the same helper). A float plane holding both `-0.0` and `+0.0`
  has a `pixel_min` or `pixel_max` of either zero depending on NumPy's `min`/`max`, the element
  order and the platform; the same pixels now write the same bytes everywhere. `x + 0.0`
  changes no float but `-0.0`; NaN and the infinities are written as before. The in-memory
  `PlaneHistogram`, `Parameters` and `ImageSummary` values keep their sign.
- **Values handed to a caller who writes them change only at zero** (`positive_zero`): in
  `ImageSummary.to_row()` and in the run-configuration dictionaries
  `NormalizationSettings.to_dict()` (`percentile`), `HistogramSettings.to_dict()`
  (`robust_quantiles`) and `IntensityCheckSettings.to_dict()` (`saturation_limit`), a float zero
  of either sign, Python or NumPy, becomes the Python float `0.0`; every other value is returned
  as given, with its type and text (an `int` stays an `int`, a `np.float32(0.1)` still writes
  `0.1`), as in v0.7.0.
- **NumPy float limits of a caller-built `PlaneHistogram`** (`compute_*` always gives Python
  numbers): a NumPy float zero of either sign is now written `0.0` too. Side fix: `np.float64`
  limits were written as `np.float64(0.25)`, which the reader refuses; they are now written as
  the Python float's `repr` (`0.25`) and read back. `np.float32` and integer limits are written
  as before (`str`).
- **Files that change**: only those that held `-0.0`, now `0.0` in the same cells (they read
  back as an equal float). No recorded golden or parity table of this repository holds a
  `-0.0`, and `tools/dump_outputs.py` (default and `--corpus`) gives the same digests as
  before (`032b395b…` and `0111f8bd…`).
- **Tests**: `tests/test_signed_zero.py`, which fails on v0.7.0 for every writer path, including
  planes mixing signed zeros in every order of `[-0.0, 0.0, -0.0, 0.0]` and three mixed ones,
  each written in three orders to the same bytes.

Speed only (MorphoBricks preprocessing speed plan, step D6; measured in preprocessing draft PR
#318, `experiments/histogram_numba_study/`): every output is bitwise that of v0.7.0. No new
dependency (NumPy only, no Numba), no API, file format or message change.

- **Per-bin work of integer planes in NumPy int64** (new module `integer_bins`). The bin starts
  (a 65,537-item Python list per call before), the sums of per-value counts into bins, the
  integer bin limits, the representatives, `max_representative_error` and the bin of each order
  statistic of the range check were Python loops over every bin; they are now NumPy int64
  arithmetic on the same formulas (the bin of a value is one exact integer division).
- **The exact Python integers are kept where int64 could not be exact**, chosen by explicit
  conditions: bin starts when `bin_count * width >= 2**62` (64-bit planes with a wide range);
  representatives and the bound from `2**51` on (unchanged `Fraction` bound, #28); bin sums
  when a plane's per-value counts total `2**52` or more (v0.7.0's float64 sums are kept there);
  and histograms a caller built with NumPy integer limits or a NumPy bin count, so their
  results keep v0.7.0's NumPy types (and int64 products never wrap). Float bin positions, tail moments and 32/64-bit pixel binning are unchanged.
- **Identity**: `tests/test_histogram_parity.py` compares every `PlaneHistogram` field, the
  representatives and bound as raw bits, the integer bin limits and their types, `is_exact` and
  the `RangeCheck` of 4,236 cases (the ten pixel types, NaN and +/-inf, subnormal, constant,
  empty and dtype-extreme planes, bin-edge float grids, several bin counts, min-max and robust,
  whole and in 3 blocks, 64-bit ranges on both sides of each int64 condition) with
  `tests/data/histogram_v070_parity.json`, recorded on v0.7.0 (`c6a9f9d`) by
  `tests/histogram_parity_cases.py`; and the kept Python paths with the int64 ones switched off.
  `tools/dump_outputs.py` (default and `--corpus`) gives the digests of v0.7.0.
- **Measured** (the study's data and scripts: `tools/benchmark_run_workers.py` at scale 1, 14 images,
  76 planes, 303 MiB, memory limit 64 MiB; preprocessing v0.6.1 `37c583e`; Linux, 4 shared CPUs,
  load average 2.6–3.4, Python 3.13.18, NumPy 2.5.5; 5 repeats, variants interleaved in rotating
  order, a fresh process per run). Wall time of `run_experiment`, median (min–max):

  | workers | v0.7.0 | this change | speed-up |
  |---|---|---|---|
  | 1 (serial) | 7.23 s (6.25–7.70) | 4.95 s (4.66–5.31) | 1.46× |
  | 2 | 6.24 s (5.78–6.63) | 4.16 s (4.10–5.04) | 1.50× |
  | 4 | 6.18 s (5.66–6.52) | 4.78 s (4.16–5.17) | 1.29× |
  | auto (4) | 6.40 s (5.54–6.56) | 4.51 s (4.11–4.75) | 1.42× |

  Median CPU time fell from 6.6–7.3 s to 4.9–5.5 s. All 40 runs wrote the same bytes in all 6
  files (fixed clock). The normalization suite runs in 20 s instead of 51 s before the new
  parity tests (45 s with them).

Stable API, documentation and tests only (prerequisite P2 of preprocessing's H&E tissue mask,
morphobricks-preprocessing `docs/design/he-tissue-mask.md`, owner decision Q5): no code,
behaviour, output or message change.

- **Three optical-density helpers are stable public API** for other bricks (new contract §3.6):
  `optical_density.optical_density(rgb, white) -> tuple[np.ndarray, float]`, which returns the
  pair `(od, floored_fraction)` (`od` a new float64 `(Y, X, 3)` array,
  `-log10(max(I, 1) / white)`), `optical_density.check_white(white) -> np.ndarray` (a new
  float64 `(3,)` array) and `scalar_inputs.rgb_yxc(pixels, axes) -> np.ndarray` (a new uint8
  `(Y, X, 3)` array). §3.6 gives their arguments, units, dtypes, the floor, every refusal in
  order (type and message; none has a code) and what "stable" means: a change needs the owner's
  approval, a plan §12 entry and a **Breaking** release. They stay module attributes, not
  re-exported from the package root (a root `optical_density` would shadow the module).
- `tests/test_stable_od_api.py` pins their import paths, signatures, the tuple return of
  `optical_density`, one behaviour each and the exception type of every refusal.

## v0.7.0 (2026-11-15)

Step 1 of MorphoBricks-Spec [ADR 0005](https://github.com/CellMigrationLab/MorphoBricks-Spec/blob/main/docs/adr/0005-binary-masks.md)
("one policy for binary masks", accepted 15 November 2026, Spec commit `bf68d30`; plan N70,
contract §3.5). **Breaking** for the region functions; every value of a non-empty boolean region
is unchanged (below). The package still imports with NumPy only.

- **One region checker for every brick** (BM3, BM7): new module `regions` with
  `check_region(mask, shape, *, name)`, which returns the foreground `mask != 0` as a new boolean
  array, or raises `RegionMaskError` (a `ValueError`, `code = "MASK_REGION_INVALID"`, `reason` one
  of `not_an_array`, `masked_array`, `not_2d`, `shape`, `dtype`) with the ADR's fixed message. It
  never labels, casts, thresholds, squeezes or resizes; negative values are inside; an empty region
  is returned, not refused.
- **Region estimates** (BM3, BM8): `RegionEstimate(value, reason)` with the reasons
  `REGION_REASONS = ("empty_region",)` (`EMPTY_REGION`); exactly one of the two is set, the value is
  a tuple of finite Python floats, never NaN.
- **Resolver-version refusal** (BM10): new module `contracts` with
  `refuse_resolver_version(found, supported) -> ResolverVersionError` (a `ValueError`,
  `code = "RESOLVER_VERSION_UNSUPPORTED"`), the only constructor of that code, for the consumers
  of preprocessing's `resolve_request`. It returns the error; the consumer raises it.

**Migration notes** (the ADR's normalization row):

- `optical_density.region_white` returns a `RegionEstimate` (was a tuple) and
  `optical_density.region_vectors` a read-only mapping of `RegionEstimate` (was a mapping of
  tuples): read `.value`. An empty region gives `RegionEstimate(None, "empty_region")` with no
  exception and no NumPy warning (was a `ValueError`); handle `value is None` by not fitting or
  converting with it.
- The region rules of `region_white`, `region_vectors`, `stain.white_from_region` and
  `stain.stain_vectors_from_regions` are `check_region`'s: an **integer** region is accepted (was a
  `TypeError`); a float, complex or object region is `MASK_REGION_INVALID` `dtype` (`ValueError`,
  was `TypeError`); a non-array is `not_an_array` and a masked array `masked_array` (`ValueError`,
  were `TypeError`); a 3-D region is `not_2d` (`ValueError`, was a `TypeError` or a shape
  `ValueError`); a wrong shape stays a `ValueError`, now `MASK_REGION_INVALID` `shape` with the
  fixed message. Code that caught `TypeError` for a bad region catches `ValueError`
  (`RegionMaskError`).
- `stain.white_from_region` and `stain.stain_vectors_from_regions` keep their return types and
  refuse an empty region with the ADR's fixed `empty_region` messages; `stain_vectors_from_regions`
  names every empty region at once, in mapping order (it stopped at the first before). A
  non-mapping or empty `regions` stays a `TypeError` (its message now says "integer or boolean").
- **Unchanged values**: for every non-empty region, the whites and stain vectors are bitwise those
  of v0.6.1 (`b8aa65b`). `tests/data/region_v061_parity.json`, recorded on that commit by
  `tests/region_parity_cases.py` (96 cases, through the four functions and both axes orders), is
  equal to the table the change computes (same SHA-256 on the recording machine); the tests compare
  whites bitwise, and stain vectors bitwise against the v0.6.1 code on the same machine and within
  4 ulps of the recorded values elsewhere (`log10` may differ in its last bits between CPUs). The
  v0.6.0 `stain` parity table is unchanged.

## v0.6.1 (2026-11-14)

Additive release (issue #97, PR #98; #99, PR #100; contract §3.4): consumers can check an
RGB-to-scalar request before reading any pixel with `stain.check_options`, the checks `to_scalar`
already makes. Every output of v0.6.0 is unchanged (frozen in `tests/data/stain_v060_parity.json`).
So are the refusal messages, except for two safety fixes on malformed inputs (a non-`str`
polarizer, nested masked values), listed below with their v0.6.0 outcomes. The package still
imports with NumPy only; the `histology` extra is unchanged. Reviewed independently at `b6ce256`,
`a731a75`, `2605721` and `43e6110` (all findings fixed). The known limitations of v0.6.0 still apply.

- **Pixel-free check of a conversion request** (issue #97, contract §3.4): new
  `stain.check_options(preset, *, white=None, stain_vectors=None, polarizer=None) -> None` makes,
  without pixels, every check `to_scalar` makes of the preset and these arguments (unknown preset,
  needed and unused arguments, polarizer, `white` range and masked values, stain-vector names,
  shape, finiteness, masked values, collinearity and conditioning), so consumers can refuse a
  request before reading an image. `to_scalar` runs it first (one implementation): outputs are
  unchanged (33 conversions pinned against v0.6.0: by SHA-256, except the six `custom_od` conversions,
  whose float32 image and exclusion values (relative tolerance 1e-6) and float64 provenance (1e-9) are
  compared with a tolerance because LAPACK's last bits depend on the CPU), and so are the exception types and
  full messages of the 40 refusals frozen from v0.6.0 in `tests/data/stain_v060_parity.json`, apart
  from the two safety fixes below; an argument error is now reported before a pixel error when both
  are present.
- **Safety fixes to the refusal parity** (PR #98 review). These inputs change classification on
  purpose; each is listed with its v0.6.0 outcome in the frozen table:
  - a `polarizer` that is not a `str` is refused with a `ValueError` naming its type, before the
    membership test. v0.6.0 accepted `np.array(["linear"])` (element-wise comparison) and recorded
    `orientation_valid` as a NumPy array, and raised NumPy's "truth value is ambiguous"
    `ValueError` for a longer array; for bytes, numbers and lists it already raised a `ValueError`,
    and only the message changes (it now names the type). An accepted `str` subclass such as
    `np.str_` is recorded in the provenance as a plain `str`, and `orientation_valid` is always a
    Python `bool` (v0.6.0 kept the `np.str_`);
  - masked content (`np.ma.masked` or a masked array) at any depth of nested lists, tuples or object
    arrays, in `white` or a stain vector (residual included), is refused as masked (`TypeError`)
    before `np.asarray`. v0.6.0 checked only a top-level masked array and the direct items of a list
    or tuple, so these inputs reached `np.asarray` and were refused later as not three numbers or as
    an inhomogeneous sequence (NumPy turned a nested `np.ma.masked` into NaN on the way). The same
    check covers `stain_vectors_from_regions`' `white`.
- **Provenance `axes` is a plain `str`** (issue #99): an accepted `np.str_` axes was recorded as
  given; it is now `str(axes)`, as the polarizer since #98. Outputs are unchanged.

## v0.6.0 (2026-11-13)

Additive release (issue #94, PR #95; plan N67-N69, contract §3.4): a new `stain` module turns one
declared imaging unit into one scalar map with a named preset; scikit-image is the new optional extra
`histology`. Nothing that existed changes: `rgb.py`, `NormalizationParameters`,
`plane_histograms.csv`, the CSBDeep parity path and every public name and output of v0.5.0 are
untouched, and the package still imports with NumPy only. Reviewed independently at `3a7af3e`,
`8cc45da` and `2506e51` (all findings fixed).

**Known limitations** (state them with results):
- RGB inputs are declared 8-bit sRGB only, three samples and no alpha; 16-bit, ICC profiles and
  scanner colour management are not handled.
- `he_custom` is a two-stain model (cross-product residual, declared white), not scikit-image's
  three-stain HED deconvolution; use `he_eosin` for the published conversion.
- The fixed HED/BPX deconvolution keeps scikit-image's floor and zero-clipping; `zero_fraction`
  cannot tell naturally zero components from clipped negatives.
- With a declared white, the luminance and CIELAB projections re-quantise to uint8 (clipping
  reported); `custom_od` floors zero intensity to 1 and keeps negative concentrations.
- The trichrome vectors are one Masson profile, not every protocol; a linear polarizer makes
  orientation unreliable; eosin-derived maps are not collagen-specific.
- Beer–Lambert on scanner sRGB values is an approximation; preset scaling hints are recorded, never
  applied.


- **RGB-to-scalar stain presets** (issue #94, plan N67, contract §3.4): new `stain` module with
  `rgb_to_scalar(pixels, *, axes, preset)` and the preset registry `PRESETS` (`he_eosin`,
  `he_hematoxylin`, `luminance_inverted`, `lab_a`). 8-bit sRGB, `axes` `"YXC"` or `"CYX"`.
  scikit-image is the new optional extra `histology`. `rgb.py`, the parameter columns and
  `plane_histograms.csv` are unchanged.
- **Preset catalogue** (issue #94, plan N68, contract §3.4): general entry point
  `to_scalar(pixels, *, axes, preset, white=None, stain_vectors=None, polarizer=None)`;
  `rgb_to_scalar` delegates to it and the four P0 presets give bitwise identical outputs. New
  presets `fluorescence`, `shg` (passthrough), `psr_brightfield`, `he_custom`,
  `trichrome_custom` (`custom_od`: optical density against a declared white, user stain vectors,
  NumPy only), `psr_polarized` (needs `polarizer`), `trichrome_blue`, `trichrome_green`.
  `StainPreset` gains `modality`, read-only consumer `hints`, `needs`, `inverted`,
  `target_stain` and `exclusion_stain`; the provenance gains `modality` and `hints`. New
  helpers `white_from_region`, `stain_vectors_from_regions`; new pure modules `optical_density`
  and `scalar_inputs`; `PRESETS_BY_MODALITY`.
- **`he_custom` stated as a two-stain model** (review of `8cc45da`): contract §3.4 says plainly that it is not the
  three-stain HED conversion (cross-product residual instead of DAB, log10 OD against the declared white, no
  clipping); the wrong "completion of `rgb_from_hed`" sentence is corrected; the uint8 re-quantisation of the
  declared-white path is documented (at most half a grey level per channel). New tests: the literal published
  vectors independent of scikit-image, `he_custom` on a reference pixel computed by hand, and its difference from
  scikit-image's HED eosin.
- **Review fixes (ChatGPT review of `3a7af3e`)**: a masked `white`, a masked stain-vector component (or a masked
  value inside a list) and a masked region are refused (`TypeError`), never unmasked by `np.asarray`;
  `stain_vectors_from_regions` refuses a reference region holding a pixel with a channel at 0 (its optical density
  would be taken at the floor), while zeros outside the regions are allowed; the condition-number limit is
  documented as a heuristic norm-wise threshold; the `psr_polarized` green-weighted greyscale bias is documented;
  the median-255 refusal of `white_from_region` says a declared white of 255 is still accepted.
- **CellProfiler-style image names** (issue #94, contract §3.4): each stain preset names its image
  (`StainPreset.image_name`, e.g. `he_eosin` -> `Eosin`, `trichrome_blue` -> `MethylBlue`), recorded in the
  provenance; consumers use it as the derived channel's name in feature columns.
- **Default stain vectors and declared white** (issue #94, plan N69, contract §3.4):
  `he_custom` (Ruifrok & Johnston H&E) and `trichrome_custom` (Methyl Blue / Ponceau Fuchsin of
  `rgb_from_bpx`) use published default vectors when `stain_vectors` is not given;
  `psr_brightfield` still needs them. New `StainPreset` fields `accepts`,
  `default_stain_vectors`, `default_stain_vectors_citation`; provenance `stain_vectors_source`,
  `stain_vectors_citation`. `trichrome_custom`'s exclusion stain is renamed `nuclei` ->
  `ponceau_fuchsin`. `luminance_inverted`, `lab_a`, `psr_polarized`, `trichrome_green` accept an
  optional `white` (rescale to `clip(rint(I * 255 / white), 0, 255)`, `white_clipped_fraction`
  reported); without it outputs are bitwise unchanged. The registry moves to `stain_presets.py`
  (re-exported by `stain.py`).

## v0.5.0 (2026-11-11)

Breaking release. Stage 3 S3.2 (MorphoBricks-Spec roadmap; ADR 0003, plan N61–N66, PR #90):
`plane_histograms.csv` schema version 5 and channels named by canonical channel ID everywhere,
plus the numerical-correctness and validation fixes of #91 and #92 merged since `v0.4.0`. See
[Migrating to v0.5.0](#migrating-to-v050).

- **`plane_histograms.csv` schema version 5** (HV1, HV2): one row per plane; the presence column
  `channels` (the plane's IDs in source order, `;`-separated) after the 15 plane columns; the
  per-channel columns of every channel ID of the experiment, sorted, named
  `<Category>_<Feature>_<ID>` (`Histogram_Count_DNA_00042`). An absent channel is blank and a value
  there is refused. `write_plane_histograms(records, path, *, channel_ids, failures=())` needs the
  experiment's channel IDs; new `read_plane_histogram_table` (header IDs and records),
  `table_header`, `header_channels`.
- **Failed measurements** (HV3): `ChannelMeasurementFailure`, `ChannelMeasurementError`,
  `check_measurements`; the writer writes nothing when given a failure, and removes a table an
  earlier run left at the path (`ChannelMeasurementError.removed` names it), so no out-of-date
  table looks current.
- **Version 4 is refused** (HV4) with a message naming version 5 and how to recompute; no converter.
- **Channels by ID**: `PlaneRecord(..., *, position_id, channels)` (required), `channel_histogram(id)`,
  `has_channel`; `PooledHistogram(..., channel=id)`; `fit(..., channels=)` (rows: which IDs, default
  all; pixels: the ID of each entry, required except RGB); `Parameters.channels` are sorted IDs
  (required), `select(ids)`, `apply(..., channels=)`, columns `Normalization_Offset_<ID>` /
  `Normalization_Scale_<ID>`; `ImageSummary.channels`, `summary_columns(channel_ids)`;
  `range_check_issues` takes channel IDs; `Issue.channel` is an ID. RGB uses the IDs `R`, `G`, `B`.
  An index where an ID is expected is refused.
- **Heterogeneous images** (N43 replaced): rows may have different channels, and each channel is
  pooled by its ID. A fitted group in which only some planes have a channel is refused with the
  new `ChannelScopeIncompleteError` (the Spec's `A_SCOPE_INCOMPLETE`, "present in k of n
  planes"), unless the user selects those planes with the new setting
  `NormalizationSettings(partial_channels="planes_with_channel")`, stored by `to_dict` when
  chosen and reported per fit by the new warning `channel_partially_present`. Planes of one image
  with different channel lists are refused.
- **Centred tail moments** (owner decision of 11 November 2026, plan N65; #91's question): the
  underflow and overflow columns are `Histogram_UnderflowCount_<ID>`,
  `Histogram_UnderflowMean_<ID>`, `Histogram_UnderflowStd_<ID>` (and `Overflow`), replacing the
  raw `...Sum_<ID>` and `...SumOfSquares_<ID>`. `HistogramTail(count, mean, std)` replaces
  `HistogramTail(count, sum, sum_of_squares)`. The new module `tail_moments.py` accumulates every
  tail pixel exactly (significand times a power of two, or the integer itself), so the mean and
  the standard deviation are each the float64 nearest the exact value: no cancellation for large
  values with a small spread, no overflow for finite pixels (no scale column needed), and the
  same bits whole or in blocks (they could differ in the last bits before). Pooling adds
  `count · std²` and `count · (mean − pooled mean)²`, and a pooled mean whose tail products
  overflow is redone with exact power-of-two scaling. This supersedes #91's refusal of an
  infinite tail sum of squares and of opposite infinite tail sums below: those tails now give
  their finite mean and standard deviation. Numbers without tails (the default min-max range)
  do not change; with tails, means, standard deviations and percentiles move by at most
  about `1.4e-14` relative in the `tools/dump_outputs.py` cases, and every tail mean of the
  `--corpus` is unchanged.
- **Parameter columns are versioned**: `to_columns` adds `normalization_parameters_version` =
  `2` (appended to `COLUMNS`), and `from_columns` refuses a row without it (the
  `Normalization_Offset_C<i>` columns of 0.4, which would otherwise read as channel `C0`) or of
  another version: fit again.
- `Parameters` moved to the new module `parameters.py` (re-exported by `fitting` and the package).
- Tests: the Spec's test material is vendored at `cc9820f` (`tests/spec_fixtures`, pin test and CI
  check); described-tree tests for the owner's extra-stain case and fixtures v04, v05, v06, v13,
  v17, v22.

Numbers: for planes whose channels are all present, histograms and fits are bit-identical to
schema version 4 (v0.4.0 and the #91/#92 fixes below) for the same pixels: a one-off comparison
of 3600 fitted channels on `v13` trees, the 400 golden fits, and `tools/dump_outputs.py
--corpus` unchanged. `tools/dump_outputs.py` changes only in the table digests (new format), the
added `normalization_parameters_version` column, and `Issue.channel` and messages naming channel
`C0` instead of index `0`.

Numerical-correctness fixes. Each says which outputs change; every other output is
bit-identical (`tools/dump_outputs.py` and `--corpus` lines, and the 400 golden fits).

- **64-bit integers float64 cannot hold (#28).** A bin's representative is the float64 nearest
  its midpoint, rounded once (it was rounded twice, `binning_min` first, which could miss a
  representable value by 2 above `2**53`). `max_representative_error` of an integer plane
  with a value of magnitude `2**51` or more is the exact largest distance between its
  integers and the float64 standing in for them, rounded up, so a histogram is exact only
  when every representative equals its value: `[2**53 + 1]` is no longer reported exact with
  error 0 (its representative is `2**53`; error 1), and `normalization_exact` and
  `Histogram_Exact_<ID>` are false for it. Only int64 and uint64 planes with such values
  change; bin counts and limits never do.

  **Who is affected, and by how much.** Only int64 and uint64 images with a pixel of
  magnitude `2**51` (about `2.25e15`) or more. Every other pixel type (8-, 16- and 32-bit
  integers, float32, float64), and 64-bit images whose values all stay below `2**51`, give
  bit-identical numbers. For the affected images:
  - representatives move by at most one float64 step (at most 1536 for int64 and 2048 for
    uint64 values near `9e18` and `1.8e19`, about `1e-16` relative);
  - `max_representative_error` is the true largest distance: for bins of one value float64
    cannot hold it grows from 0 to at most half a float64 step (for example 1 for
    `[2**53 + 1]`, 170 and 341 for the constant planes `3074457345618258602` and
    `6148914691236517205`), so `is_exact`, `normalization_exact` and
    `Histogram_Exact_<ID>` change from true to false; for wider bins it changes in its last
    bits only;
  - pooled means, standard deviations and percentiles, and fitted offsets and scales, move by
    at most about `3e-14` relative in the `tools/dump_outputs.py` cases (a zscore offset
    `9618469625711740` becomes `9618469625711942`, nearer the exact model mean
    `9618469625711938`).

  Statistics files need not be recomputed: they store counts and limits, which do not change,
  and representatives and bounds are derived when the file is read, so an existing
  `plane_histograms.csv` gives the new numbers. Parameters fitted with v0.4.0 from such
  images differ from a refit by the amounts above.
- **Standard deviations of large finite values (#33).** `PooledHistogram.std` and
  `WeightedHistogram.std` summed squared deviations that overflow for values beyond about
  `1e154` (`[-1e200, 1e200]` gave `inf`, so `zscore` was refused, although its standard
  deviation is `1e200`; a tail could raise a bare `OverflowError`). When the plain sum is not
  finite but the mean and every value are, it is redone with the values divided by a power of
  two, which is exact; every finite result is unchanged bit for bit. A tail whose stored sum
  of squares is infinite (schema version 4 keeps raw sums of squares) is refused by name
  instead of giving `inf`: its spread is not known. No dump output changes. Not changed: the
  raw sums of squares of the file lose precision by cancellation for tails of large values
  with a small spread; a centred representation needs a new schema version. (Done in this
  release by schema version 5's centred tail moments, N65, above; the named refusals of
  infinite tail sums are superseded by it.)
- **Missing conditions per time point (#41).** With `scope="biological_repeat"` and
  `per_time_point=True`, `repeat_missing_conditions` checked each repeat group over all its
  time points, not the groups that are fitted, so a group such as `r1::t=0` with control
  images only gave no warning when treated images of `r1` existed at another time point.
  The groups that are fitted are now checked, and the warning's items and message name them
  (`r1::t=0`). Without `per_time_point` the warning is unchanged. No dump output changes.
- **Exact percentiles in the written method name (#35).** `normalization_method` wrote each
  percentile with `:g`, six significant digits, so different settings shared a name
  (`percentile=(1.000001, 99.8)` and `(1.000002, 99.8)` both wrote `percentile 1-99.8`) and
  `Parameters.from_columns` read parameters fitted with one as the other's. Each percentile is
  now the shortest decimal that reads back as exactly the same float, never in exponent form
  (`NormalizationSettings.method_name`, `percentile_range` and the new `normalization.percentile_name`).
  Names of percentiles with at most six significant digits and at least `0.0001`, the default
  `percentile 1-99.8` among them, are unchanged; others change, for example
  `percentile 1-99.8` becomes `percentile 1.000001-99.8`, and `percentile 1e-05-50` becomes
  `percentile 0.00001-50`. **Not compatible:** a parameter row written before this change with
  such percentiles holds the old short name and is refused by `from_columns` with the existing
  message naming the row's and the settings' names ("Column normalization_method is
  'percentile 1-99.8', but the settings use 'percentile 1.000001-99.8'"); fit the parameters
  again (the owner's ruling of 10 November 2026: no backward compatibility before the first
  pipeline release). Fitted offsets and scales do not change, and no dump output changes.
- **Clip limits and result type of `NormalizationParameters.apply` (#39).** Reversed clip
  limits (`clip=(1, 0)`) gave every pixel the same value, and an integer `dtype` truncated
  and wrapped the normalized values, without a word. `apply` now refuses, with a
  `ValueError` naming the value, clip limits that are not two finite numbers with
  `low < high` (equal limits too), and every result type but float32 and float64. Valid
  calls give bit-identical results; no dump output changes.
- **RGB images of 32- and 64-bit integers are refused (#23).** `check_rgb` accepted every
  integer type although its message, the contract's, asks for 8- or 16-bit colour channels,
  and `apply_rgb` repeats CSBDeep's float32 arithmetic, which cannot hold every 32- or 64-bit
  value (above `2**24`). `check_rgb`, and with it `fit` of RGB pixels or plane rows, now
  refuses `int32`, `uint32`, `int64` and `uint64` with that message ("... but these images
  have 3 channels of type int32 ..."). `uint8`, `uint16`, `int8` and `int16` are accepted as
  before, with bit-identical results; no dump output changes. **Not compatible:** RGB
  images of 32- or 64-bit integers that were fitted before are refused; save them as 8- or
  16-bit, or choose image type `fluorescence`.

### Migrating to v0.5.0

For the consuming bricks (preprocessing, CellPatcher, MorphoFeature) and any other caller. Every
brick should refuse a schema version 5 table explicitly until it is updated. Tables and parameter
rows written by v0.4.0 are refused, never converted: recompute them.

**All callers**

- `PlaneRecord(..., *, position_id, channels)`: `channels` (the plane's canonical channel IDs, in
  the source order of its imaging unit's confirmed list) is required. Use
  `record.channel_histogram(id)` and `record.has_channel(id)`; an index where an ID is expected is
  refused.
- `HistogramTail(count, mean, std)` replaces `HistogramTail(count, sum, sum_of_squares)`;
  `.sum` and `.sum_of_squares` are gone. New module `tail_moments`.
- `fit(..., channels=)`: for rows, the IDs to fit (default every ID some row has); for a pixel
  array, the ID of each entry along `channel_axis` (required, except RGB, whose IDs are `R`, `G`,
  `B`). `PooledHistogram(..., channel=id)` and `pooled_statistics(..., channel=id)`.
- A channel that only some planes of a fitted group have raises the new
  `ChannelScopeIncompleteError` (`A_SCOPE_INCOMPLETE`, "present in k of n planes"; `.channels`
  maps each such ID to the planes that lack it). Fit only the planes with it when the user
  explicitly chooses `NormalizationSettings(partial_channels="planes_with_channel")`; that choice
  is stored by `to_dict`, and each fit then reports the `channel_partially_present` warning listing
  the planes. Offer it only as an explicit user choice.
- `Parameters.channels` are sorted IDs; `select(ids)`, `apply(..., channels=)`. Parameter columns
  are `Normalization_Offset_<ID>` / `Normalization_Scale_<ID>` plus
  `normalization_parameters_version` = `2` (`parameters.COLUMNS` has five entries); `from_columns` refuses a
  row without it or of another version (the `..._C<i>` columns of v0.4.0): fit again.
- `Issue.channel` is a channel ID; `summary_columns(channel_ids)`; `range_check_issues` takes
  channel IDs; `ImageSummary.channels`.
- New: `ChannelScopeIncompleteError`, `NormalizationSettings.partial_channels`,
  `ChannelMeasurementFailure`, `ChannelMeasurementError` (with `.failures` and `.removed`),
  `check_measurements`, `records.check_universe`, `read_plane_histogram_table`,
  `csv_io.table_header`, `csv_io.header_channels`; `Parameters` lives in the new module `parameters` (re-exported).

**preprocessing**

- Build `PlaneRecord(..., channels=)` from the unit's confirmed channel list.
- Call `write_plane_histograms(records, path, channel_ids=<the description's declared [channels]
  IDs>, failures=...)`, giving every parallel shard the same IDs so shards share one header.
- On `ChannelMeasurementError`, report `.failures` (plane and channel) and `.removed` (an
  earlier table removed from the path); nothing is written (HV3).
- In `RunInputs`, read with `read_plane_histogram_table` (header IDs and records). A schema
  version 4 table is refused with a message naming version 5 and saying to run preprocessing
  again (HV4).
- Drop the N43 refusals (images may have different channels); pass channel IDs to
  `range_check_issues`; show `ChannelScopeIncompleteError` as `A_SCOPE_INCOMPLETE`.
- The tail columns (`Histogram_{Underflow,Overflow}{Count,Mean,Std}_<ID>`) are written by the
  library; nothing else changes for them.

**CellPatcher**

- Use `record.channel_histogram(id)`, `fit(..., channels=)`, and `Parameters.apply` / `select` by
  ID. Patch columns are `Normalization_Offset_<ID>` / `Normalization_Scale_<ID>` plus
  `normalization_parameters_version`; old tables are refused. Handle
  `ChannelScopeIncompleteError`.

**MorphoFeature** (`histogram_fit`)

- Map catalogue names to `record.channels`; expect `ChannelScopeIncompleteError` unless the
  settings opt in with `partial_channels`.

**Numbers.** Planes whose channels are all present give the v0.4.0 histograms and fits bit for
bit (3600 fitted channels on `v13` trees, the 400 golden fits, `tools/dump_outputs.py --corpus`
apart from the stored tail fields). With tails (robust range), the stored tail fields change from
sums to centred moments, and pooled means, standard deviations, percentiles and fits move by at
most about `1.4e-14` relative; the #28 64-bit representative fix moves int64/uint64 numbers as
described above.

## v0.4.0 (2026-11-10)

Breaking release: `PlaneRecord.position_id` is required (NM-04) and the readers of old table layouts
are removed (NM-01). See [Migrating to v0.4.0](#migrating-to-v040).

Obsolete-code sweep (SWEEP-NM; inventory rows NM-01, NM-02, NM-04). No fitted number, histogram
or written table changes: `tools/dump_outputs.py` (and `--corpus`) give identical SHA-256 digests on
`main` 1c9ef7c and on this change, and the 400 golden fits are bit-identical.

- **Breaking, NM-04:** `PlaneRecord.position_id` is required and keyword-only. `None`, blank or
  non-text values are refused with a `ValueError`, and `read_plane_histograms` refuses a row whose
  `position_id` is blank with a `CsvFormatError` (it used to read it as `None`). Nothing is filled in
  or guessed. Callers that build records (preprocessing, tests) must pass it; a table written
  before the field was filled must be recomputed.
- **NM-01:** the readers behind the old-version refusals are removed (`_EARLIER_LAYOUT`,
  `_VERSION_3_FEATURES`, the second layout pass). A table of schema version 1, 2 or 3 is recognised
  by the `schema_version` value of its rows alone and refused with the same messages as before,
  which name the version and the fix. A version 1 to 3 header with no rows has no value to read and
  is refused as a table with unexpected columns.
- **NM-02:** `tests/test_schema_v2_equivalence.py` is now `tests/test_fit_goldens.py`, a science
  golden of the 400 fitted parameters of simulated planes against the numbers stored in
  `tests/data/golden_*.{npz,json}`. The checks that only compared tables and one-channel rows of the
  old layout, the two version-2 CSV fixtures and `make_v2_fixture.py` are deleted.

Merged to `main` between `v0.3.4` and `v0.4.0`; from the commit history. Each is a
new refusal or a numerical-range fix (see the pull requests for the exact messages):

- Named refusals for a non-finite z-score scale and for opposing infinite tail sums in the
  pooled mean (#72).
- Percentiles are interpolated between finite extremes without overflowing the gap (#74).
- Float bin centres are computed without overflowing near the float64 limits (#76).
- Float histograms over a very narrow range (down to the smallest subnormal) bin pixels and place bin centres correctly: the position is a bounded fraction times the bin count where the halved arithmetic would round to zero or overflow. Histograms of ordinary ranges are bit-identical (#84).
- Ultra-narrow float ranges (fewer representable floats than bins, e.g. `[0, 5e-324]` with 4 bins): documented and tested, no output changes. Bins no float64 value can fall in may share a representative centre; the centre of every bin holding two or more representable values maps back to it, and a bin holding exactly one can have a centre that rounds into the adjacent bin. New `bin_reachability` helpers state this; `tools/dump_outputs.py --corpus` dumps a generated corpus (all pixel types, extremes, subnormals, one-ulp to full-range float ranges, 2 to 1024 bins) that is bit-identical against `main` (#86).
- Image summaries whose channels disagree, pooled summaries with different percentile
  definitions, and images whose Z/T planes have different pixel types are refused (#77).
- RGB: channel count and pixel type are checked before histograms are built, RGB groups with
  different pixel types are refused before pooling, `Parameters.select` of a strict subset of
  R, G and B is refused, and `apply_rgb` uses one float32 copy (#78).
- `range_check_issues` refuses malformed channels and mixed settings (#79).
- The non-finite scale refusal names no method-specific cause: it says finite pixel values overflowed float64 arithmetic, which is true for min-max, percentile range and robust z-score as well as z-score (#82).
- New `iter_image_summaries(records)`: streaming, bounded-memory per-image summaries for rows
  grouped by image (contiguity required, otherwise refused); `image_summaries` is unchanged (#58).

### Migrating to v0.4.0

Valid inputs give bit-identical results (`tools/dump_outputs.py` and `--corpus` digests are
unchanged, and the 400 golden fits are bit-identical). Two inputs that were accepted before are
now refused:

- **`PlaneRecord` needs `position_id`.** It is required and keyword-only. The preprocessing brick
  (and any other caller that builds `PlaneRecord`s) must pass the position of the plane's field of
  view; `None`, blank or non-text values raise `ValueError`. Nothing is filled in or guessed.
  `read_plane_histograms` refuses a row whose `position_id` is blank with a `CsvFormatError`
  (it used to read it as `None`). A `plane_histograms.csv` written before the field was filled
  must be recomputed by running preprocessing again.
- **Old-version tables are refused, not read.** A `plane_histograms.csv` of schema version 1, 2 or
  3 is recognised by the `schema_version` of its rows and refused with the same pointed messages as
  before; each names the version and says to run the preprocessing brick again to write schema
  version 4. A version 1 to 3 header with no rows is refused as a table with unexpected columns.
  Only schema version 4 is read.

## Release notes moved from the README

The sections below were the README's "Status" section; they are kept as they were written.

Pre-alpha. Milestone 0 (the contract) is done. Milestone 1 moved the existing code here
from morphobricks-preprocessing unchanged, with identical outputs:

- Supported pixel types and bin counts (`dtypes`)
- Per-plane histograms, also of planes read in blocks (`histogram`)
- Plane records, plane identifiers and grouping by labels (`records`)
- Reading and writing `plane_histograms.csv` (`csv_io`)
- Group statistics pooled from histograms (`pooling`)
- Min-max, percentile, z-score and robust z-score parameters (`normalization`)

Milestone 2 added the settings, the scopes and the fitting interface for fluorescence
images:

- `NormalizationSettings` (image type, method, percentiles, consistency, scope, pooling
  weight, per-time-point groups), stored with `to_dict`/`from_dict`, and `check_settings`
  (`settings`)
- The `biological_repeat`, `image` and `patch` scopes: `group_key`, `group_name` and
  `scope_groups`, with repeat groups matched by name or paired by the calling brick
  (`scopes`)
- Pooling weighted per pixel or equally per condition (`WeightedHistogram` in `pooling`)
- `fit` from `plane_histograms.csv` rows or from pixels, and `Parameters` with `apply`,
  `to_columns` and `from_columns` (`fitting`)
- Warnings returned as `Issue` objects (`issues`)

```python
from morphobricks_normalization import NormalizationSettings, check_settings, fit, scope_groups
from morphobricks_normalization import group_name, read_plane_histograms

settings = NormalizationSettings(scope="biological_repeat", pooling="pixels")
warnings = check_settings(settings, statistics_file=True)
records = read_plane_histograms("plane_histograms.csv")
groups, group_warnings = scope_groups(records, settings, repeat_groups=None)
for key, rows in groups.items():
    parameters = fit(rows, settings, group=group_name(key))
    columns = parameters.to_columns()  # normalization_* and Normalization_*_C<i> columns
```

Milestone 2b put the channels across columns (decisions N41–N47):

- `plane_histograms.csv` schema version 3: one row per XYC plane (image, Z and T), with
  each channel's extrema, pixel counts and bins in CellProfiler-style columns
  (`Intensity_MinIntensity_C0`, `Histogram_Count_C1_00042`, ...). Tables of versions 1 and
  2 are refused with a message asking to run the preprocessing brick again; images with
  different numbers of channels are an error.
- `PlaneRecord.histograms` holds one histogram per channel; pooling and fitting take the
  channel index. Histograms, pooled statistics and parameters are bit-identical to those of
  Milestone 2, checked against a version-2 fixture written by that code (`tests/data`).
- Parameters are written as `Normalization_Offset_C<i>` and `Normalization_Scale_C<i>`, one
  pair per channel; `Parameters.select([i])` gives the pair of a single-channel patch.

Milestone 3 added RGB images, with StarDist's percentile normalization (decisions N33,
N39, N40, N48, N49):

- `NormalizationSettings(image_type="rgb")` allows only `method="percentile"` (default
  1–99.8, written `rgb percentile 1-99.8`); another method raises `MethodNotAllowedError`.
- `fit` pools the R, G and B values of the group together, at every scope, from
  `plane_histograms.csv` rows or from pixels: `offset = P(low)`, `scale = P(high) − P(low) +
  1e-20`, with NumPy's linear-interpolation percentiles (`linear_percentile` in `pooling`,
  exact for 8- and 16-bit histograms). The three channels share the values, so colour
  ratios are kept; a region without spread becomes zeros instead of an error.
- `Parameters.apply` repeats CSBDeep's float32 arithmetic, so the result equals
  `csbdeep.utils.normalize(x, 1, 99.8, axis=(0, 1, 2))` bit for bit (`rgb`). CSBDeep is
  not a dependency; the tests compare with it when it is installed.
- RGB needs exactly three channels of an integer type; anything else is refused with a
  message that suggests checking the axis mapping or choosing `fluorescence`.
- Fluorescence methods are unchanged, bit for bit.

```python
settings = NormalizationSettings(image_type="rgb", scope="image")
parameters = fit(rgb_pixels, settings, group="img.tif", channel_axis=-1)  # (Y, X, 3)
normalized = parameters.apply(rgb_pixels, channel_axis=-1)
```

Milestone 4 added the intensity checks, computed from `plane_histograms.csv` rows alone
(decisions N38, N50–N53):

- `image_summaries(records)` gives one `ImageSummary` per image, all Z and T planes pooled per
  channel: median, 1st and 99.8th percentiles, the fraction of pixels at the pixel type's
  maximum and whether the histograms were exact. `to_row()` gives the CellProfiler-style
  columns (`Intensity_MedianIntensity_C0`, ...) for a table; the library writes no file.
- `intensity_checks(summaries, settings)` returns warnings: images far from the other images
  of their condition and biological repeat (`image_intensity_outlier`), biological repeats
  shifted from the other repeats of their condition (`repeat_intensity_shift`), saturated
  images and images without spread. Images are compared only within a condition, so a
  treatment effect is never reported. Each `Issue` names the image or repeat and the channel
  (`Issue.channel`).
- The limits are an `IntensityCheckSettings` (default 3 robust deviations, 1 % saturated
  pixels, at least 5 images per comparison, provisional).
- `unchecked_channels(summaries)` names each image channel without finite pixels
  (`channel_without_finite_pixels`): its summaries are blank, so the checks cannot see it.

```python
from morphobricks_normalization import IntensityCheckSettings, image_summaries, intensity_checks

summaries = image_summaries(records)
table = [summary.to_row() for summary in summaries]  # e.g. pandas.DataFrame(table)
for issue in intensity_checks(summaries, IntensityCheckSettings(outlier_limit=3.0)):
    print(issue.code, issue.items, issue.channel, issue.message)
```

Milestones 2–4 are released as `v0.2.0` (27 October 2026) and Milestone 5 as `v0.3.1`
(28 October 2026); the other bricks pin the latest tag. The tag `v0.3.0` holds the same
code but reports version 0.2.0, as its `pyproject.toml` was not updated; use `v0.3.1`.
`v0.3.2` (30 October 2026) refuses a `plane_histograms.csv` row whose `plane_id`, `image_file`
or `bit_depth` disagrees with its other columns (#18).
`v0.3.3` (3 November 2026) refuses corrupt or ambiguous statistics and parameters instead
of using them (issues #25, #26, #31, #36–#38, #42–#48); valid inputs give bit-identical
results. See [Migrating to v0.3.3](#migrating-to-v033).
`v0.3.4` (5 November 2026) refuses a histogram whose missing `pixel_min` or `pixel_max` used
to be filled in (#47, PR #65), makes means, standard deviations and z-score fits independent
of the CPU thread count, changing their last bits (#67, PR #69), and adds the section 9
code-standards gate (PR #66). See [Migrating to v0.3.4](#migrating-to-v034).

Milestone 5 added a robust histogram range for histograms that are not exact (float planes,
and integer planes with more values than bins), for issue #12 (decisions N54–N60):

- By default nothing changes: bins span each plane's minimum to maximum.
- `HistogramSettings(histogram_range="robust")` bins between the plane's 0.01 % and 99.99 %
  quantiles (adjustable) and keeps the pixels outside as underflow and overflow counts and
  sums, so one hot pixel no longer squeezes the other pixels into a few bins. Exact 8- and
  16-bit histograms never change.
- `plane_histograms.csv` schema version 4 adds `Histogram_UnderflowCount_C<i>`,
  `Histogram_UnderflowSum_C<i>`, `Histogram_UnderflowSumOfSquares_C<i>` and the same for
  `Overflow`; tables of version 3 are refused with a message asking to run the
  preprocessing brick again.
- `histogram_with_range_check` computes a plane's histogram together with a `RangeCheck`: how
  many bins its central range (1st to 99.8th percentile) covers, and how many it would cover
  with the robust range. `range_check_issues` turns the checks into one warning per channel
  for planes below 100 bins, for the preprocessing brick to show.

```python
from morphobricks_normalization import HistogramSettings, histogram_with_range_check
from morphobricks_normalization import range_check_issues

settings = HistogramSettings(histogram_range="minmax")  # or "robust"
histogram, check = histogram_with_range_check(lambda: (plane,), plane.dtype, settings=settings)
warnings = range_check_issues([("img.tif::z=0,t=0", 0, check)])
```

### v0.3.4 (5 November 2026)

- **`PlaneHistogram` refuses a missing extremum (#65, issue #47)**: it no longer fills a
  missing `pixel_min` or `pixel_max` from `binning_min` or `binning_max`. A caller that
  builds a histogram of a plane with valid pixels passes both extrema explicitly, e.g.
  `pixel_min=lo, pixel_max=hi` for a min-max histogram. A `plane_histograms.csv` row with
  one blank intensity limit and valid pixels is refused with a `CsvFormatError` naming the
  column. This change alone leaves every output for valid inputs bitwise unchanged.
- **Means and standard deviations no longer depend on CPU threads (#69, issue #67).** They
  summed with `np.dot`, which the BLAS library splits across its threads, so a z-score fit
  changed in its last bits with `OMP_NUM_THREADS` or `OPENBLAS_NUM_THREADS`. They now add the
  same products with `math.fsum` (the correctly rounded sum): the same bits for any thread
  count, BLAS or platform, never less accurate than before. A sum that overflows float64 is
  still `nan` or `inf`, refused as before. The last bits change (see the migration note).
- **Section 9 code-standards gate (#66)**: `python tools/check.py` runs the shared code
  rules, Ruff and pytest against a shrink-only baseline (`tools/code_rules_baseline.json`,
  taken at `v0.3.3`); CI runs its `--rules` part. No library behaviour changes.

### Migrating to v0.3.4

Results are **not** all bit-identical to v0.3.3:

- **Mean, standard deviation and z-score change in their last bits (#67).** The pooled
  `mean` and `std` (`PooledHistogram`, `WeightedHistogram`, `pooled_statistics`) and the
  `zscore` offset and scale, at every scope, are now the correctly rounded sums of the same
  products, so they can differ from v0.3.3 by a few units in the last place: at most
  3.7e-14 relative on `tools/dump_outputs.py` (134 numbers on 86 of its 1,788 lines; 89 of
  them by 1 ulp, the largest by 317 ulps, for int64 planes with values near 2**53). Cached
  z-score parameters or features computed from them with v0.3.3 are not bitwise
  reproducible with v0.3.4; recompute them rather than mixing the two. Every other output
  (histograms, `plane_histograms.csv`, minimum, maximum, percentiles, median, MAD, the
  min-max, percentile, robust z-score and RGB methods) is bitwise unchanged.

One input that was accepted before is now refused:

- **Histograms with a missing extremum:** a `PlaneHistogram` of a plane with valid pixels
  whose `pixel_min` or `pixel_max` is `None` raises `ValueError` (`CsvFormatError` when read
  from `plane_histograms.csv`, naming the blank column). Earlier versions filled it from
  `binning_min` or `binning_max`. Pass the plane's actual extrema, e.g.
  `PlaneHistogram(..., pixel_min=lo, pixel_max=hi)`. A channel without valid pixels may still
  leave both blank.

### Migrating to v0.3.3

No valid statistics change: on the same inputs, histograms, `plane_histograms.csv` bytes,
pooled statistics, fitted parameters and normalized pixels are bit-identical to `v0.3.2`.
These inputs are now refused with `ValueError` (`CsvFormatError` when read from the file):

- **Pixel blocks:** a non-empty block of another pixel type than the plane's. A block in the
  other byte order (big-endian TIFF) is now converted by value; 16-bit ones were misread.
- **Histograms:** negative or wrapping bin counts, `valid > total`, missing or disordered
  intensity limits on a plane with valid pixels, NaN or impossible underflow/overflow sums.
  `PlaneHistogram.counts` must be a one-dimensional int64 array.
- **Tables:** a `plane_histograms.csv` with the header but no rows; two rows with the same
  `plane_id` (also refused by `write_plane_histograms`, `scope_groups`, `fit` and
  `image_summaries`).
- **Plane coordinates:** `PlaneRecord` `z` and `t` must be whole numbers 0 or above (`None`
  is still 0); booleans, floats (even `1.0`), text and negative values are refused.
- **Repeat groups:** `repeat_groups` that put two biological repeats of one condition in one
  repeat group, or give a present pair an empty or non-text label.
- **Pooling:** a group of more than 2**63 − 1 finite pixels. Counts above 2**53 are now
  exact.
- **Parameters:** a non-finite offset or a scale that is not finite and above 0
  (`Parameters`, `NormalizationParameters`); a channel index that is not a whole number 0 or
  above (booleans, `1.0`, `"1"` are no longer truncated).
- **`Parameters.from_columns`:** a `normalization_scope` that is not a scope, or that differs
  from `settings.scope` (#37). Pass the settings of the run that wrote the row, scope included,
  e.g. `NormalizationSettings(method=..., percentile=..., scope=run_scope)`.
- **Summaries:** `ImageSummary.exact` (`Histogram_Exact_C<i>`) is `None`, not `True`, for a
  channel without finite pixels. The new `unchecked_channels(summaries)` returns a
  `channel_without_finite_pixels` warning for each such channel; `intensity_checks` still
  returns its four codes only, so calling bricks add the new code themselves (#57).
