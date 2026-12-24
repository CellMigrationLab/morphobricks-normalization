# AGENTS.md — MorphoBricks normalization brick

Guidance for AI coding agents (and humans) working on
[CellMigrationLab/morphobricks-normalization](https://github.com/CellMigrationLab/morphobricks-normalization).
Read it, and the documents below, before changing anything.

| File | What it fixes |
|---|---|
| `docs/developer/plan.md` | Goals, methods, scopes, milestones, the owner's decisions N1–N73 (§12) and what is still to be measured (§13) |
| `docs/advanced/contract.md` | Rules other bricks rely on: methods and formulas, interface, scopes and repeat groups, image types, the statistics file, intensity checks, parameter columns, validation |
| `CHANGELOG.md` | Release notes and migration notes |
| `docs/developer/archive/` | Historical record: the two done follow-ups for the calling bricks |

## 1. What the brick is

One importable library (`morphobricks_normalization`) with the normalization methods for
fluorescence and RGB images, the statistics they need, the intensity checks, and the reader
and writer of the statistics file (N2, N33). It is called by:

- **morphobricks-preprocessing**, which walks the experiment folder, asks the image type,
  the biological-repeat pairing and confirmation, writes the statistics file with this
  library's functions and shows its intensity checks;
- **CellPatcher**, which normalizes patches with this library.

Repository map (one module per job):

```
src/morphobricks_normalization/
  dtypes.py         supported pixel types, default and allowed bin counts
  histogram.py      per-plane histogram (PlaneHistogram, compute_plane_histogram,
                    compute_block_histogram for planes read in blocks), memory estimate;
                    robust range with HistogramTail underflow/overflow and
                    histogram_with_range_check, quantiles by radix selection (Milestone 5)
  radix_selection.py  exact order statistics by radix selection (RadixSelection, ordered keys)
                    and the range check's outside count by value (-0.0 equal to +0.0, #129)
  bin_centres.py    float_bin_centres: bin centres that do not overflow near the float64 limits
  bin_reachability.py  float_bin_indices, reachable_float_bins, centres_map_back: which float
                    bins a value can fall in and whether centres map back (#86);
                    float_bin_bound, the float bins' exact bound at subnormal limits (#129)
  integer_representatives.py  integer bin representatives (nearest float64 midpoint) and
                    their exact bound for 64-bit values float64 cannot hold (#28)
  integer_bins.py   whole-number bin starts and limits of integer planes, per-value counts
                    summed into bins, the bin of a value and of an array of values
                    (offset * n // width, no per-value table, #29): NumPy int64 where no step can
                    overflow, exact Python integers (as in v0.7.0) for wide 64-bit ranges
  ranges.py         HistogramSettings, RangeCheck, range_check_issues (Milestone 5)
  integrity.py      invariants every PlaneHistogram and HistogramTail checks when made
                    (counts, limits, tail moments) and the pixel type of every block
  tail_moments.py   exact centred moments of a tail (count, mean, std; schema version 5)
  channels.py       canonical channel IDs (the Spec's Token rule, missing-value words and
                    reserved list, experiment-v1 §3.2): check_channel_id(s)
  records.py        PlaneRecord (one plane_histograms.parquet row: an XYC plane, one
                    histogram per channel; position_id and channels (IDs) required),
                    make_plane_id and parse_plane_id (the one plane_id encoding), group_records; ChannelMeasurementFailure/Error (HV3)
  table_format.py   the layout of plane_histograms.parquet schema version 6 (Spec ADR 0008):
                    column names and types, SCHEMA_VERSION, OUTPUT_FILENAME, the writer
                    profile, PlaneHistogramsError (reason) and its old name CsvFormatError
  parquet_io.py     write/read plane_histograms.parquet: vectorised writer (non-zero bins
                    and their counts as two list columns per channel ID, atomic write),
                    reader, content_sha256 (PQ6), the refusal of v1-v5 tables by value;
                    imports pyarrow inside its functions only (PQ8)
  table_rows.py     the reader's checks (PQ4; list checks with NumPy) and the rebuilt
                    PlaneRecord/PlaneHistogram (dense counts); never imports pyarrow;
                    TableCheckState and check_batch_records check a table batch by batch (GR1)
  content_digest.py the canonical serialisation and SHA-256 of a checked table (PQ6);
                    column_chunk_bytes, the bytes of one chunk of a column (GR1)
  csv_io.py         the old import path, re-exporting parquet_io and table_format for the
                    calling bricks until they move; no reader or writer of its own
  pooling.py        PooledHistogram: pooled counts, never mean-of-means, tails by
                    their means for percentiles and by their moments for mean and std;
                    WeightedHistogram: histograms added with a weight each (Milestone 2);
                    linear_percentile: NumPy's linear interpolation (Milestone 3)
  count_merge.py    merge_counts: (value, count) pairs merged exactly, PooledHistogram's merge,
                    re-exported by pooling (was pooling._merge; GR1)
  weighted_ranks.py exact ranks of WeightedHistogram with whole-number or Fraction weights:
                    weights L / n_c as integer sums (int64, or Python integers), #128
  normalization.py  NormalizationParameters (offset, scale) and the four linear methods
  normalization_request.py  resolve_normalization_request: a request mapping checked and completed
                    with the defaults (NormalizationRequest: settings and clip; contract §8.4, #118)
  settings.py       NormalizationSettings (to_settings; to_dict/from_dict removed in
                    v0.10.0), check_settings, MethodNotAllowedError, DEFAULT_PERCENTILE, and
                    the ADR 0011 functions default_settings, load_settings, update_settings,
                    save_settings, request_parameters (N73); declared_settings, any brick's
                    defaults.toml read once
  defaults.toml     package data: every setting with its default, unit and help (ADR 0011),
                    held equal to NormalizationSettings by tests/test_settings_files.py
  _brick_settings.py  the Spec's ADR 0011 settings module, vendored byte for byte with
                    _brick_settings.PIN (tests/test_brick_settings_pin.py); never edit it:
                    re-vendor with the Spec's tools/vendor_settings.py. Excluded from Ruff
  scope_words.py    the shared scope words biological_repeat | fov | plane | patch, default
                    biological_repeat; canonical_scope reads the old `image` as `fov` (N73)
  scopes.py         group_key, group_name, scope_groups: groups at each scope, repeat groups
  rgb.py            StarDist's percentile normalization: rgb_percentile, apply_rgb
                    (CSBDeep's float32 arithmetic), check_rgb
  stain.py          image-to-scalar presets: to_scalar, rgb_to_scalar, check_options (the
                    pixel-free check of a request, run first by to_scalar), PRESETS (catalogue with
                    modality and consumer hints), white_from_region, stain_vectors_from_regions
                    (optional scikit-image extra `histology`; contract §3.4, N67, N68); both
                    refuse an empty region (N70)
  regions.py        check_region: the one region checker of every brick (`mask != 0`,
                    MASK_REGION_INVALID, RegionMaskError); RegionEstimate (value or
                    `empty_region`) of region_white and region_vectors (Spec ADR 0005, N70)
  contracts.py      refuse_resolver_version: the only constructor of
                    RESOLVER_VERSION_UNSUPPORTED (ResolverVersionError) for the resolver's
                    consumers (Spec ADR 0005, N70)
  optical_density.py  optical density against a declared white, stain matrices (normalised,
                    cross-product completion, collinearity and conditioning checks), unmixing,
                    region_white and region_vectors (RegionEstimate, N70)
                    (NumPy only; the `custom_od` presets)
  time_series.py    brightness of a time series (time first): frame_means, brightness_trend,
                    equalise_brightness, match_histograms against a reference time point
                    (contract §3.7, N72; moved from the OpticalFlow3D Profiler)
  scalar_inputs.py  input checks of the presets: RGB with declared axes, single YX planes
  fitting.py        fit, by channel ID; scope_incomplete, its A_SCOPE_INCOMPLETE check alone (#96)
  parameters.py     Parameters (apply with optional clip, unapply, select, to_columns, from_columns with
                    Normalization_Offset_<ID> and Normalization_Scale_<ID>)
  summaries.py      ImageSummary, image_summaries, summary_columns: one row per image,
                    Z and T pooled, from plane_histograms.csv rows (Milestone 4)
  repeat_comparison.py  compare_repeats: how far the biological repeats of a condition differ;
  checks.py         IntensityCheckSettings, intensity_checks: the four intensity warnings;
                    unchecked_channels: channels without finite pixels
  stable_spread.py  the checks' median of a quarter and exact mean rounded once where
                    float64's sum overflows, the leave-one-out medians (ChatGPT bt B1), and
                    the exact judgement of a spread below float64's normal range (bz B1, ca)
  parameter_checks.py  finite offsets, positive scales and whole channel indices that
                    NormalizationParameters and Parameters check when made; the scope
                    from_columns checks against the settings
  issues.py         Issue: warnings returned to the calling brick (channel for the checks)
tests/              pytest with simulated planes (tests/simulation.py); tests/data holds
                    the golden pixels and fitted parameters of tests/test_fit_goldens.py and
                    stain_v060_parity.json, the v0.6.0 refusals and output digests of
                    tests/test_stain_check_options.py (recorded by tests/stain_parity_cases.py),
                    and region_v061_parity.json, the v0.6.1 region whites and stain vectors of
                    tests/test_regions.py (recorded by tests/region_parity_cases.py), and
                    histogram_v070_parity.json, the v0.7.0 histograms, representatives, bounds
                    and range checks of tests/test_histogram_parity.py (recorded by
                    tests/histogram_parity_cases.py); tests/spec_plane_histograms_v6 is the
                    pinned byte copy of the Spec's schema 6 golden tables (6 valid, 36 invalid;
                    PIN.toml), read by tests/test_plane_histograms_v6.py; never edit it
tools/check.py      the release gate: ruff format, pytest, the code standards (design v0.4 §9)
                    and the ADR 0014 gates; `--rules` runs only the standards and the gates (CI);
                    tools/code_rules_baseline.json is the standards' shrink-only baseline taken at
                    v0.3.3 (never add or raise an entry)
tools/gates/        MorphoBricks-Spec's shared ADR 0014 gates and code_rules.py: a pinned copy
                    (tools/gates.PIN, checked by tests/test_gates_pin.py and CI), written by the
                    Spec's tools/vendor_gates.py; never edit it here (fix the Spec, then re-pin)
tools/gates_register.toml  the register of this brick's canonical math, constants and primitive
                    homes (G3, G4, G6); tools/gates_baseline.json the gates' shrink-only baseline
tools/pyarrow_gate.py  the ADR 0008 release gate's cross-version round trip (write under one
                    pyarrow, check under another; CI job pyarrow-gate)
tools/dump_outputs.py  bit-exact dump of the outputs for valid inputs and its SHA-256, to
                    show a change leaves them unchanged (run on base and change, compare)
tools/bench.py      seeded, best-of-N timings of the kernels and end-to-end steps (plane
                    histograms per pixel type, sparse wide integers, pooling, fit, summaries
                    and checks, the Parquet table) with the package commit; `--quick` runs in
                    under a minute. Run base and change on one machine; a speed-up counts only
                    with identical dump_outputs digests (#60); each case records a digest of its
                    output, so old and new runs are shown to agree
tools/compare_dumps.py  field-by-field comparison of two dump_outputs files (raw values shown)
tools/intensity_ledger.py  the warnings and notes of intensity_checks on designed and random
                    experiments (`--out`), and their differences between two versions (`--compare`)
tools/api_surface_scan.py  AST scan of what the calling bricks import from this package, the
                    source of tests/test_brick_api_surface.py
```

The six modules `dtypes` to `normalization` were moved from morphobricks-preprocessing
commit `fd923c9` in Milestone 1 with only the package name changed; keep their behaviour
and messages unchanged (contract §1), apart from the owner-approved move of the channels
into columns (contract §1.3). Milestone 2 added `settings`, `scopes`, `fitting`, `issues`
and `WeightedHistogram`; Milestone 2b put the channels across columns (`plane_histograms.csv`
schema version 3, per-channel parameter columns); Milestone 3 added `rgb` and
`linear_percentile` for RGB images; Milestone 4 added `summaries` and `checks`, the
intensity checks, and `Issue.channel`; Milestone 5 added `ranges`, the robust
histogram range with underflow and overflow (`plane_histograms.csv` schema version 4) and the
range check; v0.10.0 moved the table to `plane_histograms.parquet` (schema version 6, Spec
ADR 0008) without changing a histogram.

## 2. Rules of the repository

**Changelog.** A PR adds `changelog.d/<branch-or-PR>.<added|changed|fixed|removed>.md`, never edits CHANGELOG.md; the release PR runs `tools/changelog.py assemble VERSION DATE` (`changelog.d/README.md`).

1. **Pure library.** No widgets, notebooks, command line or folder walking. Functions
   receive pixel arrays, statistics and settings, and return statistics, parameters and
   arrays. Intensity checks return tables and warnings; the calling bricks display them.
2. **Never modify source data.** `apply` returns a new array. Never apply a transformation
   the user did not choose.
3. **Every algorithm once.** Reuse one implementation across image types, scopes and
   statistics sources (files or pixels), so that the same inputs always give the same
   numbers. StarDist's RGB normalization is implemented here in NumPy; CSBDeep is used only
   as an optional check in tests (N33).
4. **Only meaningful choices.** A method the image type does not allow, or a scope the
   statistics do not support, is refused with a message naming an allowed alternative
   (contract §5, §9).
5. **Plain-language errors.** Every error and warning says what happened, which images,
   groups or patches are affected, and what to do, in the style of the other MorphoBricks
   bricks. The library never prints: errors are exceptions, warnings are returned to the
   caller. Technical details belong in the caller's log.
6. **Contract first.** File formats, column names, method names and defaults are fixed in
   `docs/advanced/contract.md`. Changing a file format needs a new `schema_version`; changing any
   other rule needs the owner's approval, recorded in plan §12. Provisional defaults (plan
   §13) are marked as such and change only after measurement.
7. **Parameters as numbers.** Parameters are numeric columns, never JSON; only the
   method's columns are written; settings are stored once per run (N21, N23).
   `from_columns(to_columns(p))` must equal `p` exactly.
8. **Dependencies.** Required: `numpy` and `pyarrow>=18` (the statistics file is Parquet since
   schema version 6, Spec ADR 0008 PQ8; no upper bound, the release gate below), and
   `pyarrow` is imported only inside the functions that read or write the table, so
   `import morphobricks_normalization` never loads it (a test checks this). The optional extra
   `histology` (scikit-image) is imported lazily by `stain.py` alone (N67). No GPU,
   deep-learning, widget or file-format dependency beyond what the statistics file needs.
   **Release gate (ADR 0008):** before every release, the golden-table tests
   (`tests/test_plane_histograms_v6.py`) and a cross-version round trip
   (`tools/pyarrow_gate.py`) run under the floor (the latest `pyarrow` 18.x) and the latest
   `pyarrow` (CI job `pyarrow-gate`); the release notes name both versions.

9. **One core, one route (Spec ADR 0014).** The gates of `tools/gates/` run in
   `tools/check.py` and in CI (job `gates`: G1 on the test report, G2 against the base branch).
   A new formula, edge rule or scientific constant goes into `tools/gates_register.toml`, with
   its home, before it is used anywhere else. The gates' baseline (`tools/gates_baseline.json`,
   first written by the audit of 6 December 2026, empty since its four duplicates were merged) only shrinks: lower it with
   `python tools/gates/gates.py --lower-baseline`, never raise it without the owner's decision.
   **What the gates cover here:** normalization ships only its Python API (no command line, no
   entry point, no notebook), so G9's wrapper and notebook checks and G10's route rows have
   nothing to check; G3-G8 apply. `optical_density.FLOOR` and `ranges.DEFAULT_MIN_CENTRAL_BINS`
   are registered with `scan_value = false` (owner decision of 6 December 2026: their values, 1
   and 100, are too common for G6's literal scan). G6 does not scan tuple constants: the percentile
   default `(1.0, 99.8)` is written once, as `ranges.DEFAULT_PERCENTILE`, which `settings` imports
   and `ranges.CENTRAL_PERCENTILES` names.

## 3. How we work

1. **Read first:** the plan, the contract and the modules you touch.
2. **Ask before deciding.** Decisions N1–N73 are final (those marked withdrawn in plan §12 no longer apply); do not re-open them. A choice the
   plan and the contract leave open, and any change of product behaviour or file format,
   is the owner's: ask with 2–4 options, the recommended one first.
3. **Outputs stay bit-identical** unless a change says otherwise. `tests/test_fit_goldens.py` keeps the fitted
   parameters of simulated planes equal to the numbers stored in `tests/data` (contract §1.3).
4. **Tests** use simulated data generated in the tests; real data only as an optional
   check. Each formula is tested against a direct implementation (plan §11).
5. **Style** as in morphobricks-preprocessing: Python 3.11+ (MorphoBricks decision D01), `ruff` (line length 100,
   NumPy docstrings), small modules with one job each, comments that explain why.
6. **Done means** `python tools/check.py` passes (Ruff's findings go through the shrink-only
   baseline, so plain `ruff check .` still lists the baselined debt) and the docs are updated. Report honestly what was verified and what was not.
7. **One milestone per branch and PR** against `main`. Do the task asked; list unrelated
   problems as follow-ups.
