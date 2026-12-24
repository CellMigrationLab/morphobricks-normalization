# Normalization Brick Contract

> See also: [Plan](../developer/plan.md) · [Preprocessing follow-up](../developer/archive/followup_preprocessing.md) (done) ·
> [CellPatcher follow-up](../developer/archive/followup_cellpatcher.md) (done)

This document fixes the rules other bricks can rely on: the methods, the scopes and repeat
groups, the image types, the statistics file, the intensity checks, the parameter columns and
the validation severities. It implements the decisions of the [plan](../developer/plan.md) (§12) as
simplified on 26 October 2026 (N29–N40), with channels in columns (N41–N47) and with the RGB details of Milestone 3 (N48–N49), the intensity-check interface of Milestone 4 (N50–N53) and the robust histogram range of Milestone 5 (N54–N60); it does not change any of them. The earlier contract
with modality profiles, purpose rules, colour statistics and references is withdrawn.

- Changing a file format (§6) requires a new `schema_version` of that file.
- Changing any other rule requires the project owner's approval and an entry in plan §12.
- Values marked **Provisional** are defaults left to measurement by plan §13; they are
  recorded with every result and may change once measured.

| Section | Implemented in |
|---|---|
| 1. Existing code | Milestone 1 (moved unchanged; done) |
| 2. Interface; 3.1–3.2 fluorescence methods; 4. Scopes and repeat groups; 8. Columns | Milestone 2 (done; `image_summaries` and `intensity_checks` of §2.2 in Milestone 4, done) |
| 3.3 RGB method; 5. Image types | Milestone 3 (done) |
| 1.3 and 6. Channels across columns (`plane_histograms.csv` schema version 3); per-channel columns of 7.1 and 8.1 | Milestone 2b (done; the columns of 7.1 in Milestone 4, done) |
| 7. Intensity checks | Milestone 4 (done) |
| 1.4 Robust histogram range and range check; `plane_histograms.csv` schema version 4 (6.2) | Milestone 5 (done) |
| 1.5 and 6. Channels by canonical channel ID (`plane_histograms.csv` schema version 5); per-channel columns of 7.1 and 8.1 by ID | Stage 3 S3.2 ([ADR 0003](https://github.com/CellMigrationLab/MorphoBricks-Spec/blob/main/docs/adr/0003-plane-histograms-v5.md); v0.5.0) |
| 1.6 and 6.2. `plane_histograms.parquet` (schema version 6), its reader, writer and content digest | [ADR 0008](https://github.com/CellMigrationLab/MorphoBricks-Spec/blob/main/docs/adr/0008-plane-histograms-v6.md) (v0.10.0) |
| 3.5 Regions (`check_region`, `RegionEstimate`) and the resolver-version refusal | [ADR 0005](https://github.com/CellMigrationLab/MorphoBricks-Spec/blob/main/docs/adr/0005-binary-masks.md) step 1 (plan N70; v0.7.0) |
| 3.6 Stable optical-density helpers (`check_white`, `optical_density`, `rgb_yxc`) | Documented as stable API for preprocessing's H&E tissue mask (P2; no code change; v0.7.1) |
| 3.7 Brightness of a time series (`time_series`) | Moved from the OpticalFlow3D Profiler (plan N72; v0.8.0) |
| 9. Validation | With the milestone of each check |

Notation: `x` is a pixel value in source units; `n` a pixel count; channels are numbered
from 0 in the image's channel order; R, G, B are channels 0, 1, 2 of an RGB image.

---

## 1. Existing code (Milestone 1)

### 1.1 Modules moved unchanged

The following modules move from `morphobricks_preprocessing` (as of commit
[`fd923c9`](https://github.com/CellMigrationLab/morphobricks-preprocessing/commit/fd923c95f4b36064e82ba4d4df8a294b7280d140),
the commit CellPatcher pins) to the package `morphobricks_normalization`, with their tests
(`test_histogram.py`, `test_csv_io.py`, `test_pooling.py`, `test_normalization.py`) and the
test helpers they use (`conftest.py`, `simulation.py`, copied: other preprocessing tests
keep using theirs):

| Module | Public names |
|---|---|
| `dtypes.py` | `MAX_BIN_COUNT`, `DEFAULT_FLOAT_BIN_COUNT`, `MIN_FLOAT_BIN_COUNT`, `INTEGER_DTYPES`, `FLOAT_DTYPES`, `UnsupportedDtypeError`, `check_supported`, `is_integer`, `bit_depth`, `default_bin_count`, `validate_bin_count` |
| `histogram.py` | `PlaneHistogram`, `compute_plane_histogram`, `compute_block_histogram`, `estimate_histogram_memory` |
| `records.py` | `SINGLE`, `LEVELS`, `PlaneRecord`, `make_plane_id`, `group_records` |
| `csv_io.py` | `SCHEMA_VERSION`, `OUTPUT_FILENAME`, `METADATA_COLUMNS`, `BIN_COLUMN_PREFIX`, `CsvFormatError`, `bin_column`, `write_plane_histograms`, `read_plane_histograms` |
| `pooling.py` | `DEFAULT_PERCENTILES`, `NoValidPixelsError`, `PooledStatistics`, `PooledHistogram`, `pooled_statistics` |
| `normalization.py` | `NORMAL_CONSISTENCY`, `NormalizationParameters`, `min_max`, `percentile_range`, `z_score`, `robust_z_score` |

"Unchanged" means:

- The code is the same, apart from the package name in imports and docstring
  cross-references.
- Histograms, CSV files and parameters are bit-identical to those of the preprocessing
  package at that commit (plan §11).
- Exceptions keep their types and messages (later milestones may raise subclasses of the
  same types, so existing `except` clauses keep working).
- The preprocessing brick keeps deprecated re-exports for one version (N6, follow-up P1).

Additions in later milestones extend these modules or add new ones; they never change the
behaviour of the names above, with one owner-approved exception (§1.3).

### 1.3 Channels across columns (Milestone 2b)

Decisions N41–N44 change the layout of the moved code's table: `plane_histograms.csv` holds
one row per XYC plane with every channel in its own columns (schema version 3, §6.2), instead
of one row per plane and channel. (Stage 3 replaces the C-index channel token and N43 by
channel IDs and per-row presence, §1.5; this section records Milestone 2b.) Accordingly, in
Milestone 2b:

- `PlaneRecord` describes one XYC plane and holds one histogram per channel; `plane_id` has
  no channel coordinate.
- `write_plane_histograms` and `read_plane_histograms` write and read schema version 3
  only; a table of version 1 or 2 is refused with `CsvFormatError` naming its version
  (the preprocessing brick recomputes it on its next run). Since Milestone 5 they write and
  read schema version 4 only (§1.4, N56), and since Stage 3 schema version 5 only (§1.5).
- `group_records`, pooling and fitting take a channel index wherever they used the row's
  `c`; pooled statistics, parameters and the histograms themselves are unchanged, bit for
  bit.

The names that change:

| Module | Milestone 2b |
|---|---|
| `records.py` | `PlaneRecord(..., histograms, z, t, *, position_id)` (`position_id` is required and keyword-only; None and blank text are refused): `histograms` holds one `PlaneHistogram` per channel (a single histogram is accepted for one channel), all with the same pixel type, bin count and size; `channel_count`, `channel_histogram(c)`. No `c` and no `histogram`. `make_plane_id(path, z=, t=)`. `group_records` and `PlaneRecord.group_key` never used `c` and are unchanged. |
| `csv_io.py` | `SCHEMA_VERSION = "3"`; `METADATA_COLUMNS` are the plane columns of §6.2; `CHANNEL_FEATURES`, `channel_column(feature, c)`, `channel_columns(c, bin_count)`; `BIN_COLUMN_PREFIX = "Histogram_Count"` and `bin_column(c, index)`. The writer raises `ValueError` and the reader `CsvFormatError` for different channel counts (N43). |
| `pooling.py` | `PooledHistogram(histograms, channel=None)` and `pooled_statistics(..., channel=None)`: `channel` picks the channel of records and may be left out when every record has one channel. `WeightedHistogram` adds pooled histograms of one channel, as before. |
| `fitting.py` | `fit` pools channel `i` of every row of the group; rows with different channel counts are refused. `Parameters.channels` and `select` (N46); `COLUMNS` holds the four `normalization_*` columns, `offset_column(i)` and `scale_column(i)` the per-channel ones. |

### 1.2 Pixel types, histograms, group statistics, linear parameters

These rules were defined in the
[preprocessing contract](https://github.com/CellMigrationLab/morphobricks-preprocessing/blob/main/docs/contract.md)
(§3, §4, §6 and §7) until the preprocessing follow-up P1 moved them here unchanged. The
moved code (§1.1) implements them.

#### 1.2.1 Pixel types and bin counts

| Kind | Types | Default bins | Allowed bins |
|---|---|---|---|
| Integer | int8/16/32/64, uint8/16/32/64 | min(65,536, 2^bits) | 1 to min(65,536, 2^bits) |
| Float | float32, float64 | 10,000 | 2 to 65,536 |

Everything else (bool, complex, float16, ...) is rejected (`UnsupportedDtypeError`).
The preprocessing brick adds two rules for a whole experiment: one dtype per experiment,
and the same bin count for all its planes (preprocessing contract §3).

#### 1.2.2 Histogram semantics

Notation in this section: `n` = `bin_count`, `lo` = `binning_min`, `hi` = `binning_max`
(the per-channel columns of §6.2).

##### Integer planes

`lo` and `hi` are the plane's exact minimum and maximum, or its robust limits (§1.4).
`W = hi − lo + 1` values.

- If `W ≤ n`: bin `i` holds exactly the value `lo + i` for `i < W`; bins `W .. n−1` are
  empty. The histogram is exact.
- If `W > n`: bin `i` holds the values `lo + ceil(i·W/n)` to `lo + ceil((i+1)·W/n) − 1`.
  Limits are whole numbers, consecutive bins touch without gaps or overlaps, and widths
  are `floor(W/n)` or `ceil(W/n)` values.
- Representative value of a bin: `(first value + last value) / 2`, the float64 nearest it.
- Bound: every pixel is within `(widest bin − 1) / 2` of its representative.
- Planes with a value of magnitude `2**51` or more (64-bit types, #28): float64 cannot hold
  every value there (`2**53 + 1` is stored as `2**53`), so the bound is the exact largest
  distance between a bin's (or tail's) integers and the float64 standing in for them, rounded
  up. A bin is exact only when its representative equals its value, so `normalization_exact`
  is false for a group with such a value. Counts and bin limits stay exact integers. Below
  `2**51` representatives and bound are exact float64 arithmetic, unchanged.

##### Float planes

`lo` and `hi` are the plane's finite minimum and maximum, or its robust limits (§1.4); NaN
and ±infinity are ignored.

- Bin width `(hi − lo) / n`. Bin `i` is `[lo + i·width, lo + (i+1)·width)`; the last bin
  also includes `hi`. A pixel `x` goes to bin `floor((x − lo) / width)`, clipped to
  `n − 1` (edge assignment is subject to floating-point rounding).
- Constant plane (`lo == hi`): all pixels in bin 0; representative `lo`. The same for
  robust limits that coincide: every pixel between them has that value.
- No finite pixels: `lo`, `hi` blank; all counts 0.
- Representative value: the bin midpoint `lo + (i + 0.5)·width`.
- Bound: every pixel is within about `width / 2` of its representative.
  `max_representative_error` is the exact largest distance from a float64 of a reachable bin
  (its first and last float64) to that bin's representative, rounded up to the next float64:
  the smallest float64 that bounds every pixel (owner decision 38, L38). The representatives
  are rounded, so this can exceed `width / 2` by the representative's rounding (`[1, 2]` with
  3 bins: the first representative `1.1666666666666667` lies more than `1/6` above `1`, and
  the bound is `0.16666666666666674`). Up to v0.10.0 ordinary ranges took `(hi/2 − lo/2) / n`,
  a few float steps below the true distance on most ranges, and only subnormal limits or a
  range below `n·2**-1000` took the exact distance (#129; two bins over `[-6, -4]·5e-324` give
  5e-324, not 0).
- Ultra-narrow ranges (#86): when `[lo, hi]` holds fewer representable floats than bins
  (`[0, 5e-324]` with 4 bins), bins that no value can fall in may share a representative
  (`0, 0, 5e-324, 5e-324`); they stay empty and the bin count is not reduced. Every bin that
  holds two or more representable values has a representative that falls in that bin. A bin
  holding exactly one can have a representative that rounds to the neighbouring float, in the
  adjacent bin, because its midpoint is not representable. Bins and representatives are
  unchanged by this statement.

##### Planes read in blocks

A plane too large for the memory limit is read in blocks (rectangles of its stored strips,
tiles or chunks). Its extrema, pixel counts and bin counts are exactly those of the whole
plane, so a row never depends on whether, or in which blocks, its plane was read. With the
robust range (§1.4) this holds for the limits, the counts and the tail counts too; only the
tails' float sums may differ in the last bits, because they are added block by block.

Every non-empty block must hold the plane's pixel type: a block of another type (another
kind, width or signedness) is refused with `ValueError` naming the block and both types,
because reading its bytes as the plane's type would change its values and its number of
pixels. A block stored in the other byte order (for example a big-endian TIFF read on a
little-endian computer) holds the same type and is converted by value.

##### Invariants of a histogram

`PlaneHistogram` and `HistogramTail` check these rules when they are made, whether
computed, built by a calling brick or read from the statistics file (module
`integrity.py`); a histogram that breaks one is refused with `ValueError`, never clipped or
filled in:

- The statistics file reader's rules hold in memory too (#106): `dtype` is a supported pixel
  type (bool, float16, complex refused), `bin_count` a Python or NumPy integer the type allows
  (`validate_bin_count`; `2.0` refused), an integer plane's limits whole numbers (Python or
  NumPy integers, converted exactly to `int`; `0.5`, `'0'` or a value outside the pixel type's
  range refused) and a float plane's limits real numbers (converted to `float`). A tail's mean
  and standard deviation are real numbers float64 holds (`None`, text or `2**1100` refused with
  `ValueError`, never `TypeError` or `OverflowError`).
- `counts` is a one-dimensional int64 array of `bin_count` non-negative values;
  `total_pixel_count` and `valid_pixel_count` are whole numbers from 0 to 2**63 − 1, with
  `valid ≤ total`; the bins and the two tails hold exactly the valid pixels (an exact
  integer sum, never one that wraps).
- Without valid pixels, the four limits are blank and the tails empty. With valid pixels,
  the four limits are finite and ordered `pixel_min ≤ binning_min ≤ binning_max ≤
  pixel_max`, and a binning limit differs from its extremum exactly when a tail lies
  beyond it. Each of the four is given: a missing `pixel_min` or `pixel_max` is refused,
  never taken from `binning_min` or `binning_max`, even where a min-max histogram would
  have them equal (#47). In the statistics file the message names the blank column.
- An empty tail has count, mean and standard deviation 0. A populated tail has a finite
  mean within its range (between its extremum and its binning limit) and a finite standard
  deviation of 0 or more and at most half that range (relative slack 1e-9 plus one float64
  step). Both are always finite for finite pixels (schema version 5, below).
- Pooling adds the counts as integers, so a group's pixel count is exact; a group of more
  than 2**63 − 1 finite pixels is refused.

#### 1.2.3 Group statistics

Groups pool their planes' (representative value, count) pairs; per-plane statistics are
never averaged. Pixels outside a robust range (§1.4) add one pair per non-empty tail: the
tail's mean and its count.

| Statistic | Definition | Accuracy |
|---|---|---|
| min, max | Smallest `pixel_min`, largest `pixel_max` | Exact |
| mean, std | Count-weighted mean and population std (÷N) of representatives; tails count with their centred moments (count, mean, std, §1.4). The weighted sums are correctly rounded sums of the products (`math.fsum`), so they never depend on the CPU thread count or BLAS library (#67). When the squares overflow float64 although every value is finite (`[-1e200, 1e200]`), the std is computed with the values divided by a power of two, exactly, so a finite spread is never reported as infinite (#33) | Exact for exact histograms; otherwise very close (errors cancel) |
| percentile q | Smallest representative with cumulative count ≥ `max(1, ceil(q · N / 100))`, computed in exact integer arithmetic with `q` the declared decimal (the shortest decimal of the float, so `7.0` is 7 and `99.9` is 999/10; ChatGPT bt B2). This is numpy `inverted_cdf` except where NumPy's float64 product `q/100 · N` rounds past a whole number: `q = 7`, `N = 100` (NumPy rank 8, here 7) or `q = 99.9`, `N = 1000` (NumPy 1000, here 999). `q` is promoted to float64 first (`np.float32(99.9)` is 99.9000015258789). A one-rank difference moves the value to the adjacent order statistic: the change is the difference between those two order statistics, unbounded in general (ChatGPT bz B2) | Within the group's largest per-plane bound |
| median | 50th percentile | As percentiles |
| MAD | Median of \|representative − median\| | Within twice the bound |

Planes without finite pixels are excluded and reported; a group with no finite pixels is
an error.

#### 1.2.4 Linear parameters

Every method is an offset and a scale; applying it computes `(pixels − offset) / scale`.

| Method | Offset | Scale |
|---|---|---|
| min-max | min | max − min |
| percentile range (default 1–99.8) | low percentile | high − low percentile |
| z-score | mean | std |
| robust z-score | median | MAD × 1.4826 |

A zero or non-finite scale is an error with a plain-language message.

`NormalizationParameters.apply(pixels, clip=None, dtype=float32)` returns float32 or float64
only and clips, when asked, to two finite limits with `low < high`; any other result type
(integer, bool, complex, object, float16) and reversed, equal, non-finite or malformed clip
limits are refused with `ValueError` naming the value (issue #39), before any pixel is
normalized.

`normalization_exact` (§8) is `true` for histogram-based parameters exactly when every
pooled histogram has `max_representative_error == 0`, so never when a histogram has tails
(§1.4).

### 1.4 Robust histogram range (Milestone 5)

Decisions N54–N60, for issue #12: one hot pixel in a float plane stretches the equal-width
bins of §1.2.2 over its value and squeezes every other pixel into a few bins, so percentile
parameters become coarse, or cannot be computed.

**Settings.** `HistogramSettings(histogram_range="minmax", robust_quantiles=(0.01, 99.99),
min_central_bins=100)`, a per-run setting of the brick that computes the statistics, stored
once per run with `to_dict()` (keys `library_version`, `histogram_range`,
`robust_quantiles`, `min_central_bins`) and read back with `from_dict()`. It is passed as
`settings=` to `compute_plane_histogram`, `compute_block_histogram`,
`histogram_with_range_check` and `estimate_histogram_memory`; None is the default.

- `histogram_range="minmax"` (default, N54): bins span the plane's exact minimum to maximum,
  as before. Histograms, tables and parameters do not change.
- `histogram_range="robust"` (N55) changes only channel planes whose min-max histogram would
  not be exact: float planes that are not constant, and integer planes with more values than
  bins (`W > n`). Exact histograms (8- and 16-bit planes with the default one bin per value,
  integer planes with `W ≤ n`) and constant planes never change.

**Robust limits.** `lo` and `hi` are the inverse-CDF quantiles of the plane's finite pixels
at `robust_quantiles = (q_low, q_high)` in percent: the value of rank
`max(1, ceil(q · N / 100))` among the `N` sorted finite pixels, in exact integer arithmetic
(the percentile rule of §1.2.3: NumPy's `method="inverted_cdf"` except where its float64
product rounds past a whole number), so both are pixel values. The bins
span `[lo, hi]` with the rules of §1.2.2. Pixels `x < lo` form the **underflow** and pixels
`x > hi` the **overflow**; each tail keeps its **centred moments** (`HistogramTail`, schema
version 5; owner decision of 11 November 2026, N65): its count, its mean and its population
standard deviation about its mean. Every pixel is taken at its exact value (a float as its
significand times a power of two, an integer as itself), the sum and the sum of squares are
accumulated as exact rationals over all blocks, and the mean and the standard deviation are
each rounded once to the nearest float64 (`tail_moments.py`). So nothing cancels (the raw
float64 sums of squares of version 4 lost the spread of large values with a small spread),
nothing overflows (the mean lies in the tail's range, the standard deviation is at most half
of it, for every finite pixel; the raw squares overflowed beyond about `1.3e154`), and a plane
gives the same bits whole or in blocks of any size or order. No scale column is needed. `Histogram_BinningMin/Max_<ID>` hold `lo` and
`hi`; `Intensity_Min/MaxIntensity_<ID>` stay the exact extrema. A limit equals its extremum
exactly when its tail is empty. With the default quantiles, a plane of at most 10,000 finite
pixels keeps its extrema as limits; a 512 × 512 plane has 26 pixels in each tail.

**Statistics with tails** (§1.2.3):

- `Histogram_ValidPixelCount_<ID>` = the bins' counts + underflow count + overflow count.
- Percentiles, median and MAD: each non-empty tail stands as one value, its mean, with its
  count.
- Mean: each tail adds `count · mean`, summed with the bins' products in one correctly
  rounded sum. When those products overflow although every value is finite (tails near the
  float64 limits), the sum is redone with the values divided by a power of two, exactly.
- Standard deviation: each tail adds `count · std²` (its own spread) and
  `count · (mean − pooled mean)²`, centred terms that never cancel; overflow is handled by the
  same power-of-two scaling as the bins (#33). Pooling is exact given the stored moments, up
  to one rounding of each product.
- Min-max parameters use the exact extrema (`pixel_min`, `pixel_max`).
- `max_representative_error` is the larger of the bins' bound and, for each non-empty tail,
  the larger distance from the tail's mean to its two ends (`max(mean − pixel_min,
  lo − mean)` for the underflow, `max(mean − hi, pixel_max − mean)` for the overflow). This
  distance is computed exactly and rounded up to a float64 at every magnitude, for integer
  planes since #129 (below `2**51` the float64 subtraction could be half a step low) and for
  float planes since L38 (the subtraction rounded low on most tails); a distance past the
  float64 range is `inf`, never a false finite bound. It is
  positive whenever a tail is not empty, so `normalization_exact` is false and `fit` gives
  `approximate_parameters`.
- Without tails, every statistic is computed as before, bit for bit (a version-3 table and
  its version-4 equivalent give the same parameters).

**Quantiles and passes (N58).** The quantiles are exact order statistics, found by radix
selection over the pixels' ordered bit patterns, 16 bits per pass; whole planes and planes
read in blocks use the same code and get identical limits. 8- and 16-bit planes need no
extra pass (their per-value counts give every quantile). Reads of the plane:

| Pixel type | min-max | min-max with range check | robust (with or without check) |
|---|---|---|---|
| 8 and 16 bits | 1 | 1 | 1 |
| float32, 32-bit integers | 2 | 2 | 3 |
| float64, 64-bit integers | 2 | 4 | 5 |

`estimate_histogram_memory(..., settings=, range_check=)` includes the arrays of the
quantile search.

**Range check (N57, N59, N60).** `histogram_with_range_check(blocks, dtype, bin_count=None,
*, settings=None)` returns the histogram of `compute_block_histogram` and a `RangeCheck`,
or None for an exact or constant histogram and a plane without finite pixels; it shares the
histogram's passes (table above). A `RangeCheck` holds:

| Field | Meaning |
|---|---|
| `histogram_range` | The range the histogram used |
| `central_percentiles` | `(1.0, 99.8)`: the central range |
| `central_bins` | Bins the central range covers in the histogram: bin of the 99.8th percentile − bin of the 1st percentile + 1, the percentiles exact inverse-CDF values and the bins those the pixels fall in |
| `robust_quantiles`, `robust_limits` | The robust quantiles and the plane's values at them |
| `outside_robust_count` | Pixels below or above the robust limits, by value: `-0.0` and `+0.0` are equal, as in the histogram's tails (#129), although the quantiles' radix keys order `-0.0` first |
| `robust_central_bins` | `central_bins` with bins over the robust limits; a percentile below or above them counts in bin 0 or bin `n − 1`, also for an integer range of `W ≤ n` values (as a float value is clipped to the last bin) |
| `min_central_bins` | The setting; `narrow` is `central_bins < min_central_bins` |

`range_check_issues(checks)` takes `(plane_id, channel, check)` triples and returns one
`narrow_histogram_range` warning (§9.2) per channel with a narrow plane, listing the planes
in `items`, with `channel` set and the fewest central bins, the pixels outside the robust
limits and the robust central bins in the message. Only the preprocessing brick reports it,
in its step 3. A channel must be a canonical channel ID (an index is refused, nothing is parsed),
and the narrow planes of one channel must share one set of settings (range, central
percentiles, robust quantiles, `min_central_bins`); otherwise `IncompatibleRangeChecksError`
(a `ValueError`) names the planes of each setting (issue #59). `fit` adds no warning and its zero-spread error is unchanged (N57).

Parameters fitted from pixels (§4.5) use min-max histograms; the setting applies to
`plane_histograms.csv`.

The names that change in Milestone 5:

| Module | Milestone 5 |
|---|---|
| `histogram.py` | `PlaneHistogram` gains `pixel_min` and `pixel_max` as stored fields (defaulting to `binning_min`, `binning_max` up to `v0.3.3`; from #47 they must be given whenever the plane has valid pixels), `underflow` and `overflow` (`HistogramTail(count, sum, sum_of_squares)`, empty by default) and `has_tails`; `is_exact` and `max_representative_error` include the tails. `compute_plane_histogram`, `compute_block_histogram` and `estimate_histogram_memory` take `settings`; new `histogram_with_range_check`. |
| `ranges.py` (new) | `HistogramSettings`, `RangeCheck`, `range_check_issues`. |
| `csv_io.py` | `SCHEMA_VERSION = "4"`; `CHANNEL_FEATURES` gains the six tail features (§6.2). |
| `pooling.py` | `PooledHistogram.values`/`counts` include one pair per tail; `bin_values`, `bin_counts` and `tails` give the bins alone and the tails' sums; `WeightedHistogram` the same, weighted. |

### 1.5 Channels by canonical channel ID (Stage 3, ADR 0003)

The owner's decisions of 10 November 2026 (MorphoBricks-Spec ADR 0003, HV1-HV4; plan N61-N64)
replace the C index as the channel token: a channel is named by its **canonical channel ID**
from the confirmed experiment description (experiment-v1 §3.1, §4.3), whose Token rule
`^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*$` it follows. Images of one experiment may have
different channels (N43 is replaced by per-row presence); a channel is pooled, summarized and
checked only over the planes that have it, never by its position in the image. A fitted group
in which only some planes have a channel is refused (`ChannelScopeIncompleteError`, the Spec's
`A_SCOPE_INCOMPLETE`, experiment-v1 §8, which it carries as its `code` attribute) unless the user selects those planes with
`NormalizationSettings(partial_channels="planes_with_channel")`, which is stored with the run's
settings (§8.3) and reported per fit (`channel_partially_present`, §9.2). An index given where
an ID is expected is refused (`ValueError`), never read as an ID.

**The whole channel-ID rule (issue #122).** `check_channel_id`, which every reader and every
function taking channel IDs calls, applies the Spec's rules for a channel ID (experiment-v1
§3.2, MorphoBricks-Spec `1167108` as vendored in `tests/spec_fixtures`), not the Token expression
alone: a Token whose case-folded form is one of the Label rule's missing-value words
(`channels.MISSING_VALUE_WORDS`: `NA`, `nan`, `none`, `null`; a column `..._NA` reads back as
missing; the Spec's `E_ID_TEXT`) or on the reserved list (`channels.RESERVED_IDS`: `whole`,
`cell`, `nucleus`, `cytoplasm`, `ring`, `expanded_nucleus`, `condition`, `biological_repeat`,
`repeat`, `technical_repeat`, `position_id`, `image_file`, `image_path`, `mask_file`,
`patch_file`, `patch_id`, `label_id`, `z`, `z0`, `z1`, `c`, `t`; `E_ID_RESERVED`) is refused
with a `ValueError` naming the list. Names next to the lists (`c1`, `t0`, `label`, `NA_488`)
and `R`, `G`, `B` stay valid. A test reads both lists from the vendored Spec text, so they are
the Spec's exactly. A table holding such an ID is refused by the reader (§6.2), as for any
channel ID that is not a Token.

| Module | Stage 3 (schema version 5) |
|---|---|
| `channels.py` (new) | `CHANNEL_ID_PATTERN`, `check_channel_id`, `check_channel_ids`. |
| `records.py` | `PlaneRecord(..., *, position_id, channels)`: `channels` (required, keyword-only) is the plane's IDs in source order (the unit's list), one per histogram; `has_channel(id)`, `channel_histogram(id)`. `ChannelMeasurementFailure(plane_id, channel, reason)`, `ChannelMeasurementError` (with `removed`, the earlier table the writer removed, §6.2) and `check_measurements` (HV3); `check_universe`. `different_channel_counts` is removed; `same_channels_per_image` refuses an image whose planes list different channels. |
| `csv_io.py` | `SCHEMA_VERSION = "5"`; `CHANNELS_COLUMN`; `write_plane_histograms(records, path, *, channel_ids, failures=())`; `read_plane_histogram_table(path)` gives `PlaneHistogramTable(channel_ids, records)`, `read_plane_histograms` its records; `table_header(ids, bin_count)`, `header_channels(header)`; `channel_column(feature, id)`, `bin_column(id, index)`, `channel_columns(id, bin_count)`. |
| `pooling.py` | `PooledHistogram(histograms, channel=None)`: `channel` is an ID; a record without it is refused, not skipped. |
| `settings.py` | `NormalizationSettings.partial_channels`: `"refuse"` (default) or `"planes_with_channel"` (§8.3). |
| `fitting.py`, `parameters.py` (new) | `fit(..., channels=None)`: for rows, the IDs to fit (default all the rows have; a channel only some rows have raises `ChannelScopeIncompleteError` unless `partial_channels="planes_with_channel"`); for pixels, the ID of each entry along `channel_axis` (required except for RGB, `R`, `G`, `B`). `Parameters` (moved to `parameters.py`, re-exported by `fitting`) holds `channels` as sorted IDs (required); `select(ids)`; `apply(pixels, channel_axis=, channels=)`; columns `Normalization_Offset_<ID>`, `Normalization_Scale_<ID>` and `normalization_parameters_version` = `2` (§8.1). |
| `summaries.py`, `checks.py`, `ranges.py`, `issues.py` | `ImageSummary.channels` (sorted IDs); `summary_columns(channel_ids)`; checks compare a channel among the images that have it; `range_check_issues` takes `(plane_id, channel_id, check)`; `Issue.channel` is an ID; new warning `channel_partially_present` (§9.2). |
| `rgb.py` | RGB rows and arrays have the channels `R`, `G`, `B` in this order (experiment-v1 §4.4b); `check_rgb_channels`. |

For planes whose channels are all present, histograms and fitted numbers are those of schema
version 4 for the same pixels, bit for bit; only names change (and the parameter columns gain
their version column, §8.1).

### 1.6 Schema version 6: a Parquet table (ADR 0008, v0.10.0)

[ADR 0008](https://github.com/CellMigrationLab/MorphoBricks-Spec/blob/main/docs/adr/0008-plane-histograms-v6.md) (accepted 19 November 2026) replaces `plane_histograms.csv` (schema version 5)
by `plane_histograms.parquet` (schema version 6). Only the storage changes: the bins stay exact,
and `PlaneHistogram` keeps its dense counts, so histograms, pooled statistics, summaries, checks
and fitted numbers are bit-identical to version 5 for the same pixels (`tools/dump_outputs.py`
gives the same dump but for the table's own digest line). `pyarrow>=18` becomes a required
dependency, imported only when a table is read or written (PQ8).

| Module | Schema version 6 |
|---|---|
| `table_format.py` (new) | `SCHEMA_VERSION = 6` (an int); `OUTPUT_FILENAME = "plane_histograms.parquet"`; `METADATA_COLUMNS`, `CHANNELS_COLUMN`, `CHANNEL_FEATURES` (13, ending with `Histogram_Bins`, `Histogram_Counts`), `column_types(ids)`, `table_header(ids)`, `header_channels(header)`, `channel_column`, `channel_columns(id)`; `WRITER_PROFILE` (PQ5); `PlaneHistogramsError` (a `ValueError` with `reason`) and `CsvFormatError`, the same class under its old name. |
| `parquet_io.py` (new) | `write_plane_histograms(records, path, *, channel_ids, failures=())` (unchanged signature); `read_plane_histogram_table(path)` and `read_plane_histograms(path)` (unchanged results); `content_sha256(path)` and `read_with_content_sha256(path)` (PQ6). |
| `table_rows.py`, `content_digest.py` (new) | The reader's checks and the rebuilt records (PQ4); the canonical serialisation and its SHA-256 (PQ6). Pure: they never import `pyarrow`. Their per-batch and per-chunk steps are public for reading in parts (§2.3). |
| `csv_io.py` | Kept only so `from morphobricks_normalization.csv_io import ...` keeps working in the calling bricks: it re-exports the names above. It has no reader or writer of its own and goes once the calling bricks have moved. `bin_column`, `BIN_COLUMN_PREFIX` and the bin-count argument of `table_header` and `channel_columns` are gone (there are no per-bin columns). |

---

## 2. Interface

### 2.1 Objects

| Object | Holds | Stored as |
|---|---|---|
| `NormalizationSettings` | Image type, method and its options, scope, pooling weight, per-time-point option, what to do with a channel only some planes of a group have (`partial_channels`) (§8.3) | An ADR 0011 settings file, once per run (§8.3) |
| Source statistics | Pooled plane histograms of a group (§1.2), or pixel arrays from which the library computes the same statistics | Not stored by the library |
| `RepeatGroups` | Mapping from `(condition, biological_repeat)` to the repeat group's label (§4.2), built by the calling brick from `experiment_design.csv` | Not stored by the library |
| `Parameters` | Offset and scale per channel of one group, with the canonical channel IDs they belong to (`channels`, N46 as amended by HV2) (§8) | Per-row columns (N21, N23) |
| `Issue` | Severity (`"warning"`, or `"info"` for a check that could not be made, §7.2), code, message, affected items, suggested action, and for the intensity checks the channel (`channel`, N52) | Reported by the calling brick |
| `ImageSummary` | Intensity summary of one image, all Z and T planes pooled per channel (§7.1) | Not stored by the library (N50) |
| `IntensityCheckSettings` | The limits of the intensity checks (§7.2) | Run configuration of the calling brick |

### 2.2 Functions

```python
issues = check_settings(settings, *, statistics_file: bool)
key = group_key(record, settings, repeat_groups=None)     # group of one plane_histograms row
parameters = fit(statistics, settings)                   # one group
refusal = scope_incomplete(records, settings, group=None, channels=None)  # None or the error
normalized = parameters.apply(pixels, channel_axis=0, channels=["DNA", "ACTIN"])
clipped = parameters.apply(pixels, channel_axis=0, channels=["DNA", "ACTIN"], clip=(0, 1))
raw = parameters.unapply(normalized, channel_axis=0, channels=["DNA", "ACTIN"])
patch_parameters = parameters.select(["DNA"])            # one channel of the image (§8.1)
columns = parameters.to_columns()                        # dict[str, str]
parameters = Parameters.from_columns(columns, settings)
settings = load_settings(path_or_mapping)                # §8.3; None: the defaults
settings = update_settings(settings, {"common": {"scope": "fov"}})
save_settings(settings, path)                            # whole, TOML (JSON by suffix)
run = NormalizationSettings(**request_parameters(settings))
request = resolve_normalization_request({"method": "zscore", "scope": "fov"})  # §8.4
summaries = image_summaries(records, percentile=(1.0, 99.8))  # §7.1
row = summaries[0].to_row()                              # dict of the §7.1 columns
issues = intensity_checks(summaries, settings=None)      # §7.2, IntensityCheckSettings
compared = compare_repeats(summaries)                    # §7.2, list of RepeatComparison
histogram, check = histogram_with_range_check(blocks, dtype, settings=HistogramSettings())
issues = range_check_issues([(plane_id, channel_id, check), ...])  # §1.4
```

| Function | Rule |
|---|---|
| `check_settings` | Checks the method against the image type (§5) and the scope against the available statistics (§4.5) using the settings alone, so a calling brick can refuse a choice before reading any image. Raises `MethodNotAllowedError` (a `ValueError`) with a message of §9.1. |
| `group_key` | The group of a row at the settings' scope (§4.1). `biological_repeat` needs `repeat_groups`; without it, repeats match by name (§4.2). |
| `fit` | One entry point for every method; dispatches on `settings.image_type` and `settings.method`. Statistics are pooled histograms per channel, or pixels; with `pooling="conditions"` the histograms carry their condition (§4.3). Channels are pooled by ID; a channel only some rows of the group have raises `ChannelScopeIncompleteError` unless `settings.partial_channels` is `"planes_with_channel"` (§1.5). Never reads files and never walks folders. |
| `scope_incomplete` | The check-only half of `fit` for rows (issue #96): returns the `ChannelScopeIncompleteError` (`A_SCOPE_INCOMPLETE`) that `fit(records, settings, group=group, channels=channels)` would raise for the rows' channel presence, not raised, or None when `fit` would not refuse it (every row has every channel to fit, `partial_channels="planes_with_channel"`, or RGB rows). It runs `fit`'s own code up to that refusal (settings check, row checks, requested channels, RGB exemption, `partial_channels`), so the message and `channels` mapping are `fit`'s, and it raises what `fit` raises before it (no rows, a repeated `plane_id`, a requested channel in no row, ...). Nothing is pooled, so a calling brick can decide scope completeness from `plane_histograms.parquet` before reading any image. |
| `apply` | Returns a new float32 array; the input is never modified. `channel_axis` gives the channel axis of `pixels` and `channels` the ID of each entry along it (each entry gets its own ID's parameters; for `rgb` it defaults to `R`, `G`, `B`); both may be left out for one channel. No clipping by default (N19): `clip=(low, high)` (two finite numbers, `low < high`, refused otherwise with `NormalizationParameters.apply`'s messages) limits the float32 result to `[float32(low), float32(high)]` after normalizing (issue #119, CellPatcher's rule), which equals clipping in float64 before the cast; NaN stays NaN. Non-finite pixels stay non-finite. Computed in float64 for fluorescence (§3.2) and with CSBDeep's float32 arithmetic for `rgb` (§3.3). |
| `unapply` | The inverse of `apply`'s arithmetic (issue #119): `values * scale + offset` per channel, computed in float64 and returned as a new float32 array, with `channel_axis` and `channels` as for `apply` (RGB parameters share one offset and scale). Equal bit for bit to CellPatcher's `PatchNormalization.unapply` (`export_values="raw"`); `unapply(apply(x))` equals `x` within the two float32 roundings. Clipped values are not restored. |
| `select` | The parameters of some of the image's channels by ID, e.g. of a single-channel patch; `channels` keeps their IDs (N46). For `rgb` only all of `R`, `G` and `B` can be selected (§5: the three channels stay together); a subset is refused. |
| `to_columns` / `from_columns` | The columns of §8.1 as text in the format of §8.2; `from_columns(to_columns(p)) == p` exactly. `from_columns` first refuses a row whose `normalization_parameters_version` is missing or not `2` (§8.1). `to_columns` writes the pairs of `channels` only; `from_columns` reads every channel whose pair is filled and skips channels whose pair is blank (N46). `from_columns` refuses a `normalization_scope` that is not one of §4.1's scopes, and one that differs from `settings.scope` (issue #37): parameters are read with the settings of the run that wrote them, method and scope alike, so FOV-scope parameters are never read as biological-repeat, plane or patch ones. A row whose `normalization_scope` is the old word `image` is read as `fov` with a `DeprecationWarning` (§4.1). |
| Validity | `Parameters` and `NormalizationParameters` refuse, when made, an offset that is not finite and a scale that is not finite and above 0, naming the channel or method; `Parameters.channels`, `select` and `apply` take canonical channel IDs only (text following the Token rule; an index, a boolean or other text is refused, never converted). Non-finite pixels stay non-finite in `apply`. |
| `default_settings`, `load_settings`, `update_settings`, `save_settings`, `request_parameters` | The five functions of `morphobricks_normalization.settings` (MorphoBricks-Spec ADR 0011, §8.3), the same names in every brick. Every value is checked by `NormalizationSettings` when settings are loaded, updated or saved; an unknown section or key is refused, naming it. `NormalizationSettings(**request_parameters(load_settings(save_settings(s.to_settings(), path)))) == s`. |
| `declared_settings` | `morphobricks_normalization.settings.declared_settings(package)`: the settings the brick `package` declares in its `defaults.toml`, by section and key, read once with the vendored settings module of this package. Every brick can call it in place of its own reader. The same mapping is returned at every call: never change it. |
| `to_dict` / `from_dict` | **Removed** in v0.10.0 (deprecated in v0.9.0): the flat dictionaries of v0.8.0 and earlier. What `to_dict` wrote stays readable by `load_settings` (§8.3). |
| `image_summaries`, `saturated_count`, `intensity_checks`, `compare_repeats` | §7. |

The library never prints. Errors are raised as exceptions with plain-language messages;
warnings are returned as `Issue` objects for the calling brick to report (§9).

### 2.3 The names other bricks import (issue #123)

`tests/test_brick_api_surface.py` lists every name the calling bricks import from this package,
at the module path they use (the package root or a submodule), generated from their imports and
recording each brick's commit. Each name must exist at that path (in the module's `__all__` when
the module has one, the root's names in the root's `__all__`), a name re-exported at the root must
be the same object as in its module, and the signatures of `regions.check_region`,
`contracts.refuse_resolver_version` (§3.5) and the three optical-density helpers of §3.6 are
pinned. Removing or moving a listed name, or changing a pinned signature, is a breaking change:
it needs the owner's approval, a plan §12 entry and a **Breaking** CHANGELOG entry. New names may
be added; the table is regenerated when a brick imports a new one.

**Public names for what was reached privately (roadmap GR1).** No brick may import a private
name of another (MorphoBricks roadmap GR1). Up to v0.12.0 morphobricks-preprocessing, which reads
`plane_histograms.parquet` in parts and pools histograms a few at a time, used six private names;
they have public, documented names now, in their module's `__all__` and the root's:

| Private name (v0.12.0) | Public name | Use |
|---|---|---|
| `content_digest._number_bytes`, `_string_bytes`, `_list_bytes`, with `_NUMBERS`, `_ELEMENTS` | `content_digest.column_chunk_bytes(chunk, kind)` | The PQ6 bytes of one chunk of a column of type `kind` (`table_rows.type_name`); consecutive chunks join into the column's bytes, so a digest can be computed part by part. |
| `pooling._merge` | `pooling.merge_counts(values, counts)` (home `count_merge`) | `PooledHistogram`'s merge of (value, count) pairs: sorted distinct values and exact `int64` count sums. |
| `table_rows._TableState` | `table_rows.TableCheckState` | What the rows checked so far fix; one per table, passed to every batch in order. |
| `table_rows._batch_records` | `table_rows.check_batch_records(batch, ids, path, start, state)` | `check_table`'s row checks and rebuilt records for one record batch, after `check_table` has checked the header. |

Each gives what the private route gave, byte for byte (`tests/test_cross_brick_helpers.py`);
the signatures of the three functions are pinned. The private names stay as aliases until the
calling brick has moved, so a release pinned to v0.12.0 keeps working; their removal will be a
**Breaking** change.

**Shared names at the package root.** Four names the other bricks import from the submodules that
define them are also in the root's `__all__`: the same objects, with their rules unchanged. The
submodule routes stay.

| Name | Defined in | What it is |
|---|---|---|
| `CHANNEL_ID_PATTERN` | `channels` | The compiled Token rule of a channel ID (experiment-v1 §3.2). Match it whole, with `fullmatch`. It is the spelling only: `check_channel_id` also refuses the missing-value words and the reserved list. |
| `DEFAULT_PERCENTILE` | `ranges` (also `settings`) | The default `(low, high)` percentiles, `(1.0, 99.8)` (§8.3). |
| `RGB_CHANNELS` | `rgb` | The channel IDs of an RGB imaging unit in source order, `("R", "G", "B")` (experiment-v1 §4.4b). |
| `canonical_scope(scope, where, *, stacklevel=3)` | `scope_words` | The scope word `scope` is read as: `"fov"` for the old `"image"`, with a `DeprecationWarning` that starts with `where`; any other value unchanged, not checked (§4.1). |

`tests/test_cross_brick_names.py` holds each root name and its submodule's to one object.

---

## 3. Methods

### 3.1 Identifiers

The method identifier is a setting (`settings.method`); the written name is what
`normalization_method` holds (§8.1). The fluorescence names are those written today.

| Image type | `method` | Written name |
|---|---|---|
| `fluorescence` | `minmax`, `percentile` (default), `zscore`, `robust_zscore` | `min-max`, `percentile <low>-<high>` (e.g. `percentile 1-99.8`), `z-score`, `robust z-score` |
| `rgb` | `percentile` (the only one) | `rgb percentile <low>-<high>` (e.g. `rgb percentile 1-99.8`) |

Each percentile value in a name is the shortest decimal that reads back as exactly the same
float, never in exponent form (`percentile_name`, used by `percentile_range` and
`NormalizationSettings.method_name`): `1`, `99.8`, `1.000001`, `0.00001`; `-0.0` is written `0`.
The name therefore identifies the percentiles exactly, and `from_columns` refuses a row whose
percentiles differ from the settings' however little (issue #35). Values with at most six
significant digits and at least `0.0001` are written as `:g` wrote them before.

### 3.2 Fluorescence

Each channel `c` gets its own offset and scale from the pooled statistics of that channel in
the group, with the definitions of §1.2:

| `method` | offset | scale | Settings |
|---|---|---|---|
| `minmax` | exact minimum | maximum − minimum | — |
| `percentile` | `P(low)` | `P(high) − P(low)` | `percentile = [low, high]`, `0 ≤ low < high ≤ 100`, default `[1.0, 99.8]` |
| `zscore` | mean | population standard deviation | — |
| `robust_zscore` | median | MAD × `consistency` | `consistency`, default `NORMAL_CONSISTENCY` = 1.482602218505602 |

`apply`: `y_c = (x_c − offset_c) / scale_c`, computed in float64, returned as float32. A zero
or non-finite scale is an error (§1.2.4).

### 3.3 RGB — StarDist percentile normalization

The normalization StarDist applies to its inputs (`csbdeep.utils.normalize` with
`axis=(0, 1, 2)`, "normalize channels jointly"):

```
offset = P(low)   over the R, G and B pixels of the group together
scale  = P(high) − P(low) + 1e-20
y_c    = (x_c − offset) / scale          for c = R, G, B
```

- `percentile = [low, high]`, default `[1.0, 99.8]` (StarDist's examples), same rule as §3.2.
- One pooled histogram of the R, G and B planes of the group (§4): the three channel groups
  of `plane_histograms.parquet` pooled together, or the group's pixels of all three channels.
- Every channel gets the same offset and scale, so colour ratios are kept. Output float32,
  no clipping (as `normalize(..., clip=False)`).
- **`apply` (N48):** CSBDeep's float32 arithmetic, `mi = float32(offset)`,
  `ma = float32(offset + scale − 1e-20)` and `y = (float32(x) − mi) / (ma − mi + float32(1e-20))`
  in float32, so the result is bit-identical to `normalize`.
- **Percentile definition (N40):** NumPy's default linear interpolation, as StarDist, `P(q) = v[k] + (h − k)·(v[k+1] − v[k])` with
  `h = (N − 1)·q/100`, `k = floor(h)` and `v` the sorted pooled values, computed from the
  cumulative counts; exact for histograms with one bin per value, within the histogram bound
  otherwise. Because of the `1e-20` term, a group without spread gives zeros instead of an
  error, and such patches are not discarded.
- **Weighted pooling (N49):** with `pooling="conditions"` (§4.3) the same rule uses the
  cumulative weights as positions. The weights of §4.3 are scaled so that each pixel of the
  condition with the most pixels weighs 1 (every condition then weighs as much as that one);
  the total weight `W` replaces `N`, and `v[i]` is the smallest value whose cumulative weight
  exceeds `i`. With every weight 1 (one condition, or equal pixel counts) it is the rule
  above exactly.

---

### 3.4 Image-to-scalar presets (`stain.py`, issue #94, plan N67, N68, N69)

A method family of its own, separate from §3.3 (which is unchanged): `to_scalar(pixels, *,
axes, preset, white=None, stain_vectors=None, polarizer=None)` returns `ScalarResult(image,
exclusion, provenance)`, one float32 `(Y, X)` map of one declared imaging unit, for consumers
that need one channel (FiberFeatures first). normalization owns the conversion; consumers call
it and never reimplement it. `rgb_to_scalar(pixels, *, axes, preset)` (N67) is `to_scalar`
without the optional arguments. No file reading, tiling, segmentation or WSI handling is done
here. Modules: `stain.py` (API), `stain_presets.py` (registry, hints, default vectors; re-exported
by `stain.py`), `optical_density.py` (OD maths, NumPy), `scalar_inputs.py` (input checks). Three of their
functions are stable API for other bricks (§3.6).

**Image names.** Every preset names the image it makes, CellProfiler style (`StainPreset.image_name`,
recorded in the provenance as `image_name`), as CellProfiler's `UnmixColors` names its outputs:
`he_eosin` → `Eosin`, `he_hematoxylin` → `Hematoxylin`, `luminance_inverted` → `InvertedLuminance`,
`lab_a` → `LabA`, `fluorescence` → `Fluorescence`, `shg` → `SHG`, `psr_brightfield` → `SiriusRed`,
`psr_polarized` → `SiriusRedPolarized`, `trichrome_blue` → `MethylBlue`, `trichrome_green` →
`TrichromeGreen`, `he_custom` → `EosinCustom`, `trichrome_custom` → `TrichromeCustom`. Names are
unique tokens; consumers use them as the derived image's channel name in feature columns
(`Eosin__Cells__ridge_support_mean`). A name says which image was measured, not what it means
biologically (`Eosin` is eosin-derived texture, not collagen).

**Catalogue** (every preset version 1, `polarity = "bright"`, `fixed_range = None`):

| `preset` | modality | method | `image` | `exclusion` | needs | scaling | mask | measures |
|---|---|---|---|---|---|---|---|---|
| `he_eosin` | brightfield | `fixed_deconvolution` | `separate_stains(rgb, hed_from_rgb)[..., 1]` | component 0 (haematoxylin) | — | fixed | `exclude_nuclei_rbc_empty` | eosin fibrillar texture, not collagen-specific |
| `he_hematoxylin` | brightfield | `fixed_deconvolution` | the same call, component 0 | `None` | — | fixed | `none` | haematoxylin, mainly nuclei |
| `luminance_inverted` | brightfield | `luminance` | `1 - rgb2gray(rgb)` (baseline) | `None` | — (white optional) | fixed | `exclude_nuclei_rbc_empty` | inverted brightness, nuclei-dominated |
| `lab_a` | brightfield | `cielab` | `rgb2lab(rgb)[..., 1]` (a*, signed; comparator) | `None` | — (white optional) | fixed | `exclude_nuclei_rbc_empty` | a* redness, low contrast |
| `fluorescence` | fluorescence | `passthrough` | the `"YX"` plane as float32 | `None` | — | per_image | `optional` | the labelled structure |
| `shg` | shg | `passthrough` | the `"YX"` plane as float32 | `None` | — | fixed | `none` | fibrillar collagen (mainly type I) |
| `psr_brightfield` | brightfield | `custom_od` | concentration of `"psr"` | concentration of `"counterstain"` | white, stain_vectors | fixed | `exclude_counterstain` | collagen |
| `psr_polarized` | polarized | `luminance` | `rgb2gray(rgb)`, **not inverted** | `None` | polarizer (white optional) | fixed | `background` | birefringent packed collagen |
| `trichrome_blue` | brightfield | `fixed_deconvolution` | `separate_stains(rgb, bpx_from_rgb)[..., 0]` (Methyl Blue) | `None` | — | fixed | `exclude_nuclei` | collagen (methyl blue) |
| `trichrome_green` | brightfield | `cielab` | `-rgb2lab(rgb)[..., 1]` (minus a*, signed) | `None` | — (white optional) | fixed | `exclude_nuclei` | collagen (green) |
| `he_custom` | brightfield | `custom_od` | concentration of `"eosin"` | concentration of `"hematoxylin"` | white (stain_vectors optional: defaults) | fixed | `exclude_nuclei_rbc_empty` | eosin fibrillar texture, not collagen-specific |
| `trichrome_custom` | brightfield | `custom_od` | concentration of `"collagen"` | concentration of `"ponceau_fuchsin"` | white (stain_vectors optional: defaults) | fixed | `exclude_nuclei` | collagen |

`stain` is `"he"`, `"picrosirius_red"`, `"trichrome_blue"`, `"trichrome_green"` (the values
proposed in MorphoBricks-Spec #36) or `None` (colour projections, passthrough,
`trichrome_custom`). `PRESETS_BY_MODALITY` lists the ids by modality. `trichrome_blue` uses
scikit-image's Methyl Blue/Ponceau Fuchsin matrix, not a universal Masson profile; for a
slide-specific profile use `trichrome_custom`.

**Hints** (`preset.hints`, read-only, recorded in the provenance): `polarity` (`"bright"`: the
structure of interest has higher values than its surroundings; a signal direction, not a stain
amount),
`scaling` (`"per_image"` or `"fixed"`), `mask` (`exclude_nuclei_rbc_empty`, `exclude_nuclei`,
`exclude_counterstain`, `background`, `none`, `optional`) and `measures` (short text). They
are recommendations for consumers (FiberFeatures #214), **never applied here**.

**Arguments.** A preset's `needs` lists the optional arguments it requires (each one missing is
refused) and its `accepts` those it uses when given; every other argument (`white` for
`he_eosin` or the passthrough presets, `polarizer` for `lab_a`, `stain_vectors` for
`trichrome_blue`) is refused, never ignored. `polarizer` is `"circular"` or `"linear"`; the provenance hints of
`psr_polarized` record `orientation_valid = (polarizer == "circular")`: a linear polarizer
darkens fibres at some angles to its axis, so consumers must refuse orientation features then.
`psr_polarized` is scikit-image's `rgb2gray`, a weighted sum `0.2125 R + 0.7154 G + 0.0721 B`
dominated by green: birefringent fibres of different colours (red-orange thick, green-yellow thin
fibres) that look equally bright can get different values, which can bias detection towards some
fibre colours even with a circular polarizer.
Hue is not used (later, as a separate feature).

**Checking a request without pixels** (issue #97). `check_options(preset, *, white=None,
stain_vectors=None, polarizer=None) -> None` makes, without any pixel, every check `to_scalar`
makes of the preset and of these arguments, so a consumer (FiberFeatures, MorphoFeature) refuses
an unusable conversion request when planning, before it reads an image:

- an unknown preset, refused with the known ones listed;
- the presence rules above: each argument in `needs` given, every argument in neither `needs`
  nor `accepts` refused (never ignored), `polarizer` a `str` (anything else, an array, bytes or
  a list included, is refused with a `ValueError` naming its type, never compared) and one of
  `POLARIZERS`;
- `white`: three finite values in `[1, 255]` (`custom_od` below); a masked array (even with an
  all-false mask), and a masked value (`np.ma.masked` or a masked array) anywhere inside nested
  lists, tuples or object arrays, are refused with a `TypeError` before `np.asarray` would drop
  the mask;
- `stain_vectors` (`custom_od`; the preset's default vectors when not given): the names, three
  finite numbers per vector, no negative component (#129), a norm of at least 1e-6, masked
  values refused as for `white`, two
  vectors closer than 5 degrees in either direction refused as collinear, a condition number
  above 50 refused (`custom_od` below).

It raises the exceptions `to_scalar` raises for these inputs, with the same messages, and
returns `None` when the request is usable. The types and messages are those of v0.6.0 except
where a later version changed what is accepted:

- the two safety fixes of PR #98 (a polarizer that is not a `str`; masked content nested in
  object arrays or sequences), which v0.6.0 accepted or refused later with another message;
- since v0.11.0 (#129), a stain vector with a negative component is refused, with its own
  message. v0.6.0 accepted one, so a fully negated vector flipped the sign of the map; the
  v0.6.0 parity case "collinear opposite sign" (a vector and its negation) is now refused as a
  negative vector, not as collinear (`REFUSED_SINCE_129` in
  `tests/test_stain_check_options.py`). This concerns the *declared or estimated stain vectors*
  only: a pixel brighter than the white has a negative optical density, which is kept (never
  clamped) and counted in `above_white_fraction`, and negative concentrations are kept too
  (`negative_fraction`);
- since v0.11.0 (#129), a white below `FLOOR` (1) is refused with its own message (v0.6.0
  accepted one above 0, and a subnormal white gave a non-finite map); the message of v0.6.0's
  `(0, 255]` refusal is kept;
- since v0.11.0 (#129), the norm of a stain vector is taken after an exact power-of-two
  division, so a vector with very large finite components (1e300, 1e308) is accepted with the
  unit vector of the same direction. Before, the squared norm overflowed and the request failed
  with NumPy's `LinAlgError` ("SVD did not converge"; v0.10.0, 1e300 and 1e308). A vector that
  was accepted keeps its unit vector bit for bit (20,000 random positive vectors of scales
  1e-5 to 1e149, v0.10.0 against v0.11.0).

`to_scalar` runs the same code first, so there is one
implementation: an argument error is reported before any pixel or `axes` check, and only the
pixels and `axes` are checked after it. `check_options` needs NumPy only, whatever the preset.

**RGB inputs (refused, never repaired).** `axes` is exactly `"YXC"` or `"CYX"`, with no default;
the array is 3-D with exactly three samples (R, G, B) on the colour axis (an alpha channel, or
any other count, is refused with a message, never dropped); the dtype is `uint8` (8-bit sRGB
only; 16-bit and ICC handling are later); an unknown preset is refused with the known ones
listed. For every preset, RGB or plane, a masked array (`np.ma.MaskedArray`, whose mask would be
dropped) and an image with no pixels (Y or X of 0) are refused. The source array is never modified and the result is deterministic; `YXC` and `CYX` of
the same image give bitwise identical outputs. `image` and `exclusion` are float32 `(Y, X)` and
finite.

**Passthrough inputs.** `axes` is exactly `"YX"`; the array is 2-D of a real numeric dtype
(integer or float; bool and complex refused); NaN and infinity are refused, and so are values
that overflow float32 (above about 3.4e38). The result is a new float32 array (never a view of
the input) with the same values up to the float32 cast, which rounds integers above 2**24 and
float64 values; the provenance reports `float32_exact`.

**scikit-image behaviour accepted (`fixed_deconvolution`).** `separate_stains` floors every pixel
value at 1e-6, treats 255 as white, divides by `-log(1e-6)` and sets negative component values
to 0. The `zero_fraction` of the provenance is the fraction of pixels whose target component
is exactly 0 after the call (a pixel clipped from a negative value and one that was 0 cannot be
told apart); it is `None` for every other method.

**`custom_od`** (NumPy, no scikit-image; `optical_density.py`):

- `white`: the declared background R, G, B of the 8-bit image, three finite values in
  `[1, 255]` (`white_from_region` measures it). It is never assumed to be 255: a background
  of 170 against 255 would be read as stain. A white below `FLOOR` (1) is refused (#129): pixels
  are floored at 1, so no pixel could be that dark, and a subnormal white would make the OD
  infinite.
- Optical density per channel: `OD = -log10(max(I, 1) / white)`. A value of 0 has no finite
  OD and is floored at 1; `floored_fraction` is the fraction of pixels with a floored channel.
  `above_white_fraction` is the fraction of pixels brighter than `white` in at least one
  channel (negative OD there).
- `stain_vectors`: mapping stain name -> three R, G, B OD components, any positive scale; exactly
  the preset's target and exclusion names, plus optionally `"residual"`. Missing or other names
  are refused. Each vector is normalised to unit length (non-finite values, a wrong length, a
  negative component or a norm below 1e-6 are refused). A negative component is refused because
  absorbance is never negative and a negated vector would flip the sign of the map (#129). The
  norm is taken after dividing the vector by a power of two near its largest component, which is
  exact, so a vector of any positive scale (1e300 included) gives the same unit vector, bit for
  bit, as the vector at scale 1 would by its own division. Without `"residual"` the third row is the normalised cross
  product of the first two (as scikit-image completes `rgb_from_bpx`; `rgb_from_hed` has an explicit
  DAB third row instead).
- Rows of `M`: target, exclusion, residual. Two vectors closer than 5 degrees (either
  direction) are refused as collinear; for two vectors completed by the cross product
  `cond(M) = cot(angle / 2)`, so 5 degrees gives 22.9. A 2-norm condition number above 50 is
  refused as ill-conditioned (three nearly coplanar vectors): concentration errors are at most
  `cond(M)` times the relative OD error, about 1 % per grey level at mid range.
- Concentrations `C = OD @ inv(M)`; `image` is the target, `exclusion` the exclusion stain.
  **Negative concentrations are kept, not clipped**; `negative_fraction` is the fraction of
  pixels with a negative target.
- `stain_vectors_from_regions(pixels, *, axes, white, regions)`: for each region (`!= 0`,
  checked by `check_region`, §3.5), the mean OD over the region normalised to unit length (the
  TWOMBLI approach: the user labels the matrix stain and the nuclear stain; the background gives
  `white`). A region `check_region` refuses (`MASK_REGION_INVALID`), a region holding a pixel
  with a channel at 0, a mean OD norm below 0.01 (background-like), or a mean OD with a negative
  component (the region is brighter than the declared white in that channel; the vector would be
  refused as a stain vector, #129), is refused. Empty regions
  are refused together, naming every one in mapping order: "The regions {names} are empty
  (empty_region): no stain vector can be estimated from them, so nothing is converted. Label at
  least one pixel of each stain." (`{names}` a Python list, for example `['psr']`). It returns a
  read-only mapping stain name -> three floats, as before.
- `white_from_region(pixels, *, axes, region)`: the per-channel median over a background region
  (`!= 0`, checked by `check_region`, §3.5). A region `check_region` refuses, or a median of 0 or
  255 (dark or saturated, so the true white is unknown), is refused; an empty region is refused
  with "The background region is empty (empty_region): no white can be estimated from it, so
  nothing is converted. Choose a region with at least one pixel, or declare the white
  explicitly." It returns three floats, as before. The two helpers refuse an undefined estimate
  rather than return it because `to_scalar` reads an absent `white` as "not given" for the
  `luminance` preset: an absent value passed on would change the conversion silently.

**Default stain vectors** (N69, owner decision of 13 November 2026). Where published values
exist, a `custom_od` preset carries them as read-only data (`default_stain_vectors`,
`default_stain_vectors_citation`); they are used when `stain_vectors` is not given, and a
given `stain_vectors` (for example from `stain_vectors_from_regions`) overrides them. They are
checked like user vectors (unit length, cross-product residual, angle and condition limits).
The numbers are copied into the code (no scikit-image needed) and tested equal to scikit-image's
rows when it is installed. `white` stays required: it is never assumed to be 255.

| `preset` | target | exclusion | R, G, B OD (before normalisation) | source |
|---|---|---|---|---|
| `he_custom` | `eosin` | `hematoxylin` | eosin (0.07, 0.99, 0.11); haematoxylin (0.65, 0.70, 0.29) | Ruifrok & Johnston, *Anal Quant Cytol Histol* 23:291-299 (2001); `skimage.color.rgb_from_hed` rows 1 and 0 |
| `trichrome_custom` | `collagen` (Methyl Blue) | `ponceau_fuchsin` | methyl blue (0.7995107, 0.5913521, 0.10528667); ponceau fuchsin (0.09997159, 0.73738605, 0.6680326) | Masson Trichrome vectors of Landini's Colour Deconvolution (Fiji), Ruifrok & Johnston method; `skimage.color.rgb_from_bpx` rows 0 and 1 |
| `psr_brightfield` | `psr` | `counterstain` | none: no reliable published picrosirius red vectors; `stain_vectors` is required | — |

The residual is the normalised cross product of the two (scikit-image's `rgb_from_bpx` is
completed the same way). **`he_custom` is a two-stain model, deliberately not the three-stain HED
conversion**: it shares Ruifrok & Johnston's haematoxylin and eosin vectors, but its third row is
the cross product, not DAB (0.27, 0.57, 0.78); its optical density is log10 against the declared
white, not scikit-image's natural log divided by `log(1e-6)` with white 255; and negative
concentrations are kept, not clipped. Its eosin map therefore differs from `he_eosin`'s in scale
and in value (tested on a reference pixel: 0.294 against scikit-image's 0.046). Use `he_eosin` for
the published HED conversion, `he_custom` for a declared white or measured vectors. The literal
published values are tested independently of scikit-image, as well as against it.
`trichrome_custom`'s exclusion is Ponceau Fuchsin (cytoplasm, muscle, the red counterstain), not
nuclei: the published Masson matrix has no nuclear stain (iron haematoxylin is near black and
absorbs in all channels). The mask hint stays `exclude_nuclei`: a nuclear mask is built in
preprocessing, not taken from this exclusion map. User vectors for `trichrome_custom` name
`collagen` and `ponceau_fuchsin`. Green trichrome stays user-measured (no default).

**Declared white for the colour projections** (N69). `luminance_inverted`, `lab_a`,
`psr_polarized` and `trichrome_green` accept an optional `white` (three finite values in
`(0, 255]`, checked as for `custom_od`). When given, the RGB is rescaled per channel before the
scikit-image call to `clip(rint(I * 255 / white), 0, 255)` as `uint8`, computed in float64 in
that order; `rint` rounds half to even, and a value above 255 after rounding (brighter than the
white by more than half a grey level) is set to 255. Re-quantising to `uint8` keeps scikit-image's
colour conversions on the 8-bit input they are defined for and adds at most half a grey level of
rounding per channel (plus the reported clipping); scikit-image would also accept float RGB, which
would avoid this rounding, but the method is fixed as stated here. `white_clipped_fraction` is the fraction of
pixels with at least one such clipped channel; `above_white_fraction` (as for `custom_od`) the
fraction with a channel strictly above the white, which includes pixels within half a grey level
of it that round to 255 without clipping. `white = (255, 255, 255)` is the identity, so the
outputs are bitwise those without `white`; without `white` nothing changes. The
`fixed_deconvolution` presets (`he_eosin`, `he_hematoxylin`, `trichrome_blue`) do not accept
`white` (scikit-image's `separate_stains` fixes white at 255): use `he_custom` or
`trichrome_custom` with a declared white instead.

**Provenance** (read-only mapping): `preset`, `preset_version`, `stain`, `modality`, `method`,
`matrix`, `target_component`, `exclusion_component`, `polarity`, `hints` (read-only),
`input_dtype`, `axes`, `colour_space` (`"srgb"`, `None` for passthrough), `skimage_version`
(`None` when scikit-image is not called), `zero_fraction`; plus, for `custom_od`: `white`,
`stain_vectors_source` (`"preset_default"` or `"user"`), `stain_vectors_citation` (the
default's citation, `None` for user vectors), `stain_names`, `stain_matrix` (unit rows), `condition_number`, `residual_completed`,
`od_definition`, `floored_fraction`, `negative_fraction`, `above_white_fraction`; for
`luminance` and `cielab`: `white` (`None` when not given), `white_applied`, `white_rescale` (the
formula, or `None`), `white_clipped_fraction` and `above_white_fraction` (`None` without white);
for `psr_polarized`: `polarizer` (and `hints["orientation_valid"]`); for passthrough:
`float32_exact`.

**Dependency.** scikit-image is the optional extra `histology`
(`pip install morphobricks-normalization[histology]`), imported only by the presets that call
it (`fixed_deconvolution`, `luminance`, `cielab`); without it they raise `ImportError` naming the
extra, while `passthrough` and `custom_od` work with NumPy only. `import
morphobricks_normalization` needs NumPy only. The modules are not re-exported from the package
root; import `morphobricks_normalization.stain`.

### 3.5 Regions and the resolver-version refusal (MorphoBricks-Spec ADR 0005)

MorphoBricks-Spec [ADR 0005](https://github.com/CellMigrationLab/MorphoBricks-Spec/blob/main/docs/adr/0005-binary-masks.md)
("one policy for binary masks", BM3, BM7, BM8, BM10; plan N70) puts the one region checker of
every brick and one shared refusal here, because normalization is the one package every brick can
import (NumPy only, nothing of preprocessing). The texts below are the ADR's, verbatim; each
message is written only by its constructor (a source-scan test checks it). Neither module is
re-exported from the package root: import `morphobricks_normalization.regions` and
`morphobricks_normalization.contracts`.

**Region checker.** A mask used as a region is `mask != 0`, whatever its representation
(`instances`, `binary`, `parent_labels`), and is never labelled.
`regions.check_region(mask, shape, *, name) -> numpy.ndarray` returns a new boolean `(Y, X)`
array, `True` where `mask != 0` (the input is not changed), or raises `RegionMaskError` (a
`ValueError` with `code = "MASK_REGION_INVALID"` and `reason`). The reasons are tested in this
order:

| Input | Result |
|---|---|
| a NumPy array, 2-D, of `shape` `(Y, X)`, dtype boolean or any signed or unsigned integer | `mask != 0`; negative values are inside; an **empty** region is returned, not refused |
| not a `numpy.ndarray` (a list, None, a tensor) | reason `not_an_array`, detail `is not a NumPy array (got {type})`, `{type}` the type's name (`list`, `NoneType`) |
| a `numpy.ma.MaskedArray` | reason `masked_array`, detail `is a masked array` |
| not 2-D (a `(1, Y, X)` stack included: never squeezed) | reason `not_2d`, detail `has {ndim} dimensions` |
| 2-D of another shape | reason `shape`, detail `has shape {shape}, not the plane's {plane}` (never resized or cropped) |
| float, complex, object or any other dtype | reason `dtype`, detail `has pixel type {dtype}` (a probability map is thresholded by the user first) |

Message: `MASK_REGION_INVALID ({reason}): the region {name!r} {detail}. A region is a 2-D integer
or boolean array of the plane's shape (Y, X); its non-zero pixels are inside.` The checker never
labels, casts, thresholds, squeezes or resizes. A subclass of `numpy.ndarray` other than a masked
array (a memory map) is accepted and gives a plain boolean array. A `shape` that is not two
non-negative integers is the caller's programming error: a plain `ValueError` without a code.

**Region estimates.** An estimate over a region's pixels is a `regions.RegionEstimate(value,
reason)` (frozen): exactly one of `value` (a non-empty tuple of finite Python floats, three for a
white or a stain vector) and `reason` (one of `REGION_REASONS = ("empty_region",)`,
`EMPTY_REGION`) is set, checked when made (`ValueError` otherwise). NaN never stands for an
undefined estimate.

- `optical_density.region_white(rgb, region) -> RegionEstimate`: `check_region` first (its
  refusals stand); an empty region gives `RegionEstimate(None, "empty_region")` with no exception
  and no NumPy warning (the median of no pixel is not taken); a non-empty region gives the median
  R, G, B, **bitwise equal** to v0.6.1's tuple. The dark or saturated median (0 or 255) is still
  refused with its `ValueError`: a non-empty region whose white is unknowable is not an empty one.
- `optical_density.region_vectors(rgb, white, regions) -> Mapping[str, RegionEstimate]`
  (read-only, in the order of `regions`): each region is checked by `check_region`; an empty one
  gives `RegionEstimate(None, "empty_region")` before any optical density is averaged over it; a
  non-empty one gives v0.6.1's unit vector, bitwise equal, and keeps its refusals (a pixel with a
  channel at 0, a mean OD below `MIN_REGION_OD`). An empty or non-mapping `regions` stays a
  `TypeError`.
- Callers never fit or convert with an undefined estimate: the `stain` helpers refuse it (§3.4).
  A brick that estimates per plane inside a run records the dependent features undefined with
  `empty_region` and the plane still runs; the undefined estimate is never passed to a fit, a
  conversion or a pooled estimate.

The values of every non-empty region are frozen against v0.6.1 (commit `b8aa65b`) in
`tests/data/region_v061_parity.json` (recorded by `tests/region_parity_cases.py`): whites bitwise;
stain vectors bitwise against the v0.6.1 code on the same machine, and within 4 ulps of the
recorded values on other CPUs (`log10` may differ in its last bits between SIMD builds).

**Resolver-version refusal.** Every consumer of preprocessing's `resolve_request` (CellPatcher,
MorphoRelate, fiberfeatures, MorphoFeature) holds `SUPPORTED_RESOLVER_VERSIONS` (`{3}` in this
wave) and checks `provenance.resolver_version` against it right after `resolve_request` returns,
before any pixel read, output, record or cache reuse; never as "at least". The error is built by
`contracts.refuse_resolver_version(found, supported) -> ResolverVersionError` (a `ValueError` with
`code = "RESOLVER_VERSION_UNSUPPORTED"`, `found` and `supported`), the only constructor of that
code. It returns the error and does not raise it; the consumer raises it, or its own type with
the code and message copied verbatim. Message: `RESOLVER_VERSION_UNSUPPORTED: the installed
morphobricks-preprocessing resolver has contract version {found}; this consumer supports exactly
{supported}. Install the morphobricks-preprocessing release it pins; nothing was read or
written.` with `{supported}` the sorted list without repeats (`[3]`). An empty `supported`, or
one holding anything but integers, is a programming error (`ValueError` without a code).

### 3.6 Stable optical-density helpers for other bricks

Three functions of the `custom_od` path (§3.4) are **stable public API** that other bricks may
call directly: preprocessing's H&E tissue-mask helper computes its per-channel optical density
with them (morphobricks-preprocessing `docs/design/he-tissue-mask.md`, owner decision Q5,
prerequisite P2). They are the functions `stain.py` itself calls, so a consumer and the presets
share one implementation; a consumer never reimplements the floor, the white check or the axis
handling.

**Import paths.** The stable names are module attributes, imported as below; they are not
re-exported from the package root, like every module of §3.4 and §3.5. A root re-export of
`optical_density` would shadow the module `morphobricks_normalization.optical_density` of the
same name, so none is made.

```python
from morphobricks_normalization.optical_density import check_white, optical_density
from morphobricks_normalization.scalar_inputs import rgb_yxc

rgb = rgb_yxc(pixels, "CYX")  # new uint8 (Y, X, 3)
white = check_white((255, 255, 255))  # new float64 (3,)
od, floored_fraction = optical_density(rgb, white)  # a pair, always unpacked
```

**What "stable" means.** The import paths, the signatures (parameter names, order and kinds), the
return types, dtypes and shapes, the formula and floor, and the refusals below (exception types,
and the checks and their order) are part of this contract. Changing any of them follows the rules
at the top of this document (the owner's approval and an entry in plan §12) and ships in a release
whose CHANGELOG entry marks it **Breaking** with migration notes; before 1.0 such a release raises
the minor version (as v0.5.0 and v0.7.0 did). Consumers pin the release they were tested with.
None of the three refusals has a `code` attribute or a message constant: unlike §3.5, these are
programming-error refusals, so consumers match on the exception type and never parse the text. The
texts are quoted below so callers know what their users see; they change only with a CHANGELOG
entry, but they are not a machine-readable contract. The other names of the two modules
(`stain_matrix`, `concentrations`, `rescale_to_white`, `above_white_fraction`, `plane_float32`,
`float32_exact`, the constants) are used through `stain.py` and are not promised by this section;
`region_white` and `region_vectors` are fixed by §3.5.

**`scalar_inputs.rgb_yxc(pixels: np.ndarray, axes: str) -> np.ndarray`** checks the RGB input
contract of §3.4 and returns the image as `(Y, X, 3)`.

- `pixels`: a `numpy.ndarray` of 8-bit sRGB values, dtype `uint8` (0 to 255), 3-D.
- `axes`: exactly `"YXC"` or `"CYX"` (`scalar_inputs.AXES`); never guessed, no default. `C` holds
  R, G, B in that order.
- Returns a **new** C-contiguous `uint8` array of shape `(Y, X, 3)`: the colour axis moved last,
  values unchanged, never a view of `pixels` (a memory map gives a plain array). `"YXC"` and
  `"CYX"` of the same image give equal arrays. The input is not modified.
- Refusals, tested in this order (nothing is reordered, rescaled, cast or dropped):

  | Input | Exception | Message |
  |---|---|---|
  | `pixels` not a `numpy.ndarray` | `TypeError` | `pixels must be a NumPy array; got {type}.` |
  | `axes` not exactly `"YXC"` or `"CYX"` (another order, `"YX"`, lower case, not a `str`) | `ValueError` | `axes must be exactly 'YXC' or 'CYX', never guessed; got {axes!r}.` |
  | not 3-D | `ValueError` | `Expected a 3-D array with axes {axes}; got {ndim}-D.` |
  | a colour axis of length other than 3 | `ValueError` | `Expected exactly 3 samples (R, G, B) on the colour axis of {axes}; got {n}.`, plus ` An alpha channel is refused, not dropped.` when `n` is 4 |
  | a `numpy.ma.MaskedArray` (its mask would be dropped) | `TypeError` | `A masked array is refused: its mask would be dropped silently. Pass the data and an explicit mask to the consumer instead.` |
  | Y or X of 0 | `ValueError` | `The image has no pixels (Y, X = {spatial}); it is refused.` |
  | a dtype other than `uint8` (16-bit, float, bool) | `TypeError` | `Only 8-bit sRGB (uint8) is supported; got {dtype}. Nothing is rescaled or converted silently.` |

**`optical_density.check_white(white: object) -> np.ndarray`** checks a declared white.

- `white`: the background R, G, B of the 8-bit image, in 8-bit grey levels: any array-like of three
  integer or float numbers (a list, a tuple, a NumPy array), each finite and in `[1, 255]`
  (`optical_density.FLOOR = 1.0`, `optical_density.WHITE_MAX = 255.0`). It is never assumed: `(255, 255, 255)` must be passed
  explicitly. Booleans, text and other dtypes are refused, not converted.
- Returns a **new** float64 array of shape `(3,)` holding the same values; the input is not
  modified.
- Refusals, tested in this order:

  | Input | Exception | Message |
  |---|---|---|
  | a masked array, or a masked value (`np.ma.masked`, a masked array) anywhere inside nested lists, tuples or object arrays | `TypeError` | `white is a masked array (or holds a masked value): its mask would be dropped silently. Pass plain numbers.` |
  | a ragged sequence NumPy cannot make an array of | `ValueError` | NumPy's own message from `np.asarray` |
  | not three numbers: a shape other than `(3,)`, or a dtype that is not integer or float (`None`, bool, text, object) | `ValueError` | `white must be three numbers (the background R, G, B of the 8-bit image); got {white!r}.` |
  | a value that is NaN, infinite, 0 or below, or above 255 | `ValueError` | `Each value of white must be finite and in (0, 255]; got {values}. Measure it on background, for example with white_from_region.` (`{values}` the float64 values as a tuple) |
  | a value in `(0, 1)`, below `FLOOR` (#129) | `ValueError` | `Each value of white must be at least 1, the floor pixels are raised to before the logarithm; got {values}. Measure it on background, for example with white_from_region.` |

**`optical_density.optical_density(rgb: np.ndarray, white: np.ndarray) -> tuple[np.ndarray,
float]`** returns a **pair** `(od, floored_fraction)`, never the array alone; callers unpack it.

- `rgb`: a `(Y, X, 3)` image as returned by `rgb_yxc` (`uint8`, grey levels 0 to 255).
- `white`: a float64 `(3,)` array as returned by `check_white`, in the same grey levels.
- `od`: a **new float64 array of shape `(Y, X, 3)`** (the shape of `rgb`), the decadic optical
  density per channel, dimensionless: `od = -log10(max(I, 1) / white)`, computed in float64 in that
  order (`I` cast to float64, floored, divided by `white` broadcast over the last axis, `log10`,
  negated). **Floor:** a channel value of 0 has no finite optical density and is raised to
  `optical_density.FLOOR = 1.0` first, so with checked inputs `od` is finite, at most
  `log10(255 / 1) ≈ 2.41` for a white of 255; it is negative where a channel is brighter than the
  white (never clipped). Nothing is clipped, normalised or rescaled.
- `floored_fraction`: a Python `float` in `[0, 1]`, the fraction of pixels (of `Y * X`) with at
  least one channel below the floor (that is, at 0 for `uint8`), so floored pixels are reported,
  never hidden.
- Refusals: **none of its own.** It does not check its arguments; its preconditions are the
  outputs of `rgb_yxc` and `check_white`, and a consumer always passes its inputs through them
  first (as `stain.py` does). Other inputs are outside this contract.

### 3.7 Brightness of a time series (`time_series.py`, plan N72)

Functions for methods that assume constant brightness across time (optical flow, for
example), moved from the OpticalFlow3D Profiler. Time is the **first axis** of
every array; the other axes (`ZYX`, `YX`) are pooled. Integer and floating-point pixels are
accepted; a non-finite pixel, an array without a time axis or pixels, or a non-numeric type is
refused with `TimeSeriesError` (a `ValueError`) naming the problem. The input is never
modified.

```python
means = frame_means(stack)  # float64, one mean per time point
trend = brightness_trend(means, reference)  # relative change per time point
scaled, factors = equalise_brightness(stack, reference)
matched = match_histograms(stack, reference)
```

| Function | Rule |
|---|---|
| `frame_means` | `mean(stack[t])` over every axis but time, in float64. |
| `brightness_trend` | `slope / means[reference]`, the least-squares slope of the means against the time index `0..T-1` (`numpy.polyfit`, degree 1), divided by the reference mean. NaN when the reference mean is not above 0 or `T = 1`. A check: it changes nothing. |
| `equalise_brightness` | `stack[t] * factor[t]` in float64 with `factor[t] = means[reference] / means[t]` (the reference's factor is exactly 1): Fiji Bleach Correction's "Simple Ratio" without a background. Returns the scaled series and the factors. Refuses a time point whose mean is not above 0, a factor float64 cannot hold (infinite, or a positive ratio rounded to 0, which would erase the time point) and a scaled value that is not finite (float64 overflow), naming them; finiteness is checked one time point at a time. A constant camera offset is scaled too. |
| `match_histograms` | For every `t` but the reference, `p' = interp(F_t(p), F_ref, v_ref)`: `F_t` the empirical cumulative distribution of time point `t` at each of its distinct values, `v_ref` the reference's distinct values and `F_ref` their cumulative distribution, with NumPy's linear interpolation: Fiji Bleach Correction's "Histogram Matching". Float64; the reference time point is returned unchanged. Monotonic, non-linear. |
| `reference` | A whole-number index `0 <= reference < T` (a boolean or a float is refused, never converted). The caller chooses it; the profiler uses the central frame of each optical-flow window. |

These are opt-in corrections: no function here is called by `fit`, `apply` or any other
method, and no file format or column changes.

## 4. Scopes, groups and weights

### 4.1 Scopes

| `scope` | Pooled pixels | Group key | `normalization_group` |
|---|---|---|---|
| `biological_repeat` | Every plane of the repeat group: one biological repeat in every condition, all technical repeats | `(repeat group label,)` | `<repeat group label>` |
| `fov` | One field of view: all Z and T planes of one image | `source_relative_path` | `<source_relative_path>` |
| `plane` | One plane: one Z and one T of one image (one row of `plane_histograms.parquet`, or a plane's own pixels) | `plane_id` | `<source_relative_path>::z=<z>,t=<t>` |
| `patch` | The patch's own pixels | calling brick's patch identifier | `<source_relative_path>::<patch id>` |

The scope words are those every MorphoBricks brick shares (MorphoBricks-Spec ADR 0011, owner
decision of 29 November 2026; plan N73): `biological_repeat | fov | plane | patch`, default
`biological_repeat`. `fov` was called `image` before v0.9.0, when `image` was the default. The
word `image` is read as `fov` forever, wherever a scope is read (`NormalizationSettings`,
`load_settings`, `Parameters`, `from_columns`), with a `DeprecationWarning`, and is never written.
At the `plane` scope `per_time_point` is reset to `false`: a plane is one time point already.

- There is no experiment, condition or technical-repeat scope (N29). `PlaneRecord.group_key`
  and `group_records` keep their existing behaviour (§1.1); the scopes above use the new
  `group_key` function.
- Every pooled plane of the group is used, including planes the calling brick does not
  normalize (for example Z slices without cells).

### 4.2 Repeat groups

- **Default:** the repeat group of a row is its `biological_repeat` label. Rows of different
  conditions with the same label are one group.
- **Pairing:** `repeat_groups` maps `(condition, biological_repeat)` to a label chosen in the
  preprocessing brick (`experiment_design.csv`, follow-up P3). Every `(condition,
  biological_repeat)` of the statistics must be in the mapping when one is given; a missing
  one is an error (§9.1). Its labels are non-empty text, and a repeat group holds at most
  one biological repeat of each condition: two repeats of one condition mapped to the same
  label are an error (§9.1), never merged. Entries for pairs without rows are ignored.
- **`single`:** a condition without biological-repeat folders has the label `single`, which
  forms a group with the other conditions' `single` rows, or with the repeat it is paired
  with.
- **Incomplete groups:** a repeat group without rows from every condition of the statistics
  gives the warning `repeat_missing_conditions` (§9.2) and is still used. With
  `per_time_point=true` each time point's group is checked on its own and named in the
  warning as `<label>::t=<t>` (#41).

### 4.3 Pooling weights

| `pooling` | Rule |
|---|---|
| `pixels` (default) | The group's histograms are added: each pixel counts once (§1.2.3) |
| `conditions` | Each condition's histograms in the group are added, then scaled by `1 / n_condition` (its valid pixel count), so every condition has total weight 1; percentiles, mean, standard deviation, median and MAD use these weights (percentile: smallest representative whose cumulative weight reaches `q/100` of the total; for `rgb`, the weighted linear rule of §3.3) |

The order statistics (percentiles, median, MAD and the linear rule of §3.3) use the weights
exactly (#128): the weight `reference / n_c` of condition `c` is `k_c · s` with `k_c = L / n_c`,
`L` the least common multiple of the conditions' pixel counts, and `s = reference / L`, so the
cumulative weights are integer sums (int64, or Python integers past `2**63 − 1`) and a cumulative
weight exactly at `q/100` of the total is never rounded past it. The rank is §1.2.3's
`max(1, ceil(q · T / 100))` of the integer total `T = Σ k_c · n_c`, in exact integer arithmetic
with `q` the declared decimal, at every total (ChatGPT bt B2; before, float64's `(7/100)·100` gave
rank 8 for a total of 100). The linear rule's positions are `k`-sums times `s`;
`h = (W − 1)·q/100` is NumPy's float64 product when `W` is a whole number up to `2**53`, the exact
product with the declared decimal `q` otherwise, with `h − floor(h)` rounded once. With float
weights, the first value whose float64 cumulative weight reaches `q/100` of the float64 total,
compared exactly. With
equal pixel counts every `k_c` is 1, so these are the numbers of `pixels` exactly. The mean and
standard deviation keep the float64 weights `reference / n_c` (their bits are unchanged).

Minimum and maximum do not depend on the weights. At the `fov`, `plane` and `patch` scopes, and in a
group with a single condition, both options give identical parameters. `normalization_exact`
keeps its meaning (§1.2.4): weights do not make a histogram inexact.

### 4.4 Channels and time

- Parameters are per channel for `fluorescence` and shared by R, G and B for `rgb` (§3.3).
- Time points are pooled by default. `per_time_point=true` gives each time point its own
  group; `::t=<t>` is appended to `normalization_group`.

### 4.5 Availability

| Statistics given to the library | Scopes |
|---|---|
| `plane_histograms.parquet` | All four |
| None (pixels only) | `fov`, `plane` and `patch`, computed from the image's, plane's or patch's own pixels |

FOV- and plane-scope parameters from pixels equal those from the file whenever the histograms are
exact. Which scopes a calling brick offers without the file is the calling brick's choice
(CellPatcher keeps its current behaviour, N29).

---

## 5. Image types

| `image_type` | Channels | Pixel types | Methods |
|---|---|---|---|
| `fluorescence` (default) | any | every type of §1.2.1 | §3.2 |
| `rgb` | exactly 3 (R, G, B) | 8- and 16-bit integer types (`uint8`, `uint16`, `int8`, `int16`); 32- and 64-bit integers are refused (issue #23): CSBDeep's float32 arithmetic (§3.3) cannot hold every value above `2**24` | §3.3 only |

- The type is chosen by the user: in the preprocessing brick, which suggests `rgb` when the
  metadata has an RGB samples axis (TIFF photometric RGB, three samples per pixel) and
  `fluorescence` otherwise (N34), and records it in its manifest; or in the calling brick's
  configuration when there are no preprocessing outputs.
- An `rgb` image must keep its three channels together: a calling brick that splits channels
  into separate patches cannot use `rgb`.

---

## 6. Statistics file

The library defines the statistics and owns the reader and writer (N2); the preprocessing
brick runs the computation over the dataset and writes the file next to its
`run_manifest.json`.

### 6.1 Shared and per-channel columns

Every MorphoBricks table with values per channel puts the channels in columns, never in rows
(N41): one row per plane (or image, or patch), and no `c` column.

- **Shared columns** keep the MorphoBricks names and format (N44). A table of planes starts
  with `position_id`, `image_file`, `z`, `t`, `condition`, `biological_repeat`,
  `technical_repeat`, `source_relative_path`, `plane_id`, in this order. Labels are always
  read as text.
- **Per-channel columns** follow CellProfiler's naming (N42, channel token amended by ADR 0003
  HV2): `<Category>_<Feature>_<ID>`, with an optional `_<parameter>` after the channel, e.g.
  `Intensity_MinIntensity_DNA` or `Histogram_Bins_PAX_488`. The channel token is the
  **canonical channel ID** from the experiment description, never the C index. Category and
  feature are CamelCase without `_`, but an ID may contain `_`, so names are **not** split on
  `_`: a reader takes the table's IDs from the parameter-less feature
  `Histogram_ValidPixelCount_<ID>` and checks the whole header against the layout it implies.
  Since schema version 6 (ADR 0008 PQ2) no column carries a bin index: the per-bin columns
  `Histogram_Count_<ID>_<NNNNN>` of versions 3 to 5 are replaced by two list columns per
  channel.
- Columns are grouped by channel, the channel IDs of the experiment in sorted order (Python
  string order, code point by code point: `ACTIN` < `DNA` < `PAX_488` < `actin`; HV1 says
  "sorted" and this is the order chosen, the same on every platform and locale).
- **Which IDs.** The experiment's channel IDs are the **declared** channels of the confirmed
  description (the keys of its `[channels]` table, experiment-v1 §4.3), including a declared
  channel no imaging unit lists (it is blank in every row, `v22`). They are never
  `used_ids.channels` (§4.9), which also keeps retired IDs no image can have. The calling
  brick passes this list; the library cannot tell the two apart and takes the list it is given.
- Rows may have different channels (N43 replaced by per-row presence, HV1): a channel a row
  does not have is blank there, never zero.

Common format of the text tables (the summary rows of §7.1 and the parameter columns of §8.1,
written by the calling bricks): UTF-8, comma-separated, one header row, rows in a deterministic
order, floats written at full precision (Python `repr`), `-0.0` written as `0.0` (N71, #105),
blanks for missing values. The plane-histogram table is a Parquet table (§6.2): its rows are in
the writer's order, its missing values are null, `-0.0` is written as `0.0` there too, and it
is written to a temporary file and replaced only once writing succeeded.

### 6.2 `plane_histograms.parquet` (schema version 6)

The format is fixed by [ADR 0008](https://github.com/CellMigrationLab/MorphoBricks-Spec/blob/main/docs/adr/0008-plane-histograms-v6.md) (PQ1-PQ9), which binds this section; the Spec's golden
tables (`tools/plane_histograms_v6/`, copied byte for byte into `tests/spec_plane_histograms_v6/`
and pinned) are its conformance cases.

One Parquet file, one row per XYC plane: every channel of one image at one Z and T position (an
RGB plane is one row with channels R, G, B), with each channel's histogram of §1.2.2. The row
count is the plane count (N41). The bins and their meaning are those of version 5 (exact bins by
default, `dtypes.default_bin_count`); only the storage changed: each measured channel stores the
indices of its non-zero bins and their counts in two list columns, and the table has
**16 + 13 × (number of channel IDs)** columns whatever the bin count (PQ1, PQ2).

**Plane columns**, in this order, then the presence column:

| Column | Type | Meaning |
|---|---|---|
| `position_id` | `string`, required | The XY position within its technical repeat (MorphoBricks decision D02): from reliable metadata, or the image file name without extension when one file holds exactly one position, as morphobricks-preprocessing writes it. Never blank: `PlaneRecord` refuses a record without it, and the reader refuses a row with it blank (it is not filled in or guessed). |
| `image_file` | `string` | File name. |
| `z`, `t` | `int64` | Zero-based plane coordinates, always written; 0 for an axis the image does not have (preprocessing contract §2). Whole numbers 0 or above. |
| `condition`, `biological_repeat`, `technical_repeat` | `string` | Folder labels; `single` when absent. |
| `source_relative_path` | `string` | Path relative to the experiment root, `/`-separated. |
| `plane_id` | `string` | `source_relative_path::z=…,t=…`, always with both coordinates (`control/img.tif::z=0,t=0` for a 2D image). The one encoding of a plane as text: `records.make_plane_id(path, z=, t=)` writes it (an absent axis as 0) and `records.parse_plane_id(plane_id) -> (path, z, t)` reads it back exactly, refusing any other text (issue #122); `make_plane_id` refuses what `parse_plane_id` would refuse to read back (an empty path, a coordinate that is not None or a whole number of at least 0: `z=-1`, `z=True`, `z=2.0`; L42); other bricks call them rather than writing their own. Row key: unique in a table, and in the rows given to `scope_groups`, `fit` and `image_summaries`. |
| `dtype` | `string` | NumPy dtype name, e.g. `uint16`; the same for every channel. |
| `bit_depth` | `int64` | Storage bits of the dtype (8, 16, 32, 64). |
| `channel_count` | `int64` | Number of channels of the source image, the length of `channels`. |
| `total_pixel_count` | `int64` | Pixels in one channel of the plane (height × width). |
| `bin_count` | `int64` | Number of histogram bins per channel; the same in every row, in the dtype's range (§1.2.1). |
| `schema_version` | `int64` | `6` in every row (PQ7). |
| `channels` | `string` | The presence column (HV1): the canonical channel IDs of the plane, in source order (entry *i* is source channel C*i*, the imaging unit's confirmed `channels` list), `;`-separated. Never blank. There is no `failed_channels` column. |

No plane column is ever null.

**Per-channel columns**, for every channel ID of the experiment (given to the writer from the
description, so every parallel shard has the same columns), in sorted order, in this order:

| Column | Type | Meaning |
|---|---|---|
| `Intensity_MinIntensity_<ID>`, `Intensity_MaxIntensity_<ID>` | `string` | Exact finite extrema of the channel, as version 5's text: a decimal integer for an integer dtype (no sign but `-`, no leading zero, never `-0`), the shortest round-trip `repr` of the float64 value for a float dtype, `0.0` for a zero of either sign. Null when the channel has no valid pixel. Text keeps 64-bit integers above 2^53 exact. |
| `Histogram_ValidPixelCount_<ID>` | `int64` | Finite pixels: the counts plus the underflow and overflow counts. |
| `Histogram_BinningMin_<ID>`, `Histogram_BinningMax_<ID>` | `string` | Range the channel's bins cover: its extrema, or its robust limits (§1.4); the same text rule; null without a valid pixel. |
| `Histogram_UnderflowCount_<ID>`, `Histogram_UnderflowMean_<ID>`, `Histogram_UnderflowStd_<ID>` | `int64`, `double`, `double` | Pixels below `Histogram_BinningMin_<ID>`: their count, their mean and their population standard deviation (§1.4, N65); `0`, `0.0`, `0.0` with the min-max range. Finite, `0.0` never `-0.0`. |
| `Histogram_OverflowCount_<ID>`, `Histogram_OverflowMean_<ID>`, `Histogram_OverflowStd_<ID>` | `int64`, `double`, `double` | The same for the pixels above `Histogram_BinningMax_<ID>`. |
| `Histogram_Bins_<ID>` | `list<int32>` | The indices of the non-zero bins, strictly increasing, in `[0, bin_count)`. |
| `Histogram_Counts_<ID>` | `list<int64>` | Their counts, each above 0, as many as the indices, summing to valid − underflow − overflow. |

`string` is never `large_string` and `list` never `large_list`; a list item's field name and
the fields' nullability flags carry no meaning. Nothing is written in the file's key-value
metadata, and a reader ignores it.

**Presence, absence and failure (HV1, HV3, PQ3).** A channel the row lists in `channels` is
*present*: its count, tail and list columns are never null; a measured channel without finite
pixels has `Histogram_ValidPixelCount_<ID>` 0, null limits and two **empty** lists `[]`. A
channel of the header the row does not list is *absent*: all 13 of its columns are **null**; the
reader refuses any value there, `[]` and `0` included, so an empty or zero histogram can never
stand for an absent channel. Absent is not failed: a failed measurement is not a state of the
table. If any channel measurement of the run failed, the writer is given the failures
(`ChannelMeasurementFailure`) and writes nothing, raising `ChannelMeasurementError` with every
failing plane and channel. A file already at the path (an earlier run's table) is **removed**,
and the error names it (`removed`): left in place, it would sit beside this run's other outputs
and read as this run's table. Nothing else is touched, and every other error leaves an existing
file as it was.

**Writer (PQ5).** Rows in the order given; one bin count per table; per channel
`np.flatnonzero` of the dense counts and the counts there, the list columns built from the
concatenated values and their offsets (no loop over bins); written to a temporary file in the
destination folder and moved into place (`os.replace`). The temporary file is created with
mode 0666 and the process umask applied by the system, so the table gets the umask's default
mode (0644 with umask 022), readable by the other users of a shared run folder; no umask is
read or changed (#129). A fixed profile, so one environment
writes the same bytes for the same rows: `zstd` compression at level 3, dictionary encoding,
no statistics, page checksums, no stored Arrow schema, and row groups of at most 32,767 rows
(one row group up to that size), so each row group's list column fits `list`'s int32 offsets.

**Reader (PQ4).** Every rule is a refusal, never a repair, raising `PlaneHistogramsError` whose
`reason` names the rule (the reasons of the Spec's reference checker; `histogram` for an
invariant of §1.2.2): a Parquet file; the column names, order and types above; `schema_version`
6 in every row; no null plane column; a supported dtype and its `bit_depth`; `bin_count` in the
dtype's range and the same in every row; z, t ≥ 0 and a non-blank `position_id`; `plane_id` and
`image_file` equal to what the path, z and t give; `channels` naming distinct IDs of the header,
as many as `channel_count`; `plane_id` unique; one channel list per image; channel IDs that follow
the Token rule; absent channels all null and present ones never null; tail means and standard
deviations finite and never `-0.0`; limits in the text rule; two lists of equal length without
null elements, indices strictly increasing in `[0, bin_count)`, counts above 0 summing to valid −
underflow − overflow. Then each row is rebuilt as version 5's `PlaneRecord` with one dense
`PlaneHistogram` per present channel, which checks every invariant of §1.2.2 as before (valid ≤
total, limits present and ordered, tails where and as their limits allow). The checks of the
lists are made with NumPy on whole columns, without a loop over bins.

**Identity: the content digest (PQ6).** `content_sha256(path)` is the SHA-256 (lowercase hex) of
a canonical serialisation of the decoded, checked table (ADR 0008, "The content digest"): the
preamble `MorphoBricks plane_histograms schema_version 6 content`, the row and column counts, then
column by column in file order its name, a type code and every row's value (null or the value,
little-endian). Compression, encodings, row groups, statistics, key-value metadata and the
writer's name never enter it; row order does. A table that fails a check has no digest. Tables
written by other `pyarrow` versions or with other writer settings have other bytes and the same
digest; the run manifest records both (the file's SHA-256 for integrity, `content_sha256` for
identity), and consumers record `content_sha256` as provenance. It reproduces the digests of the
Spec's golden tables. `read_with_content_sha256(path)` reads, checks and digests a table once.

**Earlier versions (PQ7).** A file that is not Parquet is refused. If it is a CSV whose first row
has `schema_version` 1 to 5 (read with the header only, never the whole file), or a Parquet table
with such a value in any row, the message names the version, version 6 and the fix (§9.1).
There is no converter and no reader of an earlier layout (ADR 0002 AR10).

The biological-repeat pairing, its confirmation and the controls are not part of this file;
they are in the preprocessing brick's `experiment_design.csv` (follow-up P3).

---

## 7. Intensity checks

Computed from `plane_histograms.parquet` rows alone (N38).

### 7.1 Image summaries

`image_summaries(records, percentile=(1.0, 99.8))` returns one `ImageSummary` per image, sorted
by condition, biological repeat, technical repeat and path, pooling all Z and T planes of the
image with the group statistics of §1.2.3 (inverse-CDF percentiles, exact for 8- and 16-bit
histograms). Each summary holds the channels of its image by ID (`ImageSummary.channels`, sorted); images may have different channels, and an image whose planes list different channels is refused with `ValueError`, as is an image whose Z or T planes have different pixel
types (`IncompatibleSummariesError`, a `ValueError`). An `ImageSummary` whose per-channel tuples
have different lengths is refused when made, and `intensity_checks` refuses summaries with
different percentile definitions, with the same error; summaries with different channels are
compared channel by channel ID (ADR 0003), never refused for it.
`ImageSummary.to_row()` gives the columns below as a dictionary, in this order (each number
as the summary holds it: floats from `image_summaries`, and a value a caller gave keeps its
type; only a float zero of either sign is replaced by `0.0`, N71; a blank as `None`,
`Histogram_Exact_<ID>` as a bool; a channel the image does not have is not in the row and is
blank in a table), and `summary_columns(channel_ids)` the names for the experiment's channel
IDs, so the calling brick can show the rows as a table or write them; the library writes no
file (N50). The columns are the shared columns `source_relative_path`,
`condition`, `biological_repeat`, `technical_repeat`, `image_file`, and for each channel ID
(§6.1):

| Column | Meaning |
|---|---|
| `Intensity_MedianIntensity_<ID>` | Median |
| `Intensity_LowPercentile_<ID>`, `Intensity_HighPercentile_<ID>` | Default the 1st and 99.8th percentiles |
| `Intensity_SaturatedFraction_<ID>` | Pixels equal to the type's maximum over valid pixels (`saturated_count(histogram)` of each plane, below), for integer types whose histogram holds the maximum value in a bin (or robust-range tail) of its own; blank otherwise (float images, which have no saturation level, or inexact top bins) |
| `Histogram_Exact_<ID>` | Whether every pooled histogram of the channel was exact; blank (`None`) for a channel without finite pixels, which has no statistics to be exact |

`saturated_count(histogram, significant_bits=None)` (issue #120) is the number of saturated
pixels of one integer plane's histogram: the pixels at or above `2**significant_bits - 1` (capped
at the type's maximum) when the camera's significant bits are given (a 12-bit camera stored in
uint16: 4095), else the pixels equal to the type's maximum, the definition of MorphoRelate's
`raw_ranges.saturation_level` and `count_at_or_above` (MorphoRelate `a36958e`). The count is
exact, or `None` when a bin, or a robust-range tail (§1.4), holds the level together with lower
values; a plane whose maximum is below the level has 0. A float histogram is refused
(`ValueError`: floating-point pixels have no saturation level), as are `significant_bits` that
are not a whole number from 1 to the type's bits. Image summaries keep the type's maximum.

`iter_image_summaries(records, percentile=(1.0, 99.8))` is the streaming form for large tables
(issue #58): a generator that holds one image's planes at a time and yields the same
`ImageSummary` that `image_summaries` gives for that image. It requires every Z and T row of an
image to be contiguous in `records`; it never sorts or stages rows, and refuses (`ValueError`)
an image whose rows are not together, a source file under two sets of labels, repeated
`plane_id`s and an image whose planes list different channels. Summaries come in the order the
images first appear (the eager order for rows sorted by condition, repeat and path). Rows are only checked as images are read, so an error can follow summaries already yielded:
a run that raised is incomplete and its output must be discarded. `image_summaries` refuses a
source file under two sets of labels with the same message (#129), so the two agree.

The checks below call these values `median`, `p_low`, `p_high` and `saturated_fraction`, the
attributes of `ImageSummary` that hold one value per channel. A channel without finite pixels
has blank values and is not checked; `unchecked_channels(summaries)` returns one
`channel_without_finite_pixels` warning per such image and channel (`Issue.channel` set), so
that a calling brick can show that the channel was not checked rather than healthy. It is
separate from `intensity_checks`, whose four warning codes are unchanged.

### 7.2 Checks

`intensity_checks(summaries, settings=None)` compares images only within one condition, so
differences between conditions are never reported. A channel is compared only among the
images that have it (by ID); an image without it is neither compared nor counted. `settings` is an `IntensityCheckSettings`
with the limits below (N51), stored by the calling brick with `to_dict()` and read back with
`from_dict()`; None uses the defaults. A robust deviation is `MAD × 1.482602218505602` of the
values compared with, around their median (`numpy.median`), and the standard deviation (`ddof=1`)
of the same values where that MAD is 0 (the detector rule below; issue #22, owner decision of 6
December 2026). Where every value compared with is exactly the same, the robust deviation is 0,
tested before any median or spread arithmetic (L39, ChatGPT bt B1): NumPy's standard deviation of
0.1 repeated 3, 6 or 7 times is about 1.5e-17 (its mean rounds), a scale that would judge
rounding, and `np.median` of an even number of 1e308 is `inf`. Then no scale is invented: the
comparison is said not assessable (below), never skipped in silence and never fired. The median,
the MAD and the standard deviation of values not all equal are computed so that a finite result
is never rounded to 0 or `inf` (ChatGPT bt B1, `stable_spread.py`): the median and MAD of finite
values whose float64 sums overflow are those of the values divided by 4 (exact), times 4, and the
standard deviation is NumPy's of the values scaled by the power of two that brings the largest
into `[0.5, 1)`, scaled back (so the SD of fifteen 0 and one 1e-200 is 2.5e-201, not 0). Where
NumPy's own computation neither underflows nor overflows these are its bits exactly. A robust
deviation past the float64 range (or NaN) is said not assessable for the whole comparison
(overflow, L39); a difference from the median past float64 makes only that image not
assessable, and the others are judged (ChatGPT bt B1). A distance that is only the ratio of a
finite difference to a finite deviation above 0, and overflows to `inf`, is beyond any limit
and is flagged, as it always was. Where the robust deviation of values not all equal is
below the smallest normal float64 (2**-1022) — decided by its exact value where float64's lies in
`[2**-1022, 2**-1021)`, since the rounding of the median, the MAD, the product or the SD can carry
an exact deviation just below 2**-1022 up to it (ChatGPT ca B2) — where float64 holds it with fewer
significant bits or rounds it to 0, or where float64's MAD of 0 is only rounding (a non-zero absolute deviation
below 2**-1021, as in `[-0.0, -0.0, -2**-1074, 1e-300]`), the comparison is judged exactly in rational arithmetic: the exact median, the
exact MAD times the float64 constant 1.482602218505602, or where that is 0 the exact SD (the
squared distance compared with the limit squared times the variance). It is never "zero spread"
and never said not assessable (ChatGPT bz B1); the message gives the distance and the deviation
rounded. A deviation or gap past float64's range is still said not assessable (overflow), above.
A repeat's mean of finite image medians whose float64 sum overflows is their exact sum divided by
their count, rounded once to float64, so it is finite and a representable mean is never rounded
to 0 (ChatGPT ca B1); where NumPy's mean is finite it is NumPy's mean. Where NumPy's median, MAD and SD are finite and do not
underflow (in intermediates or the result), the outlier check is bit for bit what it was, except where a difference of two finite
values itself passes float64 (which is said, not judged). A
repeat's images whose medians are all exactly equal give the repeat that value exactly, not their
rounded mean (`np.mean([0.1] * 3)` is `0.10000000000000002`; L39).

| Code | Fires when | Setting, default |
|---|---|---|
| `image_intensity_outlier` | An image's `median` or `p_high` in a channel is more than `outlier_limit` robust deviations from the median of the other images of the same condition and biological repeat | `outlier_limit` 3.0; groups with fewer than `min_images` images are skipped (`min_images` 5, **Provisional**; this check only) |
| `repeat_intensity_shift` | In one condition and channel, the brightest biological repeat is `repeat_fold_limit` times the dimmest or more, in `median` or in `p_high`; a repeat's value is the mean of its images' values (images without the channel left out). `items` names the dimmest, then the brightest | `repeat_fold_limit` 1.5; needs at least `MIN_REPEATS_JUDGED` = 2 biological repeats with the channel, whatever their number of images (`min_images` and `outlier_limit` do not apply) |
| `saturated_image` | `saturated_fraction` above `saturation_limit` in a channel | `saturation_limit` 0.01 |
| `no_intensity_spread` | `p_low == p_high` in a channel: the image cannot be normalized at the fov scope with a percentile method | — |

A check that cannot be made is said so, as an `Issue` of severity `"info"` after every warning,
never left silent, so that no warning is not read as a check passed (owner decision of 6 December
2026):

| Code | Said when | Where |
|---|---|---|
| `image_outlier_not_assessable` | An image's `median` or `p_high` cannot be judged because the other images of its group all have exactly the same value (zero spread, issue #22, L39), or their spread or the image's distance from their median is past the float64 range (overflow, L39); `items` lists such images | One per condition, biological repeat, channel, statistic and reason |
| `repeat_shift_not_assessable` | Fewer than 2 biological repeats of a condition have the channel (one note per condition and channel), or the repeats' values differ and one is 0 or negative (no ratio exists), or past the float64 range (overflow): one note per condition, channel and statistic. `items` lists the condition's repeats with the channel as `<condition>/<biological repeat>`. Repeats whose values are exactly equal do not differ: no issue | One per condition and channel (fewer than 2 repeats), or per condition, channel and statistic |
| `saturation_not_assessable` | An integer image's `saturated_fraction` is blank because the type's maximum shares a bin (or a robust-range tail, §1.4) with lower values (issue #112); exact histograms (one bin per value) make it assessable. Float images have no saturation level (saturation is undefined for floats) and get no note; a channel without finite pixels is named by `unchecked_channels` instead | One per image and channel |

The repeat check compares the biological repeats of one condition with each other (owner decision
of 15 December 2026; it replaces the rule of 6 December 2026, issue #21, which mirrored
MorphoCoverage's). The biological repeat is the unit: a repeat of 50 images weighs as much as a
repeat of one, and the images of one repeat are never counted as repeats. Most experiments have
two or three repeats, too few to estimate how much repeats vary, so no spread is estimated: the
brightest repeat is divided by the dimmest. The earlier rule (more than 3 robust deviations from
the repeats' median) needed 4 repeats; on normal values without any shift it flagged at least one
repeat in 22 % of sets of 4, and would have in 33 % of sets of 3.

- A ratio that equals the limit is reported, also when rounding puts it just below (relative
  difference up to 1e-12). Repeats with exactly equal values (ratio 1.0) are never reported,
  whatever the limit above 1, so a `repeat_intensity_shift` always names two different repeats
  (review fl B1).
- A repeat's value does not depend on the order of its images or of the summaries: its images'
  values are averaged in ascending order (`np.mean`, exact where that sum overflows), equal values
  give that value (+0.0 where 0.0 and -0.0 meet), and a NaN value among them gives the repeat
  NaN, which has no order: the repeat has no ratio and is said `repeat_shift_not_assessable`
  (overflow), as for a value past float64 (review fl B2).
- Known limitation: means and ratios are computed in float64, also for subnormal values (below
  2**-1022, where float64 holds fewer significant bits). There a mean or a ratio can be further
  from the exact one than 1e-12, so a ratio at the limit can fall either side; exact arithmetic is
  not attempted (review fl B3).
- `p_high` is compared as well as `median`: for a stain that covers less than half of an image,
  such as nuclei, the median is background and cannot show a change of the stain.
- The values hold the camera's offset and the background, so a ratio is lower than the stain's
  own change. It depends on the offset and is not a measure of it.
- The check names two repeats that differ, never which one is unusual, nor why.
- Conditions are never compared with each other here.

`compare_repeats(summaries)` returns these comparisons before any limit, one `RepeatComparison`
per condition, channel and statistic (`median`, `p_high`): each repeat's value, the dimmest and the
brightest repeat and the `fold`, or why there is none (`reason`). The check is made from them, so
a calling brick can show every comparison without computing a ratio of its own.

Each finding is one `Issue` (N52): one per image, or condition's repeats, channel and compared value (an
image whose median and high percentile are both outliers gives two). Its message names the
image or repeat, the channel (its ID), the value and the group value it was compared with, or
the limit; `items` holds the image's `source_relative_path`, or `<condition>/<biological
repeat>` for a repeat; `channel` holds the channel ID, so the calling brick can mark the
image in that channel's plots. The issues come in the order of the table above, each sorted by
condition, biological repeat, image and channel.

---

## 8. Parameter columns

Parameters are written as numeric columns, never as JSON (N21). Only these columns are
written (N23); the settings are written once in the calling brick's run configuration.

### 8.1 Columns

| Column | Type | Meaning |
|---|---|---|
| `normalization_method` | text | Written name (§3.1) |
| `normalization_scope` | text | `biological_repeat`, `fov`, `plane` or `patch`; the old word `image` is read as `fov`, never written (§4.1) |
| `normalization_group` | text | §4.1 group text; blank for no group. The empty text is refused by `Parameters` and `fit` (#129): it would be written blank and read back as no group |
| `normalization_exact` | `true`/`false` | `true` exactly when every pooled histogram has `max_representative_error == 0` (§1.2.4), at every scope |
| `normalization_parameters_version` | integer | `2`: the version of these columns. Version 1, the `Normalization_Offset_C<i>` columns of normalization 0.4 and earlier, had no such column; `from_columns` refuses a row without it or of another version and asks to fit again (no conversion, ADR 0002 AR10). Read as text or as the number a table reader gives (`2`, `2.0`). |
| `Normalization_Offset_<ID>`, `Normalization_Scale_<ID>` | number or blank | One pair per canonical channel ID (§6.1, N41; token by HV2), grouped by channel in sorted ID order. A row whose patch holds only some channels, or whose image lacks a channel of the experiment, fills the pairs of its channels and leaves the others blank. For `rgb`, the shared value in R, G and B. |

**Channel order.** Every table with per-channel columns orders them by sorted channel ID (HV1's
rule for `plane_histograms.csv`, which HV2 extends to all per-channel tables), and
`Parameters.channels`, `offset` and `scale` follow the same order. For `rgb` that is `B`, `G`,
`R`, while a plane's `channels` cell, an RGB pixel array and `apply(..., channels=)` use the
source order `R`, `G`, `B` (experiment-v1 §4.4b). Every lookup is by ID, so the order never
selects a channel; one rule for every table was chosen over an RGB exception.

### 8.2 Formatting

- Numbers at full precision (Python `repr` of the float), read back unchanged; `-0.0` is
  written as `0.0` (N71, #105).
- `from_columns` reads only the `Normalization_Offset_<ID>` and `Normalization_Scale_<ID>`
  columns (N47, token by HV2), taking every `<ID>` that follows the Token rule, once
  `normalization_parameters_version` is `2`. A column of the version-4 naming,
  `Normalization_Offset_C0`, is indistinguishable from the ID `C0` (a legal Token); the version
  column tells them apart, so an old row is refused, never read as channel `C0`.
- A blank cell is empty text, `None`, or a float NaN: Python's or NumPy's (`np.float32('nan')`,
  #129).
- Column order within a file is the calling brick's; readers select columns by name.

### 8.3 Run level

The calling brick stores the run's settings once per run, as an ADR 0011 settings file
(MorphoBricks-Spec ADR 0011; plan N73): `save_settings(settings, path)` writes the whole
effective settings, TOML (JSON by a `.json` suffix), `settings_version = 1` and one `[common]`
section holding every key below. The keys, their defaults, units and help are declared once, in
the package data `defaults.toml`; a test keeps them equal to `NormalizationSettings`.
`DEFAULT_PERCENTILE = (1.0, 99.8)` is declared once, in `ranges.py`, and given by `settings` and
the package root too (§2.3); a brick that keeps a copy holds it equal by its own tests.

```toml
settings_version = 1

[common]
image_type = "fluorescence"
method = "percentile"
percentile = [1.0, 99.8]
consistency = 1.482602218505602
scope = "biological_repeat"
pooling = "pixels"
per_time_point = false
partial_channels = "refuse"
```

| Key | Default |
|---|---|
| `image_type` | `fluorescence` |
| `method` | `percentile` |
| `percentile` | `[1.0, 99.8]` |
| `consistency` | 1.482602218505602 (`robust_zscore` only) |
| `scope` | `biological_repeat` (`image` before v0.9.0; the word `image` is read as `fov`) |
| `pooling` | `pixels` (`biological_repeat` only) |
| `per_time_point` | `false` (reset at the `plane` scope) |
| `partial_channels` | `refuse`: a fit of a group in which only some planes have a channel is refused (`ChannelScopeIncompleteError`, the Spec's `A_SCOPE_INCOMPLETE`). `planes_with_channel`: the user selects, for each such channel, the planes that have it; written only when chosen, so the choice is recorded with the run. Fluorescence only (reset for `rgb`). |

A key that does not apply to the method or scope is written at its default (it is reset to its
default by `NormalizationSettings`, so settings that normalize the same way compare equal).
`load_settings` also reads the flat dictionary `to_dict()` wrote in v0.8.0 and earlier
(`library_version` and the keys above, those that do not apply omitted), with a
`DeprecationWarning`: `library_version` is dropped and a missing `scope` is `fov`, the default
when it was written, so an old run configuration keeps its meaning. With `biological_repeat`, the
calling brick also records which `experiment_design.csv` it used (name and SHA-256), and the
statistics file's name, `schema_version` and SHA-256. Raw patches are normalized on load from
the row's columns alone.

### 8.4 Resolving a normalization request (issue #118)

`resolve_normalization_request(request) -> NormalizationRequest(settings, clip)` is the one
checker and completer of a calling brick's `normalization` request (a provider request's
parameter, a config section). `request` is a mapping of some of `REQUEST_KEYS`: the settings'
keys of §8.3, `percentiles` as another spelling of `percentile` (both at once are refused), and
`clip`; or None. Every missing setting takes its `defaults.toml` default through `load_settings`
(the same values as a settings file without the key), every value is checked by
`NormalizationSettings` (its refusals and messages unchanged, options the method or scope does not
use reset), and `clip` is None unless given, then checked by the clip rule of `Parameters.apply`
(two finite numbers, `low < high`). A key that is not one of `REQUEST_KEYS` is refused, naming it:
a key of the calling brick's own (`patch_region`) is removed by the caller first. Nothing else is
decided by the calling brick; `settings.method_name` is the written method name.

The divergences of the three hand-written copies it resolves (the audit of issue #118 read
CellPatcher `eed15cd`, MorphoEmbed `a996560` and MorphoFeature `863f62e`; this table was checked
against CellPatcher `67909b2`, MorphoEmbed `21e456f` and MorphoFeature `3b5853a`):

| Question | CellPatcher | MorphoEmbed | MorphoFeature | Resolved here |
|---|---|---|---|---|
| Default scope | `image` at `eed15cd` (issue #118), `biological_repeat` at `67909b2` | `biological_repeat` | `biological_repeat` | `biological_repeat` (`defaults.toml`); `image` read as `fov` with a `DeprecationWarning` (MorphoEmbed and MorphoFeature refused it) |
| Default clip | none | `[0, 1]` for `percentile` and `minmax`, none for the z-scores | the same as MorphoEmbed | none for every method (N19): a clip is the user's recorded choice; a brick that wants `[0, 1]` requests it |
| A z-score clip with `low >= 0` | accepted | refused | accepted | accepted (two finite numbers, `low < high`) |
| Default percentiles | `DEFAULT_PERCENTILE` | its own copy `(1.0, 99.8)` | its own `DEFAULT_LOW`, `DEFAULT_HIGH` or the provider's declared values | `(1.0, 99.8)`, `ranges.DEFAULT_PERCENTILE` (a provider's own declared default is the provider's request value) |
| Key of the percentiles | `percentile` | `percentiles` | `percentiles` | either, once |
| Percentiles with another method | checked, then reset by `NormalizationSettings` | refused | checked, unused | reset, as `NormalizationSettings` does |
| Unknown key | refused by the config | refused | ignored | refused |
| Methods, scopes, pooling weights, `partial_channels` | copied lists | copied lists | copied lists | `NormalizationSettings`' own |
| Method display name | the brick's | `percentile {low:g}-{high:g}` | the brick's | `settings.method_name` (exact percentiles, §3.1) |

A number given as a boolean or as text that `float()` reads (`True`, `"99"`) is accepted as
`NormalizationSettings` accepts it today, where the copies refused it; tightening that is a
change of `NormalizationSettings` for the owner, not of the resolver.

---

## 9. Validation

Every message states in plain language what happened, names the affected images, groups or
patches, and suggests an action, in the style of the other MorphoBricks bricks.

### 9.1 Errors

Raised as exceptions before any pixel is normalized; the calling brick blocks the run.

| Situation | Exception | Message |
|---|---|---|
| A method other than `percentile` with `rgb` | `MethodNotAllowedError` | "RGB images are normalized with StarDist's percentile method only, which scales the three colour channels together. Use method 'percentile'." |
| An unknown scope, including the removed `condition`, `technical_repeat` and `experiment` | `ValueError` | "Scope '{scope}' does not exist. Choose 'biological_repeat' (one biological repeat across all conditions), 'fov' (all Z and T planes of one image), 'plane' (one Z and T of one image) or 'patch'." |
| `biological_repeat` without the statistics file | `MethodNotAllowedError` | "The biological-repeat scope needs the preprocessing brick's plane_histograms.parquet, which was not given. Run the preprocessing brick on this experiment, or use the fov, plane or patch scope." |
| `rgb` rows or arrays whose channels are not `R`, `G`, `B` in this order | `ValueError` | Names the plane or array and the IDs found, and asks to declare the unit `rgb` or choose `fluorescence` |
| `rgb` without exactly three channels, or with a pixel type other than an 8- or 16-bit integer (float, 32- or 64-bit integer) | `ValueError` | "RGB normalization needs images with exactly three 8- or 16-bit colour channels, but these images have {n} channels of type {dtype}. Check the axis mapping (the samples axis must be the channel axis), or choose image type 'fluorescence'." |
| A `(condition, biological_repeat)` missing from `repeat_groups` | `ValueError` | Names the missing pairs and asks to update the experiment design in the preprocessing brick. |
| Unsupported pixel type; bin count not allowed (§1.2) | `UnsupportedDtypeError`, `ValueError` | Existing messages |
| Group without finite pixels | `NoValidPixelsError` | Existing message |
| Zero or non-finite scale (fluorescence only; `rgb` adds `1e-20`, §3.3) | `ValueError` | Existing message |
| Percentiles outside `0 ≤ low < high ≤ 100`; unknown `pooling` or `image_type` | `ValueError` | Existing message for percentiles; the allowed values otherwise |
| Statistics file that breaks a rule of §6.2 (not Parquet, other columns or types, an unknown schema version, a null where a value is required or a value where null is, lists out of order or not summing, a limit not in the text rule) | `PlaneHistogramsError` (a `ValueError`; `reason` names the rule; `CsvFormatError` is the same class under its old name) | Names the file, the row (counted from 1), the column or channel and the rule, and asks to run the preprocessing brick again |
| Statistics file row whose `plane_id`, `image_file` or `bit_depth` differs from what its `source_relative_path`, `z`, `t` and `dtype` give | `PlaneHistogramsError` (`plane_id`, `dtype`) | Names the file, row, column, stored value and implied value, and asks to run the preprocessing brick again |
| Statistics file with the columns but no rows | `PlaneHistogramsError` (`no_rows`) | Names the file and asks to run the preprocessing brick again |
| Two rows with the same `plane_id`: in the statistics file, or given to `write_plane_histograms`, `scope_groups`, `fit` or `image_summaries` | `PlaneHistogramsError` (file, `duplicate_plane`), `ValueError` | Names the plane and both lines (file) or every repeated plane, and asks to remove the repeats or run the preprocessing brick again |
| A histogram or tail that breaks the invariants of §1.2.2 (negative or wrapping counts, valid above total, missing or disordered limits, impossible tail moments) | `ValueError`; `PlaneHistogramsError` in the file (`histogram`, or the rule the reader checks itself) | Names the rule and the values; in the file also the row and channel |
| A `PlaneRecord` without `position_id` (None, blank or not text); in the file a row with `position_id` blank | `ValueError`; `PlaneHistogramsError` in the file | Names the image, says every plane needs its position and asks to run the preprocessing brick again |
| A plane coordinate `z` or `t` that is not a whole number 0 or above | `ValueError`; `PlaneHistogramsError` in the file | Names the image, coordinate and value |
| A block of another pixel type than the plane's | `ValueError` | Names the block and both pixel types |
| `repeat_groups` with an empty or non-text label, or two biological repeats of one condition in one repeat group | `ValueError` | Names the pairs and the label, and asks to correct the experiment design in the preprocessing brick |
| A group of more than 2**63 − 1 finite pixels | `ValueError` | Asks to pool fewer planes |
| Statistics file of schema version 1, 2, 3, 4 or 5 (HV4, ADR 0008 PQ7): a `plane_histograms.csv`, or a Parquet table holding such a `schema_version` | `PlaneHistogramsError` (`schema_version_refused`) | "{path}: This plane-histogram table was written with schema version {version}, {what}. This version reads schema version 6 only (plane_histograms.parquet, one Parquet table); old tables are not converted. Run the preprocessing brick again on this experiment: it recomputes the table as plane_histograms.parquet (schema version 6)." — `{what}` is "one row per channel" (1, 2), "its channels named by index and without the underflow and overflow columns" (3), "its channels named by their index in the image (C0, C1, ...)" (4), "one text column per histogram bin in plane_histograms.csv" (5) |
| `pyarrow` missing when a table is read or written | `ImportError` | Names the requirement `pyarrow>=18` and how to install it; there is no CSV fallback (PQ8) |
| A failed channel measurement given to `write_plane_histograms` (HV3) | `ChannelMeasurementError` | Names every failing plane and channel and its reason, says plane_histograms.parquet was not written (and, when it removed an earlier run's table at the path, names it) and asks to fix the cause and run the preprocessing brick again |
| A value (also `[]` or `0`) in a column of a channel the row does not list, or a null in a listed one; a `channels` cell blank, with a repeated or unknown ID, or not matching `channel_count`; planes of one image listing different channels | `PlaneHistogramsError` (file), `ValueError` (records) | Names the file, row, channel and columns |
| A fitted group in which only some planes have a channel to fit, with `partial_channels="refuse"` (default; Spec `A_SCOPE_INCOMPLETE`) | `ChannelScopeIncompleteError` (a `ValueError`; `channels` maps each such ID to the planes that lack it) | "A_SCOPE_INCOMPLETE: in group '{group}', channel {ID} is present in {k} of {n} planes (absent from ...). ..." naming every such channel, and the three ways on: groups whose planes all have it, `channels=[...]` without it, or `partial_channels='planes_with_channel'` |
| A parameter row without `normalization_parameters_version`, or of another version (§8.1) | `ValueError` | Says the row was written by normalization 0.4 or earlier (or names its version), that old parameters are not converted, and asks to fit again |
| A record or writer channel that is not a canonical channel ID (an index included), a record channel not in the writer's `channel_ids`, a requested channel no plane of the group has | `ValueError` | Names the value or channel and what to do; an absent channel is never fitted from zeros |
| `HistogramSettings` with an unknown range, invalid quantiles or `min_central_bins` below 1 | `ValueError` | Names the value and the allowed ones |
| `from_columns` with a missing or unreadable column, an unknown `normalization_scope`, or a channel without both its offset and scale | `ValueError` | Names the column |
| `from_columns` with a `normalization_method` or `normalization_scope` other than the settings' | `ValueError` | Names the column, the row's value and the settings' value, and asks to read the parameters with the settings of the run that wrote them |
| `NormalizationParameters.apply` with a result type other than float32 or float64, or clip limits that are not two finite numbers with `low < high` | `ValueError` | Names the type ("dtype must be float32 or float64; got 'uint8'") or the limits ("clip must be (low, high) with low < high; got low=1.0, high=0.0") |
| `Parameters` or `NormalizationParameters` with a non-finite offset, or a scale that is not finite and above 0; a channel that is not a canonical channel ID | `ValueError` | Names the channel (or method) and the value |
| A region that is not a 2-D integer or boolean NumPy array of the plane's shape (`check_region`, `region_white`, `region_vectors` and the two `stain` helpers; §3.5) | `RegionMaskError` (a `ValueError`; `code` `MASK_REGION_INVALID`, `reason`) | The fixed message of §3.5 |
| An empty region given to `white_from_region` or `stain_vectors_from_regions` (§3.4) | `ValueError` | The fixed `empty_region` messages of §3.4 (`region_white` and `region_vectors` return `RegionEstimate(None, "empty_region")` instead) |
| A resolver contract version a consumer does not support (built by `refuse_resolver_version`, raised by the consumer; §3.5) | `ResolverVersionError` (a `ValueError`; `code` `RESOLVER_VERSION_UNSUPPORTED`) | The fixed message of §3.5 |

Tables of schema versions 1 to 5 are recognised by the `schema_version` value alone and refused
with the message above; no reader or converter of their layouts exists (the owner's ruling of
10 November 2026; ADR 0003 HV4 for version 4; ADR 0008 PQ7 for version 5, confirmed on
1 December 2026 as an explicit exception to owner decision 4). A CSV is read only as far as its
header and first row; a CSV without that value (a header with no rows, or another version) is
refused as "not a Parquet file", without the pointed message.

### 9.2 Warnings

Returned as `Issue` objects; processing continues and the calling brick reports them.

| Code | Situation |
|---|---|
| `biological_repeat_scope` | Scope `biological_repeat`: one rescaling per biological repeat, shared by its conditions, to reduce intensity differences between repeats |
| `repeat_missing_conditions` | A repeat group without images from every condition (§4.2) |
| `approximate_parameters` | Parameters from inexact histograms (`normalization_exact = false`) |
| `planes_without_finite_pixels` | Planes without finite pixels excluded from a group that still has others |
| `channel_partially_present` | With `partial_channels="planes_with_channel"` only: a fitted channel that only some planes of the group have (ADR 0003); its parameters come from those planes, as selected, the others are listed in `items` and `channel` names it. Without that choice the fit is refused (§9.1) |
| `patches_discarded` | Patches without spread or finite pixels, listed in one warning with a suggested scope |
| The four codes of §7.2 | Intensity checks |
| `image_outlier_not_assessable`, `repeat_shift_not_assessable`, `saturation_not_assessable` | Severity `"info"`: an intensity check that could not be made (§7.2) |
| `channel_without_finite_pixels` | An image channel without finite pixels, which the intensity checks cannot check (§7.1, `unchecked_channels`) |
| `narrow_histogram_range` | A channel's central range covers fewer than `min_central_bins` bins in some planes (§1.4); reported by the preprocessing brick only |

---

## 10. Provisional values

Values left to measurement (plan §13) are marked **Provisional** above: `min_images`.
