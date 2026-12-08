# morphobricks-normalization advanced documentation

The detailed user documentation. Start with the [README](../../README.md) and the
[entry guide](../usage.md); come here for the full rules and every function.

- [Installation](installation.md): the optional `histology` extra and the development install.
- [Contract](contract.md): the rules other bricks rely on: methods and formulas, interface,
  scopes and repeat groups, image types, the statistics file, intensity checks, parameter
  columns and validation (every error and warning).
- [CHANGELOG](../../CHANGELOG.md): release notes and migration notes.

The [developer documentation](../developer/README.md) holds the plan, the owner's decisions and
the archived follow-ups.

## Status

Pre-alpha; the upcoming release is v0.11.0, not tagged yet (the latest tag is v0.10.0). The
library offers:

- supported pixel types, bin counts and per-plane histograms (`dtypes`, `histogram`), with a robust range and a range check;
- plane records, `plane_histograms.parquet` reading and writing, its content digest and pooling of group statistics (`records`, `parquet_io`, `pooling`): schema version 6 since v0.10.0, a Parquet table with the non-zero bins of each channel and their counts in two list columns (MorphoBricks-Spec ADR 0008; tables of versions 1 to 5, `plane_histograms.csv`, are refused and recomputed, see the CHANGELOG migration notes), channels named by canonical channel ID (ADR 0003);
- settings, scopes, repeat groups and `fit`, with `Parameters` (`apply`, `to_columns`, `from_columns`), for fluorescence and RGB images;
- per-image summaries and intensity checks, returned as `Issue` warnings;
- since v0.6.0, image-to-scalar stain presets (`stain`: H&E, picrosirius red, trichrome, colour
  projections and passthrough; optional extra `histology` for scikit-image; contract §3.4);
  since v0.6.1, `stain.check_options` checks a request before any pixel is read;
- since v0.7.0, the one region checker of every MorphoBricks brick (`regions.check_region`,
  `RegionEstimate` for a white or stain vector over an empty region) and the shared
  resolver-version refusal (`contracts.refuse_resolver_version`), MorphoBricks-Spec ADR 0005
  (contract §3.5);
- since v0.7.1, the optical-density helpers `optical_density.optical_density`,
  `optical_density.check_white` and `scalar_inputs.rgb_yxc` are stable API (contract §3.6), and
  the per-bin work of integer planes runs in NumPy int64 (same outputs, 1.3–1.5× faster);
  every written float writes `-0.0` as `0.0` (#105);
- since v0.8.0, the brightness of a time series (`time_series`: `frame_means`,
  `brightness_trend` and the opt-in corrections `equalise_brightness` and `match_histograms`;
  contract §3.7).

Release notes and migration notes are in [CHANGELOG.md](../../CHANGELOG.md).
