- The old import path `morphobricks_normalization.csv_io` and the old error name
  `CsvFormatError` (also no longer exported by the package), kept as aliases since v0.10.0 (owner
  decision of 1 December 2026). Import from `morphobricks_normalization` and catch
  `PlaneHistogramsError`, the same class as before.
- The names `AXES`, `PLANE_AXES` and `SAMPLE_COUNT` of `morphobricks_normalization.stain`, which
  nothing read there.
