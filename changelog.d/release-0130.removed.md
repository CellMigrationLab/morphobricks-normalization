- The old scope word `image` is refused in settings, requests and parameter rows: write `fov`.
  The function `scope_words.canonical_scope`, which translated it, is removed.
- `load_settings` refuses the flat settings that `to_dict()` wrote in v0.8.0 and earlier. Write the
  same keys in a `[common]` section without `library_version`, and add `scope = "fov"` if they
  name no scope: the values stay the same.
- The module `morphobricks_normalization.csv_io` and the error name `CsvFormatError`: import from
  `morphobricks_normalization` and catch `PlaneHistogramsError`, the same class.
- The unused names `AXES`, `PLANE_AXES` and `SAMPLE_COUNT` of `morphobricks_normalization.stain`.
