- The flat form of the normalization settings (keys at the top level, what `to_dict()` wrote in
  v0.8.0 and earlier), deprecated with removal announced for v0.10.0, is no longer read (approved
  by the owner on 24 December 2026). `load_settings` refuses it and says what to write instead: the
  same keys in a `[common]` section without `library_version`, with `scope = "fov"` added if they
  name no scope. Settings in that section give the same values as before.
