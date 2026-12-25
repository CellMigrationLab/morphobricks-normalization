- Re-vendored `_brick_settings.py` at Spec blob `8f4ea7e` (Spec #146). The plane-histogram table
  writer (`write_plane_histograms`) now writes through the shared `write_via_temp` instead of its own
  temporary-file code (issue #129 stays fixed: a new table gets the umask mode, 0644 with umask 022).
  No table content changes.
