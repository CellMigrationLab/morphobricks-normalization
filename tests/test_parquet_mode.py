"""The plane-histogram table's file mode: ``0666 & ~umask`` (Spec #146, owner D3, issue #129)."""

import os
import sys

import numpy as np

from morphobricks_normalization import PlaneRecord, compute_plane_histogram, write_plane_histograms


def test_a_new_table_gets_the_umask_mode_not_0600(tmp_path):
    pixels = np.arange(256, dtype=np.uint16).reshape(16, 16)
    record = PlaneRecord(
        "c/a.tif",
        "c",
        "r",
        "t",
        histograms=[compute_plane_histogram(pixels)],
        position_id="p",
        channels=("DNA",),
    )
    old = os.umask(0o027)
    try:
        path = write_plane_histograms([record], tmp_path / "t.parquet", channel_ids=("DNA",))
    finally:
        os.umask(old)
    mode = path.stat().st_mode & 0o777
    if sys.platform == "win32":  # Windows has no group or other bits: a writable file reports 0o666
        assert mode & 0o200
    else:
        assert mode == 0o640
    assert [p.name for p in tmp_path.iterdir()] == ["t.parquet"]
