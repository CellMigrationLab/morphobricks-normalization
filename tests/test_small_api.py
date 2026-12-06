"""Small API points of #129: labels of one file, empty group, NumPy NaN blanks, file mode."""

import os
import stat

import numpy as np
import pytest

from morphobricks_normalization import (
    NormalizationSettings,
    Parameters,
    PlaneRecord,
    compute_plane_histogram,
    fit,
    write_plane_histograms,
)
from morphobricks_normalization.summaries import image_summaries, iter_image_summaries


def record(condition, z):
    histogram = compute_plane_histogram(np.arange(10, dtype=np.uint8))
    return PlaneRecord(
        "exp/img.tif",
        condition,
        "rep1",
        "single",
        [histogram],
        z=z,
        position_id="p",
        channels=("DNA",),
    )


def test_both_summaries_refuse_one_file_under_two_labels():
    rows = [record("A", 0), record("B", 1)]
    with pytest.raises(ValueError) as streamed:
        list(iter_image_summaries(rows))
    with pytest.raises(ValueError) as listed:
        image_summaries(rows)
    assert str(listed.value) == str(streamed.value)
    assert "appears under different condition or repeat labels" in str(listed.value)


def parameters(group):
    return Parameters(
        method="z-score",
        scope="fov",
        group=group,
        exact=True,
        offset=(1.0,),
        scale=(2.0,),
        channels=("DNA",),
    )


def test_an_empty_group_is_refused():
    with pytest.raises(ValueError, match="empty text"):
        parameters("")
    assert parameters(None).group is None and parameters("g").group == "g"
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    settings = NormalizationSettings(method="zscore", scope="fov")
    with pytest.raises(ValueError, match="empty text"):
        fit(pixels, settings, channels=("DNA",), group="")


@pytest.mark.parametrize("blank", [None, float("nan"), np.float32("nan"), np.float64("nan")])
def test_a_numpy_nan_pair_is_blank(blank):
    settings = NormalizationSettings(method="zscore", scope="fov")
    columns = parameters("g").to_columns()
    columns["Normalization_Offset_GFP"] = blank
    columns["Normalization_Scale_GFP"] = np.float16("nan") if blank is not None else None
    assert Parameters.from_columns(columns, settings) == parameters("g")


@pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
@pytest.mark.parametrize("umask", [0o022, 0o077, 0o002])
def test_the_table_gets_the_umask_default_mode(tmp_path, umask):
    previous = os.umask(umask)
    try:
        path = write_plane_histograms(
            [record("A", 0)], tmp_path / "plane_histograms.parquet", channel_ids=("DNA",)
        )
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == 0o666 & ~umask
    assert [p.name for p in tmp_path.iterdir()] == ["plane_histograms.parquet"]
