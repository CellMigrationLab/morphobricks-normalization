"""A one-rank change moves a percentile to the adjacent order statistic (ChatGPT bz B2).

The exact decimal rank (ChatGPT bt B2, owner sign-off 8 December 2026) can differ from NumPy's
``inverted_cdf`` by one rank. The value then moves by the difference between two adjacent order
statistics, which is not bounded by one grey level: on a sparse 16-bit image it crosses an
intensity gap. This pins the documented example (CHANGELOG, contract §1.2.3).
"""

import numpy as np
import pytest

from morphobricks_normalization import (
    NormalizationSettings,
    PlaneRecord,
    compute_plane_histogram,
    fit,
)
from morphobricks_normalization.radix_selection import inverse_cdf_rank


def _record(condition, pixels):
    return PlaneRecord(
        f"{condition}/rep1/img.tif",
        condition,
        "rep1",
        "single",
        [compute_plane_histogram(pixels)],
        position_id="p",
        channels=("DNA",),
    )


def _image(lowest):
    # 1000 x 1000 uint16: 10,000 pixels at `lowest`, 989,000 at 100 and 1,000 at 2000.
    counts = ((lowest, 10_000), (100, 989_000), (2000, 1_000))
    return np.concatenate([np.full(n, v, np.uint16) for v, n in counts]).reshape(1000, 1000)


def test_one_rank_crosses_an_intensity_gap():
    pixels = _image(0)
    assert inverse_cdf_rank(99.9, pixels.size) == 999_000
    assert np.percentile(pixels, 99.9, method="inverted_cdf") == 2000  # binary64 rank 999,001


@pytest.mark.parametrize("pooling", ["pixels", "conditions"])
def test_the_scale_and_the_pixels_move_by_far_more_than_one_grey_level(pooling):
    settings = NormalizationSettings(
        method="percentile", percentile=(1, 99.9), scope="biological_repeat", pooling=pooling
    )
    pixels = _image(0)
    parameters = fit([_record("A", pixels), _record("B", pixels)], settings, group="rep1")
    # NumPy's rank would give offset 0 and scale 2000; a pixel of 100 would be 0.05.
    assert (parameters.offset, parameters.scale) == ((0.0,), (100.0,))
    assert parameters.apply(np.array([[100]], np.uint16)).item() == 1.0


def test_a_constant_lower_population_gives_a_zero_scale_that_is_refused():
    settings = NormalizationSettings(
        method="percentile", percentile=(1, 99.9), scope="biological_repeat", pooling="pixels"
    )
    with pytest.raises(ValueError, match="intensity spread is zero"):
        fit([_record("A", _image(100))], settings, group="rep1")
