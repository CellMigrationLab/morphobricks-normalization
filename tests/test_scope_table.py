"""The scope table of the README, on made-up images: what stays and what is removed or reduced.

Two biological repeats, two conditions each. The treated images are twice as bright as the control
ones, and the second repeat is three times as bright as the first. Each image has two planes, the
second twice as bright as the first.
"""

from __future__ import annotations

import numpy as np

from morphobricks_normalization import (
    NormalizationSettings,
    PlaneRecord,
    compute_plane_histogram,
    fit,
    scope_groups,
)

BASE = np.arange(100, 356, dtype=np.uint16).reshape(16, 16)
REPEATS = {"rep1": 1, "rep2": 3}
CONDITIONS = {"ctrl": 1, "treated": 2}
PLANES = (1, 2)


def image(condition: str, repeat: str, z: int = 0) -> np.ndarray:
    return BASE * (CONDITIONS[condition] * REPEATS[repeat] * PLANES[z])


def scaled_means(scope: str, pairs: list[tuple[str, str]] | None = None) -> dict:
    """Return the mean of every scaled plane, by (condition, repeat, z)."""
    pairs = pairs or [(c, r) for c in CONDITIONS for r in REPEATS]
    records = [
        PlaneRecord(
            f"{c}/{r}/a.tif",
            c,
            r,
            "single",
            [compute_plane_histogram(image(c, r, z))],
            position_id="a",
            channels=("DNA",),
            z=z,
        )
        for c, r in pairs
        for z in range(len(PLANES))
    ]
    settings = NormalizationSettings(scope=scope)
    groups, _ = scope_groups(records, settings)
    means = {}
    for rows in groups.values():
        fitted = fit(rows, settings)
        for row in rows:
            pixels = image(row.condition, row.biological_repeat, row.z)
            scaled = fitted.apply(pixels, channels=["DNA"])
            means[row.condition, row.biological_repeat, row.z] = float(scaled.mean())
    return means


def test_biological_repeat_keeps_conditions_and_removes_the_repeat_difference() -> None:
    means = scaled_means("biological_repeat")
    assert means["treated", "rep1", 0] > means["ctrl", "rep1", 0] + 0.1
    for key in means:
        assert np.isclose(means[key], means[key[0], "rep1", key[2]], atol=1e-3)
    # An offset is subtracted: twice as bright is no longer twice the number.
    assert not np.isclose(means["treated", "rep1", 0], 2 * means["ctrl", "rep1", 0], rtol=0.05)


def test_unpaired_repeats_lose_the_difference_between_conditions() -> None:
    means = scaled_means("biological_repeat", [("ctrl", "rep1"), ("treated", "rep2")])
    assert np.isclose(means["ctrl", "rep1", 0], means["treated", "rep2", 0], atol=1e-3)


def test_fov_keeps_the_planes_of_an_image_and_removes_differences_between_images() -> None:
    means = scaled_means("fov")
    assert means["ctrl", "rep1", 1] > means["ctrl", "rep1", 0] + 0.1
    for key in means:
        assert np.isclose(means[key], means["ctrl", "rep1", key[2]], atol=1e-3)


def test_plane_also_removes_differences_between_planes() -> None:
    means = scaled_means("plane")
    assert np.allclose(list(means.values()), means["ctrl", "rep1", 0], atol=1e-3)


def test_patch_keeps_differences_within_a_patch_only() -> None:
    settings = NormalizationSettings(scope="patch")
    patches = [image("ctrl", "rep1")[:8], image("ctrl", "rep1")[8:]]
    means = []
    for patch in patches:
        scaled = fit(patch, settings, channels=["DNA"]).apply(patch, channels=["DNA"])
        assert scaled.max() - scaled.min() > 0.9
        means.append(float(scaled.mean()))
    assert patches[1].mean() > patches[0].mean() + 100
    assert np.isclose(means[0], means[1], atol=1e-3)
