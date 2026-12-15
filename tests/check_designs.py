"""Simulated designs and helpers shared by the intensity-check tests (contract §7.2)."""

from dataclasses import replace

import numpy as np

from morphobricks_normalization import (
    SINGLE,
    ImageSummary,
    PlaneRecord,
    compute_plane_histogram,
    image_summaries,
    intensity_checks,
)

# Every simulated image has the same intensity ramp around its level, so its
# median and high percentile move with the level; the noise keeps the images
# from being identical.
SHAPE = (32, 32)
RAMP = np.linspace(-20, 20, SHAPE[0] * SHAPE[1]).reshape(SHAPE)
LEVELS = {"control": 60.0, "treated": 150.0}  # a large treatment effect
REPEATS = ("2024_05_01", "2024_05_02", "2024_05_03", "2024_05_04")


def image(level, rng):
    """A uint8 image around ``level``, kept below 255 so it is not saturated."""
    return np.clip(np.rint(level + RAMP + rng.normal(0, 1, SHAPE)), 0, 254).astype(np.uint8)


# Biological repeats differ a little, as real ones do: each has its own brightness factor.
REPEAT_FACTORS = (1.0, 0.92, 1.06, 0.97)


def balanced(n_images=6, repeats=REPEATS, levels=None):
    """``{(condition, repeat): [level, ...]}``: the same spread of levels in every repeat."""
    spread = np.linspace(0.9, 1.1, n_images)
    levels = LEVELS if levels is None else levels
    return {
        (condition, repeat): [base * factor * f for f in np.roll(spread, k)]
        for condition, base in levels.items()
        for k, (repeat, factor) in enumerate(zip(repeats, REPEAT_FACTORS, strict=False))
    }


def path(condition, repeat, index):
    return f"{condition}/{repeat}/img_{index:02d}.tif"


def summaries_of(design, seed=0):
    """Summaries of one plane per image.

    An entry of ``design`` is a level, a pixel array, or a tuple of those, one per channel.
    """
    rng = np.random.default_rng(seed)
    records = []
    for (condition, repeat), images in design.items():
        for index, entry in enumerate(images):
            channels = entry if isinstance(entry, tuple) else (entry,)
            pixels = [c if isinstance(c, np.ndarray) else image(c, rng) for c in channels]
            histograms = [compute_plane_histogram(p) for p in pixels]
            records.append(
                PlaneRecord(
                    path(condition, repeat, index),
                    condition,
                    repeat,
                    SINGLE,
                    histograms,
                    position_id="p",
                    # IDs that look like indices are legal Tokens; the checks go by ID.
                    channels=tuple(f"C{c}" for c in range(len(histograms))),
                )
            )
    return image_summaries(records)


def found(issues, code=None):
    return [(i.code, i.items, i.channel) for i in issues if code is None or i.code == code]


def warnings_of(issues):
    """The findings, without the notes of checks that could not be made."""
    return [i for i in issues if i.severity == "warning"]


def few_repeats(condition, repeats, channel="C0"):
    """``found`` of the note that ``condition`` has too few biological repeats with ``channel``."""
    items = tuple(f"{condition}/{r}" for r in repeats)
    return ("repeat_shift_not_assessable", items, channel)


def direct_summary(path_, channels, percentile=(1.0, 99.8)):
    """A directly built summary with ``channels`` channels."""
    values = tuple(float(10 + c) for c in range(channels))
    return ImageSummary(
        source_relative_path=path_,
        condition="c",
        biological_repeat="r",
        technical_repeat="",
        dtype=np.dtype(np.uint8),
        percentile=percentile,
        channels=tuple(f"C{c}" for c in range(channels)),
        median=values,
        p_low=values,
        p_high=tuple(v + 5 for v in values),
        saturated_fraction=(0.0,) * channels,
        exact=(True,) * channels,
    )


def repeats_of(values, condition="c"):
    """One directly built image per biological repeat, its median ``values[k]``."""
    return [
        replace(
            direct_summary(f"r{k:02d}/img.tif", 1),
            biological_repeat=f"r{k:02d}",
            condition=condition,
            median=(float(v),),
        )
        for k, v in enumerate(values)
    ]


def records_of(planes, bin_count=None, condition="control", repeat="rep1"):
    return [
        PlaneRecord(
            f"{condition}/{repeat}/img_{i:02d}.tif",
            condition,
            repeat,
            SINGLE,
            [compute_plane_histogram(p, bin_count)],
            position_id="p",
            channels=("C0",),
        )
        for i, p in enumerate(planes)
    ]


def judged_among(value, values, settings=None):
    """The outlier finding of ``value`` judged among all ``values``, by the image check; or None.

    One image per value and one more holding ``value``: the others of that last image are exactly
    ``values``.
    """
    images = [
        replace(direct_summary(f"img{i:02d}.tif", 1), median=(float(v),), p_high=(5.0,))
        for i, v in enumerate([*values, value])
    ]
    last = images[-1].source_relative_path
    issues = [i for i in intensity_checks(images, settings) if i.items == (last,)]
    return next((i for i in issues if i.code == "image_intensity_outlier"), None)


def beyond_among(values, settings=None):
    """The indices of ``values`` that the outlier rule puts beyond the limit among them all."""
    return [j for j, v in enumerate(values) if judged_among(v, values, settings) is not None]
