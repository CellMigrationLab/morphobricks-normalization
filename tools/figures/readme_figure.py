"""Make docs/images/normalization_jump_repeats.png, the README "What can you use it for?" figure.

Real data: the JUMP Target2 subset (cpg0016-jump, source_4), DMSO well E08, field f01 of the
three plates BR00121438 (2021_04_26), BR00121430 (2021_06_07) and BR00121427 (2021_07_26),
and the plane_histograms.parquet that morphobricks-preprocessing wrote for those images.
The parameters are fitted with the README's first analysis (percentile, pixels pooled,
scope biological_repeat) and applied with Parameters.apply.

Channel names: the run's description declared ["AGP", "DNA", "ER", "Mito", "RNA"], but the
files store DNA, ER, RNA, AGP, Mito (C0..C4). The figure shows plane C4 and names it with its
true stain, Mito; the parameters are looked up by the declared ID of that plane.

Not part of the package and not run by the tests. Run from the repository root:

    PYTHONPATH=src python tools/figures/readme_figure.py IMAGES_ROOT PLANE_HISTOGRAMS
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from morphobricks_normalization import (
    NormalizationSettings,
    fit,
    group_name,
    read_plane_histograms,
    scope_groups,
)

PLANE = 4  # C4 in the files
TRUE_NAME = "Mito"  # true stain of C4 (the run declared it "RNA")
FIELDS = {
    "2021_04_26": ("BR00121438", "DMSO/2021_04_26/E08/BR00121438_E08_f01.tif"),
    "2021_06_07": ("BR00121430", "DMSO/2021_06_07/E08/BR00121430_E08_f01.tif"),
    "2021_07_26": ("BR00121427", "DMSO/2021_07_26/E08/BR00121427_E08_f01.tif"),
}
COLOURS = ("#1b6ca8", "#e07b39", "#3a9d5d")
CROP = (slice(340, 740), slice(340, 740))
OUT = Path("docs/images/normalization_jump_repeats.png")


def main() -> None:
    """Fit, apply and draw the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("images_root", type=Path, help="folder holding DMSO/<repeat>/E08/*.tif")
    parser.add_argument(
        "plane_histograms", type=Path, help="preprocessing's plane_histograms.parquet"
    )
    args = parser.parse_args()

    settings = NormalizationSettings(pooling="pixels")
    records = read_plane_histograms(args.plane_histograms)
    groups, _ = scope_groups(records, settings, repeat_groups=None)
    parameters = {
        group_name(key): fit(rows, settings, group=group_name(key)) for key, rows in groups.items()
    }

    raw, normalized = {}, {}
    for repeat, (_, relative) in FIELDS.items():
        stack = tifffile.imread(args.images_root / relative)
        params = parameters[repeat]
        declared = params.channels[PLANE]
        raw[repeat] = stack[PLANE].astype(np.float32)
        normalized[repeat] = params.apply(stack[PLANE], channels=[declared])

    fig = plt.figure(figsize=(10, 5.6), dpi=100)
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.35], wspace=0.08, hspace=0.3)
    vmax_raw = max(np.percentile(a, 99.8) for a in raw.values())
    for column, (repeat, (plate, _)) in enumerate(FIELDS.items()):
        for row, (images, vmax) in enumerate(((raw, vmax_raw), (normalized, 1.0))):
            axis = fig.add_subplot(grid[row, column])
            axis.imshow(
                images[repeat][CROP], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest"
            )
            axis.set_xticks([]), axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color(COLOURS[column]), spine.set_linewidth(3)
            if row == 0:
                axis.set_title(f"{repeat}\n{plate} E08 f01", fontsize=9)
        if column == 0:
            fig.axes[0].set_ylabel("raw counts\n(one display range)", fontsize=9)
            fig.axes[1].set_ylabel("normalized\n(display 0 to 1)", fontsize=9)
    for row, (images, label) in enumerate(
        ((raw, "raw counts"), (normalized, "normalized intensity"))
    ):
        axis = fig.add_subplot(grid[row, 3])
        for colour, (repeat, values) in zip(COLOURS, images.items(), strict=True):
            top = np.percentile(np.concatenate([v.ravel() for v in images.values()]), 99.9)
            axis.hist(
                values.ravel(),
                bins=200,
                range=(values.min(), top),
                histtype="step",
                color=colour,
                linewidth=1.4,
                density=True,
                label=repeat,
            )
        axis.set_yscale("log"), axis.set_yticks([])
        axis.set_xlabel(label, fontsize=9), axis.tick_params(labelsize=8)
        axis.yaxis.set_label_position("right"), axis.set_ylabel("pixels (log)", fontsize=8)
        if row == 0:
            axis.legend(fontsize=8, frameon=False, title="biological repeat", title_fontsize=8)
    fig.suptitle(
        f"JUMP Target2, DMSO well E08, {TRUE_NAME} channel (C4): "
        "one field from each biological repeat\n"
        "raw counts (top) and normalized per biological repeat, percentile 1-99.8 (bottom)",
        fontsize=10,
        y=1.04,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100, bbox_inches="tight")
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
