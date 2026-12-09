"""Make docs/images/normalization_jump_repeats.png, the README "What can you use it for?" figure.

Input -> what normalization does (two scopes side by side) -> what you get. Real data: the
JUMP Target2 subset (cpg0016-jump, source_4), field f01 of DMSO well E08 and BI-2536 well D07
of plates BR00121438, BR00121430 and BR00121427 (biological repeats 2021_04_26, 2021_06_07 and
2021_07_26), with the
plane_histograms.parquet that morphobricks-preprocessing wrote for the 12 fields of the
end-to-end run of 8-9 Dec 2026, and the fields' published Cellpose cell masks. Parameters are
fitted with this library (percentile 1-99.8, pixels pooled) at scope biological_repeat and at
scope fov, and applied with Parameters.apply; the numbers printed are computed here from them.

Channel names: the run's description declared ["AGP", "DNA", "ER", "Mito", "RNA"], but the
files store DNA, ER, RNA, AGP, Mito (C0..C4). The figure shows plane C4 under its true stain,
Mito; the parameters are looked up, and their columns named, by the declared ID of that plane
("RNA"), which the figure renames to Mito.

Not part of the package and not run by the tests. Run from the repository root:

    PYTHONPATH=src python tools/figures/readme_figure.py IMAGES_ROOT MASKS_ROOT PLANE_HISTOGRAMS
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

PLANE, TRUE_NAME = 4, "Mito"  # C4 in the files (declared "RNA" in the run)
REPEATS = {"2021_04_26": "BR00121438", "2021_06_07": "BR00121430", "2021_07_26": "BR00121427"}
WELLS = {"DMSO": "E08", "BI-2536": "D07"}
MARKS = {"DMSO": ("o", "#1b6ca8"), "BI-2536": ("^", "#d1495b")}
CROP = (slice(340, 740), slice(340, 740))
STAGE = ("#1b6ca8", "#3a9d5d", "#b5520b")
OUT = Path("docs/images/normalization_jump_repeats.png")


def relative(condition: str, repeat: str) -> str:
    """Return the path of field f01 of one condition in one biological repeat."""
    plate, well = REPEATS[repeat], WELLS[condition]
    return f"{condition}/{repeat}/{well}/{plate}_{well}_f01.tif"


def fitted(records: list, scope: str) -> dict[str, object]:
    """Fit one set of parameters per group of the scope; key them by group name."""
    settings = NormalizationSettings(pooling="pixels", scope=scope)
    groups, _ = scope_groups(records, settings, repeat_groups=None)
    return {group_name(k): fit(rows, settings, group=group_name(k)) for k, rows in groups.items()}


def stage_title(fig: plt.Figure, x: float, number: int, text: str) -> None:
    """Write a numbered stage title in the stage colour."""
    fig.text(
        x,
        0.955,
        f"{number}  {text}",
        fontsize=15,
        fontweight="bold",
        color=STAGE[number - 1],
        va="center",
    )


def arrow(fig: plt.Figure, x0: float, x1: float, y: float = 0.5) -> None:
    """Draw a grey arrow between two stages."""
    fig.add_artist(
        matplotlib.patches.FancyArrowPatch(
            (x0, y),
            (x1, y),
            transform=fig.transFigure,
            color="#9a9a9a",
            mutation_scale=1.5,
            arrowstyle="simple,head_width=12,head_length=12",
        )
    )


def block(fig: plt.Figure, x: float, pictures: dict, means: dict, vmax: float, ylabel: str) -> None:
    """Draw the DMSO field of each repeat, then the mean in cells of both conditions per repeat."""
    for index, repeat in enumerate(REPEATS):
        axis = fig.add_axes((x + index * 0.07, 0.5, 0.064, 0.24))
        axis.imshow(pictures[repeat][CROP], cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        axis.set_xticks([]), axis.set_yticks([])
        axis.set_xlabel(f"DMSO\n{repeat}", fontsize=8.5, labelpad=2)
    axis = fig.add_axes((x + 0.03, 0.1, 0.17, 0.24))
    for position, repeat in enumerate(REPEATS):
        pair = [means[(condition, repeat)] for condition in MARKS]
        axis.plot([position, position], pair, color="#bbbbbb", linewidth=1.5, zorder=1)
        for condition, (marker, colour) in MARKS.items():
            axis.scatter(
                position,
                means[(condition, repeat)],
                marker=marker,
                color=colour,
                s=45,
                zorder=2,
                label=condition if position == 0 else None,
            )
    axis.set_xticks(range(len(REPEATS)), list(REPEATS), fontsize=8)
    axis.set_xlim(-0.5, len(REPEATS) - 0.5)
    axis.tick_params(axis="y", labelsize=8)
    axis.set_ylabel(ylabel, fontsize=9)
    axis.set_title("mean Mito in cells, field f01", fontsize=9)
    axis.legend(fontsize=8, frameon=False, loc="best", handletextpad=0.2)


def main() -> None:
    """Fit, apply and draw the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("images_root", type=Path)
    parser.add_argument("masks_root", type=Path, help="folder holding Cells/")
    parser.add_argument(
        "plane_histograms", type=Path, help="preprocessing's plane_histograms.parquet"
    )
    args = parser.parse_args()

    records = read_plane_histograms(args.plane_histograms)
    scopes = {
        "biological_repeat": fitted(records, "biological_repeat"),
        "fov": fitted(records, "fov"),
    }
    declared = next(iter(scopes["biological_repeat"].values())).channels[PLANE]
    raw, normalized = {}, {scope: {} for scope in scopes}
    raw_means, means = {}, {scope: {} for scope in scopes}
    for condition in MARKS:
        for repeat in REPEATS:
            path = relative(condition, repeat)
            plane = tifffile.imread(args.images_root / path)[PLANE]
            inside = tifffile.imread(args.masks_root / "Cells" / path) > 0
            raw_means[(condition, repeat)] = float(plane[inside].mean())
            if condition == "DMSO":
                raw[repeat] = plane.astype(np.float32)
            for scope, fits in scopes.items():
                values = fits[repeat if scope == "biological_repeat" else path].apply(
                    plane, channels=[declared]
                )
                means[scope][(condition, repeat)] = float(values[inside].mean())
                if condition == "DMSO":
                    normalized[scope][repeat] = values

    fig = plt.figure(figsize=(16, 6.6), dpi=90)
    stage_title(fig, 0.01, 1, "Input")
    stage_title(fig, 0.255, 2, "What normalization does: the scope decides")
    stage_title(fig, 0.745, 3, "What you get")
    fig.text(
        0.01,
        0.87,
        f"raw {TRUE_NAME} (C4), 3 biological repeats,\none display range",
        fontsize=10,
        va="top",
    )
    top = max(np.percentile(picture, 99.8) for picture in raw.values())
    block(fig, 0.01, raw, raw_means, top, "raw counts")
    notes = {
        "biological_repeat": (
            "per biological repeat (default)",
            "one fit per repeat, conditions pooled: each repeat on\n"
            "its own 0-1 range (its 1st to 99.8th percentile); keeps\n"
            "BI-2536 vs DMSO within a repeat (higher in all three)",
        ),
        "fov": (
            "per FOV",
            "one fit per image: removes every image-to-image\n"
            "difference, the condition included (here BI-2536\n"
            "is no longer higher in two of the three repeats)",
        ),
    }
    for column, scope in enumerate(scopes):
        x = 0.255 + 0.245 * column
        title, note = notes[scope]
        fig.text(
            x,
            0.885,
            f"scope = {scope}",
            fontsize=11,
            fontweight="bold",
            va="top",
            family="monospace",
        )
        fig.text(x, 0.845, title, fontsize=10, va="top")
        fig.text(x, 0.8, note, fontsize=8.5, va="top", color="#333333")
        block(fig, x, normalized[scope], means[scope], 1.0, "normalized")
    fig.text(
        0.255,
        0.012,
        "Also: scope plane (one Z/T plane) and patch; methods minmax, "
        "percentile (here, 1-99.8), zscore and robust_zscore",
        fontsize=9,
        color="#444444",
    )
    arrow(fig, 0.222, 0.25, 0.62)
    arrow(fig, 0.71, 0.74, 0.62)
    draw_output(fig, scopes["biological_repeat"], declared)
    fig.savefig(OUT, dpi=90)
    print(OUT, OUT.stat().st_size)


def draw_output(fig: plt.Figure, by_repeat: dict, declared: str) -> None:
    """Draw stage 3: the parameter columns of each repeat, and what they make comparable."""
    rows = []
    for group, parameters in sorted(by_repeat.items()):
        columns = parameters.to_columns()
        rows.append(
            [
                group,
                columns[f"Normalization_Offset_{declared}"],
                columns[f"Normalization_Scale_{declared}"],
            ]
        )
    axis = fig.add_axes((0.745, 0.45, 0.25, 0.3))
    axis.set_axis_off()
    table = axis.table(
        cellText=rows,
        colLabels=[
            "normalization_group",
            f"Normalization_Offset_{TRUE_NAME}",
            f"Normalization_Scale_{TRUE_NAME}",
        ],
        loc="upper center",
        cellLoc="center",
        colWidths=[0.3, 0.35, 0.35],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.8)
    for (line, _), cell in table.get_celld().items():
        if line == 0:
            cell.set_text_props(family="monospace", fontsize=7)
    fig.text(0.745, 0.865, "parameters per group, as columns", fontsize=11, fontweight="bold")
    fig.text(
        0.745,
        0.83,
        "read from preprocessing's plane_histograms.parquet;\n"
        "other bricks store them beside their features",
        fontsize=9,
        va="top",
    )
    fig.text(
        0.745,
        0.42,
        "pixels normalized with them\n"
        "(Parameters.apply), every repeat on the same\n"
        "0-1 range before a brick measures them\n\n"
        "plus warnings (Issue objects) and intensity\n"
        "checks that point at images or repeats that\n"
        "may have been stained or acquired differently",
        fontsize=10,
        va="top",
    )
    fig.text(
        0.745,
        0.035,
        "JUMP Target2: plates BR00121438, BR00121430,\n"
        "BR00121427; DMSO E08 and BI-2536 D07, field f01",
        fontsize=9,
        color="#555555",
    )


if __name__ == "__main__":
    main()
