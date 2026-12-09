"""Make docs/images/normalization_jump_repeats.png, the README "What can you use it for?" figure.

Input (whole fields or CellPatcher patches) -> the recipes (methods) -> the scopes (which pixels
share one fit) -> what you get (parameters per group and normalized pixels). Labels only; the
README caption carries the rest.

Real data: the JUMP Target2 subset (cpg0016-jump, source_4), field f01 of DMSO well E08 and
BI-2536 well D07 of plates BR00121438, BR00121430 and BR00121427 (biological repeats
2021_04_26, 2021_06_07 and 2021_07_26); the plane_histograms.parquet that
morphobricks-preprocessing wrote for the 12 fields of the end-to-end run of 8-9 Dec 2026; and
the patches.csv tables CellPatcher wrote for that run in cell and grid mode. Every parameter
is fitted with this library and applied with Parameters.apply.

Channel names: the run's description declared ["AGP", "DNA", "ER", "Mito", "RNA"], but the
files store DNA, ER, RNA, AGP, Mito (C0..C4). The figure shows plane C4 (true stain Mito); its
parameters are looked up by the declared ID of that plane ("RNA").

Not part of the package and not run by the tests. Run from the repository root:

    PYTHONPATH=src python tools/figures/readme_figure.py IMAGES_ROOT PLANE_HISTOGRAMS \
        CELL_PATCHES_CSV GRID_PATCHES_CSV
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from morphobricks_normalization import (
    NormalizationSettings,
    fit,
    group_name,
    read_plane_histograms,
    scope_groups,
)

PLANE = 4  # C4 in the files: Mito (declared "RNA" in the run)
REPEATS = {"2021_04_26": "BR00121438", "2021_06_07": "BR00121430", "2021_07_26": "BR00121427"}
WELLS = {"DMSO": "E08", "BI-2536": "D07"}
FIRST = "2021_04_26"
METHODS = ("minmax", "percentile", "zscore", "robust_zscore")
WIDTH, HEIGHT = 16, 5.4
OUT = Path("docs/images/normalization_jump_repeats.png")


def relative(condition: str, repeat: str) -> str:
    """Return the path of field f01 of one condition in one biological repeat."""
    plate, well = REPEATS[repeat], WELLS[condition]
    return f"{condition}/{repeat}/{well}/{plate}_{well}_f01.tif"


def fitted(records: list, method: str) -> dict[str, object]:
    """Fit one set of parameters per biological repeat; key them by group name."""
    settings = NormalizationSettings(pooling="pixels", scope="biological_repeat", method=method)
    groups, _ = scope_groups(records, settings, repeat_groups=None)
    return {group_name(k): fit(rows, settings, group=group_name(k)) for k, rows in groups.items()}


def patch_boxes(table: Path, position: str) -> list[tuple[int, int, int, int]]:
    """Return (y0, y1, x0, x1) of every patch CellPatcher made in one field."""
    with table.open(newline="") as handle:
        return [
            (int(row["y0"]), int(row["y1"]), int(row["x0"]), int(row["x1"]))
            for row in csv.DictReader(handle)
            if row["position_id"] == position
        ]


# --- shared look of the six MorphoBricks README figures (same block in each script) ---
INK, MUTED, RULE = "#191919", "#666666", "#d9d9d9"
STAGES = {"input": "#257de0", "does": "#6a4ce2", "output": "#f47230"}
OVERLAY = ("#f2a600", "#ee7fac", "#00b894", "#257de0")  # yellow, magenta, aqua, blue
CONDITION = {"DMSO": "#257de0", "BI-2536": "#f47230"}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def stage(fig: plt.Figure, x: float, text: str, kind: str, y: float = 0.93) -> None:
    """Write a stage title (Input, what the brick does, Output) in its stage colour."""
    fig.text(x, y, text, fontsize=17, fontweight="bold", color=STAGES[kind])


def label(fig: plt.Figure, x: float, y: float, text: str, **style: object) -> None:
    """Write a short panel label."""
    fig.text(x, y, text, fontsize=style.pop("fontsize", 11), color=style.pop("color", INK), **style)


def arrow(fig: plt.Figure, x0: float, x1: float, y: float, colour: str = "#b5b5b5") -> None:
    """Draw the one arrow style of the set, in figure coordinates."""
    fig.add_artist(
        FancyArrowPatch(
            (x0, y),
            (x1, y),
            transform=fig.transFigure,
            color=colour,
            mutation_scale=1.4,
            arrowstyle="simple,head_width=11,head_length=11,tail_width=3.5",
        )
    )


def card(fig: plt.Figure, box: tuple, colour: str, fill: bool = True, width: float = 1.6) -> None:
    """Draw a rounded card (a box around a panel or a group), in figure coordinates."""
    x, y, w, h = box
    fig.add_artist(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.003,rounding_size=0.008",
            transform=fig.transFigure,
            facecolor=colour + "14" if fill else "none",
            edgecolor=colour,
            linewidth=width,
            zorder=0,
        )
    )


def picture(
    fig: plt.Figure,
    box: tuple,
    pixels: np.ndarray,
    vmax: float | None = None,
    text: str = "",
    cmap: str = "gray",
) -> plt.Axes:
    """Draw one image without ticks or frame, with an optional short label underneath."""
    axis = fig.add_axes(box)
    axis.imshow(pixels, cmap=cmap, vmin=0 if vmax is not None else None, vmax=vmax)
    axis.set_axis_off()
    if text:
        axis.text(0.5, -0.04, text, transform=axis.transAxes, ha="center", va="top", fontsize=10)
    return axis


def outline(axis: plt.Axes, rectangles: list, colour: str, width: float = 0.9) -> None:
    """Outline rectangles given as (y0, y1, x0, x1) on an image axis."""
    for y0, y1, x0, x1 in rectangles:
        axis.add_patch(
            Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=colour, linewidth=width)
        )


# --- end of the shared look ---


def tall(width: float) -> float:
    """Return the figure-height fraction that makes an axis of this width square."""
    return width * WIDTH / HEIGHT


def draw_input(fig: plt.Figure, plane: np.ndarray, vmax: float, cells: list, grid: list) -> None:
    """Draw the input: a whole field, and the same field cut into CellPatcher patches."""
    stage(fig, 0.015, "Input", "input")
    picture(fig, (0.015, 0.52, 0.1, tall(0.1)), plane, vmax, "FOV")
    axis = picture(fig, (0.015, 0.08, 0.1, tall(0.1)), plane, vmax, "patches")
    outline(axis, grid, OVERLAY[2], 0.7)
    outline(axis, cells[::4], OVERLAY[0], 1.0)


def draw_recipes(fig: plt.Figure, plane: np.ndarray, by_method: dict, declared: str) -> None:
    """Draw the recipes: the same field rescaled by each method, as histograms."""
    stage(fig, 0.175, "Recipes", "does")
    for index, method in enumerate(METHODS):
        values = by_method[method][FIRST].apply(plane, channels=[declared]).ravel()
        x, y = 0.18 + (index % 2) * 0.125, 0.52 - (index // 2) * 0.43
        axis = fig.add_axes((x, y, 0.1, 0.25))
        low, high = np.percentile(values, [0.05, 99.9])
        axis.hist(values, bins=60, range=(low, high), color=STAGES["does"], rwidth=0.85)
        axis.set_yticks([])
        axis.spines["left"].set_visible(False)
        axis.tick_params(labelsize=9)
        axis.locator_params(axis="x", nbins=3)
        axis.set_title(method, fontsize=11)


def draw_scopes(fig: plt.Figure, planes: dict, vmax: float, cells: list) -> None:
    """Draw the scopes: which images share one fit, each group in its own card."""
    stage(fig, 0.455, "Scopes", "does")
    size, gap = 0.05, 0.008
    fields = [(repeat, condition) for repeat in list(REPEATS)[:2] for condition in WELLS]
    for column, scope in enumerate(("biological repeat", "FOV")):
        x0 = 0.46 + column * 0.14
        label(fig, x0, 0.81, scope)
        for index, (repeat, condition) in enumerate(fields):
            x, y = x0 + (index % 2) * (size + gap), 0.6 - (index // 2) * 0.2
            picture(fig, (x, y, size, tall(size)), planes[(condition, repeat)], vmax)
            if column == 1:
                card(fig, (x, y, size, tall(size)), OVERLAY[index], fill=False, width=2.2)
            elif index % 2 == 0:
                card(fig, (x, y, 2 * size + gap, tall(size)), OVERLAY[index // 2], False, 2.2)
    plane = planes[("DMSO", FIRST)]
    label(fig, 0.46, 0.35, "plane")
    picture(fig, (0.46, 0.08, 0.08, tall(0.08)), plane, vmax)
    card(fig, (0.46, 0.08, 0.08, tall(0.08)), OVERLAY[0], fill=False, width=2.2)
    label(fig, 0.6, 0.35, "patch")
    axis = picture(fig, (0.6, 0.08, 0.08, tall(0.08)), plane, vmax)
    for index, rectangle in enumerate(cells[::9]):
        outline(axis, [rectangle], OVERLAY[index % len(OVERLAY)], 1.5)


def draw_output(fig: plt.Figure, normalized: np.ndarray, by_repeat: dict, declared: str) -> None:
    """Draw the output: parameters per repeat, and the normalized field."""
    stage(fig, 0.775, "Output", "output")
    rows = []
    for index, (_, parameters) in enumerate(sorted(by_repeat.items())):
        columns = parameters.to_columns()
        offset = columns[f"Normalization_Offset_{declared}"]
        scale = columns[f"Normalization_Scale_{declared}"]
        rows.append([f"repeat {index + 1}", f"{float(offset):.0f}", f"{float(scale):.0f}"])
    axis = fig.add_axes((0.78, 0.5, 0.2, 0.32))
    axis.set_axis_off()
    table = axis.table(
        cellText=rows, colLabels=["", "offset", "scale"], loc="upper center", cellLoc="center"
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    table.scale(1, 2.0)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor(RULE)
        if row == 0:
            cell.set_text_props(color=MUTED)
    picture(fig, (0.83, 0.08, 0.1, tall(0.1)), normalized, 1.0, "normalized")


def main() -> None:
    """Fit, apply and draw the figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("images_root", type=Path)
    parser.add_argument("plane_histograms", type=Path, help="preprocessing's parquet table")
    parser.add_argument("cell_patches", type=Path, help="CellPatcher patches.csv, cell mode")
    parser.add_argument("grid_patches", type=Path, help="CellPatcher patches.csv, grid mode")
    args = parser.parse_args()

    records = read_plane_histograms(args.plane_histograms)
    by_method = {method: fitted(records, method) for method in METHODS}
    declared = by_method["percentile"][FIRST].channels[PLANE]
    planes = {
        (condition, repeat): tifffile.imread(args.images_root / relative(condition, repeat))[PLANE]
        for condition in WELLS
        for repeat in REPEATS
    }
    plane = planes[("DMSO", FIRST)]
    vmax = float(np.percentile(plane, 99.8))
    position = Path(relative("DMSO", FIRST)).stem
    cells = patch_boxes(args.cell_patches, position)
    grid = patch_boxes(args.grid_patches, position)

    fig = plt.figure(figsize=(WIDTH, HEIGHT), dpi=90)
    draw_input(fig, plane, vmax, cells, grid)
    draw_recipes(fig, plane, by_method, declared)
    draw_scopes(fig, planes, vmax, cells)
    normalized = by_method["percentile"][FIRST].apply(plane, channels=[declared])
    draw_output(fig, normalized, by_method["percentile"], declared)
    arrow(fig, 0.125, 0.168, 0.45)
    arrow(fig, 0.725, 0.768, 0.45)
    fig.add_artist(Line2D([0.44, 0.44], [0.05, 0.86], transform=fig.transFigure, color=RULE))
    fig.savefig(OUT, dpi=90)
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
