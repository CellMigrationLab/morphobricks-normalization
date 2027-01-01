"""Write ``docs/output-tables.md``: every column of the tables the package writes.

The column names come from the code (``table_format`` and ``parameters``); the meaning and
unit of each are written here. A column without them stops the page, and the tests fail when
the page is out of date.

Usage: ``python tools/output_tables.py``.
"""

from __future__ import annotations

from pathlib import Path

from morphobricks_normalization import parameters, table_format

PAGE = Path(__file__).resolve().parents[1] / "docs" / "output-tables.md"

# Column, or column without the channel ID -> (meaning, unit).
PLANES = {
    "position_id": ("Position of the image in its technical repeat", "text"),
    "image_file": ("File name of the image", "text"),
    "z": ("Z plane, from 0", "index"),
    "t": ("Time point, from 0", "index"),
    "condition": ("Condition (folder name)", "text"),
    "biological_repeat": ("Biological repeat (folder name; `single` if none)", "text"),
    "technical_repeat": ("Technical repeat (folder name; `single` if none)", "text"),
    "source_relative_path": ("Path of the image in the experiment folder", "text"),
    "plane_id": ("Path, Z and time point of the plane", "text"),
    "dtype": ("Pixel type, for example `uint16`", "text"),
    "bit_depth": ("Bits the pixel type stores", "bits"),
    "channel_count": ("Channels of the image", "count"),
    "total_pixel_count": ("Pixels of one channel of the plane", "count"),
    "bin_count": ("Bins of each histogram", "count"),
    "schema_version": ("Version of this table layout", "number"),
    "channels": ("IDs of the channels of the image, in image order, `;` between them", "text"),
    "Intensity_MinIntensity": ("Lowest pixel value", "pixel value"),
    "Intensity_MaxIntensity": ("Highest pixel value", "pixel value"),
    "Histogram_ValidPixelCount": ("Pixels that are numbers (not NaN or infinite)", "count"),
    "Histogram_BinningMin": ("Lowest value the bins cover", "pixel value"),
    "Histogram_BinningMax": ("Highest value the bins cover", "pixel value"),
    "Histogram_UnderflowCount": ("Pixels below the bins", "count"),
    "Histogram_UnderflowMean": ("Mean of the pixels below the bins", "pixel value"),
    "Histogram_UnderflowStd": ("Standard deviation of the pixels below the bins", "pixel value"),
    "Histogram_OverflowCount": ("Pixels above the bins", "count"),
    "Histogram_OverflowMean": ("Mean of the pixels above the bins", "pixel value"),
    "Histogram_OverflowStd": ("Standard deviation of the pixels above the bins", "pixel value"),
    "Histogram_Bins": ("Numbers of the bins that hold pixels, from 0", "index"),
    "Histogram_Counts": ("Pixels in each of those bins", "count"),
}
PARAMETERS = {
    "normalization_method": ("Method, with its percentiles", "text"),
    "normalization_scope": ("Which images share one scaling", "text"),
    "normalization_group": ("Name of the images that share this row's scaling", "text"),
    "normalization_exact": (
        "`false` if computed from binned values, so slightly rounded",
        "true/false",
    ),
    "normalization_parameters_version": ("Version of these columns", "number"),
    "Normalization_Offset": ("Value subtracted from every pixel of the channel", "pixel value"),
    "Normalization_Scale": ("Value the result is divided by", "pixel value"),
}


def _row(column: str, meaning: str, unit: str) -> str:
    """Return one table row; a column without a meaning or a unit is refused."""
    if not meaning.strip() or not unit.strip():
        raise ValueError(f"Column {column} has no meaning or no unit.")
    return f"| `{column}` | {meaning} | {unit} |"


def _table(columns: list[str], meanings: dict[str, tuple[str, str]]) -> str:
    """Return the Markdown table of ``columns``; ``<ID>`` stands for a channel ID."""
    rows = [_row(name, *meanings[name.removesuffix("_<ID>")]) for name in columns]
    return "\n".join(["| Column | Meaning | Unit |", "|---|---|---|", *rows])


def page() -> str:
    """Return the text of the page."""
    planes = [
        *table_format.METADATA_COLUMNS,
        table_format.CHANNELS_COLUMN,
        *table_format.channel_columns("<ID>"),
    ]
    scaling = [
        *parameters.COLUMNS,
        parameters.offset_column("<ID>"),
        parameters.scale_column("<ID>"),
    ]
    return f"""# Output tables

<!-- Made by tools/output_tables.py; do not edit by hand. -->

Every column of the two tables this library makes. `<ID>` is a channel ID, for example `DNA`: one
column per channel. "Pixel value" is the grey level stored in your image. Scaled pixels have no
unit.

## `{table_format.OUTPUT_FILENAME}`

Written by morphobricks-preprocessing with this library. One row per plane (one image at one Z and
time point); `plane_id` identifies it. A channel the image does not have is empty.
[Exact rules](advanced/contract.md#62-plane_histogramsparquet-schema-version-6).

{_table(planes, PLANES)}

## Offsets and scales

The columns of `Parameters.to_columns()`: one row per group that shares a scaling, identified by
`normalization_group`. Your code chooses the file (the [guide](usage.md#your-first-analysis) writes
`normalization_parameters.csv`); CellPatcher puts the same columns in its `patches.csv`.

{_table(scaling, PARAMETERS)}

To join a row to the planes of the first table: at scope `fov`, `normalization_group` is
`source_relative_path`; at `plane`, it is `plane_id`; at `biological_repeat`, it is the repeat
group of the plane's `condition` and `biological_repeat`, which preprocessing records, not this
table. With `per_time_point`, `::t=` and the time point follow the name.
"""


if __name__ == "__main__":
    PAGE.write_text(page(), encoding="utf-8")
