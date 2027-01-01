"""``docs/output-tables.md`` names every column the package writes, each with meaning and unit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet
import pytest

import morphobricks_normalization as mn
import output_tables


def test_the_page_is_up_to_date() -> None:
    written = output_tables.PAGE.read_text(encoding="utf-8")
    assert written == output_tables.page(), "run: python tools/output_tables.py"


def test_the_page_names_the_columns_of_the_written_tables(tmp_path: Path) -> None:
    pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
    record = mn.PlaneRecord(
        "ctrl/rep1/a.tif",
        "ctrl",
        "rep1",
        "single",
        [mn.compute_plane_histogram(pixels)],
        position_id="a",
        channels=("DNA",),
    )
    path = tmp_path / "plane_histograms.parquet"
    mn.write_plane_histograms([record], path, channel_ids=["DNA"])
    parameters = mn.fit(pixels, mn.NormalizationSettings(scope="fov"), channels=["DNA"])
    written = [*pyarrow.parquet.read_schema(path).names, *parameters.to_columns()]
    page = output_tables.page()
    rows = [line.split("|") for line in page.splitlines() if line.startswith("| `")]
    assert [row[1].strip().strip("`").replace("<ID>", "DNA") for row in rows] == written
    assert all(row[2].strip() and row[3].strip() for row in rows)


def test_a_new_writer_needs_its_table_on_the_page() -> None:
    assert [name for name in mn.__all__ if name.startswith("write_")] == ["write_plane_histograms"]


def test_a_column_without_a_meaning_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(output_tables.PARAMETERS, "normalization_group", ("", "text"))
    with pytest.raises(ValueError, match="normalization_group"):
        output_tables.page()
