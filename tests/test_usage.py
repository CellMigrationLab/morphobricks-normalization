"""``docs/usage.md`` works as written: its first analysis runs on a fixture (Spec ADR 0016 S2).

The block under ``<!-- usage: first-analysis -->`` reads ``plane_histograms.parquet`` from the
working folder. The test writes that table for two conditions of one biological repeat, two
images each, one channel ``DNA``, and runs the block there unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from morphobricks_normalization import PlaneRecord, compute_plane_histogram, write_plane_histograms

USAGE = Path(__file__).resolve().parents[1] / "docs" / "usage.md"
MARKER = "<!-- usage: first-analysis -->"


def first_analysis() -> str:
    """Return the code of the marked block of ``docs/usage.md``."""
    text = USAGE.read_text(encoding="utf-8")
    found = re.search(re.escape(MARKER) + r"\n```python\n(.*?)```", text, re.S)
    assert found, f"no python block directly under {MARKER}"
    return found.group(1)


def test_the_first_analysis_fits_each_biological_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    records = []
    for condition in ("ctrl", "treated"):
        for image in (1, 2):
            pixels = rng.integers(0, 4000, (64, 64), dtype=np.uint16)
            records.append(
                PlaneRecord(
                    f"my_experiment/{condition}/repeat_1/image_0{image}.tif",
                    condition,
                    "repeat_1",
                    "single",
                    [compute_plane_histogram(pixels)],
                    position_id=f"image_0{image}",
                    channels=("DNA",),
                )
            )
    write_plane_histograms(records, tmp_path / "plane_histograms.parquet", channel_ids=("DNA",))
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    code = compile(first_analysis(), "docs/usage.md first analysis", "exec")
    exec(code, namespace)  # noqa: S102
    assert [issue.code for issue in namespace["warnings"]] == ["biological_repeat_scope"]
    assert namespace["group_warnings"] == []
    assert list(namespace["groups"]) == [("repeat_1",)]
    columns = namespace["columns"]
    assert columns["normalization_scope"] == "biological_repeat"
    assert columns["normalization_group"] == "repeat_1"
    assert {"Normalization_Offset_DNA", "Normalization_Scale_DNA"} <= set(columns)
