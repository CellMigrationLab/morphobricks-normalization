"""``docs/usage.md`` works as written: its first analysis runs on a fixture (Spec ADR 0016 S2).

The block under ``<!-- usage: first-analysis -->`` reads ``plane_histograms.parquet`` from the
working folder. The test writes that table for two conditions whose biological repeats were
paired in the preprocessing brick under other folder names (review ce, blocker B1): ``ctrl/rep1``
with ``treated/experiment_23`` and ``ctrl/rep2`` with ``treated/experiment_24``, two images each,
one channel ``DNA``, and runs the block there unchanged. Pairing by folder name would make four
one-condition groups; the guide's confirmed pairing makes two groups of both conditions.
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


PAIRS = {("ctrl", "rep1"): "A", ("treated", "experiment_23"): "A"}
PAIRS |= {("ctrl", "rep2"): "B", ("treated", "experiment_24"): "B"}


def test_the_first_analysis_fits_each_confirmed_repeat_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(0)
    records = []
    for (condition, repeat), group in PAIRS.items():
        brightness = 1000 if group == "A" else 3000  # each group its own intensities
        for image in (1, 2):
            pixels = rng.integers(0, 4000, (64, 64), dtype=np.uint16) // 4 + brightness
            records.append(
                PlaneRecord(
                    f"my_experiment/{condition}/{repeat}/image_0{image}.tif",
                    condition,
                    repeat,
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
    assert namespace["repeat_groups"] == PAIRS  # the pairing the guide says to give
    assert [issue.code for issue in namespace["warnings"]] == ["biological_repeat_scope"]
    assert namespace["group_warnings"] == []  # every group holds both conditions
    assert list(namespace["groups"]) == [("A",), ("B",)]
    parameters = namespace["parameters"]
    assert list(parameters) == ["A", "B"]  # every group's parameters are kept, not the last
    for name, fitted in parameters.items():
        columns = fitted.to_columns()
        assert columns["normalization_scope"] == "biological_repeat"
        assert columns["normalization_group"] == name
        offset = float(columns["Normalization_Offset_DNA"])
        scale = float(columns["Normalization_Scale_DNA"])
        assert np.isfinite(offset) and scale > 0
    assert float(parameters["B"].to_columns()["Normalization_Offset_DNA"]) > float(
        parameters["A"].to_columns()["Normalization_Offset_DNA"]
    )  # fitted on their own group's pixels
    normalized = namespace["normalized"]
    assert normalized.dtype == np.float32 and normalized.shape == (64, 64)
    assert 0.0 < float(np.median(normalized)) < 1.0  # group A's pixels in group A's range


def test_pairing_by_folder_name_would_split_the_confirmed_groups() -> None:
    """Why the guide gives ``repeat_groups``: ``None`` pairs by folder name (contract §4.2)."""
    from morphobricks_normalization import NormalizationSettings, scope_groups

    records = [
        PlaneRecord(
            f"e/{c}/{r}/i.tif",
            c,
            r,
            "single",
            [compute_plane_histogram(np.ones((4, 4)))],
            position_id="i",
            channels=("DNA",),
        )
        for c, r in PAIRS
    ]
    groups, issues = scope_groups(records, NormalizationSettings(), repeat_groups=None)
    assert len(groups) == 4  # one condition each: not the confirmed design
    assert {issue.code for issue in issues} == {"repeat_missing_conditions"}


def test_the_guide_installs_preprocessing_before_the_block_that_imports_it() -> None:
    """The install command of the guide installs this package alone (first user, v0.13.0)."""
    text = USAGE.read_text(encoding="utf-8")
    before = text[: text.index("from morphobricks_preprocessing import")]
    command = re.search(
        r'pip install "morphobricks-preprocessing @ git\+https://\S+@v[\d.]+"', before
    )
    assert command, "the command that installs morphobricks-preprocessing comes first"
    assert "does not install" in before
    assert "morphobricks_preprocessing" not in first_analysis()  # it works without it
