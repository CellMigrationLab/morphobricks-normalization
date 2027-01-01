"""``docs/usage.md`` works as written: its first analysis runs on a fixture (Spec ADR 0016 S2).

The block under ``<!-- usage: first-analysis -->`` opens a preprocessing run with ``RunInputs``,
which this package does not install. The test stands in for it with the five members the block
uses, for two conditions whose biological repeats were paired in the preprocessing brick under
other folder names (review ce, blocker B1): ``ctrl/rep1`` with ``treated/experiment_23`` and
``ctrl/rep2`` with ``treated/experiment_24``, two images each, one channel ``DNA``, and runs the
block unchanged. Pairing by folder name would make four one-condition groups; the confirmed
pairing makes two groups of both conditions.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from morphobricks_normalization import Parameters, PlaneRecord, compute_plane_histogram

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


def paired_run() -> SimpleNamespace:
    """Return a stand-in for ``RunInputs.open(...)``: the run described above."""
    rng = np.random.default_rng(0)
    records, fovs, planes = [], [], {}
    for (condition, repeat), group in PAIRS.items():
        brightness = 1000 if group == "A" else 3000  # each group its own intensities
        for image in ("image_01", "image_02"):
            path = f"my_experiment/{condition}/{repeat}/{image}.tif"
            planes[path] = rng.integers(0, 1000, (1, 64, 64), dtype=np.uint16) + brightness
            histogram = compute_plane_histogram(planes[path][0])
            records.append(
                PlaneRecord(
                    path,
                    condition,
                    repeat,
                    "single",
                    [histogram],
                    position_id=image,
                    channels=("DNA",),
                )
            )
            key = (condition, repeat, "single", image)
            fovs.append(SimpleNamespace(key=key, relative_path=path, channel_ids=("DNA",)))
    return SimpleNamespace(
        repeat_groups=lambda: SimpleNamespace(groups=PAIRS),
        histograms=lambda: tuple(records),
        fovs=lambda: tuple(fovs),
        read_plane=lambda fov: planes[fov.relative_path],
    )


def test_the_first_analysis_fits_each_confirmed_repeat_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preprocessing = ModuleType("morphobricks_preprocessing")
    preprocessing.RunInputs = SimpleNamespace(open=lambda folder: paired_run())
    monkeypatch.setitem(sys.modules, "morphobricks_preprocessing", preprocessing)
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    code = compile(first_analysis(), "docs/usage.md first analysis", "exec")
    exec(code, namespace)  # noqa: S102
    assert namespace["repeat_groups"] == PAIRS  # the run's pairing, never written over
    assert [issue.code for issue in namespace["warnings"]] == ["biological_repeat_scope"]
    assert namespace["group_warnings"] == []  # every group holds both conditions
    assert list(namespace["groups"]) == [("A",), ("B",)]
    parameters = namespace["parameters"]
    assert list(parameters) == ["A", "B"]  # every group's parameters are kept, not the last
    assert parameters["B"].offset[0] > parameters["A"].offset[0]  # each from its own pixels
    normalized = namespace["normalized"]
    assert normalized.dtype == np.float32 and normalized.shape == (1, 64, 64)
    assert 0.0 < float(np.median(normalized)) < 1.0  # group A's pixels in group A's range
    settings = namespace["settings"]
    with (tmp_path / "normalization_parameters.csv").open(newline="") as file:
        saved = [Parameters.from_columns(row, settings) for row in csv.DictReader(file)]
    assert [(p.group, p.offset, p.scale) for p in saved] == [
        (p.group, p.offset, p.scale) for p in parameters.values()
    ]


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
    """This package does not install the program that wrote the run (first user, v0.13.0)."""
    text = USAGE.read_text(encoding="utf-8")
    before = text[: text.index("from morphobricks_preprocessing import")]
    assert re.search(
        r'pip install "morphobricks-preprocessing @ git\+https://\S+@v[\w.]+"', before
    ), "the command that installs morphobricks-preprocessing comes first"
