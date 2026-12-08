"""The before/after ledger of the intensity checks (tools/intensity_ledger.py, L39)."""

import json

from intensity_ledger import compare, designed


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_compare_names_every_removed_added_and_reworded_issue(tmp_path):
    flag = {"code": "repeat_intensity_shift", "items": ["c/r0"], "channel": "C0", "message": "a"}
    note = {**flag, "code": "repeat_shift_not_assessable", "message": "b"}
    twin = {**flag, "message": "a2"}  # the same code, items and channel: kept apart by order
    _write(tmp_path / "before.jsonl", [{"experiment": "x", "issues": [flag, twin]}])
    _write(
        tmp_path / "after.jsonl", [{"experiment": "x", "issues": [{**flag, "message": "c"}, note]}]
    )
    lines = list(compare(tmp_path / "before.jsonl", tmp_path / "after.jsonl"))
    assert any(line.startswith("x: removed repeat_intensity_shift") for line in lines)
    assert any(line.startswith("x: added repeat_shift_not_assessable") for line in lines)
    assert any(line.startswith("x: reworded repeat_intensity_shift") for line in lines)


def test_identical_ledgers_differ_nowhere(tmp_path):
    rows = [{"experiment": "x", "issues": []}]
    _write(tmp_path / "a.jsonl", rows)
    _write(tmp_path / "b.jsonl", rows)
    assert list(compare(tmp_path / "a.jsonl", tmp_path / "b.jsonl")) == []


def test_the_designed_experiments_cover_the_l39_edges():
    names = [case[0] for case in designed()]
    for edge in (
        "exact-0.1-uneven-counts/16",
        "repeat-distance-overflow",
        "repeat-distance-ratio-overflow",
        "image-spread-overflow",
        "repeat-tiny-spread",  # ChatGPT bt B1
        "image-tiny-spread",
        "repeat-gap-overflow-beside-a-shift",
        "equal-huge-repeats/4",
        "image-among-equal-huge",
    ):
        assert edge in names
    assert len(names) == len(set(names))
