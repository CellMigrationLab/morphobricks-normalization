"""Channel IDs follow the Spec's whole rule; plane IDs have one encoding (#122).

The channel-ID check was the Token expression only, so ``NA``, ``nan``, ``cell`` and ``Z`` were
accepted, and a column such as ``Histogram_*_NA`` reads back as missing. The Spec's rule for a
channel ID (experiment-v1 §3.2, vendored in ``tests/spec_fixtures`` at MorphoBricks-Spec
``1167108``) is Label + Token + the reserved list; the lists here are read from that copy, so they
are the Spec's exactly.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

from morphobricks_normalization import (
    PlaneRecord,
    check_channel_id,
    check_channel_ids,
    compute_plane_histogram,
    make_plane_id,
    parse_plane_id,
)
from morphobricks_normalization.channels import MISSING_VALUE_WORDS, RESERVED_IDS

SPEC = Path(__file__).parent / "spec_fixtures"
FIXTURES = SPEC / "fixtures"


def spec_section_3_2() -> str:
    text = (SPEC / "docs" / "experiment-v1.md").read_text(encoding="utf-8")
    return text[text.index("### 3.2 Rule sets") : text.index("- **Object set**")]


def test_the_reserved_list_is_the_specs_exactly():
    section = spec_section_3_2()
    table = section[section.index("| Names | Source |") :]
    names = [
        name
        for line in (line.strip() for line in table.splitlines()[2:])
        if line.startswith("|")
        for name in re.findall(r"`([^`]+)`", line.split("|")[1])
    ]
    assert tuple(names) == RESERVED_IDS


def test_the_missing_value_words_are_the_label_rules_exactly():
    section = spec_section_3_2()
    label = section[section.index("- **Label**") : section.index("- **Token**")]
    listed = label[label.index("not `") : label.index("in any")]
    words = ["" if word == '""' else word for word in re.findall(r"`([^`]*)`", listed)]
    assert tuple(word.casefold() for word in words) == MISSING_VALUE_WORDS


def casings(name):
    return sorted({name, name.upper(), name.lower(), name.title(), name[:1].upper() + name[1:]})


@pytest.mark.parametrize("name", [c for n in RESERVED_IDS for c in casings(n)])
def test_reserved_names_are_refused_in_any_case(name):
    with pytest.raises(ValueError, match="is a reserved name, not a channel ID") as refused:
        check_channel_id(name, "Plane a.tif::z=0,t=0")
    message = str(refused.value)
    assert message.startswith(f"Plane a.tif::z=0,t=0: {name!r}")
    assert ", ".join(RESERVED_IDS) in message and "E_ID_RESERVED" in message


@pytest.mark.parametrize("name", ["NA", "na", "Na", "nan", "NaN", "NAN", "none", "None", "NULL"])
def test_missing_value_words_are_refused_in_any_case(name):
    with pytest.raises(ValueError, match="for a missing value") as refused:
        check_channel_id(name)
    assert str(refused.value).startswith(f"{name!r} is not a channel ID") and "E_ID_TEXT" in str(
        refused.value
    )


@pytest.mark.parametrize(
    "name",
    # Spec v32 and v37 near misses, the RGB IDs, and IDs that only contain a reserved word.
    ["c1", "t0", "z2", "label", "Ringer", "label2", "R", "G", "B", "NA_488", "Cells", "DNA"],
)
def test_names_next_to_the_lists_stay_channel_ids(name):
    assert check_channel_id(name) == name


def test_every_check_of_channel_ids_applies_the_rule():
    with pytest.raises(ValueError, match="reserved name"):
        check_channel_ids(["DNA", "Z"], "fit")
    histogram = compute_plane_histogram(np.arange(4, dtype="uint8"))
    with pytest.raises(ValueError, match="for a missing value"):
        PlaneRecord("c/r/a.tif", "c", "r", "single", histogram, position_id="p", channels=("NA",))


def fixture_channel_ids(path):
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    used = data.get("used_ids", {}).get("channels", [])
    return [*data.get("channels", {}), *used]


@pytest.mark.parametrize("path", sorted((FIXTURES / "valid").glob("*.toml")), ids=lambda p: p.stem)
def test_every_channel_id_of_the_specs_valid_descriptions_is_accepted(path):
    for channel in fixture_channel_ids(path):
        assert check_channel_id(channel) == channel


@pytest.mark.parametrize(
    "stem",
    [
        "i54_channel_id_missing_text",
        "i61_channel_id_reserved",
        "i107_channel_id_reserved_column",
        "i108_channel_id_reserved_casefold",
        "i135_used_id_channel_reserved",
    ],
)
def test_the_specs_reserved_and_missing_channel_ids_are_refused(stem):
    refused = []
    for channel in fixture_channel_ids(FIXTURES / "invalid" / f"{stem}.toml"):
        try:
            check_channel_id(channel)
        except ValueError:
            refused.append(channel)
    assert refused


@pytest.mark.parametrize(
    ("path", "z", "t", "text"),
    [
        ("control/img.tif", 0, 0, "control/img.tif::z=0,t=0"),
        ("c/r/a b.tif", 12, 3, "c/r/a b.tif::z=12,t=3"),
        ("odd::name.tif", 1, 0, "odd::name.tif::z=1,t=0"),  # the last "::" separates
        ("img.tif", None, None, "img.tif::z=0,t=0"),  # an axis the image lacks is 0
    ],
)
def test_parse_plane_id_is_the_inverse_of_make_plane_id(path, z, t, text):
    assert make_plane_id(path, z=z, t=t) == text
    parsed = parse_plane_id(text)
    assert parsed == (path, z or 0, t or 0)
    assert make_plane_id(parsed[0], z=parsed[1], t=parsed[2]) == text


@pytest.mark.parametrize(
    "text",
    [
        "img.tif",
        "img.tif::z=0",
        "img.tif::t=0,z=0",
        "img.tif::z=0,t=0,c=1",
        "::z=0,t=0",
        "img.tif::z=01,t=0",
        "img.tif::z=-1,t=0",
        "img.tif::z=0,t=0 ",
        "img.tif:z=0,t=0",
        None,
        3,
    ],
)
def test_parse_plane_id_refuses_any_other_text(text):
    with pytest.raises(ValueError, match="is not a plane_id"):
        parse_plane_id(text)


def test_a_records_plane_id_parses_back_to_its_path_and_coordinates():
    histogram = compute_plane_histogram(np.arange(4, dtype="uint8"))
    record = PlaneRecord(
        "c/r/a.tif", "c", "r", "single", histogram, z=2, t=5, position_id="p", channels=("DNA",)
    )
    assert parse_plane_id(record.plane_id) == ("c/r/a.tif", 2, 5)
