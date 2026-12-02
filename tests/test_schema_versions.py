"""Tables of earlier schema versions are refused by the version-6 reader (ADR 0008 PQ7).

A table is recomputed, never converted: the reader names version 6, plane_histograms.parquet
and the fix. A ``plane_histograms.csv`` (versions 1 to 5) is refused by the ``schema_version``
of its first row, read with the header and nothing more; a Parquet table holding an earlier
version in any row is refused the same way.
"""

import csv
import re

import numpy as np
import pytest

from morphobricks_normalization import (
    PlaneHistogramsError,
    PlaneRecord,
    compute_plane_histogram,
    parquet_io,
    read_plane_histograms,
    write_plane_histograms,
)
from table_edit import edit_table

C0 = ("C0",)
WHAT = {
    "5": "one text column per histogram bin in plane_histograms.csv",
    "4": "its channels named by their index in the image (C0, C1, ...)",
    "3": "its channels named by index and without the underflow and overflow columns",
    "2": "one row per channel",
    "1": "one row per channel",
}


def message(path, version):
    return (
        f"{path}: This plane-histogram table was written with schema version {version}, "
        f"{WHAT[version]}. This version reads schema version 6 only (plane_histograms.parquet, "
        "one Parquet table); old tables are not converted. Run the preprocessing brick again on "
        "this experiment: it recomputes the table as plane_histograms.parquet (schema version 6)."
    )


def csv_table(path, header, row):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([header, row])
    return path


@pytest.mark.parametrize("version", ["5", "4", "3", "2", "1"])
def test_an_earlier_csv_table_is_refused_by_its_version_value(tmp_path, version):
    path = csv_table(
        tmp_path / "plane_histograms.csv",
        ["image_file", "c", "dtype", "schema_version", "Histogram_Count_DNA_00000"],
        ["img.tif", "0", "uint16", version, "5"],
    )
    with pytest.raises(PlaneHistogramsError) as error:
        read_plane_histograms(path)
    assert error.value.reason == "schema_version_refused"
    assert str(error.value) == message(path, version)


def test_only_the_header_and_first_row_of_a_csv_are_read(tmp_path):
    # A version 5 table's later rows are never parsed: a broken second row changes nothing.
    path = tmp_path / "plane_histograms.csv"
    path.write_bytes(b"schema_version,x\n5,1\n\xff\xfe not text\n")
    with pytest.raises(PlaneHistogramsError, match="schema version 5"):
        read_plane_histograms(path)


@pytest.mark.parametrize(
    "text",
    [
        "image_file,c\nimg.tif,0\n",  # no version
        "image_file,c,schema_version\nimg.tif,0,9\n",  # an unknown version
        "image_file,c,schema_version\n",  # a header without rows
        "image_file,c,schema_version\nimg.tif,0,6\n",  # version 6 is Parquet only
        "",
    ],
)
def test_any_other_file_is_refused_as_not_parquet(tmp_path, text):
    path = tmp_path / "plane_histograms.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(PlaneHistogramsError, match="is not a Parquet file") as error:
        read_plane_histograms(path)
    assert error.value.reason == "not_parquet"


def records():
    return [
        PlaneRecord(
            f"c/{name}.tif",
            "c",
            "r",
            "t",
            compute_plane_histogram(np.arange(6)),
            position_id="p",
            channels=C0,
        )
        for name in ("a", "b")
    ]


@pytest.mark.parametrize("version", ["5", "4", "3"])
def test_an_earlier_version_in_any_row_of_a_parquet_table_is_refused(tmp_path, version):
    path = write_plane_histograms(records(), tmp_path / "t.parquet", channel_ids=C0)
    edit_table(path, {"schema_version": int(version)}, row=1)  # the second row, not the first
    with pytest.raises(PlaneHistogramsError) as error:
        read_plane_histograms(path)
    assert error.value.reason == "schema_version_refused"
    assert str(error.value) == message(path, version)


def test_an_unknown_version_is_refused_naming_the_supported_one(tmp_path):
    path = write_plane_histograms(records(), tmp_path / "t.parquet", channel_ids=C0)
    edit_table(path, {"schema_version": 99})
    with pytest.raises(PlaneHistogramsError, match="row 1: schema version 99 is not supported"):
        read_plane_histograms(path)


def test_no_converter_or_reader_of_an_earlier_version_exists():
    names = {name for name in dir(parquet_io) if not name.startswith("__")}
    assert not {n for n in names if "convert" in n.lower() or re.search(r"v[1-5]", n.lower())}
