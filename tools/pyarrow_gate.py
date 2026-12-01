"""The release gate across ``pyarrow`` versions (MorphoBricks-Spec ADR 0008), part 2.

Part 1 is ``tests/test_plane_histograms_v6.py`` run under each version. Part 2: a table
written under one ``pyarrow`` version is read under another, and both give the same content
digest; null and empty lists keep their meaning; the limits of a 64-bit integer plane read back
exactly. CI runs it under the floor (the latest 18.x) and the latest release::

    python tools/pyarrow_gate.py write DIR   # under version A: tables and their digests
    python tools/pyarrow_gate.py check DIR   # under version B: the same digests and records

Exit code 0 when every check holds, 1 otherwise (each failure is printed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from morphobricks_normalization import (
    PlaneRecord,
    compute_plane_histogram,
    content_sha256,
    read_plane_histogram_table,
    write_plane_histograms,
)

CHANNELS = ("DNA", "ACTIN", "PHASE")


def cases() -> dict[str, list[PlaneRecord]]:
    """Return the gate's tables: full-range 16-bit, 64-bit limits, absent and empty channels."""
    rng = np.random.default_rng(20261201)
    wide = np.array([2**64 - 1, 2**64 - 3, 2**63 + 1, 2**53 + 1], dtype=np.uint64)
    full = rng.integers(0, 65536, (256, 256), dtype=np.uint16)
    full[0, :2] = (0, 65535)
    no_pixel = np.full((2, 2), np.nan)

    def plane(name: str, pixels: list[np.ndarray], ids: tuple[str, ...]) -> PlaneRecord:
        histograms = [compute_plane_histogram(p) for p in pixels]
        return PlaneRecord(
            f"c/{name}.tif", "c", "r", "t", histograms, position_id=name, channels=ids
        )

    return {
        "full_range_uint16": [plane("f", [full, full[::-1]], ("DNA", "ACTIN"))],
        "uint64_limits": [plane("w", [wide], ("DNA",))],
        "absent_and_empty": [
            plane("a", [no_pixel, np.arange(4.0)], ("DNA", "ACTIN")),
            plane("b", [np.arange(4.0)], ("PHASE",)),
        ],
    }


def summary(path: Path) -> dict:
    """Return what must survive a version change: digest, presence, emptiness and limits."""
    table = read_plane_histogram_table(path)
    planes = {}
    for record in table.records:
        planes[record.plane_id] = {
            channel: None
            if not record.has_channel(channel)
            else {
                "empty": record.channel_histogram(channel).is_empty,
                "limits": [
                    str(getattr(record.channel_histogram(channel), name))
                    for name in ("pixel_min", "binning_min", "binning_max", "pixel_max")
                ],
                "counts": int(record.channel_histogram(channel).counts.sum()),
            }
            for channel in table.channel_ids
        }
    return {"content_sha256": content_sha256(path), "planes": planes}


def write(folder: Path) -> int:
    """Write every case under this ``pyarrow`` version, with its summary."""
    import pyarrow

    folder.mkdir(parents=True, exist_ok=True)
    expected = {"pyarrow": pyarrow.__version__, "tables": {}}
    for name, records in cases().items():
        path = write_plane_histograms(records, folder / f"{name}.parquet", channel_ids=CHANNELS)
        expected["tables"][name] = summary(path)
    (folder / "expected.json").write_text(json.dumps(expected, indent=1), encoding="utf-8")
    print(f"wrote {len(expected['tables'])} tables under pyarrow {pyarrow.__version__}")
    return 0


def check(folder: Path) -> int:
    """Read the tables another version wrote; rewrite them here; compare everything."""
    import pyarrow

    expected = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    failures = []
    for name, records in cases().items():
        want = expected["tables"][name]
        if summary(folder / f"{name}.parquet") != want:
            failures.append(f"{name}: read under {pyarrow.__version__} differs")
        here = write_plane_histograms(
            records, folder / f"{name}.here.parquet", channel_ids=CHANNELS
        )
        if summary(here) != want:
            failures.append(f"{name}: written under {pyarrow.__version__}, another digest")
    for failure in failures:
        print("FAIL", failure)
    print(
        f"checked {len(expected['tables'])} tables written under pyarrow {expected['pyarrow']} "
        f"against pyarrow {pyarrow.__version__}: {'ok' if not failures else 'FAILED'}"
    )
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """Run ``write`` or ``check`` on a folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("write", "check"))
    parser.add_argument("folder", type=Path)
    arguments = parser.parse_args(argv)
    return (write if arguments.action == "write" else check)(arguments.folder)


if __name__ == "__main__":
    sys.exit(main())
