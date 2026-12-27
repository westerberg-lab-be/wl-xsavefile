"""A file whose signals are far larger than memory goes through every step that opens it, and none reads a dataset
whole (design spec `2026-12-25-neural-signals-design.md` section 5)."""

from __future__ import annotations

import hashlib

import h5py
import numpy as np
import pytest

from tests.peak_memory import peak_of

ROWS, CHANNELS = 2_000_000, 384  # 1.5 GB of int16
PEAK = 600_000_000


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    """A valid NWB file with one signal of 1.5 GB, which compresses to a few megabytes."""
    from tests.nwb.test_correct import _file

    path = _file(tmp_path_factory.mktemp("big") / "big.nwb")
    with h5py.File(path, "r+") as handle:
        stored = handle["analysis/lab_note"].create_dataset(
            "signal", shape=(ROWS, CHANNELS), dtype="<i2", chunks=(1000, 32), shuffle=True, compression="gzip",
            compression_opts=1)
        block = np.repeat((np.arange(100_000) % 1000).astype("<i2")[:, None], CHANNELS, axis=1)
        for start in range(0, ROWS, len(block)):
            stored[start:start + len(block)] = block
    yield path
    path.unlink()


STEPS = {
    "checksums": """
from wl_xsavefile.nwb.checksums import dataset_checksums
result = [row["shape"] for row in dataset_checksums(args[0]) if row["dataset_path"].endswith("signal")]
""",
    "publish and move": """
import pathlib
from wl_xsavefile.nwb.checksums import dataset_checksums
from wl_xsavefile.nwb.publish import copy_verified
copy_verified(pathlib.Path(args[0]), pathlib.Path(args[1]) / "copy.nwb", dataset_checksums(args[0]))
result = (pathlib.Path(args[1]) / "copy.nwb").exists()
""",
    "correct": """
import datetime, pathlib, shutil
from wl_xsavefile.nwb.correct import patch_subject
from wl_xsavefile.nwb.publish import mismatches
from wl_xsavefile.nwb.checksums import dataset_checksums
copy = pathlib.Path(args[1]) / "corrected.nwb"
shutil.copyfile(args[0], copy)
patch_subject(copy, {"species": "Macaca mulatta", "sex": "M", "date_of_birth": datetime.date(2016, 3, 2)},
              datetime.date(2026, 11, 2))
result = mismatches(copy, dataset_checksums(args[0]))
""",
    "inspect": """
import pathlib
from wl_xsavefile.nwb.validate import blocks, inspect_file
result = [finding["message"] for finding in inspect_file(pathlib.Path(args[0])) if blocks(finding)]
""",
    "check against the declared layout": """
import pathlib
from wl_xsavefile.nwb.read_layouts import declared
result = len(declared.findings(pathlib.Path(args[0]), {"objects": {"/analysis/lab_note": {"kind": "group"}}}))
""",
}
SAID = {"checksums": [f"({ROWS}, {CHANNELS})"], "publish and move": True, "inspect": [],
        "correct": ["/general/subject/description", "/general/subject/sex"]}


@pytest.mark.parametrize("step", STEPS)
def test_no_step_holds_a_whole_dataset(step, big, tmp_path):
    result, peak = peak_of(STEPS[step], big, tmp_path)
    assert step not in SAID or result == SAID[step]
    assert peak < PEAK, f"{peak / 1e6:.0f} MB"


def test_a_tapes_reading_of_a_doubtful_file_is_the_same(big):
    """The process of its own that a tape's file is read by answers as the build did."""
    from wl_xsavefile.nwb.checksums import checksums_of_a_doubtful_file, dataset_checksums

    assert checksums_of_a_doubtful_file(big) == dataset_checksums(big)


def _whole(dataset) -> str:
    """The checksum as it was made of a dataset read whole: what every published file's record holds."""
    return hashlib.sha256(np.ascontiguousarray(dataset[()]).tobytes()).hexdigest()


def test_a_checksum_in_parts_is_the_checksum_of_the_whole(tmp_path, monkeypatch):
    """Cut anywhere, and for every kind of dataset, it is what the published files' records hold."""
    from wl_xsavefile.nwb import checksums

    rng = np.random.default_rng(3)
    arrays = {
        "int16": rng.integers(-999, 999, (1003, 40), dtype="<i2"), "float64": rng.normal(size=1003),
        "float32": rng.normal(size=(1003, 2)).astype("<f4"), "bool": rng.random(1003) < 0.5,
        "big_endian": np.arange(1003, dtype=">i4"), "three_axes": rng.integers(0, 9, (101, 3, 5)),
        "empty": np.zeros((0, 4)), "no_columns": np.zeros((1003, 0)), "scalar": np.float64(2.5),
        "one_row": np.arange(5000.0)[None, :],
    }
    path = tmp_path / "kinds.h5"
    with h5py.File(path, "w") as handle:
        for name, values in arrays.items():
            handle[name] = values
        handle.create_dataset("chunked", data=arrays["int16"], chunks=(64, 32), compression="gzip", shuffle=True)
        handle["text"] = ["b", "", "å"]
        handle["reference"] = np.array([handle["int16"].ref, h5py.Reference()], dtype=h5py.ref_dtype)
    for size in (1, 100, 4096, 10**9):
        monkeypatch.setattr(checksums, "BLOCK_BYTES", size)
        found = {row["dataset_path"][1:]: row["sha256"] for row in checksums.dataset_checksums(path)}
        with h5py.File(path, "r") as handle:
            assert {name: _whole(handle[name]) for name in (*arrays, "chunked")}.items() <= found.items()
        assert found["text"] == hashlib.sha256("b\x00\x00å".encode()).hexdigest()
        assert found["reference"] == hashlib.sha256(b"/int16\x00").hexdigest()
