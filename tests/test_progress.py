"""Each long part of an archive counts what it has done (`wl_xsavefile/progress.py`)."""

from __future__ import annotations

import shutil

import pytest

from wl_xsavefile import progress
from wl_xsavefile.archive import store, verify
from wl_xsavefile.contracts.done import blake3_file
from wl_xsavefile.synth.recipe import CI_RECIPE
from wl_xsavefile.synth.session import generate_session


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    root = tmp_path_factory.mktemp("in")
    generate_session(root, CI_RECIPE)
    return root / CI_RECIPE.session_id


def _pieces(act) -> int:
    before = progress.count()
    act()
    return progress.count() - before


def test_each_step_of_an_archive_counts_its_pieces(session, tmp_path, monkeypatch):
    files = [path for path in session.rglob("*") if path.is_file()]
    monkeypatch.setattr(store, "_CHUNK_SAMPLES", 1000)
    monkeypatch.setattr(store, "manifest_digest", lambda _dir: "")
    streams = store.bulk_streams(session)
    chunks = sum(-(-stream.n_samples // 1000) for stream in streams)
    assert chunks > len(streams) > 0
    written = tmp_path / "out" / f"{session.name}.zarr"
    others = sum(path.stat().st_size > 0 for path in files) - len(streams)
    assert _pieces(lambda: store.write_store(session, tmp_path / "out")) == chunks + others
    held = [path for path in written.rglob("*") if path.is_file()]
    assert _pieces(lambda: shutil.copytree(written, tmp_path / "nas", copy_function=progress.copy)) == len(held)
    assert _pieces(lambda: verify.verify_store(written, session)) >= chunks


def test_a_large_file_is_counted_as_it_is_read(tmp_path):
    (tmp_path / "large").write_bytes(bytes(10))
    assert _pieces(lambda: blake3_file(tmp_path / "large", chunk_bytes=4)) == 3
