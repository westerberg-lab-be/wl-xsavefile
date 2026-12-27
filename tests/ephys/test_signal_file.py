"""`ephys/signal_file.py`: one signal of one probe in one segment, on scratch (design spec
`2026-12-25-neural-signals-design.md` sections 4 and 9)."""

from __future__ import annotations

import errno
import io
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import h5py
import numpy as np
import pytest

from wl_xsavefile.contracts.done import blake3_file
from wl_xsavefile.ephys import signal_file
from wl_xsavefile.ephys.signal_file import Damaged, open_signal, write
from wl_xsavefile.ephys.signals import Kept

ELECTRODES = np.arange(40)[::-1] * 3 + 5
ATTRS = {"kind": "lfp", "rate_hz": 500.0, "clock_method": "wave", "filters": '[{"kind": "lowpass"}]'}


def _session_s(sample: np.ndarray) -> np.ndarray:
    """A clock 400 ppm fast that began 0.7 s before the session."""
    return np.asarray(sample) / 2500 / 1.0004 - 0.7


def _signal(n: int = 1700, n_channels: int = 40, seed: int = 0) -> tuple[np.ndarray, Kept]:
    """One in five samples of a recording, but for a gap."""
    sample = np.arange(n + 20) * 5
    sample = np.delete(sample, np.s_[600:620])
    uv = np.random.default_rng(seed).normal(0, 60, (n, n_channels)).astype(np.float32)
    uv[900, 7] = -4321.0
    return uv, Kept(sample, np.array([[3010, 3080]]), 6.03)


def _pieces(uv, length: int = 333):
    for start in range(0, len(uv), length):
        part = uv[start:start + length]
        yield slice(start, start + len(part)), part


def _written(folder: Path, uv=None, kept=None, **said) -> tuple[Path, str]:
    if uv is None:
        uv, kept = _signal()
    path = folder / "imec0.lfp.h5"
    return path, write(path, **{"pieces": _pieces(uv), "kept": kept, "session_s": _session_s,
                                "electrodes": ELECTRODES[:uv.shape[1]], "attrs": ATTRS, **said})


def test_what_is_read_is_what_was_written_to_half_a_step(tmp_path):
    uv, kept = _signal()
    path, digest = _written(tmp_path, uv, kept)
    assert digest == blake3_file(path)
    with open_signal(path, digest) as signal:
        scale = signal.attrs["scale_uv"]
        # As small as holds the largest value, which is a negative one.
        assert scale == pytest.approx(4321 / 32767)
        everything = signal.read(slice(None), slice(None))
        assert everything.dtype == np.float32 and everything.shape == uv.shape
        np.testing.assert_allclose(everything, uv, atol=scale / 2 * 1.001, rtol=0)
        assert np.array_equal(signal.times(slice(None)), _session_s(kept.sample))
        assert np.array_equal(signal.samples(slice(None)), kept.sample)
        assert np.array_equal(signal.electrodes, ELECTRODES)
        np.testing.assert_array_equal(signal.gaps, _session_s(kept.gaps))
        assert len(signal) == len(uv) and signal.attrs["edge_ms"] == 6.03 and signal.attrs["unit"] == "uV"
        assert {name: signal.attrs[name] for name in ATTRS} == ATTRS


def test_a_part_is_the_same_part_in_the_order_asked_for(tmp_path):
    path, _digest = _written(tmp_path)
    with open_signal(path) as signal:
        whole = signal.read(slice(None), slice(None))
        for channels in ([3], [35, 2, 17], [4, 4, 1], np.array([39, 0]), slice(30, 34)):
            assert np.array_equal(signal.read(channels, slice(500, 701)), whole[500:701][:, channels])
        assert np.array_equal(signal.times(slice(500, 701)), signal.times(slice(None))[500:701])
        assert signal.read([1], slice(9, 9)).shape == (0, 1)


def test_no_value_clips_and_a_quiet_signal_has_no_finer_step_than_the_work(tmp_path):
    for k, peak in enumerate((3276.7, -5000.0, 1.0)):
        uv, kept = _signal()
        uv = np.clip(uv / 1000, -0.5, 0.5)
        uv[0, 0] = peak
        path, _digest = _written(tmp_path / str(k), uv, kept)
        with open_signal(path) as signal:
            assert signal.attrs["scale_uv"] == pytest.approx(max(abs(peak) / 32767, 0.02))
            assert signal.read([0], slice(0, 1))[0, 0] == pytest.approx(peak, abs=signal.attrs["scale_uv"] / 2)


def test_the_file_is_chunked_by_a_second_and_32_channels_and_the_same_every_time(tmp_path):
    first, digest = _written(tmp_path / "a")
    _second, again = _written(tmp_path / "b")
    assert digest == again
    with h5py.File(first) as file:
        data = file["signal"]
        assert (data.dtype, data.chunks, data.shuffle, data.compression, data.compression_opts) == (
            np.int16, (500, 32), True, "gzip", 4)


def test_a_signal_shorter_than_a_chunk_and_one_without_a_gap(tmp_path):
    uv, kept = _signal()
    uv = uv[:30, :3]
    path, digest = _written(tmp_path, uv, Kept(kept.sample[:30], np.empty((0, 2), dtype=np.int64), 6.03))
    with open_signal(path, digest) as signal:
        assert len(signal) == 30 and signal.gaps.shape == (0, 2)


def test_a_signal_of_which_a_gap_took_everything_is_an_empty_file(tmp_path):
    kept = Kept(np.empty(0, dtype=np.int64), np.array([[0, 9000]]), 6.03)
    path, digest = _written(tmp_path, np.empty((0, 40), dtype=np.float32), kept)
    with open_signal(path, digest) as signal:
        assert len(signal) == 0 and signal.read([3, 1], slice(None)).shape == (0, 2) and len(signal.gaps) == 1


# -- whole or not there ----------------------------------------------------------------------------------------------------


def _broken_after(uv, n: int, error: BaseException):
    for k, piece in enumerate(_pieces(uv)):
        if k == n:
            raise error
        yield piece


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "No space left on device"), KeyboardInterrupt()])
def test_a_write_that_fails_leaves_no_file(tmp_path, error):
    uv, kept = _signal()
    with pytest.raises(type(error)):
        _written(tmp_path, uv, kept, pieces=_broken_after(uv, 3, error))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("error", [OSError(errno.ENOSPC, "No space left on device"),
                                   RuntimeError("Can't decrement id ref count (file write failed: errno = 28)")])
def test_a_disk_that_fills_while_hdf5_writes_is_a_fault_of_the_machine(tmp_path, monkeypatch, error):
    """HDF5 says so by a RuntimeError now and then, which the daemon would not try again. **That it says so at all is not
    tested here:** the next test is of HDF5 itself."""
    def full(*_args, **_said):
        raise error

    monkeypatch.setattr(signal_file, "apart", full)
    with pytest.raises(OSError):
        _written(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("share", [0.4, 0.7, 0.95])
def test_a_file_that_hdf5_cannot_finish_costs_its_process_and_not_this_one(tmp_path, share):
    """HDF5 2.0 with h5py 3.16 ends its process with a segmentation fault when a write fails. Here the system allows no
    file over a size, which fails at the same place as a full disk and needs none. One channel, so that the numbers
    beside the values make the HDF5 file larger than the spool."""
    script = textwrap.dedent(f"""
        import resource
        from pathlib import Path
        from tests.ephys.test_signal_file import _signal, _written

        uv, kept = _signal(100_000, 8)
        uv, folder = uv[:, :1], Path({str(tmp_path)!r})
        path, _digest = _written(folder / "whole", uv, kept)
        most = path.stat().st_size
        assert uv.nbytes < most * {share}
        resource.setrlimit(resource.RLIMIT_FSIZE, (int(most * {share}), resource.RLIM_INFINITY))
        try:
            _written(folder / "cut", uv, kept)
        except OSError as error:
            print("told:", error)
        assert list((folder / "cut").iterdir()) == []
        """)
    ended = _run(script)
    assert (ended.returncode, ended.stdout[:5]) == (0, "told:"), ended.stderr


def test_on_a_disk_that_is_too_small_nothing_is_begun(tmp_path, monkeypatch):
    """Six bytes for each value, for the spool and the file, and sixteen for when it was; and once the values are
    spooled, what the file alone takes."""
    asked = []

    def room(folder, n_bytes, margin):
        asked.append((folder, n_bytes, margin))
        if len(asked) == refused:
            raise OSError(errno.ENOSPC, "too little")

    monkeypatch.setattr(signal_file, "require_room", room)
    uv, kept = _signal()
    for refused in (1, 2):
        asked.clear()
        begun = []

        def pieces(begun=begun):
            begun.append(1)
            yield from _pieces(uv)

        with pytest.raises(OSError, match="too little"):
            _written(tmp_path, uv, kept, pieces=pieces(), margin=5)
        assert len(begun) == refused - 1 and list(tmp_path.iterdir()) == []
        assert asked == [(tmp_path, 6 * uv.size + 16 * len(uv) + 16, 5), (tmp_path, 2 * uv.size + 16 * len(uv) + 16, 5)][
            :refused]


@pytest.mark.skipif(shutil.which("unshare") is None, reason="a small disk needs Linux")
@pytest.mark.parametrize("checked", [True, False])
def test_a_small_disk_that_is_really_full(tmp_path, checked):
    """With the check, and with another writer that takes the room after it."""
    disk = tmp_path / "disk"
    disk.mkdir()
    script = textwrap.dedent(f"""
        from pathlib import Path
        from tests.ephys.test_signal_file import _signal, _written
        from wl_xsavefile.ephys import signal_file

        if not {checked}:
            signal_file.require_room = lambda *_args: None
        uv, kept = _signal(100_000, 8)
        try:
            _written(Path({str(disk)!r}), uv[:, :1], kept, margin=0)
        except OSError as error:
            print("told:", error.errno, error)
        assert list(Path({str(disk)!r}).iterdir()) == []
        """)
    mounted = ["unshare", "-rm", "sh", "-c", f"mount -t tmpfs -o size=1m disk '{disk}' && exec \"$@\"", "sh"]
    if subprocess.run([*mounted, "true"], capture_output=True).returncode:
        pytest.skip("this system lets nobody make a small disk")
    ended = _run(script, mounted)
    assert (ended.returncode, ended.stdout[:5]) == (0, "told:"), ended.stderr
    assert ("free" in ended.stdout) == checked


def _run(script: str, before=()) -> subprocess.CompletedProcess:
    root = Path(__file__).parents[2]
    return subprocess.run([*before, sys.executable, "-c", script], cwd=root, env={**os.environ, "PYTHONPATH": str(root)},
                          capture_output=True, text=True)


@pytest.mark.parametrize("at", ["fsync", "replace"])
def test_a_fault_after_the_writing_leaves_no_file_either(tmp_path, monkeypatch, at):
    def fault(*_args):
        raise OSError(errno.EIO, "Input/output error")

    with monkeypatch.context() as patched:
        patched.setattr(signal_file.os, at, fault)
        with pytest.raises(OSError, match="Input/output"):
            _written(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_the_file_and_then_its_folder_are_put_on_the_disk(tmp_path, monkeypatch):
    """Without the folder's, a power cut may take the name of a file that a row already tells of."""
    done, fsync, replace = [], os.fsync, os.replace
    monkeypatch.setattr(signal_file.os, "fsync", lambda handle: (done.append(os.fstat(handle).st_ino), fsync(handle)))
    monkeypatch.setattr(signal_file.os, "replace", lambda *names: (done.append("named"), replace(*names)))
    path, _digest = _written(tmp_path)
    assert done == [path.stat().st_ino, "named", tmp_path.stat().st_ino]


def test_a_file_that_does_not_hold_what_was_written_never_gets_its_name(tmp_path, monkeypatch):
    apart = signal_file.apart

    def other(stored, path, *args):
        apart(stored, path, *args)
        with h5py.File(path, "r+") as file:
            file["signal"][1200, 30] += 1

    monkeypatch.setattr(signal_file, "apart", other)
    with pytest.raises(OSError, match="does not hold what was written"):
        _written(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_process_that_is_killed_leaves_nothing_under_the_files_name_and_the_next_write_clears_up(tmp_path):
    script = textwrap.dedent(f"""
        import os
        from pathlib import Path
        from tests.ephys.test_signal_file import _pieces, _signal, _written

        uv, kept = _signal()

        def killed():
            for k, piece in enumerate(_pieces(uv)):
                if k == 3:
                    os._exit(9)
                yield piece

        _written(Path({str(tmp_path)!r}), uv, kept, pieces=killed())
        """)
    ended = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).parents[2],
                           env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[2])})
    assert ended.returncode == 9
    left = [path.name for path in tmp_path.iterdir()]
    assert left and "imec0.lfp.h5" not in left and all(name.startswith(".") for name in left)
    path, _digest = _written(tmp_path)
    assert list(tmp_path.iterdir()) == [path]


def test_an_older_file_stands_until_the_new_one_is_whole(tmp_path):
    path, digest = _written(tmp_path)
    uv, kept = _signal(seed=1)
    with pytest.raises(OSError):
        _written(tmp_path, uv, kept, pieces=_broken_after(uv, 2, OSError(errno.EIO, "Input/output error")))
    assert blake3_file(path) == digest
    _path, new = _written(tmp_path, uv, kept)
    assert blake3_file(path) == new != digest


@pytest.mark.parametrize("bad", ["short", "nan"])
def test_values_that_are_not_the_plans_are_refused(tmp_path, bad):
    uv, kept = _signal()
    if bad == "nan":
        uv[5, 5] = np.nan
    pieces = _pieces(uv[:-1] if bad == "short" else uv)
    with pytest.raises(ValueError, match="samples" if bad == "short" else "finite"):
        _written(tmp_path, uv, kept, pieces=pieces)
    assert list(tmp_path.iterdir()) == []


# -- opening ---------------------------------------------------------------------------------------------------------------


def test_a_file_whose_digest_differs_is_refused(tmp_path):
    path, digest = _written(tmp_path)
    with open(path, "r+b") as handle:
        handle.seek(-2000, os.SEEK_END)
        byte = handle.read(1)
        handle.seek(-2000, os.SEEK_END)
        handle.write(bytes([byte[0] ^ 1]))
    with pytest.raises(Damaged, match="imec0.lfp.h5"):
        open_signal(path, digest)


def test_a_file_that_is_not_one_of_ours_is_refused(tmp_path):
    (tmp_path / "text.h5").write_text("no")
    with h5py.File(tmp_path / "other.h5", "w") as file:
        file["signal"] = [1]
    for name in ("text.h5", "other.h5"):
        with pytest.raises(Damaged, match=name):
            open_signal(tmp_path / name)
    with pytest.raises(FileNotFoundError):
        open_signal(tmp_path / "gone.h5")


def test_a_fault_of_the_machine_while_opening_is_no_damage(tmp_path, monkeypatch):
    path, _digest = _written(tmp_path)

    def fault(*_args):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(signal_file.h5py, "File", fault)
    with pytest.raises(OSError, match="Input/output"):
        open_signal(path)


def test_opening_an_hours_file_reads_less_than_a_megabyte(tmp_path, monkeypatch):
    n = 3600 * 500
    uv = np.random.default_rng(0).normal(0, 60, (n, 8)).astype(np.float32)
    path, _digest = _written(tmp_path, uv, Kept(np.arange(n) * 5, np.array([[0, 1]] * 1000), 6.03),
                             pieces=_pieces(uv, 300_000))
    assert path.stat().st_size > 20e6
    read = []

    class Counted(io.FileIO):
        def readinto(self, buffer):
            read.append(len(buffer))
            return super().readinto(buffer)

    opened = h5py.File
    monkeypatch.setattr(signal_file.h5py, "File", lambda name, mode: opened(Counted(name), mode))
    with open_signal(path) as signal:
        assert len(signal) == n
        assert 0 < sum(read) < 1e6
        # And a second of it no more than a few chunks.
        signal.times(slice(900_000, 900_500))
        signal.read([2], slice(900_000, 900_500))
        assert sum(read) < 2e6
        # What is written in many parts is each part's own.
        for at in (0, 29_999, 30_000, 1_234_567, n - 100):
            np.testing.assert_allclose(signal.read(slice(None), slice(at, at + 100)), uv[at:at + 100], atol=0.011)
