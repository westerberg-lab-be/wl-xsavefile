"""What a probe did not record (design spec `2026-12-25-neural-signals-design.md` sections 4 and 9).

SpikeGLX puts zeros where the hardware missed samples, so that a file keeps its length: every channel nought, and in the
SY word bit 11 set, with the flags of the words beside it. It lists each run of them, as `(sample, how many)`, in
`<run>.missed_samples.imec<N>.txt` at the top of the data folder (its `Markdown/Metrics_Help.md`, and
`AIQ::enqueueZeroIM` in `Src-run/AIQ.cpp`, at 56ce7ad9, read on 2026-12-26). That list is not in the session's folder,
stops at 30,000 runs, and counts from the start of the acquisition and not of the file. Nor is the bit read here: the
zeros themselves are what must not pass for a recording, whatever wrote them.

A few channels at nought for a few samples is noise (`shortest`)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from spikeinterface.core import BaseRecording

#: Samples looked at together: 230 MB of 384 channels.
_CHUNK = 300_000
#: So many channels, spread over the file's, are looked at first. Most samples are settled by them.
_FIRST_LOOK = 8
#: As many stored zeros in a row over all channels as noise never makes: at most about half of a quiet channel's
#: samples are zero.
_NOT_BY_CHANCE = 96


def shortest(n_channels: int) -> int:
    """How many samples in a row must be zero on all of `n_channels` before it is a gap and not noise."""
    return max(1, -(-_NOT_BY_CHANCE // n_channels))


def filled(recording: BaseRecording, min_samples: int = 3, first: int = 0, last: int | None = None) -> np.ndarray:
    """The runs `[first, last)` of at least `min_samples` samples at which every channel of `recording`, as
    `ephys/reader.py` opens it, holds the stored zero: `(n, 2)`, in order. The stored numbers are looked at, before the
    scale and the offset. With `first` and `last`, what of the runs lies between those samples."""
    from spikeinterface.preprocessing.normalize_scale import ScaleRecording

    stored = recording.get_parent() if isinstance(recording, ScaleRecording) else recording
    last = stored.get_num_samples() if last is None else last
    ids = stored.channel_ids
    few = ids[np.unique(np.linspace(0, len(ids) - 1, _FIRST_LOOK).round().astype(int))]
    runs: list[list[int]] = []
    for start in range(first, last, _CHUNK):
        stop = min(start + _CHUNK, last)
        zero = ~stored.get_traces(start_frame=start, end_frame=stop, channel_ids=few).any(axis=1)
        maybe = np.flatnonzero(zero)
        if len(few) < len(ids) and len(maybe):
            a, b = maybe[0], maybe[-1] + 1
            zero[a:b] &= ~stored.get_traces(start_frame=start + a, end_frame=start + b).any(axis=1)
        for a, b in np.flatnonzero(np.diff(zero, prepend=False, append=False)).reshape(-1, 2).tolist():
            if runs and runs[-1][1] == start + a:
                runs[-1][1] = start + b
            else:
                runs.append([start + a, start + b])
    found = np.array(runs, dtype=np.int64).reshape(-1, 2)
    return found[found[:, 1] - found[:, 0] >= min_samples]


def bridged(recording: BaseRecording, gaps: np.ndarray) -> BaseRecording:
    """`recording` with a straight line across each of `gaps` (`filled`'s), on each channel from the sample before it to
    the one after; at an end of the file, the value of the one side there is.

    **For the filters alone.** The zeros are a step as large as a channel's offset, and at 1 mV it would still be 7 to
    11 uV in a signal where 1% of it is left. What stands on the line was not recorded, and is kept by nobody
    (`signals.plan`)."""
    from spikeinterface.preprocessing.basepreprocessor import BasePreprocessor, BasePreprocessorSegment

    if not len(gaps):
        return recording

    class Segment(BasePreprocessorSegment):
        def get_traces(self, start_frame: int, end_frame: int, channel_indices) -> np.ndarray:
            def read(first: int, last: int) -> np.ndarray:
                return self.parent_recording_segment.get_traces(first, last, channel_indices)

            traces = np.array(read(start_frame, end_frame), dtype=np.float32)
            n_samples = self.get_num_samples()
            here = slice(np.searchsorted(gaps[:, 1], start_frame, "right"), np.searchsorted(gaps[:, 0], end_frame))
            for first, last in gaps[here].tolist():
                sides = [read(at, at + 1)[0].astype(np.float64) for at in (first - 1, last) if 0 <= at < n_samples]
                if not sides:
                    continue
                a, b = max(first, start_frame), min(last, end_frame)
                share = (np.arange(a, b) - first + 1)[:, None] / (last - first + 1)
                traces[a - start_frame:b - start_frame] = sides[0] + share * (sides[-1] - sides[0])
            return traces

    class Bridged(BasePreprocessor):
        def __init__(self, parent):
            BasePreprocessor.__init__(self, parent, dtype="float32")
            for segment in parent.segments:
                self.add_recording_segment(Segment(segment))

    return Bridged(recording)


def held(recording: BaseRecording, n: int) -> BaseRecording:
    """`recording` with `n` samples more before its first and after its last, which hold the values of those two on each
    channel. Its sample 0 is the `n`th of what comes back.

    **For the filters alone**, as `bridged`, and for the same reason: outside a file they find noughts."""
    from spikeinterface.preprocessing.basepreprocessor import BasePreprocessor, BasePreprocessorSegment

    class Segment(BasePreprocessorSegment):
        def get_num_samples(self) -> int:
            return self.parent_recording_segment.get_num_samples() + 2 * n

        def get_traces(self, start_frame: int, end_frame: int, channel_indices) -> np.ndarray:
            parent = self.parent_recording_segment
            last = parent.get_num_samples() - 1
            # What is asked for may lie wholly outside: then the one end's value is read.
            first, stop = (min(max(at - n, 0), last) for at in (start_frame, end_frame - 1))
            traces = parent.get_traces(first, stop + 1, channel_indices)
            return traces[np.clip(np.arange(start_frame, end_frame) - n, 0, last) - first]

    class Held(BasePreprocessor):
        def __init__(self, parent):
            BasePreprocessor.__init__(self, parent)
            for segment in parent.segments:
                self.add_recording_segment(Segment(segment))

    return Held(recording)
