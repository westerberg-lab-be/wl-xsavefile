"""Which stretch of which signal a file gets, or why none (`nwb/signals.py`), from signal files and no database."""

from __future__ import annotations


import numpy as np
import pytest

from tests.nwb.signal_files import RATES, found, gaps_fit
from wl_xsavefile.ephys.signal_file import Damaged, open_signal
from wl_xsavefile.ephys.signals import BAND_ORDER, LOWPASS_ORDER
from wl_xsavefile.nwb.signals import GAPS, GAPS_FIRST, STATES, Found, _empty, cut, filtering_words, join, safe_words
from wl_xsavefile.nwb.trim import BlockSet

ON = [385, 3, 386, 1]  # the electrode of each column, in no order


def _blocks(*intervals) -> BlockSet:
    return BlockSet.of([{"start_s": a, "end_s": b} for a, b in intervals])


def _times(part) -> np.ndarray:
    out = []
    for piece in part.pieces:
        with open_signal(piece.path) as signal:
            out.append(signal.times(piece.part))
    return np.concatenate(out)


# -- cut --------------------------------------------------------------------------------------------------------------


def test_a_sample_at_a_blocks_start_is_in_it_and_one_at_its_end_is_not():
    times = np.arange(10) * 0.5
    assert cut(times, _blocks((1.0, 2.0))) == [slice(2, 4)]
    assert cut(times, _blocks((1.0, np.nextafter(2.0, 3)))) == [slice(2, 5)]
    assert cut(times, _blocks((np.nextafter(1.0, 2), 2.0))) == [slice(3, 4)]


def test_each_block_has_its_own_stretch_and_one_without_a_sample_has_none():
    times = np.concatenate([np.arange(0, 5, 0.5), np.arange(20, 25, 0.5)])
    blocks = _blocks((-3, 1), (2, 3), (6, 19), (24, 99), (100, 101))
    parts = cut(times, blocks)
    assert parts == [slice(0, 2), slice(4, 6), slice(18, 20)]
    kept = np.zeros(len(times), dtype=bool)
    for part in parts:
        kept[part] = True
    np.testing.assert_array_equal(kept, blocks.contains(times))
    assert cut(times, _blocks()) == [] and cut(times[:0], blocks) == []


def test_a_search_of_a_file_reads_a_few_of_its_times(tmp_path):
    """Eight hours of times are 230 MB."""
    one = found(tmp_path, "mua", [0], 0, 60)

    class Counted:
        reads = 0

        def __init__(self, stored):
            self.stored = stored

        def __len__(self):
            return len(self.stored)

        def __getitem__(self, k):
            Counted.reads += 1
            return self.stored[k]

    with open_signal(one.path) as signal:
        assert cut(Counted(signal.time_s), _blocks((10, 20), (30, 40))) == [slice(10_000, 20_000), slice(30_000, 40_000)]
    assert Counted.reads < 80


# -- what is joined ---------------------------------------------------------------------------------------------------


def test_one_segment_and_two_blocks_give_two_pieces_and_no_gap(tmp_path):
    part = join("lfp", "P", [found(tmp_path, "lfp", ON, 0, 20)], _blocks((2, 5), (8, 9)), {*ON, 7})
    assert (part.state, part.reason, part.electrodes, part.gaps) == ("present", "", tuple(ON), ())
    assert [piece.part for piece in part.pieces] == [slice(1000, 2500), slice(4000, 4500)]
    assert (part.n_samples, part.rate_hz, part.edge_ms, part.early_ms) == (2000, 500.0, 6.0, 1.13)
    assert (part.clock_method, part.clock_reason, part.reference) == ("wave", "", "none")
    times = _times(part)
    assert times[0] == 2.0 and times[-1] < 9 and np.all(np.diff(times) > 0)


def test_a_block_across_two_segments_has_both_and_the_stretch_between_them(tmp_path):
    segments = [found(tmp_path, "mua", ON, 11.5, 20, name="b"), found(tmp_path, "mua", ON, 0, 11, name="a")]
    part = join("mua", "P", segments, _blocks((2, 5), (9, 15)), ON)
    assert [(piece.path.name[0], piece.part) for piece in part.pieces] == [
        ("a", slice(2000, 5000)), ("a", slice(9000, 11000)), ("b", slice(0, 3500))]
    assert part.gaps == ((pytest.approx(11.0), 11.5, "between_segments"),) and part.n_samples == 8500


def test_what_was_lost_is_listed_inside_the_blocks_alone(tmp_path):
    one = found(tmp_path, "lfp", ON, 1, 10, gaps=[(2, 3), (4, 5), (7, 8)])
    part = join("lfp", "P", [one], _blocks((0, 2.5), (6, 7.5), (9, 12)), ON)
    assert [why for _a, _b, why in part.gaps] == ["not_recorded"] * 4
    # Three values, 6 ms, before what was lost are left out too.
    assert [stretch[:2] for stretch in part.gaps] == [pytest.approx(stretch) for stretch in (
        (0, 1), (1.994, 2.5), (6.994, 7.5), (10, 12))]


def test_a_gap_is_all_that_has_no_value(tmp_path):
    """From a period after the last value to the next one, so also what is left out within `edge_ms` of what was lost."""
    one = found(tmp_path, "lfp", ON, 0, 10, gaps=[(2, 3), (3.01, 3.5), (6, 6.004)])
    part = join("lfp", "P", [one], _blocks((1, 9)), ON)
    # Between the first two nothing is left, so they are one.
    assert part.gaps == ((pytest.approx(1.994), pytest.approx(3.506), "not_recorded"),
                         (pytest.approx(5.994), pytest.approx(6.01), "not_recorded"))
    gaps_fit(_times(part), part.gaps, _blocks((1, 9)), 500)
    # What was lost outside a block takes values inside it along.
    part = join("lfp", "P", [one], _blocks((3.501, 5.997), (6.005, 9)), ON)
    assert part.gaps == ((3.501, pytest.approx(3.506), "not_recorded"), (pytest.approx(5.994), 5.997, "not_recorded"),
                         (6.005, pytest.approx(6.01), "not_recorded"))


@pytest.mark.parametrize(("segments", "why"), [
    # Lost up to the stop, and from the start on.
    ([("a", 0, 5, [(4.5, 5)]), ("b", 6, 9, [(6, 6.5)])], "between_segments"),
    ([("a", 0, 5, [(4.5, 5)]), ("b", 6, 7, "bad"), ("c", 8, 9, [])], "failed"),
    ([("a", 0, 5, []), ("b", 6, 7, [(6, 7)]), ("c", 8, 9, [])], "between_segments"),
    ([("a", 0, 5, [(4.5, 5)]), ("b", 20, 21, [])], "between_segments"),
    # The file between recorded other probes and not this one, so the restarts are not why.
    ([("a", 0, 5, []), ("b", 6, 7, None), ("c", 8, 9, [])], "not_recorded"),
    ([("a", 0, 5, []), ("b", 6, 7, None), ("c", 8, 8.2, "bad"), ("d", 8.3, 9, [])], "failed")])
def test_what_a_gap_of_several_causes_says(tmp_path, segments, why):
    """The first of `GAPS_FIRST` that is in it: a file that failed is always named, as `partial` promises."""
    segments = [Found(name, start, stop, recorded=False) if what is None else
                Found(name, start, stop, problem=what) if isinstance(what, str) else found(tmp_path, "lfp", ON, start, stop, name=name, gaps=what) for name, start, stop, what in segments]
    part = join("lfp", "P", segments, _blocks((1, 8.5)), ON)
    assert set(GAPS_FIRST) == set(GAPS)
    assert [one[2] for one in part.gaps] == [why]
    gaps_fit(_times(part), part.gaps, _blocks((1, 8.5)), 500)


def test_a_cause_names_only_the_gap_it_lies_in():
    # One that ends where a gap starts, or starts where it stops, is beside it.
    causes = [(1.5, 2.5, "failed"), (2.5, 3.0, "between_segments"), (4.0, 4.5, "failed"), (6.0, 6.5, "not_recorded")]
    held = [(0.0, 1.0), (2.75, 2.75), (3.0, 3.75), (4.75, 5.75), (6.75, 8.0)]
    assert _empty(held, causes, _blocks((0, 8.25)), 0.25) == [
        (1.25, 2.75, "failed"), (4.0, 4.75, "failed"), (6.0, 6.75, "not_recorded")]
    assert _empty([(0.0, 1.0), (2.5, 3.0)], [(0.5, 1.25, "failed"), (2.5, 3.0, "failed")], _blocks((0, 3.25)), 0.25) == [
        (1.25, 2.5, "not_recorded")]


@pytest.mark.parametrize(("longer", "gaps"), [(0.5e-3, 0), (2e-3, 1)])
def test_a_probe_clocks_error_makes_no_gap(longer, gaps):
    """Half a thousandth of the period over it leaves neighbours, and two thousandths make a gap."""
    assert len(_empty([(0.0, 1.0), (2.0 + longer, 5.0)], [], _blocks((0, 6)), 1.0)) == gaps


@pytest.mark.parametrize("seed", range(40))
def test_a_stretch_without_a_value_meets_a_gap_and_no_value_is_in_one(tmp_path, seed):
    """Sessions made up at random: files that stop and start again, some failed, with samples lost anywhere in them, at
    their ends and beside each other, on a clock that drifts, and runs that start and stop anywhere."""
    rng = np.random.default_rng(seed)
    kind = ("lfp", "mua")[seed % 2]
    at, segments = float(rng.uniform(0, 2)), []
    for name in "abcd"[:rng.integers(1, 5)]:
        stop = at + float(rng.uniform(0.02, 6))
        if rng.random() < 0.1:
            segments.append(Found(name, at, stop, recorded=False))
        elif rng.random() < 0.25:
            segments.append(Found(name, at, stop, problem="bad"))
        else:
            lost, here = [], at if rng.random() < 0.3 else at + float(rng.exponential(0.5))
            while here < stop:
                end = min(stop, here + float(rng.choice([0.0005, 0.01, 0.4])))
                lost.append((here, end))
                here = end + float(rng.choice([0.002, 0.012, 0.03, 1.5])) * float(rng.uniform(0.5, 1.5))
            segments.append(found(tmp_path, kind, ON, at, stop, name=name, gaps=lost, ppm=float(rng.uniform(-80, 80))))
        at = stop + float(rng.choice([0.0005, 0.003, 0.5]))
    edges = np.sort(rng.uniform(0, at + 1, 2 * rng.integers(1, 5))).tolist()
    blocks = _blocks(*zip(edges[::2], edges[1::2]))
    # Where the probe was: some of the runs, or a part of one.
    where = [(run, rng.choice(["here", "here", "not_inserted", "position_uncertain"])) for run in blocks.intervals]
    own, away = _blocks(*(run for run, why in where if why == "here")), [(*run, why) for run, why in where if why != "here"]
    part = join(kind, "P", segments, blocks, ON, own=own, away=away)
    if part.has_signal:
        gaps_fit(_times(part), part.gaps, blocks, RATES[kind])
        assert own.contains(_times(part)).all() and {gap for gap in part.gaps if gap[2] in dict(
            not_inserted=1, position_uncertain=1)} == {(float(a), float(b), why) for a, b, why in away}


def test_the_largest_step_of_the_segments_is_the_probes(tmp_path):
    segments = [found(tmp_path, "lfp", ON, 0, 5, peak_uv=3000), found(tmp_path, "lfp", ON, 6, 9, name="b", peak_uv=9000)]
    part = join("lfp", "P", segments, _blocks((0, 9)), ON)
    scales = [piece.scale_uv for piece in part.pieces]
    assert scales[0] < scales[1] == part.scale_uv
    # A segment that gives no sample has no say in it.
    assert join("lfp", "P", segments, _blocks((0, 4)), ON).scale_uv == scales[0]


def test_segments_whose_channels_come_in_another_order_are_put_in_the_firsts(tmp_path):
    other = [1, 385, 386, 3]
    part = join("lfp", "P", [found(tmp_path, "lfp", ON, 0, 5), found(tmp_path, "lfp", other, 6, 9, name="b")],
                _blocks((0, 9)), ON)
    assert part.electrodes == tuple(ON)
    assert [piece.columns for piece in part.pieces] == [(0, 1, 2, 3), (1, 3, 2, 0)]


def test_the_worse_of_two_clocks_edges_and_labels_is_the_probes(tmp_path):
    good = {electrode: ("good", False) for electrode in ON}
    segments = [
        found(tmp_path, "lfp", ON, 0, 5, labels={**good, 3: ("dead", True), 1: ("out", False), 386: ("noise", True)}),
        found(tmp_path, "lfp", ON, 6, 9, name="b", clock_method="header", clock_reason="no wave", edge_ms=7.0,
              early_ms=1.0, labels={**good, 385: ("out", False), 386: ("dead", False)})]
    part = join("lfp", "P", segments, _blocks((0, 9)), ON)
    assert (part.clock_method, part.clock_reason, part.edge_ms, part.early_ms) == (
        "header", "from 6.0 to 9.0 s: no wave", 7.0, 1.13)
    assert part.labels == {385: ("out", False), 3: ("dead", True), 386: ("dead", True), 1: ("out", False)}
    first = join("lfp", "P", segments, _blocks((0, 5)), ON)
    assert (first.clock_method, first.clock_reason, first.edge_ms) == ("wave", "", 6.0)
    assert first.labels == segments[0].labels


def test_only_the_files_timed_by_their_headers_are_named_and_from_when_to_when(tmp_path):
    """The worst clock holds for all of a probe, so its words say of which seconds."""
    def part(*clocks):
        said = [{} if reason is None else {"clock_method": "header", "clock_reason": reason} for reason in clocks]
        segments = [found(tmp_path, "lfp", ON, 10 * k, 10 * k + 8, name=f"{k}{len(clocks)}", **about)
                    for k, about in enumerate(said)]
        return join("lfp", "P", segments, _blocks((1, 27)), ON).clock_reason

    assert part(None, "no wave", None) == "from 10.0 to 18.0 s: no wave"
    assert part("no wave", None, "too few edges") == "from 1.0 to 8.0 s: no wave; from 20.0 to 27.0 s: too few edges"
    assert part("no wave", "no wave") == "no wave"


# -- where the probe was ----------------------------------------------------------------------------------------------


def test_a_signal_is_its_insertions_only_while_the_probe_was_there(tmp_path):
    """The recording goes on after the probe was taken out, and begins before it was put in."""
    whole = found(tmp_path, "mua", ON, 0, 20)
    runs = _blocks((1, 5), (6, 9), (10, 15))
    away = [(1.0, 5.0, "not_inserted"), (10.0, 15.0, "position_uncertain")]
    part = join("mua", "P", [whole], runs, ON, own=_blocks((6, 9)), away=away)
    assert (part.state, part.reason) == ("present", "")
    assert _times(part)[[0, -1]].tolist() == [6.0, 8.999] and part.n_samples == 3000
    assert part.gaps == tuple(away)
    # Inside one run too, should a place's time ever end there.
    away = [(1, 2, "not_inserted"), (3, 5, "not_inserted")]
    part = join("mua", "P", [whole], _blocks((1, 5)), ON, own=_blocks((2, 3)), away=away)
    assert part.gaps == ((1.0, 2.0, "not_inserted"), (pytest.approx(3.0), 5.0, "not_inserted"))
    assert part.n_samples == 1000


def test_a_recording_of_the_probe_elsewhere_fails_nothing(tmp_path):
    """The second file could not be made, and has other sites: neither is this insertion's."""
    runs, own, away = _blocks((1, 5), (6, 9)), _blocks((1, 5)), [(6, 9, "not_inserted")]
    first = found(tmp_path, "lfp", ON, 0, 5.5)
    for second in (Found("b", 5.8, 9, problem="bad"), found(tmp_path, "lfp", [385, 3, 386, 2], 5.8, 9, name="b")):
        part = join("lfp", "P", [first, second], runs, ON, own=own, away=away)
        assert (part.state, part.reason, part.gaps) == ("present", "", ((6.0, 9.0, "not_inserted"),))
    # A file that failed and goes on after the probe left failed only until then.
    second = Found("b", 4, 9, problem="bad")
    part = join("lfp", "P", [found(tmp_path, "lfp", ON, 0, 3.9, name="c"), second], runs, ON, own=own, away=away)
    assert part.state == "partial" and [gap[2] for gap in part.gaps] == ["failed", "not_inserted"]


@pytest.mark.parametrize(("own", "runs", "words"), [
    ((), ((1, 5),), "was not at this insertion"), (((10, 12),), ((1, 5), (10, 12)), "recorded nothing")])
def test_an_insertion_of_which_nothing_was_recorded(tmp_path, own, runs, words):
    segments = [found(tmp_path, "lfp", ON, 0, 9), Found("b", 9.5, 9.9, problem="bad")]
    state, reason = _absent(join("lfp", "P", segments, _blocks(*runs), ON, own=_blocks(*own)))
    assert state == "no_samples" and words in reason
    # Why it was not there, where that is known better.
    assert _absent(join("lfp", "P", segments, _blocks((1, 5)), ON, own=_blocks(), nowhere="moved in run 1")) == (
        "no_samples", "moved in run 1")


# -- why there is none ------------------------------------------------------------------------------------------------


def _absent(part) -> tuple:
    assert part.state in STATES and not part.has_signal
    assert (part.pieces, part.gaps, part.electrodes, part.labels, part.n_samples) == ((), (), (), {}, 0)
    assert (part.scale_uv, part.rate_hz, part.edge_ms, part.reference) == (None, None, None, "")
    return part.state, part.reason


def test_blocks_that_hold_no_sample(tmp_path):
    one = found(tmp_path, "lfp", ON, 0, 5, gaps=[(1, 3)])
    state, reason = _absent(join("lfp", "P", [one], _blocks((1.5, 2.5), (6, 7)), ON))
    assert state == "no_samples" and "recorded nothing" in reason


def test_a_segment_without_a_signal_is_a_gap_where_another_has_one(tmp_path):
    bad = Found("b", 6, 9, problem="too short")
    part = join("lfp", "P", [bad, found(tmp_path, "lfp", ON, 0, 5)], _blocks((4, 8)), ON)
    assert (part.state, part.reason, part.has_signal) == ("partial", "too short", True)
    # The restart before it is in the same gap.
    assert part.gaps == ((pytest.approx(5), 8, "failed"),)


def test_no_segment_with_a_signal():
    bad, stimulated = Found("a", 0, 5, problem="bad"), Found("b", 6, 9, problem="stimulated", stimulated=True)
    assert _absent(join("lfp", "P", [bad], _blocks((0, 9)), ON)) == ("failed", "bad")
    assert _absent(join("lfp", "P", [stimulated], _blocks((0, 9)), ON)) == ("stimulated", "stimulated")
    assert _absent(join("lfp", "P", [bad, stimulated, bad], _blocks((0, 9)), ON)) == ("failed", "bad; stimulated")


def test_sites_that_changed_or_that_the_file_has_no_row_for(tmp_path):
    segments = [found(tmp_path, "lfp", ON, 0, 5), found(tmp_path, "lfp", [385, 3, 386, 2], 6, 9, name="b")]
    state, reason = _absent(join("lfp", "P", segments, _blocks((0, 9)), {*ON, 2}))
    assert state == "sites_differ" and "changed" in reason
    # A segment that gives no sample changes nothing.
    assert join("lfp", "P", segments, _blocks((0, 5)), ON).state == "present"
    for sites in ((), {385, 3, 386}):
        state, reason = _absent(join("lfp", "P", segments[:1], _blocks((0, 9)), sites))
        assert state == "sites_differ" and "electrode table" in reason


def test_segments_that_do_not_belong_together(tmp_path):
    first = found(tmp_path, "mua", ON, 0, 5)
    other = found(tmp_path, "mua", ON, 6, 9, name="b", highpass_hz=250.0)
    assert _absent(join("mua", "P", [first, other], _blocks((0, 9)), ON)) == (
        "failed", "its SpikeGLX files were not all filtered alike")
    slower = found(tmp_path, "mua", ON, 6, 9, name="e", rate_hz=990.0)
    assert join("mua", "P", [first, slower], _blocks((0, 9)), ON).state == "failed"
    # Nor is a rate a few millionths off, after a new calibration: the first file's is said, and the times hold.
    near = found(tmp_path, "mua", ON, 6, 9, name="f", rate_hz=1000.02)
    part = join("mua", "P", [first, near], _blocks((0, 9)), ON)
    assert (part.state, part.rate_hz) == ("present", 1000.0)
    assert join("mua", "P", [near, first], _blocks((0, 9)), ON).rate_hz == 1000.0
    # A label or a threshold is no other filter.
    same = found(tmp_path, "mua", ON, 6, 9, name="c", labels=None, dead=-0.4)
    assert join("mua", "P", [first, same], _blocks((0, 9)), ON).state == "present"
    over = found(tmp_path, "mua", ON, 4.999, 9, name="d")
    assert _absent(join("mua", "P", [first, over], _blocks((0, 9)), ON)) == (
        "failed", "two of its SpikeGLX files overlap in session time")


def test_a_file_that_is_not_the_one_written_stops_the_build(tmp_path):
    one = found(tmp_path, "lfp", ON, 0, 5)
    one.path.write_bytes(one.path.read_bytes()[:-1] + b"?")
    with pytest.raises(Damaged):
        join("lfp", "P", [one], _blocks((0, 9)), ON)


# -- words ------------------------------------------------------------------------------------------------------------


def test_the_filters_are_what_the_files_say_and_name_every_channel_made_of_its_neighbours(tmp_path):
    good = {electrode: ("good", False) for electrode in ON}
    segments = [found(tmp_path, "mua", ON, 0, 3),
                found(tmp_path, "mua", ON, 4, 6, name="b", labels={**good, 386: ("dead", True)}),
                found(tmp_path, "mua", ON, 7, 9, name="c", labels={**good, 3: ("dead", True), 386: ("dead", True)})]
    part = join("mua", "P", segments, _blocks((0, 9)), ON)
    butterworth = {"family": "butterworth", "both_ways": True}
    assert part.filters == (
        {"kind": "align"}, {"kind": "highpass", "order": 5, "corners_hz": [300.0], **butterworth},
        {"kind": "interpolate", "electrodes": [3, 386]}, {"kind": "reference", "mode": "global_cmr"},
        {"kind": "bandpass", "order": BAND_ORDER, "corners_hz": [500.0, 5000.0], **butterworth}, {"kind": "rectify"},
        {"kind": "lowpass", "order": LOWPASS_ORDER, "corners_hz": [400.0], **butterworth},
        {"kind": "keep_one_in", "n": 30})
    assert part.reference == "global_cmr"
    # The segments that give no sample have no say.
    assert "interpolate" not in [step["kind"] for step in join("mua", "P", segments, _blocks((0, 3)), ON).filters]


def test_the_filters_in_words():
    """Each kind of step that a signal file says of itself has its words."""
    from wl_xsavefile.ephys import chain, signals
    from wl_xsavefile.ephys.params import MODELS

    ap, mua = (MODELS[name].model_validate({}) for name in ("preprocessing_ap", "mua"))
    steps = [*chain.steps(ap, True, [3, 386]), *signals.steps(30_000.0, "mua", mua)]
    assert filtering_words(steps) == (
        f"the channels aligned in time, highpass 300 Hz (Butterworth, order 5, forward and backward), 2 bad channel(s) "
        f"interpolated, the median of the probe's usable channels taken from each, bandpass 500-5000 Hz (Butterworth, "
        f"order {BAND_ORDER}, forward and backward), rectified, lowpass 400 Hz (Butterworth, order {LOWPASS_ORDER}, "
        "forward and backward), one sample in 30 kept")


@pytest.mark.parametrize("words, safe", [
    ("/Volumes/My Disk/lab x/run_t0.imec0.lf.bin: 3 bytes", "run_t0.imec0.lf.bin: 3 bytes"),
    ("cannot read '/scratch/a/b.bin' (/scratch/a/c.meta)", "cannot read 'c.meta)"),
    (r"C:\data\someone\b.bin is cut", "b.bin is cut"),
    ("the path was cut at /Users/someone", "the path was cut at "),
    ("the path was cut at /home/someone/x.bin", "the path was cut at /x.bin"),
    ("10 uV/bit and 3/4 of 5 km/h", "10 uV/bit and 3/4 of 5 km/h"),
    ("label channel 300, and this probe has 96", "label channel 300, and this probe has 96"),
])
def test_words_name_no_folder_of_a_machine(words, safe):
    assert safe_words(words) == safe
