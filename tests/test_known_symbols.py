"""
The symbols that were sent can be given to IdealEye.add_data.  They are aligned
with the waveform, and take the place of the symbols decided by slicing it.
"""
import os
import warnings

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
from scipy.signal import lfilter
from scipy.special import erfc

from stateye import IdealEye
from stateye.ideal_cdr import lock_ideal_cdr
from stateye.measurements.bathtub import to_q_scale
from stateye.symbol_alignment import align_symbols
from test_outer4 import prbs9q

# Closed eyes have no TDEC or TDECQ
pytestmark = pytest.mark.filterwarnings("ignore:compute_tdecq_r", "ignore:compute_tdec_r")

SPS = 32
P0 = 0.3
PRBS9Q = np.asarray(prbs9q(1)).astype(int)  # 511 symbols, with no run of 6 zeros or 7 threes
SSPRQ = np.loadtxt(os.path.join(os.path.dirname(__file__), "SSPRQ_sequence.csv")).astype(int)


def pattern_with_long_runs(num_levels=4, length=3000, seed=11):
    symbols = np.random.default_rng(seed).integers(0, num_levels, length)
    for k in range(100, length, 200):
        symbols[k : k + 9] = 0
        symbols[k + 9 : k + 18] = num_levels - 1
        symbols[k + 18 : k + 27] = 0
    return symbols


def periodic_waveform(symbols, num_symbols, bandwidth=0.6, noise=0.0, seed=0, start=0.0):
    """
    The pattern through a one-pole filter (`bandwidth` relative to the symbol
    rate), from `start` symbols into it, long after the filter has settled.
    """
    settle = 40
    first = round(start * SPS)
    sent = symbols[np.arange(-settle, num_symbols + first // SPS + 1) % len(symbols)]
    levels = P0 + sent / np.max(symbols)
    decay = np.exp(-2 * np.pi * bandwidth / SPS)
    wvf = lfilter([1 - decay], [1, -decay], np.repeat(levels, SPS))[settle * SPS + first :][: num_symbols * SPS]
    if noise:
        noise_wvf = gaussian_filter1d(np.random.default_rng(seed).normal(size=wvf.size), 5)
        wvf = wvf + noise * noise_wvf / np.std(noise_wvf)
    return wvf


def make_eye(wvf, symbols=None, format="PAM4", mode="half_ui", **kwargs):
    kwargs = {"num_bits_to_filter_on_before": 0, "num_bits_to_filter_on_after": 0, **kwargs}
    eye = IdealEye(datarate_gbps=50, dt_sec=1 / 50e9 / SPS, format=format, sampling_offset_mode=mode, **kwargs)
    eye.add_data(wvf, "mW", symbols=symbols)
    return eye


def edge_offset(wvf):
    """
    Position of the recovered clock's edge at the start of the first symbol, in
    samples.  The filter delays it by less than half a unit interval.
    """
    mean = np.mean(wvf)
    edge = lock_ideal_cdr(np.arange(len(wvf)) * 1.0, wvf, mean, mean, mean, SPS)[0]
    return (edge + SPS / 4) % SPS - SPS / 4


def sampled(wvf, sent, start=0):
    """
    The samples in the middle of the unit intervals of the recovered clock, and
    the symbols that were sent there.
    """
    edge = edge_offset(wvf)
    k = np.arange(1, len(wvf) // SPS - 1)
    return np.interp(k * SPS + edge + SPS / 2, np.arange(len(wvf)), wvf), sent[(k + start) % len(sent)]


# --- Alignment ---------------------------------------------------------------


@pytest.mark.parametrize("pattern", [PRBS9Q, SSPRQ, pattern_with_long_runs(), pattern_with_long_runs(2)])
@pytest.mark.parametrize("bandwidth", [0.6, 0.2, 0.07])
def test_alignment_from_any_start(pattern, bandwidth):
    """Less than a period, or several and a part, and however closed the eye is."""
    for start, num_symbols in ((0, 300), (1, 2000), (len(pattern) // 2, 1111), (len(pattern) - 1, 700)):
        wvf = periodic_waveform(pattern, num_symbols, bandwidth, noise=0.02, start=start)
        samples, sent = sampled(wvf, pattern, start)
        symbols, problem = align_symbols(samples, pattern)
        assert problem == ""
        assert np.array_equal(symbols, sent)


def test_pattern_given_more_than_once():
    samples, sent = sampled(periodic_waveform(PRBS9Q, 1500), PRBS9Q)
    assert np.array_equal(align_symbols(samples, np.tile(PRBS9Q, 3)).symbols, sent)


def one_symbol_missing(pattern):
    return np.delete(pattern, len(pattern) // 5)


@pytest.mark.parametrize(
    "sent, given, reason",
    [
        (PRBS9Q, 3 - PRBS9Q, "inverted"),
        # The inverted SSPRQ has a correlation of 0.84 with SSPRQ at some alignment
        (SSPRQ, 3 - SSPRQ, "inverted"),
        (PRBS9Q, np.array([0, 1, 3, 2])[PRBS9Q], "Gray"),
        (pattern_with_long_runs(), np.array([0, 1, 3, 2])[pattern_with_long_runs()], "Gray"),
        (PRBS9Q, SSPRQ, "correlation"),
        (PRBS9Q, np.random.default_rng(0).permutation(PRBS9Q), "correlation"),
        (PRBS9Q, one_symbol_missing(PRBS9Q), "correlation"),
        (SSPRQ[:9000], one_symbol_missing(SSPRQ[:9000]), "does not follow the pattern"),
        (PRBS9Q, np.full(10, 2), "only one level"),
    ],
)
def test_wrong_symbols_are_not_used(sent, given, reason):
    samples, _ = sampled(periodic_waveform(sent, max(8000, len(sent))), sent)
    symbols, problem = align_symbols(samples, given)
    assert symbols is None
    assert reason in problem


def test_ambiguous_alignment():
    # Every sample depends as much on the previous symbol as on its own
    samples = PRBS9Q + 0.98 * np.roll(PRBS9Q, 1)
    symbols, problem = align_symbols(np.tile(samples, 4), PRBS9Q)
    assert symbols is None and "at another one" in problem
    # Too few symbols
    assert align_symbols(PRBS9Q[40:60] + 0.0, PRBS9Q).symbols is None
    # Any 100 symbols can be found, unless there is too much noise to be sure
    samples = PRBS9Q[40:140] + 0.0
    assert np.array_equal(align_symbols(samples, PRBS9Q).symbols, PRBS9Q[40:140])
    assert align_symbols(samples + np.random.default_rng(1).normal(0, 3, 100), PRBS9Q).symbols is None


def test_part_of_the_inverted_pattern_can_be_part_of_the_pattern():
    """SSPRQ holds stretches of its own complement.  The symbols found are the right ones."""
    symbols, problem = align_symbols(SSPRQ[:8000] + 0.0, 3 - SSPRQ)
    assert np.array_equal(symbols, SSPRQ[:8000])


def test_unrelated_waveforms_are_never_aligned():
    rng = np.random.default_rng(3)
    for num_symbols in (30, 40, 60, 100, 200, 1000):
        for _ in range(100):
            assert align_symbols(rng.integers(0, 4, num_symbols) + 0.0, PRBS9Q).symbols is None


@pytest.mark.parametrize("format, bad", [("PAM4", [0, 4]), ("PAM4", [-1, 2]), ("PAM4", [0, 1.5]), ("NRZ", [0, 2]), ("PAM4", []), ("PAM4", [[0, 1]])])
def test_invalid_symbols(format, bad):
    wvf = periodic_waveform(pattern_with_long_runs(2 if format == "NRZ" else 4), 400)
    with pytest.raises(ValueError, match="'symbols' must be"):
        make_eye(wvf, bad, format)


# --- Measurements ------------------------------------------------------------


@pytest.mark.parametrize("mode", ["half_ui", "adaptive"])
@pytest.mark.parametrize("format", ["NRZ", "PAM4"])
def test_open_eye_is_the_same_with_and_without_symbols(format, mode):
    """Every decision is right on an open eye."""
    pattern = pattern_with_long_runs(2 if format == "NRZ" else 4)
    wvf = periodic_waveform(pattern, 4000, bandwidth=0.8, noise=0.01, start=1234.4)
    kwargs = dict(num_bits_to_filter_on_before=1, num_bits_to_filter_on_after=1, ny=512)
    decided, sent = make_eye(wvf, None, format, mode, **kwargs), make_eye(wvf, pattern, format, mode, **kwargs)
    assert np.array_equal(decided.hist_data, sent.hist_data)
    assert decided.sampling_offset == sent.sampling_offset
    before, after = decided.get_measurements(), sent.get_measurements()
    assert before.keys() == after.keys()
    assert np.isfinite(before["oma_8180" if format == "NRZ" else "tdecq_outer"])
    for name in before:
        assert np.allclose(before[name], after[name], rtol=1e-9, atol=1e-12, equal_nan=True), name
    assert decided.get_measurement_counts().keys() == sent.get_measurement_counts().keys()


def test_does_not_depend_on_where_the_waveform_starts():
    """On a nearly closed eye, over a whole number of periods."""
    pattern = pattern_with_long_runs()
    results = []
    for start in (0, 0.3, 1, 777.5, 1500, 2999.9):
        eye = make_eye(periodic_waveform(pattern, 2 * len(pattern), bandwidth=0.3, start=start), pattern)
        # The symbols at the two ends are not all drawn
        counts = np.zeros(4)
        counts[eye.pattern_indices] = eye.pattern_counts
        assert np.max(np.abs(counts - 2 * np.bincount(pattern))) <= 2
        results.append([eye.get_measurements()[name] for name in ("oma_outer", "extinction_ratio_outer", "transition_time_outer", "rlm")])
    assert np.all(np.isfinite(results))
    assert np.array(results) == pytest.approx(np.tile(results[0], (len(results), 1)), rel=2e-3)


def test_outer_oma_of_an_eye_closed_by_isi_is_read_on_the_true_runs():
    pattern = pattern_with_long_runs()
    num_symbols = 4 * len(pattern)
    wvf = periodic_waveform(pattern, num_symbols, bandwidth=0.22, noise=0.02)

    # The central 2 UI of the first 7 (6) UI of each run of 9 threes (zeros),
    # at their places in the pattern, on the recovered clock
    edge = edge_offset(wvf)

    def level(symbol, run_length):
        values = []
        k = 0
        repeated = pattern[np.arange(num_symbols) % len(pattern)]
        change = np.flatnonzero(np.diff(repeated)) + 1
        for first, last in zip(np.append(0, change), np.append(change, num_symbols)):
            if repeated[first] == symbol and last - first >= run_length and first > 0:
                a = first * SPS + edge + SPS * (run_length / 2 - 1)
                values.append(np.mean(wvf[round(a) : round(a + 2 * SPS)]))
                k += 1
        assert k >= 50
        return np.mean(values)

    p3, p0 = level(3, 7), level(0, 6)

    samples, sent = sampled(wvf, pattern)
    decided_eye = make_eye(wvf)
    thresholds = [decided_eye.threshold_lower, decided_eye.threshold, decided_eye.threshold_upper]
    assert np.mean(np.searchsorted(thresholds, samples) != sent) > 0.05  # the eye is closed

    m = make_eye(wvf, pattern).get_measurements()
    assert m["three_level_outer"] == pytest.approx(p3, rel=1e-3)
    assert m["zero_level_outer"] == pytest.approx(p0, rel=2e-3)
    assert m["oma_outer"] == pytest.approx(p3 - p0, rel=1e-3)
    assert m["extinction_ratio_outer"] == pytest.approx(10 * np.log10(p3 / p0), rel=2e-3)
    assert np.isfinite(m["transition_time_outer"])
    # The decisions find other runs
    assert decided_eye.get_measurements()["oma_outer"] != pytest.approx(p3 - p0, rel=1e-2)


def test_no_outer_oma_without_long_runs():
    """PRBS9Q has no run of 6 zeros or 7 threes, but wrong decisions make some."""
    wvf = periodic_waveform(PRBS9Q, 20000, bandwidth=0.25, noise=0.06)
    decided = make_eye(wvf).get_measurements()
    assert np.isfinite(decided["oma_outer"])

    eye = make_eye(wvf, PRBS9Q)
    m, counts = eye.get_measurements(), eye.get_measurement_counts()
    for name in ("oma_outer", "zero_level_outer", "three_level_outer", "extinction_ratio_outer", "transition_time_outer"):
        assert np.isnan(m[name]) and counts[name] == 0, name
    assert np.isnan(m["tdecq_outer"])
    # It does have runs of four
    assert np.isfinite(m["oma_outer4"])


def test_samples_are_sorted_by_the_symbol_sent():
    pattern = pattern_with_long_runs()
    wvf = periodic_waveform(pattern, 4 * len(pattern), bandwidth=0.25, noise=0.03)
    samples, sent = sampled(wvf, pattern)
    levels = np.array([np.mean(samples[sent == v]) for v in range(4)])
    variances = [np.var(samples[sent == v]) for v in range(4)]

    m = make_eye(wvf, pattern).get_measurements()
    assert m["d_lev"] == pytest.approx(levels, abs=2e-3)
    mse = [m[f"{name}_level_mse"] for name in ("zero", "one", "two", "three")]
    assert mse == pytest.approx(variances, rel=0.02)

    # Slicing puts the samples beyond the thresholds with another level
    decided = make_eye(wvf).get_measurements()
    assert np.max(np.abs(decided["d_lev"] - levels)) > 0.01
    assert decided["one_level_mse"] != pytest.approx(variances[1], rel=0.1)


def tdecq_of_samples(wvf, sent, eye):
    """
    TDECQ by Equations (180-8) to (180-14) of IEEE P802.3dj on the samples of
    the waveform and the symbols that were sent, with the sampling windows and
    the thresholds where the eye found them.
    """
    m = eye.get_measurements()
    oma = m["oma_outer"]
    trims = np.array([m[f"tdecq_outer_trim_{name}"] for name in ("lower", "middle", "upper")])
    thresholds = m["average"] + oma * np.array([-1, 0, 1]) / 3 + oma * trims / 100
    above = np.concatenate(([-np.inf], thresholds, [np.inf]))
    k = np.arange(2, len(wvf) // SPS - 2)
    symbols = np.tile(sent[k % len(sent)], 20)
    windows = []
    for center in (-12.5 / eye.nx, 12.5 / eye.nx):  # ten columns of the histogram each
        ui = 0.5 + m["tdecq_outer_shift_ui"] + center + ((np.arange(20) + 0.5) / 20 - 0.5) * 10 / eye.nx
        times = (k + ui[:, None]) * SPS + edge_offset(wvf)
        windows.append(np.interp(times.ravel(), np.arange(len(wvf)), wvf))

    def ser(sigma):
        Q = lambda x: 0.5 * erfc(x / np.sqrt(2))
        return max(np.mean(Q((w - above[symbols]) / sigma) + Q((above[symbols + 1] - w) / sigma)) for w in windows)

    sigma = brentq(lambda s: np.log(ser(s) / eye.tdecq_ser), 1e-3, 0.3)
    return 10 * np.log10(oma / (6 * to_q_scale(eye.tdecq_ser, rho_t=0.75) * sigma))


def test_tdecq_counts_errors_against_the_symbol_sent():
    pattern = SSPRQ[:20000]

    # Closed by inter-symbol interference at the sampling point, but open later
    # in the unit interval, where TDECQ is measured.  A symbol decided wrongly
    # at the sampling point is an error there whatever the noise is.
    wvf = periodic_waveform(pattern, len(pattern), bandwidth=0.42, noise=0.02)
    eye = make_eye(wvf, pattern)
    tdecq = eye.get_measurements()["tdecq_outer"]
    assert tdecq == pytest.approx(tdecq_of_samples(wvf, pattern, eye), abs=0.03)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(make_eye(wvf).get_measurements()["tdecq_outer"])

    # Most open at the sampling point, and limited by noise.  A sample on the
    # wrong side of a threshold counts as a good one of the wrong symbol there.
    levels = np.repeat(P0 + pattern / 3, SPS)
    noise = gaussian_filter1d(np.random.default_rng(0).normal(size=levels.size), 5)
    wvf = gaussian_filter1d(levels, 0.18 * SPS, mode="wrap") + 0.045 * noise / np.std(noise)
    eye = make_eye(wvf, pattern)
    tdecq = eye.get_measurements()["tdecq_outer"]
    assert tdecq == pytest.approx(tdecq_of_samples(wvf, pattern, eye), abs=0.05)
    assert make_eye(wvf).get_measurements()["tdecq_outer"] < tdecq - 0.1


@pytest.mark.parametrize("format, bandwidth", [("PAM4", 0.2), ("NRZ", 0.1)])
def test_adaptive_sampling_point_uses_the_symbols(format, bandwidth):
    """The sampling point is where the smallest eye between the true symbols is most open."""
    num_levels = 2 if format == "NRZ" else 4
    pattern = pattern_with_long_runs(num_levels)
    wvf = periodic_waveform(pattern, 2 * len(pattern), bandwidth, noise=0.03)
    offset = make_eye(wvf, pattern, format, "adaptive").sampling_offset

    edge = edge_offset(wvf)
    k = np.arange(1, len(wvf) // SPS - 2)
    sent = pattern[k % len(pattern)]
    opening = []
    for phase in range(SPS):
        v = np.interp(k * SPS + edge + phase, np.arange(len(wvf)), wvf)
        low, high = [], []
        for symbol in range(num_levels):
            s = np.sort(v[sent == symbol])
            n = (len(k) if format == "NRZ" else len(s)) // 100 + 1
            low.append(np.mean(s[:n]))
            high.append(np.mean(s[-n:]))
        opening.append(np.min(np.array(low[1:]) - np.array(high[:-1])))
    assert np.max(opening) < 0  # closed at every phase
    assert opening[round(offset) % SPS] == pytest.approx(np.max(opening), abs=0.01)
    decided = make_eye(wvf, None, format, "adaptive").sampling_offset
    assert opening[round(decided) % SPS] < opening[round(offset) % SPS] - 0.05


def test_nrz_levels_of_a_closed_eye():
    pattern = pattern_with_long_runs(2)
    wvf = periodic_waveform(pattern, 2 * len(pattern), bandwidth=0.12, noise=0.05)
    samples, sent = sampled(wvf, pattern)
    m = make_eye(wvf, pattern, "NRZ").get_measurements()
    assert m["d_lev"] == pytest.approx([np.mean(samples[sent == v]) for v in range(2)], abs=2e-3)
    # As many runs of 8 as the pattern has
    counts = make_eye(wvf, pattern, "NRZ").get_measurement_counts()
    assert counts["one_level_8180"] == 2 * sum(
        np.all(pattern[k : k + 8] == 1) and pattern[k - 1] == 0 for k in range(1, len(pattern) - 8)
    )


# --- When the symbols cannot be used, and saved eyes -------------------------


def test_warns_and_decides_when_the_symbols_do_not_fit():
    wvf = periodic_waveform(PRBS9Q, 5000, noise=0.01)
    decided = make_eye(wvf)
    for given, reason in ((3 - PRBS9Q, "inverted"), (SSPRQ, "correlation")):
        with pytest.warns(UserWarning, match=f"could not be aligned.*{reason}"):
            eye = make_eye(wvf, given)
        assert np.array_equal(eye.hist_data, decided.hist_data)
        assert not eye.symbols_known


def test_no_warning_when_they_do():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert make_eye(periodic_waveform(SSPRQ, 5000, noise=0.01), SSPRQ).symbols_known


def test_several_waveforms():
    """The levels are of the symbols sent only if those are known for every waveform."""
    pattern = pattern_with_long_runs()
    first = periodic_waveform(pattern, 4000, bandwidth=0.3, noise=0.03, start=10)
    second = periodic_waveform(pattern, 4000, bandwidth=0.3, noise=0.03, start=2222.2, seed=1)
    eye = make_eye(first, pattern)
    eye.add_data(second, "mW", symbols=pattern)
    assert eye.symbols_known
    samples = [sampled(first, pattern, 10), sampled(second[: -SPS], pattern, 2222)]
    both, sent = np.concatenate([s[0] for s in samples]), np.concatenate([s[1] for s in samples])
    assert eye.get_measurements()["one_level_mse"] == pytest.approx(np.var(both[sent == 1]), rel=0.05)

    for order in ((pattern, None), (None, pattern)):
        eye = make_eye(first, order[0])
        eye.add_data(second, "mW", symbols=order[1])
        assert not eye.symbols_known


def test_scaled_and_reloaded_eyes(tmp_path):
    pattern = pattern_with_long_runs()
    wvf = periodic_waveform(pattern, 6000, bandwidth=0.3, noise=0.03)
    eye = make_eye(wvf, pattern)
    before = dict(eye.get_measurements())
    path = str(tmp_path / "eye.h5")
    eye.save_copy(path)
    loaded = IdealEye(datarate_gbps=50, dt_sec=1 / 50e9 / SPS, format="PAM4")
    loaded.load_hdf5_dataset(filename=path)
    assert loaded.symbols_known
    # Measured again from the histograms, not only read back
    after = loaded.get_measurements(force_compute_histogram_statistics=True)
    for name in before:
        assert np.array_equal(before[name], after[name], equal_nan=True), name

    loaded.scale_eye(2.0)
    scaled = loaded.get_measurements()
    assert scaled["one_level_mse"] == pytest.approx(4 * before["one_level_mse"])
    assert scaled["oma_outer"] == pytest.approx(2 * before["oma_outer"])
    assert scaled["rlm"] == pytest.approx(before["rlm"])
