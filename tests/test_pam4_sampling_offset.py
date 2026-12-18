"""
In "adaptive" mode, IdealEye samples a PAM-4 signal where the smallest of its
three eyes is most open.  The openings are checked here against the symbols
that were sent, which the clock recovery does not know.
"""
import warnings

import numpy as np
import pytest
from scipy.signal import lfilter

from stateye import IdealEye
from stateye.ideal_cdr import four_levels, lock_ideal_cdr, pam4_sampling_offset

SPS = 32
DATARATE_GBPS = 50
DT_SEC = 1 / (DATARATE_GBPS * 1e9) / SPS
EVEN_LEVELS = np.array([0.0, 1.0, 2.0, 3.0]) / 3
COMPRESSED_LEVELS = np.array([0.0, 0.36, 0.70, 1.0])


def pam4_waveform(bandwidth, npoles=1, levels=EVEN_LEVELS, noise=0.0, num_symbols=4000, seed=7):
    """
    Random PAM-4 symbols through `npoles` one-pole low-pass filters, each with
    a 3 dB bandwidth of `bandwidth` times the symbol rate.
    """
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, 4, num_symbols)
    wvf = np.repeat(levels[symbols], SPS)
    decay = np.exp(-2 * np.pi * bandwidth / SPS)
    for _ in range(npoles):
        wvf = lfilter([1 - decay], [1, -decay], wvf - wvf[0]) + wvf[0]
    wvf = wvf + rng.normal(0, noise, wvf.size)
    return symbols, wvf + 0.2


def smallest_eye_opening(wvf, symbols, phase):
    """
    The smallest of the three eye openings if symbol k is sampled at sample
    k * SPS + phase: for each pair of neighbouring levels, the lowest samples of
    the upper one minus the highest samples of the lower one (mean of 1%).
    """
    n = (len(wvf) - phase) // SPS
    samples, sent = wvf[phase + SPS * np.arange(n)], symbols[:n]
    openings = []
    for level in range(3):
        above, below = np.sort(samples[sent == level + 1]), np.sort(samples[sent == level])
        openings.append(np.mean(above[: len(above) // 100 + 1]) - np.mean(below[-(len(below) // 100 + 1) :]))
    return min(openings)


def sampling_phase(wvf, mode="adaptive"):
    """The sample, within the unit interval, where IdealEye samples the waveform."""
    eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=DT_SEC, format="PAM4", sampling_offset_mode=mode)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eye.add_data(wvf, "mW")
    threshold = np.mean(wvf)
    edge_offset, _ = lock_ideal_cdr(
        time=np.arange(len(wvf)) * DT_SEC,
        wvf=wvf,
        threshold=threshold,
        one_threshold=threshold,
        zero_threshold=threshold,
        samples_per_symbol=SPS,
    )
    return int(round(edge_offset + eye.sampling_offset)) % SPS


def opening_at(wvf, symbols, phase):
    # The filters delay the signal by less than one unit interval
    return max(smallest_eye_opening(wvf, symbols, phase), smallest_eye_opening(wvf, symbols, phase + SPS))


@pytest.mark.parametrize(
    "bandwidth, npoles, levels, noise",
    [
        (1.5, 1, EVEN_LEVELS, 0.0),
        (0.5, 1, EVEN_LEVELS, 0.02),
        (0.4, 1, EVEN_LEVELS, 0.01),  # from here down a symbol cannot be told from its mean over the UI
        (0.35, 1, EVEN_LEVELS, 0.01),
        (0.3, 1, EVEN_LEVELS, 0.0),
        (0.35, 1, COMPRESSED_LEVELS, 0.01),
        (0.6, 2, EVEN_LEVELS, 0.02),
        (0.6, 2, COMPRESSED_LEVELS, 0.01),
        (0.8, 3, EVEN_LEVELS, 0.03),
    ],
)
def test_adaptive_sampling_point_is_where_the_smallest_eye_is_most_open(bandwidth, npoles, levels, noise):
    symbols, wvf = pam4_waveform(bandwidth, npoles, levels, noise)
    best = max(smallest_eye_opening(wvf, symbols, phase) for phase in range(2 * SPS))
    assert best > 0.05  # the eye is open somewhere

    chosen = opening_at(wvf, symbols, sampling_phase(wvf))
    assert chosen == pytest.approx(best, abs=0.01)


def test_adaptive_sampling_opens_the_eye_more_than_half_ui():
    symbols, wvf = pam4_waveform(0.35, noise=0.01)
    adaptive = opening_at(wvf, symbols, sampling_phase(wvf, "adaptive"))
    half_ui = opening_at(wvf, symbols, sampling_phase(wvf, "half_ui"))
    assert adaptive > half_ui + 0.05


def test_fewer_symbol_errors_with_adaptive_sampling_than_with_half_ui():
    _, wvf = pam4_waveform(0.35, noise=0.02, num_symbols=20000)
    ser = {}
    for mode in ("adaptive", "half_ui"):
        eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=DT_SEC, format="PAM4", sampling_offset_mode=mode)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eye.add_data(wvf, "mW")
            ser[mode] = eye.get_measurements()["vertical_ser"]
    assert 0 < ser["adaptive"] < 0.5 * ser["half_ui"]


def test_four_levels():
    rng = np.random.default_rng(0)
    means = np.array([-1.0, 0.1, 0.9, 2.5])
    samples = np.sort(np.concatenate([rng.normal(mean, 0.05, 500) for mean in means]))
    levels, spread = four_levels(samples)
    assert levels == pytest.approx(means, abs=0.01)
    assert spread == pytest.approx(2000 * 0.05**2, rel=0.1)


def test_sampling_offset_falls_back_to_half_ui_without_four_levels():
    rng = np.random.default_rng(1)
    two_levels = np.repeat(rng.integers(0, 2, 500).astype(float), SPS)
    assert pam4_sampling_offset(two_levels, 0, SPS) == SPS // 2
    assert pam4_sampling_offset(np.zeros(100 * SPS), 0, SPS) == SPS // 2
    assert pam4_sampling_offset(np.arange(3.0 * SPS), 0, SPS) == SPS // 2


def test_sampling_offset_of_a_square_pam4_signal_is_half_ui():
    """Every phase is as good as another, so the middle of the unit interval is taken."""
    rng = np.random.default_rng(2)
    wvf = np.repeat(rng.integers(0, 4, 500) / 3, SPS)
    assert pam4_sampling_offset(wvf, 0, SPS) == SPS // 2
    # An edge found before the first sample
    assert pam4_sampling_offset(wvf, -SPS, SPS) == SPS // 2
