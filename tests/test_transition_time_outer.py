"""
Transmitter transition time of a PAM-4 signal (IEEE P802.3dj, 180.9.12): the
slower of the 20% to 80% rise and the 80% to 20% fall of the outer OMA, on the
rising edge within 00000333333 and the falling edge within 33333000000.
"""
import os
import warnings

import numpy as np
import pytest
from scipy.stats import norm

from stateye import IdealEye

SPS = 32
DATARATE_GBPS = 50
DT_SEC = 1 / (DATARATE_GBPS * 1e9) / SPS
RISING = [0] * 5 + [3] * 6
FALLING = [3] * 5 + [0] * 6


def measure(wvf):
    eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=DT_SEC, format="PAM4")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eye.add_data(wvf, "mW")
        m, counts = eye.get_measurements(), eye.get_measurement_counts()
    # Times in unit intervals
    names = ("rise_time_20-80_outer", "fall_time_80-20_outer", "transition_time_outer")
    return {name: m[name] / eye.period for name in names}, {name: counts[name] for name in names}


def test_gaussian_edges_of_ssprq():
    """
    A step through a gaussian filter of standard deviation s goes from 20% to
    80% in (z(0.8) - z(0.2)) * s, where z is the normal quantile.
    """
    symbols = np.loadtxt(os.path.join(os.path.dirname(__file__), "SSPRQ_sequence.csv")).astype(int)
    std_ui = 0.2
    t = np.arange(-4 * SPS, 4 * SPS + 1)
    kernel = norm.pdf(t, scale=std_ui * SPS)
    wvf = np.convolve(np.repeat(0.2 + symbols / 3, SPS), kernel / kernel.sum(), mode="same")

    m, counts = measure(wvf)
    expected = (norm.ppf(0.8) - norm.ppf(0.2)) * std_ui
    assert m["rise_time_20-80_outer"] == pytest.approx(expected, rel=2e-3)
    assert m["fall_time_80-20_outer"] == pytest.approx(expected, rel=2e-3)
    assert m["transition_time_outer"] == pytest.approx(expected, rel=2e-3)
    # SSPRQ has each of the two sequences twice
    assert counts == {"rise_time_20-80_outer": 2, "fall_time_80-20_outer": 2, "transition_time_outer": 2}


def ramped_waveform(symbols, ramp_ui):
    """
    A waveform that goes from each symbol's level to the next in a straight
    line.  `ramp_ui(k)` is how long that takes, in UI, for the edge between
    symbols k - 1 and k; the edge is centred between the two symbols.
    """
    levels = 0.5 + np.asarray(symbols, dtype=float)
    wvf = np.repeat(levels, SPS)
    for k in range(1, len(symbols)):
        if levels[k] == levels[k - 1]:
            continue
        ramp = ramp_ui(k) * SPS
        n = np.arange(int(np.ceil(k * SPS - ramp / 2)), int(np.floor(k * SPS + ramp / 2)) + 1)
        wvf[n] = levels[k - 1] + (levels[k] - levels[k - 1]) * ((n - k * SPS) / ramp + 0.5)
    return wvf


def sequence_ends(symbols, sequence, edge_at):
    """Index of the symbol after the edge of every occurrence of `sequence`."""
    n = len(sequence)
    return {i + edge_at for i in range(len(symbols) - n + 1) if list(symbols[i : i + n]) == sequence}


def pattern(*inserts, seed=0):
    """Random symbols with the given sequences in between, and runs for the outer OMA."""
    rng = np.random.default_rng(seed)
    symbols = []
    for insert in list(inserts) + [[3] * 8, [0] * 7]:
        block = rng.integers(0, 4, 60)
        # No chance sequences: break up every run of four 0s or 3s
        for i in range(3, len(block)):
            if block[i] in (0, 3) and np.all(block[i - 3 : i] == block[i]):
                block[i] = 1
        block[0], block[-1] = 1, 2
        symbols += block.tolist() + list(insert) + [2, 1]
    return np.array(symbols * 3)


def test_slower_of_the_rise_and_the_fall_on_the_right_edges():
    rise_ui, fall_ui, other_ui = 0.5, 0.8, 0.2
    near_misses = [0] * 4 + [3] * 7, [0] * 6 + [3] * 5, [3] * 4 + [0] * 7, [3] * 6 + [0] * 5
    symbols = pattern(RISING, FALLING, *near_misses)
    rising, falling = sequence_ends(symbols, RISING, 5), sequence_ends(symbols, FALLING, 5)
    assert len(rising) == 3 and len(falling) == 3

    def ramp_ui(k):
        return rise_ui if k in rising else fall_ui if k in falling else other_ui

    m, counts = measure(ramped_waveform(symbols, ramp_ui))
    # 20% to 80% of a straight line takes 0.6 of its length
    assert m["rise_time_20-80_outer"] == pytest.approx(0.6 * rise_ui, rel=1e-6)
    assert m["fall_time_80-20_outer"] == pytest.approx(0.6 * fall_ui, rel=1e-6)
    assert m["transition_time_outer"] == pytest.approx(0.6 * fall_ui, rel=1e-6)
    assert counts == {"rise_time_20-80_outer": 3, "fall_time_80-20_outer": 3, "transition_time_outer": 3}

    # The other way round: the rise is the slower one
    m, _ = measure(ramped_waveform(symbols, lambda k: fall_ui if k in rising else rise_ui if k in falling else other_ui))
    assert m["transition_time_outer"] == pytest.approx(0.6 * fall_ui, rel=1e-6)
    assert m["rise_time_20-80_outer"] == pytest.approx(0.6 * fall_ui, rel=1e-6)


def test_needs_both_edges():
    # Only the rising sequence
    m, counts = measure(ramped_waveform(pattern(RISING), lambda k: 0.5))
    assert m["rise_time_20-80_outer"] == pytest.approx(0.3, rel=1e-6)
    assert np.isnan(m["fall_time_80-20_outer"]) and np.isnan(m["transition_time_outer"])
    assert counts["transition_time_outer"] == 0

    # Neither sequence
    m, counts = measure(ramped_waveform(pattern(), lambda k: 0.5))
    assert all(np.isnan(value) for value in m.values())
    assert all(count == 0 for count in counts.values())
