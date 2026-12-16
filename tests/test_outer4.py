"""
Outer OMA, extinction ratio and TDECQ estimated from runs of four 3s and four
0s (the "outer4" measurements), for patterns such as PRBS9Q that have no runs
of seven 3s and six 0s.
"""
import os
import warnings

import numpy as np
import pytest

from sample_signals.generate_signals import generate_data_with_filtered_noise
from stateye import IdealEye

DATARATE_GBPS = 112
SAMPLES_PER_SYMBOL = 32
DT_SEC = 1 / (DATARATE_GBPS * 1e9) / SAMPLES_PER_SYMBOL
OMA = 1.0
P0 = 0.2  # level of the 0 symbols, so the extinction ratio is defined


def prbs9q(num_periods):
    """PRBS9Q: PRBS9 (x^9 + x^5 + 1) in Gray-coded pairs of bits, 511 symbols per period."""
    state, bits = [1] * 9, []
    for _ in range(2 * 511):
        bits.append(state[-1])
        state = [state[8] ^ state[4]] + state[:-1]
    gray = {(0, 0): 0, (0, 1): 1, (1, 1): 2, (1, 0): 3}
    symbols = [gray[(bits[2 * i], bits[2 * i + 1])] for i in range(511)]
    return np.tile(symbols, num_periods)


def ssprq():
    path = os.path.join(os.path.dirname(__file__), "SSPRQ_sequence.csv")
    return np.loadtxt(path, skiprows=1)


def measure(symbols, seed=1):
    np.random.seed(seed)
    wvf = generate_data_with_filtered_noise(
        samples_per_symbol=SAMPLES_PER_SYMBOL,
        nbits=0,
        amplitude=OMA,
        std=0.05,
        dt_sec=DT_SEC,
        bw_3db_Hz=0.58 * DATARATE_GBPS * 1e9,
        npoles=4,
        format="PAM4",
        bit_pattern=np.asarray(symbols) * OMA / 3,
    )
    eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=DT_SEC, format="PAM4", sampling_offset_mode="adaptive")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eye.add_data(wvf + P0, "mW")
        return eye.get_measurements()


def test_prbs9q_has_runs_of_four_but_not_of_six():
    symbols = prbs9q(1)
    for value in (0, 3):
        runs = np.diff(np.flatnonzero(np.diff(np.concatenate(([0], symbols == value, [0])))))[::2]
        assert 4 <= runs.max() < 6


def test_outer4_measurements_on_prbs9q():
    m = measure(prbs9q(40))
    # The standard measurements need longer runs than PRBS9Q has
    assert np.isnan(m["oma_outer"])
    assert np.isnan(m["tdecq_outer"])

    assert m["oma_outer4"] == pytest.approx(OMA, rel=0.01)
    assert m["zero_level_outer4"] == pytest.approx(P0, abs=0.01)
    assert m["three_level_outer4"] == pytest.approx(P0 + OMA, abs=0.01)
    assert m["extinction_ratio_outer4"] == pytest.approx(10 * np.log10((P0 + OMA) / P0), abs=0.1)
    assert 0 < m["tdecq_outer4"] < 3


def test_outer4_agrees_with_outer_on_ssprq():
    m = measure(ssprq())
    assert m["oma_outer4"] == pytest.approx(m["oma_outer"], rel=0.01)
    assert m["extinction_ratio_outer4"] == pytest.approx(m["extinction_ratio_outer"], abs=0.1)
    assert m["tdecq_outer4"] == pytest.approx(m["tdecq_outer"], abs=0.1)
