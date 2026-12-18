"""
The outer OMA levels are taken over the central 2 UI of the first 7 UI of every
run of 7 or more threes, and of the first 6 UI of every run of 6 or more zeros
(IEEE P802.3dj).  A run that is longer is measured over the same 2 UI, so the
result does not depend on how long the runs of the test pattern are.
"""
import warnings

import numpy as np
import pytest
from scipy.signal import lfilter

from stateye import IdealEye
from stateye.measurements.waveform_analysis import compute_oma_outer

SPS = 16


def drifting_runs(runs, three_drift, zero_drift):
    """
    A waveform whose level drifts along every run: `three_drift` per UI since
    the start of a run of threes, `zero_drift` per UI for a run of zeros.  The
    runs are separated by a 1 and a 2.
    """
    symbols = [1, 2]
    for value, length in runs:
        symbols += [value] * length + [1, 2]
    symbols = np.array(symbols)

    wvf = np.repeat(symbols.astype(float), SPS)
    position = 2
    for value, length in runs:
        ui_since_start = np.arange(length * SPS) / SPS
        drift = three_drift if value == 3 else zero_drift
        wvf[position * SPS : (position + length) * SPS] += drift * ui_since_start
        position += length + 2

    sampling_indices = (np.arange(len(symbols)) + 0.5) * SPS
    return symbols, wvf, sampling_indices


def mean_ui_in_window(first_ui, last_ui):
    """Mean of the time since the start of a run (in UI) over the samples of a window."""
    return np.mean(np.arange(round(first_ui * SPS), round(last_ui * SPS)) / SPS)


@pytest.mark.parametrize(
    "three_run_length, zero_run_length, suffix, three_window, zero_window",
    [
        (7, 6, "outer", (2.5, 4.5), (2, 4)),
        (4, 4, "outer4", (1, 3), (1, 3)),
    ],
)
def test_levels_come_from_the_start_of_every_run(three_run_length, zero_run_length, suffix, three_window, zero_window):
    three_drift, zero_drift = 0.1, -0.05
    runs = [
        (3, three_run_length),
        (0, zero_run_length),
        (3, three_run_length + 5),
        (0, zero_run_length + 8),
        (3, three_run_length + 1),
        (0, zero_run_length + 2),
    ]
    symbols, wvf, sampling_indices = drifting_runs(runs, three_drift, zero_drift)
    msmts, counts = {}, {}
    compute_oma_outer(
        wvf[sampling_indices.astype(int)], symbols, wvf, sampling_indices, SPS, msmts, counts,
        three_run_length=three_run_length, zero_run_length=zero_run_length, suffix=suffix,
    )

    # Every run gives the same level, whatever its length
    p3 = 3 + three_drift * mean_ui_in_window(*three_window)
    p0 = 0 + zero_drift * mean_ui_in_window(*zero_window)
    assert msmts[f"three_level_{suffix}"] == pytest.approx(p3, abs=1e-12)
    assert msmts[f"zero_level_{suffix}"] == pytest.approx(p0, abs=1e-12)
    assert msmts[f"oma_{suffix}"] == pytest.approx(p3 - p0, abs=1e-12)
    assert counts[f"three_level_{suffix}"] == 3
    assert counts[f"zero_level_{suffix}"] == 3


def test_a_run_that_is_too_short_is_not_used():
    symbols, wvf, sampling_indices = drifting_runs([(3, 7), (0, 6), (3, 6), (0, 5)], 0.1, -0.05)
    msmts, counts = {}, {}
    compute_oma_outer(wvf[sampling_indices.astype(int)], symbols, wvf, sampling_indices, SPS, msmts, counts)
    assert counts["three_level_outer"] == 1
    assert counts["zero_level_outer"] == 1
    assert msmts["three_level_outer"] == pytest.approx(3 + 0.1 * mean_ui_in_window(2.5, 4.5), abs=1e-12)


def slowly_settling_eye(extra_run_length):
    """
    A PAM-4 signal that takes several UI to settle after each edge, with runs of
    7 + `extra_run_length` threes and 6 + `extra_run_length` zeros between
    blocks of random symbols.  These are the only runs of 4 or more.
    """
    datarate_gbps = 50
    dt_sec = 1 / (datarate_gbps * 1e9) / SPS
    rng = np.random.default_rng(3)
    symbols = []
    for _ in range(6):
        for value, length in ((3, 7), (0, 6)):
            block = rng.integers(0, 4, 80)
            block[0] = block[-1] = 1
            # No runs by chance: how settled those are depends on what came before
            for i in range(3, len(block)):
                if block[i] in (0, 3) and np.all(block[i - 3 : i] == block[i]):
                    block[i] = 1
            symbols += block.tolist() + [value] * (length + extra_run_length)
    symbols += [1] * 40
    ideal = np.repeat(np.array(symbols) / 3, SPS)

    # 6% of every step settles with a time constant of 3 UI
    decay = np.exp(-1 / (3 * SPS))
    slow = lfilter([1 - decay], [1, -decay], ideal - ideal[0]) + ideal[0]
    wvf = 0.94 * ideal + 0.06 * slow + 0.2

    eye = IdealEye(datarate_gbps=datarate_gbps, dt_sec=dt_sec, format="PAM4")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eye.add_data(wvf, "mW")
        return eye.get_measurements()


def test_outer_oma_does_not_depend_on_the_length_of_the_runs():
    short, long = slowly_settling_eye(0), slowly_settling_eye(6)
    for key in ("three_level", "zero_level", "oma", "extinction_ratio"):
        for suffix in ("outer", "outer4"):
            assert np.isfinite(short[f"{key}_{suffix}"])
            assert long[f"{key}_{suffix}"] == pytest.approx(short[f"{key}_{suffix}"], rel=1e-6), f"{key}_{suffix}"
