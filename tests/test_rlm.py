"""
Level separation mismatch ratio (RLM) of a PAM-4 signal, 120D.3.1.2 of IEEE Std
802.3-2022, from the mean level of each symbol at the sampling instant.
"""
import numpy as np
import pytest

from stateye import IdealEye
from stateye.measurements.histogram_analysis import compute_rlm

SPS = 32


def make_eye(levels, symbols=None, isi=0.0, before=1, after=1, seed=2):
    """Flat symbols with short edges.  `isi` of the previous symbol's level is added to each."""
    if symbols is None:
        symbols = np.random.default_rng(seed).integers(0, 4, 4000)
    values = np.asarray(levels, dtype=float)[symbols]
    values = values + isi * np.roll(values, 1)
    wvf = np.convolve(np.pad(np.repeat(values, SPS), 4, mode="edge"), np.ones(9) / 9, mode="valid")
    eye = IdealEye(
        datarate_gbps=50,
        dt_sec=1 / 50e9 / SPS,
        format="PAM4",
        num_bits_to_filter_on_before=before,
        num_bits_to_filter_on_after=after,
    )
    eye.add_data(wvf, "mW")
    return eye


@pytest.mark.parametrize(
    "levels, expected",
    [
        ([0, 1 / 3, 2 / 3, 1], 1.0),
        ([0, 0.3, 0.7, 1], 0.8),  # ES1 = ES2 = 0.4, so 2 - 3 ES
        ([0, 0.36, 0.64, 1], 0.84),  # ES1 = ES2 = 0.28, so 3 ES
        ([0, 0.3, 2 / 3, 1], 0.8),  # only the 1 level is off
        ([0, 1 / 3, 0.7, 1], 0.8),  # only the 2 level is off
        ([0, 0.36, 2 / 3, 1], 0.84),
        ([0, 1 / 3, 0.64, 1], 0.84),
    ],
)
def test_levels(levels, expected):
    assert make_eye(levels).get_measurements()["rlm"] == pytest.approx(expected, abs=1e-3)
    # An offset does not change it
    assert make_eye(np.array(levels) + 5).get_measurements()["rlm"] == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("before, after", [(0, 0), (2, 0), (0, 1)])
def test_one_level_per_symbol_whatever_the_pattern_filter(before, after):
    """
    With inter-symbol interference each symbol has several levels, one for each
    pattern.  Each symbol's level is the mean over all of its samples, not
    over the patterns (the 3 mostly follows a 3 here).
    """
    rng = np.random.default_rng(3)
    symbols = rng.integers(0, 4, 4000)
    symbols[1::2] = np.where(rng.random(2000) < 0.4, symbols[::2], symbols[1::2])
    levels, isi = np.array([0, 0.3, 0.7, 1.0]), 0.1
    values = levels[symbols] + isi * levels[np.roll(symbols, 1)]
    V0, V1, V2, V3 = [np.mean(values[symbols == v]) for v in range(4)]
    es1, es2 = (V1 - (V0 + V3) / 2) / ((V0 - V3) / 2), (V2 - (V0 + V3) / 2) / ((V3 - V0) / 2)
    expected = min(3 * es1, 3 * es2, 2 - 3 * es1, 2 - 3 * es2)
    eye = make_eye(levels, symbols, isi, before, after)
    assert eye.get_measurements()["rlm"] == pytest.approx(expected, abs=2e-3)


def histogram(levels, weights=(1, 1, 1, 1)):
    y = np.linspace(-1, 2, 301)
    samples = np.zeros((3, len(y), 4))
    for symbol, (level, weight) in enumerate(zip(levels, weights)):
        samples[1, np.argmin(np.abs(y - level)), symbol] = weight
        samples[0, 0, symbol] = samples[2, 5, symbol] = 7  # other times do not count
    return {"hd_symbol": samples, "y": y, "sidx": 1}


def test_not_defined():
    assert compute_rlm(histogram([0, 0.3, 0.7, 1.0])) == pytest.approx(0.8)
    for missing in range(4):
        assert np.isnan(compute_rlm(histogram([0, 0.3, 0.7, 1.0], [int(v != missing) for v in range(4)])))
    assert np.isnan(compute_rlm(histogram([0.5, 0.3, 0.7, 0.5])))


def test_nrz_has_no_rlm():
    eye = IdealEye(datarate_gbps=50, dt_sec=1 / 50e9 / SPS, format="NRZ")
    eye.add_data(np.repeat(np.random.default_rng(0).integers(0, 2, 1000), SPS) + 0.5, "mW")
    assert np.isnan(eye.get_measurements()["rlm"])


def test_scaled_and_reloaded_eyes(tmp_path):
    eye = make_eye([0, 0.3, 0.7, 1])
    before = eye.get_measurements()["rlm"]
    path = str(tmp_path / "eye.h5")
    eye.save_copy(path)
    loaded = IdealEye(datarate_gbps=50, dt_sec=1 / 50e9 / SPS, format="PAM4")
    loaded.load_hdf5_dataset(filename=path)
    assert loaded.get_measurements()["rlm"] == before
    eye.scale_eye(2.5)
    assert eye.get_measurements()["rlm"] == pytest.approx(before, abs=1e-9)
    assert eye.get_measurement_units()["rlm"] is None
