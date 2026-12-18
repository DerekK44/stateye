import warnings

import numpy as np
import pytest

from stateye import IdealEye
from stateye.measurements.histogram_analysis import columns_in_window

SAMPLES_PER_SYMBOL = 32


def test_columns_in_window():
    ui = np.arange(256) / 256
    mask = columns_in_window(ui, 0.4, 0.04)
    assert np.array_equal(mask, (ui > 0.38) & (ui < 0.42))
    assert mask.sum() == 10

    # No column lies inside the window: fall back to the nearest one
    ui = np.arange(8) / 8
    assert np.flatnonzero(columns_in_window(ui, 0.4, 0.04)).tolist() == [3]  # 0.375 UI
    assert np.flatnonzero(columns_in_window(ui, 0.6, 0.04)).tolist() == [5]  # 0.625 UI


@pytest.mark.parametrize("format, key", [("NRZ", "tdec_xp"), ("PAM4", "tdecq_outer")])
def test_tdec_does_not_depend_on_a_fine_time_grid(format, key):
    """TDEC and TDECQ exist, and are similar, for any number of time bins."""
    rng = np.random.default_rng(1)
    top = 1 if format == "NRZ" else 3
    symbols = rng.integers(0, top + 1, 3000).astype(float)
    for k in range(200, 3000, 400):  # runs of the top and bottom level, needed for the OMA
        symbols[k : k + 8] = top
        symbols[k + 20 : k + 28] = 0
    wvf = np.convolve(np.repeat(symbols, SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    wvf += 0.5 + rng.normal(0, 0.03, wvf.size)

    values = {}
    for nx in (8, 16, 32, 256):
        eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=2.0, format=format, nx=nx)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eye.add_data(wvf, "mV")
            values[nx] = eye.msmts[key]

    for nx, value in values.items():
        assert np.isfinite(value), nx
        assert abs(value - values[256]) < 0.05, (nx, value, values[256])  # dB


def test_tdecq_does_not_depend_on_the_amplitude_grid():
    rng = np.random.default_rng(2)
    symbols = rng.integers(0, 4, 4000).astype(float)
    for k in range(200, 4000, 400):  # runs of the top and bottom level, needed for the OMA
        symbols[k : k + 8] = 3
        symbols[k + 20 : k + 28] = 0
    wvf = np.convolve(np.repeat(symbols, SAMPLES_PER_SYMBOL), np.ones(24) / 24, mode="same")
    wvf += 0.5 + rng.normal(0, 0.03, wvf.size)

    values = {}
    for ny in (256, 1024, 4096):
        eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=2.0, format="PAM4", ny=ny)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eye.add_data(wvf, "mV")
            values[ny] = eye.msmts["tdecq_outer"]

    for ny, value in values.items():
        assert np.isfinite(value), ny
        assert abs(value - values[4096]) < 0.02, (ny, value, values[4096])  # dB
