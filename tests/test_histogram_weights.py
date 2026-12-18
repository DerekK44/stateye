"""
Every waveform has the same weight in each time column of the histogram,
whether it is flat there or in the middle of an edge.
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from stateye import IdealEye
from stateye.xiaolin_wu import draw_line

SAMPLES_PER_SYMBOL = 32


def make_waveform(num_symbols=3000, seed=1):
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, 4, num_symbols).astype(float)
    return gaussian_filter1d(np.repeat(symbols, SAMPLES_PER_SYMBOL), sigma=5.0)


@pytest.mark.parametrize("y1", [0.0, 0.5, 3.0, 8.0, 30.0, 90.0, -30.0])
def test_line_weight_is_the_time_it_spends_in_each_column(y1):
    hist = np.zeros((16, 256, 1))
    draw_line(2.0, 100.0, 10.0, 100.0 + y1, hist, nx=16, ny=256, zi=0)
    expected = np.zeros(16)
    expected[2], expected[3:10], expected[10] = 0.5, 1.0, 0.5
    assert hist.sum(axis=(1, 2)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("x0, x1", [(3.1, 3.4), (3.4, 3.9), (3.9, 4.2), (-0.45, 0.55)])
@pytest.mark.parametrize("dy", [0.1, 5.0])
def test_line_shorter_than_a_column(x0, x1, dy):
    hist = np.zeros((16, 64, 1))
    draw_line(x0, 10.0, x1, 10.0 + dy, hist, nx=16, ny=64, zi=0)
    assert hist.sum() == pytest.approx(x1 - x0)


def test_vertical_line_has_no_weight():
    hist = np.zeros((16, 64, 1))
    draw_line(3.0, 10.0, 3.0, 20.0, hist, nx=16, ny=64, zi=0)
    assert hist.sum() == 0


def test_steep_line_is_spread_over_the_rows_it_crosses():
    hist = np.zeros((16, 64, 1))
    draw_line(4.0, 10.0, 5.0, 30.0, hist, nx=16, ny=64, zi=0)
    rows = hist.sum(axis=(0, 2))
    assert np.all(rows[:10] == 0) and np.all(rows[31:] == 0)
    assert rows[11:30] == pytest.approx(np.full(19, 1 / 20))
    assert np.dot(rows, np.arange(64)) / rows.sum() == pytest.approx(20.0)


# Finer than, equal to and coarser than the 32 samples per symbol
@pytest.mark.parametrize("nx, ny", [(256, 1024), (256, 4096), (128, 2048), (512, 512), (32, 1024), (16, 256)])
def test_every_symbol_has_unit_weight_in_every_column(nx, ny):
    eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, format="PAM4", nx=nx, ny=ny)
    eye.add_data(make_waveform(), "mV")
    weight_per_symbol = eye.hist_data.sum(axis=(1, 2)) / eye.pattern_counts.sum()
    assert weight_per_symbol == pytest.approx(np.ones(nx), abs=1e-9)


def test_inner_eye_width_when_the_crossing_is_on_the_first_column():
    # Without noise or jitter every edge crosses the threshold at the same
    # time, which is the boundary of the eye: column 0, with no hits on the
    # threshold after the sampling point.
    rng = np.random.default_rng(1)
    wvf = gaussian_filter1d(np.repeat(rng.integers(0, 2, 2000).astype(float), SAMPLES_PER_SYMBOL), sigma=3.0)
    eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL)
    eye.add_data(wvf, "mV")
    msmts = eye.get_measurements()
    assert msmts["inner_eye_width"] == pytest.approx(eye.period, rel=0.02)
