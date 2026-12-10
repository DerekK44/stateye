import warnings

import numpy as np
import pytest

from stateye import IdealEye
from stateye.xiaolin_wu import draw_line

SAMPLES_PER_SYMBOL = 32


def make_waveform(seed=1, num_symbols=600):
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, 2, num_symbols)
    wvf = np.convolve(np.repeat(symbols.astype(float), SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    return wvf + rng.normal(0, 0.02, wvf.size)


def make_eye():
    return IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=2.0, format="NRZ")


@pytest.mark.parametrize(
    "y0, y1, row",
    [
        (12.3, 12.3, 9),  # flat line above the histogram
        (-4.6, -4.6, 0),  # flat line below the histogram
        (10.0, 10.0, 9),  # exactly on the upper edge
        (11.0, 25.0, 9),  # steep line above the histogram
        (-20.0, -3.0, 0),  # steep line below the histogram
    ],
)
def test_lines_outside_the_histogram_are_drawn_on_its_edge_row(y0, y1, row):
    hist = np.zeros((10, 10, 1))
    draw_line(2.0, y0, 6.0, y1, hist, nx=10, ny=10, zi=0)
    rows = hist.sum(axis=(0, 2))
    assert rows[row] > 0
    assert np.count_nonzero(rows) == 1


def test_line_leaving_the_histogram_does_not_reappear_on_the_other_side():
    hist = np.zeros((10, 10, 1))
    draw_line(2.0, 7.0, 6.0, 14.0, hist, nx=10, ny=10, zi=0)
    rows = hist.sum(axis=(0, 2))
    assert np.all(rows[:7] == 0)
    assert rows[9] > rows[8] > 0


def test_time_direction_still_wraps():
    hist = np.zeros((10, 10, 1))
    draw_line(8.0, 4.0, 13.0, 4.0, hist, nx=10, ny=10, zi=0)
    columns = hist.sum(axis=(1, 2))
    assert np.all(columns[[8, 9, 0, 1, 2, 3]] > 0)
    assert np.all(columns[4:8] == 0)


@pytest.mark.parametrize("offset, row", [(5.0, -1), (-5.0, 0)])
def test_waveform_outside_the_range_lands_on_the_edge_row(offset, row):
    wvf = make_waveform()
    eye = make_eye()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # in range: nothing to warn about
        eye.add_data(wvf, "mV")
    before = eye.hist_data.sum(axis=(0, 2))

    with pytest.warns(UserWarning, match="outside the eye's vertical range"):
        eye.add_data(wvf + offset, "mV")
    added = eye.hist_data.sum(axis=(0, 2)) - before

    assert added[row] > 0
    assert np.count_nonzero(added) == 1
