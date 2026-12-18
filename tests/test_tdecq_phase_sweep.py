"""
TDECQ is the smallest value over the sampling phase (IEEE P802.3dj,
180.9.6.4): the two sampling windows, 0.04 UI wide and 0.1 UI apart, are
shifted together in time to where the most noise can be added.
"""
import warnings

import numpy as np
import pytest
from scipy.special import erf, erfcinv

from stateye import IdealEye
from stateye.measurements.histogram_analysis import compute_tdecq_r

TARGET_SER = 4.56e-4
OMA = 3.0
# Four gaussian levels 1 apart have a SER of 1.5 * Q(0.5 / std): the std that gives the target
TOTAL_STD = 0.5 / (np.sqrt(2) * erfcinv(2 * TARGET_SER / 1.5))
SAMPLES_PER_SYMBOL = 32


def pam4_histogram(level_std_at, nx=256, ny=1024):
    """
    One histogram per symbol, of shape (nx, ny, 4), for gaussian levels at 0, 1,
    2 and 3 whose standard deviation at the time `ui` is `level_std_at(ui)`.
    """
    edges = np.linspace(-1.5, 4.5, ny + 1)
    hd_symbol = np.zeros((nx, ny, 4))
    for column in range(nx):
        std = level_std_at(column / nx)
        for level in range(4):
            hd_symbol[column, :, level] = np.diff(0.5 * (1 + erf((edges - level) / (std * np.sqrt(2)))))
    y = edges[:-1] + 0.5 * (edges[1] - edges[0])
    d = {"hd_symbol": hd_symbol, "x": np.arange(nx, dtype=float), "dx": 1.0, "y": y}
    return d, {"average": 1.5}


def open_around(centre_ui, half_width_ui=0.1, level_std=0.05):
    """An eye that is open only within `half_width_ui` of `centre_ui`."""
    return lambda ui: level_std if abs(ui - centre_ui) <= half_width_ui else 0.5


@pytest.mark.parametrize("centre_ui", [0.3, 0.5, 0.62, 0.8])
def test_noise_is_found_where_the_eye_is_open(centre_ui):
    level_std = 0.05
    d, msmts = pam4_histogram(open_around(centre_ui, level_std=level_std))
    R = compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER)
    assert R == pytest.approx(np.sqrt(TOTAL_STD**2 - level_std**2), rel=5e-4)


def test_windows_are_shifted_to_the_middle_of_the_open_eye():
    from stateye.measurements.histogram_analysis import compute_tdecq_noise

    for centre_ui in (0.3, 0.5, 0.62, 0.8):
        d, msmts = pam4_histogram(open_around(centre_ui))
        _, shift, _ = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER)
        assert shift == pytest.approx(centre_ui - 0.5, abs=2 / 256)

    # Without the sweep the windows stay either side of 0.5 UI, where this eye is closed
    d, msmts = pam4_histogram(open_around(0.3))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sigma, shift, _ = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER, sweep_phase=False)
    assert np.isnan(sigma) and np.isnan(shift)
    assert any("closed eye" in str(w.message) for w in caught)


def test_sweep_never_allows_less_noise_than_the_fixed_windows():
    # The levels are tightest at 0.58 UI and widen away from it
    d, msmts = pam4_histogram(lambda ui: 0.05 + 0.6 * abs(ui - 0.58))
    fixed = compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER, sweep_phase=False)
    swept = compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER)
    assert swept > 1.05 * fixed

    # An eye that is the same at every time: nothing to gain, and the windows stay put
    from stateye.measurements.histogram_analysis import compute_tdecq_noise

    d, msmts = pam4_histogram(lambda ui: 0.05)
    fixed = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER, sweep_phase=False)
    swept = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER)
    assert swept[0] == pytest.approx(fixed[0], rel=1e-9)
    assert abs(swept[1]) <= 1 / 256


def test_no_samples_in_the_windows():
    d, msmts = pam4_histogram(lambda ui: 0.05)
    d["hd_symbol"][:] = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert np.isnan(compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER))
    assert any("no samples" in str(w.message) for w in caught)


def tdecq_outer(wvf, sampling_offset_mode):
    eye = IdealEye(
        datarate_gbps=32,
        dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL,
        format="PAM4",
        sampling_offset_mode=sampling_offset_mode,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eye.add_data(wvf, "mV")
        return eye.get_measurements()["tdecq_outer"]


def test_tdecq_does_not_depend_on_where_the_eye_was_sampled():
    """
    The eye of a one-pole response is most open late in the unit interval.
    "half_ui" samples it in the middle and "adaptive" where it is most open, but
    TDECQ is the smallest value over the phase either way.
    """
    rng = np.random.default_rng(3)
    symbols = rng.integers(0, 4, 6000).astype(float)
    for k in range(200, 6000, 400):  # runs of the top and bottom level, needed for the OMA
        symbols[k : k + 8] = 3
        symbols[k + 20 : k + 28] = 0
    wvf = np.repeat(symbols, SAMPLES_PER_SYMBOL)
    decay = np.exp(-2 * np.pi * 0.5 / SAMPLES_PER_SYMBOL)  # bandwidth of half the symbol rate
    for n in range(1, wvf.size):
        wvf[n] = decay * wvf[n - 1] + (1 - decay) * wvf[n]
    wvf += 0.5 + rng.normal(0, 0.02, wvf.size)

    half_ui, adaptive = tdecq_outer(wvf, "half_ui"), tdecq_outer(wvf, "adaptive")
    assert np.isfinite(half_ui) and np.isfinite(adaptive)
    assert half_ui == pytest.approx(adaptive, abs=0.05)  # dB
