import numpy as np

from stateye import IdealEye

SAMPLES_PER_SYMBOL = 32


def test_pam4_thresholds_follow_the_first_waveform():
    """
    After the first waveform all three slicer thresholds are the measured ones
    (average and average -/+ OMAouter/3, IEEE 802.3 eq. 121-1 to 121-3), not the
    percentile-based first guess.
    """
    rng = np.random.default_rng(1)
    levels = np.array([0.0, 0.8, 1.9, 3.0])  # unequal spacing, so the first guess is off
    symbols = levels[rng.integers(0, 4, 6000)]
    for k in range(200, 6000, 400):  # runs of threes and zeros, needed for OMAouter
        symbols[k : k + 8] = levels[3]
        symbols[k + 20 : k + 28] = levels[0]
    wvf = np.convolve(np.repeat(symbols, SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    wvf += rng.normal(0, 0.04, wvf.size)

    eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=2.0, format="PAM4")
    eye.add_data(wvf, "mV")
    msmts = eye.msmts

    assert np.isfinite(msmts["oma_outer"])
    assert np.isclose(eye.threshold, msmts["average"])
    assert np.isclose(eye.threshold_lower, msmts["average"] - msmts["oma_outer"] / 3)
    assert np.isclose(eye.threshold_upper, msmts["average"] + msmts["oma_outer"] / 3)
