import numpy as np

from stateye import IdealEye

SAMPLES_PER_SYMBOL = 32


def test_undershoot_counts_follow_the_falling_edges():
    """
    Undershoot is measured on falling edges, so its count (the weight it gets
    when several waveforms are averaged) is the number of falling edges.
    """
    # "0011" is the rising-edge pattern and "1100" the falling-edge one.  The
    # second block adds falling edges without adding rising ones.
    bits = np.array([0, 0, 1, 1] * 30 + [1, 1, 0, 0, 1, 0] * 30, dtype=float)
    rng = np.random.default_rng(1)
    wvf = np.convolve(np.repeat(bits, SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    wvf += rng.normal(0, 0.01, wvf.size)

    eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=2.0)
    eye.add_data(wvf, "mV")
    counts = eye.get_measurement_counts()

    rising, falling = counts["abs_rise_time_50_xp"], counts["abs_fall_time_50_xp"]
    assert falling > rising > 0
    assert counts["overshoot_percentage_xp"] == counts["abs_overshoot_time_xp"] == rising
    assert counts["undershoot_percentage_xp"] == counts["abs_undershoot_time_xp"] == falling
