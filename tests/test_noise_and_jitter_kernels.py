import numpy as np

from stateye import IdealEye

SAMPLES_PER_SYMBOL = 32


def make_eye(scale_y=2.0):
    rng = np.random.default_rng(1)
    symbols = rng.integers(0, 2, 3000).astype(float)
    wvf = np.convolve(np.repeat(symbols, SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    wvf += rng.normal(0, 0.01, wvf.size)
    eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=scale_y)
    eye.add_data(wvf, "mV")
    return eye


def gaussian_noise(sigma):
    y = np.linspace(-8 * sigma, 8 * sigma, 801)
    return np.exp(-(y**2) / (2 * sigma**2)), y


def test_noise_and_jitter_are_repeatable():
    """The same noise and jitter added to the same eye give the same eye."""
    histograms, measurements = [], []
    for seed in (1, 2):
        np.random.seed(seed)  # must make no difference
        eye = make_eye()
        eye.add_vertical_noise(*gaussian_noise(0.03), "mV")
        eye.add_random_jitter(0.8, "psec")
        eye.add_flat_bounded_jitter(1.0, "psec")
        histograms.append(eye.hist_data.copy())
        measurements.append(eye.msmts["tdec_xp"])
    assert np.array_equal(histograms[0], histograms[1])
    assert np.isfinite(measurements[0]) and measurements[0] == measurements[1]


def test_noise_and_jitter_keep_the_number_of_samples():
    eye = make_eye()
    total = eye.hist_data.sum()
    eye.add_vertical_noise(*gaussian_noise(0.03), "mV")
    assert np.isclose(eye.hist_data.sum(), total)
    eye.add_random_jitter(0.8, "psec")
    assert np.isclose(eye.hist_data.sum(), total)


def test_vertical_noise_does_not_wrap_around():
    """
    Noise that pushes samples past the top of the grid must not bring them back
    in at the bottom (and vice versa); they leave the histogram.
    """
    eye = make_eye(scale_y=1.02)  # the levels sit right at the edges of the grid
    total = eye.hist_data.sum()
    eye.add_vertical_noise(*gaussian_noise(0.1), "mV")
    assert eye.hist_data.sum() < 0.9 * total
