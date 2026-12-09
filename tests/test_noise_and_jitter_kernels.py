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


def one_level(eye):
    """Mean and standard deviation of the one level at the sampling point."""
    column = eye.hist_data[eye.nx // 2].sum(axis=1)
    top = eye.y_axis > eye.threshold
    mean = np.dot(column[top], eye.y_axis[top]) / column[top].sum()
    std = np.sqrt(np.dot(column[top], (eye.y_axis[top] - mean) ** 2) / column[top].sum())
    return mean, std


def make_offset_eye(offset):
    rng = np.random.default_rng(1)
    symbols = rng.integers(0, 2, 3000).astype(float)
    wvf = np.convolve(np.repeat(symbols, SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    wvf += offset + rng.normal(0, 0.01, wvf.size)
    eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=2.0)
    eye.add_data(wvf, "mV")
    return eye


def test_vertical_noise_is_relative_to_the_signal():
    """
    Noise values are offsets from each sample.  Zero-mean noise broadens a level
    without moving it, wherever the signal sits and whatever range the noise
    distribution is given on.
    """
    sigma = 0.05
    for offset in (0.0, 0.5, 3.0):  # the grid of the last two does not include zero
        for low, high, num in ((-8, 8, 801), (-8, 8, 800), (-5, 8, 801)):
            eye = make_offset_eye(offset)
            total = eye.hist_data.sum()
            mean_before, std_before = one_level(eye)
            y = np.linspace(low * sigma, high * sigma, num)
            eye.add_vertical_noise(np.exp(-(y**2) / (2 * sigma**2)), y, "mV")
            mean_after, std_after = one_level(eye)

            assert np.isclose(eye.hist_data.sum(), total)
            assert abs(mean_after - mean_before) < 0.05 * eye.dy, (offset, low, high, num)
            assert np.isclose(std_after, np.hypot(std_before, sigma), rtol=0.01)


def test_vertical_noise_with_a_mean_moves_the_levels_by_that_mean():
    eye = make_offset_eye(0.0)
    mean_before, _ = one_level(eye)
    y = np.linspace(0, 0.1, 51)
    eye.add_vertical_noise(np.ones(len(y)), y, "mV")
    mean_after, _ = one_level(eye)
    assert abs((mean_after - mean_before) - 0.05) < 0.5 * eye.dy


def test_kernels_are_centered_on_zero_offset():
    eye = make_offset_eye(0.5)
    sigma = 0.6
    for num in (400, 401):
        t = np.linspace(-6 * sigma, 6 * sigma, num)
        kernel = eye._Eye__sampled_kernel(t, np.exp(-(t**2) / (2 * sigma**2)), eye.dx, eye.nx)
        offsets = (np.arange(len(kernel)) - len(kernel) // 2) * eye.dx
        assert len(kernel) % 2 == 1
        assert np.isclose(kernel.sum(), 1)
        assert abs(np.dot(kernel, offsets)) < 0.01 * eye.dx
        assert np.allclose(kernel, kernel[::-1], atol=2 / eye.num_bits)
        assert np.isclose(np.sqrt(np.dot(kernel, offsets**2)), sigma, rtol=0.02)
