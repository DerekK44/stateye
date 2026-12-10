import numpy as np
import pytest

from stateye import CustomEye, IdealEye

DATARATE_GBPS = 32
PERIOD_SEC = 1 / (DATARATE_GBPS * 1e9)


def make_waveform(samples_per_symbol, num_symbols=2000, seed=1):
    """Random NRZ data, sampled at any (not necessarily whole) number of
    samples per symbol."""
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, 2, num_symbols).astype(float)
    t = np.arange(int(num_symbols * samples_per_symbol)) / samples_per_symbol  # in UI
    fine = np.convolve(np.repeat(symbols, 64), np.ones(24) / 24, mode="same")
    wvf = np.interp(t, np.arange(fine.size) / 64, fine)
    return wvf + rng.normal(0, 0.01, wvf.size)


@pytest.mark.parametrize("samples_per_symbol", [31.5, 31.99, 32.01])
def test_ideal_eye_rejects_a_fractional_number_of_samples_per_symbol(samples_per_symbol):
    eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=PERIOD_SEC / samples_per_symbol)
    with pytest.raises(ValueError, match="whole number"):
        eye.add_data(make_waveform(samples_per_symbol), "mV")


@pytest.mark.parametrize("samples_per_symbol", [8, 32, 33])
def test_ideal_eye_accepts_a_whole_number_of_samples_per_symbol(samples_per_symbol):
    # dt_sec written the way a user would, with ordinary floating-point rounding
    eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=1 / (DATARATE_GBPS * 1e9 * samples_per_symbol))
    eye.add_data(make_waveform(samples_per_symbol), "mV")
    assert eye.num_bits > 0


def test_ideal_eye_accepts_a_drift_too_small_to_matter():
    # 32.00001 samples per symbol drifts by 0.0006 UI over 2000 symbols
    samples_per_symbol = 32.00001
    eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=PERIOD_SEC / samples_per_symbol)
    eye.add_data(make_waveform(samples_per_symbol), "mV")
    assert eye.num_bits > 0


def test_custom_eye_handles_a_fractional_number_of_samples_per_symbol():
    samples_per_symbol, num_symbols = 31.5, 2000
    wvf = make_waveform(samples_per_symbol, num_symbols)
    sampling_times = (np.arange(2, num_symbols - 2) + 0.5) * PERIOD_SEC
    eye = CustomEye(datarate_gbps=DATARATE_GBPS, dt_sec=PERIOD_SEC / samples_per_symbol)
    eye.add_data(wvf, "mV", sampling_times, "s")
    msmts = eye.get_measurements()
    assert msmts["vertical_ber"] < 1e-12
    assert msmts["eye_height_1e-06"] > 0.8
