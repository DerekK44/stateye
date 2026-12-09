import numpy as np
import pytest

from stateye import IdealEye
from stateye.measurement_names import MEASUREMENTS

SAMPLES_PER_SYMBOL = 32
GAIN = 2.5


def make_eye(format):
    rng = np.random.default_rng(1)
    num_levels = 2 if format == "NRZ" else 4
    symbols = rng.integers(0, num_levels, 6000).astype(float)
    for k in range(200, 6000, 400):  # runs of the top and bottom level, needed for OMAouter
        symbols[k : k + 8] = num_levels - 1
        symbols[k + 20 : k + 28] = 0
    wvf = np.convolve(np.repeat(symbols, SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    wvf += 0.5 + rng.normal(0, 0.04, wvf.size)
    eye = IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=2.0, format=format)
    eye.add_data(wvf, "mV")
    return eye


@pytest.mark.parametrize("format", ["NRZ", "PAM4"])
def test_scale_eye_scales_everything_vertical(format):
    eye = make_eye(format)
    before = {k: np.array(v, dtype=float) for k, v in eye.msmts.items()}
    thresholds = ("threshold_lower", "threshold", "threshold_upper")
    thresholds_before = [getattr(eye, name) for name in thresholds]

    eye.scale_eye(GAIN)
    after = eye.msmts

    for name, value in zip(thresholds, thresholds_before):
        assert np.isclose(getattr(eye, name), GAIN * value)

    # The measurements that matter here must exist, or the loop below proves little
    format_specific = ("eye_height_0.001", "tdec_xp") if format == "NRZ" else ("oma_outer", "tdecq_outer", "one_level_mse")
    for key in ("oma_xp", "average") + format_specific:
        assert np.isfinite(before[key])

    for key, (_, direction) in MEASUREMENTS.items():
        if key not in before:
            continue
        if key.endswith("_mse"):
            expected = GAIN**2 * before[key]
        elif direction == "y":
            expected = GAIN * before[key]
        else:  # times and ratios (TDEC, TDECQ, VECP, extinction ratio, ...) do not depend on the gain
            expected = before[key]
        assert np.allclose(after[key], expected, rtol=1e-9, atol=1e-12, equal_nan=True), key


def test_scale_eye_rejects_non_positive_gain():
    eye = make_eye("NRZ")
    for gain in (0, -1.0):
        with pytest.raises(ValueError):
            eye.scale_eye(gain)
