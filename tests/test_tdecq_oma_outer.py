"""
The outer OMA from before the equalizer can be given for an eye of an equalized
waveform.  It is the OMA in Equation (180-14) of IEEE P802.3dj, and nothing else.
"""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from stateye import IdealEye

SPS = 32
TDECQ = ("tdecq_outer", "tdecq_outer4")


def symbols_with_long_runs(num_symbols=6000):
    symbols = np.random.default_rng(8).integers(0, 4, num_symbols)
    for k in range(200, num_symbols, 300):
        symbols[k : k + 9] = 3
        symbols[k + 9 : k + 18] = 0
    return symbols


def new_eye():
    return IdealEye(
        datarate_gbps=50,
        dt_sec=1 / 50e9 / SPS,
        format="PAM4",
        num_bits_to_filter_on_before=0,
        num_bits_to_filter_on_after=0,
    )


def make_eye(feedback=0.0, noise=0.01):
    """`feedback` is b(1) of a decision feedback tap, as in Equation (180-1)."""
    symbols = symbols_with_long_runs()
    wvf = gaussian_filter1d(np.repeat(0.3 + symbols / 3, SPS), 0.2 * SPS)
    noise_wvf = gaussian_filter1d(np.random.default_rng(2).normal(size=wvf.size), 5)
    wvf = wvf + noise * noise_wvf / np.std(noise_wvf)
    # b(1) times the previous symbol, -1 to 1, times half of the equalized OMA
    previous = np.repeat(2 * np.roll(symbols, 1) / 3 - 1, SPS)
    wvf = wvf - feedback * previous * (1 / (1 + feedback)) / 2
    eye = new_eye()
    eye.add_data(wvf, "mW")
    return eye


@pytest.mark.parametrize("k", [0.5, 1.0, 1.33])
def test_changes_only_the_oma_in_the_formula(k):
    eye = make_eye()
    eye.set_tdecq_s_noise(0.005)
    eye.set_tdecq_ceq(1.1)
    before = dict(eye.get_measurements())
    thresholds = (eye.threshold_lower, eye.threshold, eye.threshold_upper)
    eye.set_tdecq_oma_outer(k * before["oma_outer"])
    after = dict(eye.get_measurements())

    assert after["tdecq_outer"] - before["tdecq_outer"] == pytest.approx(10 * np.log10(k), abs=1e-9)
    # tdecq_outer4 had the estimate from runs of four there
    expected = 10 * np.log10(k * before["oma_outer"] / before["oma_outer4"])
    assert after["tdecq_outer4"] - before["tdecq_outer4"] == pytest.approx(expected, abs=1e-9)
    for name in before:
        if name not in TDECQ:
            assert np.array_equal(before[name], after[name], equal_nan=True), name
    assert np.isfinite(before["tdecq_outer_trim_lower"]) and np.isfinite(before["tdecq_xp"])
    assert thresholds == (eye.threshold_lower, eye.threshold, eye.threshold_upper)

    # None goes back to the eye's own
    eye.set_tdecq_oma_outer(None)
    for name in TDECQ:
        assert eye.get_measurements()[name] == before[name]


@pytest.mark.parametrize("feedback", [0.1, 0.33])
def test_feedback_tap(feedback):
    """
    The feedback makes the OMA of the eye 1 + b(1) times smaller than that of
    the waveform it was made from.
    """
    unequalized = make_eye().get_measurements()["oma_outer"]
    eye = make_eye(feedback)
    before = dict(eye.get_measurements())
    assert before["oma_outer"] == pytest.approx(unequalized / (1 + feedback), rel=2e-3)
    eye.set_tdecq_oma_outer(unequalized)
    after = eye.get_measurements()
    assert after["tdecq_outer"] - before["tdecq_outer"] == pytest.approx(10 * np.log10(1 + feedback), abs=0.01)
    assert after["oma_outer"] == before["oma_outer"]


@pytest.mark.parametrize("oma", [0, -1.0, np.nan, np.inf])
def test_rejects_an_oma_that_is_not_positive(oma):
    """A NaN in particular: it could be from a measurement that is not defined."""
    eye = make_eye()
    eye.set_tdecq_oma_outer(1.5)
    with pytest.raises(ValueError, match="oma must be positive"):
        eye.set_tdecq_oma_outer(oma)
    assert eye.tdecq_oma_outer == 1.5


@pytest.mark.filterwarnings("ignore:compute_tdecq_r")
def test_does_not_define_a_tdecq_that_has_no_thresholds():
    rng = np.random.default_rng(3)
    symbols = rng.integers(0, 4, 3000)
    for k in range(2, len(symbols)):  # no symbol three times in a row
        if symbols[k] == symbols[k - 1] == symbols[k - 2]:
            symbols[k] = (symbols[k] + 1) % 4
    eye = new_eye()
    eye.set_tdecq_oma_outer(1.0)
    eye.add_data(gaussian_filter1d(np.repeat(0.3 + symbols / 3, SPS), 6), "mW")
    m = eye.get_measurements()
    assert np.isnan(m["oma_outer"]) and np.isnan(m["tdecq_outer"]) and np.isnan(m["tdecq_outer_shift_ui"])


@pytest.mark.parametrize("oma", [None, 1.21])
def test_scaled_and_reloaded_eyes(tmp_path, oma):
    eye = make_eye(0.2)
    eye.set_tdecq_oma_outer(oma)
    before = [eye.get_measurements()[name] for name in TDECQ]
    assert np.all(np.isfinite(before))

    path = str(tmp_path / "eye.h5")
    eye.save_copy(path)
    loaded = new_eye()
    loaded.set_tdecq_oma_outer(7.0)  # the file decides
    loaded.load_hdf5_dataset(filename=path)
    m = loaded.get_measurements(force_compute_histogram_statistics=True)
    assert [m[name] for name in TDECQ] == before

    # The OMA before the equalizer has the same gain
    loaded.scale_eye(2.5)
    assert [loaded.get_measurements()[name] for name in TDECQ] == pytest.approx(before, abs=1e-9)
    assert loaded.tdecq_oma_outer == pytest.approx(np.nan if oma is None else 2.5 * oma, nan_ok=True)
