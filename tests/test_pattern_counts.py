import numpy as np
import pytest

from stateye import IdealEye

SAMPLES_PER_SYMBOL = 32


def make_waveform(symbols, seed):
    rng = np.random.default_rng(seed)
    wvf = np.convolve(np.repeat(np.asarray(symbols, dtype=float), SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    return wvf + rng.normal(0, 0.02, wvf.size)


def make_eye(format="NRZ"):
    return IdealEye(datarate_gbps=32, dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL, scale_y=2.0, format=format)


@pytest.mark.parametrize("format", ["NRZ", "PAM4"])
def test_pattern_counts_accumulate_over_waveforms(format):
    rng = np.random.default_rng(1)
    num_levels = 2 if format == "NRZ" else 4
    eye = make_eye(format)
    counts_per_waveform = []
    for seed in (1, 2, 3):
        symbols = rng.integers(0, num_levels, 800)
        single = make_eye(format)
        single.add_data(make_waveform(symbols, seed), "mV")
        totals = np.zeros(single.nz, dtype=int)
        totals[single.pattern_indices] = single.pattern_counts
        counts_per_waveform.append(totals)

        eye.add_data(make_waveform(symbols, seed), "mV")

    drawn = eye.num_bits - 3 * (eye.filter_width - 1)
    assert eye.pattern_counts.sum() == drawn
    assert len(eye.pattern_indices) == len(eye.pattern_counts)
    assert np.all(eye.pattern_counts > 0)
    # Thresholds are fixed by the first waveform, so the first waveform's
    # symbols are classified exactly as they are on their own
    totals = np.zeros(eye.nz, dtype=int)
    totals[eye.pattern_indices] = eye.pattern_counts
    assert np.all(totals >= counts_per_waveform[0])


def test_patterns_missing_from_the_last_waveform_stay_in_the_bathtub():
    """
    The bathtub is built from the patterns in pattern_indices.  A pattern seen
    only in an earlier waveform must still be counted.
    """
    rng = np.random.default_rng(1)
    eye = make_eye("NRZ")
    eye.add_data(make_waveform(rng.integers(0, 2, 2000), seed=1), "mV")
    patterns_before = set(eye.pattern_indices.tolist())
    counts_before = eye.pattern_counts.sum()
    ber_before = eye.msmts["vertical_ber"]

    alternating = [0, 1] * 200  # contains two of the 32 patterns only
    eye.add_data(make_waveform(alternating, seed=2), "mV")

    assert set(eye.pattern_indices.tolist()) == patterns_before
    assert eye.pattern_counts.sum() == counts_before + len(alternating) - (eye.filter_width - 1)
    assert len(patterns_before) == eye.nz
    assert np.isfinite(ber_before) and np.isfinite(eye.msmts["vertical_ber"])
