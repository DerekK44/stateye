import warnings

import numpy as np
import pytest

from stateye import CustomEye

SAMPLES_PER_SYMBOL = 32
PERIOD_SEC = 1 / 32e9
DT_SEC = PERIOD_SEC / SAMPLES_PER_SYMBOL


def make_waveform(num_symbols, seed):
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, 2, num_symbols).astype(float)
    wvf = np.convolve(np.repeat(symbols, SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    return wvf + rng.normal(0, 0.01, wvf.size)


def sampling_times(num_symbols, first_symbol=0):
    """Mid-symbol sampling times, on a time axis that starts at symbol `first_symbol`."""
    return (first_symbol + np.arange(num_symbols) + 0.5) * PERIOD_SEC


def make_eye():
    return CustomEye(datarate_gbps=32, dt_sec=DT_SEC, scale_y=2.0)


def add(eye, wvf, times):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eye.add_data(wvf, "mV", times, "sec")


@pytest.mark.parametrize("lengths", [(1500, 1500), (1500, 600), (600, 1500), (800, 300, 1900)])
def test_time_continues_from_one_waveform_to_the_next(lengths):
    """
    Each waveform starts where the previous one ended, whatever their lengths,
    so adding a capture in pieces gives the eye of the whole capture.
    """
    pieces = [make_waveform(n, seed) for seed, n in enumerate(lengths)]

    eye = make_eye()
    first_symbol = 0
    for wvf, n in zip(pieces, lengths):
        add(eye, wvf, sampling_times(n, first_symbol))
        first_symbol += n

    whole = make_eye()
    add(whole, np.concatenate(pieces), sampling_times(sum(lengths)))

    # Compare the number of samples at each time within the unit interval.  (The
    # vertical grid comes from the first waveform, so it differs between the two
    # eyes.)  Only the symbols at the joins differ: their pattern window is cut
    # short, so they are not drawn.
    columns, whole_columns = eye.hist_data.sum(axis=(1, 2)), whole.hist_data.sum(axis=(1, 2))
    assert np.abs(columns - whole_columns).sum() < 0.01 * whole_columns.sum()
    assert eye.num_bits == whole.num_bits
    joins = len(lengths) - 1
    assert eye.pattern_counts.sum() == whole.pattern_counts.sum() - joins * (eye.filter_width - 1)


def test_rejected_waveform_does_not_advance_time():
    wvf = make_waveform(1000, seed=1)
    eye = make_eye()
    add(eye, wvf, sampling_times(1000))

    with pytest.raises(ValueError):
        add(eye, wvf, sampling_times(1000))  # times of the first waveform again: out of range
    add(eye, wvf, sampling_times(1000, first_symbol=1000))

    reference = make_eye()
    add(reference, wvf, sampling_times(1000))
    add(reference, wvf, sampling_times(1000, first_symbol=1000))
    assert np.array_equal(eye.hist_data, reference.hist_data)
