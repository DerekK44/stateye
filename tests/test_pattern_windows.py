import numpy as np
import pytest

from stateye import IdealEye

SAMPLES_PER_SYMBOL = 32


@pytest.mark.parametrize("format", ["NRZ", "PAM4"])
@pytest.mark.parametrize("bits_before, bits_after", [(0, 0), (1, 1), (3, 1), (0, 2)])
def test_every_symbol_with_a_full_pattern_window_is_drawn(format, bits_before, bits_after):
    """
    A symbol goes into the histogram when the symbols it is filtered on (before
    and after it) are all inside the waveform, including the last such symbol.
    """
    rng = np.random.default_rng(1)
    symbols = rng.integers(0, 2 if format == "NRZ" else 4, 400).astype(float)
    wvf = np.convolve(np.repeat(symbols, SAMPLES_PER_SYMBOL), np.ones(12) / 12, mode="same")
    wvf += rng.normal(0, 0.02, wvf.size)

    eye = IdealEye(
        datarate_gbps=32,
        dt_sec=1 / 32e9 / SAMPLES_PER_SYMBOL,
        scale_y=2.0,
        format=format,
        num_bits_to_filter_on_before=bits_before,
        num_bits_to_filter_on_after=bits_after,
    )
    eye.add_data(wvf, "mV")

    assert eye.num_bits == len(symbols)
    assert eye.pattern_counts.sum() == len(symbols) - bits_before - bits_after
    assert -1 not in eye.pattern_indices
    # Each drawn symbol contributes a trace to the histogram slice of its pattern
    for index in range(eye.nz):
        assert (eye.hist_data[:, :, index].sum() > 0) == (index in eye.pattern_indices)
