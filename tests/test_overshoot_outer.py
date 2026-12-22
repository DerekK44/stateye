"""
Transmitter overshoot, undershoot and power excursion of a PAM-4 signal (IEEE
P802.3dj, 180.9.9 and 180.9.10, which refer to 140.7.7 and 140.7.8 of IEEE Std
802.3-2022):

    Overshoot = (Pmax - P3) / OMAouter * 100
    Undershoot = (P0 - Pmin) / OMAouter * 100
    Transmitter power excursion = max(Pmax - Paverage, Paverage - Pmin)

Pmax is the smallest power with no more than a hit ratio of 1e-4 of all of the
samples of the eye above it, and Pmin is the largest power with no more than
that below it.
"""
import os
import warnings

import numpy as np
import pytest
from scipy.signal import bessel, bilinear, lfilter

from stateye import IdealEye

SPS = 32
DATARATE_GBPS = 50
DT_SEC = 1 / (DATARATE_GBPS * 1e9) / SPS
HIT_RATIO = 1e-4
P0, P3 = 0.25, 1.15
LEVELS = np.linspace(P0, P3, 4)
OMA = P3 - P0
NUM_SYMBOLS = 20000
# Long runs that the pulses of the tests are put in.  The outer levels are
# measured in the first 7 (or 6) UI of them, and the pulses come after that.
RUN_LENGTH = 12
PULSE_AT = 9
NUM_RUNS = 8
NAMES = ("overshoot_outer", "undershoot_outer", "power_excursion")


def measure(*waveforms, **kwargs):
    eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=DT_SEC, format="PAM4", **kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for wvf in waveforms:
            eye.add_data(wvf, "mW")
        m = eye.get_measurements()
    return {name: m[name] for name in NAMES + ("three_level_outer", "zero_level_outer", "oma_outer", "average")}, eye


def pulsed_waveform(over=0.0, over_ui=0.0, under=0.0, under_ui=0.0, inset=0.0, seed=0):
    """
    Random PAM-4 symbols with straight edges of 0.25 UI, and flat pulses on
    some long runs of threes and of zeros: `over` above the three level for
    `over_ui` UI altogether, and `under` below the zero level for `under_ui`.

    Threes and zeros that are not in those long runs fall short of P3 and P0
    by `inset`.
    """
    rng = np.random.default_rng(seed)
    symbols = rng.integers(0, 4, NUM_SYMBOLS)
    # No runs of five by chance
    for k in range(4, NUM_SYMBOLS):
        if np.all(symbols[k - 4 : k] == symbols[k]):
            symbols[k] = (symbols[k] + 1) % 4
    levels = LEVELS[symbols] + inset * ((symbols == 0).astype(float) - (symbols == 3))
    starts = {3: [], 0: []}
    for k in range(2 * NUM_RUNS):
        symbol = 3 if k % 2 == 0 else 0
        start = 500 + 1000 * k
        levels[start : start + RUN_LENGTH] = LEVELS[symbol]
        levels[[start - 1, start + RUN_LENGTH]] = LEVELS[1]
        starts[symbol].append(start)
    wvf = np.repeat(levels, SPS)
    for k in np.flatnonzero(np.diff(levels)) + 1:
        n = np.arange(k * SPS - 4, k * SPS + 5)
        wvf[n] = levels[k - 1] + (levels[k] - levels[k - 1]) * (n - k * SPS + 4) / 8
    for symbol, height, total_ui in ((3, over, over_ui), (0, -under, under_ui)):
        num_samples = round(total_ui * SPS / NUM_RUNS)
        assert num_samples <= 2 * SPS
        for start in starts[symbol]:
            first = (start + PULSE_AT) * SPS
            wvf[first : first + num_samples] += height
    return wvf


def row_percent(wvf, ny=1024, scale_y=2):
    """
    Size of a row of the histogram of the default IdealEye, as a percentage of
    the OMA.  A flat part of a waveform is drawn on the two rows nearest to
    it, so Pmax and Pmin are good to about a row: within half a row when a
    pulse not much longer than the hit ratio sets them, and up to 1.5 rows
    outwards when one of the levels of the signal, which lasts far longer,
    does.
    """
    return 100 * scale_y * np.ptp(wvf) / ny / OMA


@pytest.mark.parametrize("over, under", [(0.18, 0.09), (0.05, 0.27)])
def test_pulses_longer_than_the_hit_ratio(over, under):
    """
    Pulses that last for more than 1e-4 of the waveform set Pmax and Pmin.
    """
    total_ui = 1.5 * HIT_RATIO * NUM_SYMBOLS
    wvf = pulsed_waveform(over, total_ui, under, total_ui)
    m, _ = measure(wvf)
    tolerance = 0.5 * row_percent(wvf)
    assert tolerance < 0.2
    assert m["three_level_outer"] == pytest.approx(P3, abs=1e-9)
    assert m["zero_level_outer"] == pytest.approx(P0, abs=1e-9)
    assert m["overshoot_outer"] == pytest.approx(100 * over / OMA, abs=tolerance)
    assert m["undershoot_outer"] == pytest.approx(100 * under / OMA, abs=tolerance)
    average = np.mean(wvf)
    expected = max(P3 + over - average, average - (P0 - under))
    assert m["power_excursion"] == pytest.approx(expected, abs=tolerance * OMA / 100 + 1e-3)
    # The larger side is the upper one in the first case and the lower one in the second
    assert (P3 + over - average > average - (P0 - under)) == (over > under)


def test_relative_to_the_outer_levels():
    """
    P0, P3 and the OMA are those of the long runs (the outer levels), here
    different from the levels of the other threes and zeros.
    """
    total_ui = 1.5 * HIT_RATIO * NUM_SYMBOLS
    wvf = pulsed_waveform(0.18, total_ui, 0.09, total_ui, inset=0.06)
    m, eye = measure(wvf)
    tolerance = 0.5 * row_percent(wvf)
    assert m["oma_outer"] == pytest.approx(OMA, abs=1e-9)
    assert eye.get_measurements()["oma_xp"] == pytest.approx(OMA - 0.12, rel=0.02)
    assert m["overshoot_outer"] == pytest.approx(100 * 0.18 / OMA, abs=tolerance)
    assert m["undershoot_outer"] == pytest.approx(100 * 0.09 / OMA, abs=tolerance)


def test_pulses_shorter_than_the_hit_ratio():
    """
    Pulses that last for less than 1e-4 of the waveform are not counted: Pmax
    and Pmin are then the three and the zero levels.
    """
    total_ui = 0.6 * HIT_RATIO * NUM_SYMBOLS
    wvf = pulsed_waveform(0.18, total_ui, 0.09, total_ui)
    m, _ = measure(wvf)
    tolerance = 1.5 * row_percent(wvf)
    assert tolerance < 0.5
    assert m["overshoot_outer"] == pytest.approx(0, abs=tolerance)
    assert m["undershoot_outer"] == pytest.approx(0, abs=tolerance)
    average = np.mean(wvf)
    assert m["power_excursion"] == pytest.approx(max(P3 - average, average - P0), abs=tolerance * OMA / 100 + 1e-3)


def test_hit_ratio_is_of_all_of_the_waveforms():
    """
    The hit ratio is counted over every waveform added to the eye: pulses that
    are long enough to count in their own waveform do not count when a second
    waveform without any makes them too rare.
    """
    total_ui = 1.5 * HIT_RATIO * NUM_SYMBOLS
    with_pulses = pulsed_waveform(0.18, total_ui, 0.09, total_ui)
    without = pulsed_waveform(seed=1)
    # The first waveform sets the range of the histogram
    m, _ = measure(with_pulses, without)
    tolerance = 1.5 * row_percent(with_pulses)
    assert m["overshoot_outer"] == pytest.approx(0, abs=tolerance)
    assert m["undershoot_outer"] == pytest.approx(0, abs=tolerance)


def extreme_samples(wvf, hit_ratio):
    """Pmax and Pmin of 140.7.7, by counting the samples of the waveform."""
    ordered = np.sort(wvf)
    allowed = int(np.floor(hit_ratio * len(wvf)))
    return ordered[len(wvf) - 1 - allowed], ordered[allowed]


def test_ringing_ssprq_against_a_count_of_the_samples():
    """
    SSPRQ through an underdamped second-order filter, with noise of half the
    baud rate in bandwidth.  Pmax and Pmin are counted directly from the
    samples of the waveform.
    """
    symbols = np.loadtxt(os.path.join(os.path.dirname(__file__), "SSPRQ_sequence.csv")).astype(int)
    w0 = 2 * np.pi * 0.7 / SPS  # radians per sample: resonance at 0.7 of the baud rate
    b, a = bilinear([w0**2], [1, w0 / 1.1, w0**2], fs=1)
    wvf = lfilter(b, a, np.repeat(LEVELS[symbols], SPS))
    wvf[: 4 * SPS] = wvf[4 * SPS]
    noise = lfilter(*bessel(4, 0.5 / (SPS / 2), "low", norm="mag"), np.random.default_rng(0).normal(0, 1, len(wvf)))
    wvf += 0.01 * OMA * noise / np.std(noise)

    m, _ = measure(wvf)
    p_max, p_min = extreme_samples(wvf, HIT_RATIO)
    expected_over = 100 * (p_max - m["three_level_outer"]) / m["oma_outer"]
    expected_under = 100 * (m["zero_level_outer"] - p_min) / m["oma_outer"]
    # The filter rings: this is a signal with a lot of overshoot
    assert expected_over > 10 and expected_under > 10
    assert m["oma_outer"] == pytest.approx(OMA, rel=5e-3)
    assert m["overshoot_outer"] == pytest.approx(expected_over, abs=0.15)
    assert m["undershoot_outer"] == pytest.approx(expected_under, abs=0.15)
    expected = max(p_max - np.mean(wvf), np.mean(wvf) - p_min)
    assert m["power_excursion"] == pytest.approx(expected, abs=0.003 * OMA)


def test_without_long_runs():
    """
    The overshoot and the undershoot need the outer levels.  The power
    excursion does not.
    """
    rng = np.random.default_rng(3)
    symbols = rng.integers(0, 4, NUM_SYMBOLS)
    # No symbol three times in a row
    for k in range(2, NUM_SYMBOLS):
        if symbols[k] == symbols[k - 1] == symbols[k - 2]:
            symbols[k] = (symbols[k] + 1) % 4
    wvf = np.repeat(LEVELS[symbols], SPS).astype(float)
    for k in np.flatnonzero(np.diff(symbols)) + 1:
        n = np.arange(k * SPS - 4, k * SPS + 5)
        wvf[n] = LEVELS[symbols[k - 1]] + (LEVELS[symbols[k]] - LEVELS[symbols[k - 1]]) * (n - k * SPS + 4) / 8
    m, _ = measure(wvf)
    assert np.isnan(m["overshoot_outer"]) and np.isnan(m["undershoot_outer"])
    average = np.mean(wvf)
    assert m["power_excursion"] == pytest.approx(max(P3 - average, average - P0), abs=4e-3)


def test_beyond_the_range_of_the_histogram():
    """
    The first waveform sets the vertical range of the histogram.  If a later
    one puts Pmax above it, the overshoot is not defined, and there is a
    warning.
    """
    total_ui = 1.5 * HIT_RATIO * NUM_SYMBOLS
    first = pulsed_waveform()
    # Twice as often as the hit ratio allows, over the two waveforms together
    second = pulsed_waveform(over=0.6, over_ui=2 * total_ui, seed=1)
    eye = IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=DT_SEC, format="PAM4")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eye.add_data(first, "mW")
        eye.add_data(second, "mW")
    assert P3 + 0.6 > eye.ymax
    with pytest.warns(UserWarning, match="Pmax is beyond the vertical range"):
        m = eye.get_measurements()
    assert np.isnan(m["overshoot_outer"])
    assert np.isnan(m["power_excursion"])
    assert m["undershoot_outer"] == pytest.approx(0, abs=1.5 * row_percent(first))
