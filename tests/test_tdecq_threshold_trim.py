"""
For TDECQ each of the three thresholds may be moved by up to 2% of the OMA from
its nominal value, to where the larger of the two sampling windows' symbol
error ratios is smallest (IEEE P802.3dj, 180.9.6.4).
"""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import erf, erfc

from stateye.measurements.histogram_analysis import compute_tdecq_r

TARGET_SER = 4.56e-4
OMA = 3.0  # the nominal thresholds are 0.5, 1.5 and 2.5, and may move by 0.06
NX, NY = 256, 2048


def Q(x):
    return 0.5 * erfc(x / np.sqrt(2))


def column(levels, level_std):
    """Histograms, (NY, 4), of four gaussian levels."""
    edges = np.linspace(-1.5, 4.5, NY + 1)
    h = np.zeros((NY, 4))
    for symbol, level in enumerate(levels):
        h[:, symbol] = np.diff(0.5 * (1 + erf((edges - level) / (level_std * np.sqrt(2)))))
    return h


def histogram(columns):
    """`columns(ui)` gives the histograms of the column at the time `ui`."""
    edges = np.linspace(-1.5, 4.5, NY + 1)
    d = {
        "hd_symbol": np.array([columns(n / NX) for n in range(NX)]),
        "x": np.arange(NX, dtype=float),
        "dx": 1.0,
        "y": edges[:-1] + 0.5 * (edges[1] - edges[0]),
    }
    return d, {"average": 1.5}


def noise_for(ser_of_total_std, level_std):
    """Added noise at which gaussian levels of `level_std` reach the target SER."""
    total_std = brentq(lambda std: np.log(ser_of_total_std(std) / TARGET_SER), 0.05, 0.5)
    return np.sqrt(total_std**2 - level_std**2)


def test_thresholds_follow_eyes_that_are_off_centre():
    # The lower eye is 0.03 (1% of the OMA) above its nominal threshold, and
    # the upper eye 0.03 below.  The middle eye is 0.06 smaller.
    offset, level_std = 0.03, 0.05
    d, msmts = histogram(lambda ui: column([offset, 1 + offset, 2 - offset, 3 - offset], level_std))

    # Trimmed thresholds: in the middle of each eye
    expected_trimmed = noise_for(lambda s: (4 * Q(0.5 / s) + 2 * Q((0.5 - offset) / s)) / 4, level_std)
    R = compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER)
    assert R == pytest.approx(expected_trimmed, rel=5e-4)

    # Nominal thresholds: each outer eye has its threshold 0.03 off centre
    expected = noise_for(lambda s: (4 * Q((0.5 - offset) / s) + 2 * Q((0.5 + offset) / s)) / 4, level_std)
    R = compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER, trim_thresholds=False)
    assert R == pytest.approx(expected, rel=5e-4)
    assert expected_trimmed > 1.01 * expected


def test_trims_that_are_found():
    from stateye.measurements.histogram_analysis import compute_tdecq_noise

    offset = 0.03
    d, msmts = histogram(lambda ui: column([offset, 1 + offset, 2 - offset, 3 - offset], 0.05))
    _, _, trims = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER)
    assert trims == pytest.approx([offset, 0, -offset], abs=1e-12)

    # Eyes in the middle of their nominal thresholds: nothing is moved
    d, msmts = histogram(lambda ui: column([0, 1, 2, 3], 0.05))
    nominal = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER, trim_thresholds=False)
    trimmed = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER)
    assert trimmed[2] == pytest.approx([0, 0, 0], abs=1e-12)
    assert trimmed[0] == pytest.approx(nominal[0], rel=1e-9)


def test_thresholds_move_by_no_more_than_2_percent_of_the_oma():
    # The outer eyes are 0.12 (4% of the OMA) off centre: the thresholds stop at 0.06
    offset, limit, level_std = 0.12, 0.02 * OMA, 0.04
    d, msmts = histogram(lambda ui: column([offset, 1 + offset, 2 - offset, 3 - offset], level_std))

    def ser(s):
        near, far = 0.5 + limit - offset, 0.5 - limit + offset  # from the outer thresholds to the levels either side
        return (2 * Q(near / s) + 2 * Q(far / s) + 2 * Q((0.5 - offset) / s)) / 4

    R = compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER)
    assert R == pytest.approx(noise_for(ser, level_std), rel=5e-4)

    from stateye.measurements.histogram_analysis import compute_tdecq_noise

    _, _, trims = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER)
    assert trims == pytest.approx([limit, 0, -limit], abs=1e-12)


def test_one_set_of_thresholds_for_both_windows():
    """
    The two windows share the thresholds.  Here the left window wants the lower
    threshold higher and the right window wants it lower, and the best
    thresholds make the larger of the two error ratios as small as it can be.
    """
    from stateye.measurements.histogram_analysis import TDECQ_NUM_TRIMS, compute_tdecq_noise

    level_std = 0.06
    early = column([0.05, 1.04, 2.0, 3.0], level_std)
    late = column([-0.04, 0.97, 1.98, 2.95], level_std)
    d, msmts = histogram(lambda ui: early if ui < 0.5 else late)
    sigma, _, trims = compute_tdecq_noise(d, msmts, OMA, Ceq=1.0, TARGET_SER=TARGET_SER, sweep_phase=False)

    # The same, written out for gaussian levels
    grid = OMA * np.linspace(-0.02, 0.02, TDECQ_NUM_TRIMS)

    def ser(levels, thresholds, s):
        below, above = np.array(levels[:3]), np.array(levels[1:])
        return np.sum(Q((thresholds - below) / s) + Q((above - thresholds) / s)) / 4

    def best(s):
        return min(
            (max(ser([0.05, 1.04, 2.0, 3.0], t, s), ser([-0.04, 0.97, 1.98, 2.95], t, s)), (t1, t2, t3))
            for t1 in grid for t2 in grid for t3 in grid
            for t in [np.array([0.5 + t1, 1.5 + t2, 2.5 + t3])]
        )

    total_std = brentq(lambda s: np.log(best(s)[0] / TARGET_SER), 0.08, 0.3, xtol=1e-7)
    assert sigma == pytest.approx(np.sqrt(total_std**2 - level_std**2), rel=1e-3)
    assert trims == pytest.approx(best(total_std)[1], abs=1e-12)
    # Neither window gets the lower threshold it would choose on its own
    assert -0.02 * OMA < trims[0] < 0.02 * OMA


def test_trimming_never_allows_less_noise():
    rng = np.random.default_rng(4)
    for _ in range(5):
        levels = np.array([0.0, 1.0, 2.0, 3.0]) + rng.uniform(-0.08, 0.08, 4)
        d, msmts = histogram(lambda ui: column(levels, 0.05 + 0.3 * abs(ui - 0.55)))
        nominal = compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER, trim_thresholds=False)
        trimmed = compute_tdecq_r(d, msmts, OMA, S=0, Ceq=1.0, TARGET_SER=TARGET_SER)
        assert trimmed >= nominal * (1 - 1e-9)
