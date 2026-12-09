import numpy as np

from stateye.measurements.utilities import compute_overshoot, compute_undershoot, filter


def find(value, fbefore, fafter, data):
    matches = filter(value, np.array(fbefore, dtype=int), np.array(fafter, dtype=int), np.array(data, dtype=int))
    return np.flatnonzero(np.asarray(matches)).tolist()


def test_filter_matches_everywhere_the_pattern_fits():
    # A match is reported at the index of `value` within the pattern
    assert find(1, [0], [1], [0, 1, 1, 0, 0, 1, 1]) == [1, 5]  # second match ends on the last symbol
    assert find(1, [0], [1], [0, 1, 1]) == [1]  # pattern as long as the data
    assert find(1, [1, 1], [], [1, 1, 1, 0, 1, 1, 1]) == [2, 6]
    assert find(0, [], [1, 1], [0, 1, 1, 0, 1, 1]) == [0, 3]
    assert find(1, [0], [1], [0, 1]) == []  # pattern longer than the data


def test_overshoot_and_undershoot_average_only_the_edges_they_measure():
    """
    An edge too close to the end of the waveform to be measured must not be
    counted in the average.
    """
    sps, period = 8, 8.0
    bits = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1])
    y = np.repeat(bits, sps).astype(float)
    t = np.arange(y.size, dtype=float)
    s_idx = np.arange(bits.size, dtype=float) * sps + sps / 2

    rise = filter(0, np.array([0], dtype=int), np.array([1, 1], dtype=int), bits.astype(int))
    assert np.flatnonzero(np.asarray(rise)).tolist() == [1, 5, 9]  # the last one is within 4 symbols of the end
    _, peak, count = compute_overshoot(rise, s_idx, t, y, period)
    assert count == 2
    assert peak == 1.0

    fall = filter(1, np.array([1], dtype=int), np.array([0, 0], dtype=int), (1 - bits).astype(int))
    _, trough, count = compute_undershoot(fall, s_idx, t, 1.0 - y, period)
    assert count == 2
    assert trough == 0.0
