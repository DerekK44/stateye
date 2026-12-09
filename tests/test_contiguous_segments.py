import numpy as np
import pytest

from stateye.measurements.waveform_analysis import get_contiguous_segments


@pytest.mark.parametrize(
    "matches, expected",
    [
        ([0, 0, 0, 0], []),
        ([0, 1, 0, 0], [(1, 1)]),
        ([0, 1, 1, 0, 1, 1, 1, 0], [(1, 2), (4, 6)]),
        # Runs that touch either end of the data are complete runs too
        ([1, 1, 0, 1, 0, 0], [(0, 1), (3, 3)]),
        ([0, 0, 1, 0, 1, 1], [(2, 2), (4, 5)]),
        ([0, 0, 1, 0, 1, 0], [(2, 2), (4, 4)]),
        ([1, 1, 1], [(0, 2)]),
        ([], []),
    ],
)
def test_get_contiguous_segments(matches, expected):
    starts, stops, count = get_contiguous_segments(np.array(matches, dtype=bool))
    assert list(zip(starts, stops)) == expected
    assert count == len(expected)
