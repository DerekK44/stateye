"""
Where TDECQ was measured is reported with it: the shift of the pair of sampling
windows from the sampling point, and the trim of each of the three thresholds.
"""
import warnings

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from scipy.special import erfc

import stateye.measurements.histogram_analysis as histogram_analysis
from stateye import IdealEye
from stateye.measurements.bathtub import to_q_scale

SPS = 32
SUFFIXES = ("outer", "outer4")
TRIMS = ("trim_lower", "trim_middle", "trim_upper")


def location_names(suffix):
    return [f"tdecq_{suffix}_{name}" for name in ("shift_ui",) + TRIMS]


def make_eye(noise=0.01, levels=(0.0, 0.31, 0.68, 1.0), bandwidth=0.5, long_runs=True, num_symbols=8000):
    """
    PAM-4 through a one-pole filter, which makes the eye open late in the unit
    interval.  The unequal levels put the eyes away from the nominal thresholds.
    """
    rng = np.random.default_rng(5)
    symbols = rng.integers(0, 4, num_symbols)
    if long_runs:
        for k in range(200, num_symbols, 400):
            symbols[k : k + 8] = 3
            symbols[k + 20 : k + 28] = 0
    else:
        for k in range(2, num_symbols):  # no symbol three times in a row
            if symbols[k] == symbols[k - 1] == symbols[k - 2]:
                symbols[k] = (symbols[k] + 1) % 4
    wvf = np.repeat(np.array(levels)[symbols], SPS)
    decay = np.exp(-2 * np.pi * bandwidth / SPS)
    wvf = lfilter([1 - decay], [1, -decay], wvf - wvf[0]) + wvf[0]
    noise_wvf = gaussian_filter1d(rng.normal(size=wvf.size), SPS / 4)
    eye = IdealEye(
        datarate_gbps=50,
        dt_sec=1 / 50e9 / SPS,
        format="PAM4",
        num_bits_to_filter_on_before=0,
        num_bits_to_filter_on_after=0,
    )
    eye.add_data(0.3 + wvf + noise * noise_wvf / np.std(noise_wvf), "mW")
    return eye


def Q(x):
    return 0.5 * erfc(x / np.sqrt(2))


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_location_reproduces_the_reported_tdecq(suffix):
    """
    With the windows and the thresholds put where the measurements say, the
    noise that belongs to the reported TDECQ gives exactly the target symbol
    error ratio, by Equation (180-8) of IEEE P802.3dj.
    """
    eye = make_eye()
    m = eye.get_measurements()
    shift, *trims = [m[name] for name in location_names(suffix)]
    oma = m[f"oma_{suffix}"]
    # The windows moved, and so did a threshold, or this test proves little
    assert abs(shift) > 0.02 and max(np.abs(trims)) > 0.5
    assert max(np.abs(trims)) <= 2 + 1e-9

    sigma = oma / 6 / to_q_scale(eye.tdecq_ser, rho_t=0.75) / 10 ** (m[f"tdecq_{suffix}"] / 10)
    thresholds = m["average"] + oma * np.array([-1, 0, 1]) / 3 + np.array(trims) / 100 * oma
    symbols = np.array(eye.data_values)
    hist = np.stack([eye.hist_data[:, :, symbols == v].sum(axis=2) for v in range(4)], axis=2)
    ui, y = np.arange(eye.nx) / eye.nx, eye.ymin + np.arange(eye.ny) * eye.dy
    ser = []
    for center in (0.45, 0.55):
        window = np.abs(ui - (center + shift)) <= 0.02 + 1e-9
        h = hist[window].sum(axis=0)
        errors = sum(
            h[:, i] @ Q((thresholds[i] - y) / sigma) + h[:, i + 1] @ Q((y - thresholds[i]) / sigma) for i in range(3)
        )
        ser.append(errors / h.sum())
    assert max(ser) == pytest.approx(eye.tdecq_ser, rel=1e-3)


def test_signs_and_units():
    """
    The eye is most open 0.0625 UI after the sampling point, the lower eye is
    1% of the OMA above its nominal threshold and the upper one 1% below.
    """
    nx, ny, oma = 256, 2048, 3.0
    y = np.linspace(-1.5, 4.5, ny)
    ui = np.arange(nx) / nx
    std = 0.05 + 0.5 * np.abs(ui - 0.5625)
    levels = np.array([0.03, 1.03, 1.97, 2.97])
    hist = np.exp(-((y[None, :, None] - levels[None, None, :]) ** 2) / (2 * std[:, None, None] ** 2))
    d = {"hd_symbol": hist / hist.sum(axis=1, keepdims=True), "x": np.arange(nx, dtype=float), "dx": 1.0, "y": y}
    m = {"average": 1.5, "oma_outer": oma}
    histogram_analysis.compute_tdecq_outer(d, m, "outer", S=0, Ceq=1.0, TARGET_SER=4.56e-4, Qt=3.428)
    assert m["tdecq_outer_shift_ui"] == pytest.approx(0.0625, abs=1.5 / nx)
    assert [m[f"tdecq_outer_{name}"] for name in TRIMS] == pytest.approx([1.0, 0.0, -1.0], abs=0.13)


def test_nan_when_tdecq_is_not_defined():
    # No runs of 7 threes and 6 zeros, or of 4: there is no outer OMA
    m = make_eye(long_runs=False).get_measurements()
    for suffix in SUFFIXES:
        for name in [f"tdecq_{suffix}"] + location_names(suffix):
            assert np.isnan(m[name]), name

    # A closed eye: the OMA is known, but no noise can be added
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = make_eye(noise=0.15).get_measurements()
    assert np.isfinite(m["oma_outer"])
    for suffix in SUFFIXES:
        for name in [f"tdecq_{suffix}"] + location_names(suffix):
            assert np.isnan(m[name]), name


def test_one_search_per_tdecq(monkeypatch):
    omas = []
    search = histogram_analysis.compute_tdecq_noise

    def counted(d, msmts, oma, *args, **kwargs):
        omas.append(oma)
        return search(d, msmts, oma, *args, **kwargs)

    monkeypatch.setattr(histogram_analysis, "compute_tdecq_noise", counted)
    m = make_eye().get_measurements()
    assert omas == [m["oma_outer"], m["oma_outer4"], m["oma_xp"]]


def test_scaled_and_reloaded_eyes(tmp_path):
    names = [name for suffix in SUFFIXES for name in location_names(suffix)]
    eye = make_eye()
    before = [eye.get_measurements()[name] for name in names]
    assert np.all(np.isfinite(before))

    path = str(tmp_path / "eye.h5")
    eye.save_copy(path)
    loaded = IdealEye(datarate_gbps=50, dt_sec=1 / 50e9 / SPS, format="PAM4")
    loaded.load_hdf5_dataset(filename=path)
    assert [loaded.get_measurements()[name] for name in names] == before
    assert [loaded.get_measurements(force_compute_histogram_statistics=True)[name] for name in names] == before

    # A shift in UI and trims relative to the OMA do not depend on the gain
    eye.scale_eye(2.5)
    assert [eye.get_measurements()[name] for name in names] == pytest.approx(before, abs=1e-9)
    assert all(eye.get_measurement_units()[name] is None for name in names)
