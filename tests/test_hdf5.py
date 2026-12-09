import warnings

import h5py
import numpy as np
import pytest

from stateye import IdealEye
from stateye.metadata_names import METADATA

DATARATE_GBPS = 32
SAMPLES_PER_SYMBOL = 32
DT_SEC = 1 / (DATARATE_GBPS * 1e9) / SAMPLES_PER_SYMBOL


def make_waveform(format, seed, nbits=3000):
    rng = np.random.default_rng(seed)
    levels = 2 if format == "NRZ" else 4
    symbols = rng.integers(0, levels, nbits).astype(float)
    wvf = np.repeat(symbols, SAMPLES_PER_SYMBOL)
    wvf = np.convolve(wvf, np.ones(12) / 12, mode="same")  # finite edges
    return wvf + rng.normal(0, 0.03, wvf.size)


def make_eye(format, **kwargs):
    return IdealEye(datarate_gbps=DATARATE_GBPS, dt_sec=DT_SEC, scale_y=2.0, format=format, **kwargs)


def assert_same(a, b):
    if isinstance(a, str):
        assert a == b
    else:
        assert np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def assert_eyes_match(eye1, eye2):
    assert_same(eye1.hist_data, eye2.hist_data)
    assert_same(eye1.bathtub, eye2.bathtub)
    assert_same(eye1.raw_bathtub, eye2.raw_bathtub)
    for name in METADATA + ("nz", "filter_width", "data_patterns", "x_axis"):
        assert_same(getattr(eye1, name), getattr(eye2, name))
        assert type(getattr(eye1, name)) is type(getattr(eye2, name)) or not isinstance(getattr(eye1, name), (list, str))
    msmts1, msmts2 = eye1.get_current_measurements(), eye2.get_current_measurements()
    assert msmts1.keys() == msmts2.keys()
    for key in msmts1:
        assert_same(msmts1[key], msmts2[key])
    counts1, counts2 = eye1.get_measurement_counts(), eye2.get_measurement_counts()
    assert counts1.keys() == counts2.keys()
    for key in counts1:
        assert_same(counts1[key], counts2[key])


@pytest.mark.parametrize("format", ["NRZ", "PAM4"])
def test_round_trip(tmp_path, format):
    path = str(tmp_path / "eye.h5")
    eye = make_eye(format, hdf5_path=path, dump_to_hdf5=True)
    eye.add_data(make_waveform(format, seed=1), "mV")
    eye.get_measurements()
    eye.dump_hdf5_dataset()

    eye2 = make_eye(format)
    eye2.load_hdf5_dataset(filename=path)
    assert_eyes_match(eye, eye2)


@pytest.mark.parametrize("format", ["NRZ", "PAM4"])
def test_loaded_eye_behaves_like_the_original(tmp_path, format):
    """Processing after a load gives what the original eye gives."""
    path = str(tmp_path / "eye.h5")
    eye = make_eye(format)
    eye.add_data(make_waveform(format, seed=1), "mV")
    eye.get_measurements()
    eye.save_copy(path)

    eye2 = make_eye(format)
    eye2.load_hdf5_dataset(filename=path)
    more = make_waveform(format, seed=2)
    for e in (eye, eye2):
        e.add_data(more, "mV")
        np.random.seed(7)  # the jitter kernel is built from random samples
        e.add_random_jitter(0.5, "psec")
        e.get_measurements()
        e.plot(show=False, pattern=e.data_patterns[3])
    assert_eyes_match(eye, eye2)


def test_load_into_differently_configured_eye(tmp_path):
    """The file, not the receiving object, decides the format and the pattern filter."""
    path = str(tmp_path / "eye.h5")
    eye = make_eye("PAM4", num_bits_to_filter_on_before=0, num_bits_to_filter_on_after=1)
    eye.add_data(make_waveform("PAM4", seed=1), "mV")
    eye.get_measurements()
    eye.save_copy(path)

    eye2 = make_eye("NRZ")
    eye2.load_hdf5_dataset(filename=path)
    assert_eyes_match(eye, eye2)


def test_repeated_dumps_as_the_eye_grows(tmp_path):
    path = str(tmp_path / "eye.h5")
    eye = make_eye("NRZ", hdf5_path=path, dump_to_hdf5=True)
    for seed in (1, 2, 3):
        eye.add_data(make_waveform("NRZ", seed=seed, nbits=40 * seed), "mV")
        eye.get_measurements()
        eye.dump_hdf5_dataset()

    eye2 = make_eye("NRZ")
    eye2.load_hdf5_dataset(filename=path)
    assert_eyes_match(eye, eye2)


def test_dump_without_dump_to_hdf5_flag(tmp_path):
    path = str(tmp_path / "eye.h5")
    eye = make_eye("NRZ", hdf5_path=path)
    eye.add_data(make_waveform("NRZ", seed=1), "mV")
    eye.get_measurements()
    eye.dump_hdf5_dataset()

    eye2 = make_eye("NRZ")
    eye2.load_hdf5_dataset(filename=path)
    assert_eyes_match(eye, eye2)


def test_save_copy_keeps_the_original_path(tmp_path):
    eye = make_eye("NRZ", hdf5_path=str(tmp_path / "eye.h5"))
    eye.add_data(make_waveform("NRZ", seed=1), "mV")
    eye.save_copy(str(tmp_path / "copy.h5"))
    assert eye.hdf5_path == str(tmp_path / "eye.h5")
    assert (tmp_path / "copy.h5").exists()


def test_load_file_from_before_per_threshold_bathtubs(tmp_path):
    """Older files have 2-D bathtubs and lack the newer metadata entries."""
    path = str(tmp_path / "eye.h5")
    eye = make_eye("NRZ")
    eye.add_data(make_waveform("NRZ", seed=1), "mV")
    eye.get_measurements()
    eye.save_copy(path)
    new_metadata = ["threshold_lower", "threshold_upper", "filter_bits_before", "filter_bits_after"]
    with h5py.File(path, "r+") as f:
        for name in ("bathtub", "raw_bathtub"):
            data = f[name][:, :, 0]
            del f[name]
            f.create_dataset(name, data=data)
        for name in new_metadata:
            del f["metadata"][name]

    eye2 = make_eye("NRZ")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        eye2.load_hdf5_dataset(filename=path)
    assert len(caught) == len(new_metadata)
    assert eye2.bathtub.shape == eye.bathtub.shape
    assert_same(eye.bathtub, eye2.bathtub)
    eye2.plot_bathtub(show=False)
