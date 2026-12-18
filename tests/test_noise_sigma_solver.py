def test_solve_noise_sigma():
    # The error ratio of a histogram is exactly zero below some sigma (a cliff
    # in log scale) and saturates above it.  An unbracketed solver started at
    # large sigma steps over the cliff and fails; the bracketed solve must not.
    from stateye.measurements.histogram_analysis import solve_noise_sigma, Q
    import numpy as np

    distance = 0.1  # distance of the (single) level to the threshold

    def get_error_ratio(sigma):
        if sigma < 2e-3:
            return 0.0
        return Q(distance / sigma)

    for target in (1e-12, 4.56e-4, 1e-2):
        sigma, status = solve_noise_sigma(get_error_ratio, target, sigma_lo=1e-4, sigma_hi=10.0)
        assert status == "ok"
        assert np.isclose(Q(distance / sigma), target, rtol=1e-6, atol=0)

    # Closed eye: an error floor above the target
    sigma, status = solve_noise_sigma(
        lambda sigma: 1e-2 + get_error_ratio(sigma), 4.56e-4, sigma_lo=1e-4, sigma_hi=10.0
    )
    assert np.isnan(sigma) and status.startswith("closed eye")

    # The target is never reached
    sigma, status = solve_noise_sigma(get_error_ratio, 0.6, sigma_lo=1e-4, sigma_hi=10.0)
    assert np.isnan(sigma) and status != "ok"


def _pam4_histogram(level_std, ny=1024, nx=256):
    # Histogram data for 4 gaussian levels at 0, 1, 2, 3 (the same at every
    # time), one histogram per symbol
    import numpy as np
    from scipy.special import erf

    edges = np.linspace(-1.5, 4.5, ny + 1)
    y = edges[:-1]
    h = np.zeros((ny, 4))
    for level in range(4):
        h[:, level] = np.diff(0.5 * (1 + erf((edges - level) / (level_std * np.sqrt(2)))))
    d = {"hd_symbol": np.tile(h, (nx, 1, 1)), "x": np.arange(nx, dtype=float), "dx": 1.0, "y": y + 0.5 * (y[1] - y[0])}
    msmts = {"average": 1.5}
    return d, msmts


def test_compute_tdecq_r():
    # Four gaussian levels with a std of s have a SER of 1.5 * Q(0.5 / sqrt(s^2 + (Ceq * N)^2))
    # when noise with a std of Ceq * N is added, which gives N in closed form (up to
    # the discretization of the histogram).  The thresholds (0.5, 1.5 and 2.5)
    # do not lie on the centers of the histogram's bins.
    from stateye.measurements.histogram_analysis import compute_tdecq_r, Q
    from scipy.special import erfcinv
    import numpy as np
    import warnings

    target_ser, oma = 4.56e-4, 3.0
    total_std = 0.5 / (np.sqrt(2) * erfcinv(2 * target_ser / 1.5))
    assert np.isclose(1.5 * Q(0.5 / total_std), target_ser)

    for level_std in (0.02, 0.08, 0.12):
        for Ceq in (1.0, 2.45):
            for ny in (256, 1024, 4096):
                d, msmts = _pam4_histogram(level_std, ny=ny)
                expected = np.sqrt(total_std**2 - level_std**2) / Ceq
                R = compute_tdecq_r(d, msmts, oma, S=0, Ceq=Ceq, TARGET_SER=target_ser)
                # Coarse bins widen the levels slightly (by dy^2 / 12 in variance)
                rtol = 5e-3 if ny == 256 else 5e-4
                assert np.isclose(R, expected, rtol=rtol), (level_std, Ceq, ny, R, expected)

    # Closed eye: the levels alone exceed the target SER.  No amount of noise
    # can be added, so the result is not a number.
    d, msmts = _pam4_histogram(level_std=0.3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        R = compute_tdecq_r(d, msmts, oma, S=0, Ceq=1.0, TARGET_SER=target_ser)
    assert np.isnan(R)
    assert any("closed eye" in str(w.message) for w in caught)

    # An OMA that could not be measured gives no result (and no warning)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(compute_tdecq_r(d, msmts, np.nan, S=0, Ceq=1.0, TARGET_SER=target_ser))


def test_compute_tdecq_r_counts_samples_on_the_wrong_side_of_a_threshold():
    # Equation (180-8): a sample of symbol 0 that is already above the lower
    # threshold is more likely than not to be an error, however small the noise.
    from stateye.measurements.histogram_analysis import compute_tdecq_r
    import numpy as np
    import warnings

    target_ser, oma = 4.56e-4, 3.0
    d, msmts = _pam4_histogram(level_std=0.02)
    row = np.argmin(np.abs(d["y"] - 0.7))  # between the lower threshold (0.5) and level 1
    open_eye = compute_tdecq_r(d, msmts, oma, S=0, Ceq=1.0, TARGET_SER=target_ser)

    # 0.01% of the samples: below the target, so some noise can still be added
    d["hd_symbol"][:, row, 0] += 1e-4 * d["hd_symbol"][0].sum()
    R = compute_tdecq_r(d, msmts, oma, S=0, Ceq=1.0, TARGET_SER=target_ser)
    assert 0 < R < open_eye

    # 0.1% of the samples: above the target on their own
    d["hd_symbol"][:, row, 0] += 1e-3 * d["hd_symbol"][0].sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(compute_tdecq_r(d, msmts, oma, S=0, Ceq=1.0, TARGET_SER=target_ser))

    # The same samples belong where they are if they are of symbol 1
    d, msmts = _pam4_histogram(level_std=0.02)
    d["hd_symbol"][:, row, 1] += 1e-3 * d["hd_symbol"][0].sum()
    assert compute_tdecq_r(d, msmts, oma, S=0, Ceq=1.0, TARGET_SER=target_ser) > 0.5 * open_eye
