def test_q_scale_fit_empty_slice():
    # A histogram slice without any samples has nothing to fit, and must
    # contribute no bit errors (rather than raising).
    from stateye.measurements.bathtub import q_scale_fit
    import numpy as np

    y = np.linspace(0.0, 1.0, 1024)
    ber = q_scale_fit(input_scale=y, hist1d=np.zeros(len(y)), rho_t=0.1, mean_shift=0.0)

    assert ber.shape == y.shape
    assert np.all(ber == 0)


def test_vertical_bathtub_with_empty_slices():
    # Bathtubs of histograms that contain all-zero (sampling phase, pattern)
    # slices must be finite, and the empty slices must not change the result.
    from stateye.measurements.bathtub import (
        generate_vertical_bathtub_nrz,
        generate_vertical_bathtub_pam4,
    )
    import numpy as np

    np.random.seed(1123124)
    nx, ny = 8, 256
    y = np.linspace(-0.5, 1.5, ny)

    for num_levels, num_eyes in ((2, 1), (4, 3)):
        levels = np.linspace(0, 1, num_levels)
        hist = np.zeros((nx, ny, num_levels))
        for idx, level in enumerate(levels):
            for sidx in range(nx):
                samples = np.random.normal(loc=level, scale=0.03, size=2000)
                hist[sidx, :, idx], _ = np.histogram(samples, bins=ny, range=(y[0], y[-1]))

        kwargs = dict(
            pattern_indices=np.arange(num_levels),
            pattern_counts=np.full(num_levels, 2000 * nx),
            data_values=np.arange(num_levels),
            y_scale=y,
        )
        if num_levels == 2:
            generate = generate_vertical_bathtub_nrz
            kwargs["sensitivity"] = 0.0
        else:
            generate = generate_vertical_bathtub_pam4

        def run(h):
            bathtub = np.zeros((nx, ny, num_eyes))
            raw_bathtub = np.zeros((nx, ny, num_eyes))
            generate(hist=h, bathtub=bathtub, raw_bathtub=raw_bathtub, **kwargs)
            return bathtub, raw_bathtub

        full_bathtub, full_raw_bathtub = run(hist)

        # Empty the top level at the last two sampling phases
        hist_with_gaps = hist.copy()
        hist_with_gaps[-2:, :, -1] = 0
        bathtub, raw_bathtub = run(hist_with_gaps)

        assert np.all(np.isfinite(bathtub)) and np.all(np.isfinite(raw_bathtub))
        # Phases with data are unaffected
        assert np.array_equal(bathtub[:-2], full_bathtub[:-2])
        assert np.array_equal(raw_bathtub[:-2], full_raw_bathtub[:-2])
        # The phases with the empty slice only lose that slice's errors
        assert np.all(bathtub[-2:] <= full_bathtub[-2:])
        assert np.all(raw_bathtub[-2:] <= full_raw_bathtub[-2:])


def test_q_scale_fit_does_not_depend_on_rounding_of_the_last_cdf_point():
    """
    The fitted tail depends on the shape of the histogram only, so apart from
    its overall scale it is the same for every transition density.  (The last
    CDF point used to enter the fit, as a far outlier, whenever rounding left
    it one bit short of rho_t.)
    """
    import numpy as np
    from stateye.measurements.bathtub import q_scale_fit

    rng = np.random.default_rng(0)
    y = np.linspace(-1, 1, 400)
    hist1d = np.histogram(rng.normal(0.2, 0.1, 500), bins=np.append(y, y[-1] + y[1] - y[0]))[0].astype(float)

    reference = q_scale_fit(input_scale=y, hist1d=hist1d, rho_t=1.0, mean_shift=0)
    for count in range(150, 250):
        for total in (5993, 5994, 5995, 5996):
            rho_t = count / total
            ber = q_scale_fit(input_scale=y, hist1d=hist1d, rho_t=rho_t, mean_shift=0)
            assert np.allclose(ber / rho_t, reference, rtol=1e-6, atol=1e-12), (count, total)
