def test_no_runtime_warnings_for_degenerate_eyes():
    # Closed and bipolar eyes have measurements that are not defined (e.g. the
    # extinction ratio of a signal with a negative zero level).  These must be
    # NaN, without numpy RuntimeWarnings.
    from stateye import IdealEye
    from sample_signals.generate_signals import generate_data_with_filtered_noise
    import numpy as np
    import warnings

    datarate_gbps = 32
    samples_per_symbol = 32
    dt_sec = 1 / (datarate_gbps * 1e9) / samples_per_symbol

    for format, extinction_ratios in (
        ("NRZ", ("extinction_ratio_xp", "extinction_ratio_8180", "extinction_ratio_4140")),
        ("PAM4", ("extinction_ratio_xp", "extinction_ratio_outer")),
    ):
        # (bandwidth, noise, offset): bipolar open eye, bipolar closed eye
        for bw_3db_Hz, std, offset in ((25e9, 0.0, -0.5), (2e9, 0.5, -0.5)):
            np.random.seed(1123124)
            wvf = generate_data_with_filtered_noise(
                samples_per_symbol=samples_per_symbol,
                nbits=6000,
                amplitude=1,
                std=std,
                dt_sec=dt_sec,
                bw_3db_Hz=bw_3db_Hz,
                npoles=1,
                format=format,
            )
            eye = IdealEye(datarate_gbps=datarate_gbps, dt_sec=dt_sec, format=format)

            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                eye.add_data(wvf + offset, "mV")
                msmts = eye.get_measurements()

            for name in extinction_ratios:
                assert np.isnan(msmts[name]), (format, name, msmts[name])
