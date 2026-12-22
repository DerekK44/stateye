from .utilities import (
    get_wvf_pts,
    filter,
    compute_abs_edge_time,
    find_crossing,
    compute_overshoot,
    compute_undershoot,
)
import numpy as np
from .timer import timer
from typing import Optional, Tuple

"""
Functions for analyzing time series waveforms prior to adding them to the
2D eye histogram.
"""

# assumes rise value bit is 0, fall value bit is 1
FILTER_MAP_NRZ = {
    "xp": {
        "fbefore_rise": [0,],
        "fafter_rise": [1, 1],
        "fbefore_fall": [1,],
        "fafter_fall": [0, 0]
    },
    "4140": {
        "fbefore_rise": [0]*3,
        "fafter_rise": [1]*4,
        "fbefore_fall": [1]*3,
        "fafter_fall": [0]*4
    },
    "8180": {
        "fbefore_rise": [0]*7,
        "fafter_rise": [1]*8,
        "fbefore_fall": [1]*7,
        "fafter_fall": [0]*8
    },
}
# assumes rise value bit is 0, fall value bit is 3
FILTER_MAP_PAM4 = {
    "xp": {
        "fbefore_rise": [0,],
        "fafter_rise": [3, 3],
        "fbefore_fall": [3,],
        "fafter_fall": [0, 0]
    },
    "4140": {
        "fbefore_rise": [0]*3,
        "fafter_rise": [3]*4,
        "fbefore_fall": [3]*3,
        "fafter_fall": [0]*4
    },
    "8180": {
        "fbefore_rise": [0]*7,
        "fafter_rise": [3]*8,
        "fbefore_fall": [3]*7,
        "fafter_fall": [0]*8
    },
}

def nrz_waveform_analysis(
    time: np.ndarray,
    wvf: np.ndarray,
    sampling_indices: np.ndarray,
    initial_threshold: float,
    period: float,
    symbols: Optional[np.ndarray] = None,
) -> Tuple[dict, dict]:
    """
    Perform all standard waveform measurements for a NRZ signal

    `symbols` are the symbols that were sent, one per sampling index.  If they
    are not known, they are decided by comparing the waveform to a threshold.
    """
    msmts = {}  # keep track of measured values
    counts = {}  # keep track of # of measurements observed for each value

    # Compute and store data amplitudes (wvf_s), and binary values (data)
    wvf_sampled = get_wvf_pts(sampling_indices, wvf)

    midpt_sampling_indices = (sampling_indices[1:] + sampling_indices[:-1]) / 2
    wvf_sampled_midpts = get_wvf_pts(midpt_sampling_indices, wvf)
    data = (wvf_sampled > initial_threshold).astype(int) if symbols is None else symbols
    compute_value_at_crossing(wvf_sampled_midpts, data, 0, "zero_level_xp", msmts, counts)
    compute_value_at_crossing(wvf_sampled_midpts, data, 1, "one_level_xp", msmts, counts)
    msmts["threshold"] = 0.5 * (msmts["one_level_xp"] + msmts["zero_level_xp"])
    counts["threshold"] = min([counts["zero_level_xp"], counts["one_level_xp"]])

    # Re-compute data, one-level, and zero-level with newer sampling threshold
    if symbols is None:
        data = (np.array(wvf_sampled) > msmts["threshold"]).astype(int)
    compute_value_at_crossing(wvf_sampled_midpts, data, 0, "zero_level_xp", msmts, counts)
    compute_value_at_crossing(wvf_sampled_midpts, data, 1, "one_level_xp", msmts, counts)
    msmts["threshold"] = 0.5 * (msmts["one_level_xp"] + msmts["zero_level_xp"])
    counts["threshold"] = min([counts["zero_level_xp"], counts["one_level_xp"]])

    msmts["oma_xp"] = msmts["one_level_xp"] - msmts["zero_level_xp"]
    counts["oma_xp"] = counts["threshold"]
    if (msmts["one_level_xp"] > 0) and (msmts["zero_level_xp"] > 0):
        msmts["extinction_ratio_xp"] = 10 * np.log10(msmts["one_level_xp"] / msmts["zero_level_xp"])
        counts["extinction_ratio_xp"] = counts["oma_xp"]
    else:
        msmts["extinction_ratio_xp"] = np.nan
        counts["extinction_ratio_xp"] = 0

    msmts["average"], counts["average"] = np.mean(wvf), len(wvf)

    sps = period / (time[1] - time[0])
    compute_x1x0_oma(wvf_sampled, data, wvf, sampling_indices, sps, msmts, counts, pattern_length=8)
    compute_x1x0_oma(wvf_sampled, data, wvf, sampling_indices, sps, msmts, counts, pattern_length=4)
    compute_edge_statistics(msmts, counts, time, wvf, sampling_indices, data, period)

    return msmts, counts


def pam4_waveform_analysis(
    time: np.ndarray,
    wvf: np.ndarray,
    sampling_indices: np.ndarray,
    initial_threshold_lower: float,
    initial_threshold_middle: float,
    initial_threshold_upper: float,
    period: float,
    symbols: Optional[np.ndarray] = None,
) -> Tuple[dict, dict]:
    """
    Perform all standard waveform measurements for a 4-level PAM signal

    `symbols` are the symbols that were sent, one per sampling index.  If they
    are not known, they are decided by comparing the waveform to thresholds.
    """
    msmts = {}  # keep track of measured values
    counts = {}  # keep track of # of measurements observed for each value

    def determine_bits(sv: np.ndarray, t_lower: float, t_middle: float, t_upper: float) -> int:
        if symbols is not None:
            return symbols
        data = np.zeros(len(sv), dtype=int)
        data[(sv > t_lower) & (sv <= t_middle)] = 1
        data[(sv > t_middle) & (sv <= t_upper)] = 2
        data[sv > t_upper] = 3
        return data
    # Compute and store data amplitudes (wvf_s), and binary values (data)
    wvf_sampled = get_wvf_pts(sampling_indices, wvf)

    midpt_sampling_indices = (sampling_indices[1:] + sampling_indices[:-1]) / 2
    wvf_sampled_midpts = get_wvf_pts(midpt_sampling_indices, wvf)
    data = determine_bits(wvf_sampled, initial_threshold_lower, initial_threshold_middle, initial_threshold_upper)
    for v, vstr in zip([0, 1, 2, 3], ["zero_level_xp", "one_level_xp", "two_level_xp", "three_level_xp"]):
        compute_value_at_crossing(wvf_sampled_midpts, data, v, vstr, msmts, counts)
    msmts["threshold_lower"] = 0.5 * (msmts["one_level_xp"] + msmts["zero_level_xp"])
    counts["threshold_lower"] = min([counts["one_level_xp"], counts["zero_level_xp"]])
    msmts["threshold"] = 0.5 * (msmts["two_level_xp"] + msmts["one_level_xp"])
    counts["threshold"] = min([counts["two_level_xp"], counts["one_level_xp"]])
    msmts["threshold_upper"] = 0.5 * (msmts["three_level_xp"] + msmts["two_level_xp"])
    counts["threshold_upper"] = min([counts["three_level_xp"], counts["two_level_xp"]])

    # Re-compute data, with newer sampling threshold
    data = determine_bits(np.array(wvf_sampled), msmts["threshold_lower"], msmts["threshold"], msmts["threshold_upper"])
    for v, vstr in zip([0, 1, 2, 3], ["zero_level_xp", "one_level_xp", "two_level_xp", "three_level_xp"]):
        compute_value_at_crossing(wvf_sampled_midpts, data, v, vstr, msmts, counts)

    # Compute the OMA with the current threshold estimates
    sps = period / (time[1] - time[0])
    compute_oma_outer(wvf_sampled, data, wvf, sampling_indices, sps, msmts, counts)
    # Estimate from runs of 4, for patterns too short to have runs of 7 threes
    # and 6 zeros, such as PRBS9Q
    compute_oma_outer(
        wvf_sampled, data, wvf, sampling_indices, sps, msmts, counts,
        three_run_length=4, zero_run_length=4, suffix="outer4",
    )
    msmts["average"], counts["average"] = np.mean(wvf), len(wvf)

    # Re-compute the thresholds using the OMA and average power (these need to be recomputed in a particular way for the TDECQ measurement later)
    # See Eq. 121-1 through 121-3 in 802.3bs
    msmts["threshold_lower"] = msmts["average"] - msmts["oma_outer"]/3
    counts["threshold_lower"] = min([counts["average"], counts["oma_outer"]])
    msmts["threshold"] = msmts["average"]
    counts["threshold"] = counts["average"]
    msmts["threshold_upper"] = msmts["average"] + msmts["oma_outer"]/3
    counts["threshold_upper"] = min([counts["average"], counts["oma_outer"]])

    msmts["oma_xp"] = msmts["three_level_xp"] - msmts["zero_level_xp"]
    counts["oma_xp"] = min([counts["three_level_xp"], counts["zero_level_xp"]])
    if (msmts["three_level_xp"] > 0) and (msmts["zero_level_xp"] > 0):
        msmts["extinction_ratio_xp"] = 10 * np.log10(msmts["three_level_xp"] / msmts["zero_level_xp"])
        counts["extinction_ratio_xp"] = counts["oma_xp"]
    else:
        msmts["extinction_ratio_xp"] = np.nan
        counts["extinction_ratio_xp"] = 0

    compute_x1x0_oma(wvf_sampled, data, wvf, sampling_indices, sps, msmts, counts, pattern_length=8, format="PAM4")
    compute_x1x0_oma(wvf_sampled, data, wvf, sampling_indices, sps, msmts, counts, pattern_length=4, format="PAM4")
    compute_edge_statistics(msmts, counts, time, wvf, sampling_indices, data, period, format="PAM4")
    compute_transition_time_outer(msmts, counts, time, wvf, sampling_indices, data, sps)
    return msmts, counts


@timer
def compute_value_at_crossing(
    wvf_at_crossing: np.ndarray,
    data: np.ndarray,
    value: int,
    value_str: str,
    msmts: dict,
    counts: dict,
) -> None:
    fb = np.array([value], dtype=int)
    fa = np.array([], dtype=int)
    matches = filter(int(value), fbefore=fb, fafter=fa, data=data)[1:]
    if np.sum(matches) == 0:
        msmts[value_str], counts[value_str] = np.nan, 0
    else:
        msmts[value_str] = np.dot(matches, wvf_at_crossing) / np.sum(matches)
        counts[value_str] = np.sum(matches)


@timer
def compute_x1x0_oma(
    wvf_sampled: np.ndarray,
    data: np.ndarray,
    wvf: np.ndarray, 
    sampling_indices: np.ndarray,
    sps: float,
    msmts: dict,
    counts: dict,
    pattern_length: int,
    format: str = "NRZ",
) -> None:
    """
    Compute the OMA for a given pattern length.  This shall be computed in a way consistent with
    Section 68.6.2 - Optical Modulation Amplitude (OMA) from IEEE 802.3

    'For the purposes of Clause 68, OMA is defined by the measurement method given in 52.9.5, 
    and as illustrated in Figure 68–4. The mean logic ONE and mean logic ZERO values are measured 
    over the center 20% of the two time intervals of the square wave. The OMA is the difference 
    between these two means.'

    From Section 52.9.5:
    'Measure the mean optical power P1 of the logic “1” as defined over the center 20% of the time 
    interval where the signal is in the high state. (See Figure 52–6.)'
    'Measure the mean optical power P0 of the logic “0” as defined over the center 20% of the time 
    interval where the signal is in the low state. (See Figure 52–6.)'

    From 58.7.6:
    OMA = P1 - P0
    ER = P1 / P0 (or 10 log10(P1/P0) in dB)
    Pmean = (P0 + P1)/2
    """
    pstr = f"{pattern_length}1{pattern_length}0"
    oma_key = "oma_" + pstr
    zero_key = "zero_level_" + pstr
    er_key = "extinction_ratio_" + pstr
    if format == "NRZ":
        one_key = "one_level_" + pstr
        one_value = 1
    else:  # PAM4
        one_key = "three_level_" + pstr
        one_value = 3
    one_matches = filter(
        one_value,
        fbefore=np.array([one_value] * (pattern_length - 1), dtype=int),
        fafter=np.array([], dtype=int),
        data=data,
    )
    zero_matches = filter(
        0,
        fbefore=np.array([0] * (pattern_length - 1), dtype=int),
        fafter=np.array([], dtype=int),
        data=data,
    )
    one_matches = np.asarray(one_matches).astype(bool)
    zero_matches = np.asarray(zero_matches).astype(bool)
    wvf_sampled = np.asarray(wvf_sampled)
    
    one_segment_starts, one_segment_stops, num_one_segments = get_contiguous_segments(one_matches)
    zero_segment_starts, zero_segment_stops, num_zero_segments = get_contiguous_segments(zero_matches)

    one_values = []
    for i in range(num_one_segments):
        start_idx = sampling_indices[one_segment_starts[i]] - (pattern_length - 0.5)*sps
        stop_idx = sampling_indices[one_segment_stops[i]] + 0.5*sps

        start_idx_center_20 = round(start_idx + 0.4 * (stop_idx - start_idx))
        stop_idx_center_20 = round(start_idx + 0.6 * (stop_idx - start_idx))
        one_values += wvf[start_idx_center_20:stop_idx_center_20].tolist()

    zero_values = []
    for i in range(num_zero_segments):
        start_idx = sampling_indices[zero_segment_starts[i]] - (pattern_length - 0.5)*sps
        stop_idx = sampling_indices[zero_segment_stops[i]] + 0.5*sps

        start_idx_center_20 = round(start_idx + 0.4 * (stop_idx - start_idx))
        stop_idx_center_20 = round(start_idx + 0.6 * (stop_idx - start_idx))
        zero_values += wvf[start_idx_center_20:stop_idx_center_20].tolist()

    if (num_one_segments == 0) or (num_zero_segments == 0):
        msmts[oma_key], counts[oma_key] = np.nan, 0
        msmts[one_key], counts[one_key] = np.nan, 0
        msmts[zero_key], counts[zero_key] = np.nan, 0
        msmts[er_key], counts[er_key] = np.nan, 0
    else:
        p0, p1 = np.mean(zero_values), np.mean(one_values)
        msmts[zero_key] = p0
        counts[zero_key] = num_zero_segments
        msmts[one_key] = p1
        counts[one_key] = num_one_segments
        msmts[oma_key] = p1 - p0
        counts[oma_key] = min([num_zero_segments, num_one_segments])
        if (p0 > 0) and (p1 > 0):
            msmts[er_key] = 10 * np.log10(p1 / p0)
        else:
            # The extinction ratio is not defined for levels that are not positive
            msmts[er_key] = np.nan
        counts[er_key] = counts[oma_key]


@timer
def compute_oma_outer(
    wvf_sampled: np.ndarray,
    data: np.ndarray,
    wvf: np.ndarray, 
    sampling_indices: np.ndarray,
    sps: float,
    msmts: dict,
    counts: dict,
    three_run_length: int = 7,
    zero_run_length: int = 6,
    suffix: str = "outer",
):
    """
    Compute the outer OMA for a PAM4 signal.  This shall be computed in a way consistent with
    Section 180.9.5 - Optical Modulation Amplitude (OMA) from IEEE 802.3dj

    Every run of 7 or more threes (6 or more zeros) is used, and its level is taken over the
    central 2 UI of its first 7 UI (6 UI), so that every run is measured the
    same time after its leading edge.

    Also computes the extinction ratio.

    With the defaults, the results are stored as oma_outer, three_level_outer,
    zero_level_outer and extinction_ratio_outer.  Shorter runs (with a different
    `suffix`) give an estimate for patterns that have no runs of 7 threes and 6
    zeros, such as PRBS9Q.  The levels are still taken over 2 UI, so with runs
    of 4 they include more of the settling after each edge.
    """
    oma_key = "oma_" + suffix
    zero_key = "zero_level_" + suffix
    three_key = "three_level_" + suffix
    er_key = "extinction_ratio_" + suffix
    pattern_length_three = three_run_length
    pattern_length_zero = zero_run_length
    three_matches = filter(
        3,
        fbefore=np.array([3] * (pattern_length_three - 1), dtype=int),
        fafter=np.array([], dtype=int),
        data=data,
    )
    zero_matches = filter(
        0,
        fbefore=np.array([0] * (pattern_length_zero - 1), dtype=int),
        fafter=np.array([], dtype=int),
        data=data,
    )
    three_matches = np.asarray(three_matches).astype(bool)
    zero_matches = np.asarray(zero_matches).astype(bool)
    wvf_sampled = np.asarray(wvf_sampled)
    
    # Find all sections of data of length >= pattern_length.
    # First group into contiguous sections (results of filter() can overlap)
    three_segment_starts, three_segment_stops, num_three_segments = get_contiguous_segments(three_matches)
    zero_segment_starts, zero_segment_stops, num_zero_segments = get_contiguous_segments(zero_matches)

    three_values = central_2ui_of_runs(wvf, sampling_indices, three_segment_starts, sps, pattern_length_three)
    zero_values = central_2ui_of_runs(wvf, sampling_indices, zero_segment_starts, sps, pattern_length_zero)

    if (num_three_segments == 0) or (num_zero_segments == 0):
        msmts[oma_key], counts[oma_key] = np.nan, 0
        msmts[three_key], counts[three_key] = np.nan, 0
        msmts[zero_key], counts[zero_key] = np.nan, 0
        msmts[er_key], counts[er_key] = np.nan, 0
    else:
        p0, p3 = np.mean(zero_values), np.mean(three_values)
        msmts[zero_key] = p0
        counts[zero_key] = num_zero_segments
        msmts[three_key] = p3
        counts[three_key] = num_three_segments
        msmts[oma_key] = p3 - p0
        counts[oma_key] = min([num_zero_segments, num_three_segments])
        if (p0 > 0) and (p3 > 0):
            msmts[er_key] = 10 * np.log10(p3 / p0)
        else:
            # The extinction ratio is not defined for levels that are not positive
            msmts[er_key] = np.nan
        counts[er_key] = counts[oma_key]


# Symbols before and after the edges used for the transmitter transition
# time: the rising edge in 00000333333 and the falling edge in 33333000000
TRANSITION_TIME_SYMBOLS_BEFORE = 5
TRANSITION_TIME_SYMBOLS_AFTER = 6


@timer
def compute_transition_time_outer(
    msmts: dict,
    counts: dict,
    time: np.ndarray,
    wvf: np.ndarray,
    sampling_indices: np.ndarray,
    data: np.ndarray,
    sps: float,
) -> None:
    """
    Compute the transmitter transition time of a PAM4 signal, as in 180.9.12 of
    IEEE P802.3dj:

    'Transmitter transition time is defined as the slower of the time interval
    of the transition from 20% of OMAouter to 80% of OMAouter, or from 80% of
    OMAouter to 20% of OMAouter, for the rising and falling edges respectively.
    [...] The 0% level and the 100% level are P0 and P3 as defined by the
    OMAouter measurement procedure (see 180.9.5).  When the SSPRQ pattern is
    used, the rising edge used for the measurement is that within the
    00000333333 symbol sequence, and the falling edge is that within the
    33333000000 symbol sequence.'

    Those edges are used whatever the pattern is.  The two times are taken on
    each edge and averaged over the edges, and stored as rise_time_20-80_outer
    and fall_time_80-20_outer; transition_time_outer is the larger of the two.
    It needs both, and the outer OMA.
    """
    p0, oma = msmts["zero_level_outer"], msmts["oma_outer"]
    wvf = np.asarray(wvf)
    for key, first, second in (("rise_time_20-80_outer", 0, 3), ("fall_time_80-20_outer", 3, 0)):
        # Marks the last symbol before each edge
        edges = filter(
            first,
            fbefore=np.array([first] * (TRANSITION_TIME_SYMBOLS_BEFORE - 1), dtype=int),
            fafter=np.array([second] * TRANSITION_TIME_SYMBOLS_AFTER, dtype=int),
            data=data,
        )
        durations = []
        if np.isfinite(oma) and oma > 0:
            for i in np.flatnonzero(edges):
                # The edge is half a UI after the sampling point of symbol i.
                # Look 1.5 UI either side of it.
                start = max(int(np.ceil(sampling_indices[i] - sps)), 0)
                stop = min(int(np.floor(sampling_indices[i] + 2 * sps)) + 1, len(wvf))
                t20 = find_crossing(time[start:stop], wvf[start:stop], p0 + 0.2 * oma)
                t80 = find_crossing(time[start:stop], wvf[start:stop], p0 + 0.8 * oma)
                duration = t80 - t20 if second > first else t20 - t80
                if np.isfinite(duration):
                    durations.append(duration)
        msmts[key], counts[key] = (np.mean(durations), len(durations)) if durations else (np.nan, 0)
    num_rise, num_fall = counts["rise_time_20-80_outer"], counts["fall_time_80-20_outer"]
    if (num_rise == 0) or (num_fall == 0):
        msmts["transition_time_outer"], counts["transition_time_outer"] = np.nan, 0
    else:
        msmts["transition_time_outer"] = max(msmts["rise_time_20-80_outer"], msmts["fall_time_80-20_outer"])
        counts["transition_time_outer"] = min(num_rise, num_fall)


def central_2ui_of_runs(
    wvf: np.ndarray,
    sampling_indices: np.ndarray,
    segment_starts: list,
    sps: float,
    run_length: int,
) -> np.ndarray:
    """
    Returns the samples in the central 2 UI of the first `run_length` UI of
    every run.  `segment_starts` holds, for each run, the index of its
    `run_length`-th symbol (the first match of a filter for `run_length` equal
    symbols).  A run that is longer than `run_length` is measured over the same
    2 UI as one that is not.
    """
    values = []
    for segment_start in segment_starts:
        # Where the first symbol of the run starts
        run_start = sampling_indices[segment_start] - (run_length - 0.5) * sps
        first = max(round(run_start + sps * (run_length - 2) / 2), 0)
        last = round(run_start + sps * (run_length + 2) / 2)
        values.append(wvf[first:last])
    return np.concatenate(values) if values else np.array([])


def get_contiguous_segments(matches):
    """
    Returns the first and last index of every run of consecutive matches, and
    the number of runs.
    """
    padded = np.concatenate(([False], np.asarray(matches, dtype=bool), [False]))
    edges = np.diff(padded.astype(np.int8))
    segment_start = np.flatnonzero(edges == 1)
    segment_stop = np.flatnonzero(edges == -1) - 1
    return segment_start.tolist(), segment_stop.tolist(), len(segment_start)
    

@timer
def compute_edge_statistics(
    msmts: dict,
    counts: dict,
    time: np.ndarray,
    wvf: np.ndarray,
    sampling_indices: np.ndarray,
    data: np.ndarray,
    period: float,
    format: str = "NRZ"
):
    for oma_type in ["xp", "4140", "8180"]:
        if format == "NRZ":
            FILTER_MAP = FILTER_MAP_NRZ
            zero_level, one_level = 0, 1
            zero_level_key, one_level_key = f"zero_level_{oma_type}", f"one_level_{oma_type}"
        else:  # PAM4
            zero_level_key, one_level_key = f"zero_level_{oma_type}", f"three_level_{oma_type}"
            FILTER_MAP = FILTER_MAP_PAM4
            zero_level, one_level = 0, 3

        edge_matches_rise = filter(
            zero_level, 
            fbefore=np.array(FILTER_MAP[oma_type]["fbefore_rise"], dtype=int), 
            fafter=np.array(FILTER_MAP[oma_type]["fafter_rise"], dtype=int), 
            data=data,
        )
        rising_edge_50, rising_counts = compute_abs_edge_time(
            pattern_matches=edge_matches_rise,
            threshold=msmts["threshold"],
            s_idx=sampling_indices,
            t=time,
            y=wvf,
            period=period,
        )
        edge_matches_fall = filter(
            one_level, 
            fbefore=np.array(FILTER_MAP[oma_type]["fbefore_fall"], dtype=int), 
            fafter=np.array(FILTER_MAP[oma_type]["fafter_fall"], dtype=int), 
            data=data,
        )
        falling_edge_50, falling_counts = compute_abs_edge_time(
            pattern_matches=edge_matches_fall,
            threshold=msmts["threshold"],
            s_idx=sampling_indices,
            t=time,
            y=wvf,
            period=period,
        )
        if (rising_counts == 0) or (falling_counts == 0):
            t_center = np.nan
            msmts[f"abs_rise_time_50_{oma_type}"], counts[f"abs_rise_time_50_{oma_type}"] = np.nan, 0
            msmts[f"abs_fall_time_50_{oma_type}"], counts[f"abs_fall_time_50_{oma_type}"] = np.nan, 0
            msmts[f"dcd_{oma_type}"], counts[f"dcd_{oma_type}"] = np.nan, 0
        else:
            t_center = (rising_edge_50 + falling_edge_50) / 2
            msmts[f"abs_rise_time_50_{oma_type}"] = rising_edge_50 - t_center
            counts[f"abs_rise_time_50_{oma_type}"] = rising_counts
            msmts[f"abs_fall_time_50_{oma_type}"] = falling_edge_50 - t_center
            counts[f"abs_fall_time_50_{oma_type}"] = falling_counts
            msmts[f"dcd_{oma_type}"] = rising_edge_50 - falling_edge_50
            counts[f"dcd_{oma_type}"] = min([rising_counts, falling_counts])

        for t in [10, 20, 80, 90]:
            cur_rising_edge, cur_rising_counts = compute_abs_edge_time(
                pattern_matches=edge_matches_rise,
                threshold=msmts[f"zero_level_{oma_type}"] + (t/100) * msmts[f"oma_{oma_type}"],
                s_idx=sampling_indices,
                t=time,
                y=wvf,
                period=period,
            )
            if (cur_rising_counts == 0) or np.isnan(t_center):
                msmts[f"abs_rise_time_{t}_{oma_type}"], counts[f"abs_rise_time_{t}_{oma_type}"] = np.nan, 0
            else:
                msmts[f"abs_rise_time_{t}_{oma_type}"] = cur_rising_edge - t_center
                counts[f"abs_rise_time_{t}_{oma_type}"] = cur_rising_counts

            cur_falling_edge, cur_falling_counts = compute_abs_edge_time(
                pattern_matches=edge_matches_fall,
                threshold=msmts[f"zero_level_{oma_type}"] + (t/100) * msmts[f"oma_{oma_type}"],
                s_idx=sampling_indices,
                t=time,
                y=wvf,
                period=period,
            )
            if (cur_falling_counts == 0) or np.isnan(t_center):
                msmts[f"abs_fall_time_{t}_{oma_type}"], counts[f"abs_fall_time_{t}_{oma_type}"] = np.nan, 0
            else:
                msmts[f"abs_fall_time_{t}_{oma_type}"] = cur_falling_edge - t_center
                counts[f"abs_fall_time_{t}_{oma_type}"] = cur_falling_counts
        
        for edge, tstart, tend in [("rise", 10, 90), ("rise", 20, 80), ("fall", 90, 10), ("fall", 80, 20)]:
            t1_n = f"abs_{edge}_time_{tstart}_{oma_type}"
            t2_n = f"abs_{edge}_time_{tend}_{oma_type}"
            msmt_name = f"{edge}_time_{tstart}-{tend}_{oma_type}"
            if (counts[t1_n] == 0) or (counts[t2_n] == 0):
                msmts[msmt_name], counts[msmt_name] = np.nan, 0
            else:
                msmts[msmt_name] = msmts[t2_n] - msmts[t1_n]
                counts[msmt_name] = min([counts[t1_n], counts[t2_n]])

        # Overshoot
        over_t, over_y, over_counts = compute_overshoot(
            pattern_matches=edge_matches_rise,
            s_idx=sampling_indices,
            t=time,
            y=wvf,
            period=period,
        )
        if (rising_counts == 0) or (over_counts == 0) or np.isnan(t_center):
            msmts[f"overshoot_percentage_{oma_type}"], counts[f"overshoot_percentage_{oma_type}"] = np.nan, 0
            msmts[f"abs_overshoot_time_{oma_type}"], counts[f"abs_overshoot_time_{oma_type}"] = np.nan, 0
        else:
            msmts[f"overshoot_percentage_{oma_type}"] = (
                100 * (over_y - msmts[one_level_key]) / msmts[f"oma_{oma_type}"]
            )
            counts[f"overshoot_percentage_{oma_type}"] = min([rising_counts, over_counts])
            msmts[f"abs_overshoot_time_{oma_type}"] = over_t - t_center
            counts[f"abs_overshoot_time_{oma_type}"] = min([rising_counts, over_counts])

        # Undershoot
        under_t, under_y, under_counts = compute_undershoot(
            pattern_matches=edge_matches_fall,
            s_idx=sampling_indices,
            t=time,
            y=wvf,
            period=period,
        )
        if (falling_counts == 0) or (under_counts == 0) or np.isnan(t_center):
            msmts[f"undershoot_percentage_{oma_type}"], counts[f"undershoot_percentage_{oma_type}"] = np.nan, 0
            msmts[f"abs_undershoot_time_{oma_type}"], counts[f"abs_undershoot_time_{oma_type}"] = np.nan, 0
        else:
            msmts[f"undershoot_percentage_{oma_type}"] = (
                100 * (msmts[zero_level_key] - under_y) / msmts[f"oma_{oma_type}"]
            )
            counts[f"undershoot_percentage_{oma_type}"] = min([falling_counts, under_counts])
            msmts[f"abs_undershoot_time_{oma_type}"] = under_t - t_center
            counts[f"abs_undershoot_time_{oma_type}"] = min([falling_counts, under_counts])