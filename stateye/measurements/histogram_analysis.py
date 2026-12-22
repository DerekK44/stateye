import numpy as np
from .timer import timer
from .bathtub import to_q_scale
from scipy.special import erfc
from scipy.optimize import root, brentq
from functools import lru_cache
from typing import Optional
import warnings

"""
Functions for analyzing and extracting statistics from the 2D eye histograms.
"""


def nrz_histogram_analysis(
    msmts: dict,
    counts: dict,
    hist_data: np.ndarray,
    bathtub: np.ndarray,
    ymin: np.ndarray,
    ymax: np.ndarray,
    dx: float,
    dy: float,
    threshold: float,
    pattern_counts: np.ndarray,
    tdec_s_noise: float,
    tdec_M1: float,
    tdec_M2: float,
    tdec_BER: float,
) -> dict:
    sargs = {
        "hd": np.sum(hist_data, axis=2),
        # The bathtub has one layer per threshold (nx, ny, num_thresholds), and
        # NRZ has a single threshold
        "bathtub": bathtub[:, :, 0],
        "ymin": ymin,
        "ymax": ymax,
        "dx": dx,
        "dy": dy,
        "thr": threshold,
    }
    sargs["sidx"] = round(hist_data.shape[0] / 2)  # sampling index (x)
    f = (threshold - ymin) / (ymax - ymin)
    sargs["tidx"] = round(f * hist_data.shape[1])  # threshold index (y)
    sargs["y"] = np.arange(hist_data.shape[1]) * sargs["dy"] + sargs["ymin"]
    sargs["x"] = np.arange(hist_data.shape[0]) * sargs["dx"]

    """
    Perform standard histogram measurements for a NRZ signal
    """
    msmts["inner_eye_height"] = compute_inner_eye_height(sargs)
    msmts["inner_eye_width"] = compute_inner_eye_width(sargs)
    msmts.update(compute_stats_from_nrz_bathtub(sargs))
    if msmts["eye_height_0.025"] > 0:
        msmts["vecp_xp"] = 10 * np.log10(msmts["oma_xp"] / msmts["eye_height_0.025"])
        msmts["vecp_4140"] = 10 * np.log10(msmts["oma_4140"] / msmts["eye_height_0.025"])
        msmts["vecp_8180"] = 10 * np.log10(msmts["oma_8180"] / msmts["eye_height_0.025"])
    msmts["d_lev"] = compute_d_lev(hist_data, sargs)
    counts["d_lev"] = pattern_counts

    tdec_R = compute_tdec_r(sargs, msmts, tdec_s_noise, tdec_M1, tdec_M2, tdec_BER)
    for oma_type in ["xp", "4140", "8180"]:
        msmts[f"tdec_{oma_type}"] = 10*np.log10((msmts[f"oma_{oma_type}"]/2) * (1 / (Qinv_BER(tdec_BER) * tdec_R)))

@timer
def pam4_histogram_analysis(
    msmts: dict,
    counts: dict,
    hist_data: np.ndarray,
    bathtub: np.ndarray,
    ymin: np.ndarray,
    ymax: np.ndarray,
    dx: float,
    dy: float,
    threshold_lower: float,
    threshold: float,
    threshold_upper: float,
    pattern_counts: np.ndarray,
    tdecq_s_noise: float,
    tdecq_ceq: float,
    tdecq_SER: float,
    data_values: list,
    symbols_known: bool = False,
    tdecq_oma_outer: float = np.nan,
) -> dict:
    # Symbol (0, 1, 2 or 3) that each histogram in hist_data belongs to
    data_values = np.asarray(data_values)
    sargs = {
        "hd": np.sum(hist_data, axis=2),
        # One histogram per symbol, (nx, ny, 4)
        "hd_symbol": np.stack([np.sum(hist_data[:, :, data_values == v], axis=2) for v in range(4)], axis=2),
        "bathtub": bathtub,
        "ymin": ymin,
        "ymax": ymax,
        "dx": dx,
        "dy": dy,
        "thr": threshold,
    }
    sargs["sidx"] = round(hist_data.shape[0] / 2)  # sampling index (x)
    f1 = (threshold_lower - ymin) / (ymax - ymin)
    f2 = (threshold - ymin) / (ymax - ymin)
    f3 = (threshold_upper - ymin) / (ymax - ymin)
    sargs["tidx1"] = round(f1 * hist_data.shape[1])  # lower threshold index (y)
    sargs["tidx2"] = round(f2 * hist_data.shape[1])  # middle threshold index (y)
    sargs["tidx3"] = round(f3 * hist_data.shape[1])  # upper threshold index (y)
    sargs["y"] = np.arange(hist_data.shape[1]) * sargs["dy"] + sargs["ymin"]
    sargs["x"] = np.arange(hist_data.shape[0]) * sargs["dx"]

    """
    Perform standard histogram measurements for a PAM4 signal
    """
    msmts.update(compute_stats_from_pam4_bathtub(sargs))

    msmts["threshold"] = threshold
    msmts["threshold_lower"] = threshold_lower
    msmts["threshold_upper"] = threshold_upper
    
    msmts["d_lev"] = compute_d_lev(hist_data, sargs)
    counts["d_lev"] = pattern_counts

    # Calculate Qt on the fly.  Sanity check:
    #     4.8e-4 SER => 3.414 Qt (used in 802.3-2022, for 100G/lane standards)
    #     4.56e-4 SER => 3.428 Qt (used in 802.3dj FR4-500, 1.6T-DR8)
    #     9.6e-3 SER => 2.489 Qt (used in 802.3dj 1.6T-DR8-2, FR4, LR4 with inner FEC)
    Qt = to_q_scale(tdecq_SER, rho_t=0.75)

    for suffix in ("outer", "outer4"):
        compute_tdecq_outer(sargs, msmts, suffix, tdecq_s_noise, tdecq_ceq, tdecq_SER, Qt, tdecq_oma_outer)
    tdecq_R_xp = compute_tdecq_r(sargs, msmts, msmts["oma_xp"], tdecq_s_noise, tdecq_ceq, tdecq_SER)
    msmts["tdecq_xp"] = 10*np.log10((msmts["oma_xp"]/6) * (1 / (Qt * tdecq_R_xp)))

    compute_overshoot_outer(sargs, msmts)
    msmts["rlm"] = compute_rlm(sargs)

    limits = [0, sargs["tidx1"], sargs["tidx2"], sargs["tidx3"], hist_data.shape[1]]
    for symbol, name in enumerate(("zero_level_mse", "one_level_mse", "two_level_mse", "three_level_mse")):
        if symbols_known:
            compute_symbol_level_mse(sargs, msmts, 0, hist_data.shape[1], name, symbol)
        else:
            compute_symbol_level_mse(sargs, msmts, limits[symbol], limits[symbol + 1], name)

# Hit ratio of the largest and the smallest power of the eye, Pmax and Pmin,
# that the overshoot, the undershoot and the power excursion are measured
# from: 1e-4 in IEEE P802.3dj (180.9.9, 180.9.10).  140.7.7 of IEEE Std
# 802.3-2022 uses 1e-2.
OVERSHOOT_HIT_RATIO = 1e-4


def extreme_levels(d: dict, hit_ratio: float) -> tuple:
    """
    Returns (Pmax, Pmin), as defined in 140.7.7 of IEEE Std 802.3-2022:

        Pmax is the smallest power level that results in the number of samples
        above that level not exceeding the product of hit ratio and total
        number of observed samples, with all samples acquired in a single unit
        interval eye diagram.

    and Pmin is the same from below.  The samples are the whole histogram of
    the eye, at every time in the UI and from every waveform added to it.  The
    weight in each row of the histogram is taken to be spread evenly over the
    row.  A flat part of a waveform is drawn on the two rows nearest to it, so
    the two levels are good to about a row: a fraction of a row for a signal
    with noise, and up to 1.5 rows outwards if a level without any noise on it
    sets them.

    The eye is drawn with straight lines between the samples of a waveform, and
    it is those lines that are counted, not the samples themselves.  The two
    agree for a signal that changes little from one sample to the next.  Noise
    that is independent from sample to sample counts for less on the lines.

    A level is NaN if it is in the top (or bottom) row of the histogram, which
    also holds everything that was beyond the histogram's range.
    """
    weight = np.sum(d["hd"], axis=0)  # of each row
    total = np.sum(weight)
    if not total > 0:
        return np.nan, np.nan
    target = hit_ratio * total
    dy = d["dy"]

    def level(weight):
        # Weight above the bottom of each row, and above the top of the last one
        above = np.append(np.cumsum(weight[::-1])[::-1], 0.0)
        # The highest row with more than the target above its bottom
        row = np.flatnonzero(above[:-1] > target)[-1]
        if row == len(weight) - 1:
            return np.nan
        # Rows from the top of this row to the level
        return row + 0.5 - (target - above[row + 1]) / weight[row]

    row_max, row_min = level(weight), len(weight) - 1 - level(weight[::-1])
    for name, row in (("Pmax", row_max), ("Pmin", row_min)):
        if np.isnan(row):
            warnings.warn(
                f"extreme_levels: {name} is beyond the vertical range of the eye's histogram, so the "
                "overshoot, undershoot and power excursion are not all defined.  Increase 'scale_y' to "
                "widen the range."
            )
    return d["ymin"] + row_max * dy, d["ymin"] + row_min * dy


@timer
def compute_overshoot_outer(d: dict, msmts: dict) -> None:
    """
    Transmitter overshoot, undershoot and power excursion of a PAM-4 signal,
    as defined in 180.9.9 and 180.9.10 of IEEE P802.3dj, which refer to 140.7.7
    and 140.7.8 of IEEE Std 802.3-2022:

        Overshoot = (Pmax - P3) / OMAouter * 100
        Undershoot = (P0 - Pmin) / OMAouter * 100
        Transmitter power excursion = max(Pmax - Paverage, Paverage - Pmin)

    Pmax and Pmin are the largest and the smallest power of the eye at a hit
    ratio of 1e-4 (see `extreme_levels`), P0, P3 and OMAouter are the outer
    levels, and Paverage is the average of the waveform.  The overshoot and
    the undershoot are percentages; the power excursion is a difference of two
    powers, in the units of the eye (the standard gives its limit in dBm).
    """
    p_max, p_min = extreme_levels(d, OVERSHOOT_HIT_RATIO)
    msmts["overshoot_outer"] = 100 * (p_max - msmts["three_level_outer"]) / msmts["oma_outer"]
    msmts["undershoot_outer"] = 100 * (msmts["zero_level_outer"] - p_min) / msmts["oma_outer"]
    msmts["power_excursion"] = np.maximum(p_max - msmts["average"], msmts["average"] - p_min)


@timer
def compute_rlm(d: dict) -> float:
    """
    Level separation mismatch ratio of a PAM-4 signal, R_LM in 120D.3.1.2 of
    IEEE Std 802.3-2022:

        Vmid = (V0 + V3) / 2
        ES1 = (V1 - Vmid) / (V0 - Vmid)
        ES2 = (V2 - Vmid) / (V3 - Vmid)
        RLM = min(3 ES1, 3 ES2, 2 - 3 ES1, 2 - 3 ES2)

    It is 1 for equally spaced levels.  V0 to V3 are the mean levels of the
    four symbols at the sampling instant, over every waveform added to the eye
    and whatever the symbols around them.

    NaN if there are no samples of one of the symbols, or if V0 = V3.
    """
    samples = d["hd_symbol"][d["sidx"]]  # (ny, 4)
    totals = np.sum(samples, axis=0)
    if np.any(totals <= 0):
        return np.nan
    V0, V1, V2, V3 = d["y"] @ samples / totals
    if V0 == V3:
        return np.nan
    Vmid = (V0 + V3) / 2
    ES1 = (V1 - Vmid) / (V0 - Vmid)
    ES2 = (V2 - Vmid) / (V3 - Vmid)
    return min(3 * ES1, 3 * ES2, 2 - 3 * ES1, 2 - 3 * ES2)


@timer
def compute_d_lev(hist_data: np.ndarray, d: dict) -> float:
    d_lev = []
    for zi in range(hist_data.shape[2]):
        h = hist_data[d["sidx"], :, zi]
        total = np.sum(h)
        # NaN for patterns without any samples at the sampling time
        d_lev.append(np.dot(h, d["y"]) / total if total > 0 else np.nan)
    return d_lev

@timer
def compute_symbol_level_mse(
    d: dict, 
    msmts: dict, 
    t_lower: int,
    t_upper: int,
    level_name: str,
    symbol: Optional[int] = None,
):
    """
    Mean squared distance of the samples of a level from their mean, at the
    sampling instant.  The level is what lies between two thresholds, given as
    rows of the histogram, or only the samples of `symbol` there.
    """
    hd = d["hd"] if symbol is None else d["hd_symbol"][:, :, symbol]
    h = hd[d["sidx"], t_lower : t_upper]
    y = d["y"][t_lower : t_upper]
    total = np.sum(h)
    if total > 0:
        level_mean = np.dot(h, y) / total
        level_mse = np.sum(h * ((y - level_mean)) ** 2) / total
    else:
        # No samples of this level at the sampling time
        level_mse = np.nan
    msmts.update({level_name: level_mse})

@timer
def compute_inner_eye_height(d: dict) -> float:
    try:
        upper_vslice = d["hd"][d["sidx"], d["tidx"] :]
        uidx = np.nonzero(upper_vslice)[0][0]
        upper = uidx * d["dy"]
        lower_vslice = d["hd"][d["sidx"], : d["tidx"]]
        lidx = np.nonzero(lower_vslice[::-1])[0][0]
        lower = lidx * d["dy"]
        return upper + lower
    except:
        return np.nan


@timer
def compute_inner_eye_width(d: dict) -> float:
    """
    Time between the waveforms nearest to the sampling point, on either side of
    it, along the threshold.  Time is periodic, so the search carries on past
    the end of the histogram: the crossing can lie exactly on its first column.
    """
    # Columns in order of increasing time, starting at the sampling point
    hslice = np.roll(d["hd"][:, d["tidx"]], -d["sidx"])
    hits = np.nonzero(hslice)[0]
    if len(hits) == 0:
        return np.nan
    upper = hits[0] * d["dx"]
    # Going back in time from the column before the sampling point
    lower = (len(hslice) - 1 - hits[-1]) * d["dx"]
    return upper + lower


@timer
def compute_stats_from_nrz_bathtub(d: dict) -> dict:
    v = {}
    v["vertical_ber"] = d["bathtub"][d["sidx"], d["tidx"]]
    v["vertical_ber_optimized"] = np.min(d["bathtub"][d["sidx"], :])

    target_bers = [0.025, 1e-3, 1e-6, 1e-9, 1e-12, 1e-15]
    for ber in target_bers:
        mask = d["bathtub"][d["sidx"], :] < ber
        diff = np.diff(mask)  # len(diff) = len(mask) - 1

        if True in diff:
            icenter = np.argmin(d["bathtub"][d["sidx"], :])
            upper_height_idx = icenter
            lower_height_idx = icenter - 1
            if True in diff[icenter:]:
                upper_height_idx += np.where(diff[icenter:] == True)[0][-1]
            if True in diff[:icenter]:
                lower_height_idx -= np.where(np.flip(diff[:icenter]) == True)[0][-1]

            v[f"upper_eye_height_{ber}"] = (0.5 + (upper_height_idx - d["tidx"])) * d["dy"]
            v[f"lower_eye_height_{ber}"] = (0.5 + (d["tidx"] - lower_height_idx)) * d["dy"]
        else:
            v[f"upper_eye_height_{ber}"] = 0
            v[f"lower_eye_height_{ber}"] = 0

        v[f"eye_height_{ber}"] = v[f"lower_eye_height_{ber}"] + v[f"upper_eye_height_{ber}"]

        mask = d["bathtub"][:, d["tidx"]] < ber
        diff = np.diff(mask)  # len(diff) = len(mask) - 1
        if True in diff[d["sidx"] :]:
            upper_width_idx = np.where(diff[d["sidx"] :] == True)[0][0]
            v[f"upper_eye_width_{ber}"] = (0.5 + upper_width_idx) * d["dx"]
        else:
            v[f"upper_eye_width_{ber}"] = 0
        if True in diff[: d["sidx"]]:
            lower_width_idx = np.where(np.flip(diff[: d["sidx"]]) == True)[0][0]
            v[f"lower_eye_width_{ber}"] = (0.5 + lower_width_idx) * d["dx"]
        else:
            v[f"lower_eye_width_{ber}"] = 0

        v[f"lower_eye_width_{ber}"] = 0 if v[f"lower_eye_width_{ber}"] < 0 else v[f"lower_eye_width_{ber}"]
        v[f"upper_eye_width_{ber}"] = 0 if v[f"upper_eye_width_{ber}"] < 0 else v[f"upper_eye_width_{ber}"]
        v[f"eye_width_{ber}"] = v[f"lower_eye_width_{ber}"] + v[f"upper_eye_width_{ber}"]
    return v

@timer
def compute_stats_from_pam4_bathtub(d: dict) -> dict:
    v = {}
    v["vertical_ser"] = sum([d["bathtub"][d["sidx"], d[tidx], i] for i, tidx in enumerate(["tidx1", "tidx2", "tidx3"])])
    return v

def Q(x):
    return 0.5 * erfc(x / np.sqrt(2))

@lru_cache
def Qinv_BER(BER):
    sol = root(lambda x: np.log10(Q(x)) - np.log10(BER), 0)
    return float(sol.x[0])

def solve_noise_sigma(
    get_error_ratio,
    target: float,
    sigma_lo: float,
    sigma_hi: float,
    points_per_decade: int = 8,
):
    """
    Find the noise sigma at which `get_error_ratio(sigma)` equals `target`, for
    an error ratio (BER or SER) that increases with sigma.

    The residual log10(error ratio) - log10(target) is scanned on a geometric
    grid from `sigma_lo` to `sigma_hi`, and the sign change at the largest sigma
    is refined with brentq.  (An unbracketed solver is not reliable here: the
    residual falls off a cliff at small sigma and saturates at large sigma.)

    Returns (sigma, status).  The status is "ok" when a root was found.  If not,
    sigma is NaN and the status is the reason.
    """
    log_target = np.log10(target)
    tiny = np.finfo(float).tiny

    def residual(sigma):
        # The error ratio underflows to exactly zero at small sigma
        return np.log10(max(get_error_ratio(sigma), tiny)) - log_target

    if not (0 < sigma_lo < sigma_hi):
        return np.nan, "there is no valid range of sigma to search"
    n = int(np.ceil(points_per_decade * np.log10(sigma_hi / sigma_lo))) + 1
    grid = np.geomspace(sigma_lo, sigma_hi, max(n, 2))
    res = np.array([residual(sigma) for sigma in grid])

    if not np.all(np.isfinite(res)):
        return np.nan, "the error ratio is not finite"
    crossings = np.nonzero((res[:-1] < 0) & (res[1:] >= 0))[0]
    if len(crossings) == 0:
        if res[0] >= 0:
            return np.nan, "closed eye, the error ratio exceeds the target for any amount of added noise"
        return np.nan, "the error ratio never reaches the target"
    i = crossings[-1]
    if res[i + 1] == 0:
        return grid[i + 1], "ok"
    return brentq(residual, grid[i], grid[i + 1], xtol=1e-12, rtol=1e-10), "ok"


def columns_in_window(ui: np.ndarray, center: float, width: float) -> np.ndarray:
    """
    Returns a mask of the histogram columns whose time (in UI) lies within
    `width` of `center`.  A histogram too coarse to have a column inside the
    window uses the single column nearest to its center.
    """
    mask = (ui < (center + width / 2)) & (ui > (center - width / 2))
    if not np.any(mask):
        mask[np.argmin(np.abs(ui - center))] = True
    return mask


@timer
def compute_tdec_r(
    d: dict, 
    msmts: dict, 
    S: float,
    M1: float,  # M1 is the mode partition noise: Eq (95-4)
    M2: float,  # M2 is the modal noise: Eq (95-5)
    TARGET_BER: float,
) -> float:
    """
    Compute the noise that could be added by a receiver, as detailed in Equation (95-3)
    of IEEE Std 802.3-2015 Standards for Ethernet

    Returns NaN (with a warning) if no such noise exists, e.g. for a closed eye.
    """

    # First find the 0 and 1 UI crossing points, determined by the average of the eye
    # diagram crossing times.  This function is only executed if the sampling_offset_mode
    # is set to "half_ui".
    ui = d["x"] / (max(d["x"]) + d["dx"])
    W = 0.04
    Pavg = msmts["average"]

    hist_halves = (d["hd"][:, d["tidx"] :], d["hd"][:, : d["tidx"]])
    y_upper, y_lower = (d["y"][d["tidx"] :], d["y"][: d["tidx"]])
    halves = ("upper", "lower")
    hist = {}
    sigmas = []

    # Grab the 4x vertical histograms, between 0.4 and 0.6 UI (with width of 0.04 UI),
    # and vertically above & below Pavg.
    for side, hp in zip(("left", "right"), (0.4, 0.6)):
        for half, hist_half in zip(halves, hist_halves):
            mask = columns_in_window(ui, hp, W)
            hist[side+"_"+half] = np.sum(hist_half[mask, :], axis=0)

        # Compute the values of sigma such that we satisfy Eq. (95-2) and the 
        # BER is equal to TARGET_BER
        def get_ber(sigma):
            t1 = np.dot(hist[side+"_upper"], Q((y_upper - Pavg) / sigma)) / np.sum(hist[side+"_upper"])
            t2 = np.dot(hist[side+"_lower"], Q((Pavg - y_lower) / sigma)) / np.sum(hist[side+"_lower"])
            return 0.5 * (t1 + t2)

        # Search from one histogram bin up to the full histogram span
        sigma, status = solve_noise_sigma(
            get_ber, TARGET_BER, sigma_lo=d["dy"], sigma_hi=d["y"][-1] - d["y"][0]
        )
        if status != "ok":
            warnings.warn(f"compute_tdec_r ({side} side): {status}.  TDEC is not defined for this eye.")
            return np.nan
        sigmas.append(sigma)

    N = min(sigmas) 
    return (1 - M1) * np.sqrt(N**2 + S**2 - M2**2)


# Each TDECQ threshold may be moved from its nominal value by up to this
# fraction of the OMA (180.9.6.4 of IEEE P802.3dj), tried in this many steps
TDECQ_THRESHOLD_TRIM = 0.02
TDECQ_NUM_TRIMS = 17


@timer
def compute_tdecq_outer(
    d: dict,
    msmts: dict,
    suffix: str,
    S: float,
    Ceq: float,
    TARGET_SER: float,
    Qt: float,
    oma_before_equalizer: float = np.nan,
) -> None:
    """
    TDECQ from the outer OMA (`suffix` "outer", or "outer4" for the estimate
    from runs of 4), Equation (180-14) of IEEE P802.3dj, stored as
    tdecq_<suffix>, together with where it was measured:

    - tdecq_<suffix>_shift_ui: how far the pair of sampling windows was shifted
      from the sampling point, in UI.  Positive is later.
    - tdecq_<suffix>_trim_lower, _middle, _upper: how far each threshold was
      moved from its nominal value, as a percentage of the OMA that set the
      thresholds.  Positive is up.

    All of them are NaN if TDECQ is not defined.

    The thresholds are set from the OMA of the eye itself (OMA_TDECQ).
    `oma_before_equalizer` is OMAouter in Equation (180-14), if the eye is of
    an equalized waveform; if it is NaN, that is the OMA of the eye as well.
    """
    oma = msmts[f"oma_{suffix}"]
    sigma_G, shift_ui, trims = compute_tdecq_noise(d, msmts, oma, Ceq, TARGET_SER)
    R = np.sqrt(sigma_G**2 + S**2)
    oma_outer = oma if np.isnan(oma_before_equalizer) else oma_before_equalizer
    msmts[f"tdecq_{suffix}"] = 10*np.log10((oma_outer/6) * (1 / (Qt * R)))
    if not np.isfinite(msmts[f"tdecq_{suffix}"]):
        shift_ui, trims = np.nan, np.full(3, np.nan)
    msmts[f"tdecq_{suffix}_shift_ui"] = shift_ui
    for name, trim in zip(("lower", "middle", "upper"), trims):
        msmts[f"tdecq_{suffix}_trim_{name}"] = 100 * trim / oma


@timer
def compute_tdecq_r(
    d: dict,
    msmts: dict,
    oma: float,
    S: float,
    Ceq: float,
    TARGET_SER: float,
    sweep_phase: bool = True,
    trim_thresholds: bool = True,
) -> float:
    """
    Compute the noise that could be added by a receiver: R in Equation (180-13)
    of IEEE P802.3dj (Equation (121-11) of IEEE Std 802.3bs-2017).

    See `compute_tdecq_noise` for how the added noise is found.  Returns NaN
    (with a warning) if no such noise exists, e.g. for a closed eye.
    """
    N, _, _ = compute_tdecq_noise(d, msmts, oma, Ceq, TARGET_SER, sweep_phase, trim_thresholds)
    return np.sqrt(N**2 + S**2)


def compute_tdecq_noise(
    d: dict,
    msmts: dict,
    oma: float,
    Ceq: float,
    TARGET_SER: float,
    sweep_phase: bool = True,
    trim_thresholds: bool = True,
) -> tuple:
    """
    The largest noise sigma_G that a receiver could add to the signal with the
    symbol error ratio still at TARGET_SER, as in 180.9.6.4 of IEEE P802.3dj.

    The samples are taken from two windows, each 0.04 UI wide and 0.1 UI apart.
    The symbol error ratio of a window is the average, over its samples, of the
    probability in Equation (180-8) that noise of standard deviation
    Ceq * sigma_G takes the sample across a threshold next to its symbol, and
    the larger of the two windows' error ratios has to meet the target.
    `d["hd_symbol"]` holds the samples as one histogram per symbol, of shape
    (nx, ny, 4).

    The pair of windows starts 0.05 UI either side of the sampling point, at
    0.5 UI, and is shifted in time to where the most noise can be added (which
    gives the smallest TDECQ).  Every position that keeps both windows inside
    the unit interval is tried, in steps of one histogram column.  With
    `sweep_phase` False the pair stays where it starts.

    The thresholds are nominally the average and the average -/+ OMA/3.  Each
    of the three is moved by up to 2% of the OMA, to where the larger of the
    two windows' error ratios is smallest.  With `trim_thresholds` False they
    stay at their nominal values.

    Returns sigma_G, the shift of the pair of windows from the sampling point
    (in UI), and how far the three thresholds were moved (in the units of y).
    All are NaN (with a warning, unless the OMA is unknown) if no such noise
    exists, e.g. for a closed eye.
    """
    undefined = (np.nan, np.nan, np.full(3, np.nan))
    if not np.isfinite(oma):
        # The OMA could not be measured, so the sub-eye thresholds are unknown
        return undefined

    ui = d["x"] / (max(d["x"]) + d["dx"])
    nx = len(ui)
    W = 0.04
    nominal = msmts["average"] + oma * np.array([-1, 0, 1]) / 3  # Pth1, Pth2, Pth3
    no_trim = np.zeros(1)
    trims = oma * np.linspace(-TDECQ_THRESHOLD_TRIM, TDECQ_THRESHOLD_TRIM, TDECQ_NUM_TRIMS)

    y = d["y"]
    dy = abs(y[1] - y[0])

    # Columns of the two windows, and every shift (in columns) of the pair
    left = np.flatnonzero(columns_in_window(ui, 0.45, W))
    right = np.flatnonzero(columns_in_window(ui, 0.55, W))
    if sweep_phase:
        shifts = np.arange(-left[0], nx - right[-1])
    else:
        shifts = np.array([0])

    # Only the occupied bins contribute.  One histogram per symbol, (nx, bins).
    occupied = np.any(d["hd_symbol"] > 0, axis=(0, 2))
    yo = y[occupied]
    samples = [np.ascontiguousarray(d["hd_symbol"][:, occupied, symbol]) for symbol in range(4)]
    per_column = np.sum(d["hd_symbol"], axis=(1, 2))
    has_samples = np.array([
        per_column[left + shift].sum() > 0 and per_column[right + shift].sum() > 0 for shift in shifts
    ])
    if not np.any(has_samples):
        warnings.warn("compute_tdecq_r: there are no samples in the sampling windows.  TDECQ is not defined for this eye.")
        return undefined
    shifts = shifts[has_samples]
    left_columns = left[None, :] + shifts[:, None]  # (shifts, columns of the window)
    right_columns = right[None, :] + shifts[:, None]
    num_left = per_column[left_columns].sum(axis=1)
    num_right = per_column[right_columns].sum(axis=1)

    def error_ratio_at(which, trims):
        """
        Returns a function of sigma_G that gives the larger of the two windows'
        symbol error ratios, for the pair of windows at each of the shifts
        `which`, with each threshold at the trim that makes it smallest.  It
        also gives those trims, (shifts, 3).
        """
        columns = np.unique(np.concatenate((left_columns[which].ravel(), right_columns[which].ravel())))
        row_of = np.zeros(nx, dtype=int)
        row_of[columns] = np.arange(len(columns))
        in_left, in_right = row_of[left_columns[which]], row_of[right_columns[which]]
        used = samples if len(columns) == nx else [symbol[columns] for symbol in samples]
        n_left, n_right = num_left[which, None], num_right[which, None]
        n_trims = len(trims)

        def get_ser(sigma_G):
            # Equation (180-8), with (1/2) erfc(x / sqrt(2)) = Q(x).  The error
            # ratio is a sum of one term per threshold: the samples of the
            # symbol below it that the noise takes above it, and those of the
            # symbol above it that the noise takes below it.
            s = Ceq * sigma_G
            ser_left = np.empty((3, len(which), n_trims))
            ser_right = np.empty((3, len(which), n_trims))
            for i in range(3):
                threshold = nominal[i] + trims
                p_above = Q((threshold[None, :] - yo[:, None]) / s)  # (bins, trims)
                p_below = Q((yo[:, None] - threshold[None, :]) / s)
                errors = used[i] @ p_above + used[i + 1] @ p_below  # (columns, trims)
                ser_left[i] = errors[in_left].sum(axis=1) / n_left
                ser_right[i] = errors[in_right].sum(axis=1) / n_right

            # Every combination of the three trims, a few shifts at a time
            ser = np.empty(len(which))
            best_trims = np.empty((len(which), 3))
            for a in range(0, len(which), 64):
                b = slice(a, a + 64)
                larger = np.maximum(
                    ser_left[0, b, :, None, None] + ser_left[1, b, None, :, None] + ser_left[2, b, None, None, :],
                    ser_right[0, b, :, None, None] + ser_right[1, b, None, :, None] + ser_right[2, b, None, None, :],
                ).reshape(-1, n_trims**3)
                best = np.argmin(larger, axis=1)
                ser[b] = larger[np.arange(len(best)), best]
                best_trims[b] = trims[np.array(np.unravel_index(best, (n_trims,) * 3)).T]
            return ser, best_trims

        return get_ser

    # The error ratio at the best shift meets the target at the largest noise
    # that any shift allows.  Search from one histogram bin up to the full
    # histogram span: the samples are only known to within a bin, so noise
    # smaller than that is not resolved.
    sigma_lo, sigma_hi = dy / Ceq, (y[-1] - y[0]) / Ceq
    which = np.arange(len(shifts))
    get_ser = error_ratio_at(which, no_trim)
    sigma, status = solve_noise_sigma(lambda sigma_G: np.min(get_ser(sigma_G)[0]), TARGET_SER, sigma_lo, sigma_hi)

    if trim_thresholds:
        # Moving the thresholds can only lower the error ratio, so more noise
        # can be added.  Only the shifts that meet the target at the noise
        # found so far can allow more than that.
        search_from = sigma if status == "ok" else sigma_lo
        meets_target = error_ratio_at(which, trims)(search_from)[0] <= TARGET_SER
        if np.any(meets_target):
            which = which[meets_target]
            get_ser = error_ratio_at(which, trims)
            trimmed_sigma, trimmed_status = solve_noise_sigma(
                lambda sigma_G: np.min(get_ser(sigma_G)[0]), TARGET_SER, search_from, sigma_hi
            )
            if trimmed_status == "ok":
                sigma, status = trimmed_sigma, trimmed_status

    if status != "ok":
        warnings.warn(f"compute_tdecq_r: {status}.  TDECQ is not defined for this eye.")
        return undefined
    ser, best_trims = get_ser(sigma)
    best = middle_of_smallest(ser)
    return sigma, shifts[which[best]] / nx, best_trims[best]


def middle_of_smallest(values: np.ndarray, rtol: float = 1e-9) -> int:
    """Index of the smallest value.  If several are within `rtol` of it, the middle one."""
    smallest = np.flatnonzero(values <= np.min(values) * (1 + rtol))
    return int(smallest[len(smallest) // 2])
