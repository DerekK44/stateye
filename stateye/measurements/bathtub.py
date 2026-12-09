import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfinv, erf
from typing import Union

"""
Functions for generating 2D bathtub plots from eye diagrams.
Uses a dual-dirac model for histograms filtered by data-pattern
(so DDJ should be factored out if the pattern length is long
enough).

Ayar Labs
Derek M. Kita
"""


def to_q_scale(ber: Union[np.ndarray, float], rho_t: float):
    return np.sqrt(2) * erfinv(1 - ber / rho_t)


def to_ber_scale(q: Union[np.ndarray, float], rho_t: float):
    return rho_t * (1 - erf(q / np.sqrt(2)))


def generate_vertical_bathtub_nrz(
    hist: np.ndarray,
    bathtub: np.ndarray,
    raw_bathtub: np.ndarray,
    pattern_indices: np.ndarray,
    pattern_counts: np.ndarray,
    data_values: np.ndarray,
    sensitivity: float,
    y_scale: np.ndarray,
) -> np.ndarray:
    bathtub[:] = 0.0  # re-initialize to zero
    raw_bathtub[:] = 0.0  # re-initialize to zero
    roll_idx = int(round((sensitivity / 2) / (y_scale[1] - y_scale[0])))
    for i, idx in enumerate(pattern_indices):
        hist2d = hist[:, :, idx]
        bit_value = data_values[idx]
        transition_density = pattern_counts[i] / np.sum(pattern_counts)
        for sidx in range(hist.shape[0]):
            if bit_value == 0:  # 0-level
                bathtub[sidx, :, 0] += np.flip(
                    q_scale_fit(
                        input_scale=np.flip(y_scale),
                        hist1d=np.flip(hist2d[sidx, :]),
                        rho_t=transition_density,
                        mean_shift=sensitivity / 2,
                    )
                )
                cdf = np.cumsum(np.flip(hist2d[sidx, :]))
                if cdf[-1] > 0:  # an all-zero slice contributes nothing
                    cdf *= transition_density / cdf[-1]
                raw_bathtub[sidx, :, 0] += np.roll(np.flip(cdf), roll_idx)
            elif bit_value == 1:  # 1-level
                bathtub[sidx, :, 0] += q_scale_fit(
                    input_scale=y_scale,
                    hist1d=hist2d[sidx, :],
                    rho_t=transition_density,
                    mean_shift=-sensitivity / 2,
                )
                cdf = np.cumsum(hist2d[sidx, :])
                if cdf[-1] > 0:  # an all-zero slice contributes nothing
                    cdf *= transition_density / cdf[-1]
                raw_bathtub[sidx, :, 0] += np.roll(cdf, -roll_idx)
            else:
                raise NotImplementedError("ERROR: `bit_value` must be either 0 or 1.")
            

def generate_vertical_bathtub_pam4(
    hist: np.ndarray,
    bathtub: np.ndarray,
    raw_bathtub: np.ndarray,
    pattern_indices: np.ndarray,
    pattern_counts: np.ndarray,
    data_values: np.ndarray,
    y_scale: np.ndarray,
) -> np.ndarray:
    bathtub[:] = 0.0  # re-initialize to zero
    raw_bathtub[:] = 0.0  # re-initialize to zero
    for eye_idx in range(bathtub.shape[2]):
        for i, idx in enumerate(pattern_indices):
            hist2d = hist[:, :, idx]
            bit_value = data_values[idx]
            transition_density = pattern_counts[i] / np.sum(pattern_counts)
            for sidx in range(hist.shape[0]):
                # Determine whether to integrate upwards or downwards, depending on
                # which eye we are considering and the bit
                if bit_value == 0:
                    integrate_down = True  # regardless of which eye
                elif bit_value == 1:
                    if eye_idx == 0:
                        integrate_down = False
                    else:
                        integrate_down = True
                elif bit_value == 2:
                    if eye_idx == 2:
                        integrate_down = True
                    else:
                        integrate_down = False
                elif bit_value == 3:
                    integrate_down = False
                else:
                    raise NotImplementedError("ERROR: `bit_value` must be either 0, 1, 2, or 3.")

                if integrate_down:
                    bathtub[sidx, :, eye_idx] += np.flip(
                        q_scale_fit(
                            input_scale=np.flip(y_scale),
                            hist1d=np.flip(hist2d[sidx, :]),
                            rho_t=transition_density,
                            mean_shift=0,
                        )
                    )
                    cdf = np.cumsum(np.flip(hist2d[sidx, :]))
                    if cdf[-1] > 0:  # an all-zero slice contributes nothing
                        cdf *= transition_density / cdf[-1]
                    raw_bathtub[sidx, :, eye_idx] += np.flip(cdf)
                else:  # integrate upwards
                    bathtub[sidx, :, eye_idx] += q_scale_fit(
                        input_scale=y_scale,
                        hist1d=hist2d[sidx, :],
                        rho_t=transition_density,
                        mean_shift=0,
                    )
                    cdf = np.cumsum(hist2d[sidx, :])
                    if cdf[-1] > 0:  # an all-zero slice contributes nothing
                        cdf *= transition_density / cdf[-1]
                    raw_bathtub[sidx, :, eye_idx] += cdf


def q_scale_fit(
    input_scale: np.ndarray,
    hist1d: np.ndarray,
    rho_t: float,
    mean_shift: float,
) -> dict:
    if not np.any(hist1d):
        # No in-range samples for this (phase, pattern), so there is nothing to
        # fit.  Contributes no bit errors.
        return np.zeros(len(input_scale))

    mask = np.nonzero(hist1d)
    scale = input_scale[mask]
    cdf = np.cumsum(hist1d[mask])
    cdf *= rho_t / cdf[-1]
    # The last point is the whole distribution: it has no finite q-value and is
    # left out of the fit below.  Rounding in the line above can leave it one
    # bit short of rho_t, which would turn it into a q ~ -8 outlier instead.
    cdf[-1] = rho_t

    qv = to_q_scale(cdf, rho_t=0.5 * rho_t)

    mask = np.isfinite(qv)
    qv = qv[mask]
    cdf = cdf[mask]
    scale = scale[mask]

    if len(qv) <= 1:
        # No q-scale values could be found (all the data sits in a single bin),
        # just make a sharp cutoff.
        ber = np.ones(len(input_scale)) * rho_t
        idx = np.where(hist1d != 0)[0][0]
        ber[:idx] = 0
        return ber
    else:
        # Fit, scale = qv*sigma + mean
        sigma, mean = np.polyfit(qv, scale, deg=1)

        dx = abs(input_scale[1] - input_scale[0])
        gaussian = np.exp(
            -((input_scale - (mean + mean_shift)) ** 2) / (2 * sigma**2)
        )
        gaussian /= abs(sigma) * np.sqrt(2 * np.pi)
        ber = rho_t * np.cumsum(gaussian) * dx
        return ber
