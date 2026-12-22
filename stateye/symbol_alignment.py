"""
Finds which symbol of a known, repeating pattern each sample of a waveform
belongs to.
"""
import numpy as np
from typing import NamedTuple, Optional

# The samples must have at least this correlation with the symbols, over the
# whole waveform and in each of NUM_PARTS parts of it.  Even with half of the
# decisions wrong from inter-symbol interference it is about 0.75.
MIN_CORRELATION = 0.5
NUM_PARTS = 8
MIN_SYMBOLS_PER_PART = 50
# How much larger it must be than at any other alignment
MIN_MARGIN = 0.1
# With few symbols an unrelated pattern can have a large correlation by chance.
# The best alignment must be exp(9) (about 10,000) times as likely as the next
# one, times the number of alignments tried, for samples that are the symbols
# plus gaussian noise.
MIN_LOG_LIKELIHOOD_RATIO = 9
MIN_SYMBOLS = 30


class Alignment(NamedTuple):
    symbols: Optional[np.ndarray]  # The symbol of each sample, or None if no alignment is clearly the best
    problem: str  # Why there is none, or ""


def check_symbols(symbols: np.ndarray, num_levels: int) -> np.ndarray:
    """Returns the symbols as an array of integers.  Raises a ValueError if they are not 0 to num_levels - 1."""
    symbols = np.asarray(symbols)
    if symbols.ndim != 1 or len(symbols) == 0:
        raise ValueError(f"'symbols' must be a one-dimensional sequence of symbols.  Got the shape {symbols.shape}.")
    if not np.all(np.isin(symbols, np.arange(num_levels))):
        raise ValueError(f"'symbols' must be integers from 0 to {num_levels - 1}.")
    return symbols.astype(int)


def shortest_period(symbols: np.ndarray) -> np.ndarray:
    """The shortest sequence that gives `symbols` when it is repeated a whole number of times."""
    n = len(symbols)
    for period in range(1, n // 2 + 1):
        if n % period == 0 and np.array_equal(symbols[period:], symbols[:-period]):
            return symbols[:period]
    return symbols


def correlations(samples: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """
    Correlation coefficient of the samples with the pattern, for every symbol of
    the pattern that the first sample could belong to.  The pattern is repeated
    for as long as there are samples, and only the part of it that they cover
    counts if they are fewer than one period.
    """
    period, n = len(pattern), len(samples)
    s = samples - np.mean(samples)
    p = pattern - np.mean(pattern)
    # Fold the samples onto one period.  The sums over the samples of s * p, p
    # and p**2 are then circular cross-correlations.
    position = np.arange(n) % period
    folded = np.conj(np.fft.rfft(np.bincount(position, weights=s, minlength=period)))
    covered = np.conj(np.fft.rfft(np.bincount(position, minlength=period).astype(float)))
    sum_sp = np.fft.irfft(folded * np.fft.rfft(p), period)
    sum_p = np.fft.irfft(covered * np.fft.rfft(p), period)
    sum_pp = np.fft.irfft(covered * np.fft.rfft(p**2), period)
    power = np.dot(s, s) * (sum_pp - sum_p**2 / n)
    result = np.zeros(period)
    usable = power > 1e-9 * np.dot(s, s) * n * np.var(pattern)
    result[usable] = sum_sp[usable] / np.sqrt(power[usable])
    return result


def align_symbols(samples: np.ndarray, symbols: np.ndarray) -> Alignment:
    """
    Finds which symbol each of the samples belongs to.

    Args:
        - samples: The waveform at one sampling instant per symbol.
        - symbols: One period of the pattern that was sent.  The samples may
            start at any symbol of it, and need not be a whole number of periods.

    With inter-symbol interference a sample depends on several symbols.  It
    belongs to the one it depends on the most, which is the one that gives the
    largest correlation.

    An alignment is only returned if it is clearly the best one:

    - the correlation is large, in every part of the waveform (it is lost part
      of the way through if the pattern has a symbol too many or too few),
    - it is larger than at every other alignment, by a margin,
    - the samples do not fit the inverted pattern better, and
    - the mean sample rises with the symbol (it does not if the symbols have
      the wrong Gray coding).
    """
    samples = np.asarray(samples, dtype=float)
    pattern = shortest_period(np.asarray(symbols))
    n, period = len(samples), len(pattern)
    if n < MIN_SYMBOLS:
        return Alignment(None, f"the waveform has only {n} symbols, and at least {MIN_SYMBOLS} are needed")
    if np.ptp(samples) == 0 or period < 2:
        return Alignment(None, "the waveform or the pattern has only one level")

    r = correlations(samples, pattern)
    best = int(np.argmax(r))
    aligned = pattern[(np.arange(n) + best) % period]
    if -np.min(r) > max(r[best] + 1e-6, MIN_CORRELATION):
        return Alignment(None, f"the waveform fits the inverted pattern better (correlation {-np.min(r):.2f}) than the pattern ({r[best]:.2f})")
    if r[best] < MIN_CORRELATION:
        return Alignment(None, f"the largest correlation of the waveform with the pattern is only {r[best]:.2f}")

    next_best = max(np.max(np.delete(r, best)), 0)
    # What the symbols leave unexplained, as a fraction of the samples' variance
    unexplained, next_unexplained = max(1 - r[best] ** 2, 1e-12), max(1 - next_best**2, 1e-12)
    log_likelihood_ratio = n / 2 * np.log(next_unexplained / unexplained)
    if (r[best] - next_best < MIN_MARGIN) or (log_likelihood_ratio < np.log(period) + MIN_LOG_LIKELIHOOD_RATIO):
        return Alignment(None, f"the correlation of the waveform with the pattern is {r[best]:.2f} at the best alignment and {next_best:.2f} at another one")

    for part in np.array_split(np.arange(n), max(1, min(NUM_PARTS, n // MIN_SYMBOLS_PER_PART))):
        s, p = samples[part] - np.mean(samples[part]), aligned[part] - np.mean(aligned[part])
        scale = np.sqrt(np.dot(s, s) * np.dot(p, p))
        if scale > 0 and np.dot(s, p) < MIN_CORRELATION * scale:
            return Alignment(None, f"the waveform does not follow the pattern from symbol {part[0]} to {part[-1]} (correlation {np.dot(s, p) / scale:.2f})")

    levels = np.array([np.mean(samples[aligned == v]) for v in np.unique(aligned)])
    if np.any(np.diff(levels) <= 0):
        return Alignment(None, "the level of the waveform does not rise with the symbol (check the Gray coding)")
    return Alignment(aligned, "")
