# Version number's single point of truth here so that it can be selectively imported
# into module without implicit code execution
__version__ = "1.9"

"""
CHANGELOG

v1.7 [04/28/2024]:
    - Bump to v1.7 and release into the wild!
v1.8 [05/22/2024]:
    - Include PAM-4 waveform and histogram analysis, plus TDECQ.
v1.9 [12/10/2026]:
    Changes that can alter results or stop a script that used to run:
    - TDEC/TDECQ: the receiver-noise solve is bracketed, so it no longer
      converges to a wrong root.  Values can change (TDECQ was up to 2.7 dB
      too low on some eyes).
    - NRZ eye height and eye width were always zero; they are now measured.
    - Degenerate (closed or empty) eyes return NaN instead of raising or
      emitting RuntimeWarnings.
    - PAM-4: the lower threshold is now updated from the waveform.
    - Undershoot counts are taken from the falling edges (were the rising ones).
    - The last symbol of each waveform that has a full pattern window is now
      found by the pattern filter and drawn.
    - Pattern counts accumulate over all waveforms added (was the last only).
    - Bathtub tail fit no longer depends on floating-point rounding.
    - add_vertical_noise / add_jitter_distribution are deterministic and
      centered on zero offset; added noise no longer wraps around vertically.
    - Samples outside the histogram's vertical range saturate on its top or
      bottom row, with a warning, instead of wrapping to the opposite side.
    - IdealEye raises a ValueError when the symbol period is not a whole
      number of time steps and the sampling point would drift by > 0.01 UI.
    - scale_eye also scales the thresholds and the waveform measurements, and
      rejects a gain <= 0.
    Other fixes:
    - HDF5 save/load round-trips an eye (thresholds, filter bits, measurements).
    - CustomEye works with the default filter bits and with waveforms of
      different lengths.
    - TDEC/TDECQ no longer crash on eyes with a coarse time grid (small nx).
    - Empty-histogram-slice crashes in the bathtub and TDECQ.
    - PAM-4 extinction_ratio_xp guard checks the three level.
    - Eye and bathtub plots work on matplotlib >= 3.9.
    Packaging:
    - Builds on NumPy 2 and Python 3.12+ (NumPy 1.26 still supported).
    - Metadata moved to pyproject.toml; installs with "uv sync" or
      "pip install .".  requirements.txt removed; pytest, black, pre-commit
      and tqdm are development-only dependencies.
"""