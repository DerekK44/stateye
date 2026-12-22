import numpy as np
from abc import abstractmethod
import h5py
import warnings
from .xiaolin_wu import quick_draw
from .measurements.waveform_analysis import nrz_waveform_analysis, pam4_waveform_analysis
from .measurements.histogram_analysis import nrz_histogram_analysis, pam4_histogram_analysis
from .measurements.bathtub import generate_vertical_bathtub_nrz, generate_vertical_bathtub_pam4, to_q_scale
import matplotlib.pyplot as plt
import matplotlib
from typing import Optional, List, Callable, Dict
from scipy.interpolate import interp1d
from scipy.ndimage import convolve1d
from .measurement_names import MEASUREMENTS
from .metadata_names import METADATA
from .units import ureg
import copy
from functools import reduce

"""
Ayar Labs
Derek M. Kita
"""

DEFAULT_TIME_UNITS = "psec"
DEFAULT_VOLTAGE_UNITS = "mV"
DEFAULT_POWER_UNITS = "mW"
DEFAULT_CURRENT_UNITS = "mA"
ALLOWED_SAMPLING_OFFSET_MODES = ["adaptive", "custom", "half_ui"]


class Eye:
    """
    Eye class containing information about a waveform, stored in a Nx2D arrays
    (histograms), where N is the number of unique data patterns the waveform
    is filtered on.  For example, if the filter width is 3 and the format is NRZ,
    there will be 2^3=8 (2^N) eye histograms generated.

    Args:
        - ``datarate_gbps`` (`float`): Baudrate of the signal (gigabaud).
        - ``dt_sec`` (`float`): Time step between subsequent samples.
        - ``scale_y`` (`float`): Scaling coefficient for the size of the
            histogram y-direction, relative to the maximum range seen from the
            first data added.  For example, a value of 1 scales the histogram
            range such that it spans only from ymin to ymax for that first
            waveform added.
        - ``nx`` (`int`): Number of time points per UI in the eye diagram.
        - ``ny`` (`int`): Number of amplitude points in the eye diagram.
        - ``format`` (`str`): Symbol format.  Either 'NRZ' or 'PAM4'.
        - ``hdf5_path`` (`str`): Name of the hdf5 file that data is dumped to.
        - ``sampling_offset_mode`` (`str`):
        - ``dump_to_hdf5`` (`bool`): Flag to create an hdf5 file for dumping
            eye data.  As an alternative, you can make direct calls to Eye.save_copy(filepath)
        - ``num_bits_to_filter_on_before`` (`int`): Number of bits before data
            to filter on.  *CAUTION* use the smallest number of bits possible,
            as this will rapidly require large amounts of computer memory.
        - ``num_bits_to_filter_on_after`` (`int`): Number of bits after data
            to filter on.  *CAUTION* use the smallest number of bits possible,
            as this will rapidly require large amounts of computer memory.

    """

    def __init__(
        self,
        datarate_gbps: float,
        dt_sec: float,
        scale_y: float,
        nx: int,
        ny: int,
        format: str,
        hdf5_path: str,
        sampling_offset_mode: str,
        dump_to_hdf5: bool,
        num_bits_to_filter_on_before: int,
        num_bits_to_filter_on_after: int,
    ) -> None:
        assert scale_y > 1
        self.initialized = False
        self.nx = nx
        self.ny = ny
        self.scale_y = scale_y
        if format not in ["NRZ", "PAM4"]:
            raise Exception(f"format is an invalid value ({format})")
        self.format = format
        self.x_units = DEFAULT_TIME_UNITS

        _period = 1.0 / ureg.Quantity(datarate_gbps, "Gbps")
        self.period = _period.m_as(self.x_units)

        _dt = ureg.Quantity(dt_sec, "sec")
        self.dt = _dt.m_as(self.x_units)

        self.samples_per_symbol = int(round(self.period / self.dt))

        # Allocate memory for the eye histogram
        if not isinstance(num_bits_to_filter_on_after, int):
            raise ValueError(f"num_bits_to_filter_on_after must be an int.  Got: {num_bits_to_filter_on_after}")
        if not isinstance(num_bits_to_filter_on_before, int):
            raise ValueError(f"num_bits_to_filter_on_before must be an int.  Got: {num_bits_to_filter_on_before}")
        self.filter_bits_before = num_bits_to_filter_on_before
        self.filter_bits_after = num_bits_to_filter_on_after
        self.filter_width = num_bits_to_filter_on_before + num_bits_to_filter_on_after + 1

        if format == "NRZ":
            self.num_thresholds = 1
            self.nz = 2**self.filter_width
            levels = [[0], [1]]
        elif format == "PAM4":
            self.num_thresholds = 3
            self.nz = 4**self.filter_width
            levels = [[0], [1], [2], [3]]

        self.hist_data = np.zeros(
            shape=(self.nx, self.ny, self.nz),
            dtype=np.double,
        )
        self.bathtub = np.zeros(shape=(self.nx, self.ny, self.num_thresholds), dtype=np.double)
        self.raw_bathtub = np.zeros(shape=(self.nx, self.ny, self.num_thresholds), dtype=np.double)

        # Generate the corresponding filter patterns
        def permute_two_lists(l1, l2):
            return [_l1 + _l2 for _l1 in l1 for _l2 in l2]

        self.data_patterns = reduce(permute_two_lists, [levels for _ in range(self.filter_width)])
        # Map the histogram index (3rd dim) to the logical bit value
        self.data_values = [dp[self.filter_bits_before] for dp in self.data_patterns]

        # Initialize x-axis properties
        self.dx = self.period / nx
        self.x_axis = np.arange(0, self.period, self.dx)

        self.hdf5_path = hdf5_path
        self.dump_to_hdf5 = dump_to_hdf5

        self.num_bits = 0
        # Whether the symbols sent were given for every waveform added so far
        self.symbols_known = False
        self.__msmts = {k: np.nan for k, v in MEASUREMENTS.items() if v[0] is not list}
        self.__msmt_counts = {k: 0 for k, _ in MEASUREMENTS.items()}
        self.__compute_histogram_analysis = False

        self.slicer_sensitivity = 0

        self.d_lev_fbefore = [dp[: self.filter_bits_before] for dp in self.data_patterns]
        self.d_lev_values = [dp[self.filter_bits_before] for dp in self.data_patterns]
        self.d_lev_fafter = [dp[self.filter_bits_before + 1 :] for dp in self.data_patterns]

        self.pattern_indices = np.array([])
        self.pattern_counts = np.array([])

        if sampling_offset_mode not in ALLOWED_SAMPLING_OFFSET_MODES:
            raise Exception(f"Warning! sampling_offset_mode ({sampling_offset_mode}) not in allowed values: {ALLOWED_SAMPLING_OFFSET_MODES}")
        self.sampling_offset_mode = sampling_offset_mode

        self.tdec_s_noise = 0.0
        self.tdec_m1 = 0.0
        self.tdec_m2 = 0.0
        self.tdec_ber = 1e-12

        self.tdecq_s_noise = 0.0
        self.tdecq_ceq = 1.0
        # Outer OMA before the equalizer, for the TDECQ of an equalized waveform.  NaN if not set.
        self.tdecq_oma_outer = np.nan
        self.tdecq_ser = 4.56e-4  # Symbol error rate.  1.6TBASE DR8 value from 802.3dj D2.1 is the default here.

    @abstractmethod
    def add_data(self):
        pass

    def init_check(add_data_func: Callable) -> Callable:
        # Check eye histogram has been initialized
        def function_wrapper(self, wvf, wvf_units, *args, **kwargs):
            if not self.initialized:
                self.__initialize_eye(wvf, wvf_units)
            add_data_func(self, wvf, wvf_units, *args, **kwargs)

        return function_wrapper

    def convert_to_default_units(self, wvf: np.ndarray, wvf_units: str) -> np.ndarray:
        wvf = ureg.Quantity(wvf, wvf_units)
        return wvf.m_as(self.y_units)

    def __initialize_eye(self, wvf: np.ndarray, wvf_units: str) -> None:
        _wvf = ureg.Quantity(wvf, wvf_units)
        if _wvf.is_compatible_with("V"):
            _wvf = _wvf.m_as(DEFAULT_VOLTAGE_UNITS)
            self.y_units = DEFAULT_VOLTAGE_UNITS
        elif _wvf.is_compatible_with("A"):
            _wvf = _wvf.m_as(DEFAULT_CURRENT_UNITS)
            self.y_units = DEFAULT_CURRENT_UNITS
        elif _wvf.is_compatible_with("W"):
            _wvf = _wvf.m_as(DEFAULT_POWER_UNITS)
            self.y_units = DEFAULT_POWER_UNITS
        else:
            raise Exception(f"'wvf_units' not supported: {wvf_units}")

        _range = np.max(_wvf) - np.min(_wvf)
        if _range == 0:
            _range = 1e-6
        self.ymax = np.max(_wvf) + _range * (0.5 * (self.scale_y - 1))
        self.ymin = np.min(_wvf) - _range * (0.5 * (self.scale_y - 1))

        self.dy = (self.ymax - self.ymin) / self.ny
        if self.dy != 0:
            self.y_axis = np.arange(self.ymin, self.ymax, self.dy)
        else:
            self.y_axis = np.arange(self.ymin - 1e-6, self.ymax + 1e-6, 1e-7)

        # PAM-4 eye thresholds (first guess, assumes equal probabilities of all data levels)
        self.threshold_initialized = False
        V0, V1, V2, V3 = np.percentile(_wvf, [12.5, 37.5, 62.5, 87.5])  # will be updated again later from the first waveform
        self.threshold_lower = 0.5 * (V0 + V1)
        self.threshold = 0.5 * (V1 + V2)
        self.threshold_upper = 0.5 * (V2 + V3)

        self.ymax_plot = self.threshold
        self.ymin_plot = self.threshold

        # Create file to dump eye to
        if self.dump_to_hdf5:
            self.__create_hdf5_dataset()

        self.initialized = True

    def __to_x_grid(self, x: np.ndarray) -> np.ndarray:
        return x * (self.nx / self.period)

    def __to_y_grid(self, y: np.ndarray) -> np.ndarray:
        return (y - self.ymin) * (self.ny / (self.ymax - self.ymin))

    def process_data(
        self,
        wvf: np.ndarray,
        time: np.ndarray,
        sampling_times: np.ndarray,
        symbols: Optional[np.ndarray] = None,
    ) -> None:
        """
        Measures the waveform and adds it to the histograms.  `symbols` are the
        symbols that were sent, one per sampling time.  If they are not known,
        they are decided by comparing the waveform to the thresholds.
        """
        # recompute histogram metrics, since data is getting added
        self.__compute_histogram_analysis = True

        self.symbols_known = (symbols is not None) and (self.symbols_known or self.num_bits == 0)

        # keep track of the bits processed
        n_cur_bits = len(sampling_times)
        self.num_bits += n_cur_bits

        """
        Measurements on waveform
        """
        # Convert to index units, time_idx = [0,1,2,3,...]
        # These do *NOT* have to be integers
        sampling_indices = (sampling_times - time[0]) / self.dt

        if self.format == "NRZ":
            msmts, msmt_counts = nrz_waveform_analysis(
                time,
                wvf,
                sampling_indices,
                self.threshold,
                self.period,
                symbols,
            )
            if not self.threshold_initialized:
                # If multiple waveforms are added, use only the thresholds determined from the first one
                if not np.isnan(msmts["threshold"]):
                    self.threshold = msmts["threshold"]
                self.threshold_initialized = True
        else:  # PAM-4
            msmts, msmt_counts = pam4_waveform_analysis(
                time,
                wvf,
                sampling_indices,
                self.threshold_lower,
                self.threshold,
                self.threshold_upper,
                self.period,
                symbols,
            )
            if not self.threshold_initialized:
                # If multiple waveforms are added, use only the thresholds determined from the first one
                if not np.isnan(msmts["threshold"]):
                    self.threshold = msmts["threshold"]
                if not np.isnan(msmts["threshold_lower"]):
                    self.threshold_lower = msmts["threshold_lower"]
                if not np.isnan(msmts["threshold_upper"]):
                    self.threshold_upper = msmts["threshold_upper"]
                self.threshold_initialized = True

        # Update average waveform measurement values
        for k, m in msmts.items():
            if not isinstance(m, list):
                if msmt_counts[k] == 0:
                    continue
                prev_counts = self.__msmt_counts.get(k, 0)
                prev_value = self.__msmts.get(k, 0)
                if np.isnan(prev_value):
                    prev_value, prev_counts = 0, 0
                nv = prev_value * prev_counts + m * msmt_counts[k]
                if msmt_counts[k] != 0:
                    nv /= prev_counts + msmt_counts[k]
                self.__msmts.update({k: nv})
                self.__msmt_counts.update({k: prev_counts + msmt_counts[k]})
            else:
                # update average of d_lev measurements (which is a list)
                if k not in self.__msmts:  # initialize empty lists
                    self.__msmts[k] = [np.nan] * len(self.d_lev_values)
                    self.__msmt_counts[k] = [0] * len(self.d_lev_values)
                prev_counts = self.__msmt_counts[k]
                prev_value = self.__msmts[k]
                nv_list, newcount_list = [], []
                for i, subm in enumerate(m):
                    if msmt_counts[k][i] == 0:
                        continue
                    if np.isnan(prev_value[i]):
                        prev_value[i], prev_counts[i] = 0, 0
                    nv = prev_value[i] * prev_counts[i] + subm * msmt_counts[k][i]
                    if msmt_counts[k][i] != 0:
                        nv /= prev_counts[i] + msmt_counts[k][i]
                    nv_list.append(nv)
                    newcount_list.append(prev_counts[i] + msmt_counts[k][i])
                self.__msmts.update({k: nv_list})
                self.__msmt_counts.update({k: newcount_list})

        # Update largest/smallest observed y values (for plotting)
        self.ymin_plot = min(self.ymin_plot, np.min(wvf))
        self.ymax_plot = max(self.ymax_plot, np.max(wvf))

        """
        Update the histogram array with the provided waveform.
        """

        # The histogram's vertical range was fixed by the first waveform.
        # Samples outside of it are drawn on its top or bottom row.
        num_outside = np.count_nonzero((wvf < self.ymin) | (wvf > self.ymax))
        if num_outside > 0:
            warnings.warn(
                f"{num_outside} of {len(wvf)} samples lie outside the eye's vertical "
                f"range [{self.ymin:.4g}, {self.ymax:.4g}] {self.y_units}, which was set by "
                "the first waveform added.  They are drawn on the top or bottom row "
                "of the histogram.  Increase 'scale_y' to widen the range."
            )

        # Convert waveform to grid units
        wvf_grid = self.__to_y_grid(wvf)
        time_grid = self.__to_x_grid(time)
        sampling_times_grid = self.__to_x_grid(sampling_times)

        # In order for this to work, the sampling_times_grid must be strictly
        # monotonically increasing in time
        if not np.all(sampling_times_grid[1:] >= sampling_times_grid[:-1]):
            raise Exception(f"ERROR: Sampling times grid is not monotonically increasing!")

        # Mid points
        m = (sampling_times_grid[1:] + sampling_times_grid[:-1]) / 2

        # Fracture points (rounded), and put them in the array
        f = np.ones(len(sampling_times_grid), dtype=float) * len(time_grid)
        f[:-1] = np.round(m).astype(int)

        # Find the pattern indices for each sampling instant.
        sampling_values = np.interp(sampling_times, time, wvf)
        if symbols is not None:
            pass  # nothing to decide
        elif self.format == "NRZ":
            def determine_bit(sv: float) -> int:
                if sv > self.threshold:
                    return 1
                else:
                    return 0

        else:  # "PAM4"
            if self.threshold_upper <= self.threshold:
                raise ValueError(f"Warning! self.threshold_upper <= self.threshold: {self.threshold_upper} <= {self.threshold}")
            if self.threshold <= self.threshold_lower:
                raise ValueError(f"Warning! self.threshold <= self.threshold_lower: {self.threshold} <= {self.threshold_lower}")
            def determine_bit(sv: float) -> int:
                if sv > self.threshold_upper:
                    return 3
                elif (sv <= self.threshold_upper) and (sv > self.threshold):
                    return 2
                elif (sv <= self.threshold) and (sv > self.threshold_lower):
                    return 1
                else: # sv <= self.thresold_lower:
                    return 0
        if symbols is None:
            data_values = [determine_bit(sv) for sv in sampling_values]
        else:
            data_values = [int(symbol) for symbol in symbols]
        pattern_indices = -1 * np.ones(len(sampling_times), dtype=int)
        for i in range(len(pattern_indices) - self.filter_width + 1):
            data_idx = i + self.filter_bits_before
            pattern_indices[data_idx] = self.data_patterns.index(
                data_values[i : i + self.filter_width]
            )

        # Add this waveform's symbols to the running count of each pattern.  The
        # -1 values (samples not added to the histogram) are left out.
        _totals = np.zeros(self.nz, dtype=int)
        _totals[np.asarray(self.pattern_indices, dtype=int)] = self.pattern_counts
        _totals += np.bincount(pattern_indices[pattern_indices != -1], minlength=self.nz)
        self.pattern_indices = np.flatnonzero(_totals)
        self.pattern_counts = _totals[self.pattern_indices]

        assert self.hist_data.flags["C_CONTIGUOUS"]
        # Draw points on the histogram grid
        quick_draw(
            time_grid,
            wvf_grid,
            sampling_times_grid,
            f,
            pattern_indices,
            self.hist_data,
        )

    def __sampled_kernel(
        self,
        offsets: np.ndarray,
        distribution: np.ndarray,
        step: float,
        max_half_width: int,
    ) -> np.ndarray:
        """Returns the convolution kernel, on a grid of spacing `step`, for a
        distribution of offsets (noise or jitter).

        The offsets are relative to each sample of the eye, so the kernel is
        centered on zero offset whatever range `offsets` covers: element
        `i` holds the probability of an offset of `(i - len(kernel) // 2) * step`.
        """
        # Sample the distribution through its inverse CDF: one point per bit,
        # at evenly spaced quantiles, so that the kernel reaches as far into the
        # tails as that many bits would and is the same on every call.
        # The CDF at each offset counts half of that offset's own probability
        # (counting all of it would shift everything down by half a step of `offsets`).
        probability = np.asarray(distribution, dtype=float) / np.sum(distribution)
        cdf = np.cumsum(probability) - 0.5 * probability
        cdf_inv_func = interp1d(cdf, offsets, bounds_error=False, fill_value=(min(offsets), max(offsets)))
        pts = cdf_inv_func((np.arange(self.num_bits) + 0.5) / self.num_bits)

        # Offsets beyond the size of the grid leave the histogram anyway
        half_width = min(int(np.ceil(np.max(np.abs(pts)) / step)), max_half_width)
        bin_edges = (np.arange(-half_width, half_width + 2) - 0.5) * step
        kernel, _ = np.histogram(pts, bins=bin_edges)
        return kernel / len(pts)

    def add_vertical_noise(
        self,
        noise_distribution: np.ndarray,
        y_values: np.ndarray,
        y_values_unit: str,
    ) -> None:
        """Convolves a user-specified kernel with the eye diagram in the vertical
        direction.
        """
        yv = ureg.Quantity(y_values, y_values_unit).m_as(self.y_units)
        noise_kernel = self.__sampled_kernel(yv, noise_distribution, self.dy, self.ny)

        # Convolve the sampled vertical noise kernel with the eye histogram.
        # Unlike the time axis, the vertical axis is not periodic: whatever is
        # pushed past the top or bottom of the grid is lost, not wrapped around.
        self.hist_data = convolve1d(self.hist_data, noise_kernel, axis=1, mode="constant", cval=0.0)

        self.__compute_histogram_analysis = True

    def scale_eye(self, gain: float) -> None:
        """Multiply the vertical axis of the eye, and everything measured along it, by `gain`."""
        if not gain > 0:
            raise ValueError(f"gain must be positive.  Got: {gain}")
        self.y_axis *= gain
        self.ymin *= gain
        self.ymax *= gain
        self.dy *= gain
        self.ymin_plot *= gain
        self.ymax_plot *= gain
        self.threshold_lower *= gain
        self.threshold *= gain
        self.threshold_upper *= gain
        self.tdecq_oma_outer *= gain

        # Levels, OMA, etc. come from the waveforms and are not recomputed from the histogram
        for mname, (_, direction) in MEASUREMENTS.items():
            if direction == "y" and mname in self.__msmts:
                self.__msmts[mname] = (np.asarray(self.__msmts[mname]) * gain).tolist()

        self.__compute_histogram_analysis = True

    def add_jitter_distribution(
        self, jitter_times_psec: np.ndarray, jitter_distribution_values: np.ndarray
    ) -> None:
        jt = ureg.Quantity(jitter_times_psec, "psec").m_as(self.x_units)
        jitter_kernel = self.__sampled_kernel(jt, jitter_distribution_values, self.dx, self.nx)

        # Convolve the jitter kernel with the eye histogram
        self.hist_data = convolve1d(self.hist_data, jitter_kernel, axis=0, mode="wrap")

        self.__compute_histogram_analysis = True

    def set_slicer_sensitivity(
        self, sensitivity: float, sensitivity_units: str
    ) -> None:
        self.__compute_histogram_analysis = True
        ss = ureg.Quantity(sensitivity, sensitivity_units)
        self.slicer_sensitivity = ss.m_as(self.y_units)

    def add_flat_bounded_jitter(
        self, jitter_width: float, jitter_width_units: str
    ) -> None:
        jw = ureg.Quantity(jitter_width, jitter_width_units).m_as(self.x_units)
        jt = np.arange(-jw, jw, self.dx)
        jtu = ureg.Quantity(jt, self.x_units)
        j_d = np.zeros(len(jt))
        j_d[(jt >= -jw / 2) & (jt < jw / 2)] = 1
        self.add_jitter_distribution(
            jitter_times_psec=jtu.m_as("psec"),
            jitter_distribution_values=j_d,
        )

    def add_random_jitter(self, jitter_std: float, jitter_std_units: str) -> None:
        j_std = ureg.Quantity(jitter_std, jitter_std_units).m_as(self.x_units)
        jt = np.arange(-self.period / 4, self.period / 4, self.dx)
        jtu = ureg.Quantity(jt, self.x_units)
        j_d = np.exp(-(jt**2) / (2 * j_std**2)) / np.sqrt(2 * np.pi * j_std**2)
        self.add_jitter_distribution(
            jitter_times_psec=jtu.m_as("psec"),
            jitter_distribution_values=j_d,
        )

    def get_measurements(
        self,
        force_compute_histogram_statistics: bool = False,
    ) -> Dict[str, float]:
        if self.__compute_histogram_analysis or force_compute_histogram_statistics:
            if self.format == "NRZ":
                generate_vertical_bathtub_nrz(
                    hist=self.hist_data,
                    bathtub=self.bathtub,
                    raw_bathtub=self.raw_bathtub,
                    pattern_indices=self.pattern_indices,
                    pattern_counts=self.pattern_counts,
                    data_values=self.data_values,
                    sensitivity=self.slicer_sensitivity,
                    y_scale=self.y_axis,
                )
                nrz_histogram_analysis(
                    self.__msmts,
                    self.__msmt_counts,
                    self.hist_data,
                    self.bathtub,
                    self.ymin,
                    self.ymax,
                    self.dx,
                    self.dy,
                    self.threshold,
                    self.pattern_counts,
                    self.tdec_s_noise,
                    self.tdec_m1,
                    self.tdec_m2,
                    self.tdec_ber,
                )
            else:  # PAM-4
                generate_vertical_bathtub_pam4(
                    hist=self.hist_data,
                    bathtub=self.bathtub,
                    raw_bathtub=self.raw_bathtub,
                    pattern_indices=self.pattern_indices,
                    pattern_counts=self.pattern_counts,
                    data_values=self.data_values,
                    # sensitivity=self.slicer_sensitivity,
                    y_scale=self.y_axis,
                )
                pam4_histogram_analysis(
                    self.__msmts,
                    self.__msmt_counts,
                    self.hist_data,
                    self.bathtub,
                    self.ymin,
                    self.ymax,
                    self.dx,
                    self.dy,
                    self.threshold_lower,
                    self.threshold,
                    self.threshold_upper,
                    self.pattern_counts,
                    self.tdecq_s_noise,
                    self.tdecq_ceq,
                    self.tdecq_ser,
                    self.data_values,
                    self.symbols_known,
                    self.tdecq_oma_outer,
                )
            self.__compute_histogram_analysis = False
        return self.__msmts

    def get_measurement_counts(self) -> Dict[str, int]:
        return self.__msmt_counts

    def get_current_measurements(self) -> Dict[str, float]:
        return self.__msmts

    def get_current_measurement_units(self) -> Dict[str, Optional[str]]:
        units = self.get_measurement_units()
        return {k: units[k] for k in self.__msmts.keys()}

    @property
    def msmts(self):
        return self.get_measurements()

    def get_measurement_units(self) -> Dict[str, Optional[str]]:
        units = {}
        for mname, (_, dir) in MEASUREMENTS.items():
            if dir == "t":
                units.update({mname: str(self.x_units)})
            elif dir == "y":
                units.update({mname: str(self.y_units)})
            elif dir == "":  # dimensionless measurements
                units.update({mname: ""})
            elif dir is None:
                units.update({mname: None})
            else:
                raise Exception(f"Unrecognized direction: {dir} ({mname})")
        return units
    
    def set_tdec_s_noise(self, s: float) -> None:
        self.tdec_s_noise = float(s)
        self.__compute_histogram_analysis = True

    def set_tdec_m1(self, m1: float) -> None:
        self.tdec_m1 = float(m1)
        self.__compute_histogram_analysis = True

    def set_tdec_m2(self, m2: float) -> None:
        self.tdec_m2 = float(m2)
        self.__compute_histogram_analysis = True

    def set_tdec_ber(self, ber: float) -> None:
        self.tdec_ber = float(ber)
        self.__compute_histogram_analysis = True

    def set_tdecq_s_noise(self, s: float) -> None:
        self.tdecq_s_noise = float(s)
        self.__compute_histogram_analysis = True

    def set_tdecq_ceq(self, ceq: float) -> None:
        self.tdecq_ceq = float(ceq)
        self.__compute_histogram_analysis = True

    def set_tdecq_ser(self, ser: float) -> None:
        self.tdecq_ser = float(ser)
        self.__compute_histogram_analysis = True

    def set_tdecq_oma_outer(self, oma: Optional[float] = None) -> None:
        """
        Set the outer OMA of the waveform before the reference equalizer, in the
        eye's units of y (mV, mA or mW), for an eye of the equalized waveform.

        It is OMAouter in Equation (180-14) of IEEE P802.3dj, and only replaces
        the OMA there, in tdecq_outer and tdecq_outer4.  The thresholds and the
        noise that could be added still come from the OMA of the eye itself
        (OMA_TDECQ).  With None, the OMA of the eye itself is used throughout,
        which is right for a waveform that is not equalized.
        """
        if oma is not None and not (np.isfinite(oma) and oma > 0):
            raise ValueError(f"oma must be positive, or None to use the OMA of the eye.  Got: {oma}")
        self.tdecq_oma_outer = np.nan if oma is None else float(oma)
        self.__compute_histogram_analysis = True

    def optimize_sampling_time(self, ber: float = 1e-12, max_offset_ui: float = 0.3) -> None:
        """
        Optimize the sampling time to minimize the BER
        """
        assert self.format == "NRZ"
        heights = np.array([np.sum(column < ber) for column in self.bathtub[:,:,0]])
        beyond_max_offset = (np.abs(np.arange(0, 1, 1 / len(heights)) - 0.5) > max_offset_ui)
        heights[beyond_max_offset] = 0
        sidx = round(self.bathtub.shape[0] / 2)
        self.hist_data = np.roll(
            self.hist_data, round(sidx - np.argmax(heights)), axis=0
        )
        self.bathtub = np.roll(
            self.bathtub, round(sidx - np.argmax(heights)), axis=0
        )
        self.raw_bathtub = np.roll(
            self.raw_bathtub, round(sidx - np.argmax(heights)), axis=0
        )
        self.get_measurements(force_compute_histogram_statistics=True)

    def get_dlev(self, fb: List[int], v: float, fa: List[int]) -> float:
        """
        Get the d_lev value for a given pattern, relative to the threshold.
        """
        dl, counts = [], []
        m, c = self.get_measurements(), self.get_measurement_counts()
        for idx in range(len(self.d_lev_values)):
            fbmatch = fb == self.d_lev_fbefore[idx][len(self.d_lev_fbefore[idx])-len(fb):]
            vmatch = v == self.d_lev_values[idx]
            famatch = fa == self.d_lev_fafter[idx][:len(fa)]
            if fbmatch and vmatch and famatch:
                dl.append(m["d_lev"][idx] - m["threshold"])
                counts.append(c["d_lev"][idx])
        if len(dl) == 0:
            raise Exception(f"Could not find d_lev! fb={fb}, v={v}, fa={fa}.")
        return np.dot(dl, counts) / np.sum(counts)  # return the weighted avg

    def plot(
        self,
        show: bool = True,
        show_contours: bool = False,
        show_contour_label: bool = False,
        ber_thresholds: List[float] = [],
        bw: bool = False,
        pattern: Optional[List[int]] = None,
        vmax: Optional[float] = None,
        cmap: str = "jet",
    ) -> plt.Figure:
        """
        Eye plotting function
        """
        if not self.initialized:
            raise Exception(
                "Cannot plot an eye with no data.  Please add data first with the add_data() method."
            )

        # Run hist analysis (if it hasn't run already), to get the ber contours
        _ = self.get_measurements()

        hist = copy.deepcopy(self.hist_data)

        if pattern is None:
            hist = np.sum(hist, axis=2)
        else:
            if pattern not in self.data_patterns:
                raise ValueError(f"pattern {pattern} not in data patterns: {self.data_patterns}")
            hist = hist[:, :, self.data_patterns.index(pattern)]

        hist[hist < 1e-1] = 1e-2

        if not bw:
            _cmap = plt.get_cmap(cmap).with_extremes(under="k")
            if vmax is not None:
                norm = matplotlib.colors.Normalize(vmin=0.1, vmax=vmax)
            else:
                norm = matplotlib.colors.Normalize(vmin=0.1)
        else:
            _cmap = plt.get_cmap("Greys").with_extremes(under="w")
            norm = matplotlib.colors.LogNorm(vmax=1.0)

        fig = plt.figure(figsize=(10, 5))
        plt.grid(color="gray")
        plt.imshow(
            np.roll(
                np.concatenate(
                    (hist.T[::-1], hist.T[::-1]),
                    axis=1,
                ),
                shift=self.nx // 2,
            ),
            aspect="auto",
            cmap=_cmap,
            norm=norm,
            extent=[-self.period, self.period, self.ymin, self.ymax],
        )
        plt.colorbar()
        if show_contours:
            levels = sorted(ber_thresholds)
            for bidx in range(self.num_thresholds):
                cs = plt.contour(
                    np.roll(
                        np.concatenate(
                            (self.bathtub[:,:,bidx].T, self.bathtub[:,:,bidx].T),
                            axis=1,
                        ),
                        shift=self.nx // 2,
                    ),
                    levels,
                    colors="w",
                    origin="lower",
                    extent=[-self.period, self.period, self.ymin, self.ymax],
                )
            if show_contour_label:
                plt.clabel(cs, inline=1, fontsize=8, fmt={lv: str(lv) for lv in levels})
        _range = self.ymax_plot - self.ymin_plot
        plt.ylim([self.ymin_plot - 0.025 * _range, self.ymax_plot + 0.025 * _range])
        plt.xlabel(f"time [{str(self.x_units)}]")
        plt.ylabel(f"signal [{str(self.y_units)}]")
        plt.tight_layout()
        if show:
            plt.show()

        return fig

    def plot_bathtub(
        self,
        show: bool = True,
        raw_bathtub: bool = False,
        bathtub_index: int = 0,
    ) -> plt.Figure:
        """
        Bathtub plotting function
        """
        if not self.initialized:
            raise Exception(
                "Cannot plot an eye with no data.  Please add data first with the add_data() method."
            )
        b = self.raw_bathtub[:,:,bathtub_index] if raw_bathtub else self.bathtub[:,:,bathtub_index]

        # Run hist analysis (if it hasn't run already)
        _ = self.get_measurements()

        _cmap = plt.get_cmap("inferno").with_extremes(under="k")
        norm = matplotlib.colors.LogNorm(vmin=1e-15)

        fig = plt.figure(figsize=(10, 5))
        plt.grid(color="gray")
        plt.imshow(
            np.roll(
                np.concatenate(
                    (b.T[::-1], b.T[::-1]),
                    axis=1,
                ),
                shift=self.nx // 2,
            ),
            aspect="auto",
            cmap=_cmap,
            norm=norm,
            extent=[-self.period, self.period, self.ymin, self.ymax],
        )
        plt.colorbar()
        levels = [1e-15, 1e-12, 1e-9, 1e-6, 1e-3]
        cs = plt.contour(
            np.roll(
                np.concatenate(
                    (self.bathtub[:,:,bathtub_index].T, self.bathtub[:,:,bathtub_index].T),
                    axis=1,
                ),
                shift=self.nx // 2,
            ),
            levels,
            colors="k",
            origin="lower",
            extent=[-self.period, self.period, self.ymin, self.ymax],
        )
        plt.clabel(cs, inline=1, fontsize=8, fmt={lv: str(lv) for lv in levels})
        _range = self.ymax_plot - self.ymin_plot
        plt.ylim([self.ymin_plot - 0.025 * _range, self.ymax_plot + 0.025 * _range])
        plt.xlabel(f"time [{str(self.x_units)}]")
        plt.ylabel(f"signal [{str(self.y_units)}]")
        plt.tight_layout()
        if show:
            plt.show()

        return fig

    def plot_bathtub_cross_section(
        self,
        show: bool = True,
        direction: str = "horizontal",
        y_axis: str = "ber",
    ) -> plt.Figure:
        assert direction in ["horizontal", "vertical"]
        assert y_axis in ["q-scale", "ber"]
        if not self.initialized:
            raise Exception(
                "Cannot plot an eye with no data.  Please add data first with the add_data() method."
            )
        
        # Run hist analysis (if it hasn't run already)
        _ = self.get_measurements()

        if self.format == "NRZ":
            f = (self.threshold - self.ymin) / (self.ymax - self.ymin)
            tidx = [round(f * self.hist_data.shape[1])]  # threshold index (y)
        else:  # PAM4
            f1 = (self.threshold_lower - self.ymin) / (self.ymax - self.ymin)
            f2 = (self.threshold - self.ymin) / (self.ymax - self.ymin)
            f3 = (self.threshold_upper - self.ymin) / (self.ymax - self.ymin)
            tidx1 = round(f1 * self.hist_data.shape[1])  # threshold index (y)
            tidx2 = round(f2 * self.hist_data.shape[1])  # threshold index (y)
            tidx3 = round(f3 * self.hist_data.shape[1])  # threshold index (y)
            tidx = [tidx1, tidx2, tidx3]
        sidx = round(self.bathtub.shape[0] / 2)  # sampling time index (x)

        fig = plt.figure(figsize=(10, 5))
        plt.grid(color="gray")
        if y_axis == "ber":
            if direction == "horizontal":
                plt.title("Horizontal cross section")
                mv = np.min([np.min(self.raw_bathtub), np.min(self.raw_bathtub)])
                for eye_idx, _tidx in enumerate(tidx):
                    plt.semilogy(
                        self.x_axis,
                        self.raw_bathtub[:, _tidx, eye_idx],
                        'r.',
                        label="raw bathtub",
                    )
                    plt.semilogy(
                        self.x_axis,
                        self.bathtub[:, _tidx, eye_idx],
                        label="bathtub fit",
                    )
                plt.xlabel(f"time [{str(self.x_units)}]")
            else:
                plt.title("Vertical cross section")
                mv = np.min([np.min(self.raw_bathtub[sidx, :, :]), np.min(self.bathtub[sidx, :, :])])
                plt.semilogy(
                    self.y_axis,
                    self.raw_bathtub[sidx, :, :],
                    'r.',
                    label="raw bathtub",
                )
                plt.semilogy(
                    self.y_axis,
                    self.bathtub[sidx, :, :],
                    label="bathtub fit",
                )
                plt.xlabel(f"signal [{str(self.y_units)}]")
            plt.ylim([np.max([mv, 1e-15]), 1.0])
            plt.ylabel(f"bit error rate (BER)")
        else:  # q-scale
            if direction == "horizontal":
                plt.title("Horizontal cross section")
                for eye_idx, _tidx in enumerate(tidx):
                    lower_q = to_q_scale(self.bathtub[:sidx, _tidx, eye_idx], np.max(self.bathtub[:sidx, _tidx, eye_idx]))
                    upper_q = to_q_scale(self.bathtub[sidx:, _tidx, eye_idx], np.max(self.bathtub[sidx:, _tidx, eye_idx]))
                    lower_q_raw = to_q_scale(self.raw_bathtub[:sidx, _tidx, eye_idx], np.max(self.raw_bathtub[:sidx, _tidx, eye_idx]))
                    upper_q_raw = to_q_scale(self.raw_bathtub[sidx:, _tidx, eye_idx], np.max(self.raw_bathtub[sidx:, _tidx, eye_idx]))
                    mv = np.max([np.max(lower_q), np.max(upper_q), np.max(lower_q_raw), np.max(upper_q_raw)])
                    plt.plot(
                        self.x_axis,
                        np.append(lower_q_raw, upper_q_raw),
                        'r.',
                        label="raw bathtub",
                    )
                    plt.plot(
                        self.x_axis,
                        np.append(lower_q, upper_q),
                        label="bathtub fit",
                    )
                plt.xlabel(f"time [{str(self.x_units)}]")
            else:
                plt.title("Vertical cross section")
                for eye_idx, _tidx in enumerate(tidx):
                    lower_q = to_q_scale(self.bathtub[sidx, :_tidx, eye_idx], np.max(self.bathtub[sidx, :_tidx, eye_idx]))
                    upper_q = to_q_scale(self.bathtub[sidx, _tidx:, eye_idx], np.max(self.bathtub[sidx, _tidx:, eye_idx]))
                    lower_q_raw = to_q_scale(self.raw_bathtub[sidx, :_tidx, eye_idx], np.max(self.raw_bathtub[sidx, :_tidx, eye_idx]))
                    upper_q_raw = to_q_scale(self.raw_bathtub[sidx, _tidx:, eye_idx], np.max(self.raw_bathtub[sidx, _tidx:, eye_idx]))
                    mv = np.max([np.max(lower_q), np.max(upper_q), np.max(lower_q_raw), np.max(upper_q_raw)])
                    plt.plot(
                        self.y_axis,
                        np.append(lower_q_raw, upper_q_raw),
                        'r.',
                        label="raw bathtub",
                    )
                    plt.plot(
                        self.y_axis,
                        np.append(lower_q, upper_q),
                        label="bathtub fit",
                    )
                plt.xlabel(f"signal [{str(self.y_units)}]")
            plt.ylim([0, np.min([mv, 7.9])])
            plt.gca().invert_yaxis()
            plt.ylabel(f"Q-scale")
        plt.legend()
        plt.tight_layout()
        if show:
            plt.show()

        return fig


    def set_hdf5_path(self, path: str) -> None:
        if self.initialized:
            raise ValueError(
                f"Cannot update path to {path}, eye has already been initialized."
            )
        self.hdf5_path = path

    def __create_hdf5_dataset(self) -> None:
        """
        Create (or truncate) the hdf5 file that the eye is dumped to
        """
        with h5py.File(self.hdf5_path, "w"):
            pass

    def dump_hdf5_dataset(self) -> None:
        """
        Save contents of eye to disk, replacing whatever the file held before
        """
        with h5py.File(self.hdf5_path, "w") as f:
            f.create_dataset("eye", data=self.hist_data, compression="gzip")
            f.create_dataset("bathtub", data=self.bathtub, compression="gzip")
            f.create_dataset("raw_bathtub", data=self.raw_bathtub, compression="gzip")
            meta = f.create_group("metadata")
            for mv in METADATA:
                meta.create_dataset(mv, data=getattr(self, mv))
            msmts = f.create_group("measurements")
            for mname, value in self.__msmts.items():
                msmts.create_dataset(mname, data=value)
            msmt_counts = f.create_group("measurement_counts")
            for mname, value in self.__msmt_counts.items():
                msmt_counts.create_dataset(mname, data=value)

    def load_hdf5_dataset(self, filename: str = "none") -> None:
        if filename == "none":
            filename = self.hdf5_path
        with h5py.File(filename, "r") as f:
            self.hist_data = np.array(f["eye"][:])
            self.bathtub = np.array(f["bathtub"][:])
            self.raw_bathtub = np.array(f["raw_bathtub"][:])
            for mv in METADATA:
                if mv not in f["metadata"]:
                    warnings.warn(f"'{mv}' is not in the hdf5 file ({filename}), so it keeps its current value.")
                    continue
                value = f["metadata"][mv][()]
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                elif isinstance(getattr(self, mv, None), list):
                    value = value.tolist()
                setattr(self, mv, value)
            for mname, dset in f["measurements"].items():
                value = dset[()]
                if MEASUREMENTS.get(mname, (float,))[0] is list:
                    self.__msmts[mname] = value.tolist()
                else:
                    self.__msmts[mname] = float(value)
            for mname, dset in f["measurement_counts"].items():
                value = dset[()]
                self.__msmt_counts[mname] = value if np.ndim(value) > 0 else int(value)

        # Files written before the bathtub had one layer per threshold
        if self.bathtub.ndim == 2:
            self.bathtub = self.bathtub[:, :, np.newaxis]
            self.raw_bathtub = self.raw_bathtub[:, :, np.newaxis]

        # Everything that __init__ derives from the values just loaded
        self.nz = self.hist_data.shape[2]
        self.filter_width = self.filter_bits_before + self.filter_bits_after + 1
        self.data_patterns = [
            list(fb) + [v] + list(fa) for fb, v, fa in zip(self.d_lev_fbefore, self.d_lev_values, self.d_lev_fafter)
        ]
        self.x_axis = np.arange(0, self.period, self.dx)
        self.__compute_histogram_analysis = False
        self.initialized = True

    def save_copy(self, filepath: str) -> None:
        original_path = self.hdf5_path
        self.hdf5_path = filepath
        try:
            self.dump_hdf5_dataset()
        finally:
            self.hdf5_path = original_path  # reset
