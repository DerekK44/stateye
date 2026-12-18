import numpy as np
from .eye import Eye
from .ideal_cdr import lock_ideal_cdr
from typing import Optional


# Largest drift of the sampling point over one waveform, in unit intervals,
# that IdealEye accepts (see IdealEye.__check_samples_per_symbol).
MAX_SAMPLING_DRIFT_UI = 0.01


class IdealEye(Eye):
    def __init__(
        self,
        datarate_gbps: float,
        dt_sec: float,
        scale_y: float = 2,
        nx: int = 256,
        ny: int = 1024,
        format: str = "NRZ",
        hdf5_path: str = "eye.h5",
        sampling_offset_mode: str = "half_ui",
        dump_to_hdf5: bool = False,
        num_bits_to_filter_on_before: Optional[int] = None,
        num_bits_to_filter_on_after: Optional[int] = None,
    ):
        assert sampling_offset_mode in ["adaptive", "half_ui"]

        # Establish modulation-format dependent filter defaults
        if (num_bits_to_filter_on_before is None) and (format == "NRZ"):
            num_bits_to_filter_on_before = 3
        if (num_bits_to_filter_on_after is None) and (format == "NRZ"):
            num_bits_to_filter_on_after = 1
        if (num_bits_to_filter_on_before is None) and (format == "PAM4"):
            num_bits_to_filter_on_before = 1
        if (num_bits_to_filter_on_after is None) and (format == "PAM4"):
            num_bits_to_filter_on_after = 1

        Eye.__init__(
            self,
            datarate_gbps,
            dt_sec,
            scale_y,
            nx,
            ny,
            format,
            hdf5_path,
            sampling_offset_mode,
            dump_to_hdf5,
            num_bits_to_filter_on_before,
            num_bits_to_filter_on_after,
        )

    @Eye.init_check
    def add_data(
        self,
        wvf: np.ndarray,
        wvf_units: str,
        sampling_offset: float = None,
    ) -> None:
        wvf_array = self.convert_to_default_units(wvf, wvf_units)
        self.__check_samples_per_symbol(len(wvf_array))
        times = np.arange(len(wvf_array)) * self.dt
        thr = np.mean(wvf_array)
        edge_offset, _sampling_offset = lock_ideal_cdr(
            time=times,
            wvf=wvf_array,
            threshold=thr,
            one_threshold=thr,
            zero_threshold=thr,
            samples_per_symbol=self.samples_per_symbol,
            format=self.format,
        )
        if self.sampling_offset_mode == "half_ui":
            self.sampling_offset = self.samples_per_symbol / 2
        elif self.sampling_offset_mode == "adaptive":
            if sampling_offset is not None:
                self.sampling_offset = sampling_offset
            else:
                if not hasattr(self, "sampling_offset"):
                    self.sampling_offset = _sampling_offset

        first_sample = (edge_offset + self.sampling_offset) % self.samples_per_symbol
        sampling_instants = np.arange(
            first_sample, len(wvf_array), self.samples_per_symbol
        )

        self.process_data(
            wvf=wvf_array,
            time=times,
            sampling_times=sampling_instants * self.dt,
        )

    def __check_samples_per_symbol(self, num_samples: int) -> None:
        """
        The ideal CDR samples once every `samples_per_symbol` samples, which is
        a whole number.  If the symbol period is not a whole number of time
        steps, the sampling point drifts through the eye over the waveform.
        Raises a ValueError if it drifts by more than MAX_SAMPLING_DRIFT_UI.
        """
        exact = self.period / self.dt
        drift_ui = abs(exact - self.samples_per_symbol) / exact * (num_samples / exact)
        if drift_ui > MAX_SAMPLING_DRIFT_UI:
            raise ValueError(
                f"The symbol period is {exact:.6g} time steps (dt_sec), but IdealEye "
                f"needs a whole number and would use {self.samples_per_symbol}.  Over "
                f"this waveform of {num_samples} samples the sampling point would "
                f"drift by {drift_ui:.3g} UI.  Check 'datarate_gbps' and 'dt_sec', "
                "resample the waveform to a whole number of samples per symbol, or "
                "use CustomEye with explicit sampling times."
            )
