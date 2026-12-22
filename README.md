![alt text](docs/source/imgs/stateye_logo.png)

![Simulated 224 Gb/s PAM-4 eye diagram, drawn and measured with stateye](docs/source/imgs/224gbps_pam4_eye.png)

Project for analyzing time-series data from link models or measurements.  Generates eye diagrams, extracts statistics, and contains useful plotting utilities.

## Example usage

```python
    from stateye import IdealEye

    eye = IdealEye(
        datarate_gbps=32,
        dt_sec=31.25e-12 / samples_per_symbol,
    )
```

Adding data and plotting is simple.  As the data is added, a "waveform analysis" is automatically executed, which computes values like the rise/fall times, OMA, and 8180 OMA (if a long enough pattern is found).  This data is then drawn on a 2D histogram.

```python
    import numpy as np
    wvf = np.random.rand(100000)
    eye.add_data(wvf, wvf_units="mV")

    eye.plot()
```

Once all of the data has been added (multiple calls to `add_data()` can be made!) the histogram itself can be analyzed in order to extract statistics from the eye diagram.  This analysis is more computationally expensive and so is only computed when `get_measurements()` is called (after all the data has been added).

```python
    msmts = eye.get_measurements()
    msmt_units = eye.get_measurement_units()
```

There are two sampling modes, "half_ui" and "adaptive".  Half-UI mode is the default (if not specified), and simply offsets the sampler by 1/2 the unit interval from the edge position.  In adaptive mode the timing delay between the edge and sampling point is optimized to maximize the inner eye height (for PAM-4, the height of the smallest of the three eyes).  The mode is specified as a keyword argument in the `IdealEye` constructor as follows:

```python
    eye = IdealEye(
        datarate_gbps=32,
        dt_sec=31.25e-12 / samples_per_symbol,
        sampling_offset_mode="half_ui",
    )
```

## Custom Eyes

A second type of eye called a `CustomEye` behaves identically to `IdealEye`, except that the sampling instants must be provided by the user.  This is useful when trying to generate eye diagrams from data that is not sampled on an evenly spaced time grid (e.g. when connecting to a CDR block).

```python
    from stateye import CustomEye

    eye = CustomEye(
        datarate_gbps=32,
        dt_sec=31.25e-12 / samples_per_symbol,
    )

    sampling_times = np.arange(nbits) * period
    eye.add_data(wvf, wvf_units="mV", sampling_times, "sec")
```

## Installation

Tested on Python 3.11 to 3.13, with NumPy 1.26 and NumPy 2.

`stateye` contains Cython extensions that are compiled when it is installed, so
a C++ compiler is needed (on a Mac, the Xcode command line tools:
`xcode-select --install`).  Cython and NumPy are fetched automatically for the
build.

### With uv (recommended)

Clone the repo, then from the project folder:

```bash
uv sync
```

This creates a virtual environment in `.venv`, builds the extensions and
installs `stateye` with its dependencies, at the versions pinned in `uv.lock`.
Run anything inside that environment with `uv run`:

```bash
uv run python my_script.py
```

To use `stateye` from another uv project, add it by path (or by git URL):

```bash
uv add /path/to/stateye
```

### With pip

Clone the repo, then from the project folder:

```bash
pip install .
```

### Local development

`uv sync` also installs the development tools (pytest, black, pre-commit) and
installs `stateye` in editable mode.  Run the unit tests with:

```bash
uv run pytest tests/
```

After editing a `.pyx` file, the next `uv run` rebuilds the extensions.

Without uv, install in editable mode and rebuild by hand after editing a `.pyx`
file:

```bash
pip install -e . --group dev
python setup.py build_ext --inplace
python -m pytest tests/
```

## Background (a look under the hood)

At a high-level stateye simply takes a waveform from a user, draws an eye diagram, and returns a list of metrics extracted from the waveform and eye histograms.  However, there are some important details to remember when using `stateye`.  Internally the eye diagram is represented by a 3-dimensional array of size `nx x ny x d`, where `nx` and `ny` are the 2D eye diagram dimensions.  The third dimension `d` corresponds to each unique data pattern.  

For eye data processing, there are generally three steps:
1. Extract statistics from the waveform
    - This includes data pattern filtering, edge time calculations, jitter, computing OMA, etc.
2. Draw the waveform on the eye diagram
3. Extract statistics from the eye diagram or bathtub arrays
    - BER, eye height/width, TDEC, etc.

### Data levels (dLevs)

By default, `stateye` filters on 3 symbols before + 1 symbol after the sampling instant for NRZ signals, and 1 symbol before + 1 symbol after for PAM-4.  This means the pattern is 5-symbols wide for NRZ and 3-symbols wide for PAM-4 and so `d = 2^5 = 32` for NRZ and `d = 4^3 = 64` for PAM-4.  For signals with more or less pre- or post-cursor ISI, this filter can be expanded or reduced, but increasing it comes at the cost of larger memory and slower data processing.  To do this, simply provide some additional arguments to the eye class:

```python
    eye = IdealEye(
        datarate_gbps=datarate_gbps,
        dt_sec=dt_sec,
        num_bits_to_filter_on_after=0,  # Must be an int >= 0
        num_bits_to_filter_on_before=0  # Must be an int >= 0
    )
```
In the above example, there is effectively no data pattern filtering, so `d=1`.

Why do we care about filtering on the data pattern?  If we want to compute the BER from the eye and the random noise is known to be Gaussian, but there is ISI from say a band-limited channel, we cannot just fit a single Gaussian to the whole 1-level or 0-level at the sampling instant.  However, by looking at each data pattern in isolation, we can do a fit to each unique data level (dLev).  This results in higher accuracy for computing things like BER which require extrapolation from the distribution tails.

We can also look at the mean data level for each pattern filtered on.  This info lives in the measurements dict returned by `eye.get_measurements()`:

```python
eye = IdealEye(
    datarate_gbps=datarate_gbps,
    dt_sec=dt_sec,
    num_bits_to_filter_on_before=2,
    num_bits_to_filter_on_after=0,
)
eye.add_data(wvf, wvf_units="mV")
msmts = eye.get_measurements()
print(msmts["d_lev"])
# prints: [0.005321281747282695, 0.7498008287426187, 0.20850863748943382, 0.9523754594440866, 0.04744698994022087, 0.7919176056843705, 0.2501799717431034, 0.9943432354812164]

print(eye.data_patterns)
# prints: [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]]
```
In this case the third bit is the data bit, and the two before it are the pre-cursor bits.  You can also get exactly the d_lev for a specific bit pattern relative to the sampler threshold with the `get_dlev()` method:

```python
print(eye.get_dlev(fb=[0, 0], v=1, fa=[])) + msmts["threshold"]
# prints: 0.7498008287426187
```

You can also plot the eye diagram corresponding to specific data patterns.  For example, if we have an eye with 3-bit wide filter (1-bit before and 1-bit after the main cursor), and we want to visualize the [0,1,0] pattern, we can specify this in the `eye.plot(pattern=...)` keyword argument:
```python
eye.plot(show=True, pattern=[0,1,0])
```
![alt text](docs/source/imgs/eye_pattern010.png)

### Waveform metrics
For a number of metrics (such as OMA, TDEC, VECP, rise time, fall time, etc.) the 1-level and 0-level need to be computed.  Standards typically specify that these two values should be determined from a slow clock pattern (long series of 0's and 1's).  However, often times we're just dealing with a waveform with random data.  `stateye` estimates these in three ways:
- `8180`: Stateye will filter on long series of 8x ones or 8x zeros
- `4140`: Stateye will filter on shorter series of 4x ones or 4x zeros, since these are statistically much more likely to occur in random data
- `xp`: Stateye will look at all of the data, and estimate the the data levels from the distributions above and below the crossing-point

`stateye` will append `_8180`, `_4140`, or `_xp` to several measurement names (e.g. `tdec_8180`) so you know which method was used to compute the 1 or 0 level.  It is strongly recommended that you use the `_8180` metrics, provided that long enough 1 and 0 patterns are found in the waveform.

For PAM-4, the outer OMA (and from it the extinction ratio and TDECQ) is measured
as in IEEE 802.3 clause 121: the 3 and 0 levels are averaged over the central
2 UI of runs of seven 3's and six 0's.  A longer run is measured over the same
2 UI as a run of seven (or six), counted from its start.  These are reported with the suffix
`_outer` (e.g. `oma_outer`, `tdecq_outer`), and need a pattern such as SSPRQ or
PRBS13Q.  Shorter patterns, such as PRBS9Q, have no runs that long, so `stateye`
also reports an estimate from runs of four 3's and four 0's with the suffix
`_outer4` (`oma_outer4`, `zero_level_outer4`, `three_level_outer4`,
`extinction_ratio_outer4`, `tdecq_outer4`).  Because a run of 4 leaves only 1 UI
for the signal to settle before the central 2 UI, these are estimates: they
agree with the `_outer` values for a well-settled signal, but read differently
when the edges settle slowly.

The transmitter transition time of IEEE P802.3dj (180.9.12) is reported as
`transition_time_outer`: the slower of `rise_time_20-80_outer`, from 20% to 80%
of the outer OMA on the rising edge in the sequence 00000333333, and
`fall_time_80-20_outer`, from 80% to 20% on the falling edge in 33333000000.
The 0% and 100% levels are `zero_level_outer` and `three_level_outer`.  Both
sequences have to be in the waveform (SSPRQ has each of them twice).  The
standard measures it at the output of its reference receiver, so filter the
waveform with that before adding it to the eye.

The transmitter overshoot, undershoot and power excursion of IEEE P802.3dj
(180.9.9 and 180.9.10) are reported as `overshoot_outer`, `undershoot_outer` and
`power_excursion`:

- `overshoot_outer` = 100 × (Pmax − `three_level_outer`) / `oma_outer`
- `undershoot_outer` = 100 × (`zero_level_outer` − Pmin) / `oma_outer`
- `power_excursion` = max(Pmax − `average`, `average` − Pmin)

Pmax is the smallest power that no more than 10<sup>-4</sup> of the eye is above,
and Pmin the largest power that no more than 10<sup>-4</sup> of it is below, over
the whole unit interval and every waveform added to the eye.  They are read from
the eye's histogram, so they are good to about one of its rows (0.2% of its
vertical range with the default `ny`), and are not defined if they fall outside
of that range (increase `scale_y`).  The overshoot and the undershoot are
percentages.  The power excursion is in the units of the eye: for a waveform in
mW, the standard's limit in dBm applies to 10·log<sub>10</sub> of it.  These are
different from `overshoot_percentage_xp` (and `_4140`, `_8180`), which measure
the peak after an edge.

The level separation mismatch ratio of a PAM-4 signal, R<sub>LM</sub> in 120D.3.1.2
of IEEE Std 802.3-2022, is reported as `rlm`.  It is 1 for equally spaced levels.
It is computed from the mean level of each of the four symbols at the sampling
instant, whatever the symbols around it, and is not defined if one of them is missing.

### Giving the symbols that were sent

`stateye` decides which symbol each part of the waveform is by comparing it with thresholds at the sampling instant.  When the eye is nearly closed some of those decisions are wrong, which hides or invents the runs and edges that the levels, OMA, extinction ratio and transition time are measured on, and puts samples in the wrong histogram.  If you know the pattern that was sent, give it to `IdealEye.add_data`:

```python
eye.add_data(wvf, "mW", symbols=symbols)
```

`symbols` is one period of the pattern, 0 to 3 for PAM-4 and 0 or 1 for NRZ, as it appears in the waveform (so inverted, if the waveform is).  The waveform may start anywhere in the pattern and need not hold a whole number of periods: `stateye` finds the alignment that gives the largest correlation with the samples.  The aligned symbols are then used everywhere in place of the decided ones: for the levels, runs and edges, for sorting the waveform into the histograms (and so for the bathtubs, the error ratios and TDECQ), and for finding the sampling point in `adaptive` mode.

If no alignment is clearly the best one, there is a warning that says why, and the decided symbols are used for that waveform.  This is the case if the pattern is another one, inverted, has the wrong Gray coding or has a symbol too many or too few, or if the waveform has fewer than 30 symbols.  `eye.symbols_known` tells whether the given symbols were used for every waveform added so far.

For TDECQ, IEEE P802.3dj counts errors against the symbol that was sent (X<sub>n</sub> in Equation (180-8)), so give the symbols if any decision could be wrong.  Decided symbols can make TDECQ read too low, or make it undefined for an eye that has one.

### A note on TDEC

Transmitter dispersion and eye closure (TDEC) is implemented according to IEEE Std 802.3-2015 and requires a few values from the user in order to be specified properly:

```python
eye = IdealEye( ... )
eye.set_tdec_s_noise(s)
eye.set_tdec_m1(m1)
eye.set_tdec_m2(m2)
eye.set_tdec_ber(ber)
```
In the above:
- S is the standard deviation of the noise of the O/E and oscilloscope combination.  This needs to be in the base units for the y-direction of the eye (volts).
- M1 accounts for mode partition noise that could be added by the optical channel
- M2 accounts for modal noise that could be added by the optical channel
- BER is the target bit error rate for the link


### A note on TDECQ

Transmitter dispersion and eye closure quarternary (TDECQ) for PAM-4 waveforms is implemented according to IEEE Std 802.3-2022 and requires a few values from the user in order to be specified properly:

```python
eye = IdealEye( ... )
eye.set_tdecq_s_noise(s)
eye.set_tdecq_ceq(ceq)
eye.set_tdecq_ser(4.56e-4)
```
In the above:
- S is the standard deviation of the noise of the O/E and oscilloscope combination.  This needs to be in the base units for the y-direction of the eye (volts).
- Ceq is the reference receiver noise enhancement factor.  Equation (121-9) from section 121.8.5.3 in 802.3-2022.
- SER is the target PAM-4 symbol error rate for the link

The samples are taken from two windows, 0.04 UI wide and 0.1 UI apart.  As in IEEE P802.3dj, the pair of windows is shifted in time to where TDECQ is smallest, so the result does not depend on where in the unit interval the eye was sampled.  The shift is limited to positions that keep both windows inside the unit interval of the eye diagram.

The three thresholds are nominally the average power and the average -/+ OMA/3.  As in IEEE P802.3dj, each is moved by up to 2% of the OMA from there, to where TDECQ is smallest.

Where `tdecq_outer` was measured is reported with it (and the same with `outer4` for `tdecq_outer4`):
- `tdecq_outer_shift_ui`: the shift of the pair of windows from the sampling point, in UI.  Positive is later.
- `tdecq_outer_trim_lower`, `tdecq_outer_trim_middle`, `tdecq_outer_trim_upper`: how far each threshold was moved from its nominal value, as a percentage of the OMA that set the thresholds (`oma_outer`).  Positive is up.

They are NaN when TDECQ is not defined.

`stateye` does not equalize the waveform.  If you add one that has been through the reference equalizer, also give the outer OMA from before the equalizer:

```python
eye.set_tdecq_oma_outer(oma)  # in the units of the eye's y-direction; None to go back
```
IEEE P802.3dj sets the thresholds from the OMA of the equalized eye, but the OMA in the TDECQ formula, Equation (180-14), is that of the waveform before the equalizer.  They differ if the equalizer has a feedback tap: it reduces the OMA of the eye by a factor of 1 + b(1), and TDECQ would read 10·log<sub>10</sub>(1 + b(1)) too low.  The value given is only used in that formula, for `tdecq_outer` and `tdecq_outer4`.  The thresholds, their trims and `oma_outer` stay those of the eye.


# Bath tub plots

`stateye` automatically constructs the bathtub plot (eye diagram integrated upwards for ones and downwards for zeros).  Internally there are two bathtubs:
- `raw_bathtub`, which is constructed from the raw data
- `bathtub`, which is a q-scale fit of a Gaussian to each data level

Here is an example plot of each, using the `plot_bathtub()` method:

```python
eye.plot_bathtub(raw_bathtub=True, show=True)
```
![alt text](docs/source/imgs/bathtub.png)

```python
eye.plot_bathtub(raw_bathtub=False, show=True)
```
![alt text](docs/source/imgs/bathtub_fit.png)

These are constructed from the following eye
```python
eye.plot(show=True)
```
![alt text](docs/source/imgs/eye_demo.png)

There is also the ability to plot the bathtub cross-section horizontally (at the vertical sampler thershold), or vertically (at the horizontal sampling instant).  To do this, use the `eye.plot_bathtub_cross_section()` method, which accepts two arguments:
- `direction` which can be either `"vertical"` or `"horizontal"`
- `y_axis` which can be either `"q-scale"` or `"ber"` (if `direction="vertical"`)

```python
eye.plot_bathtub_cross_section(show=True, direction="vertical", y_axis="ber")
```
![alt text](docs/source/imgs/vert_xsection_ber.png)
```python
eye.plot_bathtub_cross_section(show=True, direction="vertical", y_axis="q-scale")
```
![alt text](docs/source/imgs/vert_xsection_q.png)