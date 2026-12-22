cimport cython
from libc.math cimport round, exp, atan2, M_PI

import numpy as np
cimport numpy as cnp

from .symbol_alignment import align_symbols

cdef extern from "complex.h":
	double complex exp(double complex z)

cdef double complex I = 1j

@cython.cdivision(True)
cdef double interp_crossing_time(
	double time1,
	double time2,
	double wvf1,
	double wvf2,
	double threshold,
):
	"""
	Compute a single interpolated sampling point, and return the time.
	This does *not* check that wvf1 and wvf2 straddle the threshold value
	(wvf1 < threshold <= wvf2)
	"""
	if wvf1 == wvf2:
		return time1
	return time1 + (threshold - wvf1) * (time2 - time1) / (wvf2 - wvf1)

def middle_of_best(values, tolerance):
	"""Index of the largest value.  If several are within `tolerance` of it, the middle one."""
	best = np.flatnonzero(values >= np.max(values) - tolerance)
	return int(best[len(best) // 2])


def four_levels(samples):
	"""
	Splits sorted samples into the four groups that lie closest to their own
	mean (1-D k-means, starting from the levels of four equally likely symbols).

	Returns the four means, and the sum of the squared distances of the samples
	from the mean of their group.
	"""
	n = len(samples)
	levels = np.percentile(samples, [12.5, 37.5, 62.5, 87.5])
	edges = None
	for _ in range(100):
		new_edges = np.concatenate(([0], np.searchsorted(samples, 0.5 * (levels[1:] + levels[:-1])), [n]))
		if edges is not None and np.array_equal(new_edges, edges):
			break
		edges = new_edges
		for i in range(4):
			if edges[i + 1] > edges[i]:
				levels[i] = np.mean(samples[edges[i] : edges[i + 1]])
	spread = np.sum((samples - np.repeat(levels, np.diff(edges))) ** 2)
	return levels, spread


def pam4_sampling_offset(wvf, edge_index, samples_per_symbol, sent=None):
	"""
	Sampling point of a PAM-4 signal: the offset from the edge, in samples, where
	the smallest of the three eyes is most open.

	The symbols are not known, and a symbol cannot be told from its mean over the
	unit interval as for NRZ (a 2 between two 0s can have a lower mean than a 1).
	So this is done in two steps:

	1. Find the phase where the samples lie closest to four levels.  Only the
	   central half of the unit interval is searched: with strong inter-symbol
	   interference the samples can also gather in levels near the edge.
	2. Decide every symbol at that phase.  With the symbols fixed, the opening of
	   an eye at any phase is the distance between the lowest samples of the
	   symbol above it and the highest samples of the symbol below it (the mean of
	   1% of each, as for NRZ).  Take the phase where the smallest opening of the
	   three is largest.

	If `sent`, one period of the pattern that was sent, can be aligned with the
	samples at that phase, those symbols are used instead of the decided ones.

	Falls back to half a unit interval if four levels cannot be found.
	"""
	sps = int(samples_per_symbol)
	half_ui = sps // 2
	first_index = int(edge_index) % sps
	n_symbols = (len(wvf) - first_index) // sps
	if n_symbols < 4:
		return half_ui
	symbols = np.ascontiguousarray(wvf[first_index : first_index + n_symbols * sps]).reshape(n_symbols, sps)
	scale = np.max(symbols) - np.min(symbols)
	if scale == 0:
		return half_ui

	# 1. Phase where the samples lie closest to four levels
	spread = np.full(sps, np.inf)
	levels = {}
	for j in range(sps // 4, (3 * sps) // 4 + 1):
		levels[j], spread[j] = four_levels(np.sort(symbols[:, j]))
	decision_phase = middle_of_best(-spread, 1e-9 * n_symbols * scale**2)

	# 2. Decide the symbols there, and find where the smallest eye is most open
	thresholds = 0.5 * (levels[decision_phase][1:] + levels[decision_phase][:-1])
	decided = np.searchsorted(thresholds, symbols[:, decision_phase])
	if sent is not None:
		aligned = align_symbols(symbols[:, decision_phase], sent).symbols
		decided = decided if aligned is None else aligned
	if np.any(np.bincount(decided, minlength=4) == 0):
		return half_ui
	lowest = np.empty((4, sps))
	highest = np.empty((4, sps))
	for level in range(4):
		rows = symbols[decided == level]
		n = len(rows)
		n_avg = n // 100 + 1  # ~1% of the samples (1 added to prevent zeros)
		rows = np.partition(rows, sorted({n_avg - 1, n - n_avg}), axis=0)
		lowest[level] = np.mean(rows[:n_avg], axis=0)
		highest[level] = np.mean(rows[n - n_avg :], axis=0)
	smallest_opening = np.min(lowest[1:] - highest[:-1], axis=0)
	return middle_of_best(smallest_opening, 1e-9 * scale)


# @cython.wraparound(False)
@cython.cdivision(True)
@cython.boundscheck(False)
def lock_ideal_cdr(
	double[:] time,
	double[:] wvf,
	double threshold,
	double one_threshold,
	double zero_threshold,
	long samples_per_symbol,
	bint debug_mode = False,
	str format = "NRZ",
	symbols = None,
):
	"""
	Behavioral model of a CDR block.

	Adjusts the clock offsets to coincide with the rising/falling edges of the
	data trace.  Will also return `sampling_offset`, which is the offset between
	the clock edge and the sampling point that gives the largest eye height opening.
	For PAM-4 that is the opening of the smallest of the three eyes (see
	`pam4_sampling_offset`).

	Args:
		- time (np.ndarray): Time series corresponding to the signal data
		- wvf (np.ndarray): Array of data to apply CDR algorithm to
		- threshold (float): Threshold that the edge should be aligned to
		- one_threshold (float): Threshold above which a datapoint is a 1
		- zero_threshold (float): Threshold below which a datapoint is a 0
		- samples_per_symbol (long): Samples per symbol (sampling rate)
		- debug_mode (bint): If True, generates some diagnostics plots.
		- format (str): "NRZ" or "PAM4".  Only changes how `sampling_offset` is found.
		- symbols (np.ndarray): One period of the pattern that was sent, if it is
			known.  Used to find `sampling_offset` if it can be aligned with the
			waveform (see `align_symbols`), in place of symbols decided from it.

	Returns:
		- edge_offset (int):
		- sampling_offset (int):

	"""
	cdef long n = len(time)
	cdef double pdata1, pdata2  # prev data value
	cdef double edge1, edge2
	cdef double ndata1, ndata2  # next data value
	cdef long i, j
	cdef long half_ui = <long>round(0.5 * samples_per_symbol)
	cdef cnp.ndarray[cnp.float64_t, ndim=1] edge_times
	cdef double complex n_edges = 0
	cdef long n_edges_int
	cdef double dt = time[1] - time[0]
	cdef double period = <double>samples_per_symbol * dt
	cdef double ts
	cdef double complex ts_c
	cdef double complex ts_c_avg = 0
	cdef double edge_offset, sampling_offset
	cdef double edge_offset_index, sampling_offset_index

	for i in range(n-(samples_per_symbol+1)):
		pdata1 = wvf[i]
		pdata2 = wvf[i + 1]
		ndata1 = wvf[i + samples_per_symbol]
		ndata2 = wvf[i + samples_per_symbol + 1]
		edge1 = wvf[i + half_ui]
		edge2 = wvf[i + half_ui + 1]

		# Rising edges
		if (pdata1 < zero_threshold) and (pdata2 < zero_threshold) and (ndata1 > one_threshold) and (ndata2 > one_threshold) and (edge1 < threshold) and (edge2 >= threshold):
			ts = interp_crossing_time(time[i + half_ui], time[i + half_ui + 1], edge1, edge2, threshold)
			ts_c = exp(I * 2.0 * M_PI * ts / period)
			ts_c_avg = (ts_c + ts_c_avg * n_edges) / (n_edges + 1)  # running average
			n_edges += 1

		# Falling edges
		if (pdata1 > one_threshold) and (pdata2 > one_threshold) and (ndata1 < zero_threshold) and (ndata2 < zero_threshold) and (edge1 > threshold) and (edge2 <= threshold):
			ts = interp_crossing_time(time[i + half_ui], time[i + half_ui + 1], edge1, edge2, threshold)
			ts_c = exp(I * 2.0 * M_PI * ts / period)
			ts_c_avg = (ts_c + ts_c_avg * n_edges) / (n_edges + 1)  # running average
			n_edges += 1

	if <int>n_edges.real == 0:
		return 0.0, 0.0

	# Calculate offset (from zero) in order to get the first edge position
	edge_offset_index = samples_per_symbol * atan2(ts_c_avg.imag, ts_c_avg.real) / (2 * M_PI)
	edge_offset_index %= samples_per_symbol  # location of the edge in the first UI

	# Below, calculate offset between edges and data
	# Iterate through all sampling offsets, and take the mean of the bottom 1%
	# of the 1 levels, and the top 1% of the 0 levels.  Choose the sampling
	# offset that produces the largest eye opening
	cdef long edge_index = <long>round(edge_offset_index)  # first index to start at
	cdef double d_edge = <double>edge_index - edge_offset_index
	if format == "PAM4":
		sampling_offset_index = <double>pam4_sampling_offset(np.asarray(wvf), edge_index, samples_per_symbol, symbols)
		sampling_offset_index += d_edge
		return edge_offset_index, sampling_offset_index

	cdef long n_data = (n / samples_per_symbol) - 1
	cdef cnp.ndarray[cnp.float64_t, ndim=2] one_min = np.ones((n_data, samples_per_symbol), dtype=np.float64) * np.max(wvf)
	cdef cnp.ndarray[cnp.float64_t, ndim=2] zero_max = np.ones((n_data, samples_per_symbol), dtype=np.float64) * np.min(wvf)
	cdef cnp.ndarray[cnp.float64_t, ndim=1] eye_opening = np.zeros(samples_per_symbol, dtype=np.float64)
	cdef double avg_data
	cdef long num_ones_to_avg, num_zeros_to_avg
	cdef bint is_one

	aligned = None
	if symbols is not None:
		aligned = align_symbols(np.asarray(wvf)[edge_index + half_ui + samples_per_symbol * np.arange(n_data)], symbols).symbols

	for i in range(n_data):
		# Determine sign of data section
		avg_data = 0.0
		for j in range(samples_per_symbol):
			avg_data += wvf[edge_index + j]
		avg_data /= samples_per_symbol
		# Add waveform to the corresponding zero_max/one_min matrix
		is_one = avg_data > threshold if aligned is None else aligned[i] == 1
		if is_one:
			for j in range(samples_per_symbol):
				one_min[i, j] = wvf[edge_index + j]
		else:
			for j in range(samples_per_symbol):
				zero_max[i, j] = wvf[edge_index + j]
		edge_index += samples_per_symbol

	# Sort the matrices
	one_min.sort(axis=0, kind="quicksort")
	zero_max.sort(axis=0, kind="quicksort")

	# Average only ~1% of the values (1 added to prevent zeros)
	num_ones_to_avg = (one_min.shape[0] / 100) + 1
	num_zeros_to_avg = (zero_max.shape[0] / 100) + 1

	eye_opening = np.mean(one_min[:num_ones_to_avg, :], axis=0) - np.mean(zero_max[zero_max.shape[0]-num_zeros_to_avg:, :], axis=0)
	max_indices = np.argwhere(eye_opening == np.max(eye_opening))
	sampling_offset_index = <double>(max_indices[len(max_indices)//2][0])
	sampling_offset_index += d_edge

	return edge_offset_index, sampling_offset_index
