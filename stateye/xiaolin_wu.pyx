cimport cython
from libc.math cimport floor, fabs

"""
Derek M. Kita
Ayar Labs

Draws waveforms on the eye histogram.  Each line segment adds, to every time
column it passes through, a weight equal to the time it spends there, so that
the histogram is a density of the waveforms over time.

The anti-aliasing of shallow lines follows Xiaolin Wu's line-drawing algorithm:

References:
	"An efficient antialiasing technique"
	Xiaolin Wu
	ACM SIGGRAPH Computer Graphics
	Volume 25 Issue 4 pp 143–152
	https://doi.org/10.1145/127719.122734

"""

# @cython.wraparound(False)
# @cython.boundscheck(False)
def quick_draw(
	double[:] time,  # time x-values
	double[:] wvf,  # waveform y-values
	double[:] st,  # sampling times
	double[:] f,  # fracture point indices
	long[:] patterns, # 3rd index of hist_data - which hist to draw waveform
	double[:, :, ::1] hist_data,
):
	cdef long nx = hist_data.shape[0]
	cdef long ny = hist_data.shape[1]
	cdef long i
	cdef long n = len(time)-1
	cdef int fn = len(f)
	cdef int bit_idx = 0
	cdef double fracture_time = f[0]
	cdef double sampling_time = st[0]
	cdef double sampling_index = (<double>nx)/2

	for i in range(n):
		if time[i+1] > fracture_time:
			bit_idx += 1  # increment bit index
			if bit_idx <= fn-1:
				fracture_time = f[bit_idx]
				sampling_time = st[bit_idx]
			else:
				fracture_time = time[n]
				bit_idx -= 1

		if patterns[bit_idx] == -1:  # skip edge bits
			continue
		else:
			draw_line(
				x0=time[i]-sampling_time+sampling_index,
				y0=wvf[i],
				x1=time[i+1]-sampling_time+sampling_index,
				y1=wvf[i+1],
				hist_data=hist_data,
				nx=nx,
				ny=ny,
				zi=patterns[bit_idx],
			)

cdef inline long clip_row(long yi, long ny):
	"""
	Row of the histogram that a y pixel is drawn on.  Values above or below the
	histogram's range go on its top or bottom row (they saturate), so that they
	stay on the correct side of every threshold.
	"""
	if yi < 0:
		return 0
	if yi > ny - 1:
		return ny - 1
	return yi

cpdef void draw_line(
	double x0,
	double y0,
	double x1,
	double y1,
	double[:, :, ::1] hist_data,
	long nx,
	long ny,
	long zi,
):
	"""
	Adds the straight line from (x0, y0) to (x1, y1) to hist_data[:, :, zi].
	Assumes that all input values are in "grid" units: column c covers the
	times c - 0.5 to c + 0.5, and row r is centered on the amplitude r.

	The line adds, to each column, a weight equal to the time (in columns) it
	spends there.  The total is |x1 - x0|, whatever the slope, so every waveform
	has the same weight in a column, whether it is flat or on an edge there.

	The time (x) direction is periodic, so columns wrap around.  The amplitude
	(y) direction is not: anything outside of the histogram is drawn on its
	first or last row.
	"""
	cdef double dx, dy, slope
	cdef double a, b  # the part of a column (or row) that the line covers
	cdef double xa, xb, lo, hi, weight
	cdef double y_mid, frac
	cdef long c, c_first, c_last
	cdef long r, r_first, r_last
	cdef long xi, yi

	if x0 > x1:
		x0, x1 = x1, x0
		y0, y1 = y1, y0
	dx = x1 - x0
	dy = y1 - y0

	if dx == 0:
		# The line spends no time anywhere
		return

	if fabs(dy) <= dx:
		# Shallow line: go through the columns.  The weight of each column is
		# shared by the two rows nearest to the line.
		slope = dy / dx
		c_first = <long>floor(x0 + 0.5)
		c_last = <long>floor(x1 + 0.5)
		for c in range(c_first, c_last + 1):
			a = x0 if x0 > c - 0.5 else c - 0.5
			b = x1 if x1 < c + 0.5 else c + 0.5
			if b <= a:
				continue
			y_mid = y0 + slope * (0.5 * (a + b) - x0)
			r = <long>floor(y_mid)
			frac = y_mid - r
			xi = c % nx
			yi = clip_row(r, ny)
			hist_data[xi, yi, zi] += (b - a) * (1 - frac)
			yi = clip_row(r + 1, ny)
			hist_data[xi, yi, zi] += (b - a) * frac

	else:
		# Steep line: go through the rows.  The line crosses each row in less
		# than one column of time, which is shared by the (at most two) columns
		# it falls in.
		slope = dx / dy  # columns per row
		if dy > 0:
			r_first = <long>floor(y0 + 0.5)
			r_last = <long>floor(y1 + 0.5)
		else:
			r_first = <long>floor(y1 + 0.5)
			r_last = <long>floor(y0 + 0.5)
		for r in range(r_first, r_last + 1):
			# Times at which the line enters and leaves this row
			xa = x0 + slope * (r - 0.5 - y0)
			xb = x0 + slope * (r + 0.5 - y0)
			lo = xa if xa < xb else xb
			hi = xb if xa < xb else xa
			if lo < x0:
				lo = x0
			if hi > x1:
				hi = x1
			if hi <= lo:
				continue
			yi = clip_row(r, ny)
			c_first = <long>floor(lo + 0.5)
			c_last = <long>floor(hi + 0.5)
			for c in range(c_first, c_last + 1):
				a = lo if lo > c - 0.5 else c - 0.5
				b = hi if hi < c + 0.5 else c + 0.5
				weight = b - a
				if weight > 0:
					xi = c % nx
					hist_data[xi, yi, zi] += weight
