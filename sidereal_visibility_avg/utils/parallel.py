import numpy as np
from numba import njit, prange, get_num_threads

# Settings
n_threads = get_num_threads()
target_chunks_per_thread = 8
min_chunk = 1024
max_chunk = 65536


@njit(parallel=True, cache=True)
def _scatter_add_weighted(out, rows, freq, data, weights, order, bounds, nan_to_zero, zero):
    """out[rows[i], freq[j], p] += data[i, j, p] * weights[i, j, p]
    Each thread owns a group of input rows with the same output row --> race-free, contiguous writes."""
    nchan, npol = data.shape[1], data.shape[2]
    for g in prange(len(bounds) - 1):
        for k in range(bounds[g], bounds[g + 1]):
            i = order[k]
            r = rows[i]
            for j in range(nchan):
                fj = freq[j]
                for p in range(npol):
                    d = data[i, j, p]
                    if nan_to_zero and np.isnan(d):
                        d = zero  # typed zero (keeps data precision; a literal 0 would upcast to complex128)
                    out[r, fj, p] += d * weights[i, j, p]


@njit(parallel=True, cache=True)
def _scatter_add(out, rows, freq, data, order, bounds):
    """out[rows[i], freq[j], p] += data[i, j, p] (race-free, see _scatter_add_weighted)"""
    nchan, npol = data.shape[1], data.shape[2]
    for g in prange(len(bounds) - 1):
        for k in range(bounds[g], bounds[g + 1]):
            i = order[k]
            r = rows[i]
            for j in range(nchan):
                fj = freq[j]
                for p in range(npol):
                    out[r, fj, p] += data[i, j, p]


def scatter_add(out, rows, data, weights=None, freq=None, nan_to_zero=False):
    """
    Multi-threaded in-place accumulation: out[rows[i], freq[j], ...] += data[i, j, ...] (* weights[i, j, ...])
    Replaces gather --> sum --> scatter (3 temporary copies, single-threaded fancy indexing).
    Input rows are grouped per output row, so threads never write to the same output row and
    duplicate output rows are summed correctly.

    :param:
        - out: output array (also np.memmap), shape (N, F, P), (N, F) with freq, or (N, K) without freq
        - rows: output row index for each input row
        - data: input array, shape (n, len(freq), P), (n, len(freq)), or (n, K) without freq
        - weights: optional weights with same shape as data
        - freq: output frequency index for each input channel (None if there is no frequency axis)
        - nan_to_zero: treat NaN in data as 0 (before weighting)
    """

    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0:
        return
    assert len(rows) == data.shape[0], "Number of output rows does not match number of input rows"

    out = np.asarray(out)  # np.memmap --> ndarray view on same memory (no copy)
    if freq is None:  # no frequency axis, e.g. UVW (N, 3)
        out, data = out[:, None, :], data[:, None, :]
        weights = None if weights is None else weights[:, None, :]
        freq = np.zeros(1, dtype=np.int64)
    elif data.ndim == 2:  # frequency axis without polarisation axis, e.g. WEIGHT_SPECTRUM (N, F)
        out, data = out[..., None], data[..., None]
        weights = None if weights is None else weights[..., None]
    freq = np.asarray(freq, dtype=np.int64)

    # Group input rows per output row (stable --> deterministic summation order)
    order = np.argsort(rows, kind='stable')
    rows_sorted = rows[order]
    bounds = np.append(np.flatnonzero(np.r_[True, rows_sorted[1:] != rows_sorted[:-1]]), len(rows)).astype(np.int64)

    if weights is None:
        _scatter_add(out, rows, freq, data, order, bounds)
    else:
        _scatter_add_weighted(out, rows, freq, data, weights, order, bounds, nan_to_zero, data.dtype.type(0))


@njit(parallel=True, cache=True)
def _stack_chunk(data_sum, weight_sum, uvw_sum, uvw_weight, rows, conj, freq, data, weights, uvw, uvw_w,
                 order, bounds, do_uvw, zero):
    """
    Fused weighted accumulation of one chunk of input rows (see stack_chunk).
    Each thread owns a group of input rows with the same output row --> race-free.
    """
    nchan = data.shape[1]
    for g in prange(len(bounds) - 1):
        for k in range(bounds[g], bounds[g + 1]):
            i = order[k]
            r = rows[i]
            if r < 0:  # input row not used (e.g. auto-correlation)
                continue
            flip = conj[i]
            for j in range(nchan):
                fj = freq[j]
                weight_sum[r, fj] += weights[i, j, 0]  # XX weight (unchanged by XY <-> YX swap)
                for p in range(4):
                    sp = p
                    if flip and (p == 1 or p == 2):
                        sp = 3 - p  # XY <-> YX for reversed baselines
                    d = data[i, j, sp]
                    if flip:
                        d = np.conj(d)
                    if np.isnan(d):
                        d = zero  # NaN counts as 0 (typed zero keeps complex64 precision)
                    data_sum[r, fj, p] += d * weights[i, j, sp]
            if do_uvw:
                w = uvw_w[i]
                uvw_weight[r, 0] += w
                for c in range(3):
                    u = uvw[i, c]
                    if flip:
                        u = -u
                    uvw_sum[r, c] += u * w


def stack_chunk(data_sum, weight_sum, rows, conj, freq, data, weights, uvw_sum=None, uvw_weight=None, uvw=None):
    """
    Accumulate one chunk of input rows in the output sums, in one multi-threaded pass without copies:
        data_sum[r, f, p] += DATA * WEIGHT_SPECTRUM (NaN DATA counts as 0)
        weight_sum[r, f] += WEIGHT_SPECTRUM (first correlation)
        uvw_sum[r] += UVW * w_row, uvw_weight[r] += w_row (w_row = nanmean of WEIGHT_SPECTRUM over channels)
    Rows with r < 0 are skipped. Reversed baselines (conj) are conjugated with XY <-> YX swapped and UVW negated.
    The summation order per output row is deterministic (stable grouping of input rows).

    :param:
        - data_sum: output sum (N, F_out, 4) complex64 (also np.memmap)
        - weight_sum: output weights (N, F_out) float32 (also np.memmap)
        - rows: output row for each input row (n,)
        - conj: reversed baseline flag for each input row (n,)
        - freq: output channel for each input channel
        - data: input DATA (n, F_in, 4) complex64
        - weights: input WEIGHT_SPECTRUM (n, F_in, 4) float32
        - uvw_sum, uvw_weight, uvw: optional UVW accumulation (N, 3), (N, 1) float64 and input UVW (n, 3)
    """

    rows = np.asarray(rows, dtype=np.int64)
    if len(rows) == 0:
        return
    order = np.argsort(rows, kind='stable')
    rows_sorted = rows[order]
    bounds = np.append(np.flatnonzero(np.r_[True, rows_sorted[1:] != rows_sorted[:-1]]), len(rows)).astype(np.int64)

    do_uvw = uvw is not None
    if do_uvw:
        uvw_w = row_nanmean(weights[..., 0]).astype(np.float64)
    else:
        uvw_sum = uvw_weight = np.zeros((1, 3), dtype=np.float64)
        uvw = np.zeros((1, 3), dtype=np.float64)
        uvw_w = np.zeros(1, dtype=np.float64)

    _stack_chunk(np.asarray(data_sum), np.asarray(weight_sum), np.asarray(uvw_sum), np.asarray(uvw_weight),
                 rows, np.asarray(conj, dtype=np.bool_), np.asarray(freq, dtype=np.int64),
                 data, weights, np.asarray(uvw, dtype=np.float64), uvw_w, order, bounds, do_uvw, data.dtype.type(0))


def row_nanmean(a):
    """
    np.nanmean(a, axis=1) for a 2D float array, with the same float32 result (much faster if there is no NaN:
    np.nanmean makes several full copies)
    """

    a = np.ascontiguousarray(a)
    if np.isnan(a).any():
        return np.nanmean(a, axis=1)
    # same as np.nanmean: float32 (pairwise) sum, then division by the count computed in float64 and cast back
    return (np.add.reduce(a, axis=1).astype(np.float64) / a.shape[1]).astype(a.dtype)


@njit(parallel=True, cache=True, error_model='numpy')
def _finalize_chunk(data_sum, weight_sum, data_out, weight_out, flag_out):
    """Normalised DATA, WEIGHT_SPECTRUM (4 correlations) and FLAG for a chunk of output rows (see finalize_chunk)"""

    nrow, nchan = weight_sum.shape
    nan = np.float32(np.nan)
    zero = np.float32(0.0)
    one = np.float32(1.0)
    for i in prange(nrow):
        has_weight = False
        for j in range(nchan):
            if weight_sum[i, j] > 0:
                has_weight = True
                break
        for j in range(nchan):
            w = weight_sum[i, j]
            for p in range(4):
                weight_out[i, j, p] = w
                flag_out[i, j, p] = w == 0
                d = data_sum[i, j, p]
                re, im = d.real, d.imag
                if re == 0 and im == 0:
                    re = nan
                if has_weight:
                    # Same float32 arithmetic as numpy's complex64 / (w + 0j) (Smith's algorithm), for identical results
                    if w == 0:
                        re = re / w
                        im = im / w
                    else:
                        rat = zero / w
                        scl = one / (w + zero * rat)
                        re, im = (re + im * rat) * scl, (im - re * rat) * scl
                data_out[i, j, p] = complex(re, im)


def finalize_chunk(data_sum, weight_sum):
    """
    Output columns for a chunk of output rows:
        - DATA = data_sum / weight_sum (rows with any weight > 0), 0 --> NaN
        - WEIGHT_SPECTRUM = weight_sum for all 4 correlations
        - FLAG = (WEIGHT_SPECTRUM == 0)

    :param:
        - data_sum: (n, F, 4) complex64
        - weight_sum: (n, F) float32

    :return: DATA, WEIGHT_SPECTRUM, FLAG
    """

    data_sum, weight_sum = np.ascontiguousarray(data_sum), np.ascontiguousarray(weight_sum)
    data_out = np.empty(data_sum.shape, dtype=np.complex64)
    weight_out = np.empty(data_sum.shape, dtype=np.float32)
    flag_out = np.empty(data_sum.shape, dtype=np.bool_)
    _finalize_chunk(data_sum, weight_sum, data_out, weight_out, flag_out)
    return data_out, weight_out, flag_out


@njit
def nanmean_excluding_zeros_flat(a):
    """
    Compute the mean of a 1D array over values that are neither NaN nor 0.
    """
    s = 0.0
    count = 0
    for i in range(a.shape[0]):
        val = a[i]
        # Skip if NaN or exactly 0
        if not np.isnan(val) and val != 0:
            s += val
            count += 1
    if count == 0:
        return np.nan
    else:
        return s / count


@njit
def nanmean_excluding_zeros_axis0(data):
    """
    Compute the mean along axis 0 for a 2D array 'data' where each column’s
    mean is computed over values that are not NaN and not 0.
    """
    n, m = data.shape
    out = np.empty(m, dtype=data.dtype)
    for j in range(m):
        s = 0.0
        count = 0
        for i in range(n):
            val = data[i, j]
            if not np.isnan(val) and val != 0:
                s += val
                count += 1
        if count == 0:
            out[j] = np.nan
        else:
            out[j] = s / count
    return out


def nozeros_nanmean(a, axis=None):
    """
    Compute the mean of an array that are neither NaN nor 0.

    If axis is None, returns a scalar.
    If an axis is specified, the mean is computed along that axis.
    This version uses Numba for very fast execution.
    """
    # Ensure array is contiguous
    a = np.ascontiguousarray(a)

    if axis is None:
        a_flat = a.ravel()
        return nanmean_excluding_zeros_flat(a_flat)
    else:
        # Move the target axis to the front so that we average along axis 0.
        a_moved = np.moveaxis(a, axis, 0)
        n = a_moved.shape[0]
        # Reshape to 2D: shape (n, prod(other_dims))
        m = a_moved.size // n
        data_2d = a_moved.reshape(n, m)
        # Compute mean along axis 0 for each "column"
        out_flat = nanmean_excluding_zeros_axis0(data_2d)
        # Reshape to original shape with the reduced axis removed.
        out_shape = a.shape[:axis] + a.shape[axis + 1:]
        return out_flat.reshape(out_shape)
