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
