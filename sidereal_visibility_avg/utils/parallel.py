import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from glob import glob
from os import path
import gc

import numpy as np
from numba import njit, prange, get_num_threads

from .arrays_and_lists import find_closest_index_multi_array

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


def group_rows_by_pair(pairs):
    """
    Group row indices by antenna pair in a single sort (instead of scanning all rows for every baseline).

    :param:
        - pairs: integer array with shape (N, 2)

    :return:
        - dict {(ant1, ant2): ascending row indices}
    """

    pairs = np.asarray(pairs, dtype=np.int64)
    if len(pairs) == 0:
        return {}
    nmax = int(pairs.max()) + 1
    key = pairs[:, 0] * nmax + pairs[:, 1]
    order = np.argsort(key, kind='stable')  # stable --> rows stay ascending within each pair
    uniq_keys, starts = np.unique(key[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    return {(int(k // nmax), int(k % nmax)): order[s:e] for k, s, e in zip(uniq_keys, starts, ends)}


def process_antpair_batch(antpair_batch, pair_rows, ref_pair_rows, time_idxs):
    """
    Process a batch of antenna pairs, creating JSON mappings.
    pair_rows/ref_pair_rows: dicts {(ant1, ant2): row indices} from group_rows_by_pair (sorted antenna pairs)
    """

    mapping_batch = {}
    empty = np.array([], dtype=np.int64)

    for antpair in antpair_batch:

        if antpair[0] > antpair[1]:
            inverse=True
            antpair = sorted(antpair)
        else:
            inverse=False

        # Get indices for the antenna pair
        key = (int(antpair[0]), int(antpair[1]))
        pair_idx = pair_rows.get(key, empty)
        ref_pair_idx = ref_pair_rows.get(key, empty)

        # Ensure indices are valid
        if pair_idx.size == 0 or ref_pair_idx.size == 0:
            print(f"No matching indices found for antenna pair: {antpair}")
            continue  # Skip this antenna pair if no valid indices are found

        # Ensure `time_idxs` are within the bounds of `ref_pair_idx`
        valid_time_idxs = time_idxs[time_idxs < len(ref_pair_idx)]
        if len(valid_time_idxs) == 0:
            print(f"No valid time indices for antenna pair: {antpair}")
            continue

        ref_pair_idx = ref_pair_idx[valid_time_idxs]

        # Create the mapping dictionary for each pair
        n = min(len(pair_idx), len(ref_pair_idx))
        mapping = dict(zip(pair_idx[:n].tolist(), ((-1 if inverse else 1) * ref_pair_idx[:n]).tolist()))
        mapping_batch[key] = mapping  # Store in batch

    return mapping_batch


def run_parallel_mapping(uniq_ant_pairs, antennas, ref_antennas, time_idxs, mapping_folder, cpucount):
    """
    Parallel processing of mapping with unique antenna pairs using ProcessPoolExecutor.
    Writes the mappings directly after each batch is processed.
    """

    # Determine optimal batch size
    batch_size = max(len(uniq_ant_pairs) // cpucount, 1)  # Split tasks across all cores
    n_jobs = cpucount

    # Group rows per baseline once (O(N log N)), so each worker only receives the rows of its own baselines
    pair_rows = group_rows_by_pair(antennas)
    ref_pair_rows = group_rows_by_pair(ref_antennas)

    def subset(rows, batch):
        keys = [tuple(sorted((int(a), int(b)))) for a, b in batch]
        return {k: rows[k] for k in keys if k in rows}

    try:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            # Submit batches of antenna pairs for parallel processing
            futures = []
            for i in range(0, len(uniq_ant_pairs), batch_size):
                batch = uniq_ant_pairs[i:i + batch_size]
                futures.append(executor.submit(
                    process_antpair_batch,
                    batch,
                    subset(pair_rows, batch),
                    subset(ref_pair_rows, batch),
                    time_idxs
                ))

            for future in as_completed(futures):
                try:
                    mapping_batch = future.result()
                    # Write the JSON mappings after processing each batch
                    for antpair, mapping in mapping_batch.items():
                        file_path = path.join(mapping_folder, '-'.join(map(str, sorted(antpair))) + '.json')
                        with open(file_path, 'w') as f:
                            json.dump(mapping, f)
                except Exception as batch_error:
                    print(f"Error processing a batch: {batch_error}")

    except Exception as e:
        print(f"An error occurred while processing or writing mappings: {e}")

    gc.collect()


def process_baseline_uvw(baseline, folder, UVW, tmpfolder):
    """Parallel processing of one baseline
    (UVW can be a path to the UVW memmap, to avoid pickling the full array for every baseline)"""

    try:
        if isinstance(UVW, str):
            UVW = np.memmap(UVW, dtype=np.float32, mode='r').reshape(-1, 3)
        folder = folder or '.'
        baseline_str = '-'.join(map(str, baseline))
        mapping_files = sorted(glob(f'{folder}/*_mapping/{baseline_str}.json'))

        if not mapping_files:
            return

        # Load all mappings and collect idxs_ref
        idxs_ref = set()
        mappings = []
        for pathf in mapping_files:
            with open(pathf) as f:
                mapping = json.load(f)
                mappings.append((pathf, mapping))
                idxs_ref.update(mapping.values())

        idxs_ref = np.unique(np.fromiter(idxs_ref, dtype=int))
        uvw_ref = UVW[np.abs(idxs_ref)]

        # Loop over mapping files with nearest neighbouring
        for pathf, mapping in mappings:
            idxs = np.fromiter((int(i) for i in mapping.keys()), dtype=int)
            ms_dir = '/'.join(pathf.split('/')[:-1]).replace("_baseline_mapping", "")
            ms = glob(ms_dir)[0]
            uvw_in = np.memmap(tmpfolder+f'{path.basename(ms)}_uvw.tmp.dat', dtype=np.float32).reshape(-1, 3)[idxs]
            idxs_new = np.array(idxs_ref)[find_closest_index_multi_array(uvw_in[:, :2], uvw_ref[:, :2])]
            new_mapping = dict(zip(map(str, idxs), idxs_new.astype(int).tolist()))
            with open(pathf, 'w') as f:
                json.dump(new_mapping, f)

    except Exception as exc:
        print(f'Baseline {baseline} generated an exception: {exc}')


def process_baseline_int(baseline_indices, baselines, mslist, tmpfolder):
    """Process baselines parallel executor"""

    results = []
    for b_idx in baseline_indices:
        baseline = baselines[b_idx]
        uvw = np.zeros((0, 3))
        time = np.array([])
        row_idxs = []
        for ms_idx, ms in enumerate(sorted(mslist)):
            mappingfolder = tmpfolder+path.basename(ms) + '_baseline_mapping'
            try:
                mapjson = json.load(open(mappingfolder + '/' + '-'.join([str(a) for a in baseline]) + '.json'))
            except FileNotFoundError:
                continue

            row_idxs += list(mapjson.values())
            uvw = np.append(np.memmap(tmpfolder+f'{path.basename(ms)}_uvw.tmp.dat', dtype=np.float32).reshape((-1, 3))[
                [int(i) for i in list(mapjson.keys())]], uvw, axis=0)

            time = np.append(np.memmap(tmpfolder+f'{path.basename(ms)}_time.tmp.dat', dtype=np.float64)[[int(i) for i in list(mapjson.keys())]], time)

        results.append((list(np.unique(np.abs(row_idxs))), uvw, baseline, time))
    return results