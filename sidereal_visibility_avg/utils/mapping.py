from os import path, makedirs, remove
from shutil import rmtree

import numpy as np
import psutil
from numba import njit
from casacore.tables import table
from scipy.spatial import cKDTree

from .lst import mjd_seconds_to_lst_seconds
from .bda import OutputLayout
from .ms_info import channel_maps
from .reader import read_rows

REF_ROW_FILE = 'ref_row.npy'
CONJ_FILE = 'conj.npy'
UV_FILE = 'uv.npy'  # temporary (only if it does not fit in RAM): oriented input UV, so that step 3 does not read UVW again


def mapping_folder(tmp_folder, ms):
    """Mapping folder for input MS"""

    return path.join(tmp_folder, path.basename(path.normpath(ms)) + '_baseline_mapping')


def baseline_index(ant1, ant2, n_ant):
    """
    Baseline index of (ant1 < ant2) in the order of np.triu_indices(n_ant, k=1)
    """

    ant1 = np.asarray(ant1, dtype=np.int64)
    ant2 = np.asarray(ant2, dtype=np.int64)
    return ant1 * n_ant - ant1 * (ant1 + 1) // 2 + (ant2 - ant1 - 1)


def nearest_index(sorted_ref, values):
    """
    Index of the nearest value in sorted_ref (ascending) for each element of values
    """

    sorted_ref = np.asarray(sorted_ref)
    values = np.asarray(values)
    if len(sorted_ref) == 1:
        return np.zeros(values.shape, dtype=np.int64)
    idx = np.clip(np.searchsorted(sorted_ref, values), 1, len(sorted_ref) - 1)
    left, right = sorted_ref[idx - 1], sorted_ref[idx]
    idx = idx - ((values - left) <= (right - values))
    return idx.astype(np.int64)


@njit(cache=True)
def _update_nearest_in_time(rows, dt, uvw, best_dt, uvw_ref):
    """For every output row, keep the UVW of the input row that is closest in time"""

    for i in range(rows.shape[0]):
        r = rows[i]
        if dt[i] < best_dt[r]:
            best_dt[r] = dt[i]
            uvw_ref[r, 0] = uvw[i, 0]
            uvw_ref[r, 1] = uvw[i, 1]
            uvw_ref[r, 2] = uvw[i, 2]


def swap_cross_pols(arr):
    """Swap XY <-> YX (last axis with 4 correlations), needed for reversed baselines"""

    return arr[..., [0, 2, 1, 3]]


class Mapping:
    """
    Make the mapping from input MS rows to output MS rows

    :param:
        - mslist: input measurement sets
        - outname: output (template) measurement set
        - tmp_folder: folder to store mapping arrays
        - time_lst_offset: offset that converts LST seconds to output TIME
        - ncpu: number of threads for the nearest neighbour search
        - chunk_rows: number of input rows read at once
        - layout: OutputLayout of the template (needed for baseline-dependent averaging; if None a regular grid is assumed)
        - ant_names: output antenna names; with layout, the mapping is made without reading the template
                     (the template main table does not need to exist yet)
    """

    def __init__(self, mslist, outname, tmp_folder, time_lst_offset, ncpu=1, chunk_rows=4_000_000, layout=None, ant_names=None):
        self.mslist = mslist
        self.outname = outname
        self.tmp_folder = tmp_folder
        self.time_lst_offset = time_lst_offset
        self.ncpu = ncpu
        self.chunk_rows = chunk_rows

        if ant_names is not None and layout is not None:
            self.ref_names = list(ant_names)
        else:
            with table(path.join(outname, 'ANTENNA'), ack=False) as ants:
                self.ref_names = list(ants.getcol('NAME'))
        self.n_ant = len(self.ref_names)
        self.n_bl = self.n_ant * (self.n_ant - 1) // 2
        self.name_to_id = {n: i for i, n in enumerate(self.ref_names)}

        if ant_names is not None and layout is not None:
            self.nrows_out = layout.nrows
        else:
            with table(outname, ack=False) as T:
                self.nrows_out = T.nrows()
                if layout is None:
                    # TIME is regular: first n_bl rows have the first time, etc.
                    ref_time = T.getcol('TIME', startrow=0, nrow=self.nrows_out, rowincr=self.n_bl)
                    dt = np.diff(ref_time)[0] if len(ref_time) > 1 else T.getcell('INTERVAL', 0)
                    layout = OutputLayout(ref_time, dt, self.n_ant)
        if layout.keep is not None:
            raise ValueError("Mapping needs the full output layout, not a subset")
        if layout.n_ant != self.n_ant or layout.nrows != self.nrows_out:
            raise ValueError(f"Unexpected output layout: {self.nrows_out} rows and {self.n_ant} antennas in {outname}, "
                             f"layout has {layout.nrows} rows and {layout.n_ant} antennas")
        self.layout = layout
        self.ref_time = layout.ref_time
        # ref_row files: int32 (4 bytes per input row) unless the output has too many rows
        self.row_dtype = np.int32 if self.nrows_out < np.iinfo(np.int32).max else np.int64

    def _antenna_map(self, ms):
        """Map input antenna IDs to output antenna IDs (by name)"""

        with table(path.join(ms, 'ANTENNA'), ack=False) as ants:
            names = ants.getcol('NAME')
        return np.array([self.name_to_id[n] for n in names], dtype=np.int64)

    def _read_chunk(self, t, ant_map, start, nrow):
        """Read chunk of input rows --> output row (LST nearest), conj flag, LST time, oriented UVW"""

        a1 = ant_map[t.getcol('ANTENNA1', startrow=start, nrow=nrow)]
        a2 = ant_map[t.getcol('ANTENNA2', startrow=start, nrow=nrow)]
        conj = a1 > a2
        lo, hi = np.minimum(a1, a2), np.maximum(a1, a2)

        lst = mjd_seconds_to_lst_seconds(t.getcol('TIME', startrow=start, nrow=nrow)) + self.time_lst_offset
        time_idx = nearest_index(self.ref_time, lst)

        auto = lo == hi
        bl = baseline_index(np.where(auto, 0, lo), np.where(auto, 1, hi), self.n_ant)
        ref_row = self.layout.rows(bl, time_idx)
        ref_row[auto] = -1  # no auto-correlations in output

        uvw = t.getcol('UVW', startrow=start, nrow=nrow)
        uvw[conj] *= -1  # orient as output baseline (ANTENNA1 < ANTENNA2)

        return ref_row, conj, lst, uvw

    def make_mapping(self):
        """
        Make mapping:
            1) Map every input row to the output row with the same baseline and nearest LST time.
            2) Output UVW = UVW of the input row that is closest in time (nearest neighbour interpolation).
            3) Re-map every input row to the output row of the same baseline with the nearest UV coordinates.

        :return:
            - output UVW (nrows_out, 3), rows without data are 0
        """

        best_dt = np.full(self.nrows_out, np.inf)
        uvw_ref = np.zeros((self.nrows_out, 3), dtype=np.float64)
        max_uv = 1.0

        # 1+2) LST mapping and nearest-in-time UVW
        uv_in = {}  # oriented input UV per MS: in RAM if it fits, otherwise a temporary file in the mapping folder
        uv_budget = psutil.virtual_memory().available / 4
        for ms in self.mslist:
            print(f'\nMapping: {ms}')
            folder = mapping_folder(self.tmp_folder, ms)
            if path.isdir(folder):
                rmtree(folder)
            makedirs(folder)

            ant_map = self._antenna_map(ms)
            with table(ms, ack=False) as t:
                nrows = t.nrows()
                ref_rows = np.lib.format.open_memmap(path.join(folder, REF_ROW_FILE), mode='w+', dtype=self.row_dtype, shape=(nrows,))
                conjs = np.lib.format.open_memmap(path.join(folder, CONJ_FILE), mode='w+', dtype=bool, shape=(nrows,))
                if nrows * 16 <= uv_budget:
                    uvs = np.empty((nrows, 2), dtype=np.float64)
                    uv_budget -= nrows * 16
                else:
                    uvs = np.lib.format.open_memmap(path.join(folder, UV_FILE), mode='w+', dtype=np.float64, shape=(nrows, 2))
                for start in range(0, nrows, self.chunk_rows):
                    nrow = min(self.chunk_rows, nrows - start)
                    ref_row, conj, lst, uvw = self._read_chunk(t, ant_map, start, nrow)
                    ref_rows[start:start + nrow] = ref_row
                    conjs[start:start + nrow] = conj
                    uvs[start:start + nrow] = uvw[:, :2]
                    valid = ref_row >= 0
                    if valid.any():
                        max_uv = max(max_uv, float(np.nanmax(np.abs(uvw[valid, :2]))))
                    rows = ref_row[valid]
                    dt = np.abs(lst[valid] - self.layout.time_of(rows))
                    _update_nearest_in_time(rows, dt, np.ascontiguousarray(uvw[valid]), best_dt, uvw_ref)
                ref_rows.flush()
                conjs.flush()
                if isinstance(uvs, np.memmap):
                    uvs.flush()
                uv_in[ms] = uvs
                del ref_rows, conjs, uvs

        candidates = np.flatnonzero(np.isfinite(best_dt))  # output rows that receive data
        del best_dt

        # 3) UVW mapping: nearest output UV point of the same baseline.
        # One KD-tree for all baselines: separate baselines with a large offset in a third coordinate.
        print('\nMake final UVW mapping to output dataset')
        cand_uv = uvw_ref[candidates, :2]
        cand_bl = self.layout.baseline_of(candidates).astype(np.float64)
        max_uv = max(max_uv, float(np.nanmax(np.abs(cand_uv))) if len(cand_uv) else 0.0)
        offset = 10.0 * max_uv  # larger than any UV distance within a baseline
        tree = cKDTree(np.c_[cand_uv, cand_bl * offset])

        for ms in self.mslist:
            folder = mapping_folder(self.tmp_folder, ms)
            ref_rows = np.load(path.join(folder, REF_ROW_FILE), mmap_mode='r+')
            uvs = uv_in.pop(ms)  # already oriented as output baseline
            nrows = len(ref_rows)
            for start in range(0, nrows, self.chunk_rows):
                nrow = min(self.chunk_rows, nrows - start)
                ref_row = np.array(ref_rows[start:start + nrow])
                valid = ref_row >= 0
                uv = uvs[start:start + nrow][valid]
                bl = self.layout.baseline_of(ref_row[valid])
                _, k = tree.query(np.c_[uv, bl * offset], workers=self.ncpu)
                new_rows = candidates[k]
                if np.any(self.layout.baseline_of(new_rows) != bl):
                    raise RuntimeError("UVW mapping matched a different baseline (should not happen)")
                ref_row[valid] = new_rows
                ref_rows[start:start + nrow] = ref_row
            ref_rows.flush()
            on_disk = isinstance(uvs, np.memmap)
            del ref_rows, uvs
            if on_disk:
                remove(path.join(folder, UV_FILE))

        return uvw_ref

    def _drop_zero_weight_rows(self, ms, ref_rows):
        """
        Unmap input rows without any weight (all WEIGHT_SPECTRUM == 0, e.g. fully flagged): they add nothing to the
        weighted average, so they should not create output rows. Returns the number of unmapped rows.
        """

        n_drop = 0
        channels, maps = channel_maps(ms)
        nchan = len(channels)
        with table(ms, ack=False) as t:
            chunk = max(1000, 2**28 // (nchan * 4 * 4))  # ~256 MB of weights per read
            weights = np.empty((min(chunk, t.nrows()), nchan, 4), dtype=np.float32)
            for start in range(0, t.nrows(), chunk):
                nrow = min(chunk, t.nrows() - start)
                r = np.array(ref_rows[start:start + nrow])
                read_rows(t, ['WEIGHT_SPECTRUM'], start, nrow, {'WEIGHT_SPECTRUM': weights[:nrow]}, maps)
                no_weight = ~(weights[:nrow] > 0).any(axis=(1, 2))
                drop = no_weight & (r >= 0)
                if drop.any():
                    r[drop] = -1
                    ref_rows[start:start + nrow] = r
                    n_drop += int(drop.sum())
        return n_drop

    def compact(self, drop_zero_weight=True):
        """
        Remove output rows that receive no data: renumber the mapping files to the used rows only.

        :param:
            - drop_zero_weight: also remove output rows that only receive input rows without weight (fully flagged)

        :return:
            - keep: sorted rows of the full layout that receive data (new output row n = keep[n])
        """

        used = np.zeros(self.nrows_out, dtype=bool)
        for ms in self.mslist:
            mode = 'r+' if drop_zero_weight else 'r'
            ref_rows = np.load(path.join(mapping_folder(self.tmp_folder, ms), REF_ROW_FILE), mmap_mode=mode)
            if drop_zero_weight:
                n_drop = self._drop_zero_weight_rows(ms, ref_rows)
                ref_rows.flush()
                print(f"{ms}: {n_drop} input rows without weight (fully flagged) are not mapped")
            for start in range(0, len(ref_rows), self.chunk_rows):
                r = np.asarray(ref_rows[start:start + self.chunk_rows])
                used[r[r >= 0]] = True
            del ref_rows
        keep = np.flatnonzero(used)
        del used

        new_index = np.full(self.nrows_out, -1, dtype=np.int64)
        new_index[keep] = np.arange(len(keep), dtype=np.int64)
        for ms in self.mslist:
            ref_rows = np.load(path.join(mapping_folder(self.tmp_folder, ms), REF_ROW_FILE), mmap_mode='r+')
            for start in range(0, len(ref_rows), self.chunk_rows):
                r = np.array(ref_rows[start:start + self.chunk_rows])
                valid = r >= 0
                r[valid] = new_index[r[valid]]
                ref_rows[start:start + self.chunk_rows] = r
            ref_rows.flush()
            del ref_rows

        print(f"Remove output rows without data: {self.nrows_out} --> {len(keep)} rows")
        return keep


def read_mapping(tmp_folder, ms):
    """
    Read mapping of input MS

    :return:
        - ref_row: output row for each input row (-1 if not used), memory mapped
        - conj: reversed baseline flag for each input row, memory mapped
    """

    folder = mapping_folder(tmp_folder, ms)
    return (np.load(path.join(folder, REF_ROW_FILE), mmap_mode='r'),
            np.load(path.join(folder, CONJ_FILE), mmap_mode='r'))
