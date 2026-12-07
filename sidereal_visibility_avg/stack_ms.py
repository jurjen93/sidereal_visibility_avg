from casacore.tables import table, taql
import numpy as np
from os import path, cpu_count
import sys
import psutil
from scipy.ndimage import gaussian_filter1d
import gc

from .utils.arrays_and_lists import find_closest_index_list, add_axis
from .utils.mapping import read_mapping
from .utils.ms_info import make_ant_pairs, get_data_arrays, channel_maps
from .utils.printing import print_progress_bar
from .utils.parallel import stack_chunk, finalize_chunk
from .utils.reader import ChunkReader


class Stack:
    """
    Stack measurement sets in template sva_output.ms
    """
    def __init__(self, msin: list = None, outname: str = 'sva_output.ms', chunkmem: float = 1., tmp_folder: str = '.', ncpu: int = None):
        if not path.exists(outname):
            sys.exit(f"ERROR: Template {outname} has not been created or is deleted")
        print("\n\n==== Start stacking ====\n")
        self.template = table(outname, readonly=False, ack=False)
        self.mslist = msin
        self.outname = outname
        self.flag = False

        # Freq
        F = table(self.outname+'::SPECTRAL_WINDOW', ack=False)
        self.ref_freqs = F.getcol("CHAN_FREQ")[0]
        self.freq_len = self.ref_freqs.__len__()
        F.close()

        # Memory and chunk size
        self.chunkmem = chunkmem

        # Number of processes reading input MS in parallel (reading/decompressing is the bottleneck)
        ncpu = ncpu or max(cpu_count() - 1, 1)
        self.n_readers = max(1, min(ncpu // 2, 16))

        self.tmp_folder = tmp_folder
        if self.tmp_folder[-1]!='/':
            self.tmp_folder+='/'

    def smooth_uvw(self):
        """
        Smooth UVW values (EXPERIMENTAL, CURRENTLY NOT USED)
        """

        uvw, _ = get_data_arrays('UVW', self.T.nrows(), tmp_folder=self.tmp_folder)
        uvw[:] = self.T.getcol("UVW")
        time = self.T.getcol("TIME")

        ants = table(self.outname + "::ANTENNA", ack=False)
        baselines = np.c_[make_ant_pairs(ants.nrows(), 1)]
        ants.close()

        # Output rows that receive data
        ref_rows = np.concatenate([np.asarray(read_mapping(self.tmp_folder, ms)[0]) for ms in self.mslist])
        ref_rows = np.unique(ref_rows[ref_rows >= 0])

        print('Smooth UVW')
        for idx_b, baseline in enumerate(baselines):
            print_progress_bar(idx_b, len(baselines))
            idxs = ref_rows[ref_rows % len(baselines) == idx_b]
            sorted_indices = np.argsort(time[idxs])
            for i in range(3):
                uvw[np.array(idxs)[sorted_indices], i] = gaussian_filter1d(uvw[np.array(idxs)[sorted_indices], i], sigma=2)

        self.T.putcol('UVW', uvw)


    def stack_all(self, column: str = 'DATA', low_memory: bool = False, max_block_rows: int = None):
        """
        Stack all MS (weighted average with WEIGHT_SPECTRUM).
        The output sums are kept in RAM. If they do not fit, the output is made in blocks of output rows: for each block
        only the input rows that map into it are read (input and output are time ordered, so in practice every input
        row is read about once). Output rows with a long averaging interval (BDA: short baselines) receive input from
        a large part of the observation: their sums stay in RAM during all blocks, so that they do not widen the input
        ranges of every block. Nothing is written to the temporary folder.

        :param:
            - column: column name (currently only DATA)
            - low_memory: limit RAM usage (smaller output blocks)
            - max_block_rows: maximum number of output rows per block (for testing; default from available RAM)
        """

        if column != 'DATA':
            sys.exit("ERROR: Only column 'DATA' allowed (for now)")

        with table(path.abspath(self.outname), readonly=False, ack=False) as self.T:
            nrows_out = self.T.nrows()

            # Mapping of all input MS
            info = {}
            for ms in self.mslist:
                # (input with frequency BDA is expanded to its finest channel grid when reading, see utils/reader.py)
                freq_idxs = find_closest_index_list(channel_maps(ms)[0], self.ref_freqs)
                ref_rows, conjs = read_mapping(self.tmp_folder, ms)
                with table(path.abspath(ms), ack=False) as t:
                    nrows = t.nrows()
                if len(ref_rows) != nrows:
                    sys.exit(f"ERROR: mapping of {ms} does not match number of rows ({len(ref_rows)} != {nrows})")
                print(f"{ms}: {nrows} rows, {int(np.sum(conjs))} with reversed baseline (conjugate DATA, swap XY/YX, negate UVW)")
                info[path.abspath(ms)] = (freq_idxs, ref_rows, conjs, nrows)

            columns = ['WEIGHT_SPECTRUM', column, 'UVW']
            max_chan = max(len(v[0]) for v in info.values())
            total_rows = sum(v[3] for v in info.values())
            chunk_size = self.input_chunk_size(columns, max_chan, total_rows)

            # Output blocks: sums (DATA, WEIGHT_SPECTRUM, UVW) in at most half of the available RAM
            block_rows = self.output_block_size(low_memory)
            if max_block_rows is not None:
                block_rows = min(block_rows, max_block_rows)

            if block_rows >= nrows_out:  # everything in RAM: read every input MS once
                sums = _Sums(nrows_out, self.freq_len)
                tasks = [(ms, s, min(chunk_size, v[3] - s), len(v[0])) for ms, v in info.items() for s in range(0, v[3], chunk_size)]
                self._run_tasks(tasks, info, columns, chunk_size, max_chan,
                                lambda ms, start, rows, conj, arrays: sums.add(rows, conj, info[ms][0], arrays, column))
                sums.write(self.T, 0, column, self.output_chunk_size())
            else:
                self._stack_blocks(info, column, columns, chunk_size, max_chan, block_rows)

        print("----------\n")

    def _stack_blocks(self, info, column, columns, chunk_size, max_chan, block_rows):
        """Stack in blocks of output rows (see stack_all)"""

        nrows_out = self.T.nrows()
        n_blocks = -(-nrows_out // block_rows)

        # Output rows with an interval longer than a quarter of the time span of a block stay in RAM ('wide' rows)
        interval = self.T.getcol('INTERVAL')
        time = self.T.getcol('TIME')
        block_span = (time.max() - time.min()) / n_blocks
        wide_rows = np.flatnonzero(interval > block_span / 4)
        del interval, time
        wide_index = np.full(nrows_out, -1, dtype=np.int32 if nrows_out < np.iinfo(np.int32).max else np.int64)
        wide_index[wide_rows] = np.arange(len(wide_rows))
        wide = _Sums(len(wide_rows), self.freq_len)
        done = {ms: np.zeros(v[3], dtype=bool) for ms, v in info.items()}  # input rows already added to the wide sums

        # Make room in RAM for the wide sums
        block_rows = max(block_rows - len(wide_rows), 1000)
        blocks = [(lo, min(lo + block_rows, nrows_out)) for lo in range(0, nrows_out, block_rows)]
        print(f"\nOutput sums do not fit in RAM: stack in {len(blocks)} blocks of at most {block_rows} output rows "
              f"({len(wide_rows)} output rows with a long interval are kept in RAM during all blocks)")

        def add_wide(ms, start, rows, conj, arrays):
            w = wide_index[np.maximum(rows, 0)].astype(np.int64)
            new = (rows >= 0) & (w >= 0) & ~done[ms][start:start + len(rows)]
            if new.any():
                w[~new] = -1
                wide.add(w, conj, info[ms][0], arrays, column)
                done[ms][start:start + len(rows)] |= new

        for lo, hi in blocks:
            print(f"\n---- Output rows {lo}-{hi} ----")
            sums = _Sums(hi - lo, self.freq_len)
            tasks = []
            for ms, (freq_idxs, ref_rows, _, _) in info.items():
                ranges = self._ranges(ref_rows, lambda r, s: (r >= lo) & (r < hi) & (wide_index[np.maximum(r, 0)] < 0),
                                      chunk_size, max_gap=chunk_size)
                tasks += [(ms, s, e - s, len(freq_idxs)) for s, e in ranges]

            def add(ms, start, rows, conj, arrays):
                block = rows.copy()
                block[(rows < lo) | (rows >= hi)] = lo - 1  # not in this block (or not mapped) --> -1 after shift
                block -= lo
                sums.add(block, conj, info[ms][0], arrays, column)
                add_wide(ms, start, rows, conj, arrays)

            self._run_tasks(tasks, info, columns, chunk_size, max_chan, add)
            sums.write(self.T, lo, column, self.output_chunk_size())  # wide rows are overwritten at the end
            del sums
            gc.collect()

        # Input rows of wide output rows that were not read for any block
        tasks = []
        for ms, (freq_idxs, ref_rows, _, _) in info.items():
            ranges = self._ranges(ref_rows, lambda r, s: (r >= 0) & (wide_index[np.maximum(r, 0)] >= 0) & ~done[ms][s:s + len(r)],
                                  chunk_size, max_gap=chunk_size)
            tasks += [(ms, s, e - s, len(freq_idxs)) for s, e in ranges]
        if tasks:
            print("\n---- Remaining input of output rows with a long interval ----")
            self._run_tasks(tasks, info, columns, chunk_size, max_chan, add_wide)

        if len(wide_rows):
            print(f"\nWrite {len(wide_rows)} output rows with a long interval")
            sel = self.T.selectrows(wide_rows)
            wide.write(sel, 0, column, self.output_chunk_size())
            sel.close()

    @staticmethod
    def _ranges(ref_rows, select, chunk_size, max_gap):
        """
        Ranges [start, end) of input rows that contain all selected input rows (select(ref_rows_chunk, offset) --> bool).
        Ranges are split at gaps larger than max_gap rows (e.g. when the mapping is not monotonic) and in pieces of chunk_size.
        """

        idx = []
        step = 10_000_000
        for s in range(0, len(ref_rows), step):
            r = np.asarray(ref_rows[s:s + step])
            idx.append(np.flatnonzero(select(r, s)) + s)
        idx = np.concatenate(idx)
        if len(idx) == 0:
            return []
        breaks = np.flatnonzero(np.diff(idx) > max_gap)
        starts = np.r_[idx[0], idx[breaks + 1]]
        ends = np.r_[idx[breaks], idx[-1]] + 1
        return [(a, min(a + chunk_size, e)) for s, e in zip(starts, ends) for a in range(s, e, chunk_size)]

    def _run_tasks(self, tasks, info, columns, chunk_size, max_chan, add):
        """Read input chunks (in parallel, handed over in a fixed order) and call add(ms, start, rows, conj, arrays)"""

        if len(tasks) == 0:
            print("No input rows to read")
            return
        reader = ChunkReader(tasks, columns, chunk_size, max_chan, n_readers=self.n_readers)
        print(f'\nStacking {len(info)} MS in {len(tasks)} chunks, {sum(task[2] for task in tasks)} input rows '
              f'({reader.n_readers} reader processes)')
        for n, (task, arrays) in enumerate(reader):
            print_progress_bar(n, len(tasks))
            ms, start, nrow, _ = task
            _, ref_rows, conjs, _ = info[ms]
            add(ms, start, np.asarray(ref_rows[start:start + nrow]).astype(np.int64), np.asarray(conjs[start:start + nrow]), arrays)
            del arrays
        print_progress_bar(len(tasks), len(tasks))

    def output_block_size(self, low_memory=False):
        """
        Number of output rows per block: the output sums (DATA, WEIGHT_SPECTRUM, UVW) should fit in half of the available
        RAM (an eighth with low_memory), next to the input read buffers (a quarter, see input_chunk_size)
        """

        bytes_per_row = self.freq_len * (8 * 4 + 4) + 4 * 8
        fraction = 8 if low_memory else 2
        return max(int(psutil.virtual_memory().available / self.chunkmem / fraction // bytes_per_row), 1000)

    def input_chunk_size(self, columns, nchan, total_rows):
        """
        Number of input rows per chunk: all read buffers (one per reader + 1) should fit in a quarter of the available RAM,
        and there should be enough chunks to keep all readers busy
        """

        n_slots = self.n_readers + 1 if self.n_readers > 1 else 1
        bytes_per_row = ChunkReader.bytes_per_row(columns, nchan) + nchan * 8 + 64
        size = int(psutil.virtual_memory().available / self.chunkmem / 4 // (n_slots * bytes_per_row))
        if self.n_readers > 1:
            size = min(size, -(-total_rows // (2 * self.n_readers)))
        return max(size, 1000)

    def output_chunk_size(self):
        """Number of output rows per chunk when writing"""

        bytes_per_row = self.freq_len * 4 * (8 + 4 + 1) * 3
        return max(int(psutil.virtual_memory().available / self.chunkmem / 4 // bytes_per_row), 1000)


class _Sums:
    """Weighted sums of DATA, WEIGHT_SPECTRUM and UVW for a set of output rows (in RAM)"""

    def __init__(self, nrows, nchan):
        self.data = np.zeros((nrows, nchan, 4), dtype=np.complex64)
        self.weight = np.zeros((nrows, nchan), dtype=np.float32)
        self.uvw = np.zeros((nrows, 3), dtype=np.float64)
        self.uvw_weight = np.zeros((nrows, 1), dtype=np.float64)

    def add(self, rows, conj, freq_idxs, arrays, column):
        """Add input chunk; rows are indices in these sums (-1: skip)"""

        stack_chunk(self.data, self.weight, rows, conj, freq_idxs, arrays[column], arrays['WEIGHT_SPECTRUM'],
                    uvw_sum=self.uvw, uvw_weight=self.uvw_weight, uvw=arrays['UVW'])

    def write(self, T, startrow, column, chunk):
        """Write normalised UVW, WEIGHT_SPECTRUM, FLAG and DATA to rows startrow:startrow+nrows of table T"""

        nrows = len(self.weight)
        print('\nPut column UVW')
        self.uvw_weight[self.uvw_weight == 0] = 1
        self.uvw /= self.uvw_weight
        self.uvw[self.uvw != self.uvw] = 0.
        T.putcol('UVW', self.uvw, startrow=startrow, nrow=nrows)

        print('\nPut columns WEIGHT_SPECTRUM, FLAG and DATA')
        chunks = range(0, nrows, chunk)
        for n, startp in enumerate(chunks):
            print_progress_bar(n, len(chunks))
            endp = min(startp + chunk, nrows)

            # DATA normalised with WEIGHT_SPECTRUM, WEIGHT_SPECTRUM for all correlations, FLAG = (WEIGHT_SPECTRUM == 0)
            data_out, weight_out, flag_out = finalize_chunk(self.data[startp:endp], self.weight[startp:endp])
            T.putcol('WEIGHT_SPECTRUM', weight_out, startrow=startrow + startp, nrow=endp - startp)
            T.putcol('FLAG', flag_out, startrow=startrow + startp, nrow=endp - startp)
            T.putcol(column, data_out, startrow=startrow + startp, nrow=endp - startp)
            del data_out, weight_out, flag_out
        print_progress_bar(len(chunks), len(chunks))
