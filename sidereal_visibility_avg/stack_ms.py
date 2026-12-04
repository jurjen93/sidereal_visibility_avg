from casacore.tables import table, taql
import numpy as np
from os import path, cpu_count
import sys
import psutil
from scipy.ndimage import gaussian_filter1d
import gc
from time import sleep

from .utils.arrays_and_lists import find_closest_index_list, add_axis
from .utils.mapping import read_mapping
from .utils.ms_info import make_ant_pairs, get_data_arrays
from .utils.printing import print_progress_bar
from .utils.clean import clean_binary_file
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

        uvw, _ = get_data_arrays('UVW', self.T.nrows())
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


    def stack_all(self, column: str = 'DATA', keep_DP3_uvw: bool = False, safe_mem: bool = False, extra_cooldowns: bool = False):
        """
        Stack all MS (weighted average with WEIGHT_SPECTRUM).
        Every input MS is read once (UVW, WEIGHT_SPECTRUM and DATA together), by parallel reader processes.

        :param:
            - column: column name (currently only DATA)
            - keep_DP3_uvw: keep DP3 UVW, no weighted average
            - safe_mem: limit RAM usage
            - extra_cooldowns: sleep 1 minute after each MS
        """

        if column != 'DATA':
            sys.exit("ERROR: Only column 'DATA' allowed (for now)")
        stack_uvw = not keep_DP3_uvw

        with table(path.abspath(self.outname), readonly=False, ack=False) as self.T:
            nrows_out = self.T.nrows()

            # Accumulators (memmap if too large for RAM)
            data_sum, _ = get_data_arrays('DATA', nrows_out, self.freq_len, always_memmap=safe_mem, tmp_folder=self.tmp_folder)
            weight_sum, _ = get_data_arrays('WEIGHT_SPECTRUM', nrows_out, self.freq_len, always_memmap=safe_mem, tmp_folder=self.tmp_folder)
            if stack_uvw:
                uvw_sum = np.zeros((nrows_out, 3), dtype=np.float64)
                uvw_weight = np.zeros((nrows_out, 1), dtype=np.float64)

            # Chunks of all input MS (read in parallel by ChunkReader, accumulated in a fixed order)
            info = {}
            for ms in self.mslist:
                with table(ms + '::SPECTRAL_WINDOW', ack=False) as f:
                    freq_idxs = find_closest_index_list(f.getcol("CHAN_FREQ")[0], self.ref_freqs)
                ref_rows, conjs = read_mapping(self.tmp_folder, ms)
                with table(path.abspath(ms), ack=False) as t:
                    nrows = t.nrows()
                if len(ref_rows) != nrows:
                    sys.exit(f"ERROR: mapping of {ms} does not match number of rows ({len(ref_rows)} != {nrows})")
                print(f"{ms}: {nrows} rows, {int(np.sum(conjs))} with reversed baseline (conjugate DATA, swap XY/YX, negate UVW)")
                info[path.abspath(ms)] = (freq_idxs, ref_rows, conjs, nrows)

            columns = ['WEIGHT_SPECTRUM', column] + (['UVW'] if stack_uvw else [])
            max_chan = max(len(v[0]) for v in info.values())
            total_rows = sum(v[3] for v in info.values())
            chunk_size = self.input_chunk_size(columns, max_chan, total_rows)
            tasks = [(ms, start, min(chunk_size, v[3] - start), len(v[0]))
                     for ms, v in info.items() for start in range(0, v[3], chunk_size)]
            last_task = {task[0]: n for n, task in enumerate(tasks)}
            reader = ChunkReader(tasks, columns, chunk_size, max_chan, n_readers=self.n_readers)
            print(f'\nStacking {len(info)} MS in {len(tasks)} chunks ({reader.n_readers} reader processes)')

            for n, (task, arrays) in enumerate(reader):
                print_progress_bar(n, len(tasks))
                ms, start, nrow, nchan = task
                freq_idxs, ref_rows, conjs, _ = info[ms]
                stack_chunk(data_sum, weight_sum, np.asarray(ref_rows[start:start + nrow]), np.asarray(conjs[start:start + nrow]),
                            freq_idxs, arrays[column], arrays['WEIGHT_SPECTRUM'],
                            uvw_sum=uvw_sum if stack_uvw else None, uvw_weight=uvw_weight if stack_uvw else None,
                            uvw=arrays['UVW'] if stack_uvw else None)
                del arrays

                if last_task[ms] == n:  # finished this MS
                    for arr in (data_sum, weight_sum):
                        if isinstance(arr, np.memmap):
                            arr.flush()
                    if extra_cooldowns:
                        sleep(60)
            print_progress_bar(len(tasks), len(tasks))
            gc.collect()

            # Write output columns
            chunk_size = self.output_chunk_size()
            chunks = range(0, nrows_out, chunk_size)

            if stack_uvw:
                print('\nPut column UVW')
                uvw_weight[uvw_weight == 0] = 1
                uvw_sum /= uvw_weight
                uvw_sum[uvw_sum != uvw_sum] = 0.
                self.T.putcol('UVW', uvw_sum)
                del uvw_sum, uvw_weight

            print('\nPut columns WEIGHT_SPECTRUM, FLAG and DATA')
            for n, startp in enumerate(chunks):
                print_progress_bar(n, len(chunks))
                endp = min(startp + chunk_size, nrows_out)

                # DATA normalised with WEIGHT_SPECTRUM, WEIGHT_SPECTRUM for all correlations, FLAG = (WEIGHT_SPECTRUM == 0)
                data_out, weight_out, flag_out = finalize_chunk(data_sum[startp:endp], weight_sum[startp:endp])
                self.T.putcol('WEIGHT_SPECTRUM', weight_out, startrow=startp, nrow=endp - startp)
                self.T.putcol('FLAG', flag_out, startrow=startp, nrow=endp - startp)
                self.T.putcol(column, data_out, startrow=startp, nrow=endp - startp)
                del data_out, weight_out, flag_out
            print_progress_bar(len(chunks), len(chunks))

            del data_sum, weight_sum
            clean_binary_file(self.tmp_folder + 'data.tmp.dat')
            clean_binary_file(self.tmp_folder + 'weight_spectrum.tmp.dat')

        print("----------\n")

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
