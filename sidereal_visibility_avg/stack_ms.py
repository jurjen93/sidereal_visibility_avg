from casacore.tables import table, taql
import numpy as np
from os import path
import sys
import psutil
from scipy.ndimage import gaussian_filter1d
import gc
from time import sleep

from .utils.arrays_and_lists import find_closest_index_list, add_axis
from .utils.mapping import read_mapping, swap_cross_pols
from .utils.ms_info import make_ant_pairs, get_data_arrays
from .utils.printing import print_progress_bar
from .utils.clean import clean_binary_file
from .utils.parallel import scatter_add


class Stack:
    """
    Stack measurement sets in template sva_output.ms
    """
    def __init__(self, msin: list = None, outname: str = 'sva_output.ms', chunkmem: float = 1., tmp_folder: str = '.'):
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
        Every input MS is read once (UVW, WEIGHT_SPECTRUM and DATA together).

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

            for ms in self.mslist:
                print(f'\nStack :: {ms}')

                with table(ms + '::SPECTRAL_WINDOW', ack=False) as f:
                    freq_idxs = find_closest_index_list(f.getcol("CHAN_FREQ")[0], self.ref_freqs)

                ref_rows, conjs = read_mapping(self.tmp_folder, ms)
                print(f"{int(np.sum(conjs))} rows with reversed baseline (conjugate DATA, swap XY/YX, negate UVW)")

                with table(path.abspath(ms), ack=False, readonly=True) as t:
                    nrows = t.nrows()
                    if len(ref_rows) != nrows:
                        sys.exit(f"ERROR: mapping of {ms} does not match number of rows ({len(ref_rows)} != {nrows})")
                    chunk_size = min(self.input_chunk_size(len(freq_idxs)), nrows)
                    chunks = range(0, nrows, chunk_size)
                    print(f'Stacking in {len(chunks)} chunks')

                    # Reused read buffers (getcolnp fills an existing array: no allocation + copy per chunk)
                    weights_buf = np.empty((chunk_size, len(freq_idxs), 4), dtype=np.float32)
                    data_buf = np.empty((chunk_size, len(freq_idxs), 4), dtype=np.complex64)

                    for n, start in enumerate(chunks):
                        print_progress_bar(n, len(chunks))
                        nrow = min(chunk_size, nrows - start)

                        ref_row = np.asarray(ref_rows[start:start + nrow])
                        conj = np.asarray(conjs[start:start + nrow])
                        valid = ref_row >= 0
                        all_valid = valid.all()
                        if not all_valid:
                            ref_row, conj = ref_row[valid], conj[valid]

                        weights, data = weights_buf[:nrow], data_buf[:nrow]
                        t.getcolnp('WEIGHT_SPECTRUM', weights, startrow=start, nrow=nrow)
                        t.getcolnp(column, data, startrow=start, nrow=nrow)
                        if not all_valid:
                            weights, data = weights[valid], data[valid]

                        # Reversed baselines: V_ba = conj(V_ab) with XY <-> YX
                        if conj.any():
                            data[conj] = np.conjugate(swap_cross_pols(data[conj]))
                            weights[conj] = swap_cross_pols(weights[conj])

                        # Weighted sums (NaN data counts as 0); weights are the same for all polarisations
                        scatter_add(data_sum, ref_row, data, weights=weights, freq=freq_idxs, nan_to_zero=True)
                        scatter_add(weight_sum, ref_row, np.ascontiguousarray(weights[..., 0]), freq=freq_idxs)

                        if stack_uvw:
                            uvw = t.getcol('UVW', startrow=start, nrow=nrow)
                            if not all_valid:
                                uvw = uvw[valid]
                            uvw[conj] *= -1
                            w = np.nanmean(weights[..., 0], axis=1).astype(np.float64)[:, None]
                            scatter_add(uvw_weight, ref_row, w)
                            scatter_add(uvw_sum, ref_row, uvw, weights=np.repeat(w, 3, axis=1))

                        del data, weights

                    del weights_buf, data_buf
                    print_progress_bar(len(chunks), len(chunks))

                gc.collect()
                for arr in (data_sum, weight_sum):
                    if isinstance(arr, np.memmap):
                        arr.flush()
                if extra_cooldowns:
                    sleep(60)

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

                weights = np.asarray(weight_sum[startp:endp])
                weights4 = add_axis(weights, 4)
                self.T.putcol('WEIGHT_SPECTRUM', weights4, startrow=startp, nrow=endp - startp)
                # FLAG = (WEIGHT_SPECTRUM == 0)
                self.T.putcol('FLAG', weights4 == 0, startrow=startp, nrow=endp - startp)
                del weights4

                # Normalise DATA with WEIGHT_SPECTRUM (for rows with any weight > 0)
                subdat = np.array(data_sum[startp:endp])
                subdat[subdat == 0] = np.nan
                has_weight = np.any(weights > 0, axis=1)
                with np.errstate(divide='ignore', invalid='ignore'):
                    subdat[has_weight] = subdat[has_weight] / weights[has_weight][..., None]
                self.T.putcol(column, subdat, startrow=startp, nrow=endp - startp)
            print_progress_bar(len(chunks), len(chunks))

            del data_sum, weight_sum
            clean_binary_file(self.tmp_folder + 'data.tmp.dat')
            clean_binary_file(self.tmp_folder + 'weight_spectrum.tmp.dat')

        print("----------\n")

    def input_chunk_size(self, nchan):
        """Number of input rows per chunk: DATA + WEIGHT_SPECTRUM (+ copies) should fit in a quarter of the available RAM"""

        bytes_per_row = nchan * 4 * (8 + 4) * 3 + 64
        return max(int(psutil.virtual_memory().available / self.chunkmem / 4 // bytes_per_row), 1000)

    def output_chunk_size(self):
        """Number of output rows per chunk when writing"""

        bytes_per_row = self.freq_len * 4 * (8 + 4 + 1) * 3
        return max(int(psutil.virtual_memory().available / self.chunkmem / 4 // bytes_per_row), 1000)
