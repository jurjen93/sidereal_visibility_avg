"""
Parallel reading of input MS chunks.

Reading (and Dysco decompression) is the bottleneck of stacking and python-casacore holds the GIL,
so chunks are read by worker processes into shared memory slots, while the main process accumulates.
Chunks are handed to the caller strictly in submission order (deterministic summation order).
"""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from multiprocessing.shared_memory import SharedMemory

import numpy as np
from casacore.tables import table

from .ms_info import channel_maps

COLUMNS = {'WEIGHT_SPECTRUM': np.float32, 'DATA': np.complex64, 'UVW': np.float64}


def _shape(col, nrow, nchan):
    return (nrow, 3) if col == 'UVW' else (nrow, nchan, 4)


_MAPS = {}  # channel maps per MS (frequency BDA), cached per process


def ms_channel_maps(ms):
    """Channel maps of an MS for frequency BDA input (None for a single spectral window), see channel_maps"""

    if ms not in _MAPS:
        _MAPS[ms] = channel_maps(ms)[1]
    return _MAPS[ms]


def read_rows(t, columns, start, nrow, arrays, maps=None):
    """
    Read columns of rows [start, start+nrow) into the given arrays.
    With frequency BDA (maps), rows are read per DATA_DESC_ID and expanded to the finest channel grid
    (input channel copied to the fine channels it covers, WEIGHT_SPECTRUM divided over them).
    """

    if maps is None:
        for col in columns:
            t.getcolnp(col, arrays[col], startrow=start, nrow=nrow)
        return

    ddid = t.getcol('DATA_DESC_ID', startrow=start, nrow=nrow)
    for col in columns:
        if col == 'UVW':
            t.getcolnp(col, arrays[col], startrow=start, nrow=nrow)
            continue
        for dd in np.unique(ddid):
            rows = np.flatnonzero(ddid == dd)
            src, scale = maps[dd]
            sel = t.selectrows(rows + start)
            data = sel.getcol(col)[:, src]
            sel.close()
            if col == 'WEIGHT_SPECTRUM':
                data *= scale[None, :, None]
            arrays[col][rows] = data


def _read_into(t, columns, start, nrow, nchan, arrays):
    """Read columns of rows [start, start+nrow) into the given arrays"""

    read_rows(t, columns, start, nrow, arrays, ms_channel_maps(t.name()))


def _read_chunk_shm(ms, columns, start, nrow, nchan, slot_names):
    """Worker: read chunk into shared memory slot"""

    shms = {col: SharedMemory(name=slot_names[col]) for col in columns}
    try:
        arrays = {col: np.ndarray(_shape(col, nrow, nchan), dtype=COLUMNS[col], buffer=shms[col].buf) for col in columns}
        with table(ms, ack=False, readonly=True) as t:
            _read_into(t, columns, start, nrow, nchan, arrays)
        del arrays
    finally:
        for shm in shms.values():
            shm.close()


class ChunkReader:
    """
    Iterate over chunks of input MS: yields (task, arrays) in the order of tasks.

    :param:
        - tasks: list of (ms, start, nrow, nchan)
        - columns: columns to read (from COLUMNS)
        - max_rows: maximum nrow of a task
        - max_chan: maximum nchan of a task
        - n_readers: number of reader processes (1 --> read in this process)
    """

    def __init__(self, tasks, columns, max_rows, max_chan, n_readers=1):
        self.tasks = tasks
        self.columns = columns
        self.max_rows = max_rows
        self.max_chan = max_chan
        self.n_readers = max(1, min(n_readers, len(tasks)))
        self.slots = []

    @staticmethod
    def bytes_per_row(columns, nchan):
        return sum(np.prod(_shape(col, 1, nchan)) * np.dtype(COLUMNS[col]).itemsize for col in columns)

    def _arrays(self, buffers, nrow, nchan):
        return {col: np.ndarray(_shape(col, nrow, nchan), dtype=COLUMNS[col], buffer=buffers[col]) for col in self.columns}

    def __iter__(self):
        if self.n_readers == 1:
            yield from self._iter_serial()
        else:
            yield from self._iter_parallel()

    def _iter_serial(self):
        buffers = {col: np.empty(int(np.prod(_shape(col, self.max_rows, self.max_chan))), dtype=COLUMNS[col]) for col in self.columns}
        current_ms, t = None, None
        try:
            for task in self.tasks:
                ms, start, nrow, nchan = task
                if ms != current_ms:
                    if t is not None:
                        t.close()
                    t, current_ms = table(ms, ack=False, readonly=True), ms
                arrays = self._arrays({col: buffers[col].data for col in self.columns}, nrow, nchan)
                _read_into(t, self.columns, start, nrow, nchan, arrays)
                yield task, arrays
        finally:
            if t is not None:
                t.close()

    def _iter_parallel(self):
        n_slots = self.n_readers + 1  # one slot extra, so readers continue while the main process accumulates
        try:
            for _ in range(n_slots):
                self.slots.append({col: SharedMemory(create=True, size=int(np.prod(_shape(col, self.max_rows, self.max_chan)))
                                                     * np.dtype(COLUMNS[col]).itemsize) for col in self.columns})
        except OSError as e:
            print(f"WARNING: cannot allocate shared memory ({e}), reading input serially")
            self._release()
            self.n_readers = 1
            yield from self._iter_serial()
            return
        try:
            # fork: workers only use casacore/numpy; the pool is created before any multi-threaded numba call
            with ProcessPoolExecutor(max_workers=self.n_readers, mp_context=get_context('fork')) as executor:
                pending = deque()
                free = deque(range(n_slots))
                task_iter = iter(self.tasks)

                def submit():
                    task = next(task_iter, None)
                    if task is None:
                        return
                    slot = free.popleft()
                    names = {col: self.slots[slot][col].name for col in self.columns}
                    pending.append((task, slot, executor.submit(_read_chunk_shm, task[0], self.columns, task[1], task[2], task[3], names)))

                for _ in range(n_slots):
                    submit()

                while pending:
                    task, slot, future = pending.popleft()
                    future.result()
                    arrays = self._arrays({col: self.slots[slot][col].buf for col in self.columns}, task[2], task[3])
                    yield task, arrays
                    del arrays
                    free.append(slot)
                    submit()
        finally:
            self._release()

    def _release(self):
        for slot in self.slots:
            for shm in slot.values():
                try:
                    shm.close()
                except BufferError:  # array view still referenced somewhere; memory is freed with the process
                    pass
                shm.unlink()
        self.slots = []
