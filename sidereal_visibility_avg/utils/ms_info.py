import gc
import psutil
import numpy as np
from sys import exit

from casacore.tables import table
from .lst import mjd_seconds_to_lst_seconds_single


def same_phasedir(mslist: list = None):
    """
    Have MS same phase center?

    :param:
        - mslist: measurement set list
    """

    for n, ms in enumerate(mslist):
        t = table(ms+'::FIELD', ack=False)
        if n==0:
            phasedir = t.getcol("PHASE_DIR").round(4)
        else:
            if not np.all(phasedir == t.getcol("PHASE_DIR").round(4)):
                exit("MS do not have the same phase center, check "+ms)


def get_ms_content(ms):
    """
    Get MS content with speed optimizations.
    """

    with table(ms, ack=False) as T, \
         table(ms+"::SPECTRAL_WINDOW", ack=False) as F, \
         table(ms+"::ANTENNA", ack=False) as A, \
         table(ms+"::LOFAR_ANTENNA_FIELD", ack=False) as L, \
         table(ms+"::LOFAR_STATION", ack=False) as S:

        # Get LOFAR antenna info
        lofar_stations = np.column_stack((S.getcol("NAME"), S.getcol("CLOCK_ID"))).tolist()

        # Retrieve relevant columns from ANTENNA and LOFAR_ANTENNA_FIELD tables
        antenna_cols = [
            A.getcol("NAME"), A.getcol("POSITION"), A.getcol("DISH_DIAMETER"),
            A.getcol("LOFAR_STATION_ID"), A.getcol("LOFAR_PHASE_REFERENCE"),
            L.getcol("NAME"), L.getcol("COORDINATE_AXES"), L.getcol("TILE_ELEMENT_OFFSET")
        ]
        stations = list(zip(*antenna_cols))

        # Read channel frequencies (finest grid if the input has frequency BDA) and calculate delta frequency
        channels, maps = channel_maps(ms)
        dfreq = np.diff(channels)[0]  # Assuming uniform spacing
        if maps is not None:
            print(f'{ms} has baseline-dependent averaging in frequency: {len(maps)} spectral windows, '
                  f'expanded to {len(channels)} channels')

        # Get unique and sorted times to calculate total time and delta time
        time = np.unique(T.getcol("TIME"))
        if len(time) > 1:
            total_time_seconds = time[-1] - time[0]
            dt = np.min(np.diff(time))
        else:
            total_time_seconds = 0
            dt = 0

        # Time BDA input: INTERVAL differs per baseline and window centres are not on a regular grid
        bda_intervals = input_bda_intervals(T, A.getcol("NAME"))
        if bda_intervals is not None:
            dt = T.getcol("INTERVAL").min()  # base time resolution
            print(f'{ms} has baseline-dependent averaging in time: intervals {dt:.2f}-{max(bda_intervals.values()):.2f} s')

        # Convert time to LST in one call
        time_lst = mjd_seconds_to_lst_seconds_single(time)
        time_min_lst, time_max_lst = time_lst.min(), time_lst.max()

    print(f'\nCONTENT from {ms}\n'
          '----------\n'
          f'Stations: {", ".join([s[0] for s in lofar_stations])}\n'
          f'Number of channels: {len(channels)}\n'
          f'Channel width: {dfreq} Hz\n'
          f'Total time: {round(total_time_seconds / 3600, 2)} hrs\n'
          f'Delta time: {dt} seconds\n'
          f'----------')

    return {
        'stations': stations,
        'lofar_stations': lofar_stations,
        'channels': channels,
        'dfreq': dfreq,
        'total_time_seconds': total_time_seconds,
        'dt': dt,
        'time_min_lst': time_min_lst,
        'time_max_lst': time_max_lst,
        'bda_intervals': bda_intervals
    }


def channel_maps(ms):
    """
    Channels of an MS, also with frequency BDA (DP3 writes one spectral window per number of channels, all covering the
    same band). Data with frequency BDA is expanded to the finest channel grid: every input channel is copied to the
    fine channels it covers, with its weight divided over them (total weight and weighted data are conserved).

    :return:
        - channels: channel frequencies (finest spectral window)
        - maps: None for a single spectral window, otherwise {DATA_DESC_ID: (src, scale)}: fine channel j gets input
                channel src[j] with weight factor scale[j]
    """

    with table(ms + '::SPECTRAL_WINDOW', ack=False) as F, table(ms + '::DATA_DESCRIPTION', ack=False) as D:
        freqs = [np.asarray(F.getcell('CHAN_FREQ', i)) for i in range(F.nrows())]
        widths = [np.abs(np.asarray(F.getcell('CHAN_WIDTH', i))) for i in range(F.nrows())]
        dd_spw = D.getcol('SPECTRAL_WINDOW_ID')
    if len(freqs) == 1:
        return freqs[0], None

    fine = int(np.argmax([len(f) for f in freqs]))
    fine_freq, fine_width = freqs[fine], widths[fine]
    if not np.allclose(fine_width, fine_width[0], rtol=1e-6):
        exit(f"ERROR: {ms} has multiple spectral windows, but none with a regular channel grid")
    band = (fine_freq[0] - fine_width[0] / 2, fine_freq[-1] + fine_width[-1] / 2)

    maps = {}
    for dd, spw in enumerate(dd_spw):
        f, w = freqs[spw], widths[spw]
        if abs(f[0] - w[0] / 2 - band[0]) > fine_width[0] / 2 or abs(f[-1] + w[-1] / 2 - band[1]) > fine_width[0] / 2:
            exit(f"ERROR: {ms} has multiple spectral windows with different bands (only frequency BDA is supported)")
        src = np.clip(np.searchsorted(f + w / 2, fine_freq, side='right'), 0, len(f) - 1)  # input channel covering fine channel
        count = np.bincount(src, minlength=len(f))
        if np.any(count == 0):
            exit(f"ERROR: {ms}: spectral window {spw} has channels narrower than the finest channel grid")
        maps[dd] = (src.astype(np.int64), (1.0 / count[src]).astype(np.float32))
    return fine_freq, maps


def input_bda_intervals(T, names):
    """
    Averaging interval per baseline of an MS with baseline-dependent averaging in time

    :param:
        - T: main table
        - names: antenna names

    :return: None if INTERVAL is the same for all rows, otherwise {(name1, name2): maximum INTERVAL} (names sorted)
    """

    interval = T.getcol("INTERVAL")
    if len(interval) == 0 or interval.max() <= 1.001 * interval.min():
        return None
    n = len(names)
    key = T.getcol("ANTENNA1").astype(np.int64) * n + T.getcol("ANTENNA2")
    keys, inverse = np.unique(key, return_inverse=True)
    max_interval = np.zeros(len(keys))
    np.maximum.at(max_interval, inverse, interval)
    out = {}
    for k, v in zip(keys, max_interval):
        a1, a2 = names[k // n], names[k % n]
        if a1 != a2:
            out[tuple(sorted((a1, a2)))] = float(v)
    return out


def get_station_id(ms):
    """
    Get station with corresponding id number

    :param:
        - ms: measurement set

    :return:
        - antenna names, IDs
    """

    t = table(ms+'::ANTENNA', ack=False)
    ants = t.getcol("NAME")
    t.close()

    t = table(ms+'::FEED', ack=False)
    ids = t.getcol("ANTENNA_ID")
    t.close()

    return ants, ids


def unique_station_list(station_list):
    """
    Filters a list of stations only based on first element

    :param:
        - station_list: Stations to be filtered.

    :return:
        - filtered list of stations
    """

    unique_dict = {}
    for item in station_list:
        if item[0] not in unique_dict:
            unique_dict[item[0]] = item
    return list(unique_dict.values())


def n_baselines(n_antennas: int = None):
    """
    Return number of baselines

    :param:
        - n_antennas: number of antennas

    :return: number of baselines
    """

    return n_antennas * (n_antennas - 1) // 2


def make_ant_pairs(n_ant, n_time):
    """
    Generate ANTENNA1 and ANTENNA2 arrays for an array with M antennas over N time slots.

    :param:
        - n_ant: Number of antennas in the array.
        - n_int: Number of time slots.

    :return:
        - ANTENNA1
        - ANTENNA2
    """

    # Generate all unique pairs of antennas for one time slot
    # (same order as [(i, j) for i in range(n_ant) for j in range(i + 1, n_ant)])
    ant1, ant2 = np.triu_indices(n_ant, k=1)

    # Expand the pairs across n_time time slots
    antenna1 = np.tile(ant1, n_time)
    antenna2 = np.tile(ant2, n_time)

    return antenna1, antenna2


def get_data_arrays(column: str = 'DATA', nrows: int = None, freq_len: int = None, always_memmap: bool = None, tmp_folder: str = '.'):
    """
    Get data arrays (new data and weights)

    :param:
        - column: column name (DATA, WEIGHT_SPECTRUM, WEIGHT, OR UVW)
        - nrows: number of rows
        - freq_len: frequency axis length
        - always_memmap: if concerned about RAM, always use memmaps for DATA and WEIGHT_SPECTRUM
        - tmp_folder: temporary storage folder

    :return:
        - new_data: new data array (empty array with correct shape)
        - weights: weights corresponding to new data array (empty array with correct shape)
    """

    if tmp_folder[-1] != '/':
        tmp_folder += '/'

    tmpfilename = tmp_folder+column.lower() + '.tmp.dat'
    tmpfilename_weights = tmp_folder+column.lower() + '_weights.tmp.dat'

    if column in ['UVW']:
        weights_shape = (nrows, 3)
        weights_dtype = np.float32
        weights_size = np.prod(weights_shape) * np.dtype(weights_dtype).itemsize
        available_memory = psutil.virtual_memory().available

        if weights_size > available_memory / 2:
            weights = np.memmap(tmpfilename_weights, dtype=weights_dtype, mode='w+', shape=weights_shape)
        else:
            weights = np.zeros(weights_shape, dtype=weights_dtype)

        weights[:] = 0
    else:
        weights = None

    if column == 'DATA':
        shape, dtp = (nrows, freq_len, 4), np.complex64

    elif column == 'WEIGHT_SPECTRUM' or column=='WEIGHT':
        shape, dtp = (nrows, freq_len), np.float32

    elif column == 'UVW':
        shape, dtp = (nrows, 3), np.float32

    else:
        exit("ERROR: Use only DATA, WEIGHT_SPECTRUM, WEIGHT, or UVW")

    data_size = np.prod(shape) * np.dtype(dtp).itemsize
    available_memory = psutil.virtual_memory().available

    if data_size > available_memory / 2 or always_memmap:
        if always_memmap:
            print(f'\n--safe_memory requested, because concerned about RAM? --> Use memmap for {column}')
        else:
            print(f"\n{column}_size ({data_size}) > Available Memory ({available_memory//2}) --> Use memmap")
        new_data = np.memmap(tmpfilename, dtype=dtp, mode='w+', shape=shape)
    else:
        print(f"\n{column}_size ({data_size}) < Available Memory ({available_memory//2}) --> Load data in RAM")
        new_data = np.zeros(shape, dtype=dtp)

    return new_data, weights


def process_ms(ms):
    """Process MS content in parallel (using separate processes)"""

    mscontent = get_ms_content(ms)
    stations, lofar_stations, channels, dfreq, total_time_seconds, dt, min_t, max_t, bda_intervals = mscontent.values()
    return stations, lofar_stations, channels, dfreq, dt, min_t, max_t, bda_intervals