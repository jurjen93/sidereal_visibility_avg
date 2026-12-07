from casacore.tables import table, default_ms, taql
import numpy as np
from os import path, makedirs, cpu_count, environ, stat
import sys
from shutil import rmtree, disk_usage
from concurrent.futures import ProcessPoolExecutor
import gc

from .utils.mapping import Mapping
from .utils.dysco import compress
from .utils.file_handling import check_folder_exists
from .utils.ms_info import same_phasedir, unique_station_list, process_ms
from .utils.lst import mjd_seconds_to_lst_seconds_single
from .utils.bda import OutputLayout, baseline_lengths, bda_factors


class Template:
    """
    Make template measurement set based on input measurement sets
    :param:
        - msin: List of input MS
        - outname: Output name for MS
        - tmp_folder: Directory to store temporary files (mapping, .dat files etc.), such as a local scratch or RAM disk
        - ncpu: Number of cpus
    """

    def __init__(self, msin: list = None, outname: str = 'sva_output.ms', tmp_folder: str = '.', ncpu: int = None):
        if type(msin)!=list:
            sys.exit("ERROR: input needs to be a list of MS.")
        self.mslist = msin
        self.outname = outname  # where the output MS is made (can become a working copy, see use_ms_folder)
        self.final_outname = outname

        # Time offset to sidereal day from output MS
        self._time_lst_offset = None
        self.tmp_folder = tmp_folder
        if self.tmp_folder[-1]!='/':
            self.tmp_folder+='/'

        if ncpu is None:
            self.ncpu = int(environ.get("SLURM_CPUS_ON_NODE", min(max(cpu_count() - 1, 1), 64)))
        else:
            self.ncpu = ncpu

    @property
    def time_lst_offset(self):
        """Get time LST offset to average to same day"""

        if self._time_lst_offset is None:
            times = []
            for ms in self.mslist:
                with table(f"{ms}::OBSERVATION", ack=False) as t:
                    tr = t.getcol("TIME_RANGE")[0][0]
                    lst_tr = mjd_seconds_to_lst_seconds_single(t.getcol("TIME_RANGE")[0][0])
                    lst_offset = tr - lst_tr
                    times.append(lst_offset)
            # Offset of one actual observation (lower median). Averaging offsets of observations on different days
            # (np.median with an even number of MS) shifts the output TIME by up to 12h in LST w.r.t. the data.
            self._time_lst_offset = np.sort(times)[(len(times) - 1) // 2]
        return self._time_lst_offset

    def get_element_offset(self, station):
        """
        Get element offsets from mslist
        (hacky way to work around shape difference between Dutch and international stations)
        """

        for ms in self.mslist:
            with taql(f'SELECT ROWID() as row_id FROM {path.abspath(ms)}::ANTENNA WHERE NAME="{station}"') as rows:
                if len(rows) == 1:
                    id = rows[0]['row_id']
                    with taql(f'SELECT ELEMENT_OFFSET FROM {path.abspath(ms)}::LOFAR_ANTENNA_FIELD WHERE ANTENNA_ID={id}') as el:
                        return el.getcol("ELEMENT_OFFSET"), id, ms
        sys.exit(f"ERROR: No {station} in {self.mslist}?")

    def add_spectral_window_table(self):
        """
        Add SPECTRAL_WINDOW as sub table
        """

        with table(self.ref_table.getkeyword('SPECTRAL_WINDOW'), ack=False) as tnew_spw_tmp:
            newdesc = tnew_spw_tmp.getdesc()
        for col in ['CHAN_WIDTH', 'CHAN_FREQ', 'RESOLUTION', 'EFFECTIVE_BW']:
            newdesc[col]['ndim'] = 1  # can be variable in the input (frequency BDA)
            newdesc[col]['shape'] = np.array([self.channels.shape[-1]])
            newdesc[col]['option'] = 5  # Direct | FixedShape

        with table(self.outname + '::SPECTRAL_WINDOW', newdesc, readonly=False, ack=False) as tnew_spw:
            tnew_spw.addrows(1)
            chanw = np.squeeze(np.diff(self.channels))
            while chanw.size != 1: chanw = chanw[0]
            chanwidth = np.expand_dims([chanw]*self.chan_num, 0)
            tnew_spw.putcol("NUM_CHAN", np.array([self.chan_num]))
            tnew_spw.putcol("CHAN_FREQ", self.channels)
            tnew_spw.putcol("CHAN_WIDTH", chanwidth)
            tnew_spw.putcol("RESOLUTION", chanwidth)
            tnew_spw.putcol("EFFECTIVE_BW", chanwidth)
            tnew_spw.putcol("REF_FREQUENCY", np.nanmean(self.channels))
            tnew_spw.putcol("MEAS_FREQ_REF", np.array([5]))  # Why always 5?
            tnew_spw.putcol("TOTAL_BANDWIDTH", [np.max(self.channels)-np.min(self.channels)-chanwidth[0][0]])
            tnew_spw.putcol("NAME", 'Stacked_MS_'+str(int(np.nanmean(self.channels)//1000000))+"MHz")
            tnew_spw.flush(True)

    def add_stations_tables(self, skip_lofar_antenna_field: bool = False):
        """
        Add ANTENNA and FEED tables
        """

        # Extract information from collected subtables
        stations = [sp[0] for sp in self.station_info]
        st_id = {st: n for n, st in enumerate(dict.fromkeys(stat[0:8] for stat in stations))}
        ids = [st_id[s[0:8]] for s in stations]
        positions = np.array([sp[1] for sp in self.station_info])
        diameters = np.array([sp[2] for sp in self.station_info])
        phase_ref = np.array([sp[4] for sp in self.station_info])
        names = np.array([sp[5] for sp in self.station_info])
        coor_axes = np.array([sp[6] for sp in self.station_info])
        tile_element = np.array([sp[7] for sp in self.station_info])
        lofar_names = np.array([sp[0] for sp in self.lofar_stations_info])
        clock = np.array([sp[1] for sp in self.lofar_stations_info])

        with table(self.ref_table.getkeyword('FEED'), ack=False) as tnew_ant_tmp:
            newdesc = tnew_ant_tmp.getdesc()

        with table(self.outname + '::FEED', newdesc, readonly=False, ack=False) as tnew_feed:
            tnew_feed.addrows(len(stations))
            tnew_feed.putcol("POSITION", np.array([[0., 0., 0.]] * len(stations)))
            tnew_feed.putcol("BEAM_OFFSET", np.array([[[0, 0], [0, 0]]] * len(stations)))
            tnew_feed.putcol("POL_RESPONSE", np.array([[[1. + 0.j, 0. + 0.j], [0. + 0.j, 1. + 0.j]]] * len(stations)).astype(np.complex64))
            tnew_feed.putcol("POLARIZATION_TYPE", {'shape': [len(stations), 2], 'array': ['X', 'Y'] * len(stations)})
            tnew_feed.putcol("RECEPTOR_ANGLE", np.array([[-0.78539816, -0.78539816]] * len(stations)))
            tnew_feed.putcol("ANTENNA_ID", np.array(range(len(stations))))
            tnew_feed.putcol("BEAM_ID", np.array([-1] * len(stations)))
            tnew_feed.putcol("INTERVAL", np.array([28799.9787008] * len(stations)))
            tnew_feed.putcol("NUM_RECEPTORS", np.array([2] * len(stations)))
            tnew_feed.putcol("SPECTRAL_WINDOW_ID", np.array([-1] * len(stations)))
            tnew_feed.putcol("TIME", np.array([5.e9] * len(stations)))

        with table(self.ref_table.getkeyword('ANTENNA'), ack=False) as tnew_ant_tmp:
            newdesc = tnew_ant_tmp.getdesc()

        with table(self.outname + '::ANTENNA', newdesc, readonly=False, ack=False) as tnew_ant:
            tnew_ant.addrows(len(stations))
            print('Total number of output stations: ' + str(tnew_ant.nrows()))
            tnew_ant.putcol("NAME", stations)
            tnew_ant.putcol("TYPE", ['GROUND-BASED']*len(stations))
            tnew_ant.putcol("POSITION", positions)
            tnew_ant.putcol("DISH_DIAMETER", diameters)
            tnew_ant.putcol("OFFSET", np.array([[0., 0., 0.]] * len(stations)))
            tnew_ant.putcol("FLAG_ROW", np.array([False] * len(stations)))
            tnew_ant.putcol("MOUNT", ['X-Y'] * len(stations))
            tnew_ant.putcol("STATION", ['LOFAR'] * len(stations))
            tnew_ant.putcol("LOFAR_STATION_ID", ids)
            tnew_ant.putcol("LOFAR_PHASE_REFERENCE", phase_ref)

        with table(self.ref_table.getkeyword('LOFAR_ANTENNA_FIELD'), ack=False) as tnew_ant_tmp:
            newdesc = tnew_ant_tmp.getdesc()

        if not skip_lofar_antenna_field:
            with table(self.outname + '::LOFAR_ANTENNA_FIELD', newdesc, readonly=False, ack=False) as tnew_field:
                for n, station in enumerate(stations):
                    _, ind, ms = self.get_element_offset(station)

                    # Using taql because the shapes for Dutch and International stations are not similar (cannot be opened in Python)
                    taql(f"INSERT INTO {self.outname}::LOFAR_ANTENNA_FIELD SELECT FROM {path.abspath(ms)}::LOFAR_ANTENNA_FIELD b WHERE b.ANTENNA_ID={ind}")
                tnew_field.putcol("ANTENNA_ID", np.array(range(len(stations))))

        with table(self.ref_table.getkeyword('LOFAR_STATION'), ack=False) as tnew_ant_tmp:
            newdesc = tnew_ant_tmp.getdesc()

        with table(self.outname + '::LOFAR_STATION', newdesc, readonly=False, ack=False) as tnew_station:
            tnew_station.addrows(len(lofar_names))
            tnew_station.putcol("NAME", lofar_names)
            tnew_station.putcol("FLAG_ROW", np.array([False] * len(lofar_names)))
            tnew_station.putcol("CLOCK_ID", np.array(clock, dtype=int))

    def make_uvw(self, dysco_bitrate: int = None, write_uvw: bool = True, uvw: np.ndarray = None):
        """
        Make mapping from input MS to output MS and calculate UVW (nearest neighbour interpolation)

        :param:
            - dysco_bitrate: Dysco compression bit rate
            - write_uvw: write interpolated UVW in template (not needed if stacking overwrites UVW)
            - uvw: UVW from a mapping that was already made (BDA); then only compress and write UVW
        """

        if uvw is not None:
            if dysco_bitrate is not None:
                compress(self.outname, dysco_bitrate)
            if write_uvw:
                print("Put interpolated UVW in template")
                with table(self.outname, readonly=False, ack=False) as T:
                    T.putcol("UVW", uvw)
            return

        if dysco_bitrate is not None:
            compress(self.outname, dysco_bitrate)

        # LST mapping --> nearest neighbour UVW interpolation --> UVW mapping (see utils/mapping.py)
        mapping = Mapping(self.mslist, self.outname, self.tmp_folder, self.time_lst_offset, ncpu=self.ncpu, layout=self.layout)
        uvw = mapping.make_mapping()

        if write_uvw:
            print("Put interpolated UVW in template")
            with table(self.outname, readonly=False, ack=False) as T:
                T.putcol("UVW", uvw)

        gc.collect()

    def output_size(self, nrows):
        """Estimated size of the output MS in bytes (DATA, WEIGHT_SPECTRUM, FLAG per channel, other columns per row)"""

        return nrows * (self.chan_num * 4 * (8 + 4 + 1) + 200)

    def use_ms_folder(self, ms_folder, nrows):
        """
        Make the output MS in ms_folder (fast local disk) instead of at its final location, if there is enough space.
        self.outname then points to the working copy; move it to self.final_outname when finished (see main).
        """

        work = path.join(ms_folder, path.basename(path.normpath(self.final_outname)))
        if path.abspath(work) == path.abspath(self.final_outname):
            print(f"--use_tmp_for_ms: output MS is already in {ms_folder}")
            return
        needed = 1.1 * self.output_size(nrows)
        free = disk_usage(ms_folder).free
        if needed > free:
            print(f"WARNING: --use_tmp_for_ms: not enough space in {ms_folder} (output MS needs ~{needed / 1e9:.1f} GB, "
                  f"{free / 1e9:.1f} GB free) --> make the output MS directly in {self.final_outname}")
            return
        out_dir = path.dirname(path.abspath(self.final_outname))
        while not path.exists(out_dir):  # output folder can be made later: compare with the first existing parent
            out_dir = path.dirname(out_dir)
        if stat(ms_folder).st_dev == stat(out_dir).st_dev:
            print(f"NOTE: --use_tmp_for_ms: {ms_folder} is on the same file system as {out_dir}, this gives no speed up")
        if path.exists(work):
            print(f"Remove old working copy {work}")
            rmtree(work)
        print(f"Make output MS in {work} (~{needed / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free), "
              f"it is moved to {self.final_outname} when finished")
        self.outname = work

    def input_bda_factors(self, input_intervals, dt):
        """
        Time averaging factor per output baseline (on the output base time resolution dt) that is at least the
        averaging interval of the (time BDA) input

        :param:
            - input_intervals: {(name1, name2): interval in seconds} (sorted names)
            - dt: output base time resolution

        :return: factors in the order of np.triu_indices(n_ant, k=1)
        """

        names = [sp[0] for sp in self.station_info]
        ant1, ant2 = np.triu_indices(len(names), k=1)
        intervals = np.array([input_intervals.get(tuple(sorted((names[i], names[j]))), 0.0) for i, j in zip(ant1, ant2)])
        return np.maximum(np.ceil(intervals / dt - 1e-3), 1).astype(np.int64)

    def make_template(self, overwrite: bool = True, time_res: int = None, avg_factor: float = 1, dysco_bitrate: int = None,
                      skip_lofar_antenna_field: bool = False, write_uvw: bool = True,
                      bda: bool = False, resolution: float = None, fov_diam: float = None, bda_max_interval: float = None,
                      ms_folder: str = None):
        """
        Make template MS based on existing MS

        :param:
            - overwrite: overwrite output file
            - time_res: time resolution in seconds
            - avg_factor: averaging factor
            - dysco_bitrate: Dysco compression bit rate
            - skip_lofar_antenna_field: Skip adding proper LOFAR_ANTENNA_FIELD
            - write_uvw: write interpolated UVW in template (not needed if stacking overwrites UVW)
            - bda: baseline-dependent averaging in time
            - resolution: imaging resolution in arcseconds (for BDA factors, together with fov_diam)
            - fov_diam: field of view diameter in degrees (for BDA factors, together with resolution)
            - bda_max_interval: maximum BDA averaging interval in seconds
            - ms_folder: make the output MS in this folder (e.g. fast local disk) if there is enough space;
                         self.outname is then the working copy, which has to be moved to self.final_outname
        """

        if bda and dysco_bitrate is not None:
            sys.exit("ERROR: --bda cannot be combined with --dysco_bitrate (Dysco compression with DP3 needs a regular time grid)")

        if overwrite:
            if path.exists(self.outname):
                rmtree(self.outname)

        same_phasedir(self.mslist)

        # Get data columns
        unique_stations, unique_channels, unique_lofar_stations = [], [], []
        min_t_lst, min_dt, dfreq_min, max_t_lst = None, None, None, None
        input_intervals = {}  # time BDA input: maximum averaging interval per baseline (antenna names) over all MS

        # (results in order of mslist, so that the output station order is deterministic)
        with ProcessPoolExecutor(max_workers=min(len(self.mslist), self.ncpu)) as executor:
            for result in executor.map(process_ms, self.mslist):
                stations, lofar_stations, channels, dfreq, dt, min_t, max_t, bda_intervals = result
                for key, interval in (bda_intervals or {}).items():
                    input_intervals[key] = max(interval, input_intervals.get(key, 0.0))

                if min_t_lst is None:
                    min_t_lst, min_dt, dfreq_min, max_t_lst = min_t, dt, dfreq, max_t
                else:
                    min_t_lst = min(min_t_lst, min_t)
                    min_dt = min(min_dt, dt)
                    dfreq_min = min(dfreq_min, dfreq)
                    max_t_lst = max(max_t_lst, max_t)

                unique_stations.extend(stations)
                unique_channels.extend(channels)
                unique_lofar_stations.extend(lofar_stations)

        # Get station information
        self.station_info = unique_station_list(unique_stations)
        self.lofar_stations_info = unique_station_list(unique_lofar_stations)

        # Make frequency channels for output MS
        chan_range = np.arange(min(unique_channels), max(unique_channels) + dfreq_min, dfreq_min)
        self.channels = np.sort(np.expand_dims(np.unique(chan_range), 0))
        self.chan_num = self.channels.shape[-1]

        # Make time axis for output MS
        if time_res is not None:
            time_range = np.arange(min_t_lst + self.time_lst_offset,
                                   max_t_lst + self.time_lst_offset, time_res)
        else:
            time_range = np.arange(min_t_lst + self.time_lst_offset,
                                   max_t_lst + self.time_lst_offset, min_dt/avg_factor)

        # Output row layout (regular grid, or baseline-dependent averaging)
        n_ant = len(self.station_info)
        dt = time_range[1] - time_range[0] if len(time_range) > 1 else (time_res or min_dt / avg_factor)
        lengths = baseline_lengths([sp[1] for sp in self.station_info], n_ant)
        factors = None
        if bda:
            if resolution is not None and fov_diam is not None:
                print(f"BDA factors for resolution {resolution} arcsec and field of view diameter {fov_diam} degrees")
            else:
                print(f"BDA factors assuming time resolution {dt:.2f} s is optimal for the longest baseline ({lengths.max() / 1e3:.2f} km)")
            factors = bda_factors(lengths, dt, max_freq=np.max(self.channels), resolution=resolution,
                                  fov_diam=fov_diam, max_interval=bda_max_interval)
        if input_intervals:
            # Averaged input cannot be split again: every baseline keeps at least the averaging interval of the input
            input_factors = self.input_bda_factors(input_intervals, dt)
            n_more = int(np.sum(input_factors > (factors if factors is not None else 1)))
            print(f"Input has baseline-dependent averaging in time: {n_more} baselines get the (longer) averaging "
                  f"interval of the input (up to {input_factors.max() * dt:.2f} s)")
            factors = input_factors if factors is None else np.maximum(factors, input_factors)
        self.layout = OutputLayout(time_range, dt, n_ant, factors)
        self.layout.summary(lengths)
        if not self.layout.regular and dysco_bitrate is not None:
            sys.exit("ERROR: the output has baseline-dependent averaging (from --bda or from the input), "
                     "this cannot be combined with --dysco_bitrate")

        # BDA: make the mapping first, and only make output rows that receive data
        uvw = None
        if not self.layout.regular:
            mapping = Mapping(self.mslist, self.outname, self.tmp_folder, self.time_lst_offset, ncpu=self.ncpu,
                              layout=self.layout, ant_names=[sp[0] for sp in self.station_info])
            uvw = mapping.make_mapping()
            keep = mapping.compact()
            uvw = uvw[keep]
            self.layout = self.layout.subset(keep)
            del mapping, keep
            gc.collect()
        nrows = self.layout.nrows
        print(f"Estimated size of the output MS: {self.output_size(nrows) / 1e9:.1f} GB")
        if ms_folder is not None:
            self.use_ms_folder(ms_folder, nrows)

        # Take one ms for temp usage (to remove dysco, and modify)
        tmp_ms = self.mslist[0]

        with table(tmp_ms, ack=False) as self.ref_table:

            # Data description
            newdesc_data = self.ref_table.getdesc()

            # Fixed shape (the input can have variable shapes, e.g. BDA data written by DP3)
            for col in ['DATA', 'FLAG', 'WEIGHT_SPECTRUM']:
                newdesc_data[col]['ndim'] = 2
                newdesc_data[col]['shape'] = np.array([self.chan_num, 4])
                newdesc_data[col]['option'] = 5  # Direct | FixedShape

            # Defaults
            # DATA and WEIGHT_SPECTRUM in tiled storage managers (~1 MB tiles): fast table creation and bulk writes
            for col in ['DATA', 'WEIGHT_SPECTRUM']:
                newdesc_data[col]['dataManagerType'] = 'TiledColumnStMan'
                newdesc_data[col]['dataManagerGroup'] = 'Tiled' + col
            tile_rows = max(1, 2**20 // (self.chan_num * 4 * 8))
            dminfo = {f'*{n + 1}': {'TYPE': 'TiledColumnStMan', 'NAME': 'Tiled' + col, 'SEQNR': n, 'COLUMNS': [col],
                                    'SPEC': {'DEFAULTTILESHAPE': np.array([4, self.chan_num, tile_rows], dtype=np.int32)}}
                      for n, col in enumerate(['DATA', 'WEIGHT_SPECTRUM'])}
            newdesc_data['UVW']['dataManagerType'] = 'StandardStMan'
            newdesc_data['UVW']['dataManagerGroup'] = 'StandardStMan'
            newdesc_data['ANTENNA1']['dataManagerType'] = 'StandardStMan'
            newdesc_data['ANTENNA1']['dataManagerGroup'] = 'StandardStMan'
            newdesc_data['ANTENNA2']['dataManagerType'] = 'StandardStMan'
            newdesc_data['ANTENNA2']['dataManagerGroup'] = 'StandardStMan'

            if not self.layout.regular:
                # TIME and INTERVAL change (almost) every row with BDA: IncrementalStMan becomes extremely slow
                for col in ['TIME', 'TIME_CENTROID', 'INTERVAL', 'EXPOSURE']:
                    newdesc_data[col]['dataManagerType'] = 'StandardStMan'
                    newdesc_data[col]['dataManagerGroup'] = 'StandardStMan'

            newdesc_data.pop('_keywords_')

            # Make main table
            default_ms(self.outname, newdesc_data, dminfo)
            with table(self.outname, readonly=False, ack=False) as tnew:
                tnew.addrows(nrows)
                chunk = 10_000_000
                for start in range(0, nrows, chunk):
                    nrow = min(chunk, nrows - start)
                    t, ant1, ant2, interval = self.layout.columns(start, nrow)
                    tnew.putcol("TIME", t, startrow=start, nrow=nrow)
                    tnew.putcol("TIME_CENTROID", t, startrow=start, nrow=nrow)
                    tnew.putcol("ANTENNA1", ant1, startrow=start, nrow=nrow)
                    tnew.putcol("ANTENNA2", ant2, startrow=start, nrow=nrow)
                    tnew.putcol("EXPOSURE", interval, startrow=start, nrow=nrow)
                    tnew.putcol("INTERVAL", interval, startrow=start, nrow=nrow)
                    tnew.putcol("FLAG_ROW", np.zeros(nrow, dtype=bool), startrow=start, nrow=nrow)

            # Add SPECTRAL_WINDOW info
            self.add_spectral_window_table()

            # Add ANTENNA/STATION info
            self.add_stations_tables(skip_lofar_antenna_field)

            # Get other tables (annoying table locks prevent parallel processing)
            for subtbl in ['FIELD', 'HISTORY', 'FLAG_CMD', 'DATA_DESCRIPTION',
                           'LOFAR_ELEMENT_FAILURE', 'OBSERVATION', 'POINTING',
                           'POLARIZATION', 'PROCESSOR', 'STATE']:
                try:
                    with table(tmp_ms+"::"+subtbl, ack=False, readonly=False) as tsub:
                        tsub.copy(self.outname + '/' + subtbl, deep=True)
                        tsub.flush(True)
                    if subtbl == 'DATA_DESCRIPTION':
                        # one spectral window in the output (the input can have several with frequency BDA)
                        with table(self.outname + '/' + subtbl, ack=False, readonly=False) as tdd:
                            if tdd.nrows() > 1:
                                tdd.removerows(list(range(1, tdd.nrows())))
                            tdd.putcell('SPECTRAL_WINDOW_ID', 0, 0)
                    print(f"Added {subtbl} ...")
                except Exception as e:
                    print(f"Error processing '{subtbl}': {e}")

        # Make UVW column
        self.make_uvw(dysco_bitrate=dysco_bitrate, write_uvw=write_uvw, uvw=uvw)
