from casacore.tables import table, default_ms, taql
import numpy as np
from os import path, makedirs, cpu_count, environ
from os import system as run_command
import sys
from shutil import rmtree
from concurrent.futures import ProcessPoolExecutor
import gc

from .utils.mapping import Mapping
from .utils.dysco import compress
from .utils.arrays_and_lists import repeat_elements
from .utils.file_handling import check_folder_exists
from .utils.ms_info import same_phasedir, unique_station_list, n_baselines, make_ant_pairs, process_ms
from .utils.lst import mjd_seconds_to_lst_seconds_single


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
        self.outname = outname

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
            newdesc[col]['shape'] = np.array([self.channels.shape[-1]])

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

    def make_uvw(self, dysco_bitrate: int = None, DP3_uvw: bool = False, write_uvw: bool = True):
        """
        Make mapping from input MS to output MS and calculate UVW (nearest neighbour interpolation, or with DP3)

        :param:
            - dysco_bitrate: Dysco compression bit rate
            - DP3_uvw: Use DP3 to calculate uvw
            - write_uvw: write interpolated UVW in template (not needed if stacking overwrites UVW)
        """

        # Use DP3 to calculate UVW coordinates
        if DP3_uvw:
            cmd = f"DP3 msin={self.outname} msout={self.outname}.tmp steps=[up] up.type=upsample up.timestep=2 up.updateuvw=True"
            if dysco_bitrate is not None:
                cmd+=f" msout.storagemanager='dysco' msout.storagemanager.databitrate={dysco_bitrate}"
            # turn off compressions
            cmd+=" msout.uvwcompression=False msout.antennacompression=False msout.scalarflags=False"
            cmd += f" && rm -rf {self.outname} && mv {self.outname}.tmp {self.outname}"
            run_command(cmd)
        elif dysco_bitrate is not None:
            compress(self.outname, dysco_bitrate)

        template_uvw = None
        if DP3_uvw:
            with table(self.outname, ack=False) as T:
                template_uvw = T.getcol("UVW")

        # LST mapping --> nearest neighbour UVW interpolation --> UVW mapping (see utils/mapping.py)
        mapping = Mapping(self.mslist, self.outname, self.tmp_folder, self.time_lst_offset, ncpu=self.ncpu)
        uvw = mapping.make_mapping(template_uvw=template_uvw)

        if not DP3_uvw and write_uvw:
            print("Put interpolated UVW in template")
            with table(self.outname, readonly=False, ack=False) as T:
                T.putcol("UVW", uvw)

        gc.collect()

    def make_template(self, overwrite: bool = True, time_res: int = None, avg_factor: float = 1, dysco_bitrate: int = None,
                      DP3_uvw: bool = False, skip_lofar_antenna_field: bool = False, write_uvw: bool = True):
        """
        Make template MS based on existing MS

        :param:
            - overwrite: overwrite output file
            - time_res: time resolution in seconds
            - avg_factor: averaging factor
            - dysco_bitrate: Dysco compression bit rate
            - DP3_uvw: Use DP3 to calculate uvw
            - skip_lofar_antenna_field: Skip adding proper LOFAR_ANTENNA_FIELD
            - write_uvw: write interpolated UVW in template (not needed if stacking overwrites UVW)
        """

        if overwrite:
            if path.exists(self.outname):
                rmtree(self.outname)

        same_phasedir(self.mslist)

        # Get data columns
        unique_stations, unique_channels, unique_lofar_stations = [], [], []
        min_t_lst, min_dt, dfreq_min, max_t_lst = None, None, None, None

        # (results in order of mslist, so that the output station order is deterministic)
        with ProcessPoolExecutor(max_workers=min(len(self.mslist), self.ncpu)) as executor:
            for result in executor.map(process_ms, self.mslist):
                stations, lofar_stations, channels, dfreq, dt, min_t, max_t = result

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
            if DP3_uvw:
                time_res*=2 # Because DP3 will upsample
            time_range = np.arange(min_t_lst + self.time_lst_offset,
                                   max_t_lst + self.time_lst_offset, time_res)
        else:
            if DP3_uvw:
                avg_factor/=2 # Because DP3 will upsample
            time_range = np.arange(min_t_lst + self.time_lst_offset,
                                   max_t_lst + self.time_lst_offset, min_dt/avg_factor)

        baseline_count = n_baselines(len(self.station_info))
        nrows = baseline_count*len(time_range)

        # Take one ms for temp usage (to remove dysco, and modify)
        tmp_ms = self.mslist[0]

        with table(tmp_ms, ack=False) as self.ref_table:

            # Data description
            newdesc_data = self.ref_table.getdesc()

            # Reshape
            for col in ['DATA', 'FLAG', 'WEIGHT_SPECTRUM']:
                newdesc_data[col]['shape'] = np.array([self.chan_num, 4])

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

            newdesc_data.pop('_keywords_')

            # Make main table
            default_ms(self.outname, newdesc_data, dminfo)
            with table(self.outname, readonly=False, ack=False) as tnew:
                tnew.addrows(nrows)
                ant1, ant2 = make_ant_pairs(len(self.station_info), len(time_range))
                t = repeat_elements(time_range, baseline_count)
                tnew.putcol("TIME", t)
                tnew.putcol("TIME_CENTROID", t)
                tnew.putcol("ANTENNA1", ant1)
                tnew.putcol("ANTENNA2", ant2)
                tnew.putcol("EXPOSURE", np.full(nrows, np.diff(time_range)[0]))
                tnew.putcol("FLAG_ROW", np.zeros(nrows, dtype=bool))
                tnew.putcol("INTERVAL", np.full(nrows, np.diff(time_range)[0]))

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
                    print(f"Added {subtbl} ...")
                except Exception as e:
                    print(f"Error processing '{subtbl}': {e}")

        # Make UVW column
        self.make_uvw(dysco_bitrate=dysco_bitrate, DP3_uvw=DP3_uvw, write_uvw=write_uvw)
