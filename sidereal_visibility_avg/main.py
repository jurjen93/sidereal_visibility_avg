"""
LOFAR SIDEREAL VISIBILITY AVERAGER (see https://arxiv.org/pdf/2501.07374)
"""

import sys
from time import time, sleep
from argparse import ArgumentParser
from shutil import rmtree, move
from multiprocessing import cpu_count
from numba import set_num_threads
from os import environ, makedirs, path

# First, extract --logfile early
def get_logfile_name():
    for i, arg in enumerate(sys.argv):
        if arg == '--logfile' and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return "sva_log.txt"

# Setup logging
from .utils.logger import SVALogger
sys.stdout = SVALogger(get_logfile_name())
sys.stderr = sys.stdout

from .utils.clean import clean_binary_files, clean_mapping_files
from .utils.file_handling import check_folder_exists
from .utils.smearing import time_resolution
from .utils.smearing_estimate import smearing_report
from .utils.history import insert_history, parse_input_args
from .stack_ms import Stack
from .template_ms import Template


def parse_args():
    """
    Parse input arguments
    """

    parser = ArgumentParser(description='Sidereal visibility averaging')
    parser.add_argument('msin', nargs='+', help='Input Measurement sets.')
    parser.add_argument('--msout', type=str, default='sva_output.ms', help='Measurement set output name.')
    parser.add_argument('--time_res', type=float, help='Output time resolution in seconds.')
    parser.add_argument('--resolution', type=float, help='Desired spatial resolution (if given, you also have to give --fov_diam).')
    parser.add_argument('--fov_diam', type=float, help='Desired field of view diameter in degrees. This is used to calculate the optimal time resolution.')
    parser.add_argument('--bda', action='store_true',
                        help='Baseline-dependent averaging in time. Uses --resolution and --fov_diam if given, '
                             'otherwise assumes the time resolution is optimal for the longest baseline. Output works with WSClean, not DP3.')
    parser.add_argument('--bda_max_interval', type=float, default=None, help='Maximum BDA averaging interval in seconds (default: no limit).')
    parser.add_argument('--dysco_bitrate', type=int, help='Dysco compression data bitrate (not with BDA).', default=None)
    parser.add_argument('--low_memory', action='store_true', help='Use less RAM during stacking (can be slower).')
    parser.add_argument('--chunk_memory', type=float, help='Factor to reduce total available RAM, resulting in smaller chunks. For example required when running on a cluster '
                                                           'where psutil.virtual_memory() returns RAM on entire node while running a job with just a few cores.', default=1.)
    parser.add_argument('--make_only_template', action='store_true', help='Stop after making empty template.')
    parser.add_argument('--keep_mapping', action='store_true', help='Do not remove mapping files (useful for debugging).')
    parser.add_argument('--tmp', type=str, help='Temporary storage directory.', default='.')
    parser.add_argument('--use_tmp_for_ms', action='store_true', help='Make the output MS in --tmp (e.g. fast local disk) and move it to --msout at the end.')
    parser.add_argument('--ncpu', type=int, help='Maximum number of cpus (default is maximum available).', default=None)
    parser.add_argument('--logfile', type=str, default='sva_log.txt', help='Path to the log file.')
    parser.add_argument('--skip_lofar_antenna_field', action='store_true', help='Skip putting LOFAR_ANTENNA_FIELD table in output SVA dataset. '
                                                'This is for example needed when combining phased-up datasets that have outdated LOFAR_ANTENNA_FIELD tables.')

    return parser.parse_args()


def main():
    """
    Main function
    """

    # Make template
    args = parse_args()
    print(args)

    # Set number of cores
    if args.ncpu is None:
        cpucount = int(environ.get("SLURM_CPUS_ON_NODE", min(max(cpu_count() - 1, 1), 64)))
    else:
        cpucount = args.ncpu
    set_num_threads(cpucount)

    if args.bda and args.dysco_bitrate is not None:
        sys.exit("ERROR: --bda cannot be combined with --dysco_bitrate (Dysco compression with DP3 needs a regular time grid)")

    if len(args.msin)<2:
        sys.exit(f"ERROR: Need more than 1 ms, currently given: {' '.join(args.msin)}")

    # Verify if output exists
    if check_folder_exists(args.msout):
        print(f"{args.msout} already exists, will be overwritten")
        rmtree(args.msout)
        sleep(5) # ensure that file is deleted with extra processing time

    # time averaging (upsampling factor)
    avg = 1
    if args.time_res is not None:
        time_res = args.time_res
        print(f"Use time resolution {time_res} seconds")
    elif args.resolution is not None and args.fov_diam is not None:
        time_res = time_resolution(args.resolution, args.fov_diam)
        print(f"Use time resolution {time_res} seconds")
    elif args.resolution is not None or args.fov_diam is not None:
        sys.exit("ERROR: if --resolution given, you also have to give --fov_diam, and vice versa.")
    else:
        if len(args.msin)>4:
            avg = 2
        time_res = None
        print(f"Additional time sampling factor {avg}\n")

    # Make template
    t = Template(args.msin, args.msout, tmp_folder=args.tmp, ncpu=cpucount)
    t.make_template(overwrite=True, time_res=time_res, avg_factor=avg, dysco_bitrate=args.dysco_bitrate,
                    skip_lofar_antenna_field=args.skip_lofar_antenna_field,
                    write_uvw=args.make_only_template, bda=args.bda, resolution=args.resolution, fov_diam=args.fov_diam,
                    bda_max_interval=args.bda_max_interval,
                    ms_folder=args.tmp if args.use_tmp_for_ms else None)  # stacking overwrites UVW
    work_ms = t.outname  # working copy in --tmp with --use_tmp_for_ms, otherwise --msout
    print("\n############\nTemplate creation completed\n############")

    # Stack MS
    if not args.make_only_template:
        start_time = time()
        s = Stack(args.msin, work_ms, tmp_folder=args.tmp, chunkmem=args.chunk_memory, ncpu=cpucount)
        s.stack_all(low_memory=args.low_memory)
        elapsed_time = time() - start_time
        print(f"Elapsed time for stacking: {elapsed_time} seconds")

        # Expected time, bandwidth and stacking smearing (needs the mapping files)
        out_base = path.normpath(args.msout)
        plot = (out_base[:-3] if out_base.endswith('.ms') else out_base) + '_smearing.png'
        try:
            makedirs(path.dirname(path.abspath(plot)), exist_ok=True)
            smearing_report(args.msin, work_ms, args.tmp, plot=plot,
                            max_distance=args.fov_diam if args.fov_diam is not None else 1.25)
        except Exception as e:
            print(f"WARNING: could not estimate the smearing ({e})")

    # Clean up mapping files
    if not args.keep_mapping:
        clean_mapping_files(args.msin, args.tmp)
    clean_binary_files(args.tmp)

    # Insert MS history from SVA
    insert_history(work_ms, parse_input_args(args))

    # Move output MS from --tmp to --msout
    if work_ms != args.msout:
        start_time = time()
        print(f"Move {work_ms} --> {args.msout}")
        if check_folder_exists(args.msout):
            rmtree(args.msout)
        makedirs(path.dirname(path.abspath(args.msout)), exist_ok=True)
        move(work_ms, args.msout)
        print(f"Elapsed time for moving output MS: {time() - start_time} seconds")


if __name__ == '__main__':
    # Run main script
    main()
