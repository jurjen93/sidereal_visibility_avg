import numpy as np
from casacore.tables import table

from .mapping import read_mapping
from .ms_info import channel_maps
from .reader import read_rows

try:  # optional (only for the inspection plot)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


SPEED_OF_LIGHT = 299792458.0
OMEGA_EARTH = 7.2921150e-5  # sidereal rotation rate (rad/s)


def _sample_blocks(nrows, n_sample, block=2000, rng=None):
    """Random contiguous blocks of rows (cheap to read), about n_sample rows in total"""

    if nrows <= n_sample:
        return [(0, nrows)]
    n_blocks = max(1, n_sample // block)
    starts = np.sort(rng.choice(nrows // block, size=min(n_blocks, nrows // block), replace=False)) * block
    return [(s, min(block, nrows - s)) for s in starts]


def _read_sample(mslist, outname, tmp_folder, n_sample, rng):
    """
    Sample of mapped input rows: oriented input UVW, UV offset to the output row, input INTERVAL, effective channel
    width (per channel) and WEIGHT_SPECTRUM (per channel)
    """

    uvw, offset, interval, width, weight = [], [], [], [], []
    with table(outname, ack=False) as tout:
        for ms in mslist:
            ref_rows, conjs = read_mapping(tmp_folder, ms)
            channels, maps = channel_maps(ms)
            fine_width = np.abs(np.gradient(channels)) if len(channels) > 1 else np.ones(1)
            with table(ms, ack=False) as t:
                nchan = len(channels)
                for start, nrow in _sample_blocks(t.nrows(), max(1000, n_sample // len(mslist)), rng=rng):
                    r = np.asarray(ref_rows[start:start + nrow])
                    arrays = {'UVW': np.empty((nrow, 3)), 'WEIGHT_SPECTRUM': np.empty((nrow, nchan, 4), dtype=np.float32)}
                    read_rows(t, ['UVW', 'WEIGHT_SPECTRUM'], start, nrow, arrays, maps)
                    w = arrays['WEIGHT_SPECTRUM'][:, :, 0]
                    use = (r >= 0) & (w > 0).any(1)
                    if not use.any():
                        continue
                    u = arrays['UVW'][use]
                    u[np.asarray(conjs[start:start + nrow])[use]] *= -1  # orient as output baseline
                    rows = r[use]
                    order = np.argsort(rows)
                    out_uvw = np.empty_like(u)
                    sel = tout.selectrows(rows[order])
                    out_uvw[order] = sel.getcol('UVW')
                    sel.close()
                    if maps is None:
                        wid = np.broadcast_to(fine_width, (use.sum(), nchan))
                    else:
                        ddid = t.getcol('DATA_DESC_ID', startrow=start, nrow=nrow)[use]
                        wid = np.array([fine_width / maps[d][1] for d in ddid])  # width of the averaged input channel
                    uvw.append(u)
                    offset.append(u - out_uvw)
                    interval.append(t.getcol('INTERVAL', startrow=start, nrow=nrow)[use])
                    width.append(wid)
                    weight.append(w[use])
    return (np.concatenate(uvw), np.concatenate(offset), np.concatenate(interval), np.concatenate(width),
            np.concatenate(weight).astype(np.float64), channels)


def smearing_curves(sample, dec, radii_deg, n_angles=6, max_chan=8):
    """
    Expected relative peak flux of a point source at the given distances (see smearing_report)

    :return: array (len(radii_deg), 4): time, bandwidth, sva, total
    """

    uvw, offset, interval, width, weight, freqs = sample
    step = max(1, -(-len(freqs) // max_chan))  # subset of channels (smearing changes slowly with frequency)
    width, weight, nu = width[:, ::step], weight[:, ::step], freqs[None, ::step] / SPEED_OF_LIGHT  # nu in 1/m
    total_w = weight.sum()

    # UV rate (m/s): du/dH = w cos(dec) - v sin(dec), dv/dH = u sin(dec)
    rate = OMEGA_EARTH * np.c_[uvw[:, 2] * np.cos(dec) - uvw[:, 1] * np.sin(dec), uvw[:, 0] * np.sin(dec)]
    angles = np.arange(n_angles) * np.pi / n_angles  # smearing is symmetric under l --> -l
    out = np.zeros((len(radii_deg), 4))
    for n, r_deg in enumerate(radii_deg):
        r = np.sin(np.deg2rad(r_deg))
        for a in angles:
            lm = r * np.array([np.cos(a), np.sin(a)])
            t_fac = np.sinc(interval[:, None] * (rate @ lm)[:, None] * nu)
            b_fac = np.sinc((uvw[:, :2] @ lm)[:, None] * width / SPEED_OF_LIGHT)
            s_fac = np.cos(2 * np.pi * (offset[:, :2] @ lm)[:, None] * nu)
            out[n] += [np.sum(weight * f) / total_w for f in (t_fac, b_fac, s_fac, t_fac * b_fac * s_fac)]
    return out / n_angles


def smearing_plot(radii_deg, curves, filename, points=()):
    """Inspection plot of the expected smearing as a function of distance from the phase centre (points: (distance, level) on the total curve)"""

    ink, ink2, grid, axis = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
    series = [('time', '#257de0', '--'), ('bandwidth', '#f47230', '-.'), ('sva', '#00b894', ':'), ('total', ink, '-')]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    ymin = min(0.0, curves.min() - 0.05)
    for n, (name, color, style) in enumerate(series):
        ax.plot(radii_deg, curves[:, n], color=color, linestyle=style, linewidth=2.5 if name == 'total' else 2, label=name)

    if len(points):
        px, py = np.array(points).T
        ax.plot(px, py, 'o', markersize=7, color=ink, markeredgecolor='#ffffff', markeredgewidth=1.5, zorder=5)
        for x, y in points:
            ax.annotate(f"{y:.2f}", (x, y), xytext=(6, -12), textcoords='offset points', fontsize=8, color=ink2,
                        bbox=dict(boxstyle='square,pad=0.1', facecolor='#ffffff', edgecolor='none'), zorder=6)

    ax.set_xlim(0, radii_deg[-1])
    ax.set_ylim(ymin, 1.02)
    ax.set_xlabel('Distance from phase centre (deg)', color=ink2)
    ax.set_ylabel('Relative peak flux', color=ink2)
    ax.set_title('Expected smearing', color=ink, loc='left')
    ax.grid(color=grid, linewidth=0.8)
    ax.tick_params(colors=ink2)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(axis)
    ax.legend(frameon=False, loc='lower left', labelcolor=ink2)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def smearing_distances(sample, dec, levels, grid, curves, max_search=10.0):
    """
    Smallest distance (deg) at which the total relative peak flux drops to each level (np.inf if not within max_search).
    grid and curves: distances and smearing_curves on that grid (extended up to max_search); linear interpolation
    between the grid points around the first crossing.
    """

    extra = np.geomspace(grid[-1], max_search, 25)[1:]
    grid = np.r_[grid, extra]
    total = np.r_[curves[:, 3], smearing_curves(sample, dec, extra)[:, 3]]
    out = []
    for level in levels:
        below = np.flatnonzero(total <= level)
        if len(below) == 0:
            out.append(np.inf)
            continue
        k = below[0]
        if k == 0:
            out.append(grid[0])
            continue
        x0, x1, y0, y1 = grid[k - 1], grid[k], total[k - 1], total[k]
        out.append(x0 + (x1 - x0) * (y0 - level) / (y0 - y1))
    return np.array(out)


def smearing_report(mslist, outname, tmp_folder, plot=None, max_distance=1.25, levels=(0.8, 0.68, 0.56, 0.44, 0.32, 0.2),
                    n_sample=20000, seed=0):
    """
    Print at which distance from the phase centre the expected peak flux of a point source (relative to the phase
    centre) drops to the given levels, for natural weighting and averaged over position angles, from a sample of input rows:
        - time smearing of the input (INTERVAL, UV rate from Earth rotation)
        - bandwidth smearing of the input (channel width; averaged channel width for frequency BDA input)
        - sva: phase error from the UV distance between the input row and the output row it is added to
          (this includes the averaging windows of BDA output)
    Primary beam, ionosphere and imaging weighting other than natural are not included.

    :param:
        - mslist: input MS
        - outname: output MS
        - tmp_folder: folder with the mapping files
        - plot: file name of the inspection plot up to max_distance (None for no plot)
        - max_distance: largest distance in the plot in degrees
        - levels: relative peak flux levels for the table
        - n_sample: number of input rows to use
    """

    sample = _read_sample(mslist, outname, tmp_folder, n_sample, np.random.default_rng(seed))
    if len(sample[0]) == 0:
        print("No data to estimate smearing")
        return
    with table(outname + '::FIELD', ack=False) as f:
        dec = f.getcol('PHASE_DIR')[0, 0, 1]

    dense_end = min(0.1, max_distance / 4)
    grid = np.unique(np.r_[np.linspace(0, dense_end, 26), np.linspace(dense_end, max_distance, 47)])  # dense near the centre
    curves = smearing_curves(sample, dec, grid)
    distances = smearing_distances(sample, dec, levels, grid, curves)

    finite = np.isfinite(distances)
    components = np.full((len(levels), 4), np.nan)
    if finite.any():
        components[finite] = smearing_curves(sample, dec, distances[finite])
    lines = [f"\n==== Expected smearing ====",
             f"Distance from the phase centre where the peak flux of a point source drops to the given fraction "
             f"(natural weighting, mean over position angles, from {len(sample[0])} input rows; "
             f"primary beam and ionosphere not included).",
             f"{'peak flux':>9} {'distance':>20} {'time':>7} {'bandwidth':>10} {'sva':>9}"]
    for level, r, (t, b, st, _) in zip(levels, distances, components):
        if np.isfinite(r):
            lines.append(f"{level:9.2f} {r:8.3f} deg ({r * 60:6.1f}') {t:7.3f} {b:10.3f} {st:9.3f}")
        else:
            lines.append(f"{level:9.2f}  > 10 deg")
    print("\n".join(lines))  # one print: the logger adds no timestamps to the table rows

    if plot is not None:
        if plt is None:
            print("No smearing plot (matplotlib not installed)")
        else:
            smearing_plot(grid, curves, plot, points=[(r, l) for l, r in zip(levels, distances) if r <= max_distance])
            print(f"Smearing plot: {plot}")
    print("----------\n")
