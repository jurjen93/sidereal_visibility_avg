"""
Baseline-dependent averaging (BDA) in time

The output MS is built on a base time grid (time_range, spacing dt) that is fine enough for the longest baselines.
Every baseline b gets an integer averaging factor f_b: base time slot i of baseline b falls in output window i // f_b.
Without BDA all factors are 1 and the layout is the regular grid row = time_idx * n_bl + baseline.
"""

import numpy as np

from .smearing import time_resolution

SPEED_OF_LIGHT = 299792458.0
ARCSEC_PER_RAD = 180.0 / np.pi * 3600.0


def baseline_lengths(positions, n_ant):
    """
    Physical baseline lengths (in the order of np.triu_indices(n_ant, k=1))

    :param:
        - positions: station positions (n_ant, 3) in metres (ITRF)
        - n_ant: number of antennas

    :return: baseline lengths in metres
    """

    positions = np.asarray(positions, dtype=np.float64)
    ant1, ant2 = np.triu_indices(n_ant, k=1)
    return np.linalg.norm(positions[ant1] - positions[ant2], axis=1)


def bda_factors(lengths, dt, max_freq=None, resolution=None, fov_diam=None, max_interval=None):
    """
    Time averaging factor per baseline, such that each baseline has at most the time smearing that is allowed for imaging.

    - With resolution and fov_diam: the time smearing limit of a baseline of length B follows from Bridle & Schwab (1999)
      for the angular scale max(resolution, lambda_min / B) (baselines shorter than the imaging resolution have a
      coarser fringe spacing and can be averaged longer). lambda_min is taken at the highest frequency (conservative).
    - Without: the base time resolution dt is assumed optimal for the longest baseline, so a baseline of length B can be
      averaged B_max / B times longer with the same smearing.

    :param:
        - lengths: baseline lengths in metres
        - dt: base time resolution of the output MS in seconds
        - max_freq: highest frequency in Hz (needed with resolution)
        - resolution: imaging resolution in arcseconds
        - fov_diam: field of view diameter in degrees
        - max_interval: maximum averaging interval in seconds (None for no limit)

    :return: integer averaging factors (>= 1) per baseline
    """

    lengths = np.maximum(np.asarray(lengths, dtype=np.float64), 1e-3)  # avoid division by zero (co-located stations)

    if resolution is not None and fov_diam is not None:
        fringe_arcsec = SPEED_OF_LIGHT / max_freq / lengths * ARCSEC_PER_RAD
        allowed_dt = time_resolution(np.maximum(resolution, fringe_arcsec), fov_diam)
        factors = np.floor(allowed_dt / dt + 1e-9)
    else:
        factors = np.floor(lengths.max() / lengths + 1e-9)

    if max_interval is not None:
        factors = np.minimum(factors, np.floor(max_interval / dt + 1e-9))

    return np.maximum(factors, 1).astype(np.int64)


class OutputLayout:
    """
    Row layout of the output MS

    :param:
        - time_range: base time grid (slot centres)
        - dt: base time resolution in seconds
        - n_ant: number of antennas
        - factors: time averaging factor per baseline (None or all 1 for a regular grid)
    """

    def __init__(self, time_range, dt, n_ant, factors=None):
        self.ref_time = np.asarray(time_range, dtype=np.float64)
        self.dt = float(dt)
        self.n_ant = n_ant
        self.n_bl = n_ant * (n_ant - 1) // 2
        self.n_t = len(self.ref_time)
        self.keep = None  # after subset(): rows of the full layout that are written to the MS

        if factors is not None:
            factors = np.clip(np.asarray(factors, dtype=np.int64), 1, max(self.n_t, 1))  # window <= observation
        if factors is None or np.all(factors == 1):
            self.regular = True
            self.factors = np.ones(self.n_bl, dtype=np.int64)
            self.nrows = self.n_bl * self.n_t
            return

        self.regular = False
        self.factors = np.asarray(factors, dtype=np.int64)
        if len(self.factors) != self.n_bl:
            raise ValueError(f"Number of BDA factors ({len(self.factors)}) != number of baselines ({self.n_bl})")

        # Canonical index (baseline-major): c = bl_start[b] + i // f_b
        n_win = -(-self.n_t // self.factors)
        self.bl_start = np.concatenate([[0], np.cumsum(n_win)[:-1]]).astype(np.int64)
        self.nrows = int(n_win.sum())

        c_bl = np.repeat(np.arange(self.n_bl, dtype=np.int64), n_win)
        start = (np.arange(self.nrows, dtype=np.int64) - self.bl_start[c_bl]) * self.factors[c_bl]
        end = np.minimum(start + self.factors[c_bl], self.n_t)  # last window can be truncated
        centre = (start + end - 1) / 2  # in units of base slots
        nslots = end - start
        del start, end

        # Output rows ordered by time, then baseline (for a regular grid identical to time_idx * n_bl + baseline)
        order = np.lexsort((c_bl, centre))
        self.perm = np.empty(self.nrows, dtype=np.int64)
        self.perm[order] = np.arange(self.nrows, dtype=np.int64)

        self.row_bl = c_bl[order]
        self.row_time = self.ref_time[0] + centre[order] * self.dt
        self.row_nslots = nslots[order]
        del c_bl, nslots, centre, order

    def rows(self, bl, time_idx):
        """Output row for baseline index bl and base time slot time_idx"""

        bl = np.asarray(bl, dtype=np.int64)
        time_idx = np.asarray(time_idx, dtype=np.int64)
        if self.regular:
            return time_idx * self.n_bl + bl
        return self.perm[self.bl_start[bl] + time_idx // self.factors[bl]]

    def baseline_of(self, rows):
        """Baseline index of output rows"""

        rows = np.asarray(rows, dtype=np.int64)
        if self.regular:
            return rows % self.n_bl
        return self.row_bl[rows]

    def time_of(self, rows):
        """TIME (window centre) of output rows"""

        rows = np.asarray(rows, dtype=np.int64)
        if self.regular:
            return self.ref_time[rows // self.n_bl]
        return self.row_time[rows]

    def subset(self, keep):
        """
        Layout with only the rows keep (sorted row indices of this layout), e.g. the rows that receive data.
        Output row n of the MS is row keep[n] of the full layout. (rows() keeps returning full-layout rows.)
        """

        if self.keep is not None:
            raise ValueError("Layout is already a subset")
        new = object.__new__(OutputLayout)
        new.__dict__.update(self.__dict__)
        new.keep = np.asarray(keep, dtype=np.int64)
        new.nrows_full = self.nrows
        new.nrows = len(new.keep)
        return new

    def columns(self, start, nrow):
        """
        TIME, ANTENNA1, ANTENNA2 and INTERVAL for output (MS) rows start:start+nrow
        """

        ant1_bl, ant2_bl = np.triu_indices(self.n_ant, k=1)
        rows = np.arange(start, start + nrow, dtype=np.int64)
        if self.keep is not None:
            rows = self.keep[rows]
        bl = self.baseline_of(rows)
        time = self.time_of(rows)
        if self.regular:
            interval = np.full(nrow, self.dt)
        else:
            interval = self.row_nslots[rows] * self.dt
        return time, ant1_bl[bl], ant2_bl[bl], interval

    def summary(self, lengths=None):
        """Print BDA statistics"""

        if self.regular:
            print(f"Output layout: regular grid, {self.n_bl} baselines x {self.n_t} time slots = {self.nrows} rows")
            return
        n_regular = self.n_bl * self.n_t
        print(f"Output layout: baseline-dependent averaging, {self.nrows} rows "
              f"(regular grid would have {n_regular} rows, reduction factor {n_regular / self.nrows:.2f})")
        uniq, counts = np.unique(self.factors, return_counts=True)
        for f, c in zip(uniq, counts):
            line = f"  factor {f:>5d} (interval {f * self.dt:9.2f} s): {c:>6d} baselines"
            if lengths is not None:
                sel = self.factors == f
                line += f", lengths {lengths[sel].min() / 1e3:.2f}-{lengths[sel].max() / 1e3:.2f} km"
            print(line)
