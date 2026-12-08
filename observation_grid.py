"""Observed-only collision checks for the stereo adapter's world-aligned grid."""
import math

import numpy as np


class ObservationGrid:
    def __init__(self, occupancy, origin, resolution):
        occupancy = np.asarray(occupancy)
        origin = np.asarray(origin, dtype=float)
        if occupancy.ndim != 2 or not occupancy.size or not np.isin(occupancy, (-1, 0, 100)).all():
            raise ValueError('Expected a nonempty 2D occupancy grid containing -1, 0, or 100')
        if origin.shape != (2,) or not np.isfinite(origin).all():
            raise ValueError('Expected a finite [x, y] grid origin in meters')
        if not math.isfinite(resolution) or resolution <= 0:
            raise ValueError('Expected a positive finite grid resolution')
        self.origin = tuple(origin)
        self.resolution = resolution
        self.free = occupancy == 0
        # Summed-area table for constant-time checks of the padded ego rectangle.
        self.blocked_sum = np.pad((~self.free).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    @classmethod
    def load(cls, path, road):
        if (road.metadata['coordinate_frame'], road.metadata['units']) != ('local_world', 'meters'):
            raise ValueError('The stereo grid requires a local_world scenario in meters')
        with np.load(path, allow_pickle=False) as archive:
            grid = cls(archive['occupancy'], archive['origin'], float(archive['resolution'].item()))
        offset = (np.array(grid.origin) - road.origin) / grid.resolution
        if not math.isclose(grid.resolution, road.resolution, rel_tol=1e-7) or not np.allclose(
            offset, np.rint(offset), rtol=0, atol=1e-6
        ):
            raise ValueError('Grid resolution or lattice does not match the scenario map')
        xmin, ymin, xmax, ymax = road.bounds
        ox, oy = grid.origin
        rows, cols = grid.free.shape
        if not (ox < xmax and oy < ymax and ox + cols * grid.resolution > xmin
                and oy + rows * grid.resolution > ymin):
            raise ValueError('Observation grid does not overlap the scenario road')
        return grid

    def _window(self, box):
        x0, y0, x1, y1 = box
        ox, oy = self.origin
        r = self.resolution
        # Count cells whose closed boundaries touch the footprint.
        return (math.floor((x0 - ox) / r - 1e-9),
                math.floor((y0 - oy) / r - 1e-9),
                math.floor((x1 - ox) / r + 1e-9) + 1,
                math.floor((y1 - oy) / r + 1e-9) + 1)

    def _inside(self, window):
        x0, y0, x1, y1 = window
        rows, cols = self.free.shape
        return 0 <= x0 < x1 <= cols and 0 <= y0 < y1 <= rows

    def _clear(self, window):
        x0, y0, x1, y1 = window
        sums = self.blocked_sum
        return sums[y1, x1] - sums[y1, x0] - sums[y0, x1] + sums[y0, x0] == 0

    def footprint_free(self, box):
        window = self._window(box)
        return self._inside(window) and self._clear(window)

    def segment_free(self, a, b, half_widths):
        """Check the swept axis-aligned footprint against every nonfree cell."""
        ax, ay = a[:2]
        bx, by = b[:2]
        hx, hy = half_widths
        window = self._window((min(ax, bx) - hx, min(ay, by) - hy,
                               max(ax, bx) + hx, max(ay, by) + hy))
        if not self._inside(window):
            return False
        if self._clear(window):
            return True
        x0, y0, x1, y1 = window
        rows, cols = np.nonzero(~self.free[y0:y1, x0:x1])
        r = self.resolution
        ox, oy = self.origin
        low_x = ox + (x0 + cols) * r - hx
        low_y = oy + (y0 + rows) * r - hy
        enter = np.zeros(len(rows))
        leave = np.ones(len(rows))
        for start, delta, low, span in (
            (ax, bx - ax, low_x, r + 2 * hx),
            (ay, by - ay, low_y, r + 2 * hy),
        ):
            lo, hi = low - 1e-10, low + span + 1e-10
            if delta == 0:
                leave[(start < lo) | (start > hi)] = -1
            else:
                t0, t1 = (lo - start) / delta, (hi - start) / delta
                enter = np.maximum(enter, np.minimum(t0, t1))
                leave = np.minimum(leave, np.maximum(t0, t1))
        return not np.any(enter <= leave)
