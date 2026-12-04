"""Rasterize metric planner polygons on a grid anchored at map.origin."""

from dataclasses import dataclass

import numpy as np


UNKNOWN = -1
FREE = 0
BLOCKED = 100

# Treat exact grid-line contacts consistently despite decimal roundoff.
_CELL_EPSILON = 1e-9


def xy_polygon(vertices, name):
    polygon = np.asarray(vertices, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or not np.isfinite(polygon).all():
        raise ValueError(f"{name} must be a polygon of finite [x, y] pairs.")
    if len(polygon) > 1 and np.array_equal(polygon[0], polygon[-1]):
        polygon = polygon[:-1]
    if len(polygon) < 3:
        raise ValueError(f"{name} needs at least three vertices.")
    shifted = polygon - polygon[0]
    x, y = shifted.T
    twice_area = np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))
    if twice_area == 0:
        raise ValueError(f"{name} has zero area.")
    return polygon


@dataclass(frozen=True)
class GridSpec:
    anchor: tuple[float, float]
    origin: tuple[float, float]
    resolution: float
    shape: tuple[int, int]

    @classmethod
    def from_road(cls, map_spec, road):
        if map_spec["coordinate_frame"] != "local_world" or map_spec["units"] != "meters":
            raise ValueError("Use a local_world map specified in meters.")
        anchor = np.asarray(map_spec["origin"], dtype=np.float64)
        resolution = float(map_spec["resolution"])
        if anchor.shape != (2,) or not np.isfinite(anchor).all() or not np.isfinite(resolution) or resolution <= 0:
            raise ValueError("Use a finite [x, y] map origin and a positive metric resolution.")
        lattice = (road - anchor) / resolution
        # Snap nominal lattice positions before using floor and ceil for the extent.
        nearest = np.rint(lattice)
        lattice = np.where(np.abs(lattice - nearest) < _CELL_EPSILON, nearest, lattice)
        low = np.floor(lattice.min(axis=0))
        high = np.ceil(lattice.max(axis=0))
        width, height = (int(value) for value in high - low)
        if min(width, height) < 1:
            raise ValueError("The road extent must span both grid axes.")
        return cls(tuple(anchor.tolist()), tuple((anchor + low * resolution).tolist()), resolution, (height, width))

    @property
    def extent(self):
        x, y = self.origin
        height, width = self.shape
        return x, x + width * self.resolution, y, y + height * self.resolution

    def point_cells(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        rows = np.floor((points[:, 1] - self.origin[1]) / self.resolution + _CELL_EPSILON)
        cols = np.floor((points[:, 0] - self.origin[0]) / self.resolution + _CELL_EPSILON)
        inside = (rows >= 0) & (rows < self.shape[0]) & (cols >= 0) & (cols < self.shape[1])
        return rows[inside].astype(np.intp), cols[inside].astype(np.intp)

    def window(self, low, high):
        """Return cell slices whose closed bounds can meet the metric box."""
        start = np.floor((low - self.origin) / self.resolution - _CELL_EPSILON)
        stop = np.floor((high - self.origin) / self.resolution + _CELL_EPSILON) + 1
        x0, y0 = np.clip(start, 0, self.shape[::-1]).astype(np.intp)
        x1, y1 = np.clip(stop, 0, self.shape[::-1]).astype(np.intp)
        return np.s_[y0:y1, x0:x1]

    def centers(self, window):
        rows, cols = window
        x = self.origin[0] + (np.arange(cols.start, cols.stop) + 0.5) * self.resolution
        y = self.origin[1] + (np.arange(rows.start, rows.stop) + 0.5) * self.resolution
        return x[None, :], y[:, None]


def polygon_cells(spec, polygon, *, include_boundary):
    """Use even-odd center inclusion and test edges against closed cells."""
    inside = np.zeros(spec.shape, dtype=bool)
    edges = np.zeros_like(inside)
    window = spec.window(polygon.min(axis=0), polygon.max(axis=0))
    x, y = spec.centers(window)
    for start, stop in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        dx, dy = stop - start
        if dy:
            crossings = (start[1] > y) != (stop[1] > y)
            inside[window] ^= crossings & (x < start[0] + (y - start[1]) * dx / dy)
        if dx or dy:
            # Inside the segment's X/Y bounds, its perpendicular axis is the
            # remaining separating-axis test against an axis-aligned cell.
            edge = spec.window(np.minimum(start, stop), np.maximum(start, stop))
            ex, ey = spec.centers(edge)
            distance = np.abs((ex - start[0]) * dy - (ey - start[1]) * dx)
            reach = (abs(dx) + abs(dy)) * spec.resolution * (0.5 + _CELL_EPSILON)
            edges[edge] |= distance <= reach
    return (inside | edges) if include_boundary else (inside & ~edges)


@dataclass
class PlanningGrid:
    spec: GridSpec
    occupancy: np.ndarray
    road: np.ndarray
    observed: np.ndarray
    potholes: np.ndarray
    traffic: np.ndarray
    uncertain: np.ndarray

    def metadata(self):
        return {
            "coordinate_frame": "local_world",
            "units": "meters",
            "resolution": self.spec.resolution,
            "map_origin": list(self.spec.anchor),
            "grid_origin": list(self.spec.origin),
            "shape_rows_cols": list(self.spec.shape),
            "row_axis": "+y",
            "column_axis": "+x",
            "cell_codes": {"unknown": UNKNOWN, "free": FREE, "blocked": BLOCKED},
            "cell_counts": {
                "unknown": int(np.count_nonzero(self.occupancy == UNKNOWN)),
                "free": int(np.count_nonzero(self.occupancy == FREE)),
                "blocked": int(np.count_nonzero(self.occupancy == BLOCKED)),
                "pothole": int(self.potholes.sum()),
                "traffic": int(self.traffic.sum()),
            },
        }


def rasterize(scenario, *, observed_xy=None, uncertain_footprints=(), uncertain_xy=()):
    """Apply static geometry, or limit free cells to supplied road observations.

    None means the input is an authoritative static scenario. An empty point
    array means a stereo frame did not establish any observed road cells.
    """
    boundary = xy_polygon(scenario["road"]["boundary"], "road.boundary")
    spec = GridSpec.from_road(scenario["map"], boundary)
    road = polygon_cells(spec, boundary, include_boundary=False)
    layers = {}
    for name in ("potholes", "traffic"):
        layer = np.zeros(spec.shape, dtype=bool)
        for item in scenario[name]:
            if "footprint" not in item:
                raise ValueError(f"Each {name} entry needs a local_world footprint polygon.")
            polygon = xy_polygon(item["footprint"], f"{name} footprint")
            layer |= polygon_cells(spec, polygon, include_boundary=True)
        layers[name] = layer
    uncertain = np.zeros(spec.shape, dtype=bool)
    for polygon in uncertain_footprints:
        uncertain |= polygon_cells(spec, polygon, include_boundary=True)
    uncertain[spec.point_cells(uncertain_xy)] = True
    if observed_xy is None:
        observed = road.copy()
    else:
        observed = np.zeros_like(road)
        observed[spec.point_cells(observed_xy)] = True
        observed &= road
    cells = np.full(spec.shape, UNKNOWN, dtype=np.int8)
    cells[observed & ~uncertain] = FREE
    cells[~road | layers["potholes"] | layers["traffic"]] = BLOCKED
    return PlanningGrid(spec, cells, road, observed, layers["potholes"], layers["traffic"], uncertain)
