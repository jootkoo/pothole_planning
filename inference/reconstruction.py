"""Reconstruct masked points and measure Chaaban-style world-aligned extents."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if not np.isfinite((self.fx, self.fy, self.cx, self.cy)).all() or min(self.fx, self.fy) <= 0:
            raise ValueError("Rectified left intrinsics must be finite with positive focal lengths.")


def camera_transform(values):
    """Validate a rigid transform from optical XYZ to a Z-up world frame."""
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("world_from_camera must be a finite 4x4 transform.")
    rotation = matrix[:3, :3]
    if not (np.allclose(matrix[3], [0, 0, 0, 1]) and
            np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) and
            np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)):
        raise ValueError("world_from_camera must contain a proper rigid rotation and translation.")
    return matrix


def components(mask):
    """Yield the row and column indices of each eight-connected component."""
    remaining = mask.copy()
    height, width = mask.shape
    for row, col in zip(*np.nonzero(mask), strict=True):
        if not remaining[row, col]:
            continue
        remaining[row, col] = False
        pending = [(row, col)]
        pixels = []
        while pending:
            y, x = pending.pop()
            pixels.append((y, x))
            for neighbor_y in range(max(0, y - 1), min(height, y + 2)):
                for neighbor_x in range(max(0, x - 1), min(width, x + 2)):
                    if remaining[neighbor_y, neighbor_x]:
                        remaining[neighbor_y, neighbor_x] = False
                        pending.append((neighbor_y, neighbor_x))
        yield np.asarray(pixels, dtype=np.intp).T


def transform_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def world_points(rows, columns, depth_m, intrinsics, transform):
    z = depth_m[rows, columns]
    x = (columns - intrinsics.cx) * z / intrinsics.fx
    y = (rows - intrinsics.cy) * z / intrinsics.fy
    return transform_points(np.column_stack((x, y, z)), transform)


def bounds(points):
    if not len(points):
        return None
    lower, upper = points.min(axis=0), points.max(axis=0)
    return {"min_xyz_m": lower.tolist(), "max_xyz_m": upper.tolist(), "extent_xyz_m": (upper - lower).tolist()}


def valid_depth_pixels(depth_m, confidence=None, *, max_confidence=50.0):
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if confidence is not None:
        if confidence.shape != depth_m.shape:
            raise ValueError("Depth confidence must share the left-image grid.")
        valid &= np.isfinite(confidence) & (confidence >= 0) & (confidence <= max_confidence)
    return valid


def depth_band(vertical_span_m):
    """Report the authors' platform-specific depth bands from vertical extent."""
    if vertical_span_m <= 0.05:
        return "at_or_below_5_cm"
    if vertical_span_m <= 0.30:
        return "over_5_through_30_cm"
    return "over_30_cm"


def reconstruct(mask, depth_m, intrinsics, world_from_camera, *,
                confidence=None, max_confidence=50.0, min_valid_fraction=0.50):
    """Return world points and measurements for each aligned mask component."""
    if mask.ndim != 2 or mask.dtype != np.bool_ or mask.shape != depth_m.shape:
        raise ValueError("A binary mask and metric depth must share the original left-image grid.")
    if not 0 < min_valid_fraction <= 1 or not 0 <= max_confidence <= 100:
        raise ValueError("Use valid depth coverage in (0, 1] and confidence cutoff in [0, 100].")
    transform = camera_transform(world_from_camera)
    valid = valid_depth_pixels(depth_m, confidence, max_confidence=max_confidence)
    results = []
    clouds = []
    for component_id, (rows, columns) in enumerate(components(mask), start=1):
        keep = valid[rows, columns]
        fraction = float(keep.mean())
        points = world_points(rows[keep], columns[keep], depth_m, intrinsics, transform)
        clouds.append(points)
        item = {"component_id": component_id, "mask_pixels": len(rows),
                "valid_depth_pixels": len(points), "valid_depth_fraction": fraction}
        if len(points) < 3 or fraction < min_valid_fraction:
            results.append({**item, "status": "insufficient_depth"})
            continue
        box = bounds(points)
        extent = box["extent_xyz_m"]
        results.append({
            **item, "status": "measured", "bounds_min_m": box["min_xyz_m"], "bounds_max_m": box["max_xyz_m"],
            "length_x_m": float(extent[0]), "width_y_m": float(extent[1]),
            "horizontal_diagonal_m": float(np.hypot(extent[0], extent[1])),
            "vertical_span_m": float(extent[2]), "depth_band": depth_band(float(extent[2])),
        })
    return results, clouds, float(valid.mean())
