"""Fit a local road plane and project the opening onto it."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class GeometryPolicy:
    min_depth_points: int = 10
    min_depth_fraction: float = 0.60
    max_confidence: float = 50.0
    road_ring_px: int = 20
    road_gap_px: int = 2
    min_road_points: int = 30
    min_road_inlier_fraction: float = 0.65
    min_road_spread_m: float = 0.006
    plane_tolerance_m: float = 0.006
    min_depression_m: float = 0.003
    ransac_trials: int = 80
    max_road_tilt_deg: float = 35.0

    def __post_init__(self):
        for name in ("min_depth_points", "road_ring_px", "road_gap_px", "min_road_points", "ransac_trials"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer.")
        if (min(self.min_depth_points, self.min_road_points) < 3 or
                self.road_ring_px <= self.road_gap_px or self.ransac_trials == 0):
            raise ValueError("Geometry needs at least three points, a surrounding ring and RANSAC trials.")
        for name in ("min_depth_fraction", "min_road_inlier_fraction"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1].")
        if not 0 <= self.max_confidence <= 100 or not 0 < self.max_road_tilt_deg < 90:
            raise ValueError("Depth confidence and road tilt limits are out of range.")
        if any(not math.isfinite(value) or value <= 0 for value in (
            self.min_road_spread_m, self.plane_tolerance_m, self.min_depression_m,
        )):
            raise ValueError("Use finite positive metric tolerances.")


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    offset: float
    inlier_fraction: float
    rmse: float

    def signed_distance(self, points):
        return points @ self.normal + self.offset


def dilate_square(mask, radius):
    if radius == 0:
        return mask
    side = 2 * radius + 1
    padded = np.pad(mask, radius)
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    # The summed-area table gives a square dilation with one lookup per corner.
    return (integral[side:, side:] - integral[:-side, side:] -
            integral[side:, :-side] + integral[:-side, :-side]) > 0


def ring_pixels(rows, cols, excluded, valid, road_mask, policy):
    # Work around the component's bounding box instead of expanding a full-frame mask.
    radius = policy.road_ring_px
    y0 = max(0, int(rows.min()) - radius)
    x0 = max(0, int(cols.min()) - radius)
    y1 = min(valid.shape[0], int(rows.max()) + radius + 1)
    x1 = min(valid.shape[1], int(cols.max()) + radius + 1)
    roi = np.s_[y0:y1, x0:x1]
    region = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    region[rows - y0, cols - x0] = True
    ring = (dilate_square(region, radius) & ~dilate_square(region, policy.road_gap_px)
            & valid[roi] & ~excluded[roi])
    if road_mask is not None:
        ring &= road_mask[roi]
    y, x = np.nonzero(ring)
    return y + y0, x + x0


def fit_plane(points, policy):
    """RANSAC over metric normals, then least-squares refinement of inliers."""
    count = len(points)
    if count < policy.min_road_points:
        return None, "Too few valid surrounding road points."
    rng = np.random.default_rng(0)
    sample = points if count <= 512 else points[rng.choice(count, 512, replace=False)]
    triples = sample[rng.integers(len(sample), size=(policy.ransac_trials, 3))]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    useful = lengths > 1e-10
    if not useful.any():
        return None, "Surrounding samples do not span a plane."
    normals = normals[useful] / lengths[useful, None]
    offsets = -np.einsum("ij,ij->i", normals, triples[useful, 0])
    residual = np.abs(sample @ normals.T + offsets)
    supported = residual <= policy.plane_tolerance_m
    supports = supported.sum(axis=0)
    cost = (residual * supported).sum(axis=0)
    # Prefer the plane supported by the most samples, breaking ties by summed residual.
    best = np.lexsort((cost, -supports))[0]
    inliers = np.abs(points @ normals[best] + offsets[best]) <= policy.plane_tolerance_m
    for _ in range(2):
        if inliers.sum() < policy.min_road_points or inliers.mean() < policy.min_road_inlier_fraction:
            return None, "Surrounding measurements do not support a single road plane."
        subset = points[inliers]
        center = subset.mean(axis=0)
        _, spread, axes = np.linalg.svd(subset - center, full_matrices=False)
        if spread[1] / np.sqrt(len(subset)) < policy.min_road_spread_m:
            return None, "Surrounding inliers lack two-dimensional metric coverage."
        normal = axes[-1]
        offset = float(-normal @ center)
        residual = np.abs(points @ normal + offset)
        inliers = residual <= policy.plane_tolerance_m
    if inliers.sum() < policy.min_road_points or inliers.mean() < policy.min_road_inlier_fraction:
        return None, "Refined road plane has insufficient support."
    # The camera origin is on the positive, above-road side of the local plane.
    if offset < 0:
        normal, offset = -normal, -offset
    if offset <= 1e-4:
        return None, "The fitted surface passes through the camera origin."
    return Plane(normal, offset, float(inliers.mean()), float(np.sqrt(np.square(residual[inliers]).mean()))), None


def road_axes(plane, forward):
    forward = forward - (forward @ plane.normal) * plane.normal
    if np.linalg.norm(forward) < 1e-6:
        forward = np.array([0.0, -1.0, 0.0])
        forward -= (forward @ plane.normal) * plane.normal
    direction = forward / np.linalg.norm(forward)
    across = np.cross(plane.normal, direction)
    return direction, across


def opening_geometry(rows, cols, intrinsics, plane, forward):
    """Ray-project every mask pixel's four corners onto the road plane."""
    dx = np.array([-0.5, 0.5, 0.5, -0.5])
    dy = np.array([-0.5, -0.5, 0.5, 0.5])
    x = (cols[:, None] + dx - intrinsics.cx) / intrinsics.fx
    y = (rows[:, None] + dy - intrinsics.cy) / intrinsics.fy
    rays = np.stack((x, y, np.ones_like(x)), axis=-1)
    denom = rays @ plane.normal
    valid = np.all(denom < -1e-6, axis=1)
    if not valid.all():
        return None, np.empty((0, 3), dtype=np.float64)
    # Each projected pixel covers a quadrilateral on the road. Sum its two triangle areas.
    corners = rays * (-plane.offset / denom)[..., None]
    a, b, c, d = np.moveaxis(corners, 1, 0)
    area = 0.5 * (np.linalg.norm(np.cross(b - a, c - a), axis=1) +
                  np.linalg.norm(np.cross(c - a, d - a), axis=1)).sum()
    flat = corners.reshape(-1, 3)
    length_direction, width_direction = road_axes(plane, forward)
    return {
        "length_m": float(np.ptp(flat @ length_direction)),
        "width_m": float(np.ptp(flat @ width_direction)),
        "area_m2": float(area),
        "length_axis_camera": length_direction.tolist(),
        "width_axis_camera": width_direction.tolist(),
    }, flat
