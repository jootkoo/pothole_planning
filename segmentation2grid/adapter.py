"""Project the existing reconstruction's road openings into planner coordinates."""

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

# Phase 2 is a separate package under a directory whose name is not a Python identifier.
ROOT = Path(__file__).resolve().parents[1]
RECONSTRUCTION_ROOT = str(ROOT / "3D-reconstruction")
if RECONSTRUCTION_ROOT not in sys.path:
    sys.path.insert(0, RECONSTRUCTION_ROOT)

from inference.reconstruction import transform_points, world_points
from pothole3d.pipeline import process_mask
from pothole3d.reconstruction import points_at, valid_pixels
from pothole3d.road_surface import GeometryPolicy
from pothole3d.severity import SeverityPolicy

from .grid import PlanningGrid, rasterize


SEVERITY = {"LOW": 0.25, "MODERATE": 0.50, "HIGH": 1.0}


def convex_hull(points):
    """Return the exterior of a planar point set in counterclockwise order."""
    ordered = [tuple(point) for point in np.unique(points, axis=0)]
    if len(ordered) < 3:
        return np.empty((0, 2))

    def chain(sequence):
        vertices = []
        for x, y in sequence:
            while len(vertices) >= 2:
                ax, ay = vertices[-2]
                bx, by = vertices[-1]
                # Projection can leave roundoff-sized turns along straight edges.
                if (bx - ax) * (y - ay) - (by - ay) * (x - ax) > 1e-12:
                    break
                vertices.pop()
            vertices.append((x, y))
        return vertices

    hull = chain(ordered)[:-1] + chain(reversed(ordered))[:-1]
    return np.asarray(hull) if len(hull) >= 3 else np.empty((0, 2))


def opening_footprint(region, pose):
    if not len(region.opening_points):
        return np.empty((0, 2))
    # On each image row the extreme pixels bound all intervening rays. Taking
    # just their road-plane corners preserves the hull through perspective.
    rows, cols = region.rows, region.cols
    row = rows - rows.min()
    left = np.full(row.max() + 1, cols.max(), dtype=cols.dtype)
    right = np.full(row.max() + 1, cols.min(), dtype=cols.dtype)
    np.minimum.at(left, row, cols)
    np.maximum.at(right, row, cols)
    boundary = (cols == left[row]) | (cols == right[row])
    corners = region.opening_points.reshape(-1, 4, 3)[boundary].reshape(-1, 3)
    return convex_hull(transform_points(corners, pose)[:, :2])


def centroid(polygon):
    # Subtract a nearby origin so the centroid is also accurate on offset maps.
    base = polygon[0]
    x, y = (polygon - base).T
    next_x, next_y = np.roll(x, -1), np.roll(y, -1)
    cross = x * next_y - next_x * y
    return (base + np.array([cross @ (x + next_x), cross @ (y + next_y)]) / (3 * cross.sum())).tolist()


def observed_road(frame, mask, regions, policy):
    if frame.road_mask is not None:
        # A registered road mask provides support even in frames with no potholes.
        rows, cols = np.nonzero(frame.road_mask & ~mask & valid_pixels(frame, policy))
        if frame.xyz_m is None:
            return world_points(rows, cols, frame.depth_m, frame.intrinsics, frame.world_from_camera)[:, :2]
        points = points_at(frame, rows, cols)
    else:
        # Use only inliers of the existing local road fits around detections.
        inliers = [
            region.road_points[np.abs(region.plane.signed_distance(region.road_points)) <= policy.plane_tolerance_m]
            for region in regions if region.plane is not None
        ]
        points = np.concatenate(inliers) if inliers else np.empty((0, 3))
    return transform_points(points, frame.world_from_camera)[:, :2]


def check_xy(value, name):
    pair = np.asarray(value, dtype=np.float64)
    if pair.shape != (2,) or not np.isfinite(pair).all():
        raise ValueError(f"{name} must be a finite [x, y] pair in local_world.")


def scenario_for_frame(context, frame, source):
    scenario = deepcopy(context)
    vehicle = scenario["vehicle"]
    if frame.world_from_vehicle is not None:
        pose = frame.world_from_vehicle
        direction = pose[:2, 0]
        if np.linalg.norm(direction) < 1e-8:
            raise ValueError("The vehicle forward direction cannot be projected to local_world XY.")
        vehicle["position"] = pose[:2, 3].tolist()
        vehicle["heading"] = math.atan2(direction[1], direction[0])
    check_xy(vehicle["position"], "vehicle.position")
    check_xy(scenario["goal"], "goal")
    for key in ("length", "width", "safety_margin", "heading", "speed"):
        if not math.isfinite(vehicle[key]):
            raise ValueError(f"vehicle.{key} must be finite.")
    if min(vehicle["length"], vehicle["width"]) <= 0 or vehicle["safety_margin"] < 0:
        raise ValueError("Use positive vehicle dimensions and a nonnegative safety margin.")
    context_source = scenario["source"]
    scenario["source"] = source
    scenario["potholes"] = []
    scenario.setdefault("metadata", {})["segmentation2grid"] = {
        "context_source": context_source,
        "frame_id": frame.frame_id,
        "timestamp_ns": frame.timestamp_ns,
        "severity_scale": SEVERITY.copy(),
    }
    return scenario


@dataclass
class GridResult:
    scenario: dict
    grid: PlanningGrid
    mask: np.ndarray
    reconstruction: dict
    timings_ms: dict


def process_frame(frame, segmenter, context, *, source="stereo", geometry=None, severity=None):
    """Run PotNet, shared 3D reconstruction, and planner export for one Frame."""
    if frame.world_from_camera is None:
        raise ValueError("A calibrated world_from_camera pose in the scenario's local_world is required.")
    geometry = geometry if geometry is not None else GeometryPolicy()
    severity = severity if severity is not None else SeverityPolicy()

    started = perf_counter()
    mask, scores, timing = segmenter.predict(frame.rgb)
    reconstruction, regions = process_mask(
        frame, mask, geometry, severity, config=segmenter.config, timing=timing,
    )
    grid_start = perf_counter()
    scenario = scenario_for_frame(context, frame, source)
    adapter_metadata = scenario["metadata"]["segmentation2grid"]
    adapter_metadata.update(reconstruction["segmentation"])
    adapter_metadata["withheld_components"] = []
    uncertain_footprints, uncertain_samples = [], []
    for region in regions:
        result = region.result
        footprint = opening_footprint(region, frame.world_from_camera)
        reliable = result["measurement_reliable"] and result["surface_state"] == "depression"
        if reliable and len(footprint):
            scenario["potholes"].append({
                "id": result["pothole_id"],
                "center": centroid(footprint),
                "footprint": footprint.tolist(),
                "depth": result["depth_m"],
                "confidence": float(scores[region.rows, region.cols].mean(dtype=np.float64)),
                "severity": SEVERITY[result["severity"]],
            })
        else:
            adapter_metadata["withheld_components"].append({
                "id": result["pothole_id"],
                "reason": result["measurement_reason"] if not reliable else "The projected footprint has zero area.",
                "has_metric_support": bool(len(footprint) or len(region.camera_points)),
            })
            if len(footprint):
                uncertain_footprints.append(footprint)
            elif len(region.camera_points):
                uncertain_samples.append(transform_points(region.camera_points, frame.world_from_camera)[:, :2])
    scenario["metadata"]["potholes"] = {
        "shape_type": "projected_convex_hull", "actual_count": len(scenario["potholes"]),
    }
    adapter_metadata["road_observation"] = "aligned_road_mask" if frame.road_mask is not None else "local_plane_inliers"
    grid = rasterize(
        scenario, observed_xy=observed_road(frame, mask, regions, geometry),
        uncertain_footprints=uncertain_footprints,
        uncertain_xy=np.concatenate(uncertain_samples) if uncertain_samples else (),
    )
    finished = perf_counter()
    elapsed = {key: value for key, value in reconstruction["timings_ms"].items()
               if key not in ("acquisition_ms", "total_ms")}
    elapsed.update(grid_ms=(finished - grid_start) * 1000, processing_ms=(finished - started) * 1000)
    return GridResult(scenario, grid, mask, reconstruction, elapsed)
