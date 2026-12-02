"""Per-component bounds and signed road-surface-relative depression depth."""

from dataclasses import dataclass

import numpy as np

from ._potnet import OPTICAL, VEHICLE, WORLD, bounds, components, depth_band, transform_points, valid_depth_pixels, world_points
from .road_surface import Plane, fit_plane, opening_geometry, ring_pixels


@dataclass
class Region:
    rows: np.ndarray
    cols: np.ndarray
    camera_points: np.ndarray
    road_points: np.ndarray
    plane: Plane | None
    opening_points: np.ndarray
    result: dict


def coordinates(camera_points, frame):
    point_sets = {OPTICAL: camera_points}
    for name, transform in ((VEHICLE, frame.vehicle_from_camera), (WORLD, frame.world_from_camera)):
        if transform is not None:
            point_sets[name] = transform_points(camera_points, transform)
    reference = next(name for name in (WORLD, VEHICLE, OPTICAL) if name in point_sets)
    centroids = {name: values.mean(axis=0).tolist() if len(values) else None for name, values in point_sets.items()}
    boxes = {name: bounds(values) for name, values in point_sets.items()}
    vertical_span = boxes[WORLD]["extent_xyz_m"][2] if boxes.get(WORLD) else None
    camera = centroids[OPTICAL]
    vehicle = centroids.get(VEHICLE)
    return {
        "coordinate_frame": reference,
        "centroid_xyz_m": centroids[reference],
        "centroids_xyz_m": centroids,
        "distance_m": float(np.linalg.norm(camera)) if camera is not None else None,
        "optical_range_z_m": camera[2] if camera is not None else None,
        "distance_from_vehicle_m": float(np.linalg.norm(vehicle)) if vehicle is not None else None,
        "bounding_box": boxes[reference],
        "bounding_boxes": boxes,
        "chaaban_vertical_span_m": vertical_span,
        "chaaban_depth_band": depth_band(vertical_span) if vertical_span is not None else None,
    }


def valid_pixels(frame, policy):
    valid = valid_depth_pixels(frame.depth_m, frame.confidence, max_confidence=policy.max_confidence)
    if frame.xyz_m is not None:
        valid &= np.isfinite(frame.xyz_m).all(axis=-1) & (frame.xyz_m[..., 2] > 0)
    return valid


def points_at(frame, rows, cols):
    # Fan supplies aligned XYZ directly. ZED depth can recover those same optical coordinates.
    if frame.xyz_m is not None:
        return frame.xyz_m[rows, cols].astype(np.float64)
    return world_points(rows, cols, frame.depth_m, frame.intrinsics, np.eye(4))


def reconstruct_region(frame, mask, valid, rows, cols, index, overlap, policy):
    keep = valid[rows, cols]
    camera = points_at(frame, rows[keep], cols[keep])
    height, width = mask.shape
    truncated = bool(rows.min() == 0 or rows.max() == height - 1 or cols.min() == 0 or cols.max() == width - 1)
    result = {
        "pothole_id": index, "mask_pixels": len(rows), "valid_depth_points": len(camera),
        "valid_depth_fraction": float(keep.mean()), "touches_image_boundary": truncated,
        "road_overlap_fraction": overlap,
        **coordinates(camera, frame),
        "depth_m": None, "maximum_depth_m": None, "mean_depth_m": None, "median_depth_m": None,
        "width_m": None, "length_m": None, "area_m2": None,
        "measurement_method": None, "surface_state": "unknown", "measurement_reliable": False,
        "measurement_reason": "Too few valid pothole samples or insufficient depth coverage.",
        "uncertainty": {
            "road_sample_count": 0, "plane_rmse_m": None, "plane_inlier_fraction": None,
            "depression_noise_floor_m": None, "raised_95th_m": None,
        },
        "road_plane_camera": None,
    }
    empty = np.empty((0, 3), dtype=np.float64)
    region = Region(rows, cols, camera, empty, None, empty, result)
    if len(camera) < policy.min_depth_points or keep.mean() < policy.min_depth_fraction:
        return region

    # Estimate the intact road using the ring around this opening, excluding all candidate masks.
    road_rows, road_cols = ring_pixels(rows, cols, mask, valid, frame.road_mask, policy)
    road = points_at(frame, road_rows, road_cols)
    region.road_points = road
    result["uncertainty"]["road_sample_count"] = len(road)
    plane, reason = fit_plane(road, policy)
    if plane is None:
        result["measurement_reason"] = reason
        return region

    transform = frame.world_from_camera
    if transform is not None and (transform[:3, :3] @ plane.normal)[2] < np.cos(np.deg2rad(policy.max_road_tilt_deg)):
        result["measurement_reason"] = "The fitted surface is too steep relative to calibrated world up."
        return region
    region.plane = plane
    result["road_plane_camera"] = {"normal": plane.normal.tolist(), "offset_m": plane.offset}
    axes_transform = transform if transform is not None else frame.vehicle_from_camera
    forward = axes_transform[:3, :3].T[:, 0] if axes_transform is not None else np.array([0.0, 0.0, 1.0])
    opening, region.opening_points = opening_geometry(rows, cols, frame.intrinsics, plane, forward)
    # Negative distances lie below the plane. The 95th percentile reduces sensitivity to isolated spikes.
    signed = plane.signed_distance(camera)
    depths = np.maximum(0.0, -signed)
    depth = float(np.percentile(depths, 95))
    raised = float(max(0.0, np.percentile(signed, 95)))
    noise_floor = max(policy.min_depression_m, 3 * plane.rmse)
    state = "depression" if depth > noise_floor else ("raised" if raised > noise_floor else "flat")
    result.update({
        "depth_m": depth, "maximum_depth_m": float(depths.max()), "mean_depth_m": float(depths.mean()),
        "median_depth_m": float(np.median(depths)), "surface_state": state,
        "measurement_method": "road_plane_perpendicular_p95",
    })
    result["uncertainty"].update({
        "plane_rmse_m": plane.rmse, "plane_inlier_fraction": plane.inlier_fraction,
        "depression_noise_floor_m": noise_floor, "raised_95th_m": raised,
    })
    if opening is None:
        result["measurement_reason"] = "Some opening rays do not intersect the road in front of the camera."
    elif truncated:
        result["measurement_reason"] = "The opening touches the image boundary and may be incomplete."
    else:
        result.update(opening)
        result["measurement_reliable"] = True
        if state == "depression":
            result["measurement_reason"] = "Usable pothole depth and a supported local road plane."
        elif state == "raised":
            result["measurement_reason"] = "The component lies above the local road plane."
        else:
            result["measurement_reason"] = "No depression exceeds the local depth noise floor."
    return region


def reconstruct(frame, mask, policy):
    if mask.shape != frame.depth_m.shape or mask.dtype != np.bool_:
        raise ValueError("Pothole mask must be boolean and aligned to the left depth grid.")
    valid = valid_pixels(frame, policy)
    regions = []
    rejected = 0
    for index, (rows, cols) in enumerate(components(mask), start=1):
        overlap = None if frame.road_mask is None else float(frame.road_mask[rows, cols].mean())
        # Chaaban keeps the original instance only when more than half is on road.
        if overlap is not None and overlap <= 0.5:
            rejected += 1
            continue
        regions.append(reconstruct_region(frame, mask, valid, rows, cols, index, overlap, policy))
    return regions, {
        "road_filter": "majority_overlap" if frame.road_mask is not None else "unavailable",
        "road_rejected_components": rejected, "valid_frame_depth_fraction": float(valid.mean()),
    }
