"""Calibrated ray casting for road planes, recessed boxes and raised objects."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from ._potnet import POTNET_ROOT, Intrinsics
from .frames import Frame


@dataclass(frozen=True)
class Cavity:
    x: float
    y: float
    length: float
    width: float
    depth: float


def hit_coordinate(rays, origin, axis, value):
    direction = rays[..., axis]
    distance = np.full(direction.shape, np.inf)
    np.divide(value - origin[axis], direction, out=distance, where=np.abs(direction) > 1e-9)
    return np.where(distance > 0, distance, np.inf)


def bounded_hit(rays, origin, axis, value, ranges):
    distance = hit_coordinate(rays, origin, axis, value)
    keep = np.isfinite(distance)
    # Invalid intersections use a temporary finite range to avoid inf * 0.
    for dim, (lo, hi) in ranges.items():
        position = origin[dim] + np.where(keep, distance, 0) * rays[..., dim]
        keep &= (position >= lo - 1e-9) & (position <= hi + 1e-9)
    return np.where(keep, distance, np.inf)


def render(cavities, *, size=(240, 320), focal=360.0, pitch_deg=33.0, grade_deg=0.0,
           camera_height=1.0, noise_m=0.0, frame_id="synthetic", rgb=None):
    height, width = size
    intrinsics = Intrinsics(focal, focal, (width - 1) / 2, (height - 1) / 2)
    tilt = np.deg2rad(pitch_deg)
    grade = np.deg2rad(grade_deg)
    road_from_camera = np.eye(4)
    road_from_camera[:3, :3] = [
        [0, -np.sin(tilt), np.cos(tilt)],
        [-1, 0, 0],
        [0, -np.cos(tilt), -np.sin(tilt)],
    ]
    road_from_camera[:3, 3] = [0, 0, camera_height]
    world_from_road = np.eye(4)
    world_from_road[:3, :3] = [
        [np.cos(grade), 0, -np.sin(grade)],
        [0, 1, 0],
        [np.sin(grade), 0, np.cos(grade)],
    ]
    v, u = np.indices(size, dtype=np.float64)
    optical_rays = np.stack(((u - intrinsics.cx) / focal, (v - intrinsics.cy) / focal, np.ones_like(u)), axis=-1)
    rays = optical_rays @ road_from_camera[:3, :3].T
    origin = road_from_camera[:3, 3]
    road_t = hit_coordinate(rays, origin, 2, 0)
    surface = origin + np.where(np.isfinite(road_t), road_t, 0)[..., None] * rays
    depth = road_t.copy()
    labels = np.zeros(size, dtype=bool)
    for opening in cavities:
        xx = (opening.x - opening.length / 2, opening.x + opening.length / 2)
        yy = (opening.y - opening.width / 2, opening.y + opening.width / 2)
        inside = (np.isfinite(road_t) & (surface[..., 0] >= xx[0]) & (surface[..., 0] <= xx[1])
                  & (surface[..., 1] >= yy[0]) & (surface[..., 1] <= yy[1]))
        if opening.depth == 0:
            labels |= inside
            continue
        far_plane = -opening.depth
        zz = tuple(sorted((0, far_plane)))
        hits = [bounded_hit(rays, origin, 2, far_plane, {0: xx, 1: yy})]
        for edge in xx:
            hits.append(bounded_hit(rays, origin, 0, edge, {1: yy, 2: zz}))
        for edge in yy:
            hits.append(bounded_hit(rays, origin, 1, edge, {0: xx, 2: zz}))
        if opening.depth > 0:
            # The road is absent within the opening. Rays hit the bottom or a wall.
            nearest = np.minimum.reduce([np.where(hit >= road_t - 1e-9, hit, np.inf) for hit in hits])
            depth[inside] = nearest[inside]
            labels |= inside
        else:
            nearest = np.minimum.reduce(hits)
            visible = nearest < depth
            depth[visible] = nearest[visible]
            labels |= visible
    depth[~np.isfinite(depth)] = np.nan
    if noise_m:
        depth += np.random.default_rng(7).normal(0, noise_m, size)
    if rgb is None:
        shade = np.random.default_rng(7).integers(105, 146, size=size, dtype=np.uint8)
        shade[labels] //= 2
        rgb = np.broadcast_to(shade[..., None], (*size, 3)).copy()
    return Frame(
        frame_id, rgb, depth.astype(np.float32), intrinsics, calibration_size=size,
        vehicle_from_camera=road_from_camera, world_from_vehicle=world_from_road,
        # The known road surface excludes every synthetic opening.
        ground_truth_mask=labels,
    )


def save_frame(path, frame):
    fields = {
        "frame_id": frame.frame_id, "left_rgb": frame.rgb, "depth_m": frame.depth_m,
        "intrinsics": tuple(vars(frame.intrinsics).values()), "alignment": frame.alignment,
        "calibration_size": frame.rgb.shape[:2],
        **frame.transforms, "ground_truth_mask": frame.ground_truth_mask,
    }
    np.savez_compressed(path, **{name: value for name, value in fields.items() if value is not None})


def photo_demo(path):
    """Pair a real RGB frame with synthetic metric geometry for checkpoint QA."""
    source = POTNET_ROOT / "potmix-dataset/pothole-mix/validation/pothole600"
    image = next((source / "images").glob("0169.*"), None)
    if image is None:
        raise FileNotFoundError("This demonstration needs the local Pothole-600 validation RGB frame 0169.")
    with Image.open(image) as stream, Image.open(source / "masks/0169.png") as labels:
        rgb = np.array(stream.convert("RGB"))
        row, col = np.nonzero(np.asarray(labels.convert("RGB"))[..., 0] == 255)
    height, width = rgb.shape[:2]
    focal = 420.0
    x = ((height - 1) / 2 - (row.max() + row.min()) / 2) / focal
    y = ((width - 1) / 2 - (col.max() + col.min()) / 2) / focal
    cavity = Cavity(x, y, (np.ptp(row) + 1) / focal, (np.ptp(col) + 1) / focal, 0.08)
    frame = render([cavity], size=(height, width), focal=focal, pitch_deg=90, rgb=rgb,
                   frame_id="pothole600_0169_rgb_with_synthetic_depth")
    save_frame(path, frame)
    return cavity
