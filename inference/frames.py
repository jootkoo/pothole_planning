"""Synchronized rectified frame contract and offline frame reader."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .reconstruction import Intrinsics, camera_transform


OPTICAL = "camera_optical"
VEHICLE = "vehicle"
WORLD = "world"


def metric_depth(depth, unit):
    factors = {"m": 1.0, "cm": 0.01, "mm": 0.001}
    if unit not in factors:
        raise ValueError("Declare optical depth units as m, cm, or mm.")
    if depth.ndim != 2 or depth.dtype.kind not in "fiu" or depth.dtype == np.uint8:
        raise ValueError("Depth must be a numeric optical Z image, such as float meters or uint16 millimeters.")
    return depth.astype(np.float32, copy=False) * factors[unit]


def rigid_pose(translation, quaternion):
    """Build camera pose from ZED's translation and [x, y, z, w] quaternion."""
    vector = np.asarray(quaternion, dtype=np.float64)
    norm = np.linalg.norm(vector)
    if vector.shape != (4,) or not np.isfinite(norm) or norm == 0:
        raise ValueError("Pose must contain a finite nonzero quaternion.")
    x, y, z, w = vector / norm
    pose = np.eye(4)
    pose[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    pose[:3, 3] = translation
    return camera_transform(pose)


@dataclass
class Frame:
    # Every image, mask, and measurement uses the original rectified left grid.
    # Depth stores the camera's forward Z coordinate, in meters.
    frame_id: str
    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: Intrinsics
    timestamp_ns: int | None = None
    depth_timestamp_ns: int | None = None
    calibration_size: tuple[int, int] | None = None
    alignment: str = "rectified_left"
    confidence: np.ndarray | None = None
    xyz_m: np.ndarray | None = None
    vehicle_from_camera: np.ndarray | None = None
    world_from_vehicle: np.ndarray | None = None
    world_from_camera: np.ndarray | None = None
    road_mask: np.ndarray | None = None
    ground_truth_mask: np.ndarray | None = None

    def __post_init__(self):
        if not self.frame_id or self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError("A frame needs an ID and a left RGB uint8 H×W×3 image.")
        height, width = self.rgb.shape[:2]
        if height < 2 or width < 2 or self.alignment != "rectified_left":
            raise ValueError("Use one rectified left-image coordinate system.")
        if self.depth_m.shape != (height, width) or self.depth_m.dtype.kind != "f":
            raise ValueError("The optical depth in meters must be floating point and aligned to the left image.")
        if self.calibration_size is not None and tuple(self.calibration_size) != (height, width):
            raise ValueError("Calibration resolution differs from the left image.")
        if self.depth_timestamp_ns is not None and self.depth_timestamp_ns != self.timestamp_ns:
            raise ValueError("Left RGB and depth timestamps differ.")
        if not isinstance(self.intrinsics, Intrinsics):
            raise ValueError("Supply valid calibrated left intrinsics.")
        for name in ("road_mask", "ground_truth_mask"):
            mask = getattr(self, name)
            if mask is not None and (mask.shape != (height, width) or mask.dtype != np.bool_):
                raise ValueError(f"{name} must be boolean and aligned to the left image.")
        if self.confidence is not None and (
            self.confidence.shape != (height, width) or self.confidence.dtype.kind not in "fiu"
        ):
            raise ValueError("Depth confidence must be numeric and aligned to the left image.")
        if self.xyz_m is not None:
            if self.xyz_m.shape != (height, width, 3) or self.xyz_m.dtype.kind != "f":
                raise ValueError("Optical XYZ must use the same H×W grid.")
            z = self.xyz_m[..., 2]
            valid = np.isfinite(z) & np.isfinite(self.depth_m) & (z > 0) & (self.depth_m > 0)
            if not np.allclose(z[valid], self.depth_m[valid], rtol=1e-4, atol=1e-4):
                raise ValueError("The optical point cloud Z does not match the aligned depth map.")
            row, col = np.nonzero(valid)
            # Check X and Y against calibrated rays to catch stale intrinsics or misaligned points.
            sample = slice(None, None, max(1, len(row) // 1024))
            row, col = row[sample], col[sample]
            expected = np.column_stack((
                (col - self.intrinsics.cx) * z[row, col] / self.intrinsics.fx,
                (row - self.intrinsics.cy) * z[row, col] / self.intrinsics.fy,
            ))
            if not np.allclose(self.xyz_m[row, col, :2], expected, rtol=1e-3, atol=1e-3):
                raise ValueError("Optical XYZ disagrees with the calibrated left pixel rays.")
        for name in ("vehicle_from_camera", "world_from_vehicle", "world_from_camera"):
            transform = getattr(self, name)
            if transform is not None:
                setattr(self, name, camera_transform(transform))
        if self.vehicle_from_camera is not None and self.world_from_vehicle is not None:
            # Apply camera-to-vehicle first, then vehicle-to-world.
            composed = self.world_from_vehicle @ self.vehicle_from_camera
            if self.world_from_camera is not None and not np.allclose(composed, self.world_from_camera, atol=1e-5):
                raise ValueError("The direct world pose disagrees with the calibrated pose chain.")
            self.world_from_camera = composed
        elif self.world_from_camera is not None and self.vehicle_from_camera is not None:
            self.world_from_vehicle = self.world_from_camera @ np.linalg.inv(self.vehicle_from_camera)

    @property
    def transforms(self):
        return {
            "vehicle_from_camera": self.vehicle_from_camera,
            "world_from_vehicle": self.world_from_vehicle,
            "world_from_camera": self.world_from_camera,
        }


def binary_export(values, key):
    if values is None or values.dtype == np.bool_:
        return values
    if values.dtype.kind in "iu" and np.all((values == 0) | (values == 1)):
        return values.astype(bool)
    raise ValueError(f"{key} must contain boolean or numeric 0/1 pixels.")


def load_frame(path):
    """Load an NPZ export from a single calibrated and synchronized frame."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        def scalar(key, default=None):
            return data[key].item() if key in data else default

        if "depth_m" in data:
            if "depth" in data or scalar("depth_unit", "m") != "m":
                raise ValueError("Supply one depth array with unambiguous units.")
            depth = metric_depth(data["depth_m"], "m")
        else:
            depth = metric_depth(data["depth"], scalar("depth_unit"))
        # Accept the earlier Phase 1.5 single-frame export's direct world pose.
        return Frame(
            str(scalar("frame_id", path.stem)), data["left_rgb"], depth, Intrinsics(*data["intrinsics"]),
            timestamp_ns=scalar("timestamp_ns"), depth_timestamp_ns=scalar("depth_timestamp_ns"),
            calibration_size=data.get("calibration_size"),
            alignment=scalar("alignment", "rectified_left"), confidence=data.get("confidence"),
            xyz_m=data.get("xyz_m"), vehicle_from_camera=data.get("vehicle_from_camera"),
            world_from_vehicle=data.get("world_from_vehicle"), world_from_camera=data.get("world_from_camera"),
            road_mask=binary_export(data.get("road_mask"), "road_mask"),
            ground_truth_mask=binary_export(data.get("ground_truth_mask"), "ground_truth_mask"),
        )
