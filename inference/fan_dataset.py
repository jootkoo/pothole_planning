"""Read the authors' Fan 2019 RGB, label, raw disparity and XYZ exports."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .frames import Frame
from .reconstruction import Intrinsics


FRAME_COUNTS = {"dataset1": 22, "dataset2": 40, "dataset3": 5}
FILES = {"rgb": ("rgb", ".png"), "label": ("label", ".png"),
         "disparity": ("disp", ".mat"), "xyz": ("ptcloud", ".mat")}
# Fan et al. (2018), section IV.A, reports a 120 mm baseline for the ZED rig.
BASELINE_MM = 120.0


@dataclass(frozen=True)
class FanSample:
    root: Path
    subset: str
    index: int

    @property
    def frame_id(self):
        return f"{self.subset}/{self.index:02}"

    def path(self, field):
        folder, extension = FILES[field]
        return self.root / self.subset / folder / f"{self.index:02}{extension}"


def fan_samples(root):
    """Inventory the 67 frame IDs in the published demo, including missing ones."""
    root = Path(root)
    if not any((root / subset).is_dir() for subset in FRAME_COUNTS):
        raise ValueError(f"No Fan dataset1, dataset2 or dataset3 at {root}.")
    return tuple(FanSample(root, subset, index)
                 for subset, count in FRAME_COUNTS.items() for index in range(1, count + 1))


def mat_array(path, key, shape):
    from scipy.io import loadmat

    fields = loadmat(path, variable_names=[key])
    if key not in fields:
        raise ValueError(f"{path.name} is missing MATLAB field {key}.")
    values = fields[key]
    if values.shape != shape or values.dtype.kind != "f":
        raise ValueError(f"{path.name} needs floating-point {key} of shape {shape}, got {values.shape}.")
    return values


def read_label(path, shape):
    with Image.open(path) as image:
        label = np.asarray(image.convert("RGB"))
    if label.shape[:2] != shape:
        raise ValueError("Fan RGB and label sizes differ.")
    foreground = (label[..., 0] == 153) & (label[..., 1:] == 0).all(axis=-1)
    if np.any(~foreground & (label != 0).any(axis=-1)):
        raise ValueError("Expected Fan's black background and RGB (153, 0, 0) pothole palette.")
    return foreground


def recover_projection(xyz, disparity, valid):
    """Recover the rectified projection and check every usable sample against it."""
    rows, cols = np.nonzero(valid)
    if len(rows) < 16:
        raise ValueError("Too few valid XYZ/disparity pairs to verify the Fan projection.")
    z = xyz[..., 2][valid]
    x_over_z = xyz[..., 0][valid] / z
    y_over_z = xyz[..., 1][valid] / z
    step = max(1, len(z) // 2048)
    fit = slice(None, None, step)
    if np.ptp(cols[fit]) < 1 or np.ptp(rows[fit]) < 1:
        raise ValueError("Fan points do not cover both image axes.")
    # Here column = fx * X/Z + cx and row = fy * Y/Z + cy.
    # Fit on a sample, then check the recovered projection over all valid points.
    fx, cx = np.polyfit(x_over_z[fit], cols[fit], 1)
    fy, cy = np.polyfit(y_over_z[fit], rows[fit], 1)
    intrinsics = Intrinsics(float(fx), float(fy), float(cx), float(cy))
    max_error = float(max(np.abs(fx * x_over_z + cx - cols).max(), np.abs(fy * y_over_z + cy - rows).max()))
    if max_error > 0.1:
        raise ValueError(f"Fan XYZ does not reproject to its RGB grid (maximum error {max_error:.3f} px).")

    # The released points obey Z * disparity = fx * baseline without an offset.
    product = z * disparity[valid]
    median_product = np.median(product)
    if not np.allclose(product, median_product, rtol=1e-4, atol=0):
        raise ValueError("Fan XYZ and raw disparity do not agree at corresponding pixels.")
    baseline = float(median_product / fx)
    if not np.isclose(baseline, BASELINE_MM, rtol=0.03, atol=0):
        raise ValueError(f"Expected a baseline near {BASELINE_MM:g} mm, recovered {baseline:.3f} native units.")
    return intrinsics, max_error, baseline


def load_fan_frame(sample):
    """Return a shared metric frame and the evidence for its coordinate conversion."""
    missing = [field for field in FILES if not sample.path(field).is_file()]
    if missing:
        raise ValueError(f"Missing Fan inputs for {sample.frame_id}: {', '.join(missing)}.")
    with Image.open(sample.path("rgb")) as image:
        rgb = np.asarray(image.convert("RGB"))
    shape = rgb.shape[:2]
    label = read_label(sample.path("label"), shape)
    # Fan's demo passes the already-organized H×W×3 MATLAB tensor to pcshow.
    xyz = mat_array(sample.path("xyz"), "xyzPoints", (*shape, 3))
    disparity = mat_array(sample.path("disparity"), "disp", shape)
    valid = np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > 0) & np.isfinite(disparity) & (disparity > 0)
    intrinsics, error_px, baseline = recover_projection(xyz, disparity, valid)
    # The baseline check above establishes millimeter scale before converting to meters.
    xyz_m = (xyz * 0.001).astype(np.float32)
    xyz_m[~valid] = np.nan
    frame = Frame(sample.frame_id, rgb, xyz_m[..., 2], intrinsics, calibration_size=shape,
                  xyz_m=xyz_m, ground_truth_mask=label)
    return frame, {
        "dataset": "fan2019", "subset": sample.subset, "frame_id": sample.frame_id,
        "image_size_hw": list(shape), "xyz_field": "xyzPoints", "disparity_field": "disp",
        "coordinate_frame": "camera_optical", "axes": "x-right, y-down, z-forward",
        "xyz_input_unit": "mm", "xyz_output_unit": "m",
        "calibration_source": "rectified intrinsics recovered from the published pixel-to-XYZ projection",
        "recovered_baseline_mm": baseline, "max_reprojection_error_px": error_px,
        "valid_xyz_fraction": float(valid.mean()),
    }
