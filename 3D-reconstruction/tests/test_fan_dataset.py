import numpy as np
from PIL import Image
import pytest

from inference.fan_dataset import fan_samples, load_fan_frame
from pothole3d.pipeline import process_frame
from pothole3d.road_surface import GeometryPolicy
from pothole3d.severity import SeverityPolicy
from pothole3d.synthetic import Cavity, render


scipy_io = pytest.importorskip("scipy.io")


@pytest.fixture
def export(tmp_path):
    frame = render([Cavity(1.8, 0, 0.36, 0.26, 0.08)], size=(160, 240), focal=240)
    root = tmp_path / "fan"
    (root / "dataset1").mkdir(parents=True)
    sample = fan_samples(root)[0]
    for field in ("rgb", "label", "xyz", "disparity"):
        sample.path(field).parent.mkdir()
    Image.fromarray(frame.rgb).save(sample.path("rgb"))
    colors = np.zeros_like(frame.rgb)
    colors[frame.ground_truth_mask] = (153, 0, 0)
    Image.fromarray(colors).save(sample.path("label"))
    rows, cols = np.indices(frame.depth_m.shape)
    z = frame.depth_m.astype(np.float64) * 1000
    camera = frame.intrinsics
    xyz = np.stack(((cols - camera.cx) * z / camera.fx, (rows - camera.cy) * z / camera.fy, z), axis=-1)
    disparity = camera.fx * 119.5 / z
    scipy_io.savemat(sample.path("xyz"), {"xyzPoints": xyz}, do_compression=True)
    scipy_io.savemat(sample.path("disparity"), {"disp": disparity})
    return sample, frame, xyz


def test_fan_recovers_metric_projection_and_preserves_geometry(export):
    sample, existing, _ = export
    frame, audit = load_fan_frame(sample)
    assert frame.frame_id == "dataset1/01"
    assert frame.intrinsics.fx == pytest.approx(existing.intrinsics.fx)
    assert frame.intrinsics.cy == pytest.approx(existing.intrinsics.cy)
    assert audit["max_reprojection_error_px"] < 1e-8
    assert audit["recovered_baseline_mm"] == pytest.approx(119.5)
    assert np.array_equal(frame.ground_truth_mask, existing.ground_truth_mask)
    np.testing.assert_allclose(frame.depth_m, existing.depth_m, atol=1e-7)
    assert all(transform is None for transform in frame.transforms.values())
    reports = [process_frame(input_frame, None, GeometryPolicy(), SeverityPolicy(), ground_truth=True)[0]["potholes"][0]
               for input_frame in (frame, existing)]
    measured, reference = reports
    for field in ("depth_m", "width_m", "length_m", "area_m2"):
        assert measured[field] == pytest.approx(reference[field], abs=1e-6)
    assert measured["severity"] == reference["severity"] == "HIGH"
    assert measured["chaaban_depth_band"] is None
    assert reference["chaaban_depth_band"] == "over_5_through_30_cm"


def test_frame_inventory_and_missing_inputs(export):
    sample, _, _ = export
    inventory = fan_samples(sample.root)
    assert len(inventory) == 67
    assert inventory[-1].frame_id == "dataset3/05"
    with pytest.raises(ValueError, match="Missing Fan inputs for dataset1/02"):
        load_fan_frame(inventory[1])


@pytest.mark.parametrize(("corruption", "message"), [
    ("mat_key", "missing MATLAB field xyzPoints"),
    ("layout", "needs floating-point xyzPoints of shape"),
    ("shift", "does not reproject"),
    ("scale", "baseline near 120 mm"),
    ("disparity", "disparity do not agree"),
    ("palette", "pothole palette"),
])
def test_rejects_inconsistent_inputs(export, corruption, message):
    sample, frame, xyz = export
    if corruption == "disparity":
        disparity = scipy_io.loadmat(sample.path("disparity"))["disp"]
        disparity[100, 100] += 10
        scipy_io.savemat(sample.path("disparity"), {"disp": disparity})
    elif corruption == "palette":
        wrong = np.zeros_like(frame.rgb)
        wrong[0, 0] = (0, 255, 0)
        Image.fromarray(wrong).save(sample.path("label"))
    else:
        data = {
            "mat_key": {"different": xyz},
            "layout": {"xyzPoints": xyz.reshape(-1, 3, order="F")},
            "shift": {"xyzPoints": np.roll(xyz, 1, axis=1)},
            "scale": {"xyzPoints": xyz / 1000},
        }
        scipy_io.savemat(sample.path("xyz"), data[corruption])
    with pytest.raises(ValueError, match=message):
        load_fan_frame(sample)


def test_invalid_points_remain_invalid(export):
    sample, _, xyz = export
    xyz[70:74, 90:94, 0] = np.inf
    xyz[120, 100, 2] = 0
    scipy_io.savemat(sample.path("xyz"), {"xyzPoints": xyz})
    frame, audit = load_fan_frame(sample)
    assert np.isnan(frame.xyz_m[70:74, 90:94]).all()
    assert np.isnan(frame.depth_m[120, 100])
    assert audit["valid_xyz_fraction"] < 1
