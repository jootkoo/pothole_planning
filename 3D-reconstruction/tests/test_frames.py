from dataclasses import replace

import numpy as np
import pytest

from pothole3d._potnet import Intrinsics
from pothole3d.frames import Frame, load_frame, metric_depth, rigid_pose
from pothole3d.reconstruction import bounds, coordinates, points_at


def frame(**kwargs):
    return Frame("known", np.zeros((4, 5, 3), np.uint8), np.full((4, 5), 2.0, np.float32),
                 Intrinsics(8, 10, 2, 1), **kwargs)


def test_pixel_rays_and_camera_coordinate_orientation():
    rows, cols = np.array([1, 2, 0]), np.array([2, 3, 1])
    np.testing.assert_allclose(points_at(frame(), rows, cols), [[0, 0, 2], [.25, .2, 2], [-.25, -.2, 2]])


def test_camera_vehicle_world_chain_and_axis_aligned_bounds():
    # Optical right/down/forward becomes vehicle -Y/-Z/+X.
    mount = np.array([[0, 0, 1, .4], [-1, 0, 0, 0], [0, -1, 0, 1.2], [0, 0, 0, 1]])
    q = 2 ** -0.5
    vehicle_pose = rigid_pose([1, 2, .3], [0, 0, q, q])
    pair = frame(vehicle_from_camera=mount, world_from_vehicle=vehicle_pose)
    points = points_at(pair, np.array([1, 2]), np.array([2, 3]))
    result = coordinates(points, pair)
    np.testing.assert_allclose(result["centroids_xyz_m"]["vehicle"], [2.4, -.125, 1.1])
    np.testing.assert_allclose(result["centroid_xyz_m"], [1.125, 4.4, 1.4])
    assert result["bounding_box"]["extent_xyz_m"] == pytest.approx([.25, 0, .2])
    assert result["distance_from_vehicle_m"] == pytest.approx(np.linalg.norm([2.4, -.125, 1.1]))
    assert bounds(points)["extent_xyz_m"] == pytest.approx([.25, .2, 0])
    direct = frame(vehicle_from_camera=mount, world_from_camera=pair.world_from_camera)
    np.testing.assert_allclose(direct.world_from_vehicle, vehicle_pose)
    with pytest.raises(ValueError, match="disagrees"):
        frame(vehicle_from_camera=mount, world_from_vehicle=vehicle_pose, world_from_camera=np.eye(4))
    unlocalized = coordinates(points, frame())
    assert unlocalized["coordinate_frame"] == "camera_optical"
    assert unlocalized["chaaban_vertical_span_m"] is None and unlocalized["distance_from_vehicle_m"] is None


def test_depth_units_and_calibrated_frame_export(tmp_path):
    path = tmp_path / "frame.npz"
    np.savez(path, left_rgb=frame().rgb, depth=np.full((4, 5), 2000, dtype=np.uint16), depth_unit="mm",
             intrinsics=[8, 10, 2, 1], frame_id="aligned", calibration_size=[4, 5],
             timestamp_ns=42, depth_timestamp_ns=42, ground_truth_mask=np.ones((4, 5), dtype=np.uint8))
    loaded = load_frame(path)
    np.testing.assert_array_equal(loaded.depth_m, np.full((4, 5), 2))
    assert loaded.frame_id == "aligned" and loaded.timestamp_ns == 42
    np.testing.assert_array_equal(metric_depth(np.array([[200.0]]), "cm"), [[2]])
    with pytest.raises(ValueError, match="optical Z"):
        metric_depth(np.zeros((4, 5, 3), np.uint8), "m")


@pytest.mark.parametrize("changes,error", [
    ({"depth_m": np.ones((5, 4), dtype=np.float32)}, "aligned"),
    ({"calibration_size": (5, 4)}, "Calibration resolution"),
    ({"alignment": "right"}, "rectified left"),
    ({"timestamp_ns": 1, "depth_timestamp_ns": 2}, "timestamps differ"),
    ({"confidence": np.ones((5, 4))}, "confidence"),
    ({"road_mask": np.ones((4, 5), dtype=np.float32)}, "road_mask"),
    ({"world_from_camera": np.diag([1, 1, -1, 1])}, "proper rigid"),
])
def test_rejects_misalignment_and_invalid_calibration(changes, error):
    with pytest.raises(ValueError, match=error):
        replace(frame(), **changes)


def test_aligned_point_cloud_matches_pinhole_and_rejects_other_coordinates():
    base = frame()
    r, c = np.indices(base.depth_m.shape)
    xyz = points_at(base, r.ravel(), c.ravel()).reshape(4, 5, 3)
    direct = replace(base, xyz_m=xyz)
    np.testing.assert_allclose(points_at(direct, np.array([2]), np.array([3])), [[.25, .2, 2]])
    with pytest.raises(ValueError, match="left pixel rays"):
        replace(base, xyz_m=xyz[..., [1, 0, 2]])
    with pytest.raises(ValueError, match="aligned depth"):
        replace(base, xyz_m=xyz + [0, 0, 1.0])
    with pytest.raises(ValueError, match="positive focal"):
        Intrinsics(0, 100, 20, 20)
