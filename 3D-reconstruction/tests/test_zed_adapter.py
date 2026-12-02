import sys
from types import ModuleType, SimpleNamespace as NS

import numpy as np

from pothole3d._potnet import zed_frames
from inference.zed import read_zed


def test_optional_adapter_preserves_synchronized_left_grid_and_track_validity(tmp_path, monkeypatch):
    rig = tmp_path / "fake.svo2"
    rig.touch()
    height, width = 3, 4
    rgb = np.zeros((height, width, 4), dtype=np.uint8)
    rgb[..., :3] = [11, 22, 33]
    depth = np.full((height, width, 1), 2, dtype=np.float32)
    v, u = np.indices((height, width))
    xyz = np.stack(((u - 1.5) / 5, (v - 1) / 5, depth[..., 0], np.zeros_like(u)), axis=-1)
    events = []

    class Params:
        def set_from_svo_file(self, path):
            events.append(path)

    class Mat:
        def get_data(self):
            return self.image

    class Camera:
        current = 0

        def open(self, init):
            assert init.coordinate_units == 1 and init.coordinate_system == 2
            assert not init.svo_real_time_mode
            return 0

        def enable_positional_tracking(self, params):
            assert not params.set_gravity_as_origin
            return 0

        def disable_positional_tracking(self):
            events.append("tracking closed")

        def get_svo_number_of_frames(self):
            return 2

        def set_svo_position(self, ordinal):
            assert ordinal == 0

        def get_camera_information(self):
            return NS(camera_configuration=NS(
                resolution=NS(width=width, height=height),
                calibration_parameters=NS(left_cam=NS(fx=10, fy=10, cx=1.5, cy=1)),
            ))

        def grab(self, _runtime):
            self.current += 1
            return 0 if self.current <= 2 else 1

        def retrieve_image(self, target, view):
            assert view == "left"
            target.image = rgb
            return 0

        def retrieve_measure(self, target, measure):
            target.image = {"z": depth, "confidence": np.zeros_like(depth), "xyz": xyz}[measure]
            return 0

        def get_timestamp(self, ref):
            assert ref == "image"
            return NS(get_nanoseconds=lambda: self.current)

        def get_position(self, pose, ref):
            assert ref == "world"
            pose.get_translation = lambda: NS(get=lambda: [1, 0, 0])
            pose.get_orientation = lambda: NS(get=lambda: [0, 0, 0, 1])
            return "ok" if self.current == 1 else "searching"

        def close(self):
            events.append("camera closed")

    pyzed = ModuleType("pyzed")
    pyzed.__path__ = []
    sdk = ModuleType("pyzed.sl")
    sdk.Camera = Camera
    sdk.InitParameters = sdk.PositionalTrackingParameters = sdk.RuntimeParameters = sdk.Pose = Params
    sdk.Mat = Mat
    sdk.UNIT, sdk.COORDINATE_SYSTEM, sdk.DEPTH_MODE = NS(METER=1), NS(IMAGE=2), NS(NEURAL=3)
    sdk.ERROR_CODE = NS(SUCCESS=0, END_OF_SVOFILE_REACHED=1)
    sdk.VIEW, sdk.MEASURE = NS(LEFT="left"), NS(DEPTH="z", CONFIDENCE="confidence", XYZ="xyz")
    sdk.REFERENCE_FRAME, sdk.POSITIONAL_TRACKING_STATE = NS(WORLD="world"), NS(OK="ok")
    sdk.TIME_REFERENCE = NS(IMAGE="image")
    pyzed.sl = sdk
    monkeypatch.setitem(sys.modules, "pyzed", pyzed)
    monkeypatch.setitem(sys.modules, "pyzed.sl", sdk)
    frames = list(zed_frames(rig, world_from_tracking=np.eye(4), vehicle_from_camera=np.eye(4), xyz=True))
    assert len(frames) == 2 and events[-2:] == ["tracking closed", "camera closed"]
    assert frames[0].depth_timestamp_ns == frames[0].timestamp_ns == 1
    assert frames[0].rgb[0, 0].tolist() == [33, 22, 11]
    np.testing.assert_array_equal(frames[0].depth_m, depth[..., 0])
    np.testing.assert_array_equal(frames[0].world_from_camera[:3, 3], [1, 0, 0])
    assert frames[1].world_from_camera is None

    left, depth_m, intrinsics, confidence = read_zed(rig)
    np.testing.assert_array_equal(left, frames[0].rgb)
    np.testing.assert_array_equal(depth_m, frames[0].depth_m)
    np.testing.assert_array_equal(confidence, frames[0].confidence)
    assert intrinsics == frames[0].intrinsics
    assert events[-1] == "camera closed"
