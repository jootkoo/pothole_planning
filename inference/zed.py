"""Read synchronized left RGB, metric Z depth and calibration with the ZED SDK."""

from pathlib import Path

import numpy as np

from inference.reconstruction import Intrinsics


def read_zed(svo=None, frame_index=0):
    try:
        import pyzed.sl as sl
    except ImportError as error:
        raise RuntimeError("Install the ZED SDK Python API to use a camera or SVO recording.") from error

    camera = sl.Camera()
    init = sl.InitParameters()
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
    if svo is not None:
        init.set_from_svo_file(str(Path(svo).resolve()))
        init.svo_real_time_mode = False
    status = camera.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"Could not open the ZED input ({status}).")
    try:
        if svo is not None:
            if not 0 <= frame_index < camera.get_svo_number_of_frames():
                raise ValueError("Frame index is outside the SVO recording.")
            camera.set_svo_position(frame_index)
        status = camera.grab(sl.RuntimeParameters())
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Could not grab the requested ZED frame ({status}).")
        left = sl.Mat()
        depth = sl.Mat()
        confidence = sl.Mat()
        for status in (
            camera.retrieve_image(left, sl.VIEW.LEFT),
            camera.retrieve_measure(depth, sl.MEASURE.DEPTH),
            camera.retrieve_measure(confidence, sl.MEASURE.CONFIDENCE),
        ):
            if status != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"ZED could not retrieve the synchronized frame ({status}).")

        params = camera.get_camera_information().camera_configuration.calibration_parameters.left_cam
        intrinsics = Intrinsics(params.fx, params.fy, params.cx, params.cy)
        rgb = np.ascontiguousarray(left.get_data()[..., 2::-1])
        depth_m = depth.get_data().copy()
        confidence_map = confidence.get_data().copy()
        if depth_m.ndim == 3 and depth_m.shape[-1] == 1:
            depth_m = depth_m[..., 0]
        if confidence_map.ndim == 3 and confidence_map.shape[-1] == 1:
            confidence_map = confidence_map[..., 0]
        return rgb, depth_m, intrinsics, confidence_map
    finally:
        camera.close()
