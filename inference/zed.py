"""Read synchronized metric frames from a ZED camera or an SVO recording."""

from contextlib import closing
from pathlib import Path

import numpy as np

from .frames import Frame, rigid_pose
from .reconstruction import Intrinsics, camera_transform


def _measure_image(mat):
    array = mat.get_data()
    return (array[..., 0] if array.ndim == 3 and array.shape[-1] == 1 else array).copy()


def zed_frames(svo=None, *, start=0, vehicle_from_camera=None, world_from_tracking=None, xyz=False):
    try:
        import pyzed.sl as sl
    except ImportError as error:
        raise RuntimeError("Live and SVO input require the ZED SDK's compatible Python binding.") from error

    camera = sl.Camera()
    init = sl.InitParameters()
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
    if svo is not None:
        init.set_from_svo_file(str(Path(svo).resolve(strict=True)))
        init.svo_real_time_mode = False
    status = camera.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"ZED open failed: {status}")
    tracking_enabled = False
    try:
        if world_from_tracking is not None:
            world_from_tracking = camera_transform(world_from_tracking)
            params = sl.PositionalTrackingParameters()
            # The supplied anchor maps the SDK's initial optical tracking basis to Z-up.
            params.set_gravity_as_origin = False
            params.enable_area_memory = False
            status = camera.enable_positional_tracking(params)
            if status != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"ZED positional tracking failed: {status}")
            tracking_enabled = True
            pose = sl.Pose()
        if svo is not None:
            if not 0 <= start < camera.get_svo_number_of_frames():
                raise ValueError("Start frame is outside the SVO.")
            camera.set_svo_position(start)
        settings = camera.get_camera_information().camera_configuration
        left = settings.calibration_parameters.left_cam
        intrinsics = Intrinsics(left.fx, left.fy, left.cx, left.cy)
        image, depth, confidence = sl.Mat(), sl.Mat(), sl.Mat()
        point_cloud = sl.Mat() if xyz else None
        runtime = sl.RuntimeParameters()
        ordinal = start
        # Reuse SDK buffers across frames. Each Frame owns its RGB and measurement arrays.
        while True:
            status = camera.grab(runtime)
            if svo is not None and status == sl.ERROR_CODE.END_OF_SVOFILE_REACHED:
                return
            if status != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"ZED frame grab failed: {status}")
            # These reads refer to the same grab and therefore the same rectified image grid.
            retrieved = [
                camera.retrieve_image(image, sl.VIEW.LEFT),
                camera.retrieve_measure(depth, sl.MEASURE.DEPTH),
                camera.retrieve_measure(confidence, sl.MEASURE.CONFIDENCE),
            ]
            if point_cloud is not None:
                retrieved.append(camera.retrieve_measure(point_cloud, sl.MEASURE.XYZ))
            if any(result != sl.ERROR_CODE.SUCCESS for result in retrieved):
                raise RuntimeError(f"ZED data retrieval failed: {retrieved}")
            timestamp = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            world_from_camera = None
            if tracking_enabled and camera.get_position(pose, sl.REFERENCE_FRAME.WORLD) == sl.POSITIONAL_TRACKING_STATE.OK:
                # Convert SDK tracking coordinates to the supplied Z-up frame.
                tracked_pose = rigid_pose(pose.get_translation().get(), pose.get_orientation().get())
                world_from_camera = world_from_tracking @ tracked_pose
            yield Frame(
                f"{Path(svo).stem if svo is not None else 'live'}_{ordinal:06d}",
                np.ascontiguousarray(image.get_data()[..., 2::-1]), _measure_image(depth),
                intrinsics, timestamp_ns=timestamp, depth_timestamp_ns=timestamp,
                calibration_size=(settings.resolution.height, settings.resolution.width),
                confidence=_measure_image(confidence),
                xyz_m=point_cloud.get_data()[..., :3].copy() if point_cloud is not None else None,
                vehicle_from_camera=vehicle_from_camera, world_from_camera=world_from_camera,
            )
            ordinal += 1
    finally:
        if tracking_enabled:
            camera.disable_positional_tracking()
        camera.close()


def read_zed(svo=None, frame_index=0):
    """Return one aligned frame for the single-frame measurement command."""
    with closing(zed_frames(svo, start=frame_index)) as frames:
        frame = next(frames, None)
    if frame is None:
        raise RuntimeError("The requested ZED frame is unavailable.")
    return frame.rgb, frame.depth_m, frame.intrinsics, frame.confidence
