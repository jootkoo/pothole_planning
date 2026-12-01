"""Apply the frozen RGB cutoff and measure each detection with aligned ZED depth."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from inference.reconstruction import Intrinsics, reconstruct
from inference.segmentation import InferenceConfig, load_checkpoint_model, segment_rgb
from inference.zed import read_zed


def load_export(path):
    with np.load(path, allow_pickle=False) as frame:
        return (
            frame["left_rgb"], frame["depth_m"], Intrinsics(*frame["intrinsics"]),
            frame["world_from_camera"], frame.get("confidence"),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/potnet_potmix256.pt"))
    parser.add_argument("--inference-config", type=Path, default=Path("configs/potnet_potmix256_inference.json"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for the mask, cloud, and measurements.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--frame-npz", type=Path, help="Aligned left RGB, optical depth in meters, and calibration.")
    inputs.add_argument("--svo", type=Path, help="Read a recorded, calibrated ZED frame.")
    inputs.add_argument("--live", action="store_true", help="Grab one frame from a connected ZED.")
    parser.add_argument("--frame-index", type=int, default=0, help="Frame to read from the SVO.")
    parser.add_argument("--world-from-camera", type=Path, help="4x4 optical camera-to-Z-up world NPY for live or SVO.")
    parser.add_argument("--max-confidence", type=float, default=50.0, help="Maximum ZED error confidence, 0 to 100.")
    parser.add_argument("--min-valid-fraction", type=float, default=0.50, help="Required usable depth fraction per detection.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new output directory.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the project environment.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)

    if args.frame_npz is not None:
        rgb, depth_m, intrinsics, transform, confidence = load_export(args.frame_npz)
        source = args.frame_npz.name
    else:
        if args.world_from_camera is None:
            parser.error("Supply the calibrated camera-to-Z-up transform for the selected ZED frame.")
        transform = np.load(args.world_from_camera, allow_pickle=False)
        rgb, depth_m, intrinsics, confidence = read_zed(args.svo, args.frame_index)
        source = f"{args.svo.name} frame {args.frame_index}" if args.svo is not None else "ZED live"
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or rgb.shape[:2] != depth_m.shape:
        parser.error("The rectified HxWx3 uint8 RGB image and HxW depth map must use the same left-image grid.")

    config = InferenceConfig.load(args.inference_config)
    model, metadata = load_checkpoint_model(args.checkpoint, device)
    run = metadata["run_config"]
    config.verify(args.checkpoint, run)
    torch.set_num_threads(run["threads"])
    _, mask = segment_rgb(model, Image.fromarray(rgb), config, device)
    mask = mask.numpy()
    measurements, clouds, depth_valid_fraction = reconstruct(
        mask, depth_m, intrinsics, transform, confidence=confidence,
        max_confidence=args.max_confidence, min_valid_fraction=args.min_valid_fraction,
    )
    args.output.mkdir(parents=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output / "mask.png")
    xyz = np.concatenate(clouds) if clouds else np.empty((0, 3), dtype=np.float64)
    labels = np.repeat(np.arange(1, len(clouds) + 1), [len(points) for points in clouds])
    np.savez(args.output / "points.npz", xyz_m=xyz, component_id=labels)
    report = {
        "source": source, "checkpoint": args.checkpoint.name, "checkpoint_sha256": config.checkpoint_sha256,
        "threshold": config.threshold, "rgb_input_size": list(config.input_size),
        "left_image_size": list(mask.shape), "depth_unit": "meter", "world_axes": "XYZ with Z up",
        "valid_depth_fraction": depth_valid_fraction, "confidence_used": confidence is not None,
        "measurements": measurements,
    }
    (args.output / "measurements.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    measured = sum(item["status"] == "measured" for item in measurements)
    print(f"{measured} of {len(measurements)} components had usable aligned depth at cutoff {config.threshold:.2f}.")


if __name__ == "__main__":
    main()
