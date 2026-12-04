"""Run the planner adapter on a calibrated frame or rasterize a static scenario."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from .grid import rasterize
from .outputs import save_frame_result, save_grid, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rasterize_static(args):
    scenario = read_json(args.scenario)
    grid = rasterize(scenario)
    save_grid(args.output, scenario, grid)
    print(f"{grid.spec.shape[1]} columns by {grid.spec.shape[0]} rows · {args.output.resolve()}")


def load_input(args, pose):
    from inference.fan_dataset import fan_samples, load_fan_frame
    from inference.frames import load_frame

    if args.input is not None:
        frame, audit = load_frame(args.input), None
    else:
        sample = next((sample for sample in fan_samples(args.fan_root) if sample.frame_id == args.fan_frame), None)
        if sample is None:
            raise ValueError("Select a Fan frame such as dataset2/37 from the published inventory.")
        frame, audit = load_fan_frame(sample)
    if pose is not None:
        if frame.world_from_camera is not None:
            if not np.allclose(frame.world_from_camera, pose, rtol=0, atol=1e-5):
                raise ValueError("The supplied pose disagrees with the frame's calibrated world pose.")
        else:
            frame = replace(frame, world_from_camera=pose)
    return frame, audit


def run(args):
    import torch

    from .adapter import ROOT, process_frame
    from inference.reconstruction import camera_transform
    from inference.segmentation import BASELINE_THRESHOLD
    from pothole3d.segmentation import PotNet

    context = read_json(args.scenario)
    pose = camera_transform(read_json(args.world_from_camera)) if args.world_from_camera else None
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu.")
    checkpoint = args.checkpoint or ROOT / "checkpoints/potnet_potmix256.pt"
    config = args.inference_config or ROOT / "configs/potnet_potmix256_inference.json"
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    started = perf_counter()
    segmenter = PotNet(checkpoint, config, device=device)
    if args.inference_config is None:
        # Keep the checkpoint-verified dimensions and digest and use the Fan working cutoff.
        segmenter.config = replace(segmenter.config, threshold=BASELINE_THRESHOLD)
    model_load_ms = 1000 * (perf_counter() - started)
    measured = []
    for index in range(args.warmup + args.repeats):
        acquisition_start = perf_counter()
        frame, audit = load_input(args, pose)
        acquisition_ms = 1000 * (perf_counter() - acquisition_start)
        result = process_frame(frame, segmenter, context, source="fan2019" if audit else "stereo")
        row = {"acquisition_ms": acquisition_ms, **result.timings_ms,
               "total_ms": 1000 * (perf_counter() - acquisition_start)}
        if index == 0:
            first_frame_ms = row["total_ms"]
        if index >= args.warmup:
            measured.append(row)
    stats = {}
    for name in measured[0]:
        values = [row[name] for row in measured]
        stats[name] = {"mean": float(np.mean(values)), "median": float(np.median(values)),
                       "p95": float(np.percentile(values, 95))}
    export_start = perf_counter()
    save_frame_result(args.output, result, frame)
    export_ms = 1000 * (perf_counter() - export_start)
    summary = {
        "frame_id": frame.frame_id, "image_size_hw": list(frame.depth_m.shape), "frame_audit": audit,
        "hardware": {"cpu": platform.processor(), "device": device,
                     "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                     "torch": str(torch.__version__), "torch_cpu_threads": torch.get_num_threads()},
        "checkpoint_sha256": segmenter.config.checkpoint_sha256, "threshold": segmenter.config.threshold,
        "warmup_frames": args.warmup, "measured_frames": len(measured),
        "model_load_ms": model_load_ms, "first_frame_ms": first_frame_ms,
        "single_export_ms": export_ms, "latency_ms": stats,
        "serial_offline_fps": 1000 / stats["total_ms"]["mean"],
        "processing_only_fps": 1000 / stats["processing_ms"]["mean"],
        "scope": "The same saved frame is reloaded for each timing. Export is measured separately once.",
        "samples_ms": measured,
    }
    write_json(args.output / "timing.json", summary)
    print(f"{frame.frame_id} · {len(result.scenario['potholes'])} confirmed pothole(s) · "
          f"{stats['total_ms']['median']:.1f} ms median including offline load · {args.output.resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    static = commands.add_parser("rasterize", help="Convert an already mapped planner scenario into cells.")
    pipeline = commands.add_parser("run", help="Predict, reconstruct and rasterize a calibrated stereo frame.")
    for command in (static, pipeline):
        command.add_argument("--scenario", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help="A new output directory.")
    source = pipeline.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Calibrated Phase 2 NPZ frame.")
    source.add_argument("--fan-root", type=Path, help="Root containing Fan dataset1, dataset2 and dataset3.")
    pipeline.add_argument("--fan-frame", help="Fan frame ID, for example dataset2/37.")
    pipeline.add_argument("--world-from-camera", type=Path, help="Calibrated 4×4 optical-to-local_world matrix in JSON.")
    pipeline.add_argument("--checkpoint", type=Path)
    pipeline.add_argument("--inference-config", type=Path)
    pipeline.add_argument("--device", choices=("cpu", "cuda"))
    pipeline.add_argument("--warmup", type=int, default=0)
    pipeline.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "run":
        if bool(args.fan_root) != bool(args.fan_frame):
            parser.error("--fan-root and --fan-frame are used together.")
        if args.warmup < 0 or args.repeats < 1:
            parser.error("Use nonnegative warm-up and at least one measured repeat.")
    try:
        (rasterize_static if args.command == "rasterize" else run)(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(2, f"Segmentation to grid: {error}\n")


if __name__ == "__main__":
    main()
