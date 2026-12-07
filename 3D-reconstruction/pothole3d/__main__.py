"""Phase 2 command-line tools for processing, validation and profiling."""

import argparse
from contextlib import closing
import itertools
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from ._potnet import CHECKPOINT, INFERENCE_CONFIG, load_frame, zed_frames
from .fan_evaluation import add_command as add_fan_command
from .pipeline import compare_regions, load_policies, process_frame, save_result, write_json
from .segmentation import PotNet
from .synthetic import Cavity, photo_demo, render, save_frame
from .validation import evaluate_geometry


def frame_source(args):
    if args.input is not None:
        paths = sorted(args.input.glob("*.npz")) if args.input.is_dir() else [args.input]
        if not paths:
            raise ValueError("The input directory has no NPZ frames.")
        for path in paths:
            yield load_frame(path)
        return

    vehicle_pose = np.load(args.vehicle_from_camera, allow_pickle=False) if args.vehicle_from_camera else None
    tracking_anchor = np.load(args.world_from_tracking, allow_pickle=False) if args.world_from_tracking else None
    yield from zed_frames(args.svo, start=args.start, vehicle_from_camera=vehicle_pose,
                          world_from_tracking=tracking_anchor, xyz=args.xyz)


def model_for(args):
    return PotNet(args.checkpoint, args.inference_config, device=args.device)


def run(args):
    policies = load_policies(args.settings)
    segmenter = model_for(args) if args.mask != "ground-truth" else None
    args.output.mkdir(parents=True, exist_ok=False)
    with closing(frame_source(args)) as frames:
        for index in itertools.count() if args.limit is None else range(args.limit):
            started = perf_counter()
            frame = next(frames, None)
            acquisition = (perf_counter() - started) * 1000
            if frame is None:
                break
            base = args.output / f"{index:06d}"
            if args.mask == "both":
                if frame.ground_truth_mask is None:
                    raise ValueError(f"{frame.frame_id} has no ground_truth_mask for comparison.")
                gt, gt_mask, gt_regions = process_frame(frame, None, *policies, acquisition_ms=acquisition, ground_truth=True)
                pred, mask, regions = process_frame(frame, segmenter, *policies, acquisition_ms=acquisition)
                save_result(base / "ground_truth", frame, gt, gt_mask, gt_regions, figures=args.figures)
                save_result(base / "potnet", frame, pred, mask, regions, figures=args.figures)
                write_json(base / "comparison.json", compare_regions(regions, gt_regions, mask.shape))
            else:
                pred, mask, regions = process_frame(
                    frame, segmenter, *policies, acquisition_ms=acquisition, ground_truth=args.mask == "ground-truth",
                )
                save_result(base, frame, pred, mask, regions, figures=args.figures)
            print(f"{frame.frame_id} · {len(regions)} retained component(s) · {base.resolve()}", flush=True)


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def benchmark(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a new benchmark output path: {args.output}")
    started = perf_counter()
    segmenter = model_for(args)
    model_load = (perf_counter() - started) * 1000
    policies = load_policies(args.settings)
    recorded = []
    for index in range(args.warmup + args.repeats):
        started = perf_counter()
        frame = load_frame(args.input)
        acquisition = (perf_counter() - started) * 1000
        report, _, _ = process_frame(frame, segmenter, *policies, acquisition_ms=acquisition)
        if index >= args.warmup:
            recorded.append(report["timings_ms"])
    stats = {}
    for name in recorded[0]:
        values = [item[name] for item in recorded]
        stats[name] = {"mean": float(np.mean(values)), "median": float(np.median(values)),
                       "p95": float(np.percentile(values, 95))}
    summary = {
        "frame_id": frame.frame_id, "image_size_hw": list(frame.depth_m.shape),
        "hardware": {"CPU": cpu_name(), "device": str(segmenter.device),
                     "GPU": torch.cuda.get_device_name(segmenter.device) if segmenter.device.type == "cuda" else None,
                     "torch": str(torch.__version__), "threads": torch.get_num_threads()},
        "warmup_frames": args.warmup, "measured_frames": len(recorded),
        "model_load_ms": model_load, "latency_ms": stats, "throughput_fps": 1000 / stats["total_ms"]["mean"],
        "timing_scope": "Offline NPZ load, PotNet, restoration, reconstruction and severity. Figure and file export excluded.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{summary['throughput_fps']:.2f} frames/s · {args.output.resolve()}")


def make_demo(args):
    args.output.mkdir(parents=True, exist_ok=False)
    if args.photo:
        cavity = photo_demo(args.output / "photo_with_synthetic_depth.npz")
        print(f"Photo with simulated depth · known opening {cavity.length:.3f} × {cavity.width:.3f} m")
        return
    for name, cavity, grade in (
        ("shallow", Cavity(1.8, 0, 0.36, 0.26, 0.01), 0),
        ("inclined", Cavity(1.8, 0, 0.36, 0.26, 0.08), 15),
        ("raised", Cavity(1.8, 0, 0.36, 0.26, -0.08), 0),
    ):
        save_frame(args.output / f"{name}.npz", render([cavity], frame_id=name, grade_deg=grade))
    print(f"Three calibrated synthetic frames · {args.output.resolve()}")


def validate(args):
    result = evaluate_geometry()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, result)
    print(f"{result['cases_passed']} of {len(result['results'])} geometry cases passed")
    if result["cases_passed"] != len(result["results"]):
        raise SystemExit(1)


def inference_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--inference-config", type=Path, default=INFERENCE_CONFIG)
    parser.add_argument("--settings", type=Path, help="Optional JSON geometry and severity overrides.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    processing = commands.add_parser("run", help="Process offline frames, live ZED, or an SVO.")
    source = processing.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="A single NPZ frame or a directory of NPZ frames.")
    source.add_argument("--svo", type=Path)
    source.add_argument("--live", action="store_true")
    processing.add_argument("--start", type=int, default=0, help="Initial frame index for SVO playback.")
    processing.add_argument("--limit", type=int)
    processing.add_argument("--world-from-tracking", type=Path, help="Calibrated Z-up pose of the SDK tracking origin.")
    processing.add_argument("--vehicle-from-camera", type=Path, help="Calibrated optical camera-to-vehicle NPY.")
    processing.add_argument("--xyz", action="store_true", help="Use the aligned ZED optical XYZ cloud directly.")
    processing.add_argument("--mask", choices=("potnet", "ground-truth", "both"), default="potnet")
    processing.add_argument("--figures", action=argparse.BooleanOptionalAction, default=True)
    processing.add_argument("--output", type=Path, required=True)
    inference_arguments(processing)
    processing.set_defaults(action=run)

    profile = commands.add_parser("benchmark", help="Profile one saved frame repeatedly without exporting figures.")
    profile.add_argument("--input", type=Path, required=True)
    profile.add_argument("--output", type=Path, required=True)
    profile.add_argument("--repeats", type=int, default=25)
    profile.add_argument("--warmup", type=int, default=3)
    inference_arguments(profile)
    profile.set_defaults(action=benchmark)

    demo = commands.add_parser("make-demo", help="Generate calibrated synthetic depth examples.")
    demo.add_argument("--photo", action="store_true", help="Pair the local Pothole-600 frame 0169 with synthetic stereo depth.")
    demo.add_argument("--output", type=Path, required=True)
    demo.set_defaults(action=make_demo)

    geometry = commands.add_parser("validate-geometry", help="Compare measured geometry with known ray-cast surfaces.")
    geometry.add_argument("--output", type=Path, required=True)
    geometry.set_defaults(action=validate)
    add_fan_command(commands)
    args = parser.parse_args(argv)
    if args.command == "run":
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive.")
        if args.start < 0 or (args.start and args.svo is None):
            parser.error("--start must be nonnegative and is used with --svo.")
        if args.live and args.limit is None:
            parser.error("Use --limit to specify the number of live frames.")
        if args.input is None and args.mask != "potnet":
            parser.error("Ground-truth masks are supplied through offline NPZ input.")
        if args.input is not None and (args.world_from_tracking or args.vehicle_from_camera or args.xyz):
            parser.error("Offline calibration and optional XYZ must be provided in the frame export.")
        if args.start and args.world_from_tracking:
            parser.error("Start tracked playback at the calibrated origin, frame zero.")
    if args.command == "benchmark" and (args.warmup < 0 or args.repeats < 1):
        parser.error("Use nonnegative warm-up and positive measured frame counts.")
    if getattr(args, "device", "cpu") == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    try:
        args.action(args)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(2, f"Phase 2: {error}\n")


if __name__ == "__main__":
    main()
