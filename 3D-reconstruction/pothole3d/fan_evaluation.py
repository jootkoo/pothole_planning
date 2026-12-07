"""Compare frozen PotNet models on aligned Fan stereo frames."""

from argparse import BooleanOptionalAction
from dataclasses import asdict, replace
from pathlib import Path
import platform
import re
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from evaluation.thresholds import pixel_counts
from inference.fan_dataset import fan_samples, load_fan_frame
from inference.segmentation import BASELINE_THRESHOLD, binary_mask

from ._potnet import CHECKPOINT, INFERENCE_CONFIG
from .fan_overlap import audit_overlap
from .fan_reporting import export_csv, save_aggregate_figure, save_segmentation_figure, summarize_records
from .pipeline import compare_regions, load_policies, process_frame, process_mask, save_result, write_json
from .segmentation import PotNet


def comparisons(frame, audit, models, policies, base, acquisition_ms, figures):
    # Hold the stereo measurements fixed so the comparison isolates mask effects.
    reference, truth, reference_regions = process_frame(
        frame, None, *policies, acquisition_ms=acquisition_ms, ground_truth=True,
    )
    reference["fan"] = audit
    save_result(base / "reference", frame, reference, truth, reference_regions, figures=figures)
    reference_reliable = sum(region.result["measurement_reliable"] for region in reference_regions)
    for name, model in models.items():
        # One model pass supplies both cutoff comparisons and both pixel grids.
        scores, restored, timing = model.predict_probabilities(frame.rgb)
        height, width = model.config.input_size
        grid_truth = np.asarray(Image.fromarray(truth).resize((width, height), Image.Resampling.NEAREST))
        cutoffs = sorted({BASELINE_THRESHOLD, model.config.threshold})
        native = pixel_counts(restored.numpy(), truth, cutoffs)
        grid = pixel_counts(scores.numpy(), grid_truth, cutoffs)
        for cutoff, native_counts, grid_counts in zip(cutoffs, native, grid, strict=True):
            config = replace(model.config, threshold=cutoff)
            started = perf_counter()
            mask = binary_mask(restored, cutoff).numpy()
            elapsed = (perf_counter() - started) * 1000
            report, regions = process_mask(
                frame, mask, *policies, config=config, acquisition_ms=acquisition_ms,
                timing={**timing, "restoration_ms": timing["restoration_ms"] + elapsed},
            )
            fixed = cutoff == BASELINE_THRESHOLD
            operational = cutoff == model.config.threshold
            policy = "fixed_and_operational" if fixed and operational else ("fixed" if fixed else "operational")
            report["fan"] = audit
            report["segmentation"].update({"model": name, "cutoff_policy": policy})
            comparison = compare_regions(regions, reference_regions, truth.shape)
            folder = base / name / f"at_{cutoff}"
            save_result(folder, frame, report, mask, regions, figures=figures)
            write_json(folder / "comparison.json", comparison)
            if figures:
                save_segmentation_figure(folder / "segmentation.png", frame, mask, restored.numpy(),
                                         f"{frame.frame_id} · {name} · cutoff {cutoff:g}")
            yield {
                "frame_id": frame.frame_id, "subset": audit["subset"], "model": name,
                "threshold": cutoff, "policy": policy, "checkpoint_sha256": config.checkpoint_sha256,
                "native": native_counts.tolist(), "model_grid": grid_counts.tolist(),
                "valid_xyz_fraction": audit["valid_xyz_fraction"], "comparison": comparison,
                "reference_reliable": reference_reliable,
                "predicted_reliable": sum(region.result["measurement_reliable"] for region in regions),
                "timings_ms": report["timings_ms"],
            }


def evaluate(args):
    from scipy.io.matlab import MatReadError

    inventory = {sample.frame_id: sample for sample in fan_samples(args.data_root)}
    requested = tuple(dict.fromkeys(args.frame or inventory))
    unknown = set(requested) - inventory.keys()
    if unknown:
        raise ValueError(f"Unknown Fan frame IDs: {', '.join(sorted(unknown))}.")
    model_args = args.model or [("published", CHECKPOINT, INFERENCE_CONFIG)]
    models = {}
    for name, checkpoint, config in model_args:
        if re.fullmatch(r"[A-Za-z0-9_-]+", name) is None or name in models:
            raise ValueError("Model names must be unique and use only letters, digits, underscores or hyphens.")
        models[name] = PotNet(checkpoint, config, device=args.device)

    policies = load_policies(args.settings)
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    records, exclusions, usable, audits = [], [], [], []
    for frame_id in requested:
        sample = inventory[frame_id]
        acquired = perf_counter()
        try:
            frame, audit = load_fan_frame(sample)
        except (OSError, ValueError, MatReadError, NotImplementedError) as error:
            exclusions.append({"frame_id": frame_id, "reason": str(error)})
            print(f"Excluded {frame_id}: {error}", flush=True)
            continue
        acquisition_ms = (perf_counter() - acquired) * 1000
        if not usable:
            for model in models.values():
                for _ in range(2):
                    model.predict_probabilities(frame.rgb)
        base = args.output / "frames" / sample.subset / f"{sample.index:02}"
        records.extend(comparisons(frame, audit, models, policies, base, acquisition_ms, args.figures))
        audits.append(audit)
        usable.append(sample)
        print(f"{frame_id} · {len(usable)}/{len(requested)} measured", flush=True)

    write_json(args.output / "frame_audit.json", {"frames": audits, "excluded": exclusions})
    if not usable:
        raise ValueError("No requested Fan frames passed ingestion. See frame_audit.json.")
    overlap = audit_overlap(usable, args.potmix_root, args.output / "overlap_preview.png") if args.potmix_root else None
    if overlap is not None:
        write_json(args.output / "overlap.json", overlap)
    for row in records:
        row["overlap_flagged"] = overlap["frames"][row["frame_id"]]["flagged"] if overlap is not None else None

    summaries = summarize_records(records)
    export_csv(args.output, records, summaries)
    if args.figures:
        save_aggregate_figure(args.output / "metrics.png", summaries)
    write_json(args.output / "summary.json", {
        "dataset": "fan2019", "data_root": str(args.data_root), "requested_frames": len(requested),
        "usable_frames": len(usable), "excluded_frames": exclusions,
        "overlap_audited": overlap is not None,
        "overlap_flagged_frames": sum(item["flagged"] for item in overlap["frames"].values()) if overlap else None,
        "checkpoint_configs": {name: asdict(model.config) for name, model in models.items()},
        "geometry_policy": asdict(policies[0]), "severity_policy": asdict(policies[1]),
        "matching": "Greedy one-to-one matching in descending native pixel IoU, requiring positive intersection.",
        "measurement_reference": "Labeled mask on the same Fan stereo XYZ. Delta summaries require both measurements reliable.",
        "timing_scope": "Offline MAT and image load plus one inference, mask restoration, geometry and severity per condition. "
                        "Two model warm-ups, drawing, file export and overlap audit are outside stage timings.",
        "hardware": {"processor": platform.processor(), "device": args.device, "torch": str(torch.__version__),
                     "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None},
        "wall_seconds": perf_counter() - started,
        "results": summaries,
    })
    print(f"Saved {len(usable)} measured frames and {len(exclusions)} exclusions to {args.output.resolve()}.", flush=True)


def add_command(commands):
    parser = commands.add_parser("fan-evaluate", help="Compare checkpoints and 3D measurements on Fan 2019.")
    parser.add_argument("--data-root", type=Path, required=True, help="Folder containing Fan's dataset1, dataset2 and dataset3.")
    parser.add_argument("--frame", action="append", help="Limit to a frame ID such as dataset1/01. Repeat to select several.")
    parser.add_argument("--model", nargs=3, action="append", metavar=("NAME", "CHECKPOINT", "CONFIG"),
                        help="Add a checkpoint and its frozen inference JSON. Defaults to the published PotNet.")
    parser.add_argument("--potmix-root", type=Path, help="Audit image overlap against the three official PotMix splits.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--settings", type=Path, help="Optional documented Phase 2 geometry and severity settings.")
    parser.add_argument("--figures", action=BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the Fan evaluation.")
    parser.set_defaults(action=evaluate)
