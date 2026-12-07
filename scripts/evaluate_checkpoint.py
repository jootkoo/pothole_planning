"""Audit a saved PotNet run on the official training and validation splits."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader, Subset

from data.potmix import PotMixDataset
from inference.segmentation import BASELINE_THRESHOLD, InferenceConfig, infer_probabilities, load_checkpoint_model
from scripts.train_segmentation import save_predictions
from training.segmentation import BinaryMetrics, BinarySegmentationLoss, select_overfit_items


HISTOGRAM_BINS = 100


def segmentation_metrics(counts):
    metrics = BinaryMetrics()
    metrics.tp, metrics.fp, metrics.fn, metrics.tn = map(int, counts)
    pixels = sum(counts)
    return {
        **metrics.compute(),
        "predicted_area_fraction": float((metrics.tp + metrics.fp) / pixels),
        "target_area_fraction": float((metrics.tp + metrics.fn) / pixels),
    }


def split_metrics(rows):
    counts = [sum(row[key] for row in rows) for key in ("tp", "fp", "fn", "tn")]
    negatives = [row for row in rows if row["tp"] + row["fn"] == 0]
    negative_pixels = sum(row["fp"] + row["tn"] for row in negatives)
    negative_fp = sum(row["fp"] for row in negatives)
    crack_negatives = [row for row in negatives if row["crack_only"]]
    crack_pixels = sum(row["fp"] + row["tn"] for row in crack_negatives)
    crack_fp = sum(row["fp"] for row in crack_negatives)
    return {
        **segmentation_metrics(counts),
        "images": len(rows),
        "negative_images": len(negatives),
        "negative_images_with_false_positives": sum(row["fp"] > 0 for row in negatives),
        "negative_false_positive_pixels": negative_fp,
        "negative_false_positive_pixel_fraction": (
            negative_fp / negative_pixels if negative_pixels else None
        ),
        "crack_only_images": len(crack_negatives),
        "crack_only_images_with_false_positives": sum(row["fp"] > 0 for row in crack_negatives),
        "crack_only_false_positive_pixels": crack_fp,
        "crack_only_false_positive_pixel_fraction": crack_fp / crack_pixels if crack_pixels else None,
    }


@torch.inference_mode()
def audit_split(model, dataset, split, device, batch_size, workers, output, *, threshold=BASELINE_THRESHOLD):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")
    rows = []
    sources = defaultdict(list)
    score_counts = np.zeros((2, HISTOGRAM_BINS), dtype=np.int64)
    score_sums = np.zeros(2)

    for batch_number, batch in enumerate(loader, start=1):
        scores = infer_probabilities(model, batch["image"], device).cpu().numpy()
        masks = batch["mask"].numpy().astype(bool)
        for sample_id, score, truth in zip(batch["id"], scores, masks):
            prediction = score >= threshold
            tp = np.count_nonzero(prediction & truth)
            fp = np.count_nonzero(prediction & ~truth)
            fn = np.count_nonzero(~prediction & truth)
            tn = truth.size - tp - fp - fn
            source = sample_id.split("/")[1]
            crack_only = False
            if tp + fn == 0:
                with Image.open(dataset.samples[len(rows)].mask) as mask:
                    # The loader has already verified the palette. Green
                    # distinguishes crack-labeled negatives from plain negatives.
                    crack_only = mask.convert("RGB").getchannel("G").getbbox() is not None
            row = {"id": sample_id, "source": source, "crack_only": crack_only,
                   **segmentation_metrics((tp, fp, fn, tn))}
            rows.append(row)
            sources[source].append(row)

            # Bin 99 includes a saturated score of exactly 1.0.
            for label, labeled_scores in enumerate((score[~truth], score[truth])):
                bins = np.minimum((labeled_scores * HISTOGRAM_BINS).astype(np.int64), HISTOGRAM_BINS - 1)
                score_counts[label] += np.bincount(bins, minlength=HISTOGRAM_BINS)
                score_sums[label] += labeled_scores.sum(dtype=np.float64)
        if batch_number % 64 == 0 or batch_number == len(loader):
            print(f"{split} evaluated {len(rows)}/{len(dataset)}", flush=True)

    with (output / f"{split}_per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    preview_ids = []
    for records in sources.values():
        positives = sorted((row for row in records if row["tp"] + row["fn"]),
                           key=lambda row: row["iou"])
        if positives:
            preview_ids.append(positives[len(positives) // 2]["id"])
    positives = [row for row in rows if row["tp"] + row["fn"]]
    if positives:
        preview_ids.append(max(positives, key=lambda row: row["iou"])["id"])
    negatives = [row for row in rows if row["tp"] + row["fn"] == 0]
    if negatives:
        preview_ids.extend([max(negatives, key=lambda row: row["fp"])["id"],
                            min(negatives, key=lambda row: row["fp"])["id"]])
    indexes = {row["id"]: index for index, row in enumerate(rows)}
    preview_items = [dataset[indexes[sample_id]] for sample_id in dict.fromkeys(preview_ids)]
    save_predictions(model, preview_items, device, output / f"{split}_previews.png", threshold=threshold)

    histograms = {}
    for label, name in enumerate(("background", "pothole")):
        pixel_count = int(score_counts[label].sum())
        histograms[name] = {
            "pixels": pixel_count,
            "mean_score": float(score_sums[label] / pixel_count) if pixel_count else None,
            "bin_counts": score_counts[label].tolist(),
        }
    return {
        "overall": split_metrics(rows),
        "by_source": {source: split_metrics(records) for source, records in sorted(sources.items())},
        "score_histograms": histograms,
        "preview_ids": [item["id"] for item in preview_items],
        "preview_selection": "Median positive IoU per source, best positive, and both negative FP extremes.",
    }


def probe_trained_model(model, dataset, device, *, dice_weight=1.0, dice_reduction="batch"):
    """Measure fixed training examples without updating the checkpoint."""
    items = select_overfit_items(dataset, 4)
    images = torch.stack([item["image"] for item in items]).to(device)
    targets = torch.stack([item["mask"] for item in items]).to(device)
    weights = {name: parameter for name, parameter in model.named_parameters()
               if name.endswith(".weight")}
    logits = model(images)
    loss = BinarySegmentationLoss(dice_weight, dice_reduction=dice_reduction)(logits, targets)
    gradients = torch.autograd.grad(loss, tuple(weights.values()))
    gradient_norms = {name: float(gradient.norm())
                      for name, gradient in zip(weights, gradients)}
    if not np.isfinite(list(gradient_norms.values())).all():
        raise FloatingPointError("Non-finite gradient norm on the training probe.")

    order = torch.randperm(images.shape[-2] * images.shape[-1], generator=torch.Generator().manual_seed(0))
    scrambled = images.flatten(2).index_select(2, order.to(device)).reshape_as(images)
    with torch.inference_mode():
        changes = {
            name: float((logits - model(changed)).abs().mean())
            for name, changed in {"different_image": images.roll(1, dims=0),
                                  "spatially_scrambled": scrambled,
                                  "blank": torch.zeros_like(images)}.items()
        }
    return {"ids": [item["id"] for item in items], "loss": float(loss.detach()),
            "dice_weight": dice_weight, "dice_reduction": dice_reduction,
            "weight_gradient_l2": gradient_norms, "mean_absolute_logit_change": changes}



@torch.inference_mode()
def compare_pothole600_inputs(model, validation, device, batch_size, workers, *, threshold=BASELINE_THRESHOLD):
    """Score both inputs against the same masks on the checkpoint's training grid."""
    indices = [index for index, pair in enumerate(validation.samples)
               if pair.sample_id.split("/")[1] == "pothole600"]
    if not indices:
        raise ValueError("Pothole-600 is missing from the validation split.")

    native_size = (400, 400)
    native = PotMixDataset(validation.root, "validation", native_size)
    if native.samples != validation.samples:
        raise ValueError("The datasets must have identical sample order.")
    options = {
        "batch_size": batch_size, "num_workers": workers, "pin_memory": device.type == "cuda",
    }
    baseline_loader = DataLoader(Subset(validation, indices), **options)
    native_loader = DataLoader(Subset(native, indices), **options)
    baseline = BinaryMetrics(threshold=threshold)
    larger_input = BinaryMetrics(threshold=threshold)
    for batch, native_batch in zip(baseline_loader, native_loader, strict=True):
        targets = batch["mask"].to(device, non_blocking=True)
        baseline.update(model(batch["image"].to(device, non_blocking=True)), targets)
        logits = model(native_batch["image"].to(device, non_blocking=True))
        logits = interpolate(logits, size=validation.image_size, mode="bilinear", align_corners=False)
        larger_input.update(logits, targets)
    return {
        "images": len(indices),
        "scoring_size": validation.image_size,
        "training_size": {"input_size": validation.image_size, **baseline.compute()},
        "native_size": {"input_size": native_size, **larger_input.compute()},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, help="Defaults to the path stored in the checkpoint.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the evaluation.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, help="Defaults to the checkpoint training batch size.")
    parser.add_argument("--validation-only", action="store_true", help="Skip the training split and gradient probe.")
    parser.add_argument("--inference-config", type=Path, help="Apply a saved calibrated cutoff on the evaluation grid.")
    parser.add_argument("--compare-pothole600-inputs", action="store_true",
                        help="Compare the checkpoint input size with 400x400 against identical validation masks.")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment.")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )

    model, checkpoint = load_checkpoint_model(args.checkpoint, device)
    model_config = checkpoint["model_config"]
    run_config = checkpoint["run_config"]
    position = checkpoint["position"]
    if model_config.get("decoder_mode") != "residual":
        parser.error("Use a checkpoint saved by training with --decoder-mode residual.")
    image_size = (run_config["height"], run_config["width"])
    data_root = args.data_root if args.data_root is not None else Path(run_config["data_root"])
    batch_size = args.batch_size if args.batch_size is not None else run_config["batch_size"]
    if batch_size < 1:
        parser.error("The evaluation batch size must be positive.")
    threshold = BASELINE_THRESHOLD
    if args.inference_config is not None:
        config = InferenceConfig.load(args.inference_config)
        config.verify(args.checkpoint, run_config)
        threshold = config.threshold
    torch.set_num_threads(run_config["threads"])

    splits = ("validation",) if args.validation_only else ("training", "validation")
    datasets = {split: PotMixDataset(data_root, split, image_size) for split in splits}
    args.output.mkdir(parents=True)
    started = perf_counter()
    report = {
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_position": position,
        "model_config": model_config,
        "data_root": str(data_root.resolve()),
        "image_size": image_size,
        "batch_size": batch_size,
        "workers": run_config["workers"],
        "device": str(device),
        "threshold": threshold,
        "score_histogram_bin_edges": np.linspace(0, 1, HISTOGRAM_BINS + 1).tolist(),
        "splits": {},
    }
    for split, dataset in datasets.items():
        report["splits"][split] = audit_split(
            model, dataset, split, device, batch_size, run_config["workers"], args.output, threshold=threshold,
        )
    if "training" in datasets:
        report["trained_model_probe"] = probe_trained_model(
            model, datasets["training"], device, dice_weight=run_config.get("dice_weight", 1.0),
            dice_reduction=run_config.get("dice_reduction", "batch"),
        )
    if args.compare_pothole600_inputs:
        report["pothole600_input_comparison"] = compare_pothole600_inputs(
            model, datasets["validation"], device, batch_size, run_config["workers"], threshold=threshold,
        )
    report["elapsed_seconds"] = perf_counter() - started
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved checkpoint evaluation to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
