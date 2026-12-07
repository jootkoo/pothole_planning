"""Recompute BatchNorm statistics on training images and verify on validation."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from data.potmix import PotMixDataset
from models import PotNetSegmentation
from training.segmentation import BinaryMetrics, BinarySegmentationLoss, evaluate, save_checkpoint


def evaluate_sources(model, loader, criterion, device):
    result = evaluate(model, loader, criterion, device, per_image=True)
    meters = {}
    negative_fp = negative_pixels = 0
    for item in result.pop("images"):
        source = item["id"].split("/")[1]
        if source not in meters:
            meters[source] = BinaryMetrics()
        meter = meters[source]
        meter.tp += item["tp"]
        meter.fp += item["fp"]
        meter.fn += item["fn"]
        meter.tn += item["tn"]
        if item["tp"] + item["fn"] == 0:
            negative_fp += item["fp"]
            negative_pixels += item["fp"] + item["tn"]
    result["negative_fpr"] = negative_fp / negative_pixels if negative_pixels else None
    result["by_source"] = {name: meter.compute() for name, meter in meters.items()}
    return result


@torch.no_grad()
def update_running_statistics(model, loader, device):
    """Enable batch statistics while keeping dropout in evaluation mode."""
    model.eval()
    layers = {
        name: layer for name, layer in model.named_modules()
        if isinstance(layer, nn.BatchNorm2d) and layer.track_running_stats
    }
    momentum = {name: layer.momentum for name, layer in layers.items()}
    for layer in layers.values():
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    try:
        for batch in loader:
            model(batch["image"].to(device, non_blocking=True))
    finally:
        for name, layer in layers.items():
            layer.momentum = momentum[name]
        model.eval()
    return {
        f"{name}.{suffix}" for name in layers
        for suffix in ("running_mean", "running_var", "num_batches_tracked")
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--data-root", type=Path, help="Defaults to the checkpoint's data root")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new output directory.")
    has_cuda = torch.cuda.is_available()
    if args.device == "cuda" and not has_cuda:
        parser.error("CUDA is unavailable in this PyTorch installation.")
    device = torch.device(("cuda" if has_cuda else "cpu") if args.device == "auto" else args.device)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = payload["run_config"]
    torch.set_num_threads(config["threads"])
    model = PotNetSegmentation(**payload["model_config"]).to(device)
    model.load_state_dict(payload["model_state"])
    size = (config["height"], config["width"])
    data_root = args.data_root if args.data_root is not None else Path(config["data_root"])
    training = PotMixDataset(data_root, "training", size)
    validation = PotMixDataset(data_root, "validation", size)
    options = {
        "batch_size": config["batch_size"], "num_workers": config["workers"],
        "pin_memory": device.type == "cuda",
    }
    generator = torch.Generator().manual_seed(config["seed"])
    training_loader = DataLoader(training, shuffle=True, generator=generator, **options)
    validation_loader = DataLoader(validation, **options)
    criterion = BinarySegmentationLoss(config["dice_weight"])
    args.output.mkdir(parents=True)

    started = time.perf_counter()
    baseline = evaluate_sources(model, validation_loader, criterion, device)
    print(f"Original validation IoU {baseline['iou']:.4f}", flush=True)
    changed = update_running_statistics(model, training_loader, device)
    for name, value in model.state_dict().items():
        if name not in changed and not torch.equal(value.cpu(), payload["model_state"][name]):
            raise ValueError(f"Calibration unexpectedly changed {name}.")
    calibrated = evaluate_sources(model, validation_loader, criterion, device)
    report = {
        "source_checkpoint": str(args.checkpoint.resolve()), "position": payload["position"],
        "training_images_for_calibration": len(training), "official_validation_images": len(validation),
        "threshold": 0.5, "test_split_used": False, "device": str(device),
        "changed_buffers": sorted(changed), "original": baseline, "calibrated": calibrated,
        "elapsed_seconds": time.perf_counter() - started,
    }
    config = {
        **config, "data_root": str(data_root.resolve()),
        "batchnorm_calibration_images": len(training),
        "batchnorm_calibration_source": str(args.checkpoint.resolve()),
    }
    save_checkpoint(args.output / "calibrated.pt", model, None, payload["model_config"], config,
                    payload["position"], calibrated)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Calibrated validation IoU {calibrated['iou']:.4f}", flush=True)


if __name__ == "__main__":
    main()
