"""Train a small CPU CNN to pick A* or RRT from five aligned road masks."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import shapely
from shapely.geometry import Polygon

from build_three_class_dataset import check_features, read_rows, reconstruct_scenario
from train import CLASSES, ROOT, evaluate, split_rows, write_plots
from common import rect
from ScenarioGenerator.feature_extractor import extract
from ScenarioGenerator.vehicle_generator import DEFAULT_VEHICLES


CHANNELS = ('road', 'potholes', 'traffic', 'start', 'goal')
CELL_M = 0.5
HEIGHT, WIDTH = 48, 160


def rasterize(data):
    road = Polygon(data['road']['boundary'])
    xmin, ymin, xmax, ymax = road.bounds
    if xmax - xmin >= WIDTH * CELL_M or ymax - ymin >= HEIGHT * CELL_M:
        raise ValueError(f"{data['id']} does not fit the fixed grid")
    # Center the bounding box while preserving world-axis orientation and scale.
    x0 = (xmin + xmax - WIDTH * CELL_M) / 2
    y0 = (ymin + ymax - HEIGHT * CELL_M) / 2
    x, y = np.meshgrid(x0 + CELL_M * np.arange(WIDTH), y0 + CELL_M * np.arange(HEIGHT))
    masks = np.zeros((len(CHANNELS), HEIGHT, WIDTH), dtype=np.uint8)
    masks[0] = shapely.intersects_xy(road, x + CELL_M / 2, y + CELL_M / 2)
    cells = shapely.box(x, y, x + CELL_M, y + CELL_M)
    for channel, obstacles in ((1, data['potholes']), (2, data['traffic'])):
        for obstacle in obstacles:
            footprint = obstacle['footprint'] if channel == 1 else rect(
                *obstacle['center'], obstacle['length'], obstacle['width'], obstacle['heading']
            )
            masks[channel] |= shapely.intersects(Polygon(footprint), cells)
    for channel, point in ((3, data['vehicle']['position']), (4, data['goal'])):
        col = math.floor((point[0] - x0) / CELL_M)
        row = math.floor((point[1] - y0) / CELL_M)
        if not (0 <= row < HEIGHT and 0 <= col < WIDTH):
            raise ValueError(f"{data['id']} has a start or goal outside the grid")
        masks[channel, row, col] = 1
    return masks


def build_grids(rows, generated_dir):
    references = {row['experiment_id']: row for row in read_rows(generated_dir / 'features.csv')}
    manifest = json.loads((generated_dir / 'manifest.json').read_text(encoding='utf-8'))
    compact = next(vehicle for vehicle in DEFAULT_VEHICLES if vehicle['id'] == 'compact')
    grids = np.empty((len(rows), len(CHANNELS), HEIGHT, WIDTH), dtype=np.uint8)
    for index, row in enumerate(rows):
        reference = references[row['experiment_id']]
        if (reference['scenario_id'] != row['scenario_id'] or reference['vehicle_id'] != 'compact'
                or reference['road_type'] != row['road_type']
                or reference['traffic_level'] != row['traffic_density']):
            raise ValueError(f"Generator metadata disagrees for {row['experiment_id']}")
        data = reconstruct_scenario(reference, manifest, compact)
        check_features(row, dict(extract(data), experiment_id=row['experiment_id']))
        points = np.array(data['road']['boundary'])
        expected = [float(row['road_extent_x_m']), float(row['road_extent_y_m'])]
        if not np.allclose(np.ptp(points, axis=0), expected, rtol=0, atol=1e-8):
            raise ValueError(f"Reconstructed road extent differs for {row['experiment_id']}")
        grids[index] = rasterize(data)
    return grids


class GridCNN:
    """One trainable 3x3 convolution, regional average pooling, and dense logits."""

    def __init__(self, rng):
        patch_width = 3 * 3 * len(CHANNELS)
        filters = 12
        self.parameters = [
            rng.normal(0, np.sqrt(2 / patch_width), (patch_width, filters)).astype(np.float32),
            np.zeros(filters, dtype=np.float32),
            rng.normal(0, np.sqrt(2 / (3 * 5 * filters)), (3 * 5 * filters, len(CLASSES))).astype(np.float32),
            np.zeros(len(CLASSES), dtype=np.float32),
        ]
        self.first_moments = [np.zeros_like(value) for value in self.parameters]
        self.second_moments = [np.zeros_like(value) for value in self.parameters]
        self.steps = 0

    def forward(self, grids):
        batch, channels, height, width = grids.shape
        # Keep small obstacles/endpoints when reducing the grid for CPU training.
        reduced = grids.reshape(batch, channels, height // 2, 2, width // 2, 2).max(axis=(3, 5))
        padded = np.pad(reduced.transpose(0, 2, 3, 1), ((0, 0), (1, 1), (1, 1), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        patches = np.ascontiguousarray(windows[:, ::2, ::2], dtype=np.float32)
        patches = patches.reshape(batch, height // 4, width // 4, -1)
        kernel, bias, head, head_bias = self.parameters
        activation = np.maximum(patches @ kernel + bias, 0)
        pooled = activation.reshape(batch, 3, 4, 5, 8, -1).mean(axis=(2, 4)).reshape(batch, -1)
        logits = pooled @ head + head_bias
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return log_probs, (patches, activation, pooled)

    def train_batch(self, grids, labels, learning_rate):
        log_probs, (patches, activation, pooled) = self.forward(grids)
        output_grad = np.exp(log_probs)
        output_grad[np.arange(len(labels)), labels] -= 1
        output_grad /= len(labels)
        pooled_grad = (output_grad @ self.parameters[2].T).reshape(len(labels), 3, 5, -1)
        spatial_grad = np.repeat(np.repeat(pooled_grad, 4, axis=1), 8, axis=2) / 32
        spatial_grad *= activation > 0
        spatial_grad = spatial_grad.reshape(-1, spatial_grad.shape[-1])
        flat_patches = patches.reshape(-1, patches.shape[-1])
        gradients = (flat_patches.T @ spatial_grad, spatial_grad.sum(axis=0),
                     pooled.T @ output_grad, output_grad.sum(axis=0))
        self.steps += 1
        for value, first, second, grad in zip(
            self.parameters, self.first_moments, self.second_moments, gradients
        ):
            first *= .9
            first += .1 * grad
            second *= .999
            second += .001 * grad ** 2
            m, v = first / (1 - .9 ** self.steps), second / (1 - .999 ** self.steps)
            value -= learning_rate * m / (np.sqrt(v) + 1e-8)


def evaluate_batches(model, grids, indices, batch_size):
    return np.concatenate([
        model.forward(grids[indices[offset:offset + batch_size]])[0]
        for offset in range(0, len(indices), batch_size)
    ])


def train(rows, grids, args):
    rng = np.random.default_rng(args.seed)
    splits = split_rows(rows, rng)
    row_indices = {row['experiment_id']: index for index, row in enumerate(rows)}
    indices = [np.array([row_indices[row['experiment_id']] for row in split]) for split in splits]
    labels = np.array([CLASSES.index(row['best_algorithm']) for row in rows])
    train_ids, val_ids, test_ids = indices
    model = GridCNN(rng)
    history = []
    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        shuffled = rng.permutation(train_ids)
        for offset in range(0, len(shuffled), args.batch_size):
            batch = shuffled[offset:offset + args.batch_size]
            model.train_batch(grids[batch], labels[batch], args.learning_rate)
        train_log = evaluate_batches(model, grids, train_ids, args.batch_size)
        val_log = evaluate_batches(model, grids, val_ids, args.batch_size)
        train_loss = float(-train_log[np.arange(len(train_ids)), labels[train_ids]].mean())
        val_loss = float(-val_log[np.arange(len(val_ids)), labels[val_ids]].mean())
        if not np.isfinite(val_loss):
            raise ValueError('Training diverged. Try a smaller learning rate.')
        history.append({'epoch': epoch, 'train_loss': train_loss, 'validation_loss': val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            checkpoint = [value.copy() for value in model.parameters]
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: validation loss {val_loss:.4f}', flush=True)
        if epoch - best_epoch >= args.patience:
            break
    model.parameters = checkpoint
    val = evaluate_batches(model, grids, val_ids, args.batch_size).argmax(axis=1)
    test = evaluate_batches(model, grids, test_ids, args.batch_size).argmax(axis=1)
    report = {
        'classes': list(CLASSES), 'channels': list(CHANNELS), 'grid_shape': list(grids.shape[1:]),
        'cell_m': CELL_M, 'seed': args.seed, 'history': history, 'best_epoch': best_epoch,
        'splits': {name: {'rows': len(split), 'scenario_ids': sorted({row['scenario_id'] for row in split})}
                   for name, split in zip(('train', 'validation', 'test'), splits)},
        'validation': evaluate(labels[val_ids], val, CLASSES),
        'test': evaluate(labels[test_ids], test, CLASSES),
        'majority_baseline': evaluate(labels[test_ids],
                                     np.full(len(test_ids), np.bincount(labels[train_ids]).argmax()), CLASSES),
    }
    return model, report


def save_outputs(model, report, grids, rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / 'grids.npz', grids=grids, channels=CHANNELS, cell_m=CELL_M,
                        experiment_ids=[row['experiment_id'] for row in rows],
                        scenario_ids=[row['scenario_id'] for row in rows],
                        labels=[row['best_algorithm'] for row in rows])
    names = ('kernel', 'bias', 'head', 'head_bias')
    np.savez_compressed(directory / 'model.npz', classes=CLASSES, channels=CHANNELS, cell_m=CELL_M,
                        grid_shape=grids.shape[1:], **dict(zip(names, model.parameters)))
    (directory / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    write_plots(report, directory / 'plots')

    import matplotlib.pyplot as plt

    # Select an example with all channels populated.
    sample = next((grid for grid in grids if grid.any(axis=(1, 2)).all()), grids[0])
    fig, axes = plt.subplots(5, 1, figsize=(9, 8), layout='constrained')
    for axis, channel, mask in zip(axes, CHANNELS, sample):
        axis.imshow(mask, origin='lower', cmap='Blues', vmin=0, vmax=1, interpolation='nearest')
        axis.set_title(channel.capitalize())
        axis.set_axis_off()
    fig.savefig(directory / 'plots/example_channels.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'Benchmark/results_compact/training_dataset.csv')
    parser.add_argument('--generated-dir', type=Path, default=ROOT / 'generated')
    parser.add_argument('--output', type=Path, default=ROOT / 'Benchmark/results/compact_cnn')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=.003)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size) < 1 or args.seed < 0:
        parser.error('Epochs, patience, and batch size must be positive; seed must be nonnegative')
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('Learning rate must be finite and positive')
    try:
        rows = read_rows(args.dataset)
        if (not rows or {row['best_algorithm'] for row in rows} != set(CLASSES)
                or any(row['vehicle_id'] != 'compact' or not row['scenario_id'] for row in rows)
                or len({row['experiment_id'] for row in rows}) != len(rows)):
            raise ValueError('Expected unique compact experiments with AStar and RRT labels')
        started = time.perf_counter()
        grids = build_grids(rows, args.generated_dir)
        raster_seconds = time.perf_counter() - started
        print(f'Built {len(grids)} five-layer grids in {raster_seconds:.1f}s', flush=True)
        started = time.perf_counter()
        model, report = train(rows, grids, args)
        report['raster_seconds'] = raster_seconds
        report['training_seconds'] = time.perf_counter() - started
        save_outputs(model, report, grids, rows, args.output)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"CPU training and evaluation: {report['training_seconds']:.1f}s | "
          f"Test accuracy: {report['test']['accuracy']:.1%} | "
          f"Test macro-F1: {report['test']['macro_f1']:.3f}")
    print(f'Saved grids, model, report, and plots to {args.output.resolve()}')


if __name__ == '__main__':
    main()
