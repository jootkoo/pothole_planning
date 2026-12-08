"""Train and evaluate a compact-car planner selector with NumPy."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
NUMERIC = (
    'road_area_m2', 'road_extent_x_m', 'road_extent_y_m', 'pothole_count',
    'pothole_area_ratio', 'traffic_count', 'start_goal_distance_m',
)
CORRIDOR_FEATURE = 'direct_blocked_fraction'
CATEGORICAL = ('road_type', 'traffic_density')
CLASSES = ('AStar', 'RRT')
NO_VALID_PATH = 'no_valid_path'
LABEL_NAMES = {'AStar': 'A*', 'RRT': 'RRT', NO_VALID_PATH: 'No path found'}


def split_rows(rows, rng):
    """Split whole roads, stratifying groups by their set of winner labels."""
    roads = defaultdict(list)
    for row in rows:
        roads[row['scenario_id']].append(row)
    strata = defaultdict(list)
    for road_id, group in sorted(roads.items()):
        strata[tuple(sorted({row['best_algorithm'] for row in group}))].append(road_id)
    splits = [[], [], []]
    for road_ids in strata.values():
        if len(road_ids) < 3:
            raise ValueError('Each group of roads with the same winner labels needs at least three roads')
        rng.shuffle(road_ids)
        held_out = max(1, round(.15 * len(road_ids)))
        for split, ids in zip(splits, (road_ids[:-2 * held_out],
                                       road_ids[-2 * held_out:-held_out],
                                       road_ids[-held_out:])):
            split.extend(row for road_id in ids for row in roads[road_id])
    return splits


def numeric_inputs(rows, numeric_features):
    values = np.array([[float(row[column]) for column in numeric_features] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError('Numeric features must be finite')
    return values


def fit_preprocessing(rows, numeric_features=NUMERIC):
    values = numeric_inputs(rows, numeric_features)
    scale = values.std(axis=0)
    scale[scale == 0] = 1
    categories = {column: sorted({row[column] for row in rows}) for column in CATEGORICAL}
    return values.mean(axis=0), scale, categories


def transform(rows, preprocessing, numeric_features=NUMERIC):
    center, scale, categories = preprocessing
    numeric = (numeric_inputs(rows, numeric_features) - center) / scale
    indicators = [
        np.array([[row[column] == value for value in categories[column]] for row in rows])
        for column in CATEGORICAL
    ]
    return np.column_stack([numeric, *indicators])


class PlannerMLP:
    def __init__(self, input_width, rng, class_count=len(CLASSES)):
        widths = (input_width, 64, 32, class_count)
        self.weights = [
            rng.normal(0, np.sqrt(2 / fan_in), (fan_in, fan_out))
            for fan_in, fan_out in zip(widths, widths[1:])
        ]
        self.biases = [np.zeros(width) for width in widths[1:]]

    def forward(self, x):
        activations = [x]
        for weights, bias in zip(self.weights[:-1], self.biases[:-1]):
            activations.append(np.maximum(0, activations[-1] @ weights + bias))
        logits = activations[-1] @ self.weights[-1] + self.biases[-1]
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return activations, log_probs

    def train_batch(self, x, y, learning_rate):
        activations, log_probs = self.forward(x)
        gradient = np.exp(log_probs)
        gradient[np.arange(len(y)), y] -= 1
        gradient /= len(y)
        for layer in reversed(range(len(self.weights))):
            incoming = ((gradient @ self.weights[layer].T) * (activations[layer] > 0)
                        if layer else None)
            self.weights[layer] -= learning_rate * (activations[layer].T @ gradient)
            self.biases[layer] -= learning_rate * gradient.sum(axis=0)
            gradient = incoming


def evaluate(encoded, predictions, classes):
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    np.add.at(matrix, (encoded, predictions), 1)
    correct = matrix.diagonal()
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    precision = np.divide(correct, predicted, out=np.zeros(len(classes)), where=predicted > 0)
    recall = np.divide(correct, actual, out=np.zeros(len(classes)), where=actual > 0)
    denominator = actual + predicted
    f1 = np.divide(2 * correct, denominator, out=np.zeros(len(classes)), where=denominator > 0)
    result = {'accuracy': float(correct.sum() / len(encoded)), 'macro_f1': float(f1.mean()),
              'confusion_matrix': matrix.tolist(),
              'per_class': {label: {'precision': float(precision[i]), 'recall': float(recall[i]),
                                    'f1': float(f1[i]), 'support': int(actual[i])}
                            for i, label in enumerate(classes)}}
    if NO_VALID_PATH in classes:
        index = classes.index(NO_VALID_PATH)
        result['false_no_path_predictions'] = int(predicted[index] - correct[index])
    return result


def write_plots(report, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    classes = [LABEL_NAMES[label] for label in report['classes']]
    history = report['history']
    epochs = [row['epoch'] for row in history]

    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    ax.plot(epochs, [row['train_loss'] for row in history], label='Training')
    ax.plot(epochs, [row['validation_loss'] for row in history], label='Validation')
    ax.axvline(report['best_epoch'], color='0.4', linestyle='--', label='Selected epoch')
    ax.set(xlabel='Epoch', ylabel='Cross-entropy loss', title='Training and validation loss')
    ax.legend()
    fig.savefig(directory / 'learning_curves.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5), layout='constrained')
    matrix = np.array(report['test']['confusion_matrix'])
    image = ax.imshow(matrix, cmap='Blues', vmin=0)
    for (actual, predicted), count in np.ndenumerate(matrix):
        ax.text(predicted, actual, str(count), ha='center', va='center',
                color='white' if count > matrix.max() / 2 else 'black')
    ax.set(xticks=range(len(classes)), xticklabels=classes,
           yticks=range(len(classes)), yticklabels=classes,
           xlabel='Predicted planner', ylabel='Benchmark winner', title='Test confusion matrix')
    fig.colorbar(image, ax=ax, label='Scenarios')
    fig.savefig(directory / 'confusion_matrix.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    positions = np.arange(2)
    for offset, key, label in ((-.18, 'test', 'Neural network'),
                               (.18, 'majority_baseline', 'Majority baseline')):
        bars = ax.bar(positions + offset, [report[key]['accuracy'], report[key]['macro_f1']],
                      width=.36, label=label)
        ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set(xticks=positions, xticklabels=['Accuracy', 'Macro-F1'],
           ylim=(0, 1.1), ylabel='Score', title='Held-out test performance')
    ax.legend()
    fig.savefig(directory / 'test_performance.png', dpi=150)
    plt.close(fig)


def train(rows, args, classes=CLASSES):
    rng = np.random.default_rng(args.seed)
    training, validation, test = split_rows(rows, rng)
    numeric_features = NUMERIC
    if CORRIDOR_FEATURE in rows[0]:
        numeric_features = (*NUMERIC, CORRIDOR_FEATURE)
    route_features = tuple(sorted(key for key in rows[0] if key.startswith('route_blocked_')))
    numeric_features += route_features
    preprocessing = fit_preprocessing(training, numeric_features)
    x_train, x_val, x_test = [transform(split, preprocessing, numeric_features)
                              for split in (training, validation, test)]
    y_train, y_val, y_test = [
        np.array([classes.index(row['best_algorithm']) for row in split])
        for split in (training, validation, test)
    ]
    model = PlannerMLP(x_train.shape[1], rng, len(classes))
    history = []
    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        indices = rng.permutation(len(training))
        for offset in range(0, len(indices), args.batch_size):
            batch = indices[offset:offset + args.batch_size]
            model.train_batch(x_train[batch], y_train[batch], args.learning_rate)
        _, log_probs = model.forward(x_val)
        val_loss = float(-log_probs[np.arange(len(validation)), y_val].mean())
        if not np.isfinite(val_loss):
            raise ValueError('Training diverged. Try a smaller learning rate.')
        _, train_log_probs = model.forward(x_train)
        train_loss = float(-train_log_probs[np.arange(len(training)), y_train].mean())
        history.append({'epoch': epoch, 'train_loss': train_loss, 'validation_loss': val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = [value.copy() for value in model.weights]
            best_biases = [value.copy() for value in model.biases]
        if epoch - best_epoch >= args.patience:
            break
    model.weights, model.biases = best_weights, best_biases
    _, test_log_probs = model.forward(x_test)
    center, scale, categories = preprocessing
    report = {
        'classes': list(classes), 'input_width': x_train.shape[1], 'best_epoch': best_epoch,
        'seed': args.seed, 'history': history, 'numeric_features': list(numeric_features),
        'splits': {name: {'rows': len(split), 'scenario_ids': sorted({row['scenario_id'] for row in split}),
                          'label_counts': dict(zip(classes, np.bincount(labels, minlength=len(classes)).tolist()))}
                   for name, split, labels in zip(('train', 'validation', 'test'),
                                                  (training, validation, test), (y_train, y_val, y_test))},
        'validation': evaluate(y_val, model.forward(x_val)[1].argmax(axis=1), classes),
        'test': evaluate(y_test, test_log_probs.argmax(axis=1), classes),
        'majority_baseline': evaluate(y_test, np.full(len(test), np.bincount(y_train).argmax()), classes),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / 'model.npz', numeric_features=numeric_features, classes=classes,
        categories_json=json.dumps(categories), center=center, scale=scale,
        **{f'weights_{i}': value for i, value in enumerate(model.weights)},
        **{f'biases_{i}': value for i, value in enumerate(model.biases)},
    )
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    write_plots(report, args.output / 'plots')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--include-no-valid-path', action='store_true', help='Train a third output for benchmark failures')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=.02)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    classes = (*CLASSES, NO_VALID_PATH) if args.include_no_valid_path else CLASSES
    results = ROOT / 'Benchmark/results'
    args.dataset = args.dataset or (
        results / 'compact_three_class/training_dataset.csv' if args.include_no_valid_path
        else ROOT / 'Benchmark/results_compact/training_dataset.csv'
    )
    args.output = args.output or results / ('compact_three_class' if args.include_no_valid_path else 'compact_model')

    if (min(args.epochs, args.patience, args.batch_size) < 1 or args.seed < 0
            or not np.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error('Epochs, patience, batch size, and learning rate must be positive; seed must be nonnegative')
    try:
        with args.dataset.open(encoding='utf-8-sig', newline='') as source:
            reader = csv.DictReader(source)
            required = {'scenario_id', 'vehicle_id', 'best_algorithm', *NUMERIC, *CATEGORICAL}
            missing = required.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f'Missing columns: {", ".join(sorted(missing))}')
            rows = list(reader)
        if not rows or any(row['vehicle_id'] != 'compact' or not row['scenario_id'] for row in rows):
            raise ValueError('Expected compact experiments with scenario IDs')
        if {row['best_algorithm'] for row in rows} != set(classes):
            raise ValueError(f'Expected these compact dataset labels: {", ".join(classes)}')
        report = train(rows, args, classes)
    except (OSError, TypeError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"Best epoch: {report['best_epoch']} | Test accuracy: {report['test']['accuracy']:.1%} | "
          f"Test macro-F1: {report['test']['macro_f1']:.3f}")
    print(f'Saved model and report to {args.output.resolve()}')


if __name__ == '__main__':
    main()
