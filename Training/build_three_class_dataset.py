"""Backfill compact corridor features from saved benchmark outcomes."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from train import CLASSES, NO_VALID_PATH, ROOT

sys.path.insert(0, str(ROOT))
from Benchmark.training_dataset import DATASET_FIELDS, ROUTE_PROFILE_FIELDS, scenario_features
from ScenarioGenerator.generator import build_one
from ScenarioGenerator.vehicle_generator import DEFAULT_VEHICLES


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def check_features(row, reference):
    # The generator CSV rounds area and distance to 4 places and ratio to 6.
    tolerances = {'road_area_m2': 5.1e-5, 'start_goal_distance_m': 5.1e-5,
                  'pothole_area_ratio': 5.1e-7, 'pothole_count': 0, 'traffic_count': 0,
                  'vehicle_length_m': 0, 'vehicle_width_m': 0, 'safety_margin_m': 0}
    if not all(math.isclose(float(row[key]), float(reference[key]), rel_tol=0, abs_tol=tolerance)
               for key, tolerance in tolerances.items()):
        raise ValueError(f"Generator features do not match {reference['experiment_id']}")


def reconstruct_scenario(reference, manifest, vehicle):
    scenario_id = reference['scenario_id']
    experiment_id = reference['experiment_id']
    index = int(scenario_id.removeprefix('generated_'))
    seed = int(reference['seed'])
    if not 0 <= index < manifest['environments'] or seed != manifest['seed'] + index * 104729:
        raise ValueError(f'Generator manifest does not match {experiment_id}')
    data, metadata = build_one(index, seed, manifest['config'],
                               boundary_tolerance=manifest['boundary_simplification_tolerance_m'])
    if (data['id'] != scenario_id or metadata['generator_version'] != reference['generator_version']
            or metadata['road_type'] != reference['road_type']
            or metadata['traffic_level'] != reference['traffic_level']):
        raise ValueError(f'Cannot reconstruct {experiment_id} from the saved generator configuration')
    data['vehicle'].update({key: value for key, value in vehicle.items() if key != 'id'})
    return data


def build(benchmark_dir, generated_dir, winners_only=False, include_route_profile=False):
    winners = {row['experiment_id']: row for row in read_rows(benchmark_dir / 'training_dataset.csv')}
    references = {row['experiment_id']: row for row in read_rows(generated_dir / 'features.csv')}
    manifest = json.loads((generated_dir / 'manifest.json').read_text(encoding='utf-8'))
    vehicle = next(vehicle for vehicle in DEFAULT_VEHICLES if vehicle['id'] == 'compact')
    rows = []
    seen = set()
    for label in read_rows(benchmark_dir / 'scenario_labels.csv'):
        status = label['label_status']
        if status != 'labeled' and (status != NO_VALID_PATH or winners_only):
            continue
        experiment_id = label['experiment_id']
        if experiment_id in seen:
            raise ValueError(f'Duplicate benchmark outcome for {experiment_id}')
        seen.add(experiment_id)
        reference = references[experiment_id]
        scenario_id = label['scenario_id']
        if reference['scenario_id'] != scenario_id or reference['vehicle_id'] != 'compact':
            raise ValueError(f'Expected a compact generator record for {experiment_id}')
        data = reconstruct_scenario(reference, manifest, vehicle)
        with TemporaryDirectory() as directory:
            scenario_dir = Path(directory)
            (scenario_dir / f'{experiment_id}.json').write_text(json.dumps(data), encoding='utf-8')
            features = scenario_features(experiment_id, scenario_dir, include_route_profile)
        check_features(features, reference)
        if status == 'labeled':
            row = winners.pop(experiment_id)
            if (row['best_algorithm'] not in CLASSES or row['best_algorithm'] != label['best_algorithm']
                    or row['scenario_id'] != scenario_id or row['vehicle_id'] != 'compact'
                    or row['road_type'] != reference['road_type']
                    or row['traffic_density'] != reference['traffic_level']):
                raise ValueError(f'Benchmark tables or generator metadata disagree for {experiment_id}')
            check_features(row, reference)
            for key in ('road_extent_x_m', 'road_extent_y_m'):
                if not math.isclose(float(row[key]), features[key], abs_tol=1e-8):
                    raise ValueError(f'Reconstructed road extent does not match {experiment_id}')
            row['direct_blocked_fraction'] = features['direct_blocked_fraction']
            if include_route_profile:
                row.update({field: features[field] for field in ROUTE_PROFILE_FIELDS})
        else:
            row = dict(experiment_id=experiment_id, scenario_id=scenario_id,
                       scenario_file=label['scenario_file'], vehicle_id='compact',
                       road_type=reference['road_type'], pothole_density='',
                       traffic_density=reference['traffic_level'], best_algorithm=NO_VALID_PATH,
                       **features)
        rows.append(row)
    if winners:
        raise ValueError('Some benchmark winners are missing from scenario_labels.csv')
    expected = set(CLASSES) if winners_only else {*CLASSES, NO_VALID_PATH}
    if {row['best_algorithm'] for row in rows} != expected:
        raise ValueError(f'Expected these labels: {", ".join(sorted(expected))}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark-dir', type=Path, default=ROOT / 'Benchmark/results_compact')
    parser.add_argument('--generated-dir', type=Path, default=ROOT / 'generated')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--winners-only', action='store_true', help='Export only AStar and RRT winners')
    parser.add_argument('--route-profile', action='store_true', help='Add the 15 route blockage measurements')
    args = parser.parse_args()
    output_folder = 'compact_corridor' if args.winners_only else 'compact_three_class'
    if args.route_profile:
        output_folder += '_profile'
    args.output = args.output or ROOT / 'Benchmark/results' / output_folder / 'training_dataset.csv'
    try:
        rows = build(args.benchmark_dir, args.generated_dir, args.winners_only, args.route_profile)
        fields = (*DATASET_FIELDS, *ROUTE_PROFILE_FIELDS) if args.route_profile else DATASET_FIELDS
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', encoding='utf-8', newline='') as destination:
            writer = csv.DictWriter(destination, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, TypeError, ValueError, KeyError, csv.Error) as exc:
        parser.error(str(exc))
    print(f'Saved {len(rows)} scenarios to {args.output.resolve()}')


if __name__ == '__main__':
    main()
