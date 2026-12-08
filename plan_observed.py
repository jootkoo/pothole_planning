"""Plan an offline route using a matched scenario JSON and stereo observation NPZ."""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np

from common import scenario
from observation_grid import ObservationGrid


def choose_planner(checkpoint, scenario_path, road, start, goal):
    """Use the compact MLP's original geometry features with its saved encoding."""
    from Benchmark.benchmark import read_experiment_metadata
    from Benchmark.training_dataset import ROUTE_PROFILE_FIELDS, geometry_features
    from ScenarioGenerator.vehicle_generator import DEFAULT_VEHICLES
    from Training.train import CLASSES, PlannerMLP, transform

    compact = next(vehicle for vehicle in DEFAULT_VEHICLES if vehicle['id'] == 'compact')
    dimensions = (road.vehicle_length, road.vehicle_width, road.safety_margin)
    if not np.allclose(dimensions, [compact[key] for key in ('length', 'width', 'safety_margin')],
                       rtol=0, atol=1e-8):
        raise ValueError('The saved selector is for the compact vehicle. Choose --planner for other vehicles.')
    with np.load(checkpoint, allow_pickle=False) as model:
        classes = tuple(model['classes'].tolist())
        if classes != CLASSES:
            raise ValueError('Pass a two-class AStar/RRT MLP checkpoint')
        numeric = tuple(model['numeric_features'].tolist())
        categories = json.loads(model['categories_json'].item())
        metadata = read_experiment_metadata(scenario_path)
        for field, values in categories.items():
            if metadata.get(field) not in values:
                raise ValueError(f'The selector needs a known {field}. Choose --planner when it is unavailable.')
        # The synthetic-trained model expects geometry-only features. The planner
        # applies the observation grid independently to every candidate route.
        features = geometry_features(replace(road, observation_grid=None), start, goal,
                                     include_route_profile=bool(set(numeric) & set(ROUTE_PROFILE_FIELDS)))
        inputs = transform([{**metadata, **features}], (model['center'], model['scale'], categories), numeric)
        network = PlannerMLP(inputs.shape[1], np.random.default_rng(0))
        network.weights = [model[f'weights_{index}'] for index in range(3)]
        network.biases = [model[f'biases_{index}'] for index in range(3)]
        probabilities = np.exp(network.forward(inputs)[1][0])
    return classes[int(probabilities.argmax())], dict(zip(classes, probabilities.tolist()))


def plan(scenario_path, grid_path, planner_name='AStar', model_path=None, resolution=.25, seed=42):
    road, start, goal, name = scenario(scenario_path.name, scenario_dir=scenario_path.parent)
    grid = ObservationGrid.load(grid_path, road)
    result = {'scenario': name, 'planner': planner_name if model_path is None else None, 'path': None}
    if model_path is not None:
        planner_name, scores = choose_planner(model_path, scenario_path, road, start, goal)
        result.update(planner=planner_name, selector_scores=scores,
                      selector_input='scenario_geometry_only')
    endpoint_errors = {}
    for label, point in (('start', start), ('goal', goal)):
        if not road.free(*point):
            endpoint_errors[label] = 'footprint_intersects_known_geometry'
        elif not grid.footprint_free(road._ego_box(*point)):
            endpoint_errors[label] = 'footprint_not_entirely_observed_free'
    if endpoint_errors:
        return dict(result, status='endpoint_unavailable', endpoints=endpoint_errors)

    road.observation_grid = grid
    if planner_name == 'AStar':
        from AStar.astar import AStarPlanner
        planner = AStarPlanner(road, resolution=resolution)
    elif planner_name == 'RRT':
        from RRT.rrt import RRTPlanner
        planner = RRTPlanner(road, resolution=resolution, seed=seed)
    else:
        raise ValueError(f'Unsupported planner: {planner_name}')
    path, _, _ = planner.plan(start, goal)
    return dict(result, status='path_found' if path else 'no_route_found_in_observed_space', path=path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', required=True, type=Path)
    parser.add_argument('--grid', required=True, type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--planner', choices=('AStar', 'RRT'), default='AStar')
    selection.add_argument('--model', type=Path, help='Optional compact AStar/RRT MLP checkpoint')
    parser.add_argument('--resolution', type=float, default=.25, help='Planner grid resolution in meters')
    parser.add_argument('--seed', type=int, default=42, help='RRT random seed')
    args = parser.parse_args()
    if not math.isfinite(args.resolution) or args.resolution <= 0:
        parser.error('Planner resolution must be finite and positive')
    try:
        result = plan(args.scenario, args.grid, args.planner, args.model, args.resolution, args.seed)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
