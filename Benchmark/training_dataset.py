"""Assign supervised planner labels from aggregated benchmark results."""
from collections import defaultdict
import math

from common import scenario
from ScenarioGenerator.scenario_validator import signed_area


ID_FIELDS = ('experiment_id', 'scenario_id', 'scenario_file')
TARGET = 'best_algorithm'
LABEL_FIELDS = (*ID_FIELDS, 'label_status', TARGET, 'success_rate_pct',
                'median_time_to_valid_path_ms', 'mean_min_clearance_m',
                'mean_path_length_m')
DATASET_FIELDS = (*ID_FIELDS, 'vehicle_id', 'road_type', 'pothole_density',
                  'traffic_density', 'road_area_m2', 'road_extent_x_m',
                  'road_extent_y_m', 'pothole_count', 'pothole_area_ratio',
                  'traffic_count', 'vehicle_length_m', 'vehicle_width_m',
                  'safety_margin_m', 'start_goal_distance_m', TARGET)


def scenario_features(experiment_id, scenario_dir):
    road, start, goal, _ = scenario(experiment_id, scenario_dir=scenario_dir)
    road_area = abs(signed_area(road.boundary))
    pothole_area = sum(
        abs(signed_area(hole['footprint'])) if hole['footprint'] else math.pi * hole['radius'] ** 2
        for hole in road.potholes
    )
    xmin, ymin, xmax, ymax = road.bounds
    return dict(road_area_m2=road_area, road_extent_x_m=xmax - xmin,
                road_extent_y_m=ymax - ymin, pothole_count=len(road.potholes),
                pothole_area_ratio=pothole_area / road_area if road_area else None,
                traffic_count=len(road.cars), vehicle_length_m=road.vehicle_length,
                vehicle_width_m=road.vehicle_width, safety_margin_m=road.safety_margin,
                start_goal_distance_m=math.dist(start[:2], goal[:2]))


def label_rank(result):
    """Lower rank wins. Planner names break an exact tie."""
    return (-result['success_rate_pct'], result['median_time_to_valid_path_ms_success'],
            -result['mean_min_clearance_m_success'], result['mean_path_length_m_success'],
            result['algorithm'])


def build_training_dataset(scenario_dir, metadata_by_scenario, summary, algorithms):
    by_scenario = defaultdict(list)
    for result in summary:
        by_scenario[result['scenario']].append(result)

    expected_algorithms = set(algorithms)
    labels, dataset = [], []
    for experiment_id, metadata in metadata_by_scenario.items():
        results = by_scenario[experiment_id]
        successful = [result for result in results if result['successful_trials']]
        identifiers = dict(experiment_id=experiment_id,
                           scenario_id=metadata.get('scenario_id') or experiment_id,
                           scenario_file=f'{experiment_id}.json')
        label = dict(identifiers)
        labels.append(label)
        if {result['algorithm'] for result in results} != expected_algorithms:
            label['label_status'] = 'incomplete'
        elif any(result['error_trials'] for result in results):
            label['label_status'] = 'planner_error'
        elif not successful:
            label['label_status'] = 'no_valid_path'
        else:
            winner = min(successful, key=label_rank)
            label.update(label_status='labeled', best_algorithm=winner['algorithm'],
                         success_rate_pct=winner['success_rate_pct'],
                         median_time_to_valid_path_ms=winner['median_time_to_valid_path_ms_success'],
                         mean_min_clearance_m=winner['mean_min_clearance_m_success'],
                         mean_path_length_m=winner['mean_path_length_m_success'])
            categories = {key: metadata.get(key) for key in
                          ('vehicle_id', 'road_type', 'pothole_density', 'traffic_density')}
            dataset.append(dict(identifiers, **categories,
                                **scenario_features(experiment_id, scenario_dir),
                                best_algorithm=winner['algorithm']))
    return labels, dataset
