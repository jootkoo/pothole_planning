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
                  'safety_margin_m', 'start_goal_distance_m', 'direct_blocked_fraction', TARGET)
ROUTE_TRACKS = ('left', 'center', 'right')
ROUTE_SECTIONS = 5
ROUTE_PROFILE_FIELDS = tuple(
    f'route_blocked_{track}_{section}'
    for track in ROUTE_TRACKS for section in range(1, ROUTE_SECTIONS + 1)
)


def route_profile(road, start, goal):
    """Measure blockage in equal sections on three parallel, straight tracks."""
    dx, dy = goal[0] - start[0], goal[1] - start[1]
    distance = math.hypot(dx, dy)
    if not distance:
        raise ValueError('A route profile requires distinct start and goal positions')
    width = road.vehicle_width + 2 * road.safety_margin
    lateral_x, lateral_y = -dy / distance * width, dx / distance * width
    samples = max(1, math.ceil(distance / (ROUTE_SECTIONS * 0.25)))
    fractions = []
    for offset in (1, 0, -1):
        x = start[0] + offset * lateral_x
        y = start[1] + offset * lateral_y
        for section in range(ROUTE_SECTIONS):
            blocked = 0
            for sample in range(samples):
                t = (section + (sample + 0.5) / samples) / ROUTE_SECTIONS
                blocked += not road.free(x + t * dx, y + t * dy)
            fractions.append(blocked / samples)
    return dict(zip(ROUTE_PROFILE_FIELDS, fractions))


def scenario_features(experiment_id, scenario_dir, include_route_profile=False):
    road, start, goal, _ = scenario(experiment_id, scenario_dir=scenario_dir)
    return geometry_features(road, start, goal, include_route_profile)


def geometry_features(road, start, goal, include_route_profile=False):
    road_area = abs(signed_area(road.boundary))
    pothole_area = sum(
        abs(signed_area(hole['footprint'])) if hole['footprint'] else math.pi * hole['radius'] ** 2
        for hole in road.potholes
    )
    xmin, ymin, xmax, ymax = road.bounds
    sx, sy = start[:2]
    gx, gy = goal[:2]
    distance = math.hypot(gx - sx, gy - sy)
    segments = max(1, math.ceil(distance / 0.25))
    blocked = 0
    for index in range(segments + 1):
        t = index / segments
        blocked += not road.free(sx + t * (gx - sx), sy + t * (gy - sy))
    features = dict(road_area_m2=road_area, road_extent_x_m=xmax - xmin,
                road_extent_y_m=ymax - ymin, pothole_count=len(road.potholes),
                pothole_area_ratio=pothole_area / road_area if road_area else None,
                traffic_count=len(road.cars), vehicle_length_m=road.vehicle_length,
                vehicle_width_m=road.vehicle_width, safety_margin_m=road.safety_margin,
                start_goal_distance_m=distance,
                direct_blocked_fraction=blocked / (segments + 1))
    if include_route_profile:
        features.update(route_profile(road, start, goal))
    return features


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
