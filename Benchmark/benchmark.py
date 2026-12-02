"""Benchmark occupancy-grid A*, RRT, and A*+DWA with separately reported timing.

Run from any directory: python Benchmark/benchmark.py --trials 10
Timing is taken from planner internals to avoid double-counting geometry validation.
"""
from __future__ import annotations
import argparse
import csv
import json
import re
import importlib.util
import math
from pathlib import Path
import statistics
import sys
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
for folder in (ROOT, ROOT/'Benchmark', ROOT/'AStar', ROOT/'RRT', ROOT/'DWA'):
    if str(folder) not in sys.path: sys.path.insert(0,str(folder))
from common import scenario, available_scenarios
from metrics import calculate_metrics, path_length
from planning_grid import PlanningGrid
from training_dataset import DATASET_FIELDS, LABEL_FIELDS, build_training_dataset

MODULE_PATHS = {'AStar':'AStar/astar.py','RRT':'RRT/rrt.py','DWA':'DWA/dwa.py'}
FIELDS = ['algorithm','scenario','scenario_name','trial','seed','success','failure_reason',
          'grid_build_ms','search_ms','validation_ms','warm_total_ms','cold_total_ms',
          'time_to_valid_path_ms','time_to_valid_path_warm_ms','metric_computation_ms',
          'effort','effort_unit','validation_checks','validated_candidates','rejected_candidates',
          'path_length_m','min_clearance_m','total_turn_rad','max_turn_rad','waypoints',
          'reference_path_length_m','error', 'scenario_id','vehicle_id','road_type','pothole_density','traffic_density']

def load_module(name, relative):
    path=ROOT/relative
    spec=importlib.util.spec_from_file_location('benchmark_'+name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

class ExperimentGrids:
    """Keep grid builds and their cold costs scoped to one experiment."""

    def __init__(self, sid, scenario_dir):
        self.sid = sid
        self.scenario_dir = scenario_dir
        self.scenario_data = None
        self.grids = {}

    def load_scenario(self):
        if self.scenario_data is None:
            self.scenario_data = scenario(self.sid, scenario_dir=self.scenario_dir)
        return self.scenario_data

    def get_grid(self, resolution, with_distance=False):
        key = (resolution, with_distance)
        if key not in self.grids:
            road, _, _, _ = self.load_scenario()
            began = time.perf_counter()
            grid = PlanningGrid(road, resolution, with_distance=with_distance)
            self.grids[key] = grid, (time.perf_counter() - began) * 1000
        return self.grids[key]


def run_trial(algorithm,module,sid,trial,seed,iterations,dwa_steps,resolution,field_resolution,
              scenario_dir=None,metadata=None,experiment=None):
    row={k:None for k in FIELDS}
    row.update(algorithm=algorithm,scenario=sid,trial=trial,seed=seed if algorithm=='RRT' else None,
               success=0, failure_reason='',error='',validation_checks=0,validated_candidates=0,rejected_candidates=0)
    if metadata:
        row.update({k: metadata.get(k) for k in ('scenario_id','vehicle_id','road_type','pothole_density','traffic_density')})
    try:
        if experiment is None:
            experiment = ExperimentGrids(sid, scenario_dir)
        road,start,goal,name=experiment.load_scenario()
        row['scenario_name']=name
        grid, grid_build_ms = experiment.get_grid(resolution)
        if algorithm=='AStar':
            planner=module.AStarPlanner(road,resolution=resolution,grid=grid)
            path,_,effort=planner.plan(start,goal)
            row['effort_unit']='expanded_nodes'
        elif algorithm=='RRT':
            planner=module.RRTPlanner(road,seed=seed,max_iterations=iterations,resolution=resolution,grid=grid)
            path,_,effort=planner.plan(start,goal)
            row['effort_unit']='iterations'
        else:
            local_grid, local_build_ms = experiment.get_grid(field_resolution, with_distance=True)
            grid_build_ms += local_build_ms
            planner=module.DWAPlanner(road,planning_resolution=resolution,field_resolution=field_resolution,
                                      global_grid=grid,local_grid=local_grid)
            path,reference,_,effort=planner.plan(start,goal,max_steps=dwa_steps)
            row['effort_unit']='control_steps'
            row['reference_path_length_m']=path_length(reference)
        row.update(effort=effort,grid_build_ms=grid_build_ms,search_ms=planner.search_ms,
                   validation_ms=planner.validation_ms,validation_checks=getattr(planner,'validation_checks',0),
                   validated_candidates=getattr(planner,'validated_candidates',int(path is not None)),
                   rejected_candidates=getattr(planner,'rejected_exact',0))
        row['warm_total_ms']=row['search_ms']+row['validation_ms']
        row['cold_total_ms']=row['grid_build_ms']+row['warm_total_ms']
        # The planner has already performed original-geometry validation. Do not revalidate
        # inside the timing window. Endpoint checks are common and cheap, and failures are explicit.
        endpoints_ok=bool(path) and math.dist(path[0][:2],start)<=0.70 and math.dist(path[-1][:2],goal)<=0.70
        if path and endpoints_ok:
            t=time.perf_counter()
            row.update(calculate_metrics(path,road))
            row['metric_computation_ms']=(time.perf_counter()-t)*1000
            row['time_to_valid_path_ms']=row['cold_total_ms']
            row['time_to_valid_path_warm_ms']=row['warm_total_ms']
            row['success']=1
        else:
            row['failure_reason']='no_validated_path' if not path else 'endpoint_tolerance_failed'
            row['metric_computation_ms']=0.0
    except Exception as exc:
        row['failure_reason']='exception'
        row['error']=f'{type(exc).__name__}: {exc}'
    return row

def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)

def mean(values):
    a=[float(v) for v in values if v is not None and v!='']
    return statistics.mean(a) if a else None

def median(values):
    a=[float(v) for v in values if v is not None and v!='']
    return statistics.median(a) if a else None

def summarize(rows):
    grouped={}
    for row in rows: grouped.setdefault((row['algorithm'],row['scenario']),[]).append(row)
    out=[]
    for (alg,sid),group in sorted(grouped.items()):
        name=next((row['scenario_name'] for row in group if row['scenario_name']),None)
        good=[r for r in group if r['success']]
        record=dict(algorithm=alg,scenario=sid,scenario_name=name,trials=len(group),successful_trials=len(good),
                    success_rate_pct=100*len(good)/len(group),effort_unit=group[0]['effort_unit'],
                    error_trials=sum(bool(r['error']) for r in group))
        for key in ('grid_build_ms','search_ms','validation_ms','warm_total_ms','cold_total_ms','effort',
                    'validation_checks','validated_candidates','rejected_candidates'):
            record['mean_'+key+'_all']=mean(r[key] for r in group)
        for key in ('time_to_valid_path_ms','time_to_valid_path_warm_ms','path_length_m','min_clearance_m',
                    'total_turn_rad','max_turn_rad','waypoints','reference_path_length_m'):
            record['mean_'+key+'_success']=mean(r[key] for r in good)
        record['median_cold_total_ms_all']=median(r['cold_total_ms'] for r in group)
        record['median_time_to_valid_path_ms_success']=median(r['time_to_valid_path_ms'] for r in good)
        out.append(record)
    return out

def read_experiment_metadata(path):
    """Read optional generator metadata without assuming one fixed JSON layout."""
    try:
        obj=json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):
        return {}
    if not isinstance(obj,dict):
        return {}
    meta=obj.get('experiment_metadata') or {}
    if not isinstance(meta,dict):
        meta={}
    def lookup(keys):
        # Prefer explicit experiment metadata; fall back to nested JSON properties.
        def walk(value):
            if isinstance(value,dict):
                for k,v in value.items():
                    if k.lower() in keys and isinstance(v,(str,int,float)):
                        return v
                for v in value.values():
                    found=walk(v)
                    if found is not None: return found
            return None
        found=walk(meta)
        return found if found is not None else walk(obj)
    stem=path.stem
    scenario_id=lookup({'scenario_id','base_scenario_id'})
    vehicle_id=lookup({'vehicle_id','vehicle_type','vehicle_class'})
    if scenario_id is None:
        match=re.match(r'^(generated_\d+)',stem)
        scenario_id=match.group(1) if match else stem
    if vehicle_id is None and stem.startswith(str(scenario_id)+'_'):
        vehicle_id=stem[len(str(scenario_id))+1:]
    generator_meta=obj.get('metadata')
    generator_meta=generator_meta if isinstance(generator_meta,dict) else {}
    road_meta=generator_meta.get('road')
    traffic_meta=generator_meta.get('traffic')
    return dict(scenario_id=scenario_id,vehicle_id=vehicle_id,
                road_type=lookup({'road_type','road_geometry','road_geometry_type'})
                or (road_meta.get('type') if isinstance(road_meta,dict) else None),
                pothole_density=lookup({'pothole_density','pothole_count_category'}),
                traffic_density=lookup({'traffic_density','traffic_level'})
                or (traffic_meta.get('requested_level') if isinstance(traffic_meta,dict) else None))


def plot_summary(summary,directory,max_individual=20):
    """Use scalable aggregate charts; retain per-scenario charts for small runs."""
    directory.mkdir(parents=True,exist_ok=True)
    algs=list(MODULE_PATHS)
    metrics=[('success_rate_pct','Success rate (%)','success_rate.png'),
             ('mean_grid_build_ms_all','Mean grid build (ms)','grid_build.png'),
             ('mean_search_ms_all','Mean search time (ms)','search_time.png'),
             ('mean_validation_ms_all','Mean validation (ms)','validation_time.png'),
             ('mean_cold_total_ms_all','Mean cold total (ms)','cold_total.png'),
             ('mean_warm_total_ms_all','Mean warm total (ms)','warm_total.png'),
             ('mean_time_to_valid_path_ms_success','Mean time to valid path (ms)','time_to_valid_path.png'),
             ('mean_path_length_m_success','Mean path length (m)','path_length.png'),
             ('mean_min_clearance_m_success','Mean minimum clearance (m)','clearance.png'),
             ('mean_total_turn_rad_success','Mean total turning (rad)','turning.png'),
             ('mean_rejected_candidates_all','Mean rejected candidates','rejected_candidates.png')]
    scenarios=sorted({str(r['scenario']) for r in summary})
    for key,label,filename in metrics:
        fig,ax=plt.subplots(figsize=(9,5))
        values=[]
        for alg in algs:
            group=[r for r in summary if r['algorithm']==alg]
            if key=='success_rate_pct':
                trials=sum(r['trials'] for r in group)
                value=100*sum(r['successful_trials'] for r in group)/trials if trials else None
            else:
                # Aggregate scenario means, weighted by number of applicable trials.
                successful=key.endswith('_success')
                weighted=[(float(r[key]),r['successful_trials'] if successful else r['trials'])
                          for r in group if r.get(key) is not None]
                total=sum(n for _,n in weighted)
                value=sum(v*n for v,n in weighted)/total if total else None
            values.append(value if value is not None else float('nan'))
        bars=ax.bar(algs,values)
        ax.set_ylabel(label)
        ax.set_title(label+' — all experiments')
        ax.grid(axis='y',alpha=.2)
        fig.tight_layout();fig.savefig(directory/filename,dpi=150);plt.close(fig)
    if len(scenarios)<=max_individual:
        sub=directory/'individual_scenarios';sub.mkdir(exist_ok=True)
        for key,label,filename in metrics:
            fig,ax=plt.subplots(figsize=(max(9,len(scenarios)*1.35),5))
            for idx,alg in enumerate(algs):
                by_id={str(r['scenario']):r for r in summary if r['algorithm']==alg}
                vals=[float(by_id[sid][key]) if sid in by_id and by_id[sid].get(key) is not None
                      else float('nan') for sid in scenarios]
                ax.bar([i+(idx-1)*.25 for i in range(len(scenarios))],vals,.25,label=alg)
            ax.set_xticks(range(len(scenarios)),scenarios,rotation=30,ha='right')
            ax.set_ylabel(label);ax.set_title(label+' by experiment');ax.legend();ax.grid(axis='y',alpha=.2)
            fig.tight_layout();fig.savefig(sub/filename,dpi=150);plt.close(fig)


def plot_grouped(rows,directory):
    """Group raw trials by generator attributes, retaining failures in success rates."""
    for field,title in [('road_type','Road geometry'),('vehicle_id','Vehicle type'),
                        ('pothole_density','Pothole density'),('traffic_density','Traffic density')]:
        categories=sorted({str(r[field]) for r in rows if r.get(field) not in (None,'')})
        if not categories: continue
        for metric in ('success_rate','cold_total_ms'):
            fig,ax=plt.subplots(figsize=(max(9,len(categories)*1.25),5))
            for idx,alg in enumerate(MODULE_PATHS):
                vals=[]
                for category in categories:
                    group=[r for r in rows if r['algorithm']==alg and str(r.get(field))==category]
                    if metric=='success_rate':
                        val=100*sum(bool(r['success']) for r in group)/len(group) if group else float('nan')
                    else:
                        val=median(r['cold_total_ms'] for r in group)
                    vals.append(float(val) if val is not None else float('nan'))
                ax.bar([i+(idx-1)*.25 for i in range(len(categories))],vals,.25,label=alg)
            ax.set_xticks(range(len(categories)),categories,rotation=25,ha='right')
            ax.set_ylabel('Success rate (%)' if metric=='success_rate' else 'Median cold total (ms)')
            ax.set_title(('Success rate' if metric=='success_rate' else 'Planning time')+' by '+title.lower())
            ax.legend();ax.grid(axis='y',alpha=.2)
            fig.tight_layout();fig.savefig(directory/f'{field}_{metric}.png',dpi=150);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description='Validated-path planner benchmark')
    parser.add_argument('--trials',type=int,default=10,help='RRT trials; use --repeat-deterministic for all planners')
    parser.add_argument('--repeat-deterministic',action='store_true')
    parser.add_argument('--scenarios',nargs='+',default=None,help='Scenario IDs/stems; default discovers all JSON in --scenario-dir')
    parser.add_argument('--vehicle',help='Only benchmark experiments with this vehicle ID (e.g. compact)')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--rrt-iterations',type=int,default=12000)
    parser.add_argument('--dwa-steps',type=int,default=550)
    parser.add_argument('--resolution',type=float,default=0.25)
    parser.add_argument('--field-resolution',type=float,default=0.10)
    parser.add_argument('--output',type=Path,help='Output directory (defaults to Benchmark/results, or the CSV directory when replotting)')
    plot_mode=parser.add_mutually_exclusive_group()
    plot_mode.add_argument('--no-plots',action='store_true',help='Write CSV outputs only')
    plot_mode.add_argument('--plot-results',type=Path,metavar='RAW_CSV',help='Generate graphs from a saved raw_results.csv')
    parser.add_argument("--scenario-dir", type=Path, default=ROOT / "scenarios", help="Directory containing scenario or experiment JSON files")
    args=parser.parse_args()
    if args.plot_results is not None:
        try:
            with args.plot_results.open(newline='',encoding='utf-8-sig') as source:
                reader=csv.DictReader(source)
                if not {'algorithm','scenario','success'}.issubset(reader.fieldnames or []):
                    parser.error('--plot-results requires a raw_results.csv with algorithm, scenario, and success columns')
                rows=[]
                for record in reader:
                    row={field:record.get(field) for field in FIELDS}
                    row['success']=int(row['success'])
                    if row['success'] not in (0,1):
                        raise ValueError('success must be 0 or 1')
                    rows.append(row)
            if not rows:
                parser.error(f'No trial rows in {args.plot_results}')
            graphs=(args.output or args.plot_results.parent)/'graphs'
            plot_summary(summarize(rows),graphs)
            plot_grouped(rows,graphs)
        except (OSError,ValueError,TypeError,csv.Error) as exc:
            parser.error(f'Could not plot {args.plot_results}: {exc}')
        print('Saved graphs:',graphs.resolve())
        return
    args.output=args.output or ROOT/'Benchmark'/'results'
    if min(args.trials,args.rrt_iterations,args.dwa_steps)<=0 or min(args.resolution,args.field_resolution)<=0:
        parser.error('Counts and resolutions must be positive')
    if not args.scenario_dir.is_dir():
        parser.error(f'Scenario directory not found: {args.scenario_dir}')
    args.scenarios=args.scenarios if args.scenarios is not None else sorted(p.stem for p in args.scenario_dir.glob('*.json'))
    args.scenarios=list(dict.fromkeys(sid.removesuffix('.json') for sid in args.scenarios))
    if not args.scenarios:
        parser.error(f'No scenario JSON files found in {args.scenario_dir}')
    metadata_by_scenario={}
    for sid in args.scenarios:
        metadata=read_experiment_metadata(args.scenario_dir/(sid+'.json'))
        if args.vehicle is None or str(metadata.get('vehicle_id', '')).casefold()==args.vehicle.casefold():
            metadata_by_scenario[sid]=metadata
    if not metadata_by_scenario:
        parser.error(f'No experiments matched vehicle {args.vehicle!r} in {args.scenario_dir}')
    modules={name:load_module(name,path) for name,path in MODULE_PATHS.items()}
    args.output.mkdir(parents=True,exist_ok=True)
    graphs=args.output/'graphs'
    rows=[]
    for sid,metadata in metadata_by_scenario.items():
        experiment=ExperimentGrids(sid,args.scenario_dir)
        for alg in MODULE_PATHS:
            count=args.trials if alg=='RRT' or args.repeat_deterministic else 1
            for trial in range(count):
                seed=args.seed+sum(ord(c) for c in sid)*1000+trial
                row=run_trial(alg,modules[alg],sid,trial+1,seed,args.rrt_iterations,args.dwa_steps,
                              args.resolution,args.field_resolution,metadata=metadata,experiment=experiment)
                rows.append(row)
                print(f'{alg:5} | {sid:15} | {trial+1:2} | {"PASS" if row["success"] else "FAIL"} | '
                      f'grid={row["grid_build_ms"]} search={row["search_ms"]} validation={row["validation_ms"]} '
                      f'cold={row["cold_total_ms"]} ms | {row["failure_reason"]} {row["error"]}',flush=True)
    summary=summarize(rows)
    write_csv(args.output/'raw_results.csv',rows,FIELDS)
    write_csv(args.output/'summary_results.csv',summary,list(summary[0]) if summary else [])
    labels, dataset=build_training_dataset(
        args.scenario_dir, metadata_by_scenario, summary, MODULE_PATHS
    )
    write_csv(args.output/'scenario_labels.csv',labels,LABEL_FIELDS)
    write_csv(args.output/'training_dataset.csv',dataset,DATASET_FIELDS)
    print(f'Saved {len(dataset)} labeled experiments out of {len(metadata_by_scenario)}',flush=True)
    if not args.no_plots:
        plot_summary(summary,graphs)
        plot_grouped(rows,graphs)
    print('Saved:',args.output.resolve())

if __name__=='__main__': main()
