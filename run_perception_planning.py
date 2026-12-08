"""Run PotNet stereo perception, select A* or RRT, and plan on observed space."""
import argparse
from contextlib import contextmanager
from io import BytesIO
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np

from plan_observed import plan


ROOT = Path(__file__).resolve().parent
PERCEPTION_FILES = ('segmentation2grid', '3D-reconstruction/pothole3d', 'inference',
                    'models', 'data', 'checkpoints/potnet_potmix256.pt',
                    'configs/potnet_potmix256_inference.json')


@contextmanager
def perception_directory(directory):
    if directory is not None or (ROOT / 'segmentation2grid' / '__main__.py').is_file():
        source = (directory or ROOT).resolve()
        if not (source / 'segmentation2grid' / '__main__.py').is_file():
            raise ValueError(f'Segmentation adapter was not found under {source}')
        yield source
        return
    # The planning checkout and merged branch contain directories whose names
    # differ only by case. Export just perception code without switching branches.
    with TemporaryDirectory(prefix='pothole-perception-') as temp:
        snapshot = subprocess.run(
            ['git', 'archive', '--format=tar', 'origin/PathPlanning', *PERCEPTION_FILES],
            cwd=ROOT, capture_output=True, check=False,
        )
        if snapshot.returncode:
            raise ValueError('Cannot locate the merged perception code. Pass --perception-dir.')
        with tarfile.open(fileobj=BytesIO(snapshot.stdout)) as archive:
            archive.extractall(temp, filter='data')
        yield Path(temp)


def prepare_frame(stereo, left_image, destination):
    """Check the adapter input and optionally add the matching rectified RGB image."""
    with np.load(stereo, allow_pickle=False) as archive:
        depths = {'depth_m', 'depth'}.intersection(archive.files)
        if len(depths) != 1 or 'intrinsics' not in archive:
            raise ValueError('Supply a calibrated stereo frame NPZ with depth and intrinsics. '
                             'A top-down occupancy grid is a perception output.')
        depth_shape = archive[next(iter(depths))].shape
        if len(depth_shape) != 2:
            raise ValueError('Stereo depth must be a 2D image')
        if left_image is None:
            if 'left_rgb' not in archive or archive['left_rgb'].shape != (*depth_shape, 3):
                raise ValueError('Supply --left-image or include aligned left_rgb in the stereo NPZ')
            return stereo
        from PIL import Image

        with Image.open(left_image) as image:
            rgb = np.asarray(image.convert('RGB'))
        if rgb.shape != (*depth_shape, 3):
            raise ValueError('The rectified left image must have the same pixel dimensions as stereo depth')
        if 'left_rgb' in archive:
            if not np.array_equal(archive['left_rgb'], rgb):
                raise ValueError('The supplied image differs from the synchronized left_rgb already in the stereo NPZ')
            return stereo
        data = dict(archive)
    data['left_rgb'] = rgb
    # Preserve the source ID when the producer did not store it explicitly.
    data.setdefault('frame_id', np.asarray(stereo.stem))
    np.savez(destination, **data)
    return destination


def run(args):
    if not args.model.is_file():
        raise ValueError(f'Selector checkpoint does not exist: {args.model}')
    if not args.context.is_file():
        raise ValueError(f'Planner context does not exist: {args.context}')
    args.output.mkdir(parents=True, exist_ok=False)
    artifacts = args.output / 'perception'
    with TemporaryDirectory(prefix='pothole-frame-') as temp:
        frame = prepare_frame(args.stereo, args.left_image, Path(temp) / 'stereo_frame.npz')
        with perception_directory(args.perception_dir) as source:
            python = (str(Path(args.perception_python).absolute())
                      if '/' in args.perception_python else args.perception_python)
            command = [
                python, '-m', 'segmentation2grid', 'run',
                '--scenario', str(args.context.resolve()), '--input', str(frame.resolve()),
                '--device', args.device, '--output', str(artifacts.resolve()),
            ]
            if args.world_from_camera is not None:
                command.extend(('--world-from-camera', str(args.world_from_camera.resolve())))
            subprocess.run(command, cwd=source, check=True)
    result = plan(artifacts / 'scenario.json', artifacts / 'grid.npz',
                  model_path=args.model, resolution=args.resolution, seed=args.seed)
    (args.output / 'planning_result.json').write_text(
        json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8'
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stereo', required=True, type=Path, help='Calibrated rectified-left stereo frame NPZ')
    parser.add_argument('--left-image', type=Path, help='Matching left RGB image if it is stored separately')
    parser.add_argument('--context', required=True, type=Path, help='Road geometry, vehicle, goal, and map context')
    parser.add_argument('--model', type=Path, default=ROOT / 'Benchmark/results/compact_corridor_profile/model.npz')
    parser.add_argument('--output', required=True, type=Path, help='New output folder for this run')
    parser.add_argument('--perception-dir', type=Path, help='Optional checkout containing segmentation2grid')
    parser.add_argument('--perception-python', default=sys.executable, help='Python executable with PotNet dependencies installed')
    parser.add_argument('--world-from-camera', type=Path, help='Optical-to-map pose JSON when supplied separately')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--resolution', type=float, default=.25)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not math.isfinite(args.resolution) or args.resolution <= 0:
        parser.error('Planner resolution must be finite and positive')
    if args.seed < 0:
        parser.error('RRT seed must be nonnegative')
    try:
        result = run(args)
    except subprocess.CalledProcessError as exc:
        parser.exit(2, f'Perception adapter failed (exit {exc.returncode}). See its output above. '
                    'Use --perception-python to select an environment with the PotNet dependencies.\n')
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError) as exc:
        parser.exit(2, f'Perception-to-planning: {exc}\n')
    print(f"{result['planner']}: {result['status']}")
    print(f"Result: {(args.output / 'planning_result.json').resolve()}")


if __name__ == '__main__':
    main()
