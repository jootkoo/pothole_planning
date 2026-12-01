"""Save synchronous RGB/depth debugging panels and metric geometry."""

from itertools import combinations, product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from .frames import OPTICAL, VEHICLE, WORLD
from .reconstruction import transform_points
from .road_surface import road_axes


COLORS = {"LOW": "#2097a5", "MODERATE": "#dba632", "HIGH": "#da4959", "UNKNOWN": "#a6acb6"}


def display_measurements(result):
    line = f"{result['severity']} · {result['surface_state']}"
    if result["depth_m"] is None:
        return f"{line}\n{result['measurement_reason']}"
    if result["width_m"] is None:
        return f"{line}\nDepth {result['depth_m'] * 100:.2f} cm · incomplete opening"
    return (f"{line}\n"
            f"{result['length_m'] * 100:.1f} × {result['width_m'] * 100:.1f} cm · "
            f"depth {result['depth_m'] * 100:.2f} cm\n{result['valid_depth_fraction']:.0%} valid depth")


def save_figures(directory, frame, mask, regions):
    colors = np.zeros((*mask.shape, 3))
    colors[mask] = (0.65, 0.67, 0.71)
    for region in regions:
        colors[region.rows, region.cols] = matplotlib.colors.to_rgb(COLORS[region.result["severity"]])
    overlay = frame.rgb.astype(np.float32) / 255
    overlay[mask] = 0.55 * overlay[mask] + 0.45 * colors[mask]
    depth = np.where(np.isfinite(frame.depth_m) & (frame.depth_m > 0), frame.depth_m, np.nan)
    foreground_depth = np.where(mask, depth, np.nan)
    finite = depth[np.isfinite(depth)]
    lo, hi = np.percentile(finite, [2, 98]) if len(finite) else (0, 1)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    images = (frame.rgb, mask, overlay, depth, foreground_depth)
    titles = ("Rectified left RGB", "Pothole mask", "Severity overlay", "Aligned optical depth", "Depth at mask pixels")
    for index, (axis, image, title) in enumerate(zip(axes.flat, images, titles)):
        kwargs = {"cmap": "gray", "vmin": 0, "vmax": 1} if index == 1 else {}
        if index >= 3:
            kwargs = {"cmap": "viridis", "vmin": lo, "vmax": max(hi, lo + 1e-5)}
        rendered = axis.imshow(image, **kwargs)
        axis.set_title(title)
        axis.axis("off")
        if index == 4:
            fig.colorbar(rendered, ax=axes[1, :2], label="Optical Z (m)", shrink=0.7)
    report_axis = axes[1, 2]
    report_axis.axis("off")
    report_axis.set_title("Measurements")
    for offset, region in enumerate(regions[:4]):
        result = region.result
        identifier = result["pothole_id"]
        color = COLORS[result["severity"]]
        axes[0, 2].text(float(np.median(region.cols)), float(np.median(region.rows)), str(identifier),
                        bbox={"facecolor": color, "edgecolor": "none", "boxstyle": "round,pad=0.2"})
        report_axis.text(0, 0.95 - offset * 0.24, f"{identifier} · {display_measurements(result)}",
                         transform=report_axis.transAxes, va="top", fontsize=9)
    if len(regions) > 4:
        report_axis.text(0, 0, f"{len(regions) - 4} further components in result.json", fontsize=8)
    if not regions:
        report_axis.text(0.14, 0.5, "No retained components", fontsize=10)
    fig.savefig(directory / "frame.png", dpi=135)
    plt.close(fig)
    if regions:
        save_geometry(directory, frame, regions)


def save_geometry(directory, frame, regions):
    coordinate_frame = regions[0].result["coordinate_frame"]
    transform = {OPTICAL: np.eye(4), VEHICLE: frame.vehicle_from_camera, WORLD: frame.world_from_camera}[coordinate_frame]
    fig = plt.figure(figsize=(9, 7), layout="constrained")
    axis = fig.add_subplot(projection="3d")
    for region in regions:
        item = region.result
        color = COLORS[item["severity"]]
        points = transform_points(region.camera_points[::max(1, len(region.camera_points) // 1200)], transform)
        road = transform_points(region.road_points[::max(1, len(region.road_points) // 350)], transform)
        if len(points):
            axis.scatter(*points.T, s=3, c=color, label=f"{item['pothole_id']} · {item['severity']}")
        if len(road):
            axis.scatter(*road.T, s=2, c="#668ba9", alpha=0.45)
        if region.plane is not None and len(region.road_points):
            plane = region.plane
            forward, side = road_axes(plane, np.array([0.0, 0.0, 1.0]))
            road_f, road_s = region.road_points @ forward, region.road_points @ side
            sf = np.array([road_f.min(), road_f.max(), road_f.max(), road_f.min()])
            ss = np.array([road_s.min(), road_s.min(), road_s.max(), road_s.max()])
            quad = sf[:, None] * forward + ss[:, None] * side - plane.offset * plane.normal
            axis.add_collection3d(Poly3DCollection([transform_points(quad, transform)], alpha=0.16,
                                                   facecolors="#6887a7", edgecolors="#45617c"))
        box = item["bounding_box"]
        if box is not None:
            corners = list(product(*zip(box["min_xyz_m"], box["max_xyz_m"], strict=True)))
            for i, j in combinations(range(8), 2):
                if (i ^ j).bit_count() == 1:
                    axis.plot(*np.array((corners[i], corners[j])).T, color=color, linewidth=0.8)
    axis.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)",
             title=f"Masked points, local road plane and bounding box · {coordinate_frame}")
    axis.set_aspect("equal", adjustable="box")
    axis.zaxis.set_major_locator(MaxNLocator(nbins=2))
    axis.tick_params(axis="z", labelsize=8, pad=1)
    if axis.get_legend_handles_labels()[0]:
        axis.legend()
    fig.savefig(directory / "geometry.png", dpi=140)
    plt.close(fig)
