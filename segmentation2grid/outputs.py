"""Save the planner JSON, numeric raster, and a top-down preview."""

import json

import numpy as np
from PIL import Image

from .grid import FREE, UNKNOWN


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_grid(directory, scenario, grid):
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "scenario.json", scenario)
    write_json(directory / "grid.json", grid.metadata())
    np.savez_compressed(
        directory / "grid.npz", occupancy=grid.occupancy, road=grid.road,
        observed=grid.observed, potholes=grid.potholes, traffic=grid.traffic,
        uncertain=grid.uncertain, origin=grid.spec.origin, resolution=grid.spec.resolution,
    )
    preview(directory / "grid.png", scenario, grid)


def preview(path, scenario, grid):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    colors = ["#445364", "#e5e7eb", "#79cbd0", "#c92a45", "#d28b36", "#ffe29b"]
    indices = np.zeros(grid.spec.shape, dtype=np.uint8)
    indices[grid.occupancy == UNKNOWN] = 1
    indices[grid.occupancy == FREE] = 2
    indices[grid.potholes] = 3
    indices[grid.traffic] = 4
    indices[grid.uncertain & (grid.occupancy == UNKNOWN)] = 5
    observed_rows, observed_cols = np.nonzero(grid.observed | grid.potholes)
    adapter = scenario.get("metadata", {}).get("segmentation2grid")
    dynamic = adapter is not None
    zoom = dynamic and len(observed_rows) > 0
    fig = Figure(figsize=(11, 6 if zoom else 3.7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2 if zoom else 1, 1, squeeze=False).ravel()
    boundary = np.asarray(scenario["road"]["boundary"], dtype=float)
    boundary = np.vstack((boundary, boundary[0]))
    name = f"{adapter['frame_id']} in {scenario['id']}" if dynamic else scenario["name"]
    fig.suptitle(f"{name}  ·  {grid.spec.resolution:g} m cells", fontsize=13)
    for ax in axes:
        ax.imshow(indices, extent=grid.spec.extent, origin="lower", cmap=ListedColormap(colors),
                  vmin=-0.5, vmax=len(colors) - 0.5, interpolation="nearest")
        ax.plot(*boundary.T, color="#182534", linewidth=0.7)
        ax.scatter(*scenario["vehicle"]["position"], marker="^", s=32, color="#364fbd", zorder=3)
        ax.scatter(*scenario["goal"], marker="*", s=46, color="#63449b", zorder=3)
        ax.set_xlabel("Local world X (m)")
        ax.set_ylabel("Local world Y (m)")
        xmin, xmax, ymin, ymax = grid.spec.extent
        ax.set(xlim=(xmin, xmax), ylim=(ymin, ymax))
    if zoom:
        x0, y0 = grid.spec.origin
        resolution = grid.spec.resolution
        pad = 3
        x = (max(xmin, x0 + (observed_cols.min() - pad) * resolution),
             min(xmax, x0 + (observed_cols.max() + pad + 1) * resolution))
        y = (max(ymin, y0 + (observed_rows.min() - pad) * resolution),
             min(ymax, y0 + (observed_rows.max() + pad + 1) * resolution))
        axes[0].add_patch(Rectangle((x[0], y[0]), x[1] - x[0], y[1] - y[0],
                                   fill=False, linestyle="--", edgecolor="#364fbd", linewidth=1.2))
        axes[1].set(xlim=x, ylim=y, title="Stereo observation area")
        for pothole in scenario["potholes"]:
            footprint = np.asarray(pothole["footprint"])
            axes[1].plot(*np.vstack((footprint, footprint[0])).T, color="white", linewidth=0.9)
    labels = ["Road edge / outside", "Unknown", "Free", "Pothole", "Traffic", "Unresolved"]
    handles = [Patch(facecolor=colors[i], label=labels[i]) for i in np.unique(indices)]
    handles.extend([Line2D([], [], color="#364fbd", marker="^", linestyle="none", label="Vehicle"),
                    Line2D([], [], color="#63449b", marker="*", linestyle="none", label="Goal")])
    axes[0].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=6, fontsize=8)
    fig.savefig(path, dpi=135)

def save_frame_result(directory, result, frame):
    save_grid(directory, result.scenario, result.grid)
    write_json(directory / "reconstruction.json", result.reconstruction)
    Image.fromarray(frame.rgb).save(directory / "image.png")
    Image.fromarray(result.mask.astype(np.uint8) * 255).save(directory / "mask.png")
