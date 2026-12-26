"""Local PyVista viewer, isolated from batch analysis."""

import numpy as np

from .model import require
from .output import _triangles
from .query import validity


def _display(grid, name):
    """Select scalar values without modifying the input dataset."""
    require(name in grid.point_data or name in grid.cell_data, f"unknown field {name}")
    result = grid.copy(deep=False)
    attrs = result.point_data if name in result.point_data else result.cell_data
    values = attrs[name]
    require(values.ndim == 1 or values.shape[1] == 3, "select a scalar or a 3-vector")
    valid = validity(attrs, name)
    if values.ndim == 2:
        values = np.linalg.norm(values, axis=1)
        name += "_magnitude"
        attrs[name] = values
    if valid is not None and not valid.all():
        require(valid.any(), f"no defined values for {name}")
        attrs[name] = np.where(valid, values, np.nan)
    return result, name


def show(grid, *, field=None, slice=None, screenshot=None):
    import pyvista as pv

    if screenshot is not None:
        require(
            screenshot.suffix.lower() == ".png" and not screenshot.exists(),
            "provide a new PNG path for the screenshot",
        )
    name = field or grid.active_scalars_name or next(iter(grid.array_names), None)
    grid, name = _display(grid, name)
    plot = pv.Plotter(title="EONPost", window_size=(1280, 900), off_screen=screenshot is not None)
    plot.set_background("#f4f7fa")
    plot.add_text(name, position="upper_left", color="#142d47", font_size=12)
    style = dict(
        scalars=name,
        cmap="viridis",
        nan_color="#ccd3d9",
        scalar_bar_args=dict(
            title="",
            color="#142d47",
            label_font_size=14,
            position_x=0.20,
            position_y=0.025,
            width=0.60,
            height=0.08,
            n_labels=5,
            fmt="%.3g",
        ),
    )
    if slice:
        plot.add_mesh(
            _triangles(grid),
            color="#6286a0",
            opacity=0.12,
            show_scalar_bar=False,
        )
        if screenshot is None:
            plot.add_mesh_slice(grid, normal=slice, **style)
        else:
            cut = grid.slice(normal=slice)
            require(cut.n_points, "empty central section")
            plot.add_mesh(cut, **style)
        {"x": plot.view_yz, "y": plot.view_xz, "z": plot.view_xy}[slice]()
    else:
        plot.add_mesh(grid, **style)
        plot.view_isometric()
    plot.add_axes()
    plot.enable_parallel_projection()
    plot.reset_camera()
    plot.show(screenshot=str(screenshot) if screenshot is not None else None)
