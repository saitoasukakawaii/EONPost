"""Local PyVista viewer, isolated from batch analysis."""

import numpy as np

from .model import require


def show(grid, *, field=None, slice=None, screenshot=None):
    import pyvista as pv

    if screenshot is not None:
        require(
            screenshot.suffix.lower() == ".png" and not screenshot.exists(),
            "provide a new PNG path for the screenshot",
        )
    name = field or grid.active_scalars_name or next(iter(grid.array_names), None)
    require(name in grid.point_data or name in grid.cell_data, f"unknown field {name}")
    values = grid[name]
    require(values.ndim == 1 or values.shape[1] == 3, "select a scalar or a 3-vector")
    if values.ndim == 2:
        mag = name + "_magnitude"
        attrs = grid.point_data if name in grid.point_data else grid.cell_data
        attrs[mag] = np.linalg.norm(values, axis=1)
        name = mag
    plot = pv.Plotter(title="EONPost", window_size=(1280, 900), off_screen=screenshot is not None)
    plot.set_background("#f4f7fa")
    style = dict(
        scalars=name,
        cmap="viridis",
        scalar_bar_args=dict(
            title=name,
            color="#142d47",
            title_font_size=17,
            label_font_size=14,
            n_labels=5,
            fmt="%.3g",
        ),
    )
    if slice:
        plot.add_mesh(
            grid.extract_surface(algorithm="dataset_surface"),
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
