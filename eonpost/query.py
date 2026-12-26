"""VTK data queries. Probes do not snap out-of-domain points onto the wall."""

from pathlib import Path

import numpy as np

from .model import finite, require
from .output import save_grid, table


def _point(value):
    p = finite("position", np.asarray(value, dtype=float))
    require(p.shape == (3,), "expected three coordinates")
    return p


def sample(points, grid):
    import pyvista as pv

    xyz = finite("probe coordinates", np.array(points, dtype=float))
    require(
        xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) > 0, "expected n × 3 probe coordinates"
    )
    return pv.PolyData(xyz).sample(grid, locator="static_cell", snap_to_closest_point=False)


def probe_rows(time, frame, positions):
    data = sample(positions, frame.grid())
    for j, (x, y, z) in enumerate(positions):
        valid = int(data["vtkValidPointMask"][j])
        u = data["velocity"][j] if valid else [None] * 3
        yield dict(
            time_s=time,
            probe=j + 1,
            x_m=x,
            y_m=y,
            z_m=z,
            valid=valid,
            velocity_x_m_s=u[0],
            velocity_y_m_s=u[1],
            velocity_z_m_s=u[2],
            speed_m_s=float(np.linalg.norm(u)) if valid else None,
            pressure_Pa=data["pressure"][j] if valid and frame.pressure is not None else None,
        )


def planar_section(grid, origin, normal, *, all_components=False):
    """Triangulated VTK section, spatial flux positive along the supplied normal."""
    axis = _point(normal)
    require(np.linalg.norm(axis) > 0, "zero plane normal")
    axis = axis / np.linalg.norm(axis)
    origin = _point(origin)
    # VTK assigns points exactly on a plane to one side. The reverse cut
    # covers a coplanar inlet at the bounding face. Preserve the user's sign.
    for n in (axis, -axis):
        cut = grid.slice(normal=n, origin=origin, generate_triangles=True)
        if cut.n_cells and len(cut.faces):
            cut = cut.clean(
                tolerance=0.0, lines_to_points=False, polys_to_lines=False, strips_to_polys=False
            )
            area = cut.compute_cell_sizes(length=False, area=True, volume=False)["Area"]
            if np.any(area > 0):
                if np.any(area <= 0):
                    cut = cut.remove_cells(np.flatnonzero(area <= 0))
                break
    else:
        raise ValueError("empty plane section")
    if not all_components:
        cut = cut.connectivity("closest", closest_point=origin, label_regions=False)
    tris = cut.faces.reshape(-1, 4)[:, 1:]
    x = cut.points[tris]
    da = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
    require(da.sum() > 0, "zero area plane section")
    summary = dict(
        area_m2=float(da.sum()),
        normal=axis.tolist(),
        components="all" if all_components else "closest",
    )
    for key in ("velocity", "mean_velocity_m_s"):
        if key in cut.point_data:
            normal_velocity = cut.point_data[key] @ axis
            summary["Q_spatial_m3_s"] = float(da @ normal_velocity[tris].mean(axis=1))
            cut.point_data["normal_velocity_m_s"] = normal_velocity
            break
    if "pressure" in cut.point_data:
        summary["mean_pressure_Pa"] = float(da @ cut["pressure"][tris].mean(axis=1) / da.sum())
    return cut, summary


def _scalar(grid, field):
    require(
        field in grid.array_names and grid[field].ndim == 1,
        f"{field} is not a scalar, choose a point or cell scalar",
    )


def streamlines(grid, seeds, *, max_length=None):
    import pyvista as pv

    array = "velocity" if "velocity" in grid.point_data else "mean_velocity_m_s"
    require(array in grid.point_data, "no velocity for streamlines")
    source = pv.PolyData(np.asarray(seeds, dtype=float))
    result = grid.streamlines_from_source(
        source,
        vectors=array,
        integration_direction="both",
        integrator_type=45,
        initial_step_length=0.15,
        max_steps=4000,
        max_length=2 * grid.length if max_length is None else max_length,
        compute_vorticity=False,
    )
    require(result.n_lines > 0, "no streamlines, check seeds and non-zero velocity")
    return result


def extract(
    grid,
    out,
    *,
    operation,
    origin=None,
    normal=None,
    end=None,
    samples=101,
    field=None,
    value=None,
    seeds=None,
    all_components=False,
):
    """Write a single filter result, plus a quantitative section or line table."""
    root = Path(out)
    info = {"operation": operation}
    if operation == "line":
        require(
            samples >= 2 and not np.array_equal(_point(origin), _point(end)),
            "invalid sampling line",
        )
        points = np.linspace(origin, end, samples)
        result = sample(points, grid)
        valid = result["vtkValidPointMask"].astype(bool)
        info.update(valid_samples=int(valid.sum()), samples=samples)
        if field is not None:
            _scalar(grid, field)

        def rows():
            for i, (x, y, z) in enumerate(points):
                r = dict(
                    distance_m=float(np.linalg.norm(points[i] - points[0])),
                    x_m=x,
                    y_m=y,
                    z_m=z,
                    valid=int(valid[i]),
                )
                for name in [field] if field else ("pressure", "velocity", "mean_velocity_m_s"):
                    if name in result.point_data:
                        a = result.point_data[name][i]
                        if np.ndim(a):
                            for j, v in enumerate(a):
                                r[name + "_" + "xyz"[j]] = v if valid[i] else None
                        else:
                            r[name] = a if valid[i] else None
                yield r

        table(root / "line.csv", rows())
    elif operation == "slice":
        result, section = planar_section(grid, origin, normal, all_components=all_components)
        info.update(section)
    elif operation == "streamlines":
        require(seeds, "expected --seed x y z")
        result = streamlines(grid, seeds)
    elif operation == "clip":
        require(np.linalg.norm(_point(normal)) > 0, "zero clip normal")
        result = grid.clip(normal=normal, origin=_point(origin), invert=False)
    elif operation in ("contour", "threshold"):
        _scalar(grid, field)
        require(value is not None and np.isfinite(value), "expected a threshold or contour value")
        if operation == "threshold":
            result = grid.threshold(value, scalars=field, method="upper")
        else:
            if field in grid.cell_data:
                grid = grid.cell_data_to_point_data()
                info["interpolation"] = "VTK cell to point averaging for display"
            result = grid.contour([value], scalars=field)
    else:
        raise ValueError(f"unknown operation {operation}")
    require(result.n_cells and result.n_points, "filter returned an empty result")
    name = operation + (".vtp" if result.IsA("vtkPolyData") else ".vtu")
    save_grid(root / name, result)
    return dict(**info, output=name, points=result.n_points, cells=result.n_cells)
