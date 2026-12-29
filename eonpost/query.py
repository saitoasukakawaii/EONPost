"""VTK data queries. Probes do not snap out-of-domain points onto the wall."""

from pathlib import Path

import numpy as np

from .model import ARITY, finite, require
from .output import _triangles, save_grid, table


def validity(attributes, name):
    """Return the field's support, never treating zero placeholders as data."""
    mask = {"OSI": "OSI_defined", "RRT_Pa_inv": "RRT_finite"}.get(name, name + "_valid")
    if name.endswith("_barycentric"):
        mask = name.removesuffix("_barycentric") + "_anisotropy_valid"
    if name == "LNH" and "LNH_coverage" in attributes:
        return attributes["LNH_coverage"] > 0
    if mask in attributes:
        return attributes[mask] >= 1 - 1e-12
    return None


def _for_interpolation(grid):
    # Integer interpolation can round a fractional support flag up to one.
    keys = [key for key in grid.point_data if key.endswith("_valid")]
    if not keys:
        return grid
    result = grid.copy(deep=False)
    for key in keys:
        result.point_data[key] = grid.point_data[key].astype(float)
    return result


def _finish_interpolation(result):
    for key in list(result.point_data):
        if key.endswith("_valid"):
            result.point_data[key] = (result.point_data[key] >= 1 - 1e-12).astype(np.uint8)
    return result


def _point(value):
    p = finite("position", np.asarray(value, dtype=float))
    require(p.shape == (3,), "expected three coordinates")
    return p


def _volume_samples(xyz, grid):
    """Require a convex interpolation stencil for the supported linear elements."""
    import pyvista as pv
    from vtkmodules.vtkCommonCore import reference, vtkIdList
    from vtkmodules.vtkCommonDataModel import (
        vtkDataSetAttributes,
        vtkGenericCell,
        vtkStaticCellLocator,
    )

    locator = vtkStaticCellLocator()
    locator.SetDataSet(grid)
    locator.BuildLocator()
    result = pv.PolyData(xyz)
    nodes = grid.GetPointData()
    output = result.GetPointData()
    output.InterpolateAllocate(nodes, len(xyz))
    owner = np.full(len(xyz), -1, dtype=np.int64)
    cell, candidates = vtkGenericCell(), vtkIdList()
    coords, weights = [0.0] * 3, [0.0] * max(ARITY.values())
    tol = 128 * np.finfo(float).eps

    def stencil():
        w = weights[: cell.GetNumberOfPoints()]
        if not np.isfinite(w).all() or min(w) < -tol or abs(sum(w) - 1) > tol:
            return None
        w = np.maximum(w, 0.0)
        return w / w.sum()

    for i, x in enumerate(xyz):
        index = locator.FindCell(x, 0.0, cell, coords, weights)
        w = stencil() if index >= 0 else None
        if index >= 0 and w is None:
            # VTK may accept small negative barycentric weights even when
            # tol2 == 0. A different cell across the same face may contain x.
            locator.FindCellsWithinBounds(np.repeat(x, 2), candidates)
            for j in range(candidates.GetNumberOfIds()):
                other = candidates.GetId(j)
                if other == index:
                    continue
                grid.GetCell(other, cell)
                if (
                    cell.EvaluatePosition(
                        x, [0.0] * 3, reference(0), coords, reference(0.0), weights
                    )
                    == 1
                ):
                    w = stencil()
                    if w is not None:
                        index = other
                        break
        if w is None:
            output.NullData(i)
        else:
            owner[i] = index
            output.InterpolatePoint(nodes, i, cell.GetPointIds(), w)
    valid = owner >= 0
    for key, values in grid.cell_data.items():
        if key not in result.point_data and key != "vtkGhostType":
            a = np.zeros((len(xyz), *values.shape[1:]), dtype=values.dtype)
            a[valid] = values[owner[valid]]
            result.point_data[key] = a
    result.point_data["vtkValidPointMask"] = valid.astype(np.uint8)
    result.point_data["vtkGhostType"] = (~valid).astype(np.uint8) * vtkDataSetAttributes.HIDDENPOINT
    result.cell_data["vtkGhostType"] = (~valid).astype(np.uint8) * vtkDataSetAttributes.HIDDENCELL
    return result


def sample(points, grid):
    import pyvista as pv

    xyz = finite("probe coordinates", np.array(points, dtype=float))
    require(
        xyz.ndim == 2 and xyz.shape[1] == 3 and len(xyz) > 0, "expected n × 3 probe coordinates"
    )
    source = _for_interpolation(grid)
    if (
        grid.IsA("vtkUnstructuredGrid")
        and grid.n_cells
        and set(np.unique(grid.celltypes)) <= ARITY.keys()
    ):
        values = _volume_samples(xyz, source)
    else:
        values = pv.PolyData(xyz).sample(source, locator="static_cell", snap_to_closest_point=False)
    return _finish_interpolation(values)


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


def _section_surface(grid, origin, axis):
    """Add coplanar exterior faces missed by VTK's one-sided zero convention."""
    cut = grid.slice(normal=axis, origin=origin, generate_triangles=True)
    if not grid.IsA("vtkUnstructuredGrid"):
        return cut
    # A plane can meet one branch in its interior *and* touch an inlet of
    # another. Reversing the entire plane can lose the opposite inlet. Only
    # consider exterior triangles, as an interior face must count exactly once.
    tol = 32 * np.finfo(float).eps * max(grid.length, np.linalg.norm(origin))

    def on_plane(points):
        return np.abs((points - origin) @ axis) <= tol

    if np.count_nonzero(on_plane(grid.points)) < 3:
        return cut
    shell = _triangles(grid)
    faces = shell.faces.reshape(-1, 4)[:, 1:]
    candidates = np.flatnonzero(on_plane(shell.points)[faces].all(axis=1))
    if not len(candidates):
        return cut
    if len(cut.faces):
        centers = shell.points[faces[candidates]].mean(axis=1, dtype=float)
        _, closest = cut.find_closest_cell(centers, return_closest_point=True)
        candidates = candidates[np.linalg.norm(centers - closest, axis=1) > tol]
        if not len(candidates):
            return cut
    extra = _triangles(shell.extract_cells(candidates))
    if not len(cut.faces):
        return extra
    return cut.append_polydata(extra)


def planar_section(grid, origin, normal, *, all_components=False):
    """Triangulated VTK section, spatial flux positive along the supplied normal."""
    axis = _point(normal)
    require(np.linalg.norm(axis) > 0, "zero plane normal")
    axis = axis / np.linalg.norm(axis)
    origin = _point(origin)
    cut = _section_surface(_for_interpolation(grid), origin, axis)
    require(len(cut.faces), "empty plane section")
    cut = cut.clean(
        tolerance=0.0, lines_to_points=False, polys_to_lines=False, strips_to_polys=False
    )
    area = cut.compute_cell_sizes(length=False, area=True, volume=False)["Area"]
    require(np.any(area > 0), "empty plane section")
    if np.any(area <= 0):
        cut = cut.remove_cells(np.flatnonzero(area <= 0))
    if not all_components:
        # Use the nearest triangle, not the nearest tessellation vertex.
        seed = cut.find_closest_cell(origin)
        cut = cut.connectivity("cell_seed", cell_ids=[int(seed)], label_regions=False)
    cut = _finish_interpolation(cut)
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
    for key in ("pressure", "mean_pressure_Pa"):
        if key in cut.point_data:
            summary["mean_pressure_Pa"] = float(da @ cut[key][tris].mean(axis=1) / da.sum())
            break
    return cut, summary


def _scalar(grid, field):
    require(
        (field in grid.point_data or field in grid.cell_data) and grid[field].ndim == 1,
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
            support = validity(result.point_data, field)
            if support is not None:
                valid &= support
                info["valid_samples"] = int(valid.sum())

        def rows():
            for i, (x, y, z) in enumerate(points):
                r = dict(
                    distance_m=float(np.linalg.norm(points[i] - points[0])),
                    x_m=x,
                    y_m=y,
                    z_m=z,
                    valid=int(valid[i]),
                )
                for name in (
                    [field]
                    if field
                    else ("pressure", "mean_pressure_Pa", "velocity", "mean_velocity_m_s")
                ):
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
        result = _for_interpolation(grid).clip(normal=normal, origin=_point(origin), invert=False)
        _finish_interpolation(result)
    elif operation in ("contour", "threshold"):
        _scalar(grid, field)
        require(value is not None and np.isfinite(value), "expected a threshold or contour value")
        is_cell = field in grid.cell_data
        support = validity(grid.cell_data if is_cell else grid.point_data, field)
        if support is not None and not np.all(support):
            # Never create an isosurface on a boundary with zero padding.
            grid = (
                grid.extract_cells(support)
                if is_cell
                else grid.extract_points(support, adjacent_cells=False)
            )
            require(grid.n_cells, "no cells with fully defined field values")
            info["valid_input_cells"] = grid.n_cells
        if operation == "threshold":
            result = grid.threshold(value, scalars=field, method="upper")
        else:
            if field in grid.cell_data:
                grid = grid.cell_data_to_point_data()
                info["interpolation"] = "VTK cell to point averaging for display"
            result = _for_interpolation(grid).contour([value], scalars=field)
            _finish_interpolation(result)
    else:
        raise ValueError(f"unknown operation {operation}")
    require(result.n_cells and result.n_points, "filter returned an empty result")
    name = operation + (".vtp" if result.IsA("vtkPolyData") else ".vtu")
    save_grid(root / name, result)
    return dict(**info, output=name, points=result.n_points, cells=result.n_cells)
