import csv

import numpy as np
import pytest
import pyvista as pv

from eonpost.query import extract, planar_section, probe_rows


@pytest.mark.parametrize("z", [0.0, 0.25])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_plane_on_boundary_and_interior(swirl, z, sign):
    grid = swirl.grid()
    area = 0.5 * (1 - z) ** 2
    cut, v = planar_section(grid, [0.0, 0.0, z], [0.0, 0.0, 2.0 * sign])
    assert cut.n_cells == 1
    assert v["area_m2"] == pytest.approx(area)
    assert v["Q_spatial_m3_s"] == pytest.approx(2.0 * area * sign)
    assert v["mean_pressure_Pa"] == pytest.approx(10 + (1 - z) / 3)
    with pytest.raises(ValueError, match="zero"):
        planar_section(grid, [0, 0, 0], [0, 0, 0])


def test_connected_component(swirl):
    grid = swirl.grid()
    other = grid.translate([4.0, 0.0, 0.0], inplace=False)
    other.point_data["velocity"] = -swirl.velocity
    both = grid.merge(other, merge_points=False)
    _, left = planar_section(both, [0, 0, 0.5], [0, 0, 1])
    _, right = planar_section(both, [4, 0, 0.5], [0, 0, 1])
    _, allc = planar_section(both, [4, 0, 0.5], [0, 0, 1], all_components=True)
    assert left["Q_spatial_m3_s"] == pytest.approx(0.25)
    assert right["Q_spatial_m3_s"] == pytest.approx(-0.25)
    assert allc["Q_spatial_m3_s"] == pytest.approx(0.0)
    assert allc["area_m2"] == pytest.approx(0.25)


def test_probes_and_line_keep_invalid_samples_empty(tmp_path, swirl):
    a, b = list(probe_rows(0.5, swirl, [[0.125, 0.25, 0.25], [1, 1, 1]]))
    assert a["valid"] and a["velocity_x_m_s"] == pytest.approx(-0.75)
    assert a["pressure_Pa"] == pytest.approx(10.125)
    assert not b["valid"] and b["speed_m_s"] is None and b["pressure_Pa"] is None
    output = extract(
        swirl.grid(), tmp_path, operation="line", origin=[0, 0, 0.25], end=[1, 0, 0.25], samples=5
    )
    assert output["valid_samples"] == 4
    with (tmp_path / "line.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5 and rows[-1]["pressure"] == "" and rows[-1]["velocity_y"] == ""
    np.testing.assert_allclose([float(r["pressure"]) for r in rows[:4]], [10, 10.25, 10.5, 10.75])


@pytest.mark.parametrize(
    "op,opts",
    [
        ("clip", dict(origin=[0.2, 0.2, 0.2], normal=[0.0, 0.0, 1.0])),
        ("streamlines", dict(seeds=[[0.1, 0.1, 0.1]])),
        ("contour", dict(field="pressure", value=10.25)),
        ("threshold", dict(field="pressure", value=10.25)),
    ],
)
def test_vtk_filters_write_readable_output(tmp_path, swirl, op, opts):
    result = extract(swirl.grid(), tmp_path, operation=op, **opts)
    output = pv.read(tmp_path / result["output"])
    assert result["cells"] == output.n_cells > 0 and result["points"] == output.n_points > 0


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_coplanar_inlets_on_opposite_sides_and_crossing_branch(swirl, sign):
    grid = swirl.grid()
    lower = grid.translate([2, 0, 0], inplace=False)
    lower.points[3, 2] = -1.0
    crossing = grid.translate([4, 0, -0.5], inplace=False)
    branch = grid.merge([lower, crossing], merge_points=False)
    axis = [0, 0, sign]
    for origin in ([0.2, 0.2, 0], [2.2, 0.2, 0]):
        _, section = planar_section(branch, origin, axis)
        assert section["area_m2"] == pytest.approx(0.5)
    _, combined = planar_section(branch, [0, 0, 0], axis, all_components=True)
    assert combined["area_m2"] == pytest.approx(1.125)
    assert combined["Q_spatial_m3_s"] == pytest.approx(2.25 * sign)


def test_nearest_triangle_not_vertex_and_no_double_counted_internal_face(swirl):
    grid = swirl.grid()
    lower = grid.copy()
    lower.points[3, 2] = -1
    small = grid.scale(0.01, inplace=False).translate([0.4, -0.01, 0], inplace=False)
    # The origin is inside the large triangle but closer to a small triangle vertex.
    both = grid.merge([lower, small])
    _, nearest = planar_section(both, [0.4, 0.1, 0], [0, 0, 1])
    assert nearest["area_m2"] == pytest.approx(0.5)
    _, total = planar_section(both, [0.4, 0.1, 0], [0, 0, 1], all_components=True)
    assert total["area_m2"] == pytest.approx(0.50005)


def test_invalid_values_do_not_create_contours_or_sampled_data(tmp_path, swirl):
    from eonpost.viewer import _display

    grid = swirl.grid()
    grid.point_data["total_intensity"] = np.array([1.0, 0, 1, 1])
    grid.point_data["total_intensity_valid"] = np.array([1, 0, 1, 1], dtype=np.uint8)
    plotted, field = _display(grid, "total_intensity")
    assert np.isnan(plotted[field][1])
    assert grid[field][1] == 0
    with pytest.raises(ValueError, match="fully defined"):
        extract(grid, tmp_path, operation="contour", field=field, value=0.5)
    info = extract(
        grid,
        tmp_path,
        operation="line",
        field=field,
        origin=[0, 0, 0],
        end=[0.2, 0.2, 0.2],
        samples=3,
    )
    assert info["valid_samples"] == 1
    with (tmp_path / "line.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0][field] == "1.0" and rows[1][field] == rows[2][field] == ""
    cut, _ = planar_section(grid, [0, 0, 0.9], [0, 0, 1])
    assert np.count_nonzero(cut["total_intensity_valid"]) == 2
    assert grid["total_intensity_valid"].dtype == np.uint8


@pytest.mark.parametrize("field,mask", [("OSI", "OSI_defined"), ("RRT_Pa_inv", "RRT_finite")])
def test_wall_mask_for_threshold_and_display(tmp_path, swirl, field, mask):
    from eonpost.output import _triangles
    from eonpost.viewer import _display

    wall = _triangles(swirl.grid())
    wall.cell_data[field] = np.array([0.0, 0.0, 0.1, 0.2])
    wall.cell_data[mask] = np.array([0, 1, 1, 1], dtype=np.uint8)
    plotted, _ = _display(wall, field)
    assert np.isnan(plotted[field][0]) and plotted[field][1] == 0
    result = extract(wall, tmp_path, operation="threshold", field=field, value=0)
    assert result["cells"] == result["valid_input_cells"] == 3


def test_oblique_face_does_not_extrapolate_or_hide_valid_neighbor(tmp_path, swirl):
    # vtkTetra can return an "inside" status for slightly negative shape
    # weights even with an explicitly zero locator tolerance.
    outside = [0.6001, 0.2, 0.2]
    face, miss = list(probe_rows(0.5, swirl, [[0.6, 0.2, 0.2], outside]))
    assert face["valid"] and not miss["valid"] and miss["pressure_Pa"] is None
    points = np.vstack([swirl.xyz, np.ones(3)])
    grid = pv.UnstructuredGrid({10: np.array([[0, 1, 2, 3], [4, 1, 3, 2]])}, points)
    grid.point_data["pressure"] = np.array([0.0, 0.0, 0.0, 0.0, 2.0])
    grid.cell_data["region"] = np.array([13, 17])
    out = extract(
        grid, tmp_path, operation="line", origin=outside, end=[0.5999, 0.2, 0.2], samples=3
    )
    assert out["valid_samples"] == 3
    result = pv.read(tmp_path / "line.vtp")
    np.testing.assert_allclose(result["pressure"], [1.0e-4, 0.0, 0.0], atol=5e-15)
    assert result["region"][0] == 17 and result["region"][2] == 13
