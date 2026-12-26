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
