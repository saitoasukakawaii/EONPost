"""Analytical moving faces and shear histories, independent of solver CSVs."""

from dataclasses import replace

import numpy as np
import pytest

from eonpost.flow import analyze_frame
from eonpost.vascular import VascularMap, face_exchange
from eonpost.wall import WallHistory, wall_indices


def test_exact_face_sweep_and_backward_endpoint():
    old = np.array([[[0.0, 0, 0], [1.0, 0, 0], [0.0, 1, 0]]])
    inside = np.array([[0.0, 0.0, -1.0]])
    new = 2 * old + [0.0, 0.0, 1.0]
    velocity = np.tile([0.0, 0.0, 0.5], (1, 3, 1))
    # Area(t) = (1+t)^2/2. A one metre advance sweeps 7/6 m³.
    for order in ([0, 1, 2], [2, 1, 0]):
        q, mesh, rel, sweep = face_exchange(
            old[:, order], new[:, order], inside, inside + [0.0, 0.0, 1.0], velocity, 2.0
        )
        np.testing.assert_allclose([q, mesh, rel, sweep], [[1.0], [1.0], [0.0], [7 / 6]])
    with pytest.raises(ValueError, match="orientation"):
        face_exchange(old, new, inside, inside + [0, 0, 3], velocity, 1.0)


def test_mapping_uses_opposite_vertex_not_winding(tmp_path, swirl):
    p = tmp_path / "test.map"
    p.write_text("V 33 44 22 11 6\nS 11 22 33 44 5\n")
    m = VascularMap.read(p, swirl.mesh)
    (r,) = m.section_rows(0.0, swirl)
    assert r["section"] == 5 and r["area_m2"] == pytest.approx(0.5)
    assert r["Q_spatial_m3_s"] == pytest.approx(-1)
    assert r["mean_pressure_Pa"] == pytest.approx(10 + 1 / 3)
    assert r["Q_relative_BE_m3_s"] is None and r["swept_volume_m3"] is None
    moved = replace(swirl, xyz=swirl.xyz + [0, 0, 2])
    (r,) = m.section_rows(1.0, moved, (0.0, swirl.xyz))
    assert r["Q_relative_BE_m3_s"] == pytest.approx(0.0)
    assert r["swept_volume_m3"] == pytest.approx(-1.0)
    (v,) = m.volume_rows(0.0, analyze_frame(swirl))
    assert v["region"] == 6 and v["volume_m3"] == pytest.approx(1 / 6)
    with p.open("a") as f:
        f.write("S 33 11 22 44 5\n")
    with pytest.raises(ValueError, match="duplicate"):
        VascularMap.read(p, swirl.mesh)


def wall(tmp_path, swirl, start=0.0):
    p = tmp_path / "fake.csv"
    # Deliberately supply incorrect values. Only face identities are inputs.
    p.write_text("node_a,node_b,node_c,region,WSS_x_Pa,TAWSS_Pa,OSI\n33,11,22,7,900,900,900\n")
    return WallHistory(swirl.mesh, [p], 2.0, start, np.array([7]))


def shear(swirl, rate, rotated=False):
    # u = (rate*z,0,0), n = -ez. A rigid 90° rotation about z moves
    # both the mesh and the vector field. The material shear is unchanged.
    q = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) if rotated else np.eye(3)
    u = swirl.xyz[:, 2:] * [rate, 0.0, 0.0]
    return replace(swirl, xyz=swirl.xyz @ q, velocity=u @ q, ale=rotated)


def test_wall_rotates_in_material_frame_and_clips_start(tmp_path, swirl):
    w = wall(tmp_path, swirl, start=0.5)
    for t, f in enumerate((shear(swirl, 0.0), shear(swirl, 2.0, True))):
        w.update(t, f, analyze_frame(f))
    (r,) = w.rows()
    assert r["WSS_x_Pa"] == pytest.approx(0.0) and r["WSS_y_Pa"] == pytest.approx(-4.0)
    assert r["WSS_edge_Pa"] == pytest.approx(-4.0)
    assert r["TAWSS_Pa"] == pytest.approx(3.0)
    assert r["OSI"] == 0 and r["RRT_Pa_inv"] == pytest.approx(1 / 3)
    assert r["elapsed_s"] == 0.5
    assert w.surface(f).n_cells == 1


@pytest.mark.parametrize("rate,defined", [(1.0, 1), (0.0, 0)])
def test_oscillation_vs_undefined_shear(rate, defined, tmp_path, swirl):
    w = wall(tmp_path, swirl)
    for t, f in enumerate((shear(swirl, rate), shear(swirl, -rate))):
        w.update(t, f, analyze_frame(f))
    (r,) = w.rows()
    assert r["OSI_defined"] == defined and r["RRT_divergent"] == defined
    assert r["OSI"] == (0.5 if defined else None)
    assert r["RRT_Pa_inv"] is None
    assert w.report()["RRT_divergent_area_fraction"] == defined
    with pytest.raises(ValueError, match="exceeds"):
        wall_indices(np.array([1.0]), np.array([[1.0, 1.0]]), 1.0)
