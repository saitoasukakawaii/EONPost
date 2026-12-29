import numpy as np
import pytest

from eonpost.fem import inner, mass_matrix, rule
from eonpost.flow import analyze_frame, invariants
from eonpost.model import Frame, Mesh
from eonpost.query import probe_rows


def test_rotation_and_helicity(swirl):
    x = analyze_frame(swirl, density=2.0, viscosity=0.1)
    v = x.cells
    np.testing.assert_allclose(v["vorticity_s_inv"], [[0, 0, 6]])
    for key, expected in {
        "Q_s2_inv": 9,
        "lambda2_s2_inv": -9,
        "lambda_ci_s_inv": 3,
        "divergence_s_inv": 0,
        "enstrophy_s2_inv": 18,
        "strain_rate_s_inv": 0,
        "viscous_loss_W_m3": 0,
        "helicity_m_s2": 12,
    }.items():
        assert v[key][0] == pytest.approx(expected)
    assert x.summary["volume_m3"] == pytest.approx(1 / 6)
    assert x.summary["mean_pressure_Pa"] == pytest.approx(10.25)
    assert x.summary["kinetic_J"] == pytest.approx((4 + 9 * 0.2) / 6)
    assert x.summary["H_signed_m4_s2"] == pytest.approx(2.0)
    assert x.summary["H_absolute_m4_s2"] == pytest.approx(2.0)


def test_invariants_shear_expansion_strain():
    g = np.array([[[0.0, 3.0, 0], [0, 0, 0], [0, 0, 0]], 2 * np.eye(3), np.diag([2.0, -2.0, 0])])
    x = invariants(g, swirl=True)
    np.testing.assert_allclose(x["Q_s2_inv"], [0, -6, -4])
    np.testing.assert_allclose(x["second_invariant_s2_inv"], [0, 12, -4])
    np.testing.assert_allclose(x["lambda2_s2_inv"], [0, 4, 4])
    np.testing.assert_allclose(x["lambda_ci_s_inv"], 0.0)
    np.testing.assert_allclose(x["strain_rate_s_inv"], [3, np.sqrt(24), 4])


def test_uniform_flow_no_lnh(tetra):
    f = Frame(tetra, tetra.reference, np.full((4, 3), 3.0), None, False, 1, 4)
    z = analyze_frame(f)
    assert z.summary["LNH_valid_volume_fraction"] == 0.0
    assert z.summary["mean_LNH"] is None
    assert "mean_pressure_Pa" not in z.summary
    assert "kinetic_J" not in z.summary
    assert "viscous_loss_W" not in z.summary


CUBE = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float
)


@pytest.mark.parametrize(
    "kind,x,volume",
    [
        (10, CUBE[[0, 1, 3, 4]], 1 / 6),
        (12, CUBE, 1.0),
        (13, CUBE[[0, 1, 3, 4, 5, 7]], 0.5),
        (14, np.vstack([CUBE[:4], [0.5, 0.5, 1]]), 1 / 3),
    ],
)
def test_mixed_reference_rules(kind, x, volume):
    n = len(x)
    mesh = Mesh(x, np.arange(n), {kind: np.arange(n)[None, :]}, np.array([1]), np.array([10]), True)
    for a, da, w in rule(kind):
        np.testing.assert_allclose(a.sum(), 1.0)
        np.testing.assert_allclose(da.sum(axis=0), 0.0, atol=1e-15)
        assert w > 0
    linear = np.array([[1.0, 2, 3], [-5, 2, 1], [1, -2, 3]])
    u = x @ linear.T + np.array([2, -2, 1])
    f = Frame(mesh, x, u, None, False, 1, n)
    point = x.mean(axis=0)
    reading = next(probe_rows(0.0, f, [point]))
    assert reading["valid"] and reading["pressure_Pa"] is None
    np.testing.assert_allclose(
        [reading[f"velocity_{c}_m_s"] for c in "xyz"],
        point @ linear.T + np.array([2, -2, 1]),
        atol=1e-12,
    )
    z = analyze_frame(f, density=1.0)
    np.testing.assert_allclose(z.cells["gradient_s_inv"][0], linear, atol=5e-14)
    assert z.summary["volume_m3"] == pytest.approx(volume)
    m = mass_matrix(mesh)
    assert m.sum() == pytest.approx(volume)
    assert np.all(np.linalg.eigvalsh(m.toarray()) > 0)
    assert z.summary["kinetic_J"] == pytest.approx(0.5 * inner(u[None], u[None], m)[0, 0])
    np.testing.assert_allclose(
        mass_matrix(mesh, lumped=True).diagonal(), np.asarray(m.sum(axis=1)).ravel()
    )


def test_tet_mass_matrix_and_invalid_mesh(tetra):
    np.testing.assert_allclose(mass_matrix(tetra).toarray(), (np.eye(4) + 1) / 120)
    with pytest.raises(ValueError, match="singular"):
        mass_matrix(tetra, xyz=tetra.reference[[0, 1, 2, 2]])
    with pytest.raises(ValueError, match="inverted"):
        mass_matrix(tetra, xyz=tetra.reference[[0, 2, 1, 3]])


def test_ale_current_coordinates_only(tetra):
    x = tetra.reference.copy()
    x[:, 0] *= 2
    f = Frame(tetra, x, x.copy(), None, True, 1, 4)
    result = analyze_frame(f)
    assert result.summary["volume_m3"] == pytest.approx(1 / 3)
    np.testing.assert_allclose(result.cells["gradient_s_inv"][0], np.eye(3))
    assert mass_matrix(tetra).sum() == pytest.approx(1 / 6)
