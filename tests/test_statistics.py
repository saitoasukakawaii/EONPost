import numpy as np
import pytest

from eonpost.energy import energy_history, tet_budget
from eonpost.fem import mass_matrix
from eonpost.statistics import phase_statistics, sampling, statistics


def test_irregular_weights_and_stress():
    t = np.array([0.0, 1.0, 4.0])
    plan = sampling(t)
    np.testing.assert_allclose(plan.weights, [0.125, 0.5, 0.375])
    u = t[:, None, None] * np.array([1.0, -2.0, 0])
    z = statistics(u, plan, density=5.0, reference_speed=4)
    variance = 2.5
    np.testing.assert_allclose(z["mean_velocity_m_s"], [[2, -4, 0]])
    assert z["total_covariance_m2_s2"][0, 0, 1] == pytest.approx(-2 * variance)
    assert z["total_k_m2_s2"][0] == pytest.approx(0.5 * 5 * variance)
    assert z["total_intensity"][0] == pytest.approx(np.sqrt(5 * variance / 3) / 4)
    assert z["total_stress_Pa"][0, 0, 1] == pytest.approx(10 * variance)
    np.testing.assert_allclose(z["total_barycentric"], [[1.0, 0, 0]], atol=1e-14)


def test_isotropic_and_stagnation_masks():
    x = np.vstack((np.eye(3), -np.eye(3)))[:, None]
    p = sampling(np.arange(6), weighting="uniform")
    z = statistics(x, p)
    assert z["total_intensity_valid"][0] == 0
    assert z["total_k_m2_s2"][0] == pytest.approx(0.5)
    np.testing.assert_allclose(
        z["total_barycentric"], [[0.0, 0.0, 1.0]], rtol=0, atol=4 * np.finfo(float).eps
    )
    q = statistics(np.ones_like(x), p)
    assert not q["total_anisotropy_valid"].any()
    assert not q["total_intensity"].any()


@pytest.mark.parametrize("closed", [True, False])
def test_phase_decomposition_removes_deterministic_pulse(closed):
    t = np.r_[0.0, 0.1, 0.4, 0.8, 1.0, 1.1, 1.4, 1.8, 2.0][: 8 + int(closed)]
    plan = sampling(t, period=1.0)
    assert plan.duplicate_end == closed and plan.cycles == 2 and plan.phases == 4
    np.testing.assert_allclose(plan.weights[:4] * 2, [0.15, 0.2, 0.35, 0.30])
    x = np.tile(np.array([1.0, 4.0, 2.0, -1.0]), 3)[: len(t), None, None] * np.array([1.0, 1.0, 0])
    z = statistics(x, plan)
    np.testing.assert_array_equal(z["residual_k_m2_s2"], 0.0)
    np.testing.assert_allclose(z["total_k_m2_s2"], z["coherent_k_m2_s2"])
    x[:4, :, 2] += 3.0
    x[4:8, :, 2] -= 3.0
    z = statistics(x, plan)
    np.testing.assert_allclose(z["residual_k_m2_s2"], 4.5)
    np.testing.assert_allclose(
        z["total_covariance_m2_s2"],
        z["coherent_covariance_m2_s2"] + z["residual_covariance_m2_s2"],
        rtol=2e-15,
        atol=1e-15,
    )
    np.testing.assert_array_equal(
        z["total_covariance_m2_s2"], z["total_covariance_m2_s2"].transpose(0, 2, 1)
    )
    fields = list(phase_statistics(x, plan))
    assert len(fields) == 4
    for _, out in fields:
        np.testing.assert_allclose(out["residual_k_m2_s2"], 4.5)


@pytest.mark.parametrize(
    "t,period",
    [
        ([0.0, 1.0, 1.0], None),
        ([0.0, 1.0, np.nan], None),
        ([0, 0.5, 1.0, 1.6], 1.0),
        ([0, 0.5, 1.0], 1.0),
        ([0, 0.25, 0.5, 0.75, 1.0, 1.25], 1.0),
        ([0, 1, 2], -1),
    ],
)
def test_malformed_time(t, period):
    with pytest.raises(ValueError):
        sampling(t, period=period)


def test_exact_strain_loss_and_production(tetra):
    # U = (2y,0,0), u' = ±(3y,4,0); Rxy=12y and <y>_cell = 1/4.
    y = tetra.reference[:, 1]
    m = np.column_stack([2 * y, 0 * y, 0 * y])
    f = np.column_stack([3 * y, np.full(4, 4.0), 0 * y])
    a = np.stack([m - f, m + f])
    p = sampling([0.0, 1.0])
    result = tet_budget(a, tetra, p, kinematic_viscosity=0.01)
    assert result["reference_dissipation_m2_s3"][0] == pytest.approx(0.09)
    assert result["reference_production_m2_s3"][0] == pytest.approx(-6.0)
    assert result["reference_k_m2_s2"][0] == pytest.approx(0.5 * (0.9 + 16))
    hist = energy_history(a, mass_matrix(tetra), p, budget_mb=0.0003)
    np.testing.assert_allclose(hist["total"], (16 + 0.9) / 6)


def test_tiny_same_phase_variation_survives_large_pulsation():
    # Subtraction of a global offset first would erase the difference at phase 1.
    plan = sampling([0.0, 1.0, 2.0, 3.0], period=2.0)
    data = np.zeros((4, 1, 3))
    data[:, 0, 0] = [1.0e10, 1.0e-9, 1.0e10, 3.0e-9]
    z = statistics(data, plan)
    np.testing.assert_allclose(z["residual_k_m2_s2"], [2.5e-19], rtol=1e-14, atol=0)


def test_running_cycle_diagnostics_against_direct_covariance(tetra):
    from eonpost.energy import phase_diagnostics

    p = sampling(np.add.outer(np.arange(5.0), [0.0, 0.1, 0.7]).ravel(), period=1.0)
    U = np.random.default_rng(542).normal(size=(5, 3, 4, 3))
    M = mass_matrix(tetra)
    W = p.weights[:3] * 5

    def sq(x):
        return np.einsum("...ni,nk,...ki->...", x, M.toarray(), x) / M.sum()

    history = energy_history(U.reshape(15, 4, 3), M, p, budget_mb=0.0004)
    cycles, phases = phase_diagnostics(history, p, M.sum())
    assert len(phases) == 3 and len(cycles) == 5
    assert cycles[0]["residual_k_m2_s2"] is None
    assert cycles[0]["trailing_residual_k_m2_s2"] is None
    for n in range(2, 6):
        x = U[:n]
        m = x.mean(axis=0)
        k = 0.5 * sq(x - m).mean(axis=0)
        row = cycles[n - 1]
        assert row["residual_k_m2_s2"] == pytest.approx(W @ k)
        last = U[-n:]
        tail = 0.5 * sq(last - last.mean(axis=0)).mean(axis=0)
        assert row["trailing_residual_k_m2_s2"] == pytest.approx(W @ tail)
        assert row["trailing_from_s"] == p.times[-n * p.phases]
        if n == 2:
            np.testing.assert_allclose(k, [r["early_residual_k_m2_s2"] for r in phases])
            np.testing.assert_allclose(tail, [r["late_residual_k_m2_s2"] for r in phases])
        assert row["phase_mean_change_rms_m_s"] == pytest.approx(
            np.sqrt(W @ sq(m - x[:-1].mean(axis=0)))
        )
        assert row["adjacent_rms_m_s"] == pytest.approx(np.sqrt(W @ sq(x[-1] - x[-2])))
        if n == 5:
            np.testing.assert_allclose(k, [r["residual_k_m2_s2"] for r in phases])


def test_pressure_variance_and_phase_mean():
    from eonpost.statistics import pressure_statistics

    p = sampling(np.arange(9.0), period=4.0)
    pressure = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0, 999.0])[:, None] + np.array(
        [1e5, 2e5]
    )
    s = pressure_statistics(pressure, p, chunk=1)
    np.testing.assert_allclose(s["mean_pressure_Pa"], [1e5 + 3.5, 2e5 + 3.5])
    np.testing.assert_allclose(s["residual_pressure_rms_Pa"], 1)
    np.testing.assert_allclose(s["coherent_pressure_rms_Pa"], np.sqrt(1.25))
    np.testing.assert_allclose(s["total_pressure_rms_Pa"], 1.5)
    for j, (_, phase) in enumerate(phase_statistics(np.ones((9, 2, 3)), p, pressure=pressure)):
        np.testing.assert_allclose(phase["mean_pressure_Pa"], np.array([1e5, 2e5]) + 2 + j)
        np.testing.assert_allclose(phase["residual_pressure_rms_Pa"], 1)


def test_reverse_innovation_preserves_quiet_tail_with_large_startup(tetra):
    from eonpost.energy import phase_diagnostics

    plan = sampling(np.arange(12.0) / 3, period=1.0)
    u = np.zeros((4, 3, 4, 3))
    u[0, :, :, 0] = 1e9
    u[-1, :, :, 0] = 1e-10
    mass = mass_matrix(tetra)
    h = energy_history(u.reshape(-1, 4, 3), mass, plan, budget_mb=0.001)
    cycles, phases = phase_diagnostics(h, plan, mass.sum())
    np.testing.assert_allclose(cycles[1]["trailing_residual_k_m2_s2"], 1.25e-21, rtol=1e-13, atol=0)
    np.testing.assert_allclose([r["early_residual_k_m2_s2"] for r in phases], 1.25e17, rtol=1e-13)
    np.testing.assert_allclose(
        [r["late_residual_k_m2_s2"] for r in phases], 1.25e-21, rtol=1e-13, atol=0
    )


@pytest.mark.parametrize("step", [1e-14, 0.05, 1e3])
def test_uniformity_is_independent_of_time_scale(step):
    times = np.arange(8) * step
    assert sampling(times).uniform_dt() == pytest.approx(step, abs=0.0)
    times[3] += 0.25 * step
    with pytest.raises(ValueError, match="uniform"):
        sampling(times).uniform_dt()
