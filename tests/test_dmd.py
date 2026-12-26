import numpy as np
import pytest
from scipy import sparse

from eonpost.dmd import _series_phasors, dmd
from eonpost.fem import inner, mass_matrix
from eonpost.statistics import sampling


def oscillator(t):
    # Two nonorthogonal oscillating directions plus a steady background.
    decay = np.exp(-0.38 * t)
    signals = np.column_stack(
        (
            decay * np.cos(2 * np.pi * 2.8 * t),
            decay * np.sin(2 * np.pi * 2.8 * t),
            np.full_like(t, 3.0),
        )
    )
    vectors = np.random.default_rng(24).normal(size=(3, 4, 3))
    return np.einsum("ti,ink->tnk", signals, vectors)


def test_exact_damped_pair_with_steady_offset(tetra):
    t = np.arange(81) * 0.025
    data = oscillator(t)
    mass = mass_matrix(tetra)
    q = dmd(data, mass, sampling(t), rank=9, budget_mb=0.002)
    assert q.rank == q.amplitude_rank == len(q.modes) == 3
    order = np.argsort(q.frequencies)
    np.testing.assert_allclose(q.frequencies[order], [-2.8, 0.0, 2.8], atol=1e-11)
    np.testing.assert_allclose(q.growth[order], [-0.38, 0.0, -0.38], atol=2e-11)
    np.testing.assert_allclose(inner(q.modes, q.modes, mass).diagonal(), 1.0, atol=1e-13)
    fit = np.einsum("tk,kni->tni", q.coefficients, q.modes)
    np.testing.assert_allclose(fit, data, atol=3e-12)
    assert q.fit_error < 1e-12 and q.step_error < 1e-12 and q.eigen_residuals.max() < 1e-12
    assert len(list(q.rows())) == 3


def test_projection_matches_direct_whitened_svd_and_dense_fit(tetra):
    p = sampling(np.arange(19) * 0.1)
    a = np.random.default_rng(39).normal(size=(19, 4, 3))
    m = mass_matrix(tetra)
    q = dmd(a, m, p, rank=5, center="time")
    c = np.linalg.cholesky(np.kron(m.toarray(), np.eye(3))).T
    z = c @ (a.reshape(19, 12) - p.weights @ a.reshape(19, 12)).T
    x, y = z[:, :-1], z[:, 1:]
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    lift = y @ vh[:5].T / s[:5]
    values = np.linalg.eigvals(u[:, :5].T @ lift)
    np.testing.assert_allclose(np.sort_complex(q.eigenvalues), np.sort_complex(values), atol=1e-12)
    err = np.linalg.norm(lift @ u[:, :5].T @ x - y) / np.linalg.norm(y)
    assert q.step_error == pytest.approx(err)
    phi = c @ q.modes.reshape(5, -1).T
    # Explicit space-time design matrix instead of a product of Gram matrices.
    design = np.vstack([phi * q.eigenvalues**j for j in range(19)])
    target = z.T.ravel()
    b = np.linalg.lstsq(design, target, rcond=None)[0]
    np.testing.assert_allclose(q.coefficients[0], b, atol=1e-11)
    assert q.fit_error == pytest.approx(np.linalg.norm(design @ b - target) / np.linalg.norm(z))


def test_zero_variance_zero_eigenvalues_and_nyquist(tetra):
    m = mass_matrix(tetra)
    p = sampling(np.arange(8.0) * 0.1)
    data = np.ones((8, 4, 3))
    q = dmd(data, m, p, rank=3, center="time")
    assert q.rank == 0 and q.fit_error is None and not list(q.rows())
    raw = dmd(data, m, p, rank=3)
    assert raw.rank == 1 and raw.frequencies[0] == 0
    data[1::2] *= -1
    q = dmd(data, m, p, rank=1)
    assert abs(q.frequencies[0]) == pytest.approx(5.0) and q.fit_error < 1e-13
    data[1:] = 0
    q = dmd(data, m, p, rank=2)
    assert q.rank == 1 and not len(q.modes) and q.fit_error is None


def test_clock_and_exponential_scaling():
    h = _series_phasors(np.array([10.0 + 0j, 0.1 + 0j]), 1000)
    assert np.isfinite(h).all() and h[0, 1] == 1 and h[-1, 0] == 1
    with pytest.raises(ValueError, match="uniform"):
        dmd(np.ones((3, 1, 3)), sparse.eye(1), sampling([0.0, 0.1, 0.3]), rank=1)


def test_delayed_scalar_observation_recovers_multiple_frequencies(tetra):
    # The same single spatial direction carries the mean and two tones.
    t = np.arange(91.0) / 20.0
    p = sampling(t)
    a = 2.0 + 0.5 * np.cos(2 * np.pi * t * 1.25) - 0.29 * np.sin(2 * np.pi * t * 3.2)
    data = a[:, None, None] * np.arange(12.0).reshape(4, 3)
    m = mass_matrix(tetra)
    plain = dmd(data, m, p, rank=8)
    q = dmd(data, m, p, rank=8, delays=9, budget_mb=0.006)
    assert plain.rank == 1 and q.rank == 5 and q.delays == 9
    assert q.report()["snapshot_pairs"] == len(t) - 9
    np.testing.assert_allclose(np.sort(q.frequencies), [-3.2, -1.25, 0.0, 1.25, 3.2], atol=1e-10)
    np.testing.assert_allclose(q.growth, 0.0, atol=1e-11)
    assert q.fit_error < 2e-12 and q.step_error < 1e-12
    with pytest.raises(ValueError, match="delay"):
        dmd(data, m, p, rank=2, delays=len(t) - 1)


def test_block_hankel_against_explicit_lifted_svd(tetra):
    p = sampling(np.arange(17.0) * 0.02)
    m = mass_matrix(tetra)
    a = np.random.default_rng(13).normal(size=(17, 4, 3))
    q = dmd(a, m, p, rank=7, delays=4)
    v = np.linalg.cholesky(np.kron(m.toarray(), np.eye(3))).T @ a.reshape(17, 12).T
    h = np.vstack([v[:, i : i + 14] for i in range(4)])
    x, y = h[:, :-1], h[:, 1:]
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    b = y @ vh[:7].T / s[:7]
    lam = np.linalg.eigvals(u[:, :7].T @ b)
    np.testing.assert_allclose(np.sort_complex(q.eigenvalues), np.sort_complex(lam), atol=1.0e-12)
    # Score only the last (new) block, avoiding trivially repeated history.
    prediction = b[-12:] @ u[:, :7].T @ x
    assert q.step_error == pytest.approx(
        np.linalg.norm(prediction - y[-12:]) / np.linalg.norm(y[-12:])
    )
