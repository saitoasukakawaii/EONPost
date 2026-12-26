import numpy as np
import pytest
from scipy.sparse import diags

from eonpost.fem import inner, mass_matrix
from eonpost.pod import pod, temporal_gram
from eonpost.spectra import coefficient_spectra, spod
from eonpost.statistics import sampling


def two_tones(count=128):
    t = np.arange(count) * 0.01
    x = np.zeros((count, 4, 3))
    x[:, 0, 1] = np.sin(2 * np.pi * 12.5 * t)
    x[:, 3, 2] = 2 * np.cos(2 * np.pi * 6.25 * t)
    return x, diags([2.0, 1.0, 1.0, 3.0]).tocsr(), sampling(t, weighting="uniform")


def test_known_modes_truncation_and_reconstruction():
    x, m, p = two_tones()
    base = np.arange(12).reshape(1, 4, 3).astype(float)
    u = x + base
    result = pod(u, m, p, n_modes=1, budget_mb=0.003)
    np.testing.assert_allclose(result.eigenvalues, [6, 1], rtol=1e-13)
    assert result.retained == pytest.approx(6 / 7)
    assert result.projection_error == pytest.approx(np.sqrt(1 / 7))
    assert result.modes[0, 3, 2] == pytest.approx(1 / np.sqrt(3))
    np.testing.assert_allclose(result.reconstruct(u, 7, 0), base[0], atol=1.0e-14)
    full = pod(u, m, p, n_modes=9)
    assert len(full.modes) == 2
    np.testing.assert_allclose(inner(full.modes, full.modes, m), np.eye(2), atol=1.0e-14)
    np.testing.assert_allclose(full.reconstruct(u, 7), u[7], atol=1.0e-14)
    assert full.projection_error < 1.0e-14


def test_nonuniform_consistent_metric_against_direct_svd(tetra):
    rng = np.random.default_rng(712)
    a = rng.normal(size=(17, 4, 3))
    p = sampling(rng.uniform(0.01, 0.05, 17).cumsum())
    m = mass_matrix(tetra)
    x = (a - np.average(a, axis=0, weights=p.weights)).reshape(17, -1)
    sqrt_m = np.linalg.cholesky(np.kron(m.toarray(), np.eye(3)))
    y = np.sqrt(p.weights[:, None]) * (x @ sqrt_m)
    sigma = np.linalg.svd(y, compute_uv=False)
    z = pod(a, m, p, n_modes=5, budget_mb=0.001)
    np.testing.assert_allclose(z.eigenvalues, sigma**2, rtol=1.0e-11)
    np.testing.assert_allclose(
        z.coefficients.T @ (p.weights[:, None] * z.coefficients),
        np.diag(sigma[:5] ** 2),
        atol=1.0e-15,
    )
    np.testing.assert_allclose(
        z.projection_error, np.linalg.norm(sigma[5:]) / np.linalg.norm(sigma)
    )
    np.testing.assert_allclose(
        temporal_gram(a, m, p, budget_mb=0.001),
        x @ np.kron(m.toarray(), np.eye(3)) @ x.T,
        atol=2.0e-15,
    )


def test_zero_variance_and_exact_phase_reconstruction(tetra):
    p = sampling(np.arange(13), period=4.0)
    x = np.tile(np.arange(4.0)[:, None, None], (4, 4, 3))[:13]
    m = mass_matrix(tetra)
    z = pod(x, m, p, center="phase")
    assert z.report()["rank"] == 0
    assert z.report()["retained_fraction"] is None
    np.testing.assert_allclose(z.reconstruct(x, 6), x[6])
    x[4:8, 1, 2] += 2.0
    z = pod(x, m, p, center="phase")
    assert len(z.modes) == 1
    for j in range(p.count):
        np.testing.assert_allclose(z.reconstruct(x, j), x[j], atol=1e-14)


def test_welch_and_spod_scaling():
    a, m, p = two_tones()
    g = temporal_gram(a, m, p)
    z = spod(a, m, p, g, length=32, budget_mb=0.01)
    assert z.frequency[z.selected] == pytest.approx(6.25)
    assert z.integrated == pytest.approx(7.0)
    assert z.parseval_error < 1.0e-13
    assert z.orthogonality_error < 1.0e-13
    assert z.modes.shape == (1, 4, 3)
    f, psd = coefficient_spectra(pod(a, m, p, gram=g).coefficients, p, 32)
    np.testing.assert_allclose(f, z.frequency)
    np.testing.assert_allclose(psd.sum(axis=1), z.eigenvalues.sum(axis=1), atol=2.0e-14)
    empty = spod(a, m, p, g, length=32, frequency=37.5)
    assert not len(empty.modes)


@pytest.mark.parametrize("length", [15, 16, 33])
def test_spod_against_complex_svd(length, tetra):
    rng = np.random.default_rng(775)
    x = rng.normal(size=(92, 4, 3))
    plan = sampling(np.arange(len(x)) * 0.03)
    m = mass_matrix(tetra)
    g = temporal_gram(x, m, plan)
    result = spod(x, m, plan, g, length=length, frequency=6.25, n_modes=3, budget_mb=0.003)
    u = x - np.average(x, axis=0, weights=plan.weights)
    w = np.hanning(length + 1)[:-1]
    hop = length - length // 2
    blocks = np.array([u[j : j + length] for j in range(0, len(u) - length + 1, hop)])
    spectra = np.fft.rfft(blocks * w[None, :, None, None], axis=1)
    chol = np.linalg.cholesky(np.kron(m.toarray(), np.eye(3)))
    for j in range(len(result.frequency)):
        factor = 0.03 / ((w @ w) * len(blocks)) * (1 if j == 0 or j * 2 == length else 2)
        fourier = (spectra[:, j].reshape(len(blocks), -1) @ chol) * np.sqrt(factor)
        left, sigma, _ = np.linalg.svd(fourier.T, full_matrices=False)
        np.testing.assert_allclose(result.eigenvalues[j, : len(sigma)], sigma**2, atol=2.0e-15)
        if j == result.selected:
            recovered = result.modes.reshape(3, -1) @ chol
            np.testing.assert_allclose(abs(recovered.conj() @ left[:, :3]), np.eye(3), atol=5.0e-13)
    assert result.parseval_error < 1.0e-13


def test_bad_spectral_clock_and_empty_signal(tetra):
    t = np.arange(16) * 0.01
    x = np.zeros((16, 4, 3))
    m = mass_matrix(tetra)
    g = np.zeros((16, 16))
    z = spod(x, m, sampling(t), g, length=8)
    assert not len(z.modes) and z.integrated == 0.0
    t[-1] += 0.002
    with pytest.raises(ValueError, match="uniform"):
        spod(x, m, sampling(t), g, length=8)
