"""One-sided Welch spectra and spectral POD for uniformly sampled velocity."""

from dataclasses import dataclass

import numpy as np

from .fem import inner
from .model import finite, require
from .pod import _metric, _rows, _spectral_decomposition, metric_tiles
from .statistics import Sampling, _shape, centered


@dataclass
class SPOD:
    frequency: np.ndarray
    eigenvalues: np.ndarray
    selected: int
    modes: np.ndarray
    blocks: int
    length: int
    integrated: float
    parseval_error: float
    orthogonality_error: float

    def report(self):
        return dict(
            blocks=self.blocks,
            window="periodic Hann",
            segment_length=self.length,
            overlap_samples=self.length // 2,
            frequency_resolution_Hz=float(self.frequency[1]),
            selected_frequency_Hz=float(self.frequency[self.selected]),
            total_windowed_variance_m5_s2=self.integrated,
            retained_modes=len(self.modes),
            gram_max_error=self.orthogonality_error,
            parseval_relative_error=self.parseval_error,
        )


def coefficient_spectra(coefficients, plan, length):
    from scipy.signal import welch

    dt = plan.uniform_dt()
    require(4 <= length <= plan.count, "Welch window outside sample range")
    return welch(
        coefficients,
        fs=1 / dt,
        window=np.hanning(length + 1)[:-1],
        nperseg=length,
        noverlap=length // 2,
        detrend=False,
        axis=0,
        scaling="density",
    )


def spod(
    data,
    mass,
    plan: Sampling,
    gram=None,
    *,
    series_energy=None,
    center="time",
    length=32,
    frequency=None,
    n_modes=2,
    budget_mb=256,
):
    """Tiled, one-sided Welch SPOD on the original spatial degrees of freedom."""
    _shape(data, plan)
    mass = _metric(mass, data.shape[1])
    dt = plan.uniform_dt()
    require(
        isinstance(length, int) and 4 <= length <= plan.count and n_modes >= 1,
        "invalid SPOD segment length or mode count",
    )
    hop = length - length // 2
    starts = np.arange(0, plan.count - length + 1, hop)
    nb = len(starts)
    require(nb >= 2, "SPOD needs at least two overlapping blocks")
    f = np.fft.rfftfreq(length, dt)
    if frequency is not None:
        require(
            np.isfinite(frequency) and 0 <= frequency <= 0.5 / dt, "frequency outside Nyquist range"
        )
    w = np.hanning(length + 1)[:-1]
    segments = starts[:, None] + np.arange(length)
    window_energy = float(w @ w)
    power = np.zeros((len(f), nb))

    scale = np.full(len(f), 2 * dt / (window_energy * nb))
    scale[0] *= 0.5
    if length % 2 == 0:
        scale[-1] *= 0.5
    # Compute Fourier realizations directly. Forming Z* G Z^T from a temporal
    # Gram matrix loses weak frequencies through catastrophic cancellation.
    # Only the F×B×B collection of block covariances stays resident.
    cross = np.zeros((len(f), nb, nb), complex)

    def fourier(cols):
        x = centered(data, plan, center, cols)
        return np.fft.rfft(x[segments] * w[None, :, None, None], axis=1)

    for rows, cols, small in metric_tiles(mass, plan.count, budget_mb / 4):
        z = fourier(cols)
        transformed = small @ z.transpose(2, 1, 0, 3).reshape(len(cols), -1)
        y = transformed.reshape(len(rows), len(f), nb, 3).transpose(1, 2, 0, 3)
        a = z[:, :, rows, :].transpose(1, 0, 2, 3).reshape(len(f), nb, -1)
        cross += a.conj() @ y.reshape(len(f), nb, -1).transpose(0, 2, 1)
    cross *= scale[:, None, None]
    if gram is not None:
        require(
            gram.shape == (plan.count, plan.count) and series_energy is None,
            "invalid SPOD energy inputs",
        )
        series_energy = np.diag(gram)
    elif series_energy is None:
        from .energy import energy_history

        series_energy = energy_history(data, mass, plan, budget_mb=budget_mb)[
            "residual" if center == "phase" else "total"
        ]
    require(
        series_energy.shape == (plan.count,)
        and np.all(np.isfinite(series_energy))
        and np.all(series_energy >= 0),
        "invalid SPOD time-domain energy",
    )
    target = float((series_energy[segments] @ w**2).mean() / window_energy)
    floor = (32 * length * np.finfo(float).eps) ** 2 * target / f[1]
    cross = 0.5 * (cross + cross.conj().transpose(0, 2, 1))
    for j, c in enumerate(cross):
        lam, _, _ = _spectral_decomposition(c)
        power[j, : len(lam)] = np.where(lam > floor, lam, 0.0)
    selected = (
        int(np.argmin(abs(f - frequency)))
        if frequency is not None
        else int(1 + power[1:, 0].argmax())
    )
    lam, vectors, _ = _spectral_decomposition(cross[selected])
    k = min(n_modes, int(np.count_nonzero(power[selected])))
    modes = np.empty((k, data.shape[1], 3), dtype=complex)
    transform = vectors[:, :k].T * np.sqrt(scale[selected] / lam[:k, None])
    for ids in _rows(data.shape[1], plan.count, budget_mb / 4):
        z = fourier(ids)[:, selected]
        modes[:, ids] = np.einsum("kb,bni->kni", transform, z)
    ortho = 0.0
    if k:
        # A weak eigenvector recovered from nearly parallel realizations can
        # lose orthogonality. Whiten just the retained subspace in the actual
        # spatial metric, then diagonalize its small Hermitian covariance.
        overlap = inner(modes, modes, mass)
        chol = np.linalg.cholesky(overlap)
        basis = np.linalg.solve(chol.conj(), modes.reshape(k, -1))
        projected = chol.conj().T @ (lam[:k, None] * chol)
        refined, rotation = np.linalg.eigh(projected)
        require(
            np.allclose(refined[::-1], lam[:k], rtol=1e-8, atol=1e-11 * lam[0]),
            "SPOD projected energies do not match block spectrum",
        )
        modes = (rotation[:, ::-1].T @ basis).reshape(modes.shape)
        flat = modes.reshape(k, -1)
        phases = np.angle(flat[np.arange(k), abs(flat).argmax(axis=1)])
        modes *= np.exp(-1j * phases)[:, None, None]
        ortho = float(abs(inner(modes, modes, mass) - np.eye(k)).max())
        require(ortho <= 1e-10, "SPOD modes failed spatial orthogonality check")
    integrated = float(f[1] * power.sum())
    error = abs(integrated - target) / max(abs(target), np.finfo(float).tiny)
    require(error <= 1e-8, "SPOD Parseval check failed")
    return SPOD(
        f, finite("SPOD energy", power), selected, modes, nb, length, integrated, error, ortho
    )
