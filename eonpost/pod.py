"""Method of snapshots with independent temporal and spatial weights."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from .fem import inner
from .model import finite, require
from .statistics import Sampling, _shape, center_block, centered


def _metric(mass, n):
    m = sparse.csr_matrix(mass, dtype=float)
    require(
        m.shape == (n, n) and np.all(np.isfinite(m.data)) and np.all(m.diagonal() > 0),
        "invalid spatial mass matrix",
    )
    diff = m - m.T
    require(
        not diff.nnz or abs(diff.data).max() <= abs(m.data).max() * 1e-12,
        "mass matrix must be symmetric",
    )
    return m


def _rows(n, count, budget_mb):
    # One row of snapshots has 3*T doubles. Allow for sparse neighbors and
    # temporary copies during centering. This targets working tiles only.
    require(np.isfinite(budget_mb) and budget_mb > 0, "positive working memory required")
    width = max(1, min(n, int(budget_mb * 2**20 / (8 * count * 3 * 8))))
    for start in range(0, n, width):
        yield slice(start, min(n, start + width))


def metric_tiles(m, count, budget_mb):
    """Return row-local matrices and their halo column indices."""
    for ids in _rows(m.shape[0], count, budget_mb):
        block = m[ids]
        cols, loc = np.unique(block.indices, return_inverse=True)
        small = sparse.csr_matrix(
            (block.data, loc.ravel(), block.indptr), shape=(block.shape[0], len(cols))
        )
        rows = np.searchsorted(cols, np.arange(ids.start, ids.stop))
        yield rows, cols, small


def temporal_gram(data, mass, plan: Sampling, *, center="time", budget_mb=256):
    """G_ij = ∫ u'_i · u'_j dV. No square matrix in spatial degrees of freedom."""
    _shape(data, plan)
    n = data.shape[1]
    m = _metric(mass, n)
    gram = np.zeros((plan.count, plan.count))
    for rows, cols, small in metric_tiles(m, plan.count, budget_mb):
        values = centered(data, plan, center, cols)
        for c in range(3):
            v = np.ascontiguousarray(values[:, :, c])
            gram += v[:, rows] @ (small @ v.T)
    return finite("temporal Gram matrix", 0.5 * (gram + gram.T))


def spatial_modes(data, plan, center, transform, *, budget_mb=256):
    modes = np.empty((len(transform), data.shape[1], 3), dtype=transform.dtype)
    for ids in _rows(data.shape[1], plan.count, budget_mb):
        block = centered(data, plan, center, ids)
        modes[:, ids, :] = (transform @ block.reshape(plan.count, -1)).reshape(
            len(transform), ids.stop - ids.start, 3
        )
    return finite("spatial modes", modes)


def _spectral_decomposition(gram):
    values, vectors = np.linalg.eigh(gram)
    finite("eigenvalues", values)
    tol = max(0.0, float(values[-1])) * (8 * len(gram) * np.finfo(float).eps)
    require(
        values[0] >= -max(tol, np.finfo(float).tiny),
        "negative covariance eigenvalue, check weights or mass matrix",
    )
    rank = int((values > tol).sum())
    return values[::-1][:rank], vectors[:, ::-1][:, :rank], float(tol)


@dataclass
class POD:
    plan: Sampling
    center: str
    modes: np.ndarray
    coefficients: np.ndarray
    eigenvalues: np.ndarray
    total: float
    cutoff: float
    orthogonality_error: float
    projection_error: float

    @property
    def fractions(self):
        # At rank one the eigensolver may overshoot trace by a few ulps.
        return (
            np.minimum(self.eigenvalues / self.total, 1.0)
            if self.total > 0
            else self.eigenvalues.copy()
        )

    @property
    def retained(self):
        return min(1.0, float(self.fractions[: len(self.modes)].sum()))

    def reconstruct(self, data, index, count=None):
        """Add the appropriate mean back to a truncated velocity reconstruction."""
        _shape(data, self.plan)
        require(0 <= index < self.plan.count, "reconstruction frame out of range")
        k = len(self.modes) if count is None else count
        require(isinstance(k, int) and 0 <= k <= len(self.modes), "invalid reconstruction rank")
        field = np.einsum("k,kni->ni", self.coefficients[index, :k], self.modes[:k])
        for ids in _rows(data.shape[1], self.plan.count, 128):
            x = data[: self.plan.count, ids]
            if self.center == "phase":
                y = x[index % self.plan.phases :: self.plan.phases]
                field[ids] += y[0] + (y - y[:1]).mean(axis=0)
            else:
                field[ids] += center_block(x, self.plan, "time")[0]
        return field

    def report(self):
        return dict(
            center=self.center,
            rank=len(self.eigenvalues),
            retained_modes=len(self.modes),
            total_variance_m5_s2=self.total,
            rank_cutoff_m5_s2=self.cutoff,
            retained_fraction=self.retained if self.total else None,
            first_fraction=float(self.fractions[0]) if len(self.fractions) else None,
            modes_for_90pct=self._needed(0.9),
            modes_for_99pct=self._needed(0.99),
            gram_max_error=self.orthogonality_error,
            relative_reconstruction_error=self.projection_error if self.total else None,
        )

    def _needed(self, fraction):
        if not self.total:
            return 0
        k = int(np.searchsorted(self.fractions.cumsum(), fraction) + 1)
        return k if k <= len(self.eigenvalues) else None


def pod(data, mass, plan: Sampling, *, n_modes=6, center="time", gram=None, budget_mb=256):
    """Velocity POD. Eigenvalues are integrated variance, twice the specific energy.

    Coefficients are for the unweighted physical snapshots. A rank-zero data
    set has no modes and reconstructs to its mean without a fictitious spectrum.
    """
    _shape(data, plan)
    require(isinstance(n_modes, int) and n_modes >= 1, "n_modes must be positive")
    m = _metric(mass, data.shape[1])
    if gram is None:
        gram = temporal_gram(data, m, plan, center=center, budget_mb=budget_mb)
    require(gram.shape == (plan.count, plan.count), "incorrect temporal Gram size")
    root = np.sqrt(plan.weights)
    corr = root[:, None] * gram * root[None, :]
    total = float(np.trace(corr))
    values, vectors, cutoff = _spectral_decomposition(corr)
    k = min(n_modes, len(values))
    transform = vectors[:, :k].T * root[None, :] / np.sqrt(values[:k, None])
    modes = spatial_modes(data, plan, center, transform, budget_mb=budget_mb)
    coeff = np.zeros((plan.count, k))
    ortho = error = 0.0
    if k:
        # Re-orthogonalize the selected subspace, then solve the small projected
        # covariance problem. This avoids normalizing tiny modes by noisy roots.
        overlap = inner(modes, modes, m)
        basis = np.linalg.solve(np.linalg.cholesky(overlap), modes.reshape(k, -1)).reshape(
            modes.shape
        )
        for ids in _rows(data.shape[1], plan.count, budget_mb):
            x = centered(data, plan, center, ids)
            block = m[ids]
            for c in range(3):
                coeff += x[:, :, c] @ (block @ basis[:, :, c].T)
        evals, rotation = np.linalg.eigh(coeff.T @ (plan.weights[:, None] * coeff))
        rotation = rotation[:, ::-1]
        modes = (rotation.T @ basis.reshape(k, -1)).reshape(basis.shape)
        coeff = coeff @ rotation
        require(
            np.allclose(evals[::-1], values[:k], rtol=1e-7, atol=8 * cutoff),
            "modal coefficient energy differs from snapshot eigenvalues",
        )
        peak = np.abs(modes.reshape(k, -1)).argmax(axis=1)
        signs = np.sign(modes.reshape(k, -1)[np.arange(k), peak])
        modes *= signs[:, None, None]
        coeff *= signs[None, :]
        ortho = float(abs(inner(modes, modes, m) - np.eye(k)).max())
        require(ortho <= 1e-8, "POD modes failed the spatial orthogonality check")
        # Evaluate the norm of the actual residual fields in physical space.
        # Subtracting two traces loses all precision near full reconstruction.
        loss = 0.0
        for rows, cols, small in metric_tiles(m, plan.count, budget_mb):
            residual = centered(data, plan, center, cols) - np.einsum(
                "tk,kni->tni", coeff, modes[:, cols]
            )
            for c in range(3):
                y = residual[:, :, c]
                loss += float(plan.weights @ np.einsum("tn,nt->t", y[:, rows], small @ y.T))
        error = float(np.sqrt(max(0.0, loss / total)))
        require(
            abs(error**2 + values[:k].sum() / total - 1) <= 1e-8,
            "POD truncation error differs from discarded energy",
        )
    return POD(plan, center, modes, coeff, values, total, cutoff, ortho, error)
