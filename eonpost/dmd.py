"""Mass-weighted exact DMD on sequential velocity pairs.

Tu et al. (2014), algorithm 2, with a reorthogonalized snapshot basis and
all-snapshot least-squares amplitudes. Only nonzero eigenvalues have an
exact lifted mode with a well-defined logarithm. No periodic closure pair is
fabricated. The fit is a description of this record, not a forecast.
"""

from dataclasses import dataclass

import numpy as np

from .fem import inner
from .model import finite, require
from .pod import _metric, _rows, _spectral_decomposition, metric_tiles
from .statistics import Sampling, _shape, centered


@dataclass
class DMD:
    plan: Sampling
    center: str
    rank: int
    eigenvalues: np.ndarray
    modes: np.ndarray
    coefficients: np.ndarray
    eigen_residuals: np.ndarray
    amplitude_rank: int
    fit_error: float | None
    step_error: float | None
    delays: int

    @property
    def frequencies(self):
        return np.angle(self.eigenvalues) / (2 * np.pi * self.plan.uniform_dt())

    @property
    def growth(self):
        return np.log(np.abs(self.eigenvalues)) / self.plan.uniform_dt()

    @property
    def rms(self):
        return np.sqrt(np.mean(abs(self.coefficients) ** 2, axis=0))

    def rows(self):
        freq, growth, rms = self.frequencies, self.growth, self.rms
        for j, lam in enumerate(self.eigenvalues):
            yield dict(
                mode=j + 1,
                eigenvalue_real=float(lam.real),
                eigenvalue_imag=float(lam.imag),
                modulus=float(abs(lam)),
                frequency_Hz=float(freq[j]),
                growth_s_inv=float(growth[j]),
                coefficient_rms_m5_2_s=float(rms[j]),
                eigen_residual=float(self.eigen_residuals[j]),
            )

    def report(self):
        return dict(
            center=self.center,
            source_rank=self.rank,
            delays=self.delays,
            snapshot_pairs=self.plan.count - self.delays,
            retained_modes=len(self.modes),
            amplitude_rank=self.amplitude_rank,
            fit_relative_error=self.fit_error,
            one_step_relative_error=self.step_error,
            max_eigen_residual=float(self.eigen_residuals.max()) if len(self.modes) else None,
        )


def _series_phasors(eigenvalues, count):
    # Shift each exponential so its largest magnitude is one. A growing mode
    # is scaled at the final observation. This also avoids complex overflow.
    steps = np.arange(count)[:, None]
    rate = np.log(np.abs(eigenvalues))[None, :]
    exponent = (steps - np.where(rate > 0, count - 1, 0)) * rate
    return np.exp(exponent + 1j * steps * np.angle(eigenvalues))


def _pencil(plan, mass, field, rank, delays, budget_mb, gram):
    """Coordinates of consecutive Hankel columns in a weighted POD basis.

    The lifted metric is diag(M,...,M) / delays. Construct the small source
    Gram matrix as a sum of diagonal windows. Spatial work is tiled and
    accumulated one lag at a time, never stacking delays copies of a series.
    """
    count = plan.count - delays
    if gram is None:
        gram = np.zeros((plan.count, plan.count))
        for rows, cols, small in metric_tiles(mass, plan.count, budget_mb):
            x = field(cols)
            for c in range(3):
                v = x[:, :, c]
                gram += v[:, rows] @ (small @ v.T)
        gram = 0.5 * (gram + gram.T)
    require(gram.shape == (plan.count, plan.count), "incorrect DMD Gram size")
    g = np.zeros((count, count))
    for j in range(delays):
        g += gram[j : j + count, j : j + count]
    eig, vectors, _ = _spectral_decomposition(g / delays)
    r = min(rank, len(eig))
    coords = np.zeros((count + 1, r))
    if not r:
        return coords, np.empty((0, count))
    transform = vectors[:, :r].T / np.sqrt(eig[:r, None])
    overlap = np.zeros((r, r))
    for rows, cols, small in metric_tiles(mass, plan.count, budget_mb):
        x = field(cols)
        for j in range(delays):
            for c in range(3):
                f = x[j : j + count + 1, :, c]
                basis = transform @ f[:-1]
                mu = small @ basis.T
                overlap += basis[:, rows] @ mu
                coords += f[:, rows] @ mu
    lower = np.linalg.cholesky(overlap / delays)
    return np.linalg.solve(lower, coords.T / delays).T, np.linalg.solve(lower, transform)


def _apply(field, plan, n, transform, lag, budget_mb):
    out = np.empty((len(transform), n, 3))
    for ids in _rows(n, plan.count, budget_mb):
        x = field(ids)[lag : lag + transform.shape[1]]
        out[:, ids] = np.einsum("kt,tni->kni", transform, x, optimize=True)
    return out


def _coordinates(field, plan, basis, mass, budget_mb):
    """Columns contain coordinates <basis_j, field_t>_M."""
    result = np.zeros((plan.count, len(basis)), dtype=basis.dtype)
    for ids in _rows(mass.shape[0], plan.count, budget_mb):
        x = field(ids)
        for c in range(3):
            result += x[:, :, c] @ (mass[ids] @ basis[:, :, c].conj().T)
    return result


def _loss(field, plan, mass, budget_mb, basis, coefficients, offset):
    """Direct relative M-norm on the record, including components outside the fit."""
    loss = total = 0.0
    for rows, cols, small in metric_tiles(mass, plan.count, budget_mb / 2):
        raw = field(cols)[offset:]
        fit = np.einsum("tk,kni->tni", coefficients, basis[:, cols], optimize=True)
        residual = raw - fit

        def norm2(y, rows=rows, small=small):
            return sum(
                float(np.vdot(y[:, rows, c], (small @ y[:, :, c].T).T).real) for c in range(3)
            )

        loss += norm2(residual)
        total += norm2(raw)
    require(np.isfinite(loss) and np.isfinite(total), "non-finite DMD residual")
    return float(np.sqrt(max(loss, 0.0) / total)) if total > 0 else None


def dmd(data, mass, plan, *, rank, center="raw", delays=1, budget_mb=256, gram=None):
    """Truncated exact DMD using the same reference-volume metric as POD.

    Each adjacent pair receives equal weight. Centering is optional because
    mean subtraction changes the fitted homogeneous evolution operator.
    """
    _shape(data, plan)
    require(plan.count >= 3, "DMD needs at least three snapshots")
    require(isinstance(rank, int) and rank >= 1, "DMD rank must be positive")
    require(center in ("raw", "time", "phase"), "unknown DMD centering")
    require(
        isinstance(delays, int) and 1 <= delays <= plan.count - 2,
        "DMD needs a positive delay count and at least two remaining pairs",
    )
    dt = plan.uniform_dt()
    require(dt > 0 and np.isfinite(dt), "invalid DMD timestamps")
    m = _metric(mass, data.shape[1])

    def field(ids):
        if center == "raw":
            return finite("velocity", np.asarray(data[: plan.count, ids], dtype=float))
        return centered(data, plan, center, ids)

    coords, transform = _pencil(plan, m, field, rank, delays, budget_mb, gram)
    r = len(transform)
    empty = np.empty(0, complex)

    def no_modes(step_error):
        return DMD(
            plan,
            center,
            r,
            empty,
            np.empty((0, data.shape[1], 3), complex),
            np.empty((plan.count, 0), complex),
            np.empty(0),
            0,
            None,
            step_error,
            delays,
        )

    if r == 0:
        return no_modes(None)
    # With U mass-orthonormal, X_r = U C. B = Y C^+ is the map
    # from reduced coordinates to the full next field. Atilde = U* M B.
    right = np.linalg.pinv(coords[:-1].T, rcond=8 * plan.count * np.finfo(float).eps)
    reduced = coords[1:].T @ right
    # Validate the full-space action in every lag. For d>1, the one-step
    # score predicts the new observed velocity, excluding overlapping history.
    direct = np.zeros((r, r))
    metric = np.zeros((r, r))
    for lag in range(delays):
        u = _apply(field, plan, m.shape[0], transform, lag, budget_mb)
        current = _apply(field, plan, m.shape[0], right.T, lag + 1, budget_mb)
        if lag == 0:
            # First lag fixes the time origin for the physical spatial mode.
            lift = current
        direct += inner(u, current, m) / delays
        metric += inner(current, current, m) / delays
        del u
    step_error = _loss(field, plan, m, budget_mb, current, coords[:-1], delays)
    del current
    lam, w = np.linalg.eig(reduced)
    require(np.all(np.isfinite(lam)), "nonfinite DMD spectrum")
    tol = 32 * r * np.finfo(float).eps * max(np.linalg.norm(reduced), 1.0)
    keep = np.abs(lam) > tol
    lam = lam[keep].astype(complex)
    w = w[:, keep]
    if not len(lam):
        return no_modes(step_error)
    k = len(lam)
    modes = (w.T @ lift.reshape(r, -1)).reshape(k, data.shape[1], 3).astype(complex, copy=False)
    magnitudes = np.sqrt(inner(modes, modes, m).diagonal().real)
    require(np.all(np.isfinite(magnitudes)) and np.all(magnitudes > 0), "DMD mode has zero norm")
    flat = modes.reshape(k, -1)
    phases = np.angle(flat[np.arange(k), abs(flat).argmax(axis=1)])
    modes *= (np.exp(-1j * phases) / magnitudes)[:, None, None]

    # For eigenvectors B w of the lifted operator B U*, use the actual
    # full-space norm ||B(U*B w - lambda w)||, evaluated via B*B.
    def norm_b(x):
        return np.sqrt(np.maximum(np.sum(x.conj() * (metric @ x), axis=0).real, 0.0))

    err = norm_b(direct @ w - w * lam) / ((np.linalg.norm(reduced) + abs(lam)) * norm_b(w))
    finite("DMD eigen-residual", err)
    require(np.all(err < 1e-6), "ill-conditioned lifted DMD modes, try a smaller rank")
    del lift

    h = _series_phasors(lam, plan.count)
    # Global least squares for all complex amplitudes via the product of
    # temporal and spatial Gram matrices, including off-diagonal cross terms.
    spatial = inner(modes, modes, m)
    normal = spatial * (h.conj().T @ h)
    rhs = np.sum(h.conj() * _coordinates(field, plan, modes, m, budget_mb), axis=0)
    amplitudes, _, fit_rank, _ = np.linalg.lstsq(normal, rhs, rcond=32 * k * np.finfo(float).eps)
    coeff = h * amplitudes
    finite("DMD coefficients", coeff)
    fit_error = _loss(field, plan, m, budget_mb, modes, coeff, 0)
    # Sort by RMS fitted coefficient. Exact modes need not be orthogonal,
    # so these are deliberately not called modal energy fractions.
    amplitude = np.linalg.norm(coeff, axis=0)
    order = np.lexsort(
        (-np.angle(lam), -np.round(amplitude / max(amplitude.max(), np.finfo(float).tiny), 12))
    )
    return DMD(
        plan,
        center,
        r,
        lam[order],
        modes[order],
        coeff[:, order],
        err[order],
        int(fit_rank),
        fit_error,
        step_error,
        delays,
    )
