"""Physical-time and cycle-conditioned statistics for resolved velocities."""

from dataclasses import dataclass

import numpy as np

from .model import finite, require


@dataclass(frozen=True)
class Sampling:
    times: np.ndarray
    weights: np.ndarray
    scheme: str
    period: float | None = None
    phases: int = 0
    cycles: int = 0
    duplicate_end: bool = False

    @property
    def count(self):
        return len(self.times)

    @property
    def offsets(self):
        return self.times[: self.phases] - self.times[0]

    def uniform_dt(self):
        dt = np.diff(self.times)
        require(
            np.allclose(dt, dt.mean(), rtol=1e-8, atol=1e-13),
            "spectra require uniformly spaced snapshots, no implicit resampling",
        )
        return float(dt.mean())


def sampling(times, *, period=None, weighting="trapezoid"):
    """A periodic window must contain at least two matching complete phase grids.

    Anchor phase zero at the first selected observation. Exclude a repeated
    terminal phase only when the index spans an integral number of periods.
    Raw endpoint observations remain available for interval diagnostics.
    """
    t = finite("time", np.asarray(times, dtype=float))
    require(
        t.ndim == 1 and len(t) >= 2 and np.all(np.diff(t) > 0),
        "need at least two strictly increasing times",
    )
    require(weighting in ("uniform", "trapezoid"), "unknown time weighting")
    if period is None:
        dt = np.diff(t)
        w = np.ones(len(t)) if weighting == "uniform" else np.r_[dt, 0] + np.r_[0, dt]
        return Sampling(t, w / w.sum(), weighting)
    require(np.isfinite(period) and period > 0, "expected a positive period")
    tol = max(64 * np.finfo(float).eps * np.max(np.abs(t)), period * 1e-9)
    require(np.min(np.diff(t)) > 2 * tol, "phase grid cannot be distinguished at this tolerance")
    count = int(np.searchsorted(t - t[0], period - tol))
    require(count >= 2 and count < len(t), "period must span at least two phases and repeat")
    duplicate = bool(len(t) % count == 1 and abs(t[-1] - t[0] - (len(t) // count) * period) <= tol)
    if duplicate:
        t = t[:-1]
    cycles = len(t) // count
    require(
        cycles >= 2 and cycles * count == len(t),
        "phase averaging requires at least two complete cycles",
    )
    delta = t.reshape(cycles, count) - t[:count]
    require(
        np.all(np.abs(delta - np.arange(cycles)[:, None] * period) <= tol),
        "unmatched phase samples, check period, dropped steps or adaptive stepping",
    )
    dt = np.diff(np.r_[t[:count] - t[0], period])
    require(np.all(dt > tol), "invalid phase spacing")
    w = np.ones(count) if weighting == "uniform" else dt + np.roll(dt, 1)
    return Sampling(
        t,
        np.tile(w / w.sum() / cycles, cycles),
        "periodic_" + weighting,
        float(period),
        count,
        cycles,
        duplicate,
    )


def _shape(data, plan):
    require(
        data.ndim == 3
        and data.shape[0] in {plan.count, plan.count + int(plan.duplicate_end)}
        and data.shape[1] > 0
        and data.shape[2] == 3,
        "velocity must have shape (time, node, 3)",
    )


def center_block(u, plan, center):
    """Return baseline and fluctuations. Shift first to preserve small signals."""
    if center == "phase":
        require(plan.phases > 0, "phase centering requires a period")
        x = u.reshape(plan.cycles, plan.phases, -1, 3)
        dx = x - x[:1]
        delta = dx.mean(axis=0)
        return x[0] + delta, (dx - delta).reshape(u.shape)
    require(center == "time", "center must be time or phase")
    dx = u - u[:1]
    delta = np.einsum("t,tni->ni", plan.weights, dx)
    return u[0] + delta, dx - delta


def centered(data, plan, center, ids):
    u = np.asarray(data[: plan.count, ids, :], dtype=float)
    return center_block(finite("velocity", u), plan, center)[1]


def moments(mean, covariance, *, density=None, reference_speed=None, speed_floor=1e-12, prefix=""):
    """Population covariance R_ij, k, RMS, TI and anisotropy.

    TI is a ratio, not percent. Undefined TI and anisotropy have a separate
    validity mask. The stress added to the mean Cauchy stress is -rho R.
    """
    require(
        all(x is None or (np.isfinite(x) and x > 0) for x in (density, reference_speed)),
        "density and reference speed must be positive",
    )
    require(np.isfinite(speed_floor) and speed_floor >= 0, "invalid speed floor")
    diag = np.diagonal(covariance, axis1=-2, axis2=-1)
    rms = np.sqrt(np.maximum(diag, 0))
    k = 0.5 * diag.sum(axis=-1)
    divisor = (
        np.linalg.norm(mean, axis=-1)
        if reference_speed is None
        else np.full_like(k, reference_speed)
    )
    valid = divisor > speed_floor
    ti = np.divide(np.sqrt(2 * k / 3), divisor, where=valid, out=np.zeros_like(k))
    b = np.divide(
        covariance,
        (2 * k)[..., None, None],
        out=np.zeros_like(covariance),
        where=(k > 0)[..., None, None],
    )
    b -= np.eye(3) / 3 * (k > 0)[..., None, None]
    # Ordered eigenvalues yield the one-, two- and three-component fractions.
    l3, l2, l1 = np.moveaxis(np.linalg.eigvalsh(b), -1, 0)
    bary = np.stack((l1 - l2, 2 * (l2 - l3), 3 * l3 + 1), axis=-1)
    bary[k <= 0] = 0.0
    values = dict(
        covariance_m2_s2=covariance,
        rms_m_s=rms,
        k_m2_s2=k,
        intensity=ti,
        intensity_valid=valid.astype(np.uint8),
        anisotropy=b,
        anisotropy_valid=(k > 0).astype(np.uint8),
        barycentric=bary,
    )
    if density is not None:
        values.update(stress_Pa=-density * covariance, energy_density_J_m3=density * k)
    return {prefix + name: finite(name, a) for name, a in values.items()}


def statistics(
    data, plan: Sampling, *, density=None, reference_speed=None, speed_floor=1e-12, chunk=4096
):
    """Decompose total covariance into phase-locked and residual parts.

    With no phase information the quantities are time fluctuations. They
    include deterministic motion and do not in general represent turbulence.
    """
    _shape(data, plan)
    require(isinstance(chunk, int) and chunk > 0, "chunk size must be positive")
    n = data.shape[1]
    mean = np.empty((n, 3))
    total = np.empty((n, 3, 3))
    if plan.phases:
        residual = np.empty_like(total)
        coherent = np.empty_like(total)

    def cov(x, w):
        products = np.einsum("tni,tnj->nij", x * w[:, None, None], x)
        return 0.5 * (products + products.transpose(0, 2, 1))

    for i in range(0, n, chunk):
        ids = slice(i, i + chunk)
        u = finite("velocity", np.asarray(data[: plan.count, ids], dtype=float))
        mean[ids], fluct = center_block(u, plan, "time")
        total[ids] = cov(fluct, plan.weights)
        if plan.phases:
            # Take differences *within* phase before subtracting the time
            # mean. The pulsatile excursion can dwarf beat-to-beat variations.
            _, noise = center_block(u, plan, "phase")
            locked = fluct.reshape(plan.cycles, plan.phases, -1, 3).mean(axis=0)
            residual[ids] = cov(noise, plan.weights)
            coherent[ids] = cov(locked, plan.weights[: plan.phases] * plan.cycles)
    output = {"mean_velocity_m_s": mean, "mean_speed_m_s": np.linalg.norm(mean, axis=1)}
    options = dict(density=density, reference_speed=reference_speed, speed_floor=speed_floor)
    output.update(moments(mean, total, **options, prefix="total_"))
    if plan.phases:
        output.update(moments(mean, residual, **options, prefix="residual_"))
        output["coherent_covariance_m2_s2"] = coherent
        output["coherent_k_m2_s2"] = 0.5 * np.trace(coherent, axis1=-2, axis2=-1)
        error = abs(total - residual - coherent).max()
        require(error <= 1e-10 * abs(total).max() + 1e-28, "phase covariance identity failed")
    return output


def pressure_statistics(data, plan, *, chunk=4096):
    """Weighted nodal pressure moments. Never convert missing pressures to zero."""
    require(
        data.ndim == 2
        and data.shape[0] in (plan.count, plan.count + int(plan.duplicate_end))
        and data.shape[1] > 0
        and isinstance(chunk, int)
        and chunk > 0,
        "expected (time, node) pressures",
    )
    n = data.shape[1]
    fields = {"mean_pressure_Pa": np.empty(n), "total_pressure_rms_Pa": np.empty(n)}
    if plan.phases:
        fields.update(residual_pressure_rms_Pa=np.empty(n), coherent_pressure_rms_Pa=np.empty(n))
    for start in range(0, n, chunk):
        ids = slice(start, start + chunk)
        p = finite("pressure", np.asarray(data[: plan.count, ids], dtype=float))
        dx = p - p[:1]
        delta = plan.weights @ dx
        fields["mean_pressure_Pa"][ids] = p[0] + delta
        total = dx - delta
        variance = plan.weights @ (total**2)
        fields["total_pressure_rms_Pa"][ids] = np.sqrt(variance)
        if plan.phases:
            q = p.reshape(plan.cycles, plan.phases, -1)
            shifts = q - q[:1]
            residual = (shifts - shifts.mean(axis=0)).reshape(p.shape)
            coherent = total.reshape(q.shape).mean(axis=0)
            r = plan.weights @ (residual**2)
            c = (plan.weights[: plan.phases] * plan.cycles) @ (coherent**2)
            require(
                np.allclose(variance, r + c, rtol=1e-10, atol=1e-28),
                "phase pressure identity failed",
            )
            fields["residual_pressure_rms_Pa"][ids] = np.sqrt(r)
            fields["coherent_pressure_rms_Pa"][ids] = np.sqrt(c)
    return {key: finite(key, v) for key, v in fields.items()}


def phase_statistics(data, plan, *, pressure=None, **options):
    """One ensemble at a time, without a phase × node × tensor allocation."""
    _shape(data, plan)
    require(plan.phases, "phase statistics require repeated cycles")
    for j, offset in enumerate(plan.offsets):
        samples = data[j : plan.count : plan.phases]
        ensemble = sampling(plan.times[j :: plan.phases], weighting="uniform")
        fields = statistics(samples, ensemble, **options)
        if pressure is not None:
            fields.update(
                pressure_statistics(
                    pressure[j : plan.count : plan.phases],
                    ensemble,
                    chunk=options.get("chunk", 4096),
                )
            )
        yield float(offset), {k.replace("total_", "residual_"): v for k, v in fields.items()}
