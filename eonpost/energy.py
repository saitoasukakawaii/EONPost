"""Independent energy checks and shear production on the common reference domain."""

import numpy as np

from .fem import _jacobian, rule
from .model import finite, require
from .pod import metric_tiles
from .statistics import center_block


def energy_history(data, mass, plan, *, budget_mb=256):
    """Per-frame ∫|u'|² for time and phase decompositions, without T×T matrices."""
    keys = ["total"] + (
        ["residual", "coherent", "cycle_difference", "innovation"] if plan.phases else []
    )
    result = {key: np.zeros(plan.count) for key in keys}
    for rows, cols, small in metric_tiles(mass, plan.count, budget_mb / 2):
        x = data[: plan.count, cols, :]
        _, total = center_block(x, plan, "time")
        fields = {"total": total}
        if plan.phases:
            _, residual = center_block(x, plan, "phase")
            diff = np.zeros_like(x)
            diff[plan.phases :] = x[plan.phases :] - x[: -plan.phases]
            # d_n = u_n - mean(u_1 ... u_{n-1}) at each phase. Form d_n
            # after subtracting the first cycle to avoid cancellation.
            pulses = x.reshape(plan.cycles, plan.phases, -1, 3)
            dx = pulses - pulses[:1]
            d = dx.copy()
            d[1:] -= dx[:-1].cumsum(axis=0) / np.arange(1, plan.cycles)[:, None, None, None]
            fields.update(
                residual=residual,
                coherent=total - residual,
                cycle_difference=diff,
                innovation=d.reshape(x.shape),
            )
            del dx
        for name, field in fields.items():
            for c in range(3):
                result[name] += np.einsum("tn,nt->t", field[:, rows, c], small @ field[:, :, c].T)
    for name, v in result.items():
        require(np.all(finite(name, v) >= 0), "negative integrated squared velocity")
    if plan.phases:
        e = {k: plan.weights @ v for k, v in result.items()}
        require(
            abs(e["total"] - e["residual"] - e["coherent"]) <= 1e-10 * e["total"] + 1e-40,
            "integrated triple decomposition failed",
        )
    return result


def energy_report(result, plan, volume):
    means = {
        k: float(0.5 * (plan.weights @ v) / volume)
        for k, v in result.items()
        if k not in {"cycle_difference", "innovation"}
    }
    report = {k + "_k_m2_s2": v for k, v in means.items()}
    if plan.phases:
        report["residual_fraction"] = means["residual"] / means["total"] if means["total"] else None
        block = result["cycle_difference"].reshape(plan.cycles, plan.phases)[1:]
        rms = np.sqrt((block @ (plan.weights[: plan.phases] * plan.cycles)) / volume)
        report["successive_cycle_rms_m_s"] = rms.tolist()
    return report


def phase_diagnostics(history, plan, volume):
    """Spatially integrated conditional energies and accumulating cycle statistics.

    Welford's identity M2_n = M2_{n-1} + ((n-1)/n) ||d_n||² holds in
    the finite-element inner product, before phase integration. No stationary
    sampling, convergence threshold or independence assumption is made.
    """
    require(plan.phases > 0 and np.isfinite(volume) and volume > 0, "invalid periodic window")
    shape = (plan.cycles, plan.phases)
    weights = plan.weights[: plan.phases] * plan.cycles
    factors = np.arange(1, plan.cycles + 1, dtype=float)
    innovation = history["innovation"].reshape(shape) / volume
    second_moment = np.cumsum(((factors - 1) / factors)[:, None] * innovation, axis=0)
    residual = 0.5 * second_moment / factors[:, None]
    reference = 0.5 * history["residual"].reshape(shape).mean(axis=0) / volume
    require(
        np.allclose(residual[-1], reference, rtol=1e-9, atol=1e-28),
        "phase residual energy failed independent cycle accumulation check",
    )
    running = residual @ weights
    step = np.sqrt(innovation @ weights) / factors
    adjacent = np.sqrt(history["cycle_difference"].reshape(shape) @ weights / volume)
    cycles = []
    for i in range(plan.cycles):
        cycles.append(
            dict(
                cycles=i + 1,
                through_s=float(plan.times[(i + 1) * plan.phases - 1]),
                adjacent_rms_m_s=float(adjacent[i]) if i else None,
                phase_mean_change_rms_m_s=float(step[i]) if i else None,
                residual_k_m2_s2=float(running[i]) if i else None,
                residual_k_change_m2_s2=float(running[i] - running[i - 1]) if i >= 2 else None,
            )
        )
    per_phase = []
    for i, t in enumerate(plan.offsets):
        row = dict(
            phase=i + 1, phase_offset_s=float(t), weight=float(weights[i]), cycles=plan.cycles
        )
        for key in ("total", "coherent", "residual"):
            row[key + "_k_m2_s2"] = float(0.5 * history[key][i :: plan.phases].mean() / volume)
        per_phase.append(row)
    return cycles, per_phase


def tet_budget(data, mesh, plan, *, center="time", kinematic_viscosity=None, budget_mb=256):
    """Exact volume averages for Tet4 in reference coordinates.

    Work with u(X,t) on the reference mesh, which equals the Eulerian velocity
    only for a fixed grid. Do not call these terms a closed ALE energy balance.
    """
    tets = mesh.tets
    if kinematic_viscosity is not None:
        require(np.isfinite(kinematic_viscosity) and kinematic_viscosity > 0, "invalid viscosity")
    size = max(1, int(budget_mb * 2**20 / (8 * plan.count * 100)))
    k = np.empty(len(tets))
    production = np.empty_like(k)
    strain = np.empty_like(k)
    for start in range(0, len(tets), size):
        ids = slice(start, start + size)
        nodes = tets[ids]
        x = mesh.reference[nodes]
        jac, _ = _jacobian(x[:, 1:] - x[:, :1], rule(10)[0][1])
        inv = np.linalg.inv(jac)
        u = data[: plan.count, nodes.ravel(), :]
        mean, fluct = center_block(u, plan, center)
        y = fluct.reshape(plan.count, -1, 4, 3)
        # ∫N_a N_b/V = (1 + δ_ab)/20. Contraction before time averaging
        # preserves spatial covariances that nodal k interpolation loses.
        moment = (
            (y.sum(axis=2)[..., None] * y.sum(axis=2)[..., None, :]) + y.swapaxes(2, 3) @ y
        ) / 20.0
        k[ids] = 0.5 * np.einsum("t,tnii->n", plan.weights, moment)
        grad = (y[:, :, 1:] - y[:, :, :1]).swapaxes(-1, -2) @ inv
        twice_s = grad + grad.swapaxes(-1, -2)
        strain[ids] = 0.5 * np.einsum("t,tnij,tnij->n", plan.weights, twice_s, twice_s)
        m = mean.reshape(-1, len(nodes), 4, 3)
        grad_mean = (m[:, :, 1:] - m[:, :, :1]).swapaxes(-1, -2) @ inv
        if center == "phase":
            grad_mean = grad_mean[np.arange(plan.count) % plan.phases]
        production[ids] = -np.einsum("t,tnij,tnij->n", plan.weights, moment, grad_mean)
    fields = dict(
        reference_k_m2_s2=k,
        reference_production_m2_s3=production,
        reference_fluctuation_strain_sq_s2_inv=strain,
    )
    if kinematic_viscosity is not None:
        fields["reference_dissipation_m2_s3"] = kinematic_viscosity * strain
    return {n: finite(n, v) for n, v in fields.items()}
