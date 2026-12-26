"""Instantaneous, current-configuration kinematics and volume budgets."""

from dataclasses import dataclass

import numpy as np

from .fem import sample_block
from .model import Frame, finite, require


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def invariants(gradient, *, swirl=False):
    """Q here is the rotation/strain difference, even when div(u) ≠ 0.

    The second principal invariant is returned separately to expose the
    divergence term. lambda2 is the middle eigenvalue of S² + Omega².
    """
    g = finite("gradient", np.asarray(gradient, dtype=float))
    require(g.shape[-2:] == (3, 3), "expected 3 × 3 gradients")
    gt = g.swapaxes(-1, -2)
    s, o = (g + gt) * 0.5, (g - gt) * 0.5
    s2 = np.einsum("...ij,...ij->...", s, s)
    o2 = np.einsum("...ij,...ij->...", o, o)
    vorticity = np.stack(
        (g[..., 2, 1] - g[..., 1, 2], g[..., 0, 2] - g[..., 2, 0], g[..., 1, 0] - g[..., 0, 1]),
        axis=-1,
    )
    div = np.trace(g, axis1=-2, axis2=-1)
    q = (o2 - s2) * 0.5
    out = dict(
        vorticity_s_inv=vorticity,
        vorticity_magnitude_s_inv=np.linalg.norm(vorticity, axis=-1),
        enstrophy_s2_inv=0.5 * dot(vorticity, vorticity),
        divergence_s_inv=div,
        strain_rate_s_inv=np.sqrt(2 * s2),
        Q_s2_inv=q,
        second_invariant_s2_inv=q + 0.5 * div**2,
        lambda2_s2_inv=np.linalg.eigvalsh(s @ s + o @ o)[..., 1],
    )
    if swirl:
        out["lambda_ci_s_inv"] = np.max(abs(np.linalg.eigvals(g).imag), axis=-1)
    return out


@dataclass
class Flow:
    cells: dict[str, np.ndarray]
    summary: dict[str, float]

    def grid(self, frame):
        grid = frame.grid()
        for name, a in self.cells.items():
            grid.cell_data[name] = a.reshape(-1, 9) if a.ndim == 3 else a
        return grid


def _block(x, u, p, kind, swirl):
    values = {}
    vol = np.zeros(len(x))
    for i, (n, w, g) in enumerate(sample_block(x, u, kind)):
        if not i or kind != 10:
            fields = invariants(g, swirl=swirl)
            fields["gradient_s_inv"] = g
            fields["twice_strain_norm_sq_s2_inv"] = fields["strain_rate_s_inv"] ** 2
            fields["divergence_sq_s2_inv"] = fields["divergence_s_inv"] ** 2
        v = n @ u
        omega = fields["vorticity_s_inv"]
        h = dot(v, omega)
        v2 = dot(v, v)
        scale = np.sqrt(v2) * fields["vorticity_magnitude_s_inv"]
        lnh = np.clip(np.divide(h, scale, out=np.zeros_like(h), where=scale > 0), -1, 1)
        samples = {
            "kinetic_m2_s2": v2 * 0.5,
            "helicity_m_s2": h,
            "positive_helicity_m_s2": np.maximum(h, 0),
            "absolute_helicity_m_s2": abs(h),
            "LNH": lnh,
            "LNH_coverage": (scale > 0),
        }
        if p is not None:
            samples["pressure_mean_Pa"] = p @ n
        vol += w
        for name, a in samples.items():
            values[name] = values.get(name, 0) + a * w
        if kind != 10:
            for name, a in fields.items():
                values[name] = values.get(name, 0) + a * w.reshape((-1,) + (1,) * (a.ndim - 1))
    for a in values.values():
        a /= vol.reshape((-1,) + (1,) * (a.ndim - 1))
    if kind == 10:
        values.update(fields)
    values["volume_m3"] = vol
    valid = values["LNH_coverage"]
    np.divide(values["LNH"], valid, out=values["LNH"], where=valid > 0)
    return values


def summarize(cells, subset=slice(None)):
    v = cells["volume_m3"][subset]
    vol = float(v.sum())
    require(vol > 0, "empty region")

    def integral(key):
        return float(v @ cells[key][subset])

    hp = integral("positive_helicity_m_s2")
    h = integral("helicity_m_s2")
    valid = v * cells["LNH_coverage"][subset]
    result = dict(
        volume_m3=vol,
        kinetic_integral_m5_s2=integral("kinetic_m2_s2"),
        mean_enstrophy_s2_inv=integral("enstrophy_s2_inv") / vol,
        rms_divergence_s_inv=float(np.sqrt(integral("divergence_sq_s2_inv") / vol)),
        H_positive_m4_s2=hp,
        H_negative_m4_s2=h - hp,
        H_signed_m4_s2=h,
        H_absolute_m4_s2=integral("absolute_helicity_m_s2"),
        LNH_valid_volume_fraction=float(valid.sum() / vol),
        mean_LNH=float(valid @ cells["LNH"][subset] / valid.sum()) if valid.sum() else None,
    )
    if "pressure_mean_Pa" in cells:
        result["mean_pressure_Pa"] = integral("pressure_mean_Pa") / vol
    if "viscous_loss_W_m3" in cells:
        result["viscous_loss_W"] = integral("viscous_loss_W_m3")
    if "kinetic_J_m3" in cells:
        result["kinetic_J"] = integral("kinetic_J_m3")
    return result


def analyze_frame(frame: Frame, *, density=None, viscosity=None, swirl=True, chunk=65536):
    """Cellwise volume averages. Viscosity is dynamic (Pa s), density kg/m³."""
    require(
        all(x is None or (np.isfinite(x) and x > 0) for x in (density, viscosity)),
        "density and viscosity must be positive",
    )
    blocks = []
    for kind, cells in frame.mesh.blocks.items():
        for start in range(0, len(cells), chunk):
            nodes = cells[start : start + chunk]
            p = None if frame.pressure is None else frame.pressure[nodes]
            blocks.append(_block(frame.xyz[nodes], frame.velocity[nodes], p, kind, swirl))
    fields = {name: finite(name, np.concatenate([b[name] for b in blocks])) for name in blocks[0]}
    if density is not None:
        fields["kinetic_J_m3"] = finite("kinetic energy", density * fields["kinetic_m2_s2"])
    if viscosity is not None:
        fields["viscous_loss_W_m3"] = finite(
            "viscous loss", viscosity * fields["twice_strain_norm_sq_s2_inv"]
        )
    return Flow(fields, summarize(fields))
