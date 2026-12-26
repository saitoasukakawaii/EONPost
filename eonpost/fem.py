"""First-order volume integrals on the unsplit EON mesh.

The velocity gradient has entries du_i / dx_j. A tetrahedral field is affine,
so a single gradient and the exact simplex mass are sufficient. Mapped cells
use the reference quadrature of EONSim volume_fe.hpp. No diagonal choice on
a quadrilateral face is needed.
"""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

from .model import Mesh, finite, require


def _triangle():
    """Symmetric degree-eight rule, normalized to area 1/2."""
    yield 1 / 3, 1 / 3, 0.14431560767778717 / 2
    for a, b, w in (
        (0.45929258829272316, 0.45929258829272316, 0.09509163426728462),
        (0.17056930775176021, 0.17056930775176021, 0.10321737053471825),
        (0.05054722831703098, 0.05054722831703098, 0.03245849762319808),
        (0.00839477740995761, 0.26311282963463811, 0.02723031417443499),
        (0.26311282963463811, 0.00839477740995761, 0.02723031417443499),
    ):
        c = 1 - a - b
        for r, s in ((a, b), (b, c), (c, a)):
            yield r, s, w / 2


@lru_cache
def rule(kind):
    """Shape values, reference derivatives (nodes × 3), quadrature weights."""
    if kind == 10:
        return [
            (n, np.vstack((-np.ones(3), np.eye(3))), 1 / 24)
            for n in np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4
        ]
    x, w = np.polynomial.legendre.leggauss(4)
    line = list(zip((x + 1) / 2, w / 2, strict=True))
    base = (
        _triangle() if kind == 13 else ((r, s, a * b) for (r, a), (s, b) in product(line, repeat=2))
    )
    points = []
    for r, s, bw in base:
        if kind == 13:
            b = np.array([1 - r - s, r, s])
            dr, ds = np.array([-1.0, 1, 0]), np.array([-1.0, 0, 1])
        else:
            b = np.array([(1 - r) * (1 - s), r * (1 - s), r * s, (1 - r) * s])
            dr, ds = np.array([s - 1, 1 - s, s, -s]), np.array([r - 1, -r, r, 1 - r])
        for z, wz in line:
            if kind == 14:
                n = np.r_[(1 - z) * b, z]
                dn = np.column_stack((np.r_[(1 - z) * dr, 0], np.r_[(1 - z) * ds, 0], np.r_[-b, 1]))
            else:
                n = np.r_[(1 - z) * b, z * b]
                dn = np.column_stack(
                    (np.r_[(1 - z) * dr, z * dr], np.r_[(1 - z) * ds, z * ds], np.r_[-b, b])
                )
            points.append((n, dn, bw * wz))
    return points


def _jacobian(dx, dn):
    jac = dx.swapaxes(-1, -2) @ dn[1:]
    det = finite("Jacobian", np.linalg.det(jac))
    scale = np.linalg.norm(jac, axis=1).prod(axis=1)
    require(
        np.all(det > 64 * np.finfo(float).eps * scale),
        "inverted, singular or ill-conditioned volume cell at a quadrature point",
    )
    return jac, det


def sample_block(points, velocity, kind):
    """Yield physical weights and gradients in a block of same-type cells."""
    dx = points[:, 1:] - points[:, :1]
    du = (velocity[:, 1:] - velocity[:, :1]).swapaxes(1, 2)
    for i, (n, dn, w) in enumerate(rule(kind)):
        if not i or kind != 10:
            jac, det = _jacobian(dx, dn)
            g = finite("velocity gradient", (du @ dn[1:]) @ np.linalg.inv(jac))
        yield n, det * w, g


def mass_matrix(mesh: Mesh, *, lumped=False, xyz=None, chunk=65536) -> csr_matrix:
    """Consistent scalar mass M. The vector metric is M ⊗ I₃, in m³."""
    from scipy.sparse import diags

    points = mesh.reference if xyz is None else xyz
    mass = csr_matrix((mesh.size, mesh.size), dtype=float)
    for kind, cells in mesh.blocks.items():
        width = cells.shape[1]
        for start in range(0, len(cells), chunk):
            nodes = cells[start : start + chunk]
            x = points[nodes]
            dx = x[:, 1:] - x[:, :1]
            if kind == 10:
                _, det = _jacobian(dx, rule(10)[0][1])
                local = det[:, None, None] * (1 + np.eye(4)) / 120
            else:
                local = np.zeros((len(nodes), width, width))
                for n, dn, w in rule(kind):
                    _, det = _jacobian(dx, dn)
                    local += (w * det)[:, None, None] * np.outer(n, n)
            rows = np.repeat(nodes, width, axis=1).ravel()
            cols = np.tile(nodes, (1, width)).ravel()
            mass += coo_matrix((local.ravel(), (rows, cols)), shape=mass.shape).tocsr()
    weights = finite("mass", np.asarray(mass.sum(axis=1)).ravel())
    require(np.all(weights > 0), "every active node must have positive mass")
    return diags(weights, format="csr") if lumped else mass


def inner(a, b, mass):
    """Pairwise product of field batches (frames, nodes, components)."""
    return sum(a[:, :, c].conj() @ (mass @ b[:, :, c].T) for c in range(a.shape[-1]))
