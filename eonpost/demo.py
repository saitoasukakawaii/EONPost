"""A manufactured pulsating bend with known temporal rank, no external data.

The three independent signals modulate axial, helical and alternating axial
profiles. The alternating term vanishes at cycle boundaries. This is a
post-processing benchmark, not a numerical solution or a turbulence model.
"""

from itertools import permutations

import numpy as np

from .model import Frame, Mesh, require
from .output import Collection, destination, dump, table


def _bend(radial, axial):
    r, radius = 0.008, 0.033
    q = np.linspace(-1.0, 1.0, radial + 1)
    s, t, angle = (
        v.ravel() for v in np.meshgrid(q, q, np.linspace(-1.87, 1.87, axial + 1), indexing="ij")
    )
    a, b = s * np.sqrt(1 - 0.5 * t**2), t * np.sqrt(1 - 0.5 * s**2)
    er = np.column_stack([np.sin(angle), np.zeros_like(s), np.cos(angle)])
    ey = np.array([0.0, 1.0, 0.0])
    tangent = np.column_stack([np.cos(angle), np.zeros_like(s), -np.sin(angle)])
    xyz = (radius + r * a[:, None]) * er + r * b[:, None] * ey
    # A consistent body diagonal gives the same face triangulation in adjacent cells.
    shape = (radial + 1, radial + 1, axial + 1)
    offsets = np.array([shape[1] * shape[2], shape[2], 1])
    cells = []
    origins = np.indices(np.subtract(shape, 1)).reshape(3, -1).T @ offsets
    for order in permutations(offsets):
        cells.append(origins[:, None] + np.r_[0, np.cumsum(order)])
    cells = np.vstack(cells)
    x = xyz[cells]
    det = np.linalg.det(x[:, 1:] - x[:, :1])
    cells[det < 0] = cells[det < 0][:, [0, 2, 1, 3]]
    mesh = Mesh(
        xyz,
        1 + np.arange(len(xyz)),
        {10: cells},
        1 + np.arange(len(cells)),
        np.full(len(cells), 10),
        True,
    )
    profile = np.where((abs(s) == 1) | (abs(t) == 1), 0.0, 1.0 - a**2 - b**2)
    primary = profile[:, None] * tangent
    helical = (
        profile[:, None] * (a[:, None] * ey - b[:, None] * er) * radius / (radius + r * a[:, None])
    )
    return mesh, primary, helical, a[:, None] * primary, angle


def _surfaces(root, mesh, axial):
    open_faces = {}
    with (root / "vascular.map").open("w", encoding="utf-8") as stream:
        for tet in mesh.node_ids[mesh.tets]:
            print("V", *tet, 0, file=stream)
            for k, opposite in enumerate(tet):
                tri = tuple(sorted(np.delete(tet, k)))
                z = (np.array(tri) - 1) % (axial + 1)
                if (z == z[0]).all():
                    level = int(z[0])
                    side = int((opposite - 1) % (axial + 1))
                    if level in (0, axial) or (level == axial // 2 and side < level):
                        section = {0: 1, axial // 2: 2, axial: 3}[level]
                        print("S", *tri, opposite, section, file=stream)
                if tri in open_faces:
                    del open_faces[tri]
                else:
                    open_faces[tri] = True

    def walls():
        for a, b, c in open_faces:
            levels = {(i - 1) % (axial + 1) for i in (a, b, c)}
            if levels != {0} and levels != {axial}:
                yield dict(node_a=a, node_b=b, node_c=c, region=0)

    table(root / "wall_faces.csv", walls())


def generate(folder, *, radial=6, axial=24, phases=24):
    """Write four complete cycles plus the endpoint for interval quadrature."""
    require(
        radial >= 3 and axial >= 4 and phases >= 8, "insufficient spatial or temporal resolution"
    )
    period = 0.8
    mesh, primary, helical, asymmetry, angle = _bend(radial, axial)
    with destination(folder) as root:
        _surfaces(root, mesh, axial)
        out = Collection(root, "bend")
        for i in range(4 * phases + 1):
            beat, step = divmod(i, phases)
            theta = 2 * np.pi * step / phases
            signal = 0.18 + 0.16 * np.cos(theta) + 0.06 * np.sin(2 * theta)
            circulation = 0.065 * np.sin(theta)
            alternate = (-1) ** beat * 0.026 * np.sin(theta / 2) ** 2
            u = signal * primary + circulation * helical + alternate * asymmetry
            p = 8000 + 500 * np.cos(theta) - 125 * angle
            out.add(
                i * period / phases, Frame(mesh, mesh.reference, u, p, False, 1, mesh.size).grid()
            )
        out.close()
        definition = dict(
            source="bend/bend.pvd",
            kind="manufactured",
            density=1060.0,
            viscosity=0.0035,
            period_s=period,
            phases=phases,
            cycles=4,
            pod_rank=3,
            phase_residual_rank=1,
            fundamental_Hz=1 / period,
            nodes=mesh.size,
            cells=mesh.n_cells,
        )
        dump(root / "case.json", definition)
    return definition
