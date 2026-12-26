"""Mesh refinement on exact, decaying Taylor–Green vortices (SI, extruded 2D).

Independent analytic fields are sampled at nodes, never advanced by a solver.
The test goes through the same VTK files, reader and analysis as an EON case.
"""

import csv
from itertools import pairwise, permutations

import numpy as np

from .model import Frame, Mesh, require
from .output import Collection, destination, dump, table
from .workflow import Options, run

NU = 0.1
TIMES = np.linspace(0.0, 2.0, 9)


def _mesh(n):
    # All six monotone paths from one corner of a box to the opposite
    # corner. Make their orientations positive, with matching face diagonals.
    line = np.linspace(0.0, 2 * np.pi, n + 1)
    xyz = np.stack(np.meshgrid(line, line, [0.0, 1.0], indexing="ij"), axis=-1).reshape(-1, 3)
    origin = np.arange(len(xyz)).reshape(n + 1, n + 1, 2)[:-1, :-1, 0].ravel()
    step = np.array([2 * (n + 1), 2, 1])
    cells = []
    for order in permutations(range(3)):
        ids = np.r_[0, step[list(order)].cumsum()]
        tet = xyz[ids]
        if np.linalg.det(tet[1:] - tet[0]) < 0:
            ids[[1, 2]] = ids[[2, 1]]
        cells.append(origin[:, None] + ids)
    conn = np.vstack(cells)
    return Mesh(
        xyz, np.arange(len(xyz)), {10: conn}, np.arange(len(conn)), np.ones(len(conn), int), True
    )


def _solution(points, t):
    x, y = points.T[:2]
    a = np.exp(-2 * NU * t)
    u = np.column_stack((np.sin(x) * np.cos(y), -np.cos(x) * np.sin(y), np.zeros_like(x))) * a
    p = 0.25 * (np.cos(2 * x) + np.cos(2 * y)) * a**2
    return u, p


def _errors(mesh, final):
    # Symmetric tetrahedron quadrature samples; the trigonometric error
    # integrals are estimates. The volume averages below use exact references.
    result = {k: np.zeros(2) for k in ("velocity", "pressure", "vorticity", "Q", "lambda2")}
    points = mesh.reference
    a = np.exp(-2 * NU * TIMES[-1])
    for start in range(0, mesh.n_cells, 32768):
        ids = slice(start, start + 32768)
        nodes = mesh.tets[ids]
        vol = final["volume_m3"][ids]

        def compare(name, numeric, exact, vol=vol):
            for j, v in enumerate([numeric - exact, exact]):
                result[name][j] += vol @ (v**2).reshape(len(v), -1).sum(axis=1)

        b = (5 - np.sqrt(5)) / 20
        for i in range(4):
            weights = np.full(4, b)
            weights[i] = 1 - 3 * b
            pos = weights @ points[nodes]
            uv, p = _solution(pos, TIMES[-1])
            x, y = pos.T[:2]
            omega = 2 * a * np.sin(x) * np.sin(y)
            q = -0.5 * a**2 * (np.cos(2 * x) + np.cos(2 * y))
            compare("velocity", weights @ final["velocity"][nodes], uv)
            compare("pressure", final["pressure"][nodes] @ weights, p)
            compare(
                "vorticity",
                final["vorticity_s_inv"][ids],
                np.column_stack((np.zeros((len(nodes), 2)), omega)),
            )
            compare("Q", final["Q_s2_inv"][ids], q)
            compare("lambda2", final["lambda2_s2_inv"][ids], -q)
    return {k + "_l2_rel": float(np.sqrt(err / ref)) for k, (err, ref) in result.items()}


def _level(root, n, report):
    import pyvista as pv

    mesh = _mesh(n)
    root.mkdir()
    frames = Collection(root, "input")
    for t in TIMES:
        u, p = _solution(mesh.reference, t)
        f = Frame(mesh, mesh.reference, u, p, False, 1, mesh.size)
        frames.add(t, f.grid())
    frames.close()
    out = root / "analysis"
    summary = run(
        frames.path,
        out,
        Options(
            density=1.0,
            viscosity=NU,
            budget=True,
            modes=2,
            dmd=2,
            report=report,
            verify=True,
            name=f"Taylor–Green 衰减涡 · {n} × {n}",
        ),
    )
    final = pv.read(out / "instantaneous.vtu")
    fields = _errors(mesh, final)
    last = summary["last_frame"]
    vol = (2 * np.pi) ** 2
    a = np.exp(-2 * NU * TIMES)
    w = np.ones_like(a)
    w[[0, -1]] = 0.5
    w /= w.sum()
    k = 0.25 * (w @ (a - w @ a) ** 2)
    with (out / "dmd.csv").open(encoding="utf-8") as stream:
        mode = next(csv.DictReader(stream))
    rate = float(mode["growth_s_inv"])
    require(
        summary["pod"]["rank"] == 1 and summary["dmd"]["retained_modes"] == 1,
        "Taylor–Green solution must have a single spatial mode",
    )
    require(
        abs(rate + 2 * NU) < 1e-9 and abs(float(mode["frequency_Hz"])) < 1e-9,
        "Taylor–Green decay rate or frequency mismatch",
    )
    require(abs(last["volume_m3"] / vol - 1) < 1e-12, "Taylor–Green volume mismatch")
    return dict(
        n=n,
        nodes=mesh.size,
        cells=mesh.n_cells,
        h_m=float(2 * np.pi / n),
        **fields,
        divergence_rms_s_inv=last["rms_divergence_s_inv"],
        kinetic_rel=abs(last["kinetic_J"] / (0.25 * a[-1] ** 2 * vol) - 1),
        enstrophy_rel=abs(last["mean_enstrophy_s2_inv"] / (0.5 * a[-1] ** 2) - 1),
        dissipation_rel=abs(last["viscous_loss_W"] / (NU * a[-1] ** 2 * vol) - 1),
        pod_variance_rel=abs(summary["pod"]["total_variance_m5_s2"] / (2 * vol * k) - 1),
        growth_s_inv=rate,
        pod_reconstruction_rel=summary["verification"]["pod_relative_reconstruction_error"],
    )


def benchmark(output, levels=(8, 16, 32), *, report=True):
    """Generate independent VTU sequences, analyze, and measure observed orders."""
    require(
        len(levels) >= 2
        and all(isinstance(n, int) and n >= 4 for n in levels)
        and all(left < right for left, right in pairwise(levels)),
        "provide at least two increasing integer grid resolutions >= 4",
    )
    rows = []
    with destination(output) as root:
        for n in levels:
            row = _level(root / f"n{n}", n, report and n == levels[-1])
            for k in list(row):
                if (
                    k.endswith("_rel") and not k.startswith("pod_reconstruction")
                ) or k == "divergence_rms_s_inv":
                    rate = None
                    if rows and min(rows[-1][k], row[k]) > 0:
                        rate = float(np.log(rows[-1][k] / row[k]) / np.log(n / rows[-1]["n"]))
                    row[k + "_order"] = rate
            rows.append(row)
        table(root / "refinement.csv", rows)
        data = dict(
            benchmark="decaying Taylor-Green, planar field on extruded Tet4",
            nu_m2_s=NU,
            exact_growth_s_inv=-2 * NU,
            times_s=TIMES.tolist(),
            levels=rows,
            report=f"n{levels[-1]}/analysis/report.html" if report else None,
        )
        dump(root / "refinement.json", data)
    return data
