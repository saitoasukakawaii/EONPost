"""Independent wall-shear reconstruction from P1 velocity and face identity.

The native wall CSV supplies *only* node labels and region. Instantaneous
traction, areas and all temporal indices are recomputed from snapshots.
"""

import csv
from pathlib import Path

import numpy as np

from .flow import dot
from .model import finite, require
from .vascular import area_vector, node_indices


def wall_indices(absolute, integral, elapsed):
    require(np.isfinite(elapsed) and elapsed > 0, "wall statistics require a nonempty time window")
    net = np.linalg.norm(integral, axis=-1)
    require(
        np.all(absolute >= 0) and np.all(net <= absolute * (1 + 1e-12)),
        "net shear exceeds integrated magnitude",
    )
    valid = absolute > 0
    ok = valid & (net > 0)
    ratio = np.divide(net, absolute, out=np.zeros_like(net), where=valid)
    return dict(
        TAWSS_Pa=absolute / elapsed,
        OSI=0.5 * (1 - np.minimum(1, ratio)) * valid,
        OSI_defined=valid.astype(np.uint8),
        RRT_Pa_inv=np.divide(elapsed, net, out=np.zeros_like(net), where=ok),
        RRT_finite=ok.astype(np.uint8),
        RRT_divergent=(valid & ~ok).astype(np.uint8),
    )


class WallHistory:
    def __init__(self, mesh, paths, viscosity, start, regions=None):
        require(
            viscosity is not None and np.isfinite(viscosity) and viscosity > 0,
            "wall traction requires a positive dynamic viscosity (Pa s)",
        )
        require(np.isfinite(start), "invalid wall start")
        self.mu = viscosity
        self.start = start
        faces = {}
        for path in paths:
            with Path(path).open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = tuple(sorted(int(row["node_" + c]) for c in "abc"))
                    require(
                        len(set(key)) == 3 and key not in faces, "invalid or repeated wall face"
                    )
                    faces[key] = int(row.get("region", 0))
        require(faces, "no wall face identities")
        self.labels = np.array(list(faces.values()), dtype=int)
        self.ids = np.array(list(faces), dtype=np.int64)
        self.faces = node_indices(mesh, self.ids)
        requested = {tuple(f): i for i, f in enumerate(self.faces)}
        self.cells = np.full(len(faces), -1, dtype=int)
        self.inside = np.zeros(len(faces), dtype=int)
        for j, cell in enumerate(mesh.tets):
            a, b, c, d = sorted(cell)
            for key, other in (((a, b, c), d), ((a, b, d), c), ((a, c, d), b), ((b, c, d), a)):
                idx = requested.get(key)
                if idx is not None:
                    require(self.cells[idx] < 0, "an internal face was marked as wall")
                    self.cells[idx] = j
                    self.inside[idx] = other
        require(np.all(self.cells >= 0), "wall list does not match mesh")
        if regions is not None:
            require(
                np.array_equal(regions[self.cells], self.labels),
                "wall region does not match its owning cell",
            )
        ref = mesh.reference
        av, _ = area_vector(ref[self.faces], ref[self.inside])
        self.area0 = np.linalg.norm(av, axis=1)
        self.absolute = np.zeros(len(faces))
        self.integral = np.zeros((len(faces), 2))
        self.previous = None

    def update(self, time, frame, flow):
        x = frame.xyz[self.faces]
        av, _ = area_vector(x, frame.xyz[self.inside])
        self.area = np.linalg.norm(av, axis=1)
        normal = av / self.area[:, None]
        edge = x[:, 1] - x[:, 0]
        edge /= np.linalg.norm(edge, axis=1)[:, None]
        grad = flow.cells["gradient_s_inv"][self.cells]
        traction = self.mu * np.einsum("nij,nj->ni", grad + grad.transpose(0, 2, 1), normal)
        self.tau = traction - dot(traction, normal)[:, None] * normal
        # Compare the same material edge and its in-plane perpendicular at each time.
        tang = finite(
            "tangential traction",
            np.column_stack((dot(self.tau, edge), dot(self.tau, np.cross(normal, edge)))),
        )
        if self.previous is not None:
            t0, prior = self.previous
            require(time > t0, "non-increasing wall times")
            dt = time - max(t0, self.start)
            if dt > 0:
                if self.start > t0:
                    prior = tang + dt / (time - t0) * (prior - tang)
                self.integral += 0.5 * dt * (prior + tang)
                self.absolute += (
                    0.5 * dt * (np.linalg.norm(prior, axis=1) + np.linalg.norm(tang, axis=1))
                )
        else:
            require(
                self.start >= time - 1e-12, "wall interval starts before first available snapshot"
            )
            self.start = max(self.start, time)
        self.previous = time, tang

    def fields(self):
        require(self.previous is not None, "empty wall series")
        t, tangent = self.previous
        return dict(
            region=self.labels,
            area0_m2=self.area0,
            area_m2=self.area,
            WSS_Pa=self.tau,
            WSS_edge_Pa=tangent[:, 0],
            WSS_cross_Pa=tangent[:, 1],
            **wall_indices(self.absolute, self.integral, t - self.start),
        )

    def rows(self):
        fields = self.fields()
        time = self.previous[0]
        for i, (a, b, c) in enumerate(self.ids):
            output = {key: v[i] for key, v in fields.items() if key != "WSS_Pa"}
            if not output["OSI_defined"]:
                output["OSI"] = None
            if not output["RRT_finite"]:
                output["RRT_Pa_inv"] = None
            yield dict(
                time_s=time,
                node_a=a,
                node_b=b,
                node_c=c,
                WSS_x_Pa=self.tau[i, 0],
                WSS_y_Pa=self.tau[i, 1],
                WSS_z_Pa=self.tau[i, 2],
                elapsed_s=time - self.start,
                **output,
            )

    def report(self):
        f = self.fields()
        a = self.area0
        valid = f["OSI_defined"].astype(bool)
        ok = f["RRT_finite"].astype(bool)

        def avg(name, mask):
            return float(a[mask] @ f[name][mask] / a[mask].sum()) if np.any(mask) else None

        return dict(
            start_s=self.start,
            end_s=self.previous[0],
            faces=len(a),
            area0_m2=float(a.sum()),
            TAWSS_Pa=float(a @ f["TAWSS_Pa"] / a.sum()),
            OSI=avg("OSI", valid),
            OSI_valid_area_fraction=float(a[valid].sum() / a.sum()),
            RRT_Pa_inv=avg("RRT_Pa_inv", ok),
            RRT_finite_area_fraction=float(a[ok].sum() / a.sum()),
            RRT_divergent_area_fraction=float(a[f["RRT_divergent"].astype(bool)].sum() / a.sum()),
        )

    def surface(self, frame):
        import pyvista as pv

        active, conn = np.unique(self.faces.ravel(), return_inverse=True)
        surface = pv.PolyData.from_regular_faces(frame.xyz[active], conn.reshape(-1, 3))
        surface.point_data["mesh_node_id"] = frame.mesh.node_ids[active]
        for name, v in self.fields().items():
            surface.cell_data[name] = v
        surface.set_active_scalars("TAWSS_Pa", preference="cell")
        return surface
