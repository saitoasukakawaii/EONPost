"""Native region membership and oriented section integrals on moving Tet4 faces."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .flow import dot, summarize
from .model import Mesh, finite, require


def area_vector(x, inside):
    """Outward area of an ordered triangle given one point in the owning cell."""
    a = 0.5 * np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    side = finite("face orientation", dot(a, inside - x[:, 0]))
    require(np.all(side != 0), "degenerate section triangle or ambiguous orientation")
    sign = -np.sign(side)
    return a * sign[:, None], sign


def face_exchange(old, new, old_inside, inside, velocity, dt):
    """End-point flux and exact sweep for linearly moving triangular vertices.

    The mesh flux at the right endpoint times dt need not equal the swept
    volume. Both are reported to keep integration conventions auditable.
    """
    require(dt > 0 and np.isfinite(dt), "invalid frame interval")
    a0, s0 = area_vector(old, old_inside)
    am, sm = area_vector(0.5 * (new + old), 0.5 * (inside + old_inside))
    a1, s1 = area_vector(new, inside)
    require(
        np.array_equal(s0, s1) and np.array_equal(sm, s1),
        "section orientation changed during a time interval",
    )
    displacement = (new - old).mean(axis=1)
    q = dot(a1, velocity.mean(axis=1))
    mesh = dot(a1, displacement) / dt
    sweep = dot((a0 + 4 * am + a1) / 6, displacement)
    return q, mesh, q - mesh, sweep


def node_indices(mesh, ids):
    require(mesh.native_ids, "native section and wall maps need mesh_node_id")
    idx = np.searchsorted(mesh.node_ids, ids)
    require(
        np.all(idx < mesh.size) and np.array_equal(mesh.node_ids[idx], ids),
        "face references missing or inactive node",
    )
    return idx


@dataclass
class VascularMap:
    regions: np.ndarray
    faces: np.ndarray
    inside: np.ndarray
    sections: np.ndarray

    @classmethod
    def read(cls, path, mesh: Mesh):
        require(mesh.native_ids, "vascular map requires native node IDs")
        owner = {tuple(key): i for i, key in enumerate(np.sort(mesh.node_ids[mesh.tets], axis=1))}
        regions = np.full(mesh.n_cells, -1, dtype=int)
        faces = {}
        with Path(path).open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                fields = line.split()
                if not fields:
                    continue
                require(len(fields) == 6 and fields[0] in ("S", "V"), f"invalid map line {line_no}")
                a, b, c, d, label = map(int, fields[1:])
                key = tuple(sorted((a, b, c, d)))
                require(
                    key in owner and 0 <= label < 4096, f"invalid Tet4 or label at line {line_no}"
                )
                if fields[0] == "V":
                    slot = owner[key]
                    require(regions[slot] < 0, "duplicate region tetrahedron")
                    regions[slot] = label
                else:
                    oriented = (*sorted((a, b, c)), d)
                    require(oriented not in faces, "duplicate oriented section triangle")
                    faces[oriented] = label
        require(np.all(regions >= 0), "incomplete volume map")
        ids = node_indices(mesh, np.array(list(faces), dtype=np.int64).reshape(-1, 4))
        return cls(regions, ids[:, :3], ids[:, 3], np.array(list(faces.values()), dtype=int))

    def volume_rows(self, time, flow):
        for label in np.unique(self.regions):
            yield dict(
                time_s=time, region=int(label), **summarize(flow.cells, self.regions == label)
            )

    def section_rows(self, time, frame, previous=None):
        if not len(self.faces):
            return
        x = frame.xyz[self.faces]
        inside = frame.xyz[self.inside]
        velocity = frame.velocity[self.faces]
        av, _ = area_vector(x, inside)
        area = np.linalg.norm(av, axis=1)
        spatial = dot(av, velocity.mean(axis=1))
        center = x.mean(axis=1)
        p = frame.pressure[self.faces].mean(axis=1) if frame.pressure is not None else None
        if previous is not None:
            t0, old = previous
            spatial, grid, relative, sweep = face_exchange(
                old[self.faces], x, old[self.inside], inside, velocity, time - t0
            )
        for label in np.unique(self.sections):
            ids = self.sections == label
            total = area[ids].sum()
            xyz = area[ids] @ center[ids] / total
            q = float(spatial[ids].sum())
            yield dict(
                time_s=time,
                section=int(label),
                area_m2=float(total),
                mean_pressure_Pa=float(area[ids] @ p[ids] / total) if p is not None else None,
                Q_spatial_m3_s=q,
                Q_mesh_BE_m3_s=float(grid[ids].sum()) if previous is not None else None,
                Q_relative_BE_m3_s=float(relative[ids].sum()) if previous is not None else None,
                swept_volume_m3=float(sweep[ids].sum()) if previous is not None else None,
                centroid_x_m=float(xyz[0]),
                centroid_y_m=float(xyz[1]),
                centroid_z_m=float(xyz[2]),
            )
