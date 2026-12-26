"""Canonical, active, first-order EON volume meshes.

Point order is increasing mesh_node_id. Cell order is VTK type, then
mesh_element_id. A change in either identity or reference mesh is not a new
time step on the same spatial basis.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARITY = {10: 4, 12: 8, 13: 6, 14: 5}  # tetrahedron, hexahedron, wedge, pyramid


def require(condition, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def finite(name, a):
    require(np.isfinite(a).all(), f"{name} contains non-finite values")
    return a


@dataclass(frozen=True)
class Mesh:
    reference: np.ndarray
    node_ids: np.ndarray
    blocks: dict[int, np.ndarray]
    cell_ids: np.ndarray
    tags: np.ndarray
    native_ids: bool

    @property
    def size(self):
        return len(self.node_ids)

    @property
    def n_cells(self):
        return len(self.cell_ids)

    @property
    def tets(self):
        require(set(self.blocks) == {10}, "vascular map and wall analysis require Tet4")
        return self.blocks[10]

    def check(self, other):
        require(
            self.native_ids == other.native_ids and np.array_equal(self.node_ids, other.node_ids),
            "node identities changed",
        )
        require(
            np.array_equal(self.cell_ids, other.cell_ids)
            and np.array_equal(self.tags, other.tags)
            and self.blocks.keys() == other.blocks.keys()
            and all(np.array_equal(v, other.blocks[k]) for k, v in self.blocks.items()),
            "cell identities, topology or tags changed",
        )
        require(
            np.allclose(self.reference, other.reference, rtol=1e-12, atol=1e-12),
            "reference coordinates changed (missing mesh_displacement or remeshing)",
        )

    def grid(self, points=None):
        import pyvista as pv

        xyz = self.reference if points is None else points
        grid = pv.UnstructuredGrid(self.blocks, xyz)
        grid.point_data["mesh_node_id"] = self.node_ids
        grid.cell_data["mesh_element_id"] = self.cell_ids
        grid.cell_data["physical_tag"] = self.tags
        return grid


@dataclass(frozen=True)
class Frame:
    mesh: Mesh
    xyz: np.ndarray
    velocity: np.ndarray
    pressure: np.ndarray | None
    ale: bool
    pieces: int
    stored_nodes: int

    def check(self, other):
        self.mesh.check(other.mesh)
        require(
            self.ale == other.ale and (self.pressure is None) == (other.pressure is None),
            "pressure or mesh_displacement availability changed",
        )

    def grid(self):
        grid = self.mesh.grid(self.xyz)
        grid.point_data["velocity"] = self.velocity
        grid.point_data["speed_m_s"] = np.linalg.norm(self.velocity, axis=1)
        if self.pressure is not None:
            grid.point_data["pressure"] = self.pressure
        if self.ale:
            grid.point_data["mesh_displacement"] = self.xyz - self.mesh.reference
        grid.set_active_vectors("velocity")
        grid.set_active_scalars("speed_m_s")
        return grid


@dataclass(frozen=True)
class Entry:
    time: float
    path: Path
