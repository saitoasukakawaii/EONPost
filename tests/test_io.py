import h5py
import meshio
import numpy as np
import pytest
import pyvista as pv

from eonpost.output import Collection, save_grid
from eonpost.reader import entries, read_frame


def piece(p, which, defect=None):
    x = np.vstack([np.zeros(3), np.eye(3), [0.0, 0.0, -1.0], [9.0, 9.0, 9.0]])
    ids = np.array([0, 1, 2, 3, 5]) if which == 0 else np.array([2, 1, 0, 4])
    owner = np.array([0, 1, 0, 0, 1, 0])
    u = 3 * x[ids] + 1.0
    if defect == "ghost":
        u[0, 0] += 1.0
    if defect == "missing":
        owner[1] = 0
    if defect == "duplicate":
        owner[2] = 1
    grid = pv.UnstructuredGrid({10: np.array([[0, 1, 2, 3]])}, x[ids])
    grid.point_data["mesh_node_id"] = ids + 100
    grid.point_data["owner"] = owner[ids]
    grid.point_data["velocity"] = u
    grid.point_data["pressure"] = x[ids, 2] * 4
    grid.cell_data["mesh_element_id"] = [1 if defect == "element" else which + 1]
    grid.cell_data["physical_tag"] = [3]
    grid.save(p / f"piece{which}.vtu", binary=bool(which))


def mpi(p, defect=None):
    piece(p, 0)
    piece(p, 1, defect)
    index = p / "f.pvtu"
    index.write_text(
        '<VTKFile type="PUnstructuredGrid"><PUnstructuredGrid>'
        '<Piece Source="piece0.vtu"/><Piece Source="piece1.vtu"/>'
        "</PUnstructuredGrid></VTKFile>"
    )
    return index


def test_parallel_merge_and_inactive_nodes(tmp_path):
    f = read_frame(mpi(tmp_path))
    assert f.stored_nodes == 9 and f.mesh.size == 5 and f.pieces == 2
    np.testing.assert_array_equal(f.mesh.node_ids, np.arange(100, 105))
    np.testing.assert_array_equal(f.mesh.tets, [[0, 1, 2, 3], [2, 1, 0, 4]])
    np.testing.assert_allclose(f.velocity, 3 * f.xyz + 1.0)
    save_grid(tmp_path / "out.vtu", f.grid())
    g = read_frame(tmp_path / "out.vtu")
    f.check(g)
    assert g.stored_nodes == 5
    # Independent XML parser confirms the appended data arrays.
    other = meshio.read(tmp_path / "out.vtu")
    np.testing.assert_allclose(other.point_data["velocity"], f.velocity)


@pytest.mark.parametrize(
    "defect,expected",
    [("missing", "owner"), ("duplicate", "owner"), ("ghost", "copies"), ("element", "duplicate")],
)
def test_reject_mpi_inconsistencies(tmp_path, defect, expected):
    with pytest.raises(ValueError, match=expected):
        read_frame(mpi(tmp_path, defect))


def test_series_identity_and_topology(tmp_path, swirl):
    out = Collection(tmp_path, "fields")
    grid = swirl.grid()
    out.add(0.01, grid)
    permutation = np.array([2, 3, 1, 0])
    mesh = pv.UnstructuredGrid({10: np.argsort(permutation)[None, :]}, grid.points[permutation])
    for k, v in grid.point_data.items():
        mesh.point_data[k] = v[permutation]
    for k, v in grid.cell_data.items():
        mesh.cell_data[k] = v
    out.add(0.03, mesh)
    mesh.points = mesh.points + np.array([0.001, 0.0, 0.0])
    out.add(0.04, mesh)
    mesh.point_data["mesh_displacement"] = np.tile([0.001, 0.0, 0.0], (4, 1))
    out.add(0.05, mesh)
    out.close()
    e = entries(out.path)
    assert [i.time for i in entries(out.path, 0.01, 0.04, 2)] == [0.01, 0.04]
    a, b, c, d = [read_frame(v.path) for v in e]
    a.check(b)
    np.testing.assert_allclose(a.velocity, b.velocity)
    with pytest.raises(ValueError, match="reference"):
        a.check(c)
    a.mesh.check(d.mesh)
    with pytest.raises(ValueError, match="availability"):
        a.check(d)
    d.mesh.cell_ids[0] += 1
    with pytest.raises(ValueError, match="topology"):
        a.mesh.check(d.mesh)


def test_indexes_reject_escape_and_duplicates(tmp_path, swirl):
    p = tmp_path / "folder"
    p.mkdir()
    save_grid(tmp_path / "parent.vtu", swirl.grid())
    (p / "link.vtu").symlink_to(tmp_path / "parent.vtu")
    save_grid(p / "valid.vtu", swirl.grid())
    index = p / "test.pvd"
    for name in ["../parent.vtu", "link.vtu", "file:///parent.vtu", "valid.vtu"]:
        index.write_text(
            '<VTKFile type="Collection"><Collection>'
            + f'<DataSet timestep="0.4" file="{name}"/>' * 2
            + "</Collection></VTKFile>"
        )
        with pytest.raises(ValueError):
            entries(index)
    (p / "test_solid.pvd").touch()
    with pytest.raises(ValueError, match="solid velocity"):
        entries(p / "test_solid.pvd")


def test_reject_solid_and_incomplete_fields(tmp_path, swirl):
    mesh = swirl.grid()
    name = tmp_path / "g.vtu"
    mesh.point_data["displacement"] = swirl.xyz
    save_grid(name, mesh)
    with pytest.raises(ValueError, match="solid"):
        read_frame(name)
    del mesh.point_data["displacement"]
    del mesh.point_data["velocity"]
    save_grid(name, mesh)
    with pytest.raises(ValueError, match="missing"):
        read_frame(name)
    mesh.point_data["velocity"] = swirl.velocity.copy()
    mesh.point_data["velocity"][0, 1] = np.nan
    save_grid(name, mesh)
    with pytest.raises(ValueError, match="non-finite"):
        read_frame(name)


def test_xdmf_payload(tmp_path, swirl):
    with h5py.File(tmp_path / "output.data.1.h5", "w") as f:
        f["Mesh/coordinates"] = swirl.xyz
        f["Mesh/owner"] = [0, 1, 1, 1]
        f["Mesh/algebra_node_id"] = np.arange(4)
        f["Mesh/mesh_node_id"] = swirl.mesh.node_ids
        f["Volume/connectivity"] = swirl.mesh.tets
        f["Volume/mesh_element_id"] = swirl.mesh.cell_ids
        f["Volume/physical_tag"] = swirl.mesh.tags
        f["Fields/pressure"] = swirl.pressure
        f["Fields/velocity"] = swirl.velocity
    (tmp_path / "output.xdmf").write_text(
        '<Xdmf><Domain><Grid Name="EONSim"><Grid Name="Volume">'
        '<Topology TopologyType="Tetrahedron" NumberOfElements="1"><DataItem Format="HDF">'
        "output.data.1.h5:/Volume/connectivity</DataItem></Topology></Grid></Grid></Domain></Xdmf>"
    )
    series = tmp_path / "f.series.xdmf"
    series.write_text(
        '<Xdmf xmlns:xi="http://www.w3.org/2001/XInclude"><Domain>'
        '<Grid CollectionType="Temporal"><Grid><Time Value="3.5"/>'
        '<xi:include href="output.xdmf"/></Grid></Grid></Domain></Xdmf>'
    )
    e = entries(series)[0]
    assert e.time == 3.5
    f = read_frame(e.path)
    f.check(swirl)
    np.testing.assert_array_equal(f.velocity, swirl.velocity)
    descriptor = e.path.read_text()
    for changed, message in [
        (descriptor.replace(":/Volume/connectivity", ":/Fields/pressure"), "reference"),
        (descriptor.replace('Format="HDF"', 'Dimensions="2 4" Format="HDF"'), "dimensions"),
        (
            descriptor.replace(
                "</Topology>", '</Topology><Attribute Name="pressure" Center="Cell"/>'
            ),
            "association",
        ),
    ]:
        e.path.write_text(changed)
        with pytest.raises(ValueError, match=message):
            read_frame(e.path)
    e.path.write_text(descriptor)
    with h5py.File(tmp_path / "output.data.1.h5", "r+") as h:
        h["Mesh/algebra_node_id"][1] = 5
    with pytest.raises(ValueError, match="row order"):
        read_frame(e.path)
    with h5py.File(tmp_path / "output.data.1.h5", "r+") as h:
        h["Mesh/algebra_node_id"][1] = 1
        h.move("Fields", "ActualFields")
        h["Fields"] = h5py.SoftLink("/ActualFields")
    with pytest.raises(ValueError, match="nonlocal HDF5 group Fields"):
        read_frame(e.path)


def test_small_time_window_does_not_include_neighbors(tmp_path, swirl):
    series = Collection(tmp_path, "fast")
    for t in [0, 1e-14, 2e-14, 4e-14]:
        series.add(t, swirl.grid())
    series.close()
    window = entries(series.path, start=np.nextafter(1e-14, np.inf), end=2e-14)
    assert [x.time for x in window] == [1e-14, 2e-14]
    with pytest.raises(ValueError, match="time limits"):
        entries(series.path, start=2e-14, end=1e-14)
