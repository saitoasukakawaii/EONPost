"""Read EON's PVD, parallel VTU and XDMF/HDF5 snapshots.

Read each PVTU piece separately. VTK's concatenation alone does not identify
shared EON points or remove inactive nodes of a joined FSI domain.
"""

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

from .model import ARITY, Entry, Frame, Mesh, finite, require


def _local(parent: Path, name: str, suffixes):
    require(
        bool(name)
        and Path(name).name == name
        and not any(c in name for c in "/\\:")
        and Path(name).suffix.lower() in suffixes,
        f"expected a local dataset, got {name!r}",
    )
    p = (parent / name).resolve(strict=True)
    require(
        p.parent == parent.resolve() and p.is_file() and p.suffix.lower() in suffixes,
        f"file escapes dataset directory or changes type: {name}",
    )
    return p


def _xml(path: Path):
    require(path.stat().st_size <= 32 * 1024**2, "XML index exceeds 32 MiB")
    raw = path.read_bytes()
    require(b"<!DOCTYPE" not in raw and b"<!ENTITY" not in raw, "DTD not allowed in index")
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"malformed index {path.name}: {exc}") from exc


def entries(source, start=None, end=None, stride=1) -> list[Entry]:
    """Physical time is taken from the index. Window endpoints are inclusive."""
    path = Path(source).resolve(strict=True)
    suffix = path.suffix.lower()
    require(
        path.is_file() and suffix in (".pvd", ".pvtu", ".vtu", ".xdmf"),
        "expected a fluid PVD, PVTU, VTU or EON XDMF",
    )
    require(isinstance(stride, int) and stride >= 1, "stride must be positive")
    require(all(x is None or np.isfinite(x) for x in (start, end)), "invalid time limits")
    require(
        not path.stem.removesuffix(".series").endswith("_solid"),
        "solid velocity is not fluid velocity, select the fluid index",
    )
    times = []
    if suffix == ".pvd":
        root = _xml(path)
        require(
            root.tag == "VTKFile"
            and root.get("type") == "Collection"
            and len(root.findall("Collection")) == 1,
            "invalid PVD collection",
        )
        for item in root.find("Collection"):
            require(
                item.tag == "DataSet"
                and item.get("part", "0") == "0"
                and item.get("group", "") == "",
                "expected one fluid dataset per time",
            )
            times.append(
                Entry(
                    float(item.get("timestep", "nan")),
                    _local(path.parent, item.get("file"), {".vtu", ".pvtu"}),
                )
            )
    elif suffix == ".xdmf":
        grid = _xml(path).find("./Domain/Grid")
        require(grid is not None, "missing XDMF grid")
        if grid.get("CollectionType") == "Temporal":
            for item in grid:
                stamp = item.find("Time")
                includes = item.findall("{http://www.w3.org/2001/XInclude}include")
                require(stamp is not None and len(includes) == 1, "invalid EON XDMF series")
                times.append(
                    Entry(
                        float(stamp.get("Value", "nan")),
                        _local(path.parent, includes[0].get("href"), {".xdmf"}),
                    )
                )
        else:
            times = [Entry(0.0, path)]
    else:
        times = [Entry(0.0, path)]
    t = finite("time", np.array([e.time for e in times]))
    require(
        len(t) and t[0] >= 0 and np.all(np.diff(t) > 0),
        "expected strictly increasing non-negative snapshot times",
    )
    require(start is None or end is None or start <= end, "reversed time limits")
    # Tolerate rounding of decimal bounds without swallowing adjacent samples.
    cap = 0.25 * np.min(np.diff(t), initial=np.inf)

    def slack(value):
        return min(cap, 64 * np.finfo(float).eps * abs(value))

    lo = -np.inf if start is None else start - slack(start)
    hi = np.inf if end is None else end + slack(end)
    result = [e for e in times if lo <= e.time <= hi][::stride]
    require(result, "empty time window")
    return result


def pieces(path: Path):
    if path.suffix.lower() != ".pvtu":
        return [path]
    root = _xml(path)
    require(root.get("type") == "PUnstructuredGrid", "invalid PVTU index")
    files = [
        _local(path.parent, item.get("Source"), {".vtu"})
        for item in root.findall("./PUnstructuredGrid/Piece")
    ]
    require(files and len(files) == len(set(files)), "missing or repeated MPI piece")
    return files


@dataclass
class _Raw:
    xyz: np.ndarray
    point: dict
    cell: dict
    blocks: dict  # VTK type -> (connectivity, local cell indices)


def _vtu(path, velocity, pressure):
    reader = vtkXMLUnstructuredGridReader()
    errors = []
    reader.AddObserver("ErrorEvent", lambda *_: errors.append(True))
    reader.SetFileName(str(path))
    reader.Update()
    data = reader.GetOutput()
    require(
        not errors and reader.GetErrorCode() == 0 and data.GetPoints() is not None,
        f"VTK could not read {path.name}",
    )

    def fields(attrs, names):
        result = {}
        for name in names:
            field = attrs.GetArray(name)
            if field is not None:
                result[name] = vtk_to_numpy(field)
        return result

    p = fields(
        data.GetPointData(),
        {
            velocity,
            pressure,
            "mesh_node_id",
            "owner",
            "mesh_displacement",
            "displacement",
            "algebra_node_id",
            "vtkGhostType",
        },
    )
    c = fields(data.GetCellData(), {"mesh_element_id", "physical_tag", "vtkGhostType"})
    require(not np.any(c.get("vtkGhostType", 0)), "ghost or hidden cells are not owned output")
    xyz = vtk_to_numpy(data.GetPoints().GetData())
    cells = data.GetCells()
    off = vtk_to_numpy(cells.GetOffsetsArray())
    conn = vtk_to_numpy(cells.GetConnectivityArray())
    try:
        types = vtk_to_numpy(data.GetCellTypes())
    except TypeError:  # VTK versions before the zero-argument overload.
        types = vtk_to_numpy(data.GetCellTypesArray())
    require(
        len(off) == len(types) + 1 and off[0] == 0 and off[-1] == len(conn),
        "bad VTK connectivity offsets",
    )
    blocks = {}
    for k in np.unique(types):
        require(k in ARITY, f"unsupported VTK cell type {k}, expected linear 3D volumes")
        slots = np.flatnonzero(types == k)
        require(np.all(off[slots + 1] - off[slots] == ARITY[k]), "inconsistent cell width")
        block = conn[off[slots, None] + np.arange(ARITY[k])]
        blocks[int(k)] = (block, slots)
    return _Raw(xyz, p, c, blocks)


def _xdmf(path, velocity, pressure):
    import h5py

    volume = _xml(path).find("./Domain/Grid/Grid[@Name='Volume']")
    require(volume is not None, "missing EON XDMF Volume")
    topology = volume.find("Topology")
    require(
        topology is not None and topology.get("TopologyType") == "Tetrahedron",
        "expected EON Tet4 XDMF volume",
    )
    filenames, datasets = set(), {}
    # The EON HDF5 layout is fixed. Check that the XDMF labels and paths
    # describe it so that other readers cannot silently show another field.
    for parent in volume:
        if parent.tag == "Topology":
            expected = "Volume/connectivity"
        elif parent.tag == "Geometry":
            require(parent.get("GeometryType") == "XYZ", "expected EON XYZ geometry")
            expected = "Mesh/coordinates"
        elif parent.tag == "Attribute":
            label = parent.get("Name", "")
            require(label and "/" not in label and "\\" not in label, "invalid EON attribute name")
            if label in ("physical_tag", "mesh_element_id"):
                group = "Volume"
            elif label in ("mesh_node_id", "algebra_node_id", "owner"):
                group = "Mesh"
            else:
                group = "Fields"
            require(
                parent.get("Center") == ("Cell" if group == "Volume" else "Node"),
                f"invalid XDMF association for {label}",
            )
            expected = group + "/" + label
        else:
            continue
        items = parent.findall("DataItem")
        require(
            len(items) == 1 and expected not in datasets,
            f"missing or duplicate XDMF data for {expected}",
        )
        item = items[0]
        require(item.get("Format") == "HDF", "expected EON HDF5 reference")
        fields = (item.text or "").strip().split(":")
        require(
            len(fields) == 2 and fields[1] == "/" + expected,
            f"invalid HDF5 reference for {expected}",
        )
        datasets[expected] = tuple(map(int, item.get("Dimensions", "").split()))
        filenames.add(_local(path.parent, fields[0], {".h5"}))
    require(len(filenames) == 1, "expected one HDF5 payload per EON snapshot")
    with h5py.File(filenames.pop(), "r") as h:
        for group in ("Mesh", "Volume", "Fields"):
            require(
                isinstance(h.get(group, getlink=True), h5py.HardLink)
                and isinstance(h[group], h5py.Group),
                f"missing or nonlocal HDF5 group {group}",
            )

        def dataset(name):
            parent, key = name.split("/")
            require(
                isinstance(h[parent].get(key, getlink=True), h5py.HardLink),
                f"missing or nonlocal dataset {name}",
            )
            d = h[name]
            require(
                isinstance(d, h5py.Dataset)
                and not d.is_virtual
                and not d.external
                and d.dtype.kind in "fiu",
                f"expected local numeric data in {name}",
            )
            return d

        for key, shape in datasets.items():
            d = dataset(key)
            require(not shape or d.shape == shape, f"XDMF dimensions differ from HDF5 for {key}")

        def read(name):
            return dataset(name)[:]

        xyz = read("Mesh/coordinates")
        p = {n: read("Mesh/" + n) for n in ("mesh_node_id", "algebra_node_id", "owner")}
        for name in {velocity, pressure, "mesh_displacement", "displacement"}:
            if h["Fields"].get(name, getlink=True) is not None:
                p[name] = read("Fields/" + name)
        require(
            np.array_equal(p["algebra_node_id"], np.arange(len(xyz))),
            "HDF5 row order must follow algebra_node_id",
        )
        c = {n: read("Volume/" + n) for n in ("mesh_element_id", "physical_tag")}
        conn = read("Volume/connectivity")
        require(
            conn.shape == (int(topology.get("NumberOfElements", "-1")), 4)
            and conn.dtype.kind in "iu",
            "bad HDF5 Tet4 connectivity",
        )
    return _Raw(xyz, p, c, {10: (conn, np.arange(len(conn)))})


def _integers(name, data, count):
    require(
        data.shape == (count,)
        and data.dtype.kind in "iu"
        and (data.dtype.kind != "u" or np.all(data <= np.iinfo(np.int64).max)),
        f"expected {count} integral values for {name}",
    )
    return data.astype(np.int64, copy=False)


def _merge(models, velocity, pressure, parallel):
    schema = set(models[0].point)
    cells = set(models[0].cell)
    require(velocity in schema, f"missing three-component point velocity {velocity!r}")
    require(
        "displacement" not in schema or "mesh_displacement" in schema,
        "solid displacement detected, select fluid data",
    )
    require(
        all(m.point.keys() == schema and m.cell.keys() == cells for m in models),
        "MPI pieces have different field schemas",
    )
    has_ids = "mesh_node_id" in schema
    require(
        not parallel or (has_ids and "owner" in schema and "mesh_element_id" in cells),
        "MPI merge requires mesh_node_id, owner and mesh_element_id",
    )
    sizes = np.array([len(m.xyz) for m in models])
    xyz = np.concatenate([m.xyz for m in models]).astype(float, copy=False)
    n = len(xyz)
    require(xyz.shape == (n, 3) and n, "expected non-empty 3D points")
    point = {key: np.concatenate([m.point[key] for m in models]) for key in schema}
    require(all(len(a) == n for a in point.values()), "incorrect point field length")
    ids = _integers("mesh_node_id", point["mesh_node_id"], n) if has_ids else np.arange(n)
    if parallel:
        owners = _integers("owner", point["owner"], n)
        rank = np.repeat(np.arange(len(models)), sizes)
        take = np.flatnonzero(owners == rank)
        take = take[np.argsort(ids[take])]
    else:
        take = np.argsort(ids)
    keys = ids[take]
    index = np.searchsorted(keys, ids)
    require(
        len(keys)
        and np.all(keys[1:] > keys[:-1])
        and np.all(index < len(keys))
        and np.array_equal(keys[index], ids),
        "missing or duplicate node owner",
    )
    if parallel:
        for name, values in {"xyz": xyz, **point}.items():
            if name == "vtkGhostType":
                continue
            copies = values[take[index]]
            same = (
                np.array_equal(values, copies)
                if values.dtype.kind in "iu"
                else np.allclose(values, copies, rtol=1e-12, atol=1e-12)
            )
            require(same, f"inconsistent MPI copies of {name}")
    offset = 0
    groups = {}
    for m in models:
        count = sum(len(v[0]) for v in m.blocks.values())
        ids_local = _integers(
            "mesh_element_id", m.cell.get("mesh_element_id", np.arange(count)), count
        )
        tags = _integers("physical_tag", m.cell.get("physical_tag", np.zeros(count, int)), count)
        for k, (conn, slots) in m.blocks.items():
            require(np.all(conn >= 0) and np.all(conn < len(m.xyz)), "cell index out of range")
            groups.setdefault(k, []).append((index[offset + conn], ids_local[slots], tags[slots]))
        offset += len(m.xyz)
    require(groups, "no volume cells")
    blocks, cell_ids, cell_tags = {}, [], []
    active = np.zeros(len(keys), bool)
    for k, group in sorted(groups.items()):
        conn, element, tag = (np.concatenate(parts) for parts in zip(*group, strict=True))
        canonical = np.sort(conn, axis=1)
        require(
            np.all(np.diff(canonical, axis=1) > 0)
            and len(np.unique(canonical, axis=0)) == len(conn),
            "repeated node or duplicate cell",
        )
        active[conn] = True
        order = np.argsort(element)
        blocks[k] = conn[order]
        cell_ids.append(element[order])
        cell_tags.append(tag[order])
    element = np.concatenate(cell_ids)
    require(
        len(element) > 0 and len(np.unique(element)) == len(element),
        "empty volume or duplicate mesh_element_id",
    )
    compact = active.cumsum() - 1
    blocks = {k: compact[v] for k, v in blocks.items()}
    used = take[active]
    xyz = finite("coordinates", xyz[used])

    def field(key, shape):
        value = point[key]
        require(value.shape == shape and value.dtype.kind in "ifu", f"invalid field {key}")
        return finite(key, value[used].astype(float, copy=False))

    u = field(velocity, (n, 3))
    p = field(pressure, (n,)) if pressure in schema else None
    ale = "mesh_displacement" in schema
    ref = xyz - field("mesh_displacement", (n, 3)) if ale else xyz
    mesh = Mesh(
        finite("reference coordinates", ref),
        keys[active],
        blocks,
        element,
        np.concatenate(cell_tags),
        has_ids,
    )
    return Frame(mesh, xyz, u, p, ale, len(models), n)


def read_frame(source, *, velocity="velocity", pressure="pressure") -> Frame:
    path = Path(source).resolve(strict=True)
    require(path.suffix.lower() in (".vtu", ".pvtu", ".xdmf"), "expected one VTK or XDMF snapshot")
    require(
        velocity
        and pressure
        and velocity != pressure
        and all("/" not in k and "\\" not in k for k in (velocity, pressure)),
        "invalid field names",
    )
    try:
        if path.suffix.lower() == ".xdmf":
            models = [_xdmf(path, velocity, pressure)]
        else:
            models = [_vtu(file, velocity, pressure) for file in pieces(path)]
        return _merge(models, velocity, pressure, path.suffix.lower() == ".pvtu")
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
