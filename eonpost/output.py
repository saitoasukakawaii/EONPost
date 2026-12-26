"""Atomic publication of machine-readable and EONStudio results."""

import csv
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter, vtkXMLUnstructuredGridWriter

from .model import finite, require


@contextmanager
def destination(path):
    path = Path(path).absolute()
    require(
        not path.is_symlink() and (not path.exists() or path.is_dir() and not any(path.iterdir())),
        f"refusing to overwrite existing output: {path}",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".eonpost-") as temp:
        yield Path(temp)
        os.rename(temp, path)


def dump(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def table(path, rows, columns=None):
    iterator = iter(rows)
    first = next(iterator, None)
    if first is None and not columns:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or first.keys(), lineterminator="\n")
        writer.writeheader()
        if first is not None:
            writer.writerow(first)
        writer.writerows(iterator)


def add_fields(grid, fields):
    for key, v in fields.items():
        grid.point_data[key] = v.reshape(-1, 9) if v.ndim == 3 else v
    return grid


def save_grid(path, grid):
    """Use VTK XML with compression and appended binary data."""
    require(path.suffix in (".vtu", ".vtp"), "expected VTU or VTP extension")
    writer = vtkXMLPolyDataWriter() if path.suffix == ".vtp" else vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(grid)
    writer.SetDataModeToAppended()
    writer.SetCompressorTypeToZLib()
    writer.SetHeaderTypeToUInt64()
    require(
        writer.Write() == 1 and writer.GetErrorCode() == 0 and path.stat().st_size > 0,
        f"VTK could not write {path.name}",
    )


class Collection:
    """Each collection occupies one directory and references neighbors only."""

    def __init__(self, root, name):
        self.folder = root / name
        self.folder.mkdir()
        self.path = self.folder / (name + ".pvd")
        self.root = ET.Element(
            "VTKFile", type="Collection", version="0.1", byte_order="LittleEndian"
        )
        self.index = ET.SubElement(self.root, "Collection")

    def add(self, time, grid):
        file = f"frame_{len(self.index):06d}.vtu"
        grid.field_data["TimeValue"] = np.array([time], dtype=float)
        save_grid(self.folder / file, grid)
        ET.SubElement(
            self.index, "DataSet", timestep=format(time, ".17g"), group="", part="0", file=file
        )

    def close(self):
        ET.indent(self.root)
        ET.ElementTree(self.root).write(self.path, encoding="UTF-8", xml_declaration=True)


def _triangles(grid):
    import pyvista as pv
    from vtkmodules.vtkFiltersGeometry import vtkDataSetSurfaceFilter

    extractor = vtkDataSetSurfaceFilter()
    extractor.SetInputData(grid)
    extractor.Update()
    return pv.wrap(extractor.GetOutput()).triangulate()


def studio(root, grid, fields, metrics):
    """Export one scalar-attribute view using EONStudio's v1 binary contract."""
    require(3 <= grid.n_points <= 2_000_000, "EONStudio v1 supports up to 2,000,000 nodes")
    require(1 <= len(fields) <= 512, "EONStudio supports 1 to 512 displayed scalars")
    root.mkdir()
    xyz = np.asarray(grid.points, dtype="<f8")
    xyz.tofile(root / "xyz.bin")
    model = grid.copy(deep=False)
    model.point_data["_point_index"] = np.arange(grid.n_points)

    def shell(data, filename):
        surface = _triangles(data)
        conn = surface.faces.reshape(-1, 4)[:, 1:]
        require(len(conn) > 0, "empty exterior")
        tri = surface.point_data["_point_index"][conn]
        require(tri.max() < len(xyz) and tri.min() >= 0, "bad EONStudio triangle indices")
        np.asarray(tri, dtype="<u4").tofile(root / filename)

    shell(model, "outer.bin")
    # Studio v1 represents only original vertices. The cut removes complete
    # cells by centroid, while the VTK slice command interpolates the plane.
    axis = np.ptp(xyz, axis=0).argmin()
    half = model.cell_centers().points[:, axis] < model.center[axis]
    cut = bool(half.any() and not half.all())
    if cut:
        shell(model.extract_cells(half), "cut.bin")
    limits = {}
    for i, (label, v) in enumerate(fields.items()):
        require(v.shape == (len(xyz),), "expected one scalar per node")
        finite(label, np.asarray(v, dtype="<f8")).tofile(root / f"field{i}.bin")
        limits[label] = [float(v.min()), float(v.max())]
    dump(
        root / "result.eonview",
        dict(
            version=1,
            module="sim",
            count=len(xyz),
            fields=list(fields),
            metrics=metrics,
            cut=cut,
            bounds=[xyz.min(axis=0).tolist(), xyz.max(axis=0).tolist()],
            ranges=limits,
            domainRanges={"fluid": limits},
        ),
    )


def modal_files(root, analysis, stats, pod):
    count = len(pod.modes)
    cumulative = np.cumsum(pod.fractions)
    columns = ["mode", "eigenvalue_m5_s2", "energy_fraction", "cumulative_fraction", "exported"]
    table(
        root / "pod_energy.csv",
        (
            dict(
                zip(
                    columns,
                    [j + 1, lam, pod.fractions[j], min(1.0, cumulative[j]), int(j < count)],
                    strict=True,
                )
            )
            for j, lam in enumerate(pod.eigenvalues)
        ),
        columns,
    )
    names = [f"a_{j + 1:03d}" for j in range(count)]
    table(
        root / "pod_coefficients.csv",
        (
            dict(
                time_s=t,
                weight=pod.plan.weights[j],
                **dict(zip(names, pod.coefficients[j], strict=True)),
            )
            for j, t in enumerate(pod.plan.times)
        ),
    )
    for j, mode in enumerate(pod.modes):
        analysis.point_data[f"pod_{j + 1:03d}"] = mode
        analysis.point_data[f"pod_{j + 1:03d}_rms_m_s"] = np.linalg.norm(mode, axis=1) * np.sqrt(
            pod.eigenvalues[j]
        )
    np.savez_compressed(
        root / "pod.npz",
        node_ids=analysis.point_data["mesh_node_id"],
        times_s=pod.plan.times,
        weights=pod.plan.weights,
        center=pod.center,
        phases=pod.plan.phases,
        modes=pod.modes,
        coefficients=pod.coefficients,
        eigenvalues=pod.eigenvalues,
        mean_velocity_m_s=stats["mean_velocity_m_s"],
    )


def spectral_files(root, analysis, spectrum, pod=None):
    labels = [f"lambda_{i + 1:03d}" for i in range(spectrum.blocks)]
    table(
        root / "spod.csv",
        (
            dict(
                frequency_Hz=f,
                trace_m5_s2_Hz=float(p.sum()),
                **dict(zip(labels, p, strict=True)),
            )
            for f, p in zip(spectrum.frequency, spectrum.eigenvalues, strict=True)
        ),
    )
    for j, mode in enumerate(spectrum.modes):
        key = f"spod_{j + 1:03d}"
        analysis.point_data[key + "_real"] = np.ascontiguousarray(mode.real)
        analysis.point_data[key + "_imag"] = np.ascontiguousarray(mode.imag)
        analysis.point_data[key + "_amplitude"] = np.linalg.norm(mode, axis=1)
    analysis.field_data["SPOD_frequency_Hz"] = [spectrum.frequency[spectrum.selected]]
    if pod is not None and len(pod.modes):
        names = [f"a_{j + 1:03d}" for j in range(len(pod.modes))]
        from .spectra import coefficient_spectra

        f, density = coefficient_spectra(pod.coefficients, pod.plan, spectrum.length)
        table(
            root / "coefficient_psd.csv",
            (
                dict(frequency_Hz=v, **dict(zip(names, p, strict=True)))
                for v, p in zip(f, density, strict=True)
            ),
        )


def dmd_files(root, grid, stats, model):
    """Keep complex conjugate pairs and signed frequencies together."""
    columns = [
        "mode",
        "eigenvalue_real",
        "eigenvalue_imag",
        "modulus",
        "frequency_Hz",
        "growth_s_inv",
        "coefficient_rms_m5_2_s",
        "eigen_residual",
    ]
    table(root / "dmd.csv", model.rows(), columns)
    for j, mode in enumerate(model.modes):
        key = f"dmd_{j + 1:03d}"
        grid.point_data[key + "_real"] = np.ascontiguousarray(mode.real)
        grid.point_data[key + "_imag"] = np.ascontiguousarray(mode.imag)
        grid.point_data[key + "_amplitude"] = np.linalg.norm(mode, axis=1)
    if len(model.modes):
        grid.field_data["DMD_frequency_Hz"] = model.frequencies
        grid.field_data["DMD_growth_s_inv"] = model.growth
    np.savez_compressed(
        root / "dmd.npz",
        delays=model.delays,
        node_ids=grid.point_data["mesh_node_id"],
        times_s=model.plan.times,
        center=model.center,
        phases=model.plan.phases,
        eigenvalues=model.eigenvalues,
        modes=model.modes,
        coefficients=model.coefficients,
        frequency_Hz=model.frequencies,
        growth_s_inv=model.growth,
        mean_velocity_m_s=stats["mean_velocity_m_s"],
    )
