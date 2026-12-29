"""Open EONPost outputs with ParaView's own Python interpreter.

pvpython scripts/verify_paraview.py out/demo/analysis
Limited to Tet4 for exact agreement of integration methods.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from paraview import servermanager
from paraview.simple import (
    Delete,
    GetParaViewVersion,
    IntegrateVariables,
    OpenDataFile,
    TemporalStatistics,
)


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def temporal(folder, series, summary):
    """ParaView weights every loaded time step equally, including endpoints."""
    with (folder / "energy.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = list(series.TimestepValues)
    plan = summary["sampling"]
    ensure(
        len(rows) == plan["count"] and len(times) == len(rows) + int(plan["duplicate_end"]),
        "inconsistent statistical sample count",
    )
    ensure([float(r["time_s"]) for r in rows] == times[: len(rows)], "temporal sample times differ")
    if plan["duplicate_end"]:
        return dict(status="skipped", reason="flow includes a repeated phase endpoint")
    if not all(math.isclose(float(r["weight"]) * len(rows), 1.0, rel_tol=1e-11) for r in rows):
        return dict(status="skipped", reason="time weights are not uniform")
    stat = TemporalStatistics(Input=series)
    stat.UpdatePipeline()
    calculated = servermanager.Fetch(stat)
    source = OpenDataFile(str(folder / "analysis.vtu"))
    source.UpdatePipeline()
    reference = servermanager.Fetch(source)
    n = reference.GetNumberOfPoints()
    ensure(calculated.GetNumberOfPoints() == n, "temporal point count differs")
    measured = calculated.GetPointData()
    fields = reference.GetPointData()
    results = dict(status="verified", samples=len(rows), nodes=n, compared=0, absolute_errors={})

    def array(attributes, name, width):
        a = attributes.GetArray(name)
        ensure(
            a is not None and a.GetNumberOfTuples() == n and a.GetNumberOfComponents() == width,
            f"missing or malformed temporal array {name}",
        )
        return a

    ids = array(fields, "mesh_node_id", 1)
    low = array(measured, "mesh_node_id_minimum", 1)
    high = array(measured, "mesh_node_id_maximum", 1)
    ensure(
        all(low.GetValue(i) == ids.GetValue(i) == high.GetValue(i) for i in range(n)),
        "node identities change across flow frames",
    )

    def compare(name, width, values, roundoff=0.0):
        target = array(fields, name, width)
        error = scale = 0.0
        for i in range(n):
            for actual, expected in zip(values(i), target.GetTuple(i), strict=True):
                ensure(math.isfinite(actual) and math.isfinite(expected), f"non-finite {name}")
                scale = max(scale, abs(expected))
                error = max(error, abs(actual - expected))
        ensure(error <= 1e-10 * scale + roundoff, f"temporal {name} differs by {error:.6g}")
        results["compared"] += n * width
        results["absolute_errors"][name] = error
        return scale

    u = compare("mean_velocity_m_s", 3, array(measured, "velocity_average", 3).GetTuple)
    rms = array(measured, "velocity_stddev", 3)
    r = compare("total_rms_m_s", 3, rms.GetTuple, 1e-13 * u)
    compare(
        "total_k_m2_s2",
        1,
        lambda i: (0.5 * sum(x * x for x in rms.GetTuple(i)),),
        1e-12 * u * (r + 1e-13 * u),
    )
    if summary["mesh"]["pressure"]:
        p = compare("mean_pressure_Pa", 1, array(measured, "pressure_average", 1).GetTuple)
        compare(
            "total_pressure_rms_Pa", 1, array(measured, "pressure_stddev", 1).GetTuple, 1e-13 * p
        )
    Delete(source)
    Delete(stat)
    return results


def probes(folder, series, summary):
    """Compare probe values using explicit barycentric coordinates in current Tet4 cells."""
    import numpy as np
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkDataObject

    points = np.asarray(summary["options"]["probes"], dtype=float)
    pressure = summary["mesh"]["pressure"]
    with (folder / "probes.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = list(series.TimestepValues)
    ensure(len(rows) == len(times) * len(points), "bad probe record count")
    observed = 0
    errors = {}

    def compare(name, value, key):
        expected = float(row[name])
        ensure(
            math.isfinite(expected) and math.isclose(expected, value, rel_tol=2e-10, abs_tol=1e-12),
            f"probe {j + 1} at {t} s: {name} differs",
        )
        errors[key] = max(errors.get(key, 0.0), abs(float(value) - expected))

    for i, t in enumerate(times):
        series.UpdatePipeline(time=t)
        data = servermanager.Fetch(series)
        ensure(
            data.GetInformation().Get(vtkDataObject.DATA_TIME_STEP()) == t, "unexpected probe time"
        )
        cells = data.GetCells()
        ensure(
            data.IsHomogeneous() and data.GetCellType(0) == 10, "probe reference needs only Tet4"
        )
        tet = vtk_to_numpy(cells.GetConnectivityArray()).reshape(-1, 4)
        xyz = vtk_to_numpy(data.GetPoints().GetData())
        fields = data.GetPointData()
        u = vtk_to_numpy(fields.GetArray("velocity"))
        if pressure:
            p = vtk_to_numpy(fields.GetArray("pressure"))
        # A small candidate set removes any dependency on vtkProbeFilter's
        # inside/outside tolerance and on the ordering of neighboring cells.
        lower, upper = xyz[tet].min(axis=1), xyz[tet].max(axis=1)
        for j, point in enumerate(points):
            row = rows[i * len(points) + j]
            ensure(
                int(row["probe"]) == j + 1 and float(row["time_s"]) == t, "probe ordering differs"
            )
            ensure(
                np.array_equal([float(row[k + "_m"]) for k in "xyz"], point),
                "probe position differs",
            )
            candidates = tet[np.all((lower <= point) & (point <= upper), axis=1)]
            valid = []
            if len(candidates):
                x = xyz[candidates]
                matrix = (x[:, 1:] - x[:, :1]).transpose(0, 2, 1)
                v = np.linalg.solve(matrix, (point - x[:, 0])[:, :, None])[:, :, 0]
                weights = np.column_stack((1 - v.sum(axis=1), v))
                valid = np.flatnonzero(np.min(weights, axis=1) >= -128 * np.finfo(float).eps)
            ensure(
                int(row["valid"]) == int(bool(len(valid))),
                f"probe {j + 1} coverage differs at {t} s",
            )
            if not len(valid):
                ensure(
                    all(
                        row[k] == ""
                        for k in (
                            "speed_m_s",
                            "pressure_Pa",
                            "velocity_x_m_s",
                            "velocity_y_m_s",
                            "velocity_z_m_s",
                        )
                    ),
                    "invalid probe values must be blank",
                )
                continue
            k = valid[0]
            nodes = candidates[k]
            velocity = weights[k] @ u[nodes]
            for name, value in zip("xyz", velocity, strict=True):
                compare("velocity_" + name + "_m_s", value, "velocity_m_s")
            compare("speed_m_s", np.linalg.norm(velocity), "speed_m_s")
            if pressure:
                compare("pressure_Pa", weights[k] @ p[nodes], "pressure_Pa")
            else:
                ensure(not row["pressure_Pa"], "unexpected probe pressure")
            observed += 1
    return dict(
        records=len(rows),
        valid=observed,
        compared=observed * (4 + int(pressure)),
        absolute_errors=errors,
    )


def verify(root):
    folder = root.resolve(strict=True)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    mesh = summary["mesh"]
    ensure(set(mesh["cells_by_vtk_type"]) == {"10"}, "use a Tet4 case")
    output = {"paraview": str(GetParaViewVersion()), "datasets": {}, "absolute_errors": {}}

    def check(key, x, y):
        ensure(
            math.isfinite(x) and math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-17),
            f"{key} differs: ParaView {x!r}, EONPost {y!r}",
        )
        output["absolute_errors"][key] = abs(x - y)

    def integral(source):
        filt = IntegrateVariables(Input=source)
        filt.UpdatePipeline()
        data = servermanager.Fetch(filt)
        ensure(data.GetNumberOfCells() == 1, "unexpected output of IntegrateVariables")
        Delete(filt)
        return data

    def scalar(attrs, name):
        a = attrs.GetArray(name)
        ensure(a is not None and a.GetNumberOfComponents() == 1, f"missing scalar {name}")
        return a.GetTuple1(0)

    def dataset(name, *, steps=None, wall=False):
        source = OpenDataFile(str(folder / name))
        ensure(source is not None, f"unreadable {name}")
        source.UpdatePipeline()
        if steps is not None:
            times = list(source.TimestepValues)
            ensure(len(times) == steps, f"bad time count in {name}")
            source.UpdatePipeline(time=times[-1])
        info = source.GetDataInformation()
        n = info.GetNumberOfPoints()
        e = info.GetNumberOfCells()
        if wall:
            ensure(e == summary["wall"]["faces"], "wall triangle count differs")
        else:
            ensure(n == mesh["active_nodes"] and e == mesh["cells"], f"wrong mesh for {name}")
        output["datasets"][name] = dict(points=n, cells=e, frames=steps or 1)
        return source

    source = dataset("instantaneous.vtu")
    state = integral(source)
    final = summary["last_frame"]
    c = state.GetCellData()
    v = scalar(c, "Volume")
    check("volume_m3", v, final["volume_m3"])
    if mesh["pressure"]:
        check(
            "mean_pressure_Pa",
            scalar(state.GetPointData(), "pressure") / v,
            final["mean_pressure_Pa"],
        )
    check("kinetic_integral_m5_s2", scalar(c, "kinetic_m2_s2"), final["kinetic_integral_m5_s2"])
    check("H_absolute_m4_s2", scalar(c, "absolute_helicity_m_s2"), final["H_absolute_m4_s2"])
    Delete(source)
    if "sampling" in summary:
        analysis = dataset("analysis.vtu")
        state = integral(analysis)
        v0 = scalar(state.GetCellData(), "Volume")
        check("reference_volume_m3", v0, mesh["reference_volume_m3"])
        if "reference_budget" in summary:
            key = "reference_k_m2_s2"
            check(key, scalar(state.GetCellData(), key) / v0, summary["reference_budget"][key])
        if summary.get("pod", {}).get("retained_modes"):
            ensure(
                analysis.GetPointDataInformation().GetArray("pod_001").GetNumberOfComponents() == 3,
                "missing vector mode",
            )
        Delete(analysis)
    if "wall" in summary:
        Delete(dataset("wall.vtp", wall=True))
    for name, flag, steps in (
        ("flow", "series", summary["frames"]),
        ("phase", "phase_fields", summary.get("sampling", {}).get("phases")),
        ("reconstruction", "reconstruct", summary.get("sampling", {}).get("count")),
    ):
        if summary["options"][flag]:
            path = f"{name}/{name}.pvd"
            ensure((folder / path).is_file(), f"missing {path}")
            series = dataset(path, steps=steps)
            if name == "flow" and "sampling" in summary:
                output["temporal"] = temporal(folder, series, summary)
                if summary["options"].get("probes"):
                    output["probes"] = probes(folder, series, summary)
            Delete(series)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="+")
    reports = [verify(root) for root in parser.parse_args().folder]
    print(
        json.dumps(
            reports[0] if len(reports) == 1 else reports,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )
