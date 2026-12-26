"""Open EONPost outputs with ParaView's own Python interpreter.

pvpython scripts/verify_paraview.py out/demo/analysis
Limited to Tet4 for exact agreement of integration methods.
"""

import argparse
import json
import math
from pathlib import Path

from paraview import servermanager
from paraview.simple import Delete, GetParaViewVersion, IntegrateVariables, OpenDataFile


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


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
    for name, steps in (
        ("flow", summary["frames"]),
        ("phase", summary.get("sampling", {}).get("phases")),
        ("reconstruction", summary.get("sampling", {}).get("count")),
    ):
        if (folder / name / (name + ".pvd")).exists():
            Delete(dataset(f"{name}/{name}.pvd", steps=steps))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="+")
    for root in parser.parse_args().folder:
        print(json.dumps(verify(root), ensure_ascii=False, allow_nan=False, indent=2))
