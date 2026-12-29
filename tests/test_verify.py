"""Check the negative path as well as the accuracy of the independent readback."""

import json

import numpy as np
import pytest
import pyvista as pv

from eonpost.cli import main
from eonpost.demo import generate
from eonpost.output import Collection, save_grid
from eonpost.reader import entries
from eonpost.verify import verify
from eonpost.workflow import Options, run


@pytest.fixture
def result(tmp_path):
    case = tmp_path / "in"
    truth = generate(case, radial=3, axial=4, phases=8)
    path = case / truth["source"]
    target = tmp_path / "out"
    run(
        path,
        target,
        Options(
            report=False,
            verify=True,
            dmd=6,
            spod=16,
            period=0.8,
            wall_faces=(case / "wall_faces.csv",),
            viscosity=0.0035,
        ),
    )
    return path, target


def test_verify_source_and_export_only(result, capsys):
    path, target = result
    summary = (target / "summary.json").read_bytes()
    assert main(["verify", str(target)]) == 0
    exports = json.loads(capsys.readouterr().out)
    assert exports["comparison"] == "exports only"
    assert "velocity_mean_defect_m_s" not in exports
    assert main(["verify", str(target), "--against", str(path)]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["frames_read_back"] == 33 and checked["statistical_samples"] == 32
    assert checked["velocity_mean_defect_m_s"] < 1e-13
    assert checked["pressure_mean_defect_Pa"] < 1e-9
    assert checked["dmd_fit_relative_error"] == pytest.approx(
        json.loads(summary)["dmd"]["fit_relative_error"]
    )
    assert summary == (target / "summary.json").read_bytes()


@pytest.mark.parametrize(
    "file,column,expected",
    [
        ("pod_coefficients.csv", "a_001", "pod_001 CSV"),
        ("pod_energy.csv", "cumulative_fraction", "POD cumulative"),
        ("coefficient_psd.csv", "a_001", "Welch"),
        ("dmd.csv", "coefficient_rms_m5_2_s", "DMD coefficient RMS"),
        ("cycles.csv", "through_s", "cycle times"),
        ("phases.csv", "weight", "phase weights"),
        ("wall.csv", "TAWSS_Pa", "wall.csv TAWSS"),
        ("energy.csv", "total_k_m2_s2", "time integral"),
        ("spod.csv", "trace_m5_s2_Hz", "SPOD trace"),
        ("dmd.csv", "frequency_Hz", "dmd.csv frequency"),
        ("phases.csv", "late_residual_k_m2_s2", "phase integral late"),
    ],
)
def test_inconsistent_tables_fail_closed(result, file, column, expected, capsys):
    _, target = result
    p = target / file
    lines = p.read_text().splitlines()
    fields = lines[1].split(",")
    fields[lines[0].split(",").index(column)] = "17.75"
    lines[1] = ",".join(fields)
    p.write_text("\n".join(lines) + "\n")
    assert main(["verify", str(target)]) == 2
    console = capsys.readouterr()
    assert expected in console.err and not console.out


def test_changed_observations_are_detected(result):
    path, target = result
    item = entries(path)[3].path
    data = pv.read(item)
    data.point_data["velocity"][:, 1] += 0.01
    save_grid(item, data)
    assert verify(target)["comparison"] == "exports only"
    with pytest.raises(ValueError, match="kinetic integral"):
        verify(target, against=path)


def test_tampered_npz_is_rejected(result, capsys):
    _, target = result
    p = target / "dmd.npz"
    with np.load(p, allow_pickle=False) as m:
        arrays = dict(m)
    arrays["coefficients"][2, 0] += 1
    np.savez_compressed(p, **arrays)
    with pytest.raises(ValueError, match="recurrence"):
        verify(target)
    p.write_bytes(b"PK\x03\x04corrupt")
    assert main(["verify", str(target)]) == 2
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("source", ["flow", "reconstruction"])
def test_recompute_from_exported_series_without_originals(tmp_path, swirl, source):
    series = Collection(tmp_path, "input")
    for j, t in enumerate([0.0, 0.13, 0.55, 0.60, 0.71, 1.37]):
        grid = swirl.grid()
        grid.point_data["velocity"] = swirl.velocity + j**2 * 0.001
        series.add(t, grid)
    series.close()
    target = tmp_path / "result"
    run(
        series.path,
        target,
        Options(
            report=False,
            series=source == "flow",
            reconstruct=source == "reconstruction",
            lumped=True,
        ),
    )
    checks = verify(target)
    assert checks["comparison"] == source
    assert checks["pod_relative_reconstruction_error"] < 1e-12


def test_failed_prepublication_check_is_atomic(tmp_path, swirl, monkeypatch):
    import eonpost.verify

    def fail(*args, **kwargs):
        raise ValueError("mismatch in readback")

    monkeypatch.setattr(eonpost.verify, "verify", fail)
    src = tmp_path / "case.vtu"
    save_grid(src, swirl.grid())
    with pytest.raises(ValueError, match="mismatch"):
        run(src, tmp_path / "result", Options(verify=True))
    assert not (tmp_path / "result").exists() and not list(tmp_path.glob(".eonpost-*"))


def test_invalid_intensity_mask_and_anisotropy(result):
    _, target = result
    path = target / "analysis.vtu"
    a = pv.read(path)
    mask = a["residual_intensity_valid"]
    mask[0] = 1 - mask[0]
    save_grid(path, a)
    with pytest.raises(ValueError, match="intensity mask"):
        verify(target)
    mask[0] = 1 - mask[0]
    a["total_barycentric"][np.argmax(a["total_k_m2_s2"])] = [-0.1, 0.5, 0.6]
    save_grid(path, a)
    with pytest.raises(ValueError, match="barycentric"):
        verify(target)


def test_mixed_grid_and_missing_input_ids(tmp_path):
    series = Collection(tmp_path, "hex")
    for i, t in enumerate([0.0, 0.1, 0.3]):
        grid = pv.UnstructuredGrid(
            {12: np.arange(8).reshape(1, -1)},
            np.array(
                [
                    [0.0, 0, 0],
                    [1, 0, 0],
                    [1, 1, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [1, 0, 1],
                    [1, 1, 1],
                    [0, 1, 1],
                ]
            ),
        )
        grid.point_data["velocity"] = grid.points * (i + 1)
        grid.point_data["pressure"] = grid.points[:, 0] + 2
        series.add(t, grid)
    series.close()
    out = run(
        series.path, tmp_path / "verified", Options(report=False, verify=True, reference_speed=0.5)
    )
    assert out["verification"]["frames_read_back"] == 3
    assert out["mesh"]["node_identity"] == "input_order"
    assert out["last_frame"]["mean_pressure_Pa"] == pytest.approx(2.5)


@pytest.mark.parametrize(
    "field,pattern",
    [
        ("total_barycentric", "barycentric"),
        ("total_rms_m_s", "RMS"),
        ("pod_001_rms_m_s", "pod_001"),
        ("spod_001_amplitude", "spod_001"),
        ("dmd_001_amplitude", "dmd_001"),
    ],
)
def test_changed_display_fields_are_detected(result, field, pattern):
    _, target = result
    path = target / "analysis.vtu"
    a = pv.read(path)
    if field.endswith("barycentric"):
        # The sum and bounds still pass for an incorrect isotropic label.
        a[field][np.argmax(a["total_k_m2_s2"])] = [0, 0, 1]
    elif field == "total_rms_m_s":
        a[field][:] *= -1
    else:
        a[field][0] += 1
    save_grid(path, a)
    with pytest.raises(ValueError, match=pattern):
        verify(target)


@pytest.mark.parametrize("series", ["flow", "phase", "reconstruction"])
def test_wrong_vtu_time_in_collection_is_detected(tmp_path, swirl, series):
    src = Collection(tmp_path, "input")
    for i in range(5):
        g = swirl.grid()
        g.point_data["velocity"] = swirl.velocity + 0.01 * i
        src.add(i, g)
    src.close()
    out = tmp_path / "out"
    run(
        src.path,
        out,
        Options(period=2, report=False, series=True, phase_fields=True, reconstruct=True),
    )
    path = entries(out / series / f"{series}.pvd")[1].path
    grid = pv.read(path)
    grid.field_data["TimeValue"] = [17.0]
    save_grid(path, grid)
    with pytest.raises(ValueError, match="timestamp"):
        verify(out, against=src.path)
