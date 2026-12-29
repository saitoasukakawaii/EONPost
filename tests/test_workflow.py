"""End-to-end cases covering the public API, CLI, and exported arrays."""

import csv
import json
from dataclasses import replace

import numpy as np
import pytest
import pyvista as pv

from eonpost.cli import main
from eonpost.demo import generate
from eonpost.output import Collection, save_grid
from eonpost.reader import entries
from eonpost.workflow import Options, inspect, run


def payload(folder):
    html = (folder / "report.html").read_text(encoding="utf-8")
    start = '<script type="application/json" id="records">'
    assert "%%" not in html and "<script src=" not in html
    return json.loads(html.split(start)[1].split("</script>")[0])


def get_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_phase_end_to_end(tmp_path, capsys):
    case = tmp_path / "pulse"
    truth = generate(case, radial=3, axial=4, phases=8)
    src = case / truth["source"]
    out = tmp_path / "result"
    assert main(["inspect", str(src), "--all"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["inspected_frames"] == 33 and info["mesh"]["cells"] == truth["cells"]
    args = [
        "analyze",
        str(src),
        "-o",
        str(out),
        "--period",
        "0.8",
        "--center",
        "phase",
        "--density",
        "1060",
        "--viscosity",
        "0.0035",
        "--budget",
        "--modes",
        "3",
        "--spod",
        "16",
        "--frequency",
        "0.625",
        "--phase-fields",
        "--series",
        "--reconstruct",
        "--verify",
        "--vascular-map",
        str(case / "vascular.map"),
        "--wall-faces",
        str(case / "wall_faces.csv"),
        "--wall-start",
        "2.4",
        "--probe",
        "-9",
        "-9",
        "-9",
        "--studio",
        "--progress",
    ]
    assert main(args) == 0
    console = capsys.readouterr()
    assert "1.000" in console.err
    report = json.loads((out / "summary.json").read_text())
    assert json.loads(console.out)["pod"] == report["pod"]
    assert (
        payload(out)["summary"] == report and str(tmp_path) not in (out / "report.html").read_text()
    )
    assert report["sampling"]["duplicate_end"] and report["sampling"]["count"] == 32
    assert report["verification"]["frames_read_back"] == 33
    assert report["verification"]["comparison"] == "input"
    windows = report["fluctuations"]["equal_windows"]
    assert windows["cycles_each"] == 2
    np.testing.assert_allclose(windows["early_s"], [0, 1.5])
    np.testing.assert_allclose(windows["late_s"], [1.6, 3.1])
    assert windows["early_residual_k_m2_s2"] == pytest.approx(windows["late_residual_k_m2_s2"])
    assert report["pod"]["rank"] == truth["phase_residual_rank"] and report["spod"]["blocks"] == 3
    assert report["spod"]["selected_frequency_Hz"] == pytest.approx(0.625)
    assert report["wall"]["faces"] == 2 * 4 * 3 * 4
    assert len(get_csv(out / "sections.csv")) == 3 * 33
    assert len(get_csv(out / "regions.csv")) == 33
    assert all(r["valid"] == "0" and r["speed_m_s"] == "" for r in get_csv(out / "probes.csv"))
    assert len(entries(out / "phase/phase.pvd")) == 8
    assert len(entries(out / "flow/flow.pvd")) == 33
    r = entries(out / "reconstruction/reconstruction.pvd")
    assert len(r) == 32
    base = np.load(out / "phase_mean.npy", allow_pickle=False)
    with np.load(out / "pod.npz", allow_pickle=False) as a:
        assert str(a["center"]) == "phase" and len(a["weights"]) == 32
        assert a["modes"].shape == (1, truth["nodes"], 3)
        for i in range(len(r)):
            grid = pv.read(r[i].path)
            recovered = base[i % 8] + np.einsum("k,kni->ni", a["coefficients"][i], a["modes"])
            np.testing.assert_allclose(grid["velocity"], recovered, atol=3e-15)
            np.testing.assert_allclose(grid["reconstructed_velocity_m_s"], recovered, atol=3e-15)
            assert grid["residual_speed_m_s"].max() < 3e-15
    analysis = pv.read(out / "analysis.vtu")
    assert "reference_dissipation_m2_s3" in analysis.cell_data
    assert "spod_001_imag" in analysis.point_data
    studio = json.loads((out / "studio/result.eonview").read_text())
    assert studio["count"] == truth["nodes"] and "POD 1" in " ".join(studio["fields"])
    assert main(args) == 2
    assert "overwrite" in capsys.readouterr().err
    assert json.loads((out / "summary.json").read_text()) == report


def test_demo_cli(tmp_path, monkeypatch, capsys):
    import eonpost.demo

    monkeypatch.setattr(
        eonpost.demo, "generate", lambda path: generate(path, radial=3, axial=4, phases=8)
    )
    out = tmp_path / "demonstration"
    assert main(["demo", "-o", str(out)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["case"]["pod_rank"] == result["pod"]["rank"] == 3
    assert result["pod"]["relative_reconstruction_error"] < 1e-13
    assert result["pod_holdout"]["test_relative_error"] < 1e-12
    q = payload(out / "analysis")
    assert len(q["charts"]["pod_holdout_ranks"]) == 4
    assert len(q["charts"]["pod_holdout"]) == 8
    assert len(q["charts"]["probes"]) == 2
    first = q["charts"]["probes"][0]
    assert len(first["history"]) == 33 and first["stats"]["samples"] == 32
    assert len(first["spectrum"]["total"]) == 9
    assert q["summary"]["verification"]["probe_observations"] == 66
    assert q["summary"]["spod"]["selected_frequency_Hz"] == pytest.approx(1.25)
    assert len(q["charts"]["sections"]) == 3 and len(q["charts"]["coefficients"]) == 3


def test_single_frame_missing_pressure_safe_title(tmp_path, swirl):
    src = tmp_path / "input.vtu"
    grid = replace(swirl, pressure=None).grid()
    save_grid(src, grid)
    title = '弯管 </script><em id="unexpected"> & 🚀'
    out = tmp_path / "single"
    summary = run(src, out, Options(studio=True, name=title, verify=True))
    assert summary["verification"]["frames_read_back"] == 1
    assert "sampling" not in summary and not summary["mesh"]["pressure"]
    assert "analysis.vtu" not in {f.name for f in out.iterdir()}
    assert "pressure" not in pv.read(out / "instantaneous.vtu").point_data
    assert title not in (out / "report.html").read_text()
    assert payload(out)["summary"]["name"] == title
    assert (
        main(
            [
                "extract",
                str(src),
                "slice",
                "--normal",
                "0",
                "0",
                "1",
                "--origin",
                "0",
                "0",
                ".5",
                "-o",
                str(tmp_path / "slice"),
            ]
        )
        == 0
    )
    query = json.loads((tmp_path / "slice/query.json").read_text())
    assert query["result"]["Q_spatial_m3_s"] == pytest.approx(0.25)


def test_partial_job_is_rolled_back(tmp_path, swirl):
    out = Collection(tmp_path, "bad")
    out.add(0.1, swirl.grid())
    bad = swirl.grid()
    bad.points = bad.points + 0.2
    out.add(0.2, bad)
    out.close()
    final = tmp_path / "result"
    with pytest.raises(ValueError, match="reference"):
        run(out.path, final, Options(series=True, report=False))
    assert not final.exists() and not list(tmp_path.glob(".eonpost-*"))
    with pytest.raises(ValueError, match="reference"):
        inspect(out.path, check_all=True)


def test_constant_field_is_rank_zero(tmp_path, swirl):
    out = Collection(tmp_path, "constant")
    for t in range(8):
        out.add(t, swirl.grid())
    out.close()
    final = tmp_path / "result"
    final.mkdir()
    report = run(
        out.path, final, Options(reconstruct=True, spod=4, dmd=2, dmd_center="time", verify=True)
    )
    assert report["dmd"]["retained_modes"] == 0
    assert report["pod"]["retained_modes"] == report["spod"]["retained_modes"] == 0
    assert report["pod"]["first_fraction"] is None
    assert not get_csv(final / "pod_energy.csv")
    assert not payload(final)["charts"]["fractions"]
    assert (
        pv.read(entries(final / "reconstruction/reconstruction.pvd")[0].path)[
            "residual_speed_m_s"
        ].max()
        == 0
    )
    summary = run(out.path, tmp_path / "stats", Options(modes=0, report=False, verify=True))
    assert "pod" not in summary and not (tmp_path / "stats/report.html").exists()
    assert summary["fluctuations"]["total_k_m2_s2"] == 0


@pytest.mark.parametrize(
    "options",
    [
        dict(viscosity=0.0),
        dict(reference_speed=-5.0),
        dict(phase_fields=True),
        dict(spod=4),
        dict(modes=0, reconstruct=True),
        dict(wall_start=1.0),
        dict(probes=[(1, np.nan, 0)]),
        dict(tile_mb=-1.0),
        dict(center="phase"),
        dict(frequency=0.2),
    ],
)
def test_invalid_options_fail_before_output(options, tmp_path, swirl):
    src = tmp_path / "input.vtu"
    save_grid(src, swirl.grid())
    with pytest.raises(ValueError):
        run(src, tmp_path / "output", Options(**options))
    assert not (tmp_path / "output").exists()


def test_spod_without_snapshot_gram(tmp_path, monkeypatch):
    import eonpost.analysis

    src = tmp_path / "input"
    truth = generate(src, radial=3, axial=4, phases=8)

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected T×T Gram matrix")

    monkeypatch.setattr(eonpost.analysis, "temporal_gram", forbidden)
    report = run(
        src / truth["source"], tmp_path / "spod", Options(modes=0, spod=16, period=0.8, verify=True)
    )
    assert "pod" not in report and report["spod"]["selected_frequency_Hz"] == pytest.approx(1.25)
    assert report["spod"]["parseval_relative_error"] < 1e-12
    assert not (tmp_path / "spod/coefficient_psd.csv").exists()
    assert len(payload(tmp_path / "spod")["charts"]["frequency"]) == 9
    assert (
        len(get_csv(tmp_path / "spod/phases.csv")) == 8
        and len(get_csv(tmp_path / "spod/cycles.csv")) == 4
    )


@pytest.mark.parametrize("center", ["raw", "phase"])
def test_exported_dmd_coefficients_with_independent_pod_baseline(tmp_path, center):
    case = tmp_path / "case"
    truth = generate(case, radial=3, axial=4, phases=8)
    src = case / truth["source"]
    target = tmp_path / "result"
    run(
        src,
        target,
        Options(
            modes=3,
            period=0.8,
            dmd=10,
            dmd_delays=4,
            dmd_center=center,
            reconstruct=True,
            verify=True,
        ),
    )
    s = payload(target)
    report = s["summary"]["dmd"]
    assert report["delays"] == 4 and report["snapshot_pairs"] == 28
    assert len(s["charts"]["dmd"]) == report["retained_modes"] > 0
    assert report["max_eigen_residual"] < 1e-8
    grid = pv.read(target / "analysis.vtu")
    assert "mean_pressure_Pa" in grid.point_data and "residual_pressure_rms_Pa" in grid.point_data
    assert grid["residual_pressure_rms_Pa"].max() == 0
    with np.load(target / "dmd.npz", allow_pickle=False) as a:
        np.testing.assert_allclose(a["modes"][0].real, grid["dmd_001_real"])
        np.testing.assert_allclose(a["frequency_Hz"], grid.field_data["DMD_frequency_Hz"])
        np.testing.assert_allclose(
            a["coefficients"][1:], a["eigenvalues"] * a["coefficients"][:-1], atol=1e-13
        )
        assert a["center"].item() == center
    if center == "phase":
        assert (target / "phase_mean.npy").exists()
    else:
        assert any(abs(v["frequency_Hz"] - 1.25) < 1e-10 for v in s["charts"]["dmd"])
    # POD was centered on the global time mean regardless of DMD settings.
    for f in entries(target / "reconstruction/reconstruction.pvd")[::5]:
        assert pv.read(f.path)["residual_speed_m_s"].max() < 1e-12
