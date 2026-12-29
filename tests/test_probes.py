"""Fixed spatial probes are distinct from node-following ALE statistics."""

import csv
import json

import numpy as np
import pytest

from eonpost.output import Collection
from eonpost.verify import verify
from eonpost.workflow import Options, run


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def signal(tmp_path, swirl, *, move=False, pressure=True):
    series = Collection(tmp_path, "pulse")
    for i in range(33):
        grid = swirl.grid()
        offset = np.zeros_like(swirl.xyz)
        if move and i == 8:
            offset[:, 0] = 0.5
        grid.points = swirl.xyz + offset
        grid["mesh_displacement"] = offset
        angle = i * np.pi / 4
        grid["velocity"] = np.tile([3 + 2 * np.cos(angle), (-1) ** (i // 8), 0.0], (4, 1))
        if i == 32:
            grid["velocity"][:] = 1e5
        if pressure:
            grid["pressure"] = np.full(4, 1000 + 10 * np.sin(angle))
        else:
            del grid.point_data["pressure"]
        series.add(i / 8.0, grid)
    series.close()
    return series.path


@pytest.mark.parametrize("length", [15, 16])
def test_fixed_position_moments_and_spectra(tmp_path, swirl, length):
    path = signal(tmp_path, swirl)
    out = tmp_path / "flow"
    h = run(
        path,
        out,
        Options(
            period=1.0, probes=((0.1, 0.1, 0.1), (2.0, 0.0, 0.0)), probe_welch=length, verify=True
        ),
    )
    assert h["verification"]["probe_observations"] == 66
    a, b = rows(out / "probe_statistics.csv")
    assert int(a["samples"]) == 32 and int(a["valid_frames"]) == 33
    assert float(a["total_k_m2_s2"]) == pytest.approx(1.5)
    assert float(a["residual_k_m2_s2"]) == pytest.approx(0.5)
    assert float(a["total_pressure_rms_Pa"]) == pytest.approx(np.sqrt(50.0))
    assert float(a["residual_pressure_rms_Pa"]) < 1e-11
    assert b["status"] == "incomplete" and b["total_k_m2_s2"] == ""
    spectra = rows(out / "probe_spectra.csv")
    assert len(spectra) == 2 * (1 + length // 2) and {r["probe"] for r in spectra} == {"1"}
    assert len([r for r in spectra if r["part"] == "residual"]) == 1 + length // 2
    if length == 16:
        total = [r for r in spectra if r["part"] == "total"]
        peak = max(total, key=lambda r: float(r["velocity_x_psd_m2_s2_Hz"]))
        assert float(peak["frequency_Hz"]) == 1.0
        assert 0.5 * sum(float(r["velocity_x_psd_m2_s2_Hz"]) for r in total) == pytest.approx(2.0)
        assert 0.5 * sum(float(r["k_psd_m2_s2_Hz"]) for r in total) == pytest.approx(1.5)
        assert 0.5 * sum(float(r["pressure_psd_Pa2_Hz"]) for r in total) == pytest.approx(50.0)


def test_ale_outside_does_not_become_zero_or_bridge_gap(tmp_path, swirl):
    path = signal(tmp_path, swirl, move=True)
    out = tmp_path / "probes"
    run(path, out, Options(period=1.0, probes=((0.1, 0.1, 0.1),), probe_welch=16, verify=True))
    raw = rows(out / "probes.csv")
    assert raw[8]["valid"] == "0" and raw[8]["speed_m_s"] == ""
    stats = rows(out / "probe_statistics.csv")[0]
    assert stats["status"] == "incomplete" and int(stats["valid_samples"]) == 31
    assert float(stats["coverage"]) == pytest.approx(31 / 32)
    assert stats["total_k_m2_s2"] == "" and not (out / "probe_spectra.csv").exists()
    assert json.loads((out / "summary.json").read_text())["probes"]["complete"] == 0


def test_irregular_probe_statistics_without_pressure(tmp_path, swirl):
    series = Collection(tmp_path, "input")
    for i, t in enumerate([0.0, 0.1, 0.6, 1.0]):
        grid = swirl.grid()
        del grid.point_data["pressure"]
        grid["velocity"] = np.tile([i, 0.0, 0.0], (4, 1))
        series.add(t, grid)
    series.close()
    p = tmp_path / "results"
    run(series.path, p, Options(probes=((0.2, 0.3, 0.3),), verify=True))
    row = rows(p / "probe_statistics.csv")[0]
    assert float(row["mean_velocity_x_m_s"]) == pytest.approx(1.8)
    assert row["mean_pressure_Pa"] == "" and row["residual_k_m2_s2"] == ""
    with pytest.raises(ValueError, match="uniform"):
        run(series.path, tmp_path / "bad", Options(probes=((0.2, 0.3, 0.3),), probe_welch=4))


@pytest.mark.parametrize(
    "file,key",
    [
        ("probes.csv", "velocity_x_m_s"),
        ("probe_statistics.csv", "residual_k_m2_s2"),
        ("probe_spectra.csv", "k_psd_m2_s2_Hz"),
    ],
)
def test_probe_damage_detected(tmp_path, swirl, file, key):
    path = signal(tmp_path, swirl, pressure=False)
    out = tmp_path / "analysis"
    run(path, out, Options(period=1.0, probes=((0.1, 0.1, 0.1),), probe_welch=16, report=False))
    f = out / file
    data = f.read_text().splitlines()
    fields = data[1].split(",")
    fields[data[0].split(",").index(key)] = "73.8125"
    data[1] = ",".join(fields)
    f.write_text("\n".join(data) + "\n")
    with pytest.raises(ValueError, match="probe"):
        verify(out, against=path)


def test_legacy_fixed_probe_mismatch_identifies_sample_and_preserves_files(tmp_path, swirl):
    path = signal(tmp_path, swirl)
    out = tmp_path / "legacy"
    run(path, out, Options(period=1.0, probes=((0.1, 0.1, 0.1),), report=False))
    meta = json.loads((out / "summary.json").read_text())
    meta["options"].pop("probe_welch")
    meta.pop("probes")
    meta["software"]["eonpost"] = "0.2.1"
    (out / "summary.json").write_text(json.dumps(meta))
    p = out / "probes.csv"
    data = p.read_text().splitlines()
    parts = data[2].split(",")
    parts[-1] = str(float(parts[-1]) + 0.1)
    data[2] = ",".join(parts)
    p.write_text("\n".join(data) + "\n")
    original = p.read_bytes()
    with pytest.raises(ValueError, match="probe 1 at 0.125 s.*Legacy probe"):
        verify(out, against=path)
    assert p.read_bytes() == original
