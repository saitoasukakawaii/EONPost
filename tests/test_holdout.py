"""Chronological projection tests with spatially and temporally independent references."""

import json

import numpy as np
import pytest
import pyvista as pv

from eonpost.cli import main
from eonpost.demo import generate
from eonpost.fem import mass_matrix
from eonpost.holdout import evaluate, partition
from eonpost.output import Collection, save_grid
from eonpost.statistics import sampling
from eonpost.verify import verify
from eonpost.workflow import Options, run


def test_unseen_direction_and_no_leakage(tetra):
    mass = mass_matrix(tetra)
    plan = sampling(np.arange(6), weighting="uniform")
    split = partition(plan, frames=2)
    x = np.zeros((6, 4, 3))
    x[:4, :, 0] = np.array([-1, 1, 1, -1])[:, None]
    x[4:] = [3, 4, 0]
    result = evaluate(x, mass, split, n_modes=5)
    assert result.model.modes.shape[0] == 1
    assert result.model.projection_error < 1e-12
    assert result.report()["test_relative_error"] == pytest.approx(0.8)
    assert result.report()["test_rms_m_s"] == pytest.approx(4)
    np.testing.assert_allclose(result.node_rms, 4)
    np.testing.assert_allclose(result.signal_rms, 5)
    x[4:] = [-27, 1e5, 1e5]
    other = evaluate(x, mass, split, n_modes=5)
    np.testing.assert_array_equal(result.model.modes, other.model.modes)
    np.testing.assert_array_equal(result.model.coefficients, other.model.coefficients)
    np.testing.assert_array_equal(result.mean, other.mean)


@pytest.mark.parametrize("lumped", [False, True])
def test_irregular_split_vs_whitened_svd(tetra, lumped):
    rng = np.random.default_rng(2861)
    x = rng.normal(size=(12, 4, 3))
    t = np.array([0, 0.003, 0.009, 0.25, 0.31, 0.5, 0.65, 0.8, 3.1, 3.2, 3.7, 4.0])
    mass = mass_matrix(tetra, lumped=lumped)
    split = partition(sampling(t), frames=4)
    result = evaluate(x, mass, split, n_modes=4, budget_mb=1e-5)
    w = sampling(t[:8]).weights
    v = sampling(t[8:]).weights
    np.testing.assert_allclose(split.train.weights, w)
    np.testing.assert_allclose(split.weights, v)
    # Whiten all spatial components and apply an independent dense SVD.
    metric = np.kron(mass.toarray(), np.eye(3))
    xw = x.reshape(len(x), -1) @ np.linalg.cholesky(metric)
    xw -= w @ xw[:8]
    train, test = xw[:8], xw[8:]
    _, _, vt = np.linalg.svd(train * np.sqrt(w[:, None]), full_matrices=False)
    curve = result.curve()
    for k in range(5):
        basis = vt[:k]
        for samples, weights, part in [(train, w, "train"), (test, v, "test")]:
            err = samples - (samples @ basis.T) @ basis
            rms = np.sqrt(weights @ (err**2).sum(axis=1) / mass.sum())
            assert curve[k][part + "_rms_m_s"] == pytest.approx(rms, rel=2e-11)
    np.testing.assert_allclose(curve[-1]["test_rms_m_s"], result.report()["test_rms_m_s"])


def test_phase_training_mean_uneven_offsets_and_repeated_end(tetra):
    plan = sampling([0.0, 0.1, 0.8, 1.0, 1.1, 1.8, 2.0, 2.1, 2.8, 3.0], period=1.0)
    data = np.zeros((10, 4, 3))
    data[:9, :, 1] = np.tile([1000, 5, 32], 3)[:, None]
    data[:6, :, 0] = np.repeat([-1.0, 1.0], 3)[:, None]
    data[6:9, :, 1] += np.array([10, 20, 30])[:, None]
    data[-1] = 1e8
    s = partition(plan, cycles=1, center="phase")
    model = evaluate(data, mass_matrix(tetra), s, n_modes=4)
    assert s.train.count == 6 and s.train.cycles == 2 and not s.train.duplicate_end
    assert model.model.center == "phase" and len(model.model.modes) == 1
    np.testing.assert_allclose(s.weights, [0.15, 0.4, 0.45])
    np.testing.assert_allclose(model.mean[:, 0, 1], [1000, 5, 32])
    assert model.report()["test_relative_error"] == pytest.approx(1.0)
    assert model.report()["test_rms_m_s"] == pytest.approx(
        np.sqrt(0.15 * 100 + 0.4 * 400 + 0.45 * 900)
    )


def test_rank_zero_and_single_held_frame(tetra):
    data = np.full((5, 4, 3), 4.0)
    s = partition(sampling(np.arange(5)), frames=1)
    fit = evaluate(data, mass_matrix(tetra), s)
    assert len(fit.curve()) == 1 and fit.report()["test_relative_error"] is None
    assert fit.report()["test_rms_m_s"] == 0
    data[-1, :, 2] += 7
    fit = evaluate(data, mass_matrix(tetra), s)
    assert fit.report()["test_relative_error"] == 1
    assert fit.report()["test_rms_m_s"] == pytest.approx(7)


@pytest.mark.parametrize(
    "opts",
    [
        Options(pod_holdout_cycles=1),
        Options(period=2, pod_holdout_cycles=3),
        Options(period=2, pod_holdout_cycles=2, center="phase"),
        Options(period=2, pod_holdout_frames=3),
        Options(pod_holdout_frames=5),
        Options(pod_holdout_frames=-1),
        Options(pod_holdout_frames=1, modes=0),
        Options(period=2, pod_holdout_cycles=1, pod_holdout_frames=2),
    ],
)
def test_invalid_partitions_fail_before_writing(tmp_path, swirl, opts):
    src = Collection(tmp_path, "input")
    for i in range(6):
        src.add(i, swirl.grid())
    src.close()
    with pytest.raises(ValueError, match="holdout"):
        run(src.path, tmp_path / "out", opts)
    assert not (tmp_path / "out").exists()


@pytest.fixture
def example(tmp_path):
    source = tmp_path / "case"
    path = source / generate(source, radial=3, axial=4, phases=8)["source"]
    out = tmp_path / "result"
    return path, out


@pytest.mark.parametrize("center", ["time", "phase"])
def test_cli_and_readback(example, center, capsys):
    path, out = example
    assert (
        main(
            [
                "analyze",
                str(path),
                "-o",
                str(out),
                "--period",
                "0.8",
                "--center",
                center,
                "--pod-holdout-cycles",
                "1",
                "--verify",
                "--series",
                "--studio",
            ]
        )
        == 0
    )
    printed = json.loads(capsys.readouterr().out)
    h = printed["pod_holdout"]
    assert h["training_samples"] == 24 and h["test_samples"] == 8
    assert h["training_rank"] == (1 if center == "phase" else 3)
    assert h["test_relative_error"] < 1e-12
    checked = verify(out)
    assert checked["comparison"] == "flow" and checked["pod_holdout_test_frames"] == 8
    assert (out / "pod_training_mean.npy").is_file()
    assert "pod_holdout" in (out / "report.html").read_text()
    assert json.loads((out / "summary.json").read_text())["sampling"]["duplicate_end"]
    assert len((out / "pod_holdout.csv").read_text().splitlines()) == 9
    with np.load(out / "pod_training.npz") as archive:
        training = archive["training_times_s"]
        assert training.max() < archive["test_times_s"].min()
        assert archive["test_times_s"].max() < 3.2


@pytest.mark.parametrize("damage", ["mean", "coeff", "ranks", "map", "test_time"])
def test_holdout_changes_are_detected(example, damage):
    path, out = example
    run(path, out, Options(period=0.8, pod_holdout_cycles=2, modes=1, report=False))
    assert verify(out)["comparison"] == "exports only"
    if damage == "mean":
        mean = np.load(out / "pod_training_mean.npy")
        mean[0, 0, 0] += 1
        np.save(out / "pod_training_mean.npy", mean)
    elif damage == "coeff":
        with np.load(out / "pod_training.npz") as z:
            arrays = dict(z)
        arrays["test_coefficients"][0, 0] *= -1
        np.savez(out / "pod_training.npz", **arrays)
    elif damage == "map":
        g = pv.read(out / "analysis.vtu")
        g["pod_holdout_error_rms_m_s"][0] += 1
        save_grid(out / "analysis.vtu", g)
    else:
        p = out / ("pod_holdout_ranks.csv" if damage == "ranks" else "pod_holdout.csv")
        lines = p.read_text().splitlines()
        lines[1] = "50," + lines[1].split(",", 1)[1]
        p.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="holdout"):
        verify(out, against=path)


def test_constant_training_in_pipeline(tmp_path, swirl):
    src = Collection(tmp_path, "input")
    for i in range(5):
        g = swirl.grid()
        g.point_data["velocity"] = swirl.velocity + int(i == 4)
        src.add(i, g)
    src.close()
    target = tmp_path / "test"
    report = run(src.path, target, Options(pod_holdout_frames=1, verify=True))
    assert report["pod"]["rank"] == 1
    assert report["pod_holdout"]["training_rank"] == 0
    assert report["pod_holdout"]["test_relative_error"] == pytest.approx(1.0)
    assert report["verification"]["pod_holdout_test_frames"] == 1
