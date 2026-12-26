import json

import numpy as np
import pytest

from eonpost.benchmark import NU, _solution, benchmark
from eonpost.cli import main


def test_reference_pressure_sign_and_decay():
    # Finite-difference the stated solution itself, independent of the FE code.
    x = np.array([[0.33, 0.61, 0.0], [2.1, 1.5, 0.2], [3.75, 5.65, 0.6]])
    t, h = 1.2, 1e-4
    u, p = _solution(x, t)
    material = (_solution(x, t + h)[0] - _solution(x, t - h)[0]) / (2 * h)
    div = np.zeros(len(u))
    for j, d in enumerate(h * np.eye(3)):
        up, pp = _solution(x + d, t)
        um, pm = _solution(x - d, t)
        du = (up - um) / (2 * h)
        div += du[:, j]
        material += u[:, j, None] * du - NU * (up - 2 * u + um) / h**2
        material[:, j] += (pp - pm) / (2 * h)
    np.testing.assert_allclose(div, 0, atol=5e-12)
    np.testing.assert_allclose(material, 0, atol=1e-8)
    assert np.ptp(p) > 0


def test_taylor_green_convergence(tmp_path, capsys):
    out = tmp_path / "tgv"
    assert main(["benchmark", "-o", str(out), "--levels", "8", "16", "32", "--no-report"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result == json.loads((out / "refinement.json").read_text())
    assert len((out / "refinement.csv").read_text().splitlines()) == 4
    assert result["report"] is None
    for r in result["levels"]:
        assert r["cells"] == 6 * r["n"] ** 2
        assert r["growth_s_inv"] == pytest.approx(-0.2, abs=1e-12)
        assert r["pod_reconstruction_rel"] < 1e-11
        assert r["pod_variance_rel"] == pytest.approx(r["kinetic_rel"])
    fine = result["levels"][-1]
    for key in (
        "velocity_l2",
        "pressure_l2",
        "kinetic",
        "enstrophy",
        "pod_variance",
        "dissipation",
    ):
        assert 1.85 < fine[key + "_rel_order"] < 2.1
    for key in ("vorticity", "Q", "lambda2"):
        assert 0.9 < fine[key + "_l2_rel_order"] < 1.1
    assert 0.9 < fine["divergence_rms_s_inv_order"] < 1.1


@pytest.mark.parametrize("levels", [[8], [8, 8], [2, 4], [16, 8]])
def test_invalid_refinement_does_not_create_output(tmp_path, levels):
    with pytest.raises(ValueError, match="increasing"):
        benchmark(tmp_path / "none", levels)
    assert not (tmp_path / "none").exists()
