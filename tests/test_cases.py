import json
from pathlib import Path

import pytest

from eonpost.cases import resolve
from eonpost.cli import main
from eonpost.demo import generate
from eonpost.workflow import inspect


def fixture(root):
    folder = root / "pulse"
    meta = generate(folder, radial=3, axial=4, phases=8)
    source = folder / meta["source"]
    config = source.with_suffix(".json")
    data = dict(
        output="bend.vtu",
        fsi=dict(density=1045.0, viscosity=0.004, inlet={"flow_rate": {"period": 0.8}}),
        vascular_metrics=dict(map_file="vascular.map", start_s=2.4),
    )
    config.write_text(json.dumps(data))
    (folder / "vascular.map").rename(source.parent / "vascular.map")
    (folder / "wall_faces.csv").rename(source.with_name("bend_wall_rank0.csv"))
    case = source.with_name("example.eoncase")
    case.write_text(json.dumps(dict(schema="eon.anatomical-case.v1", solver_case=config.name)))
    return source, config, case


def test_config_advice_is_opt_in_and_command_line_overrides(tmp_path, capsys):
    source, config, case = fixture(tmp_path)
    info = inspect(case, suggest=True)
    for item in (source, config):
        assert inspect(item, suggest=True) == info
    hint = info["suggestions"]
    assert hint["period"] == 0.8 and hint["spod"] == 16 and hint["wall_start"] == 2.4
    assert hint["density"] == 1045 and hint["viscosity"] == 0.004 and len(hint["wall_faces"]) == 1
    assert Path(hint["source"]) == source.resolve() and Path(hint["vascular_map"]).is_file()
    for use in (True, False):
        dest = tmp_path / str(use)
        flags = ["--use-case"] if use else []
        assert (
            main(["analyze", str(case), "-o", str(dest), "--density", "998", "--no-report", *flags])
            == 0
        )
        capsys.readouterr()
        summary = json.loads((dest / "summary.json").read_text())
        assert summary["sampling"]["cycles"] == (4 if use else 0)
        assert ("wall" in summary) == use and summary["options"]["density"] == 998
        assert str(tmp_path) not in (dest / "summary.json").read_text()


def test_incomplete_and_ambiguous_input(tmp_path):
    source, config, case = fixture(tmp_path)
    with config.open() as f:
        d = json.load(f)
    d["fsi"]["inlet"]["flow_rate"]["period"] = 1.5
    config.write_text(json.dumps(d))
    source.with_name("bend_wall_rank2.csv").touch()
    s = inspect(case, suggest=True)["suggestions"]
    assert not s["wall_faces"] and s["period"] is None and len(s["messages"]) == 2
    source.with_suffix(".series.xdmf").touch()
    with pytest.raises(ValueError, match="multiple"):
        resolve(case)
    assert resolve(source).source == source.resolve()


def test_manufactured_config(tmp_path):
    generate(tmp_path / "input", radial=3, axial=4, phases=8)
    hints = inspect(tmp_path / "input/case.json", suggest=True)["suggestions"]
    assert hints["density"] == 1060 and hints["period"] == 0.8 and hints["spod"] == 16
    assert Path(hints["vascular_map"]).exists() and Path(hints["wall_faces"][0]).exists()


@pytest.mark.parametrize("ref", ["../file.pvd", "/tmp/case.pvd", "link/bend.vtu"])
def test_config_rejects_escaped_outputs(tmp_path, ref):
    root = tmp_path / "case"
    root.mkdir()
    (root / "link").symlink_to(tmp_path, target_is_directory=True)
    config = root / "fluid.json"
    config.write_text(json.dumps(dict(output=ref)))
    with pytest.raises(ValueError, match="directory|relative"):
        resolve(config)
