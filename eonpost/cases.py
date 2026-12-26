"""Resolve existing EON outputs, without running a solver or evaluating case code.

Only explicit case files and unambiguous metadata attached to the chosen
output are consulted. Hints are presented separately from measured fields.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import require
from .statistics import sampling


def _inside(root, relative):
    require(
        isinstance(relative, str)
        and relative
        and not Path(relative).is_absolute()
        and ".." not in Path(relative).parts
        and "\\" not in relative,
        "expected a relative path within the case",
    )
    path = (root / relative).resolve()
    require(path.is_relative_to(root), "case reference escapes its directory")
    return path


def _metadata(path):
    require(
        path.is_file() and path.stat().st_size <= 16 * 1024**2, "expected a small EON JSON config"
    )
    obj = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(obj, dict), "case config must be a JSON object")
    return obj


def _positive(value):
    if type(value) in (int, float) and np.isfinite(value) and value > 0:
        return float(value)
    return None


def _base(path):
    stem = path.with_suffix("")
    return (
        stem.with_suffix("")
        if path.suffix.lower() == ".xdmf" and stem.suffix == ".series"
        else stem
    )


@dataclass
class Case:
    source: Path
    config: Path | None = None
    metadata: dict | None = None

    def suggestions(self, items, mesh):
        """Suggestions are not applied by plain 'analyze'."""
        meta = self.metadata or {}
        fsi = meta.get("fsi", meta.get("fluid", {}))
        require(isinstance(fsi, dict), "invalid fluid or FSI metadata")
        config_root = self.config.parent if self.config else self.source.parent
        vascular = meta.get("vascular_metrics", {})
        require(isinstance(vascular, dict), "invalid vascular metadata")
        values = dict(
            source=str(self.source),
            config=self.config.name if self.config else None,
            density=_positive(fsi.get("density")),
            viscosity=_positive(fsi.get("viscosity")),
            vascular_map=None,
            wall_faces=[],
            wall_start=None,
            period=None,
            spod=None,
            messages=[],
        )
        tet = set(mesh["cells_by_vtk_type"]) == {"10"}
        manufactured = meta.get("kind") == "manufactured"
        if manufactured:
            period = _positive(meta.get("period_s"))
            values.update(
                density=_positive(meta.get("density")), viscosity=_positive(meta.get("viscosity"))
            )
        else:
            inlet = fsi.get("inlet")
            law = inlet.get("flow_rate") if isinstance(inlet, dict) else None
            period = _positive(law.get("period")) if isinstance(law, dict) else None

        if len(items) > 1 and period:
            try:
                plan = sampling([i.time for i in items], period=period)
            except ValueError:
                values["messages"].append(
                    f"配置周期为 {period:g} s，所选时窗缺少至少两拍匹配的相位。"
                )
            else:
                values["period"] = period
                try:
                    plan.uniform_dt()
                except ValueError:
                    values["messages"].append("快照间隔不等，已关闭频谱建议。")
                else:
                    if plan.cycles >= 3:
                        values["spod"] = 2 * plan.phases

        if tet and mesh["node_identity"] == "mesh_node_id":
            label = vascular.get("map_file", "vascular.map" if manufactured else None)
            if label:
                path = _inside(config_root, label)
                if path.is_file():
                    values["vascular_map"] = str(path)
                else:
                    values["messages"].append("配置中的截面映射未找到。")
            if len(items) > 1:
                base = _base(self.source)
                if manufactured:
                    face_file = _inside(config_root, "wall_faces.csv")
                    if face_file.is_file():
                        values["wall_faces"] = [str(face_file)]
                else:
                    pattern = re.compile(re.escape(base.name) + r"_wall_rank([0-9]+)\.csv")
                    ranks = {}
                    for path in base.parent.iterdir():
                        match = pattern.fullmatch(path.name)
                        if match and path.is_file():
                            ranks[int(match[1])] = str(_inside(base.parent, path.name))
                    # Detect absent rank files, including a missing last rank on PVTU.
                    if ranks and (
                        set(ranks) != set(range(len(ranks)))
                        or (
                            self.source.suffix.lower() in (".pvd", ".pvtu")
                            and len(ranks) != mesh["pieces"]
                        )
                    ):
                        values["messages"].append("壁面分片编号与快照不一致，未自动加载。")
                    else:
                        values["wall_faces"] = [ranks[k] for k in sorted(ranks)]
                start = vascular.get("start_s")
                if values["wall_faces"] and isinstance(start, (int, float)) and np.isfinite(start):
                    if items[0].time <= start < items[-1].time:
                        values["wall_start"] = start
                    elif start < items[0].time:
                        values["messages"].append("壁面历史起点早于首帧，只能从首帧开始积分。")
                    else:
                        values["messages"].append("壁面历史起点不在所选时窗内，未自动加载。")
                        values["wall_faces"] = []
        return values


def resolve(source, *, discover=False):
    """Return an existing flow dataset. Reject ambiguous or escaping references."""
    p = Path(source).resolve(strict=True)
    if p.suffix.lower() == ".eoncase":
        record = _metadata(p)
        require(record.get("schema") == "eon.anatomical-case.v1", "unsupported EON case schema")
        p = _inside(p.parent, record.get("solver_case"))
        require(p.suffix.lower() == ".json", "expected a JSON solver case")
    if p.suffix.lower() == ".json":
        meta = _metadata(p)
        if meta.get("kind") == "manufactured":
            return Case(_inside(p.parent, meta.get("source")), p, meta)
        out = _inside(p.parent, meta.get("output"))
        base = _base(out)

        def select(suffixes):
            paths = [base.with_name(base.name + k) for k in suffixes]
            return [_inside(p.parent, str(q.relative_to(p.parent))) for q in paths if q.is_file()]

        indices = select([".pvd", ".series.xdmf"])
        if not indices:
            indices = select([".vtu", ".pvtu", ".xdmf"])
        require(indices, "no existing EON flow output beside the case")
        require(len(indices) == 1, "multiple output formats found, select a specific flow index")
        return Case(indices[0], p, meta)
    case = Case(p)
    if discover:
        base = _base(p)
        candidates = [
            base.with_name(base.name + ".json"),
            p.parent / "experiment.json",
            p.parent / "case.json",
        ]
        matches = []
        for config in dict.fromkeys(candidates):
            if not config.is_file() or config.is_symlink():
                continue
            try:
                meta = _metadata(config)
                if _base(_inside(config.parent, meta.get("output"))) == base:
                    matches.append(Case(p, config, meta))
            except (OSError, ValueError, TypeError):
                continue
        if len(matches) == 1:
            return matches[0]
    return case
