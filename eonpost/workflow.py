"""One reproducible offline job. No solver imports, GUI, or network required."""

import platform
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import __version__
from .analysis import analyze_time
from .cases import resolve
from .flow import analyze_frame
from .model import require
from .output import Collection, destination, dump, save_grid, studio, table
from .query import probe_rows
from .reader import entries, read_frame
from .statistics import sampling
from .vascular import VascularMap
from .wall import WallHistory


@dataclass(frozen=True)
class Options:
    start: float | None = None
    end: float | None = None
    stride: int = 1
    velocity: str = "velocity"
    pressure: str = "pressure"
    density: float | None = None
    viscosity: float | None = None
    period: float | None = None
    weighting: str = "trapezoid"
    center: str = "time"
    modes: int = 6
    lumped: bool = False
    tile_mb: float = 256
    reference_speed: float | None = None
    speed_floor: float = 1e-12
    spod: int | None = None
    frequency: float | None = None
    dmd: int | None = None
    dmd_center: str = "raw"
    dmd_delays: int = 1
    phase_fields: bool = False
    reconstruct: bool = False
    budget: bool = False
    series: bool = False
    vascular_map: str | None = None
    wall_faces: tuple[str, ...] = ()
    wall_start: float | None = None
    probes: tuple = ()
    studio: bool = False
    report: bool = True
    verify: bool = False
    name: str | None = None
    pod_holdout_cycles: int = 0
    pod_holdout_frames: int = 0
    probe_welch: int | None = None

    def holdout(self, plan):
        if not (self.pod_holdout_frames or self.pod_holdout_cycles):
            return None
        from .holdout import partition

        require(self.modes > 0, "POD holdout requires --modes > 0")
        return partition(
            plan, frames=self.pod_holdout_frames, cycles=self.pod_holdout_cycles, center=self.center
        )

    def selection(self, source):
        return entries(source, self.start, self.end, self.stride)

    def plan(self, items):
        require(
            all(
                x is None or (np.isfinite(x) and x > 0)
                for x in (self.density, self.viscosity, self.reference_speed)
            ),
            "density, viscosity and reference speed must be positive",
        )
        require(np.isfinite(self.speed_floor) and self.speed_floor >= 0, "invalid speed floor")
        require(
            not self.wall_faces or self.viscosity is not None, "wall traction requires --viscosity"
        )
        if self.probes:
            xyz = np.asarray(self.probes, dtype=float)
            require(
                xyz.ndim == 2 and xyz.shape[1] == 3 and np.all(np.isfinite(xyz)),
                "invalid probe coordinates",
            )
        require(isinstance(self.modes, int) and self.modes >= 0, "mode count must be nonnegative")
        if self.probe_welch is not None:
            require(
                self.probes and len(items) > 1, "--probe-welch requires --probe and a time series"
            )
        require(np.isfinite(self.tile_mb) and self.tile_mb > 0, "invalid tile memory")
        require(self.center in ("time", "phase"), "unknown POD center")
        require(
            self.period is not None or (self.center == "time" and not self.phase_fields),
            "phase outputs or phase centering require --period",
        )
        require(self.modes or not self.reconstruct, "reconstruction requires POD")
        require(self.spod is not None or self.frequency is None, "--frequency requires --spod")
        require(self.dmd_center in ("raw", "time", "phase"), "unknown DMD center")
        require(self.dmd is not None or self.dmd_center == "raw", "--dmd-center requires --dmd")
        require(self.dmd is not None or self.dmd_delays == 1, "--dmd-delays requires --dmd")
        require(
            self.dmd_center != "phase" or self.period is not None, "phase DMD requires --period"
        )
        require(self.wall_faces or self.wall_start is None, "--wall-start requires --wall-faces")
        if len(items) == 1:
            self.holdout(None)
            require(
                not (
                    self.period is not None
                    or self.spod is not None
                    or self.dmd is not None
                    or self.reconstruct
                    or self.budget
                    or self.wall_faces
                    or self.phase_fields
                ),
                "time statistics, wall indices and spectra require multiple frames",
            )
            return None
        plan = sampling([e.time for e in items], period=self.period, weighting=self.weighting)
        self.holdout(plan)
        if self.probe_welch is not None:
            plan.uniform_dt()
            n = self.probe_welch
            require(
                isinstance(n, int) and n >= 4 and 2 * n - n // 2 <= plan.count,
                "probe Welch requires two overlapping segments of length ≥ 4",
            )
        if self.dmd is not None:
            require(
                isinstance(self.dmd, int) and self.dmd > 0 and plan.count >= 3,
                "DMD requires a positive rank and at least three snapshots",
            )
            require(
                isinstance(self.dmd_delays, int) and 1 <= self.dmd_delays <= plan.count - 2,
                "invalid DMD delay count, need at least two remaining pairs",
            )
            plan.uniform_dt()
        if self.spod is not None:
            dt = plan.uniform_dt()
            require(
                isinstance(self.spod, int)
                and self.spod >= 4
                and 2 * self.spod - self.spod // 2 <= plan.count,
                "SPOD requires two overlapping segments of length ≥ 4",
            )
            require(
                self.frequency is None or 0 <= self.frequency <= 0.5 / dt,
                "frequency outside Nyquist range",
            )
        if self.wall_start is not None:
            require(
                items[0].time - 1e-12 <= self.wall_start < items[-1].time,
                "wall start outside selected interval",
            )
        return plan


def describe(frame):
    return dict(
        active_nodes=frame.mesh.size,
        stored_point_records=frame.stored_nodes,
        excluded_or_shared=frame.stored_nodes - frame.mesh.size,
        cells=frame.mesh.n_cells,
        cells_by_vtk_type={str(k): len(c) for k, c in frame.mesh.blocks.items()},
        node_identity="mesh_node_id" if frame.mesh.native_ids else "input_order",
        pieces=frame.pieces,
        ale=frame.ale,
        pressure=frame.pressure is not None,
        reference_bounds_m=[
            frame.mesh.reference.min(axis=0).tolist(),
            frame.mesh.reference.max(axis=0).tolist(),
        ],
    )


def inspect(source, opts=Options(), *, check_all=False, suggest=False):
    case = resolve(source, discover=suggest)
    source = case.source
    items = opts.selection(source)
    first = read_frame(items[0].path, velocity=opts.velocity, pressure=opts.pressure)
    if check_all:
        for i, entry in enumerate(items):
            frame = (
                first
                if not i
                else read_frame(entry.path, velocity=opts.velocity, pressure=opts.pressure)
            )
            first.check(frame)
            analyze_frame(frame, swirl=False)
    t = np.array([e.time for e in items])
    dt = np.diff(t)
    result = dict(
        file=Path(source).name,
        frames=len(items),
        first_s=float(t[0]),
        last_s=float(t[-1]),
        dt_range_s=[float(dt.min()), float(dt.max())] if len(dt) else None,
        inspected_frames=len(items) if check_all else 1,
        mesh=describe(first),
    )
    if suggest:
        result["suggestions"] = case.suggestions(items, result["mesh"])
    return result


def _summary(source, opts, first, items, plan):
    args = asdict(opts)
    if opts.vascular_map:
        args["vascular_map"] = Path(opts.vascular_map).name
    args["wall_faces"] = [Path(p).name for p in opts.wall_faces]
    notes = []
    meta = dict(
        schema="eonpost.analysis.v1",
        name=opts.name or Path(source).stem,
        source=Path(source).name,
        input_units="SI",
        options=args,
        software=dict(
            eonpost=__version__,
            python=platform.python_version(),
            **{k: version(k) for k in ("numpy", "scipy", "vtk", "pyvista", "h5py")},
        ),
        mesh=describe(first),
        frames=len(items),
        first_s=items[0].time,
        last_s=items[-1].time,
        notes=notes,
    )
    if first.ale:
        notes.append(
            "瞬时梯度使用当前坐标。时序统计按网格节点对应，使用参考体积，不能直接当作固定空间探针。"
        )
    if not first.mesh.native_ids:
        notes.append("输入缺少全局节点编号，已按文件顺序核对拓扑和参考坐标。")
    if plan is None:
        notes.append("只有一帧，仅提供瞬时流场。独立快照未提供物理时间时采用 0 s 占位。")
        return meta
    meta["sampling"] = dict(
        count=plan.count,
        scheme=plan.scheme,
        period_s=plan.period,
        phases=plan.phases,
        cycles=plan.cycles,
        duplicate_end=plan.duplicate_end,
        mass="lumped" if opts.lumped else "consistent",
    )
    if plan.duplicate_end:
        notes.append("相位统计和模态分析已排除重复终点。原始时序和区间积分保留该帧。")
    if plan.phases:
        notes.append("跨拍残差含启动过程、非周期运动和离散误差。请检查逐拍差异及网格与时间步收敛。")
    else:
        notes.append("整段波动包含周期运动。未做同相位跨拍分解，不能据此判定湍流。")
    if opts.budget and first.ale:
        notes.append("生产与耗散是参考域上的速度梯度诊断，未包含移动控制体的全部输运项。")
    if opts.spod:
        notes.append(
            "SPOD 使用周期 Hann 窗和半窗重叠。频率上限由快照间隔决定，谱峰不能单独证明统计平稳。"
        )
    if opts.dmd:
        notes.append(
            "DMD 使用连续快照对和全时窗拟合。各模态通常不正交，系数幅值不能解释为能量占比。增长率只描述所选记录。"
        )
    return meta


def _write_studio(root, grid, summary):
    fields = {}
    if "mean_velocity_m_s" in grid.point_data:
        fields["平均速度 · 模 (m/s)"] = grid["mean_speed_m_s"]
        fields["总波动能 (m²/s²)"] = grid["total_k_m2_s2"]
        if "pod_holdout" in summary:
            fields["POD 留出误差 RMS (m/s)"] = grid["pod_holdout_error_rms_m_s"]
            fields["POD 留出信号 RMS (m/s)"] = grid["pod_holdout_signal_rms_m_s"]
        if "residual_k_m2_s2" in grid.point_data:
            fields["跨拍残差能 (m²/s²)"] = grid["residual_k_m2_s2"]
            fields["相干波动能 (m²/s²)"] = grid["coherent_k_m2_s2"]
        for j in range(min(summary.get("pod", {}).get("retained_modes", 0), 100)):
            key = f"pod_{j + 1:03d}"
            fields[f"POD {j + 1} · RMS (m/s)"] = grid[key + "_rms_m_s"]
            for c, axis in enumerate("XYZ"):
                fields[f"POD {j + 1} · {axis} (m⁻³ᐟ²)"] = grid[key][:, c]
    else:
        fields["速度 · 模 (m/s)"] = grid["speed_m_s"]
        if "pressure" in grid.point_data:
            fields["压力 (Pa)"] = grid["pressure"]
        display = grid.cell_data_to_point_data()
        for key, label in (("Q_s2_inv", "Q"), ("lambda2_s2_inv", "λ₂")):
            fields[f"{label} · 节点平均 (s⁻²)"] = display[key]
    studio(
        root / "studio",
        grid,
        fields,
        [
            ["节点", str(grid.n_points)],
            ["单元", str(grid.n_cells)],
            ["快照", str(summary["frames"])],
        ],
    )


def run(source, output, opts=Options(), *, progress: Callable = lambda fraction, label: None):
    """Analyze original volume fields and atomically publish a new result folder."""
    source = resolve(source).source
    items = opts.selection(source)
    plan = opts.plan(items)
    with destination(output) as root:
        with TemporaryDirectory(dir=root, prefix=".work-") as temp:
            progress(0.01, "核对网格、全局编号和时间索引")
            first = read_frame(items[0].path, velocity=opts.velocity, pressure=opts.pressure)
            mesh = first.mesh
            summary = _summary(source, opts, first, items, plan)
            if opts.budget:
                require(
                    set(mesh.blocks) == {10}, "reference production and dissipation require Tet4"
                )
            vascular = VascularMap.read(opts.vascular_map, mesh) if opts.vascular_map else None
            if opts.wall_faces:
                start = items[0].time if opts.wall_start is None else opts.wall_start
                wall = WallHistory(
                    mesh,
                    opts.wall_faces,
                    opts.viscosity,
                    start,
                    vascular.regions if vascular else None,
                )
            else:
                wall = None
            series = Collection(root, "flow") if opts.series else None
            data = (
                np.memmap(
                    Path(temp) / "U", dtype="float64", mode="w+", shape=(plan.count, mesh.size, 3)
                )
                if plan is not None
                else None
            )
            pressure = (
                np.memmap(
                    Path(temp) / "P", dtype="float64", mode="w+", shape=(plan.count, mesh.size)
                )
                if plan is not None and first.pressure is not None
                else None
            )
            timeline, regions, sections, probes = [], [], [], []
            previous = None
            peak_energy = -1.0
            peak = None
            if opts.report:
                from .report import Preview

                preview = Preview(first, len(items))
            for i, entry in enumerate(items):
                if i % max(1, len(items) // 40) == 0:
                    progress(0.03 + 0.6 * i / len(items), f"处理流场 {i + 1} / {len(items)}")
                frame = (
                    first
                    if i == 0
                    else read_frame(entry.path, velocity=opts.velocity, pressure=opts.pressure)
                )
                first.check(frame)
                if data is not None and i < plan.count:
                    data[i] = frame.velocity
                    if pressure is not None:
                        pressure[i] = frame.pressure
                flow = analyze_frame(frame, density=opts.density, viscosity=opts.viscosity)
                timeline.append(dict(time_s=entry.time, **flow.summary))
                if vascular:
                    flow.cells["region"] = vascular.regions
                    regions.extend(vascular.volume_rows(entry.time, flow))
                    sections.extend(vascular.section_rows(entry.time, frame, previous))
                    previous = (entry.time, frame.xyz)
                if wall:
                    wall.update(entry.time, frame, flow)
                if opts.probes:
                    probes.extend(probe_rows(entry.time, frame, opts.probes))
                current_energy = flow.summary["kinetic_integral_m5_s2"]
                if current_energy > peak_energy:
                    peak_energy = current_energy
                    summary["peak_kinetic_time_s"] = entry.time
                    if opts.report:
                        peak = (frame, flow)
                if opts.report:
                    preview.sample(i, frame, flow)
                if series:
                    series.add(entry.time, flow.grid(frame))
            if series:
                series.close()
            progress(0.64, "写入瞬时场、截面和壁面数据")
            final = flow.grid(frame)
            final.field_data["TimeValue"] = [items[-1].time]
            save_grid(root / "instantaneous.vtu", final)
            summary["last_frame"] = timeline[-1]
            table(root / "history.csv", timeline)
            table(root / "regions.csv", regions)
            table(root / "sections.csv", sections)
            table(root / "probes.csv", probes)
            if probes and plan is not None:
                from .probes import analyze_probes

                record = analyze_probes(
                    root, probes, plan, opts.probes, first.pressure is not None, opts.probe_welch
                )
                summary["probes"] = record
                if record["complete"] < len(opts.probes):
                    summary["notes"].append(
                        "部分固定探针离开流体域。统计窗内有缺测的探针只保留时间历程与覆盖率，不插值、不补零。"
                    )
            if wall:
                summary["wall"] = wall.report()
                table(root / "wall.csv", wall.rows())
                save_grid(root / "wall.vtp", wall.surface(frame))
            model = spectrum = dynamics = None
            if plan is not None:
                progress(0.67, "分解速度波动与雷诺应力")
                analysis, model, spectrum, dynamics = analyze_time(
                    root, first, items, data, plan, opts, summary, progress, pressure=pressure
                )
            else:
                analysis = final
            if opts.studio:
                _write_studio(root, analysis, summary)
            del data, pressure
            if opts.verify:
                from .verify import verify

                progress(0.92, "读回原始快照并复核导出结果")
                dump(root / "summary.json", summary)
                summary["verification"] = verify(root, against=source)
            if opts.report:
                progress(0.97, "生成可离线打开的流场报告")
                from .report import write_report

                write_report(
                    root,
                    summary,
                    timeline,
                    analysis,
                    model,
                    spectrum,
                    peak,
                    sections,
                    wall,
                    frame,
                    preview,
                    dynamics,
                )
        dump(root / "summary.json", summary)
    progress(1.0, "完成")
    return summary
