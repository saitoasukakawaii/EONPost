"""Temporal analysis. Only nodal velocity and available pressure are staged on disk."""

from pathlib import Path

import numpy as np

from .dmd import dmd
from .energy import energy_history, energy_report, phase_diagnostics, tet_budget
from .fem import mass_matrix
from .model import require
from .output import Collection, add_fields, dmd_files, modal_files, save_grid, spectral_files, table
from .pod import pod, temporal_gram
from .reader import read_frame
from .spectra import spod
from .statistics import phase_statistics, pressure_statistics, statistics


def _energy_rows(plan, h, volume):
    for i, t in enumerate(plan.times):
        row = dict(time_s=t, weight=plan.weights[i])
        if plan.phases:
            row["cycle"] = 1 + i // plan.phases
            row["phase_offset_s"] = plan.offsets[i % plan.phases]
        for k, v in h.items():
            if k in ("innovation", "reverse_innovation"):
                continue
            if k == "cycle_difference":
                row["cycle_difference_rms_m_s"] = (
                    np.sqrt(v[i] / volume) if i >= plan.phases else None
                )
            else:
                row[k + "_k_m2_s2"] = 0.5 * v[i] / volume
        yield row


def _store_phases(root, plan, data, mesh, opts, kwargs, pressure):
    dest = Collection(root, "phase") if opts.phase_fields else None
    means = None
    if (opts.center == "phase" and opts.modes) or (opts.dmd and opts.dmd_center == "phase"):
        means = np.lib.format.open_memmap(
            root / "phase_mean.npy", mode="w+", dtype=float, shape=(plan.phases, mesh.size, 3)
        )
    if dest is not None or means is not None:
        for j, (t, fields) in enumerate(
            phase_statistics(data, plan, pressure=pressure if dest else None, **kwargs)
        ):
            if means is not None:
                means[j] = fields["mean_velocity_m_s"]
            if dest is not None:
                view = add_fields(mesh.grid(), fields)
                view.set_active_scalars("residual_k_m2_s2")
                dest.add(t, view)
        if dest is not None:
            dest.close()
        if means is not None:
            means.flush()
    return means


def _reconstruction(root, entries, first, base, model, opts):
    output = Collection(root, "reconstruction")
    for i, e in enumerate(entries[: model.plan.count]):
        f = read_frame(e.path, velocity=opts.velocity, pressure=opts.pressure)
        first.check(f)
        u = np.einsum("k,kni->ni", model.coefficients[i], model.modes)
        u += base[i % model.plan.phases] if model.center == "phase" else base
        view = f.grid()
        view.point_data["reconstructed_velocity_m_s"] = u
        view.point_data["reconstructed_speed_m_s"] = np.linalg.norm(u, axis=1)
        view.point_data["residual_velocity_m_s"] = f.velocity - u
        view.point_data["residual_speed_m_s"] = np.linalg.norm(f.velocity - u, axis=1)
        view.set_active_scalars("reconstructed_speed_m_s")
        output.add(e.time, view)
    output.close()


def analyze_time(root: Path, first, entries, data, plan, opts, summary, progress, *, pressure=None):
    mesh = first.mesh
    mass = mass_matrix(mesh, lumped=opts.lumped)
    volume = float(mass.sum())
    summary["mesh"]["reference_volume_m3"] = volume
    stats_options = dict(
        density=opts.density,
        reference_speed=opts.reference_speed,
        speed_floor=opts.speed_floor,
        chunk=max(1, int(opts.tile_mb * 2**20 / (8 * plan.count * 24))),
    )
    stats = statistics(data, plan, **stats_options)
    if pressure is not None:
        stats.update(pressure_statistics(pressure, plan, chunk=stats_options["chunk"]))
    grid = add_fields(mesh.grid(), stats)
    grid.set_active_vectors("mean_velocity_m_s")
    grid.set_active_scalars("residual_k_m2_s2" if plan.phases else "total_k_m2_s2")
    grid.field_data["Window_s"] = [plan.times[0], plan.times[-1]]
    grid.field_data["Samples"] = [plan.count]
    phases = _store_phases(root, plan, data, mesh, opts, stats_options, pressure)
    hist = energy_history(data, mass, plan, budget_mb=opts.tile_mb)
    summary["fluctuations"] = energy_report(hist, plan, volume)
    table(root / "energy.csv", _energy_rows(plan, hist, volume))
    if plan.phases:
        cycles, per_phase = phase_diagnostics(hist, plan, volume)
        table(root / "cycles.csv", cycles)
        table(root / "phases.csv", per_phase)
        summary["fluctuations"]["last_phase_mean_change_rms_m_s"] = cycles[-1][
            "phase_mean_change_rms_m_s"
        ]
        summary["fluctuations"]["last_residual_k_change_m2_s2"] = cycles[-1][
            "residual_k_change_m2_s2"
        ]
        if plan.cycles >= 4:
            half = plan.cycles // 2
            row = cycles[half - 1]
            summary["fluctuations"]["equal_windows"] = dict(
                cycles_each=half,
                early_s=[float(plan.times[0]), row["through_s"]],
                late_s=[row["trailing_from_s"], float(plan.times[-1])],
                early_residual_k_m2_s2=row["residual_k_m2_s2"],
                late_residual_k_m2_s2=row["trailing_residual_k_m2_s2"],
            )
    if opts.budget:
        nu = opts.viscosity / opts.density if opts.viscosity and opts.density else None
        center = "phase" if plan.phases else "time"
        budget = tet_budget(
            data, mesh, plan, center=center, kinematic_viscosity=nu, budget_mb=opts.tile_mb
        )
        g = mesh.reference[mesh.tets]
        dv = np.linalg.det(g[:, 1:] - g[:, :1]) / 6
        summary["reference_budget"] = dict(
            center=center, **{key: float(a @ dv / volume) for key, a in budget.items()}
        )
        if not opts.lumped:
            check = summary["reference_budget"]["reference_k_m2_s2"]
            reference = summary["fluctuations"][
                "residual_k_m2_s2" if plan.phases else "total_k_m2_s2"
            ]
            require(
                np.isclose(check, reference, rtol=1e-9, atol=1e-28),
                "spatial kinetic energy check failed",
            )
        for key, v in budget.items():
            grid.cell_data[key] = v
    model = spectrum = dynamics = gram = None
    if opts.modes:
        progress(0.72, "计算加权 POD 与截断误差")
        gram = temporal_gram(data, mass, plan, center=opts.center, budget_mb=opts.tile_mb)
        model = pod(
            data,
            mass,
            plan,
            n_modes=opts.modes,
            center=opts.center,
            gram=gram,
            budget_mb=opts.tile_mb,
        )
        summary["pod"] = model.report()
        energy = hist["residual" if opts.center == "phase" else "total"]
        require(
            np.isclose(model.total, plan.weights @ energy, rtol=1e-10, atol=1e-35),
            "POD energy does not match integrated variance",
        )
        modal_files(root, grid, stats, model)
        if not opts.dmd or opts.center != opts.dmd_center:
            gram = None
        split = opts.holdout(plan)
        if split is not None:
            from .holdout import evaluate, export

            progress(0.76, "用前段训练 POD，核对后段投影误差")
            projection = evaluate(
                data,
                mass,
                split,
                n_modes=opts.modes,
                budget_mb=opts.tile_mb,
                mean_path=root / "pod_training_mean.npy",
            )
            export(root, grid, projection)
            summary["pod_holdout"] = projection.report()
            del projection
            summary["notes"].append(
                "留出检验另用前段快照计算均值和 POD 基底，投影时使用后段实测速度。它衡量基底的表示能力，不能解释为预测精度。"
            )
    if opts.spod:
        progress(0.79, "计算分块频谱与 SPOD")
        spectrum = spod(
            data,
            mass,
            plan,
            series_energy=hist["residual" if opts.center == "phase" else "total"],
            center=opts.center,
            length=opts.spod,
            frequency=opts.frequency,
            n_modes=min(3, opts.modes or 3),
            budget_mb=opts.tile_mb,
        )
        summary["spod"] = spectrum.report()
        spectral_files(root, grid, spectrum, model)
        if not len(spectrum.modes):
            summary["notes"].append("选定频点没有可辨识的 SPOD 模态，完整频谱仍保存在 spod.csv。")
    if model is not None and opts.reconstruct:
        progress(0.86, "在当前网格上重构速度")
        base = phases if model.center == "phase" else stats["mean_velocity_m_s"]
        _reconstruction(root, entries, first, base, model, opts)
    if opts.dmd:
        progress(0.89, "拟合 DMD 增长率和振荡频率")
        if opts.center != opts.dmd_center:
            gram = None
        dynamics = dmd(
            data,
            mass,
            plan,
            rank=opts.dmd,
            center=opts.dmd_center,
            delays=opts.dmd_delays,
            budget_mb=opts.tile_mb,
            gram=gram,
        )
        summary["dmd"] = dynamics.report()
        dmd_files(root, grid, stats, dynamics)
        if len(dynamics.modes) == 0:
            summary["notes"].append("DMD 未找到可定义复对数的非零模态。")
        elif dynamics.amplitude_rank < len(dynamics.modes):
            summary["notes"].append("DMD 幅值拟合秩不足，单个模态系数无法唯一确定。")
    save_grid(root / "analysis.vtu", grid)
    return grid, model, spectrum, dynamics
