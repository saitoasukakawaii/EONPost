"""Read back a published analysis and check numerical identities without rewriting files.

The optional input pass checks the original samples against the exported means,
covariances and reduced-order models. No file path in summary.json is executed.
"""

import csv
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import BadZipFile

import numpy as np

from .cases import resolve
from .fem import mass_matrix
from .model import finite, require
from .reader import entries, read_frame
from .statistics import sampling


def _max(a):
    return float(np.max(np.abs(a), initial=0.0))


def _check(key, a, b, *, rtol=2e-9, atol=0.0):
    a, b = np.asarray(a), np.asarray(b)
    require(a.shape == b.shape, f"{key}: shape {a.shape} != {b.shape}")
    # Use a normwise tolerance. For example, Gram off-diagonals should
    # vanish to the precision of the diagonal, not to exactly zero.
    error = _max(a - b)
    require(
        np.isfinite(error) and error <= atol + rtol * _max(b),
        f"{key}: maximum absolute discrepancy {error:.6g}",
    )
    return error


def _rows(path, count=None):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if count is not None:
        require(len(rows) == count, f"{path.name}: expected {count} records, found {len(rows)}")
    return rows


def _column(rows, name):
    return finite(name, np.array([float(row[name]) for row in rows], dtype=float))


def _grid(path):
    import pyvista as pv

    grid = pv.read(path)
    require(grid.n_cells and grid.n_points, f"{path.name}: empty geometry")
    finite("coordinates", grid.points)
    for group in (grid.point_data, grid.cell_data, grid.field_data):
        for name, a in group.items():
            if a.dtype.kind in "fc":
                finite(f"{path.name}/{name}", a)
    return grid


def _identity(grid, mesh):
    require(
        np.array_equal(grid.point_data["mesh_node_id"], mesh.node_ids)
        and np.array_equal(grid.cell_data["mesh_element_id"], mesh.cell_ids)
        and np.array_equal(grid.cell_data["physical_tag"], mesh.tags)
        and set(grid.cells_dict) == set(mesh.blocks)
        and all(np.array_equal(grid.cells_dict[k], conn) for k, conn in mesh.blocks.items()),
        "mesh IDs, ordering, topology or tags differ",
    )


def _wall(root, meta):
    surface = _grid(root / "wall.vtp")
    rows = _rows(root / "wall.csv", meta["faces"])
    a = surface.cell_data
    p = surface["mesh_node_id"][surface.faces.reshape(-1, 4)[:, 1:]]
    face_ids = [[int(row[k]) for k in ("node_a", "node_b", "node_c")] for row in rows]
    require(np.array_equal(p, face_ids), "wall face identities or ordering differ")
    area = a["area0_m2"]
    require(np.all(area > 0), "invalid wall areas")
    _check("wall area", area.sum(), meta["area0_m2"])
    defined = a["OSI_defined"].astype(bool)
    ok = a["RRT_finite"].astype(bool)
    diverges = a["RRT_divergent"].astype(bool)
    require(
        np.array_equal(defined, a["TAWSS_Pa"] > 0)
        and np.array_equal(defined, ok | diverges)
        and not (ok & diverges).any()
        and np.all((a["OSI"] >= 0) & (a["OSI"] <= 0.5))
        and np.all(a["RRT_Pa_inv"][ok] > 0),
        "inconsistent wall validity flags or physical ranges",
    )
    _check(
        "net shear from RRT",
        1 / a["RRT_Pa_inv"][ok],
        a["TAWSS_Pa"][ok] * (1 - 2 * a["OSI"][ok]),
        atol=2e-14 * _max(a["TAWSS_Pa"]),
    )
    for name, valid in [
        ("TAWSS_Pa", np.ones(len(area), bool)),
        ("OSI", defined),
        ("RRT_Pa_inv", ok),
    ]:
        require(
            np.array_equal([row[name] != "" for row in rows], valid),
            f"wall.csv: inconsistent {name} blanks",
        )
        _check(
            f"wall.csv {name}", _column([row for row in rows if row[name]], name), a[name][valid]
        )
        if valid.any():
            _check("area mean " + name, np.average(a[name][valid], weights=area[valid]), meta[name])
        else:
            require(meta[name] is None, f"{name} should be undefined")
    for flag, key in [(defined, "OSI_valid"), (ok, "RRT_finite"), (diverges, "RRT_divergent")]:
        _check(key, area[flag].sum() / area.sum(), meta[key + "_area_fraction"])


def _statistics(grid, root, meta, plan):
    rows = _rows(root / "energy.csv", plan.count)
    _check("energy times", _column(rows, "time_s"), plan.times, rtol=0)
    _check("energy weights", _column(rows, "weight"), plan.weights)
    stats = meta["fluctuations"]
    density = meta["options"]["density"]
    p = grid.point_data
    speed = np.linalg.norm(p["mean_velocity_m_s"], axis=1)
    _check("mean speed", p["mean_speed_m_s"], speed)
    ref = meta["options"]["reference_speed"]
    divisor = speed if ref is None else np.full_like(speed, ref)
    valid = divisor > meta["options"]["speed_floor"]
    parts = ["total"] + (["coherent", "residual"] if plan.phases else [])
    for part in parts:
        k = part + "_k_m2_s2"
        _check("time integral " + k, np.average(_column(rows, k), weights=plan.weights), stats[k])
        cov = p[part + "_covariance_m2_s2"].reshape(-1, 3, 3)
        _check(part + " covariance symmetry", cov, cov.swapaxes(1, 2))
        require(
            np.linalg.eigvalsh(cov).min() >= -2e-12 * _max(cov),
            part + " covariance is not positive semidefinite",
        )
        _check(part + " trace", cov.trace(axis1=1, axis2=2) / 2, p[k])
        if part == "coherent":
            continue
        require(np.all(p[part + "_rms_m_s"] >= 0), part + " RMS is negative")
        _check(part + " RMS", p[part + "_rms_m_s"] ** 2, np.diagonal(cov, axis1=1, axis2=2))
        require(np.array_equal(valid, p[part + "_intensity_valid"]), part + " intensity mask")
        _check(
            part + " intensity",
            divisor[valid] * p[part + "_intensity"][valid],
            np.sqrt(2 * p[k][valid] / 3),
        )
        positive = p[k] > 0
        require(np.array_equal(positive, p[part + "_anisotropy_valid"]), part + " anisotropy mask")
        weights = p[part + "_barycentric"][positive]
        require(
            np.all(weights >= -1e-10) and np.all(weights <= 1 + 1e-10),
            part + " barycentric weights",
        )
        _check(part + " anisotropy weights", weights.sum(axis=1), np.ones(len(weights)))
        tensor = p[part + "_anisotropy"][positive].reshape(-1, 3, 3)
        # Bounds and a unit sum alone cannot detect an incorrect but plausible
        # position in the anisotropy triangle. Check against R directly.
        l3, l2, l1 = np.linalg.eigvalsh(cov[positive] / (2 * p[k][positive, None, None])).T
        _check(
            part + " barycentric components",
            weights,
            np.column_stack([l1 - l2, 2 * (l2 - l3), 3 * l3]),
        )
        _check(
            part + " anisotropy",
            (tensor + np.eye(3) / 3) * (2 * p[k][positive, None, None]),
            cov[positive],
        )
        if density is not None:
            _check(part + " energy density", p[part + "_energy_density_J_m3"], density * p[k])
            _check(
                part + " Reynolds stress", p[part + "_stress_Pa"].reshape(-1, 3, 3), -density * cov
            )
    if "mean_pressure_Pa" in p:
        for part in parts:
            require(np.all(p[part + "_pressure_rms_Pa"] >= 0), part + " pressure RMS is negative")
    if plan.phases:
        _check(
            "integrated triple decomposition",
            stats["residual_k_m2_s2"] + stats["coherent_k_m2_s2"],
            stats["total_k_m2_s2"],
        )
        _check(
            "nodal triple decomposition",
            p["coherent_covariance_m2_s2"] + p["residual_covariance_m2_s2"],
            p["total_covariance_m2_s2"],
        )
        if "mean_pressure_Pa" in p:
            _check(
                "pressure variance",
                p["coherent_pressure_rms_Pa"] ** 2 + p["residual_pressure_rms_Pa"] ** 2,
                p["total_pressure_rms_Pa"] ** 2,
            )
        cycles = _rows(root / "cycles.csv", plan.cycles)
        _check("cycle residual", float(cycles[-1]["residual_k_m2_s2"]), stats["residual_k_m2_s2"])
        phases = _rows(root / "phases.csv", plan.phases)
        _check("phase grid", _column(phases, "phase_offset_s"), plan.offsets)
        _check(
            "phase weights", _column(phases, "weight"), plan.weights[: plan.phases] * plan.cycles
        )
        _check("phase numbers", _column(phases, "phase"), np.arange(1, plan.phases + 1), rtol=0)
        _check("cycle numbers", _column(cycles, "cycles"), np.arange(1, plan.cycles + 1), rtol=0)
        _check(
            "cycle times",
            _column(cycles, "through_s"),
            plan.times[plan.phases - 1 :: plan.phases],
            rtol=0,
        )
        if "trailing_from_s" in cycles[0]:
            _check(
                "trailing window times",
                _column(cycles, "trailing_from_s"),
                plan.times[:: plan.phases][::-1],
                rtol=0,
            )
            early = _column(cycles[1:], "residual_k_m2_s2")
            late = _column(cycles[1:], "trailing_residual_k_m2_s2")
            _check("reverse accumulation", late[-1], stats["residual_k_m2_s2"])
            # For two samples the individual deviations are +/- half
            # the velocity difference at each phase.
            rms = _column(cycles[1:], "adjacent_rms_m_s")
            _check("first pair energy", early[0], rms[0] ** 2 / 8)
            _check("last pair energy", late[0], rms[-1] ** 2 / 8)
            if plan.cycles >= 4:
                w = stats["equal_windows"]
                n = plan.cycles // 2
                require(w["cycles_each"] == n, "invalid equal-window length")
                _check("first window", w["early_s"], plan.times[[0, n * plan.phases - 1]], rtol=0)
                _check("last window", w["late_s"], plan.times[[-n * plan.phases, -1]], rtol=0)
                for key, series in (
                    ("early_residual_k_m2_s2", early),
                    ("late_residual_k_m2_s2", late),
                ):
                    _check(key, w[key], series[n - 2])
                    _check(
                        "phase integral " + key,
                        _column(phases, key) @ (plan.weights[: plan.phases] * plan.cycles),
                        w[key],
                    )
        for part in parts:
            k = part + "_k_m2_s2"
            _check(
                "phase integral " + k,
                np.average(_column(phases, k), weights=_column(phases, "weight")),
                stats[k],
            )
    return _column(
        rows, ("residual" if meta["options"]["center"] == "phase" else "total") + "_k_m2_s2"
    )


def _spatial(modes, mass, kind):
    gram = np.zeros((len(modes), len(modes)), dtype=modes.dtype)
    for c in range(3):
        v = modes[:, :, c].T
        gram += (mass @ v).conj().T @ v
    if kind == "dmd":
        return _check("DMD unit norms", gram.diagonal(), np.ones(len(modes)))
    return _check(kind + " spatial orthogonality", gram, np.eye(len(modes)), rtol=1e-8)


def _archive(root, grid, plan, kind, report, mass, checks):
    count = report["retained_modes"]
    # Own the file handle even if NumPy rejects a truncated ZIP before
    # returning its NpzFile context manager.
    with (root / (kind + ".npz")).open("rb") as stream, np.load(stream, allow_pickle=False) as a:
        require(np.array_equal(grid["mesh_node_id"], a["node_ids"]), kind + " node IDs differ")
        require(
            a["center"].item() == report["center"] and a["phases"].item() == plan.phases,
            kind + " inconsistent baseline",
        )
        _check(kind + " mean", a["mean_velocity_m_s"], grid["mean_velocity_m_s"], rtol=0)
        _check(kind + " times", a["times_s"], plan.times, rtol=0)
        coeff = finite(kind + " coefficients", a["coefficients"])
        modes = finite(kind + " modes", a["modes"])
        lam = finite(kind + " eigenvalues", a["eigenvalues"])
        require(
            modes.shape == (count, grid.n_points, 3) and coeff.shape == (plan.count, count),
            kind + " mode or coefficient dimensions",
        )
        if kind == "pod":
            _check("POD weights", a["weights"], plan.weights)
            require(
                len(lam) == report["rank"] and np.all(lam > 0) and np.all(np.diff(lam) <= 0),
                "invalid POD spectrum",
            )
            rows = _rows(root / "pod_energy.csv", len(lam))
            _check("pod_energy.csv", _column(rows, "eigenvalue_m5_s2"), lam, rtol=0)
            total = report["total_variance_m5_s2"]
            require(total >= 0 and bool(total) == bool(len(lam)), "POD variance and rank differ")
            fractions = np.minimum(lam / total, 1.0) if total else lam
            _check("POD mode numbers", _column(rows, "mode"), np.arange(1, len(lam) + 1), rtol=0)
            _check(
                "POD exported flags",
                _column(rows, "exported"),
                (np.arange(len(lam)) < count).astype(int),
                rtol=0,
            )
            _check("POD energy fractions", _column(rows, "energy_fraction"), fractions)
            _check(
                "POD cumulative fractions",
                _column(rows, "cumulative_fraction"),
                np.minimum(fractions.cumsum(), 1.0),
            )
            rows = _rows(root / "pod_coefficients.csv", plan.count)
            _check("POD CSV times", _column(rows, "time_s"), plan.times, rtol=0)
            _check("POD CSV weights", _column(rows, "weight"), plan.weights)
            if total:
                portion = lam[:count].sum() / total
                _check("POD energy", portion, report["retained_fraction"])
                _check(
                    "POD discarded energy",
                    portion + report["relative_reconstruction_error"] ** 2,
                    1.0,
                    rtol=1e-8,
                )
            _check(
                "POD coefficient covariance",
                coeff.T @ (plan.weights[:, None] * coeff),
                np.diag(lam[:count]),
                rtol=1e-8,
            )
        else:
            require(
                len(lam) == count and a["delays"].item() == report["delays"],
                "DMD rank or delay count",
            )
            rows = _rows(root / "dmd.csv", count)
            dt = plan.uniform_dt()
            _check("DMD mode numbers", _column(rows, "mode"), np.arange(1, count + 1), rtol=0)
            _check("DMD modulus", _column(rows, "modulus"), abs(lam))
            if count:
                _check(
                    "DMD frequency field", grid.field_data["DMD_frequency_Hz"], a["frequency_Hz"]
                )
                _check("DMD growth field", grid.field_data["DMD_growth_s_inv"], a["growth_s_inv"])
                _check(
                    "DMD residual",
                    _column(rows, "eigen_residual").max(),
                    report["max_eigen_residual"],
                )
            _check(
                "DMD eigenvalues",
                _column(rows, "eigenvalue_real") + 1j * _column(rows, "eigenvalue_imag"),
                lam,
                rtol=0,
            )
            for name, value in [
                ("frequency_Hz", np.angle(lam) / (2 * np.pi * dt)),
                ("growth_s_inv", np.log(abs(lam)) / dt),
            ]:
                _check("DMD " + name, a[name], value, atol=1e-11 / dt)
                _check("dmd.csv " + name, _column(rows, name), a[name], rtol=0)
            _check(
                "DMD exponential recurrence", coeff[1:], coeff[:-1] * lam, atol=1e-12 * _max(coeff)
            )
            _check(
                "DMD coefficient RMS",
                _column(rows, "coefficient_rms_m5_2_s"),
                np.sqrt(np.mean(abs(coeff) ** 2, axis=0)),
            )
        for j, mode in enumerate(modes):
            name = f"{kind}_{j + 1:03d}"
            if kind == "pod":
                _check(name + " CSV", _column(rows, f"a_{j + 1:03d}"), coeff[:, j], rtol=0)
                _check(name, mode, grid[name], rtol=0)
                _check(
                    name + " RMS",
                    grid[name + "_rms_m_s"],
                    np.linalg.norm(mode, axis=1) * np.sqrt(lam[j]),
                )
            else:
                _check(name, mode, grid[name + "_real"] + 1j * grid[name + "_imag"], rtol=0)
                _check(name + " amplitude", grid[name + "_amplitude"], np.linalg.norm(mode, axis=1))
        checks[kind + "_max_normalization_error"] = _spatial(modes, mass, kind)
    return report["center"], modes, coeff


def _spod(root, grid, meta, plan, mass, energy, checks, pod):
    report = meta["spod"]
    length = report["segment_length"]
    require(
        length == meta["options"]["spod"] and report["overlap_samples"] == length // 2,
        "SPOD segment settings differ",
    )
    rows = _rows(root / "spod.csv", length // 2 + 1)
    f = np.fft.rfftfreq(length, plan.uniform_dt())
    _check("SPOD frequency axis", _column(rows, "frequency_Hz"), f)
    _check(
        "SPOD selected frequency",
        grid.field_data["SPOD_frequency_Hz"],
        [report["selected_frequency_Hz"]],
    )
    values = np.array([_column(rows, f"lambda_{j + 1:03d}") for j in range(report["blocks"])])
    require(np.all(values >= 0) and np.all(np.diff(values, axis=0) <= 0), "invalid SPOD spectrum")
    _check("SPOD trace", values.sum(axis=0), _column(rows, "trace_m5_s2_Hz"))
    requested = meta["options"]["frequency"]
    selected = (
        np.argmin(abs(f - requested)) if requested is not None else 1 + values[0, 1:].argmax()
    )
    _check("SPOD frequency choice", report["selected_frequency_Hz"], f[selected])
    _check("SPOD frequency spacing", report["frequency_resolution_Hz"], f[1])
    require(
        report["retained_modes"]
        == min(meta["options"]["modes"] or 3, 3, np.count_nonzero(values[:, selected])),
        "SPOD selected rank differs",
    )
    integrated = f[1] * values.sum()
    _check("SPOD integral", integrated, report["total_windowed_variance_m5_s2"])
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(length) / length)
    windows = np.lib.stride_tricks.sliding_window_view(energy, length)[:: (length - length // 2)]
    require(len(windows) == report["blocks"], "SPOD block count")
    if pod and len(pod[1]):
        # Rebuild the one-sided Welch periodograms independently of scipy.signal.
        spectra = _rows(root / "coefficient_psd.csv", len(f))
        _check("Welch frequencies", _column(spectra, "frequency_Hz"), f)
        for j, series in enumerate(pod[2].T, 1):
            samples = np.lib.stride_tricks.sliding_window_view(series, length)[
                :: (length - length // 2)
            ]
            psd = (
                (abs(np.fft.rfft(samples * hann)) ** 2).mean(axis=0)
                * plan.uniform_dt()
                / (hann @ hann)
            )
            psd[1 : (length + 1) // 2] *= 2
            _check(f"Welch PSD a_{j:03d}", _column(spectra, f"a_{j:03d}"), psd)
        checks["welch_spectra"] = len(pod[1])
    target = 2 * mass.sum() * np.mean(np.average(windows, axis=1, weights=hann**2))
    _check("SPOD Parseval", integrated, target, rtol=1e-8)
    checks["spod_parseval_relative_error"] = (
        float(abs(integrated - target) / target) if target else 0.0
    )
    if report["retained_modes"]:
        keys = [f"spod_{j + 1:03d}" for j in range(report["retained_modes"])]
        modes = np.array([grid[k + "_real"] + 1j * grid[k + "_imag"] for k in keys])
        for name, mode in zip(keys, modes, strict=True):
            _check(name + " amplitude", grid[name + "_amplitude"], np.linalg.norm(mode, axis=1))
        checks["spod_max_normalization_error"] = _spatial(modes, mass, "spod")


def _sequence(path, times):
    seq = entries(path)
    _check(path.name + " times", [item.time for item in seq], times, rtol=0)
    return seq


def _phase_fields(root, grid, mesh, plan, models):
    """Fold the phase PVD back onto the time-averaged reference mesh."""
    seq = _sequence(root / "phase/phase.pvd", plan.offsets)
    u = grid["mean_velocity_m_s"]
    baseline = None
    if any(center == "phase" for center, _, _ in models.values()):
        baseline = np.load(root / "phase_mean.npy", allow_pickle=False, mmap_mode="r")
        require(baseline.shape == (plan.phases, *u.shape), "phase baseline dimensions")
    avg = np.zeros_like(u)
    covariance = np.zeros_like(grid["residual_covariance_m2_s2"])
    locked = np.zeros_like(covariance)
    pressure = "mean_pressure_Pa" in grid.point_data
    p = np.zeros(len(u))
    var = np.zeros(len(u))
    scale = p_scale = 0.0
    for j, entry in enumerate(seq):
        phase = _grid(entry.path)
        _check("phase timestamp", phase.field_data["TimeValue"], [entry.time], rtol=0)
        _identity(phase, mesh)
        _check("phase reference coordinates", phase.points, grid.points, rtol=0)
        a = phase["mean_velocity_m_s"]
        weight = plan.weights[j] * plan.cycles
        if baseline is not None:
            _check("phase baseline", a, baseline[j], rtol=0)
        avg += weight * a
        scale = max(scale, _max(a))
        covariance += weight * phase["residual_covariance_m2_s2"]
        locked += weight * np.einsum("ni,nj->nij", a - u, a - u).reshape(-1, 9)
        if pressure:
            p += weight * phase["mean_pressure_Pa"]
            p_scale = max(p_scale, _max(phase["mean_pressure_Pa"]))
            var += weight * phase["residual_pressure_rms_Pa"] ** 2
    _check("integrated phase means", avg, u, atol=1e-12 * scale)
    _check("integrated phase covariance", covariance, grid["residual_covariance_m2_s2"])
    _check(
        "integrated phase-locked covariance",
        locked,
        grid["coherent_covariance_m2_s2"],
        atol=1e-24 * scale**2,
    )
    if pressure:
        _check("integrated phase pressure", p, grid["mean_pressure_Pa"], atol=1e-12 * p_scale)
        _check("integrated phase pressure variance", var, grid["residual_pressure_rms_Pa"] ** 2)


def _match(grid, frame):
    _identity(grid, frame.mesh)
    _check("current coordinates", grid.points, frame.xyz)
    _check("original velocity", grid["velocity"], frame.velocity, rtol=0)
    _check("speed", grid["speed_m_s"], np.linalg.norm(frame.velocity, axis=1))
    require(
        ("pressure" in grid.point_data) == (frame.pressure is not None), "pressure presence differs"
    )
    require(("mesh_displacement" in grid.point_data) == frame.ale, "mesh motion presence differs")
    if frame.ale:
        _check(
            "mesh displacement",
            grid["mesh_displacement"],
            frame.xyz - frame.mesh.reference,
            atol=1e-14 * _max(frame.xyz),
        )
    if frame.pressure is not None:
        _check("original pressure", grid["pressure"], frame.pressure, rtol=0)


def _integrals(frame, row):
    """Cross-check instantaneous quadrature on the deformed geometry.

    For Tet4, the barycentric products have integrals V/10 on the
    diagonal and V/20 off it. No derivatives or Gauss samples are needed.
    """
    pressure = frame.pressure
    if set(frame.mesh.blocks) == {10}:
        volume = kinetic = integrated_pressure = 0.0
        for start in range(0, frame.mesh.n_cells, 65536):
            nodes = frame.mesh.tets[start : start + 65536]
            a, b, c, d = frame.xyz[nodes].transpose(1, 0, 2)
            dv = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6
            require(np.all(dv > 0), "nonpositive input cell volume")
            u = frame.velocity[nodes]
            kinetic += dv @ ((u**2).sum(axis=(1, 2)) + (u.sum(axis=1) ** 2).sum(axis=1)) / 40
            if pressure is not None:
                integrated_pressure += dv @ pressure[nodes].mean(axis=1)
            volume += dv.sum()
    else:
        current = mass_matrix(replace(frame.mesh, reference=frame.xyz))
        volume = current.sum()
        kinetic = 0.5 * np.vdot(frame.velocity, current @ frame.velocity)
        if pressure is not None:
            integrated_pressure = (current @ pressure).sum()
    label = "history.csv at " + row["time_s"] + " s"
    _check(label + " volume", volume, float(row["volume_m3"]))
    _check(label + " kinetic integral", kinetic, float(row["kinetic_integral_m5_s2"]))
    if pressure is not None:
        _check(
            label + " mean pressure",
            integrated_pressure / volume,
            float(row["mean_pressure_Pa"]),
            atol=1e-13 * _max(pressure),
        )


def _observations(
    root, meta, history, last, final, against, plan, stats, mass, models, checks, stack
):
    """Stream the observations in physical time, independently of the temporal Gram."""
    options = meta["options"]
    times = _column(history, "time_s")
    holdout = None
    probes = None
    if options.get("probes"):
        from .verify_probes import ProbeAudit

        probes = ProbeAudit(root, meta, times, plan, checks)
    enabled = bool(options.get("pod_holdout_frames") or options.get("pod_holdout_cycles"))
    require(enabled == ("pod_holdout" in meta), "holdout options and summary differ")
    if enabled:
        from .verify_holdout import HoldoutAudit

        holdout = HoldoutAudit(root, meta, plan, stats, mass, checks)
    flow = _sequence(root / "flow/flow.pvd", times) if options["series"] else None
    reconstruction = (
        _sequence(root / "reconstruction/reconstruction.pvd", plan.times)
        if options["reconstruct"]
        else None
    )
    if against is not None:
        seq = entries(resolve(against).source, options["start"], options["end"], options["stride"])
        _check("input times", [item.time for item in seq], times, rtol=0)
        names = dict(velocity=options["velocity"], pressure=options["pressure"])
        checks["comparison"] = "input"
    elif flow or reconstruction:
        seq = flow or reconstruction
        names = {}
        checks["comparison"] = "flow" if flow else "reconstruction"
    else:
        checks["comparison"] = "exports only"
        return
    checks["frames_read_back"] = len(seq)
    if holdout:
        holdout.begin(stack.enter_context(TemporaryFile()))
    if plan is None:
        frame = read_frame(seq[0].path, **names)
        if probes:
            probes.observe(0, seq[0].time, frame, checks)
        _match(last, frame)
        if flow:
            raw = _grid(flow[0].path)
            _check("flow timestamp", raw.field_data["TimeValue"], [flow[0].time], rtol=0)
            _match(raw, frame)
        _integrals(frame, history[0])
        return
    mean = stats["mean_velocity_m_s"]
    bias = np.zeros_like(mean)
    covariance = np.zeros((len(mean), 3, 3))
    pressure = "mean_pressure_Pa" in stats.point_data
    p_bias = np.zeros(len(mean))
    p_variance = np.zeros(len(mean))
    phases = None
    if any(base == "phase" for base, _, _ in models.values()):
        phases = np.load(root / "phase_mean.npy", allow_pickle=False, mmap_mode="r")
        require(phases.shape == (plan.phases, *mean.shape), "phase baseline dimensions")
    losses = {k: np.zeros(2) for k in models}

    def norm2(a):
        return float(np.vdot(a, mass @ a).real)

    scale = p_scale = 0.0
    for i, item in enumerate(seq):
        frame = read_frame(item.path, **names)
        if probes:
            probes.observe(i, item.time, frame, checks)
        _integrals(frame, history[i])
        # Exported VTK files always store canonical IDs even for input that
        # used the file-order fallback. Check the actual arrays in both cases.
        final.check(replace(frame, mesh=replace(frame.mesh, native_ids=final.mesh.native_ids)))
        if i == len(times) - 1:
            _match(last, frame)
        if flow is not None:
            raw = _grid(flow[i].path)
            _check("flow timestamp", raw.field_data["TimeValue"], [flow[i].time], rtol=0)
            _match(raw, frame)
        if i >= plan.count:
            continue  # repeated phase endpoint is retained only for interval diagnostics
        weight = plan.weights[i]
        u = frame.velocity
        if holdout:
            holdout.observe(i, u)
        scale = max(scale, _max(u))
        du = u - mean
        bias += weight * du
        covariance += weight * du[:, :, None] * du[:, None, :]
        if pressure:
            p_scale = max(p_scale, _max(frame.pressure))
            dp = frame.pressure - stats["mean_pressure_Pa"]
            p_bias += weight * dp
            p_variance += weight * dp**2
        for kind, (base, modes, coeff) in models.items():
            offset = {"raw": 0.0, "time": mean}.get(base)
            if base == "phase":
                offset = phases[i % plan.phases]
            prediction = np.einsum("k,kni->ni", coeff[i], modes)
            target = u - offset
            w = weight if kind == "pod" else 1.0 / plan.count
            losses[kind] += w * np.array([norm2(target - prediction), norm2(target)])
            if kind == "pod" and reconstruction:
                restored = _grid(reconstruction[i].path)
                _check(
                    "reconstruction timestamp",
                    restored.field_data["TimeValue"],
                    [item.time],
                    rtol=0,
                )
                _match(restored, frame)
                for label in ("reconstructed", "residual"):
                    _check(
                        label + " speed",
                        restored[label + "_speed_m_s"],
                        np.linalg.norm(restored[label + "_velocity_m_s"], axis=1),
                    )
                _check(
                    "reconstructed velocity",
                    restored["reconstructed_velocity_m_s"],
                    offset + prediction,
                    atol=1e-14 * scale,
                )
                _check(
                    "residual velocity",
                    restored["residual_velocity_m_s"],
                    target - prediction,
                    atol=1e-14 * scale,
                )

    checks["velocity_mean_defect_m_s"] = _check(
        "velocity mean", bias, np.zeros_like(mean), atol=2e-12 * scale
    )
    checks["covariance_max_error_m2_s2"] = _check(
        "input covariance",
        covariance,
        stats["total_covariance_m2_s2"].reshape(-1, 3, 3),
        atol=1e-24 * scale**2,
    )
    if pressure:
        checks["pressure_mean_defect_Pa"] = _check(
            "pressure mean", p_bias, np.zeros_like(p_bias), atol=2e-12 * p_scale
        )
        _check(
            "pressure variance",
            p_variance,
            stats["total_pressure_rms_Pa"] ** 2,
            atol=1e-24 * p_scale**2,
        )
    if holdout:
        holdout.finish(checks)
    for kind, (loss, total) in losses.items():
        metric = "relative_reconstruction_error" if kind == "pod" else "fit_relative_error"
        expected = meta[kind][metric]
        if expected is None:
            continue
        # Adding the stored baseline back to a tiny fluctuation costs a few
        # ulps of the *original* field. Compare dimensional RMS errors first.
        _check(
            kind + " reconstruction from input",
            np.sqrt(loss),
            expected * np.sqrt(total),
            atol=5e-12 * scale * np.sqrt(mass.sum()),
        )
        checks[kind + "_" + metric] = float(np.sqrt(loss / total)) if total > 0 else None


def _verify(root, against):
    meta = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    require(
        meta["schema"] == "eonpost.analysis.v1" and meta["input_units"] == "SI",
        "unknown analysis schema or units",
    )
    options = meta["options"]
    count = meta["frames"]
    history = _rows(root / "history.csv", count)
    times = _column(history, "time_s")
    require(len(times) > 0 and np.all(np.diff(times) > 0), "invalid history times")
    _check("time window", times[[0, -1]], [meta["first_s"], meta["last_s"]], rtol=0)
    checks = dict(frames=count, active_nodes=meta["mesh"]["active_nodes"])
    for key, value in meta["last_frame"].items():
        if value is not None:
            _check("history.csv " + key, float(history[-1][key]), value, rtol=0)
    last = _grid(root / "instantaneous.vtu")
    final = read_frame(root / "instantaneous.vtu")
    _match(last, final)
    require(
        last.n_points == checks["active_nodes"] and last.n_cells == meta["mesh"]["cells"],
        "mesh counts differ",
    )
    _check("last timestamp", last.field_data["TimeValue"], [times[-1]], rtol=0)
    dv = last.cell_data["volume_m3"]
    require(np.all(dv > 0), "nonpositive cell volumes")
    _check("last volume", dv.sum(), meta["last_frame"]["volume_m3"])
    _check(
        "last kinetic integral",
        dv @ last.cell_data["kinetic_m2_s2"],
        meta["last_frame"]["kinetic_integral_m5_s2"],
    )
    if final.pressure is not None:
        _check(
            "last mean pressure",
            np.average(last.cell_data["pressure_mean_Pa"], weights=dv),
            meta["last_frame"]["mean_pressure_Pa"],
            atol=1e-13 * _max(final.pressure),
        )
    if options["wall_faces"]:
        _wall(root, meta["wall"])
        checks["wall_faces"] = meta["wall"]["faces"]
    models = {}
    plan = grid = mass = None
    if count > 1:
        plan = sampling(times, period=options["period"], weighting=options["weighting"])
        record = meta["sampling"]
        require(
            (plan.count, plan.phases, plan.cycles, plan.duplicate_end, plan.scheme)
            == tuple(record[k] for k in ("count", "phases", "cycles", "duplicate_end", "scheme")),
            "inconsistent sampling metadata",
        )
        grid = _grid(root / "analysis.vtu")
        _identity(grid, final.mesh)
        _check("ALE reference mesh", grid.points, final.mesh.reference, atol=1e-12)
        mass = mass_matrix(replace(final.mesh, reference=grid.points), lumped=options["lumped"])
        _check("reference volume", mass.sum(), meta["mesh"]["reference_volume_m3"])
        energy = _statistics(grid, root, meta, plan)
        checks["statistical_samples"] = plan.count
        for kind, enabled in (("pod", options["modes"]), ("dmd", options.get("dmd"))):
            if enabled:
                models[kind] = _archive(root, grid, plan, kind, meta[kind], mass, checks)
        if "pod" in models:
            _check(
                "POD total variance",
                2 * mass.sum() * (energy @ plan.weights),
                meta["pod"]["total_variance_m5_s2"],
                atol=1e-35,
            )
        if options["spod"]:
            _spod(root, grid, meta, plan, mass, energy, checks, models.get("pod"))
        if options["phase_fields"]:
            _phase_fields(root, grid, final.mesh, plan, models)
            checks["phase_grids"] = plan.phases
    with ExitStack() as stack:
        _observations(
            root, meta, history, last, final, against, plan, grid, mass, models, checks, stack
        )
    return dict(verified=True, **checks)


def verify(root, *, against=None):
    """Fail on the first inconsistent quantity. Files and original input are read only."""
    try:
        return _verify(Path(root), against)
    except (BadZipFile, EOFError, IndexError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"malformed or incomplete analysis: {exc}") from exc
