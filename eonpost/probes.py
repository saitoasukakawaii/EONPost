"""Fixed spatial probes. Never close gaps or replace an absent measurement with zero."""

import numpy as np

from .model import finite, require
from .output import table
from .spectra import coefficient_spectra

COMPONENTS = tuple("velocity_" + axis + "_m_s" for axis in "xyz")
PSD = tuple("velocity_" + axis + "_psd_m2_s2_Hz" for axis in "xyz")


def _parts(values, plan):
    delta = values - values[:1]
    avg = plan.weights @ delta
    yield "total", values[0] + avg, delta - avg
    if plan.phases:
        u = values.reshape(plan.cycles, plan.phases, -1)
        d = u - u[:1]
        yield "residual", None, (d - d.mean(axis=0)).reshape(values.shape)


def _power(probe, part, x, plan, length):
    f, density = coefficient_spectra(x, plan, length)
    hop = length - length // 2
    windows = np.lib.stride_tricks.sliding_window_view(x, length, axis=0)[::hop]
    hann = np.hanning(length + 1)[:-1]
    target = np.average(windows**2, axis=2, weights=hann**2).mean(axis=0)
    require(
        np.allclose(f[1] * density.sum(axis=0), target, rtol=1e-10, atol=1e-30),
        "probe Welch Parseval check failed",
    )
    for freq, row in zip(f, density, strict=True):
        yield dict(
            probe=probe,
            part=part,
            frequency_Hz=freq,
            **dict(zip(PSD, row[:3], strict=True)),
            k_psd_m2_s2_Hz=0.5 * row[:3].sum(),
            pressure_psd_Pa2_Hz=row[3] if len(row) > 3 else None,
        )


def analyze_probes(root, rows, plan, positions, pressure, length=None):
    """Reduce the already sampled Eulerian records for the chosen time grid."""
    statistics = []
    spectra = []
    complete = 0
    for j, point in enumerate(positions):
        history = rows[j :: len(positions)]
        window = history[: plan.count]
        valid = sum(r["valid"] for r in window)
        coverage = float(plan.weights @ np.array([r["valid"] for r in window]))
        record = dict(
            probe=j + 1,
            x_m=point[0],
            y_m=point[1],
            z_m=point[2],
            frames=len(history),
            valid_frames=sum(r["valid"] for r in history),
            samples=plan.count,
            valid_samples=valid,
            coverage=1.0 if valid == plan.count else coverage,
            status="complete" if valid == plan.count else "incomplete",
            **{"mean_" + key: None for key in COMPONENTS},
            mean_pressure_Pa=None,
        )
        for part in ("total", "residual"):
            for axis in "xyz":
                record[f"{part}_rms_{axis}_m_s"] = None
            record[part + "_k_m2_s2"] = None
            record[part + "_pressure_rms_Pa"] = None
        statistics.append(record)
        if valid != plan.count:
            continue
        complete += 1
        keys = (*COMPONENTS, "pressure_Pa") if pressure else COMPONENTS
        u = finite("probe data", np.array([[r[k] for k in keys] for r in window], dtype=float))
        for part, mean, x in _parts(u, plan):
            if mean is not None:
                for key, value in zip(keys, mean, strict=True):
                    record["mean_" + key] = value
            variance = plan.weights @ x**2
            for axis, rms in zip("xyz", np.sqrt(variance[:3]), strict=True):
                record[f"{part}_rms_{axis}_m_s"] = rms
            record[part + "_k_m2_s2"] = 0.5 * variance[:3].sum()
            if pressure:
                record[part + "_pressure_rms_Pa"] = np.sqrt(variance[3])
            if length:
                spectra.extend(_power(j + 1, part, x, plan, length))

    table(root / "probe_statistics.csv", statistics)
    table(root / "probe_spectra.csv", spectra)
    summary = dict(count=len(positions), complete=complete, segment_length=length)
    if length:
        hop = length - length // 2
        summary.update(
            blocks=1 + (plan.count - length) // hop,
            frequency_resolution_Hz=1 / (length * plan.uniform_dt()),
            unused_tail_samples=(plan.count - length) % hop,
        )
    return summary
