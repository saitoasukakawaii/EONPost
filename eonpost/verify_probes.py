"""Recheck fixed-probe coverage, moments, FFT bins and actual spatial samples."""

import numpy as np

from .model import require
from .probes import COMPONENTS, PSD
from .query import probe_rows
from .verify import _check, _column, _rows


def _record(row, expected):
    for key, value in expected.items():
        label = "probe " + key
        if value is None:
            require(row[key] == "", label + " should be blank")
        elif isinstance(value, str):
            require(row[key] == value, label + " differs")
        else:
            _check(label, float(row[key]), value)


def _psd(rows, j, part, x, plan, n):
    f = np.fft.rfftfreq(n, plan.uniform_dt())
    _check("probe frequencies", _column(rows, "frequency_Hz"), f)
    require(
        all(int(r["probe"]) == j and r["part"] == part for r in rows),
        "probe spectrum labels differ",
    )
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    power = np.zeros((len(f), x.shape[1]))
    starts = range(0, len(x) - n + 1, n - n // 2)
    for i in starts:
        power += abs(np.fft.rfft(x[i : i + n] * window[:, None], axis=0)) ** 2
    power[1 : (n + 1) // 2] *= 2
    power *= plan.uniform_dt() / ((window @ window) * len(starts))
    for c, key in enumerate(PSD):
        _check("probe " + key, _column(rows, key), power[:, c])
    _check(
        "probe kinetic spectrum", _column(rows, "k_psd_m2_s2_Hz"), 0.5 * power[:, :3].sum(axis=1)
    )
    if x.shape[1] == 4:
        _check("probe pressure spectrum", _column(rows, "pressure_psd_Pa2_Hz"), power[:, 3])
    else:
        require(
            all(r["pressure_psd_Pa2_Hz"] == "" for r in rows), "unexpected probe pressure spectrum"
        )


class ProbeAudit:
    def __init__(self, root, meta, times, plan, checks):
        self.positions = meta["options"]["probes"]
        self.legacy = "probe_welch" not in meta["options"]
        n = len(self.positions)
        self.data = _rows(root / "probes.csv", n * len(times))
        checks["probe_records"] = len(self.data)
        has_p = meta["mesh"]["pressure"]
        keys = (*COMPONENTS, "pressure_Pa") if has_p else COMPONENTS
        summary = meta.get("probes")
        if plan and "probe_welch" in meta["options"]:
            require(summary and summary["count"] == n, "missing probe metadata")
        stats = _rows(root / "probe_statistics.csv", n) if summary else None
        length = meta["options"].get("probe_welch")
        spectrum = []
        if summary:
            require(summary["segment_length"] == length, "probe Welch settings")
        if length:
            hop = length - length // 2
            require(
                summary["blocks"] == 1 + (plan.count - length) // hop
                and summary["unused_tail_samples"] == (plan.count - length) % hop,
                "probe segment counts",
            )
            _check(
                "probe resolution",
                summary["frequency_resolution_Hz"],
                1 / (length * plan.uniform_dt()),
            )
            if summary["complete"]:
                spectrum = _rows(root / "probe_spectra.csv")
        offset = complete = 0
        for j, (x, y, z) in enumerate(self.positions):
            rows = self.data[j::n]
            _check("probe times", _column(rows, "time_s"), times, rtol=0)
            ids = dict(probe=j + 1, x_m=x, y_m=y, z_m=z)
            valid = _column(rows, "valid")
            require(np.all((valid == 0) | (valid == 1)), "probe mask")
            for r in rows:
                _record(r, ids)
                require(
                    (r["valid"] == "1" and has_p) == (r["pressure_Pa"] != ""),
                    "probe pressure availability",
                )
                if r["valid"] == "1":
                    _check(
                        "probe speed",
                        float(r["speed_m_s"]),
                        np.linalg.norm([float(r[k]) for k in COMPONENTS]),
                    )
                else:
                    require(
                        all(r[k] == "" for k in (*keys, "speed_m_s")),
                        "invalid probe data must be blank",
                    )
            if stats is None:
                continue
            row = stats[j]
            mask = valid[: plan.count]
            _record(
                row,
                dict(
                    **ids,
                    frames=len(rows),
                    samples=plan.count,
                    valid_samples=int(mask.sum()),
                    valid_frames=int(valid.sum()),
                    coverage=plan.weights @ mask,
                    status="complete" if mask.all() else "incomplete",
                ),
            )
            if not mask.all():
                require(
                    all(
                        not v
                        for k, v in row.items()
                        if k.startswith(("mean_", "total_", "residual_"))
                    ),
                    "probe moments include gaps",
                )
                continue
            complete += 1
            data = np.column_stack([_column(rows[: plan.count], k) for k in keys])
            delta = data - data[0]
            avg = np.average(delta, axis=0, weights=plan.weights)
            # Near zero, two correct weighted means can differ by a few ulps
            # of the observations in that component, irrespective of the mean.
            for col, key in enumerate(keys):
                _check(
                    "probe mean " + key,
                    float(row["mean_" + key]),
                    data[0, col] + avg[col],
                    atol=64 * np.finfo(float).eps * np.max(abs(data[:, col])),
                )
            parts = {"total": delta - avg}
            if plan.phases:
                residual = np.empty_like(data)
                for r in range(plan.phases):
                    snap = data[r :: plan.phases] - data[r]
                    residual[r :: plan.phases] = snap - snap.mean(axis=0)
                parts["residual"] = residual
            for part, signal in parts.items():
                rms = np.sqrt(np.average(signal**2, axis=0, weights=plan.weights))
                _record(
                    row, {f"{part}_rms_{a}_m_s": v for a, v in zip("xyz", rms[:3], strict=True)}
                )
                _record(
                    row,
                    {
                        part + "_k_m2_s2": 0.5 * (rms[:3] @ rms[:3]),
                        part + "_pressure_rms_Pa": rms[3] if has_p else None,
                    },
                )
                if length:
                    stop = offset + length // 2 + 1
                    _psd(spectrum[offset:stop], j + 1, part, signal, plan, length)
                    offset = stop
        if summary:
            require(
                complete == summary["complete"] and offset == len(spectrum), "probe count mismatch"
            )
            checks["probe_spectral_rows"] = offset

    def observe(self, i, t, frame, checks):
        n = len(self.positions)
        for row, values in zip(
            self.data[i * n : (i + 1) * n], probe_rows(t, frame, self.positions), strict=True
        ):
            try:
                _record(row, values)
            except ValueError as exc:
                hint = (
                    " Legacy probe interpolation could extrapolate across a cell face. "
                    "Re-analyze the original series in a new directory."
                    if self.legacy
                    else ""
                )
                raise ValueError(
                    f"probe {values['probe']} at {t:.12g} s differs from the mesh. {exc}.{hint}"
                ) from exc
        checks["probe_observations"] = (i + 1) * n
