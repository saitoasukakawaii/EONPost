"""Train a second POD on the leading window and project unseen velocity fields.

No test observation enters the training mean, modes, weights or rank cutoff.
The projection uses observed velocities. It is not a time integrator.
"""

from dataclasses import dataclass, replace

import numpy as np

from .model import finite, require
from .pod import POD, _metric, _rows, metric_tiles, pod
from .statistics import Sampling, _shape, sampling


@dataclass(frozen=True)
class Partition:
    train: Sampling
    times: np.ndarray
    weights: np.ndarray
    center: str

    @property
    def cycles(self):
        return len(self.times) // self.train.phases if self.train.phases else 0

    @property
    def baselines(self):
        return self.train.phases if self.center == "phase" else 1


def partition(plan, *, frames=0, cycles=0, center="time"):
    """A chronological split. No quadrature interval crosses the split."""
    require(
        plan is not None
        and all(type(n) is int and n >= 0 for n in (cycles, frames))
        and bool(cycles) != bool(frames)
        and center in ("time", "phase"),
        "POD holdout requires a positive number of frames or cycles",
    )
    require(not cycles or plan.phases, "POD holdout cycles require --period")
    require(not plan.phases or not frames, "periodic POD holdout requires --pod-holdout-cycles")
    require(center != "phase" or plan.phases, "phase POD holdout requires --period")
    cut = plan.count - (frames or cycles * plan.phases)
    require(cut >= 2, "POD holdout must leave at least two training snapshots")
    t = plan.times[cut:]
    if plan.phases:
        n = plan.cycles - cycles
        require(
            center != "phase" or n >= 2, "phase POD holdout requires at least two training cycles"
        )
        weights = plan.weights[: plan.phases] * plan.cycles
        train = replace(
            plan,
            times=plan.times[:cut],
            weights=np.tile(weights / n, n),
            cycles=n,
            duplicate_end=False,
        )
        test_weights = np.tile(weights / cycles, cycles)
    else:
        train = sampling(plan.times[:cut], weighting=plan.scheme)
        test_weights = sampling(t, weighting=plan.scheme).weights if frames > 1 else np.ones(1)
    return Partition(train, t, test_weights, center)


def _block(data, split, ids):
    """Center test data at the training mean, preserving small differences."""
    n = split.train.count
    p = split.baselines
    u = np.asarray(data[:n, ids, :], dtype=float).reshape(n // p, p, -1, 3)
    v = np.asarray(data[n : n + len(split.times), ids, :], dtype=float).reshape(
        -1, p, u.shape[2], 3
    )
    delta = u - u[:1]
    shift = (
        delta.mean(axis=0)
        if split.center == "phase"
        else np.einsum("t,tpni->pni", split.train.weights, delta)
    )
    return u[0] + shift, finite(
        "holdout velocity", (v - u[:1] - shift).reshape(len(split.times), -1, 3)
    )


def _rms(loss, volume):
    return float(np.sqrt(loss / volume))


def _relative(loss, total):
    return float(np.sqrt(loss / total)) if total > 0 else None


@dataclass
class Projection:
    split: Partition
    model: POD
    mean: np.ndarray
    coefficients: np.ndarray
    volume: float
    signal: np.ndarray
    error: np.ndarray
    signal_rms: np.ndarray
    node_rms: np.ndarray

    def curve(self):
        """Start from actual residual fields and add discarded coefficients back."""
        k = len(self.model.modes)
        train = self.model.plan.weights @ (self.model.coefficients**2)
        test = self.split.weights @ (self.coefficients**2)
        train_loss = self.model.projection_error**2 * self.model.total
        test_loss = float(self.split.weights @ self.error)
        total = float(self.split.weights @ self.signal)
        rows = []
        for rank in range(k, -1, -1):
            if rank == 0:
                # At rank zero the signal and error fields are identical.
                train_loss, test_loss = self.model.total, total
            rows.append(
                dict(
                    rank=rank,
                    train_rms_m_s=_rms(train_loss, self.volume),
                    test_rms_m_s=_rms(test_loss, self.volume),
                    train_relative_error=_relative(train_loss, self.model.total),
                    test_relative_error=_relative(test_loss, total),
                )
            )
            if rank:
                train_loss += train[rank - 1]
                test_loss += test[rank - 1]
        return rows[::-1]

    def report(self):
        s = self.split
        return dict(
            center=s.center,
            training_samples=s.train.count,
            test_samples=len(s.times),
            training_cycles=s.train.cycles,
            test_cycles=s.cycles,
            training_s=[float(s.train.times[0]), float(s.train.times[-1])],
            test_s=[float(s.times[0]), float(s.times[-1])],
            training_rank=len(self.model.eigenvalues),
            retained_modes=len(self.model.modes),
            training_signal_rms_m_s=_rms(self.model.total, self.volume),
            test_signal_rms_m_s=_rms(s.weights @ self.signal, self.volume),
            **{k: v for k, v in self.curve()[-1].items() if k != "rank"},
        )


def evaluate(data, mass, split, *, n_modes=6, budget_mb=256, mean_path=None):
    """Compute the projection and the local and integrated errors in bounded tiles."""
    count = split.train.count + len(split.times)
    require(
        data.ndim == 3 and len(data) in {count, count + int(bool(split.cycles))},
        "invalid POD holdout input",
    )
    train = data[: split.train.count]
    _shape(train, split.train)
    m = _metric(mass, data.shape[1])
    model = pod(train, m, split.train, n_modes=n_modes, center=split.center, budget_mb=budget_mb)
    shape = (split.baselines, *data.shape[1:])
    mean = (
        np.empty(shape)
        if mean_path is None
        else np.lib.format.open_memmap(mean_path, mode="w+", dtype=float, shape=shape)
    )
    coeff = np.zeros((len(split.times), len(model.modes)))
    for ids in _rows(data.shape[1], count, budget_mb):
        avg, x = _block(data, split, ids)
        mean[:, ids] = avg
        rows = m[ids]
        for c in range(3):
            coeff += x[:, :, c] @ (rows @ model.modes[:, :, c].T)
    if mean_path is not None:
        mean.flush()
    total = np.zeros(len(split.times))
    loss = np.zeros_like(total)
    signal_rms = np.empty(data.shape[1])
    node_rms = np.empty_like(signal_rms)
    for rows, cols, small in metric_tiles(m, count, budget_mb / 2):
        _, x = _block(data, split, cols)
        residual = x - np.einsum("tk,kni->tni", coeff, model.modes[:, cols])
        for field, energy, rms in ((x, total, signal_rms), (residual, loss, node_rms)):
            energy += np.einsum(
                "tni,nti->t",
                field[:, rows],
                (small @ field.transpose(1, 0, 2).reshape(len(cols), -1)).reshape(
                    len(rows), len(split.times), 3
                ),
            )
            rms[cols[rows]] = np.sqrt(
                np.einsum("t,tni,tni->n", split.weights, field[:, rows], field[:, rows])
            )
    require(
        np.all(loss >= 0)
        and np.all(total >= 0)
        and np.allclose(
            finite("projection energy", loss + np.sum(coeff**2, axis=1)),
            finite("test energy", total),
            rtol=1e-8,
            atol=np.finfo(float).tiny,
        ),
        "POD holdout energy identity failed",
    )
    return Projection(split, model, mean, coeff, float(m.sum()), total, loss, signal_rms, node_rms)


def export(root, grid, result):
    """The training archive is separate from the ordinary, full-window POD."""
    from .output import table

    s = result.split
    model = result.model
    grid.point_data["pod_holdout_signal_rms_m_s"] = result.signal_rms
    grid.point_data["pod_holdout_error_rms_m_s"] = result.node_rms
    np.savez_compressed(
        root / "pod_training.npz",
        node_ids=grid.point_data["mesh_node_id"],
        center=s.center,
        modes=model.modes,
        eigenvalues=model.eigenvalues,
        training_times_s=s.train.times,
        training_weights=s.train.weights,
        training_coefficients=model.coefficients,
        test_times_s=s.times,
        test_weights=s.weights,
        test_coefficients=result.coefficients,
    )
    table(root / "pod_holdout_ranks.csv", result.curve())
    table(
        root / "pod_holdout.csv",
        (
            dict(
                time_s=t,
                weight=w,
                signal_rms_m_s=_rms(signal, result.volume),
                error_rms_m_s=_rms(error, result.volume),
                relative_error=_relative(error, signal),
            )
            for t, w, signal, error in zip(
                s.times, s.weights, result.signal, result.error, strict=True
            )
        ),
    )
