"""Independent readback of a chronological POD projection experiment."""

import numpy as np

from .holdout import partition
from .model import finite, require
from .verify import _check, _column, _max, _rows, _spatial


def _ratios(actual, errors, signals):
    for value, error, signal in zip(actual, errors, signals, strict=True):
        if signal:
            _check("holdout relative error", float(value), error / signal)
        else:
            require(value in ("", None), "holdout relative error needs a nonzero signal")


class HoldoutAudit:
    def __init__(self, root, meta, plan, grid, mass, checks):
        options = meta["options"]
        h = meta["pod_holdout"]
        split = partition(
            plan,
            frames=options["pod_holdout_frames"],
            cycles=options["pod_holdout_cycles"],
            center=options["center"],
        )
        self.split = split
        self.mass = mass
        self.volume = float(mass.sum())
        self.grid = grid
        self.summary = h
        n = split.train.count
        m = len(split.times)
        k = h["retained_modes"]
        require(
            h["center"] == split.center
            and h["training_samples"] == n
            and h["test_samples"] == m
            and h["training_cycles"] == split.train.cycles
            and h["test_cycles"] == split.cycles
            and k == min(options["modes"], h["training_rank"]),
            "holdout split or rank differs",
        )
        _check("holdout training window", h["training_s"], split.train.times[[0, -1]], rtol=0)
        _check("holdout test window", h["test_s"], split.times[[0, -1]], rtol=0)
        self.mean = np.load(root / "pod_training_mean.npy", allow_pickle=False, mmap_mode="r")
        require(self.mean.shape == (split.baselines, grid.n_points, 3), "holdout mean dimensions")
        for field in self.mean:
            finite("holdout mean", field)
        with (
            (root / "pod_training.npz").open("rb") as stream,
            np.load(stream, allow_pickle=False) as z,
        ):
            require(
                np.array_equal(z["node_ids"], grid["mesh_node_id"])
                and z["center"].item() == split.center,
                "holdout nodes or baseline",
            )
            for key, t, w in (
                ("training", split.train.times, split.train.weights),
                ("test", split.times, split.weights),
            ):
                _check("holdout " + key + " times", z[key + "_times_s"], t, rtol=0)
                _check("holdout " + key + " weights", z[key + "_weights"], w)
            train = z["training_coefficients"]
            test = z["test_coefficients"]
            self.modes = z["modes"]
            lam = finite("holdout spectrum", z["eigenvalues"])
        require(
            self.modes.shape == (k, grid.n_points, 3)
            and train.shape == (n, k)
            and test.shape == (m, k)
            and lam.shape == (h["training_rank"],)
            and np.all(lam > 0)
            and np.all(np.diff(lam) <= 0),
            "holdout archive dimensions or spectrum",
        )
        self.coefficients = np.concatenate((train, test))
        checks["pod_holdout_max_normalization_error"] = _spatial(self.modes, mass, "holdout")
        _check(
            "holdout training covariance",
            train.T @ (split.train.weights[:, None] * train),
            np.diag(lam[:k]),
            rtol=1e-8,
        )
        _check(
            "holdout training spectrum",
            lam.sum(),
            self.volume * h["training_signal_rms_m_s"] ** 2,
            rtol=1e-8,
        )

        series = _rows(root / "pod_holdout.csv", m)
        _check("holdout times", _column(series, "time_s"), split.times, rtol=0)
        _check("holdout weights", _column(series, "weight"), split.weights)
        self.signal = _column(series, "signal_rms_m_s")
        self.loss = _column(series, "error_rms_m_s")
        require(np.all(self.signal >= 0) and np.all(self.loss >= 0), "negative holdout RMS")
        _ratios([r["relative_error"] for r in series], self.loss, self.signal)
        _check(
            "holdout projection energy",
            self.loss**2 + np.sum(test**2, axis=1) / self.volume,
            self.signal**2,
            rtol=1e-8,
        )
        _check(
            "holdout test signal", h["test_signal_rms_m_s"], np.sqrt(split.weights @ self.signal**2)
        )
        _check("holdout test RMS", h["test_rms_m_s"], np.sqrt(split.weights @ self.loss**2))
        curve = _rows(root / "pod_holdout_ranks.csv", k + 1)
        _check("holdout ranks", _column(curve, "rank"), np.arange(k + 1), rtol=0)
        for part, total, weights, coeff in (
            ("train", h["training_signal_rms_m_s"], split.train.weights, train),
            ("test", h["test_signal_rms_m_s"], split.weights, test),
        ):
            rms = _column(curve, part + "_rms_m_s")
            require(np.all(rms >= 0), "negative holdout curve")
            _check("holdout " + part + " RMS", h[part + "_rms_m_s"], rms[-1])
            captured = np.r_[0, (weights @ (coeff**2)).cumsum()] / self.volume
            _check(
                "holdout " + part + " curve", rms**2 + captured, np.full(k + 1, total**2), rtol=1e-8
            )
            key = part + "_relative_error"
            _ratios([r[key] for r in curve] + [h[key]], np.r_[rms, rms[-1]], np.full(k + 2, total))
        for kind in ("signal", "error"):
            require(np.all(grid[f"pod_holdout_{kind}_rms_m_s"] >= 0), "negative holdout RMS map")
        checks["pod_holdout_ranks"] = k + 1

    def begin(self, scratch):
        # A phase mean can be as large as a full cycle. Accumulate its defect on disk.
        self.bias = np.memmap(scratch, mode="w+", dtype=float, shape=self.mean.shape)
        self.energy = np.zeros((2, len(self.mean[0])))
        self.training = np.zeros(2)
        self.scale = 0.0

    def observe(self, i, u):
        j = i % self.split.baselines
        self.scale = max(self.scale, _max(u))
        x = u - self.mean[j]
        coeff = self.coefficients[i]
        projected = np.einsum("kni,ni->k", self.modes, self.mass @ x)
        _check(
            "holdout projection coefficients",
            projected,
            coeff,
            atol=5e-12 * self.scale * np.sqrt(self.volume),
        )
        err = x - np.einsum("k,kni->ni", coeff, self.modes)
        values = np.array([np.vdot(v, self.mass @ v) for v in (x, err)]) / self.volume
        train = self.split.train
        if i < train.count:
            self.bias[j] += x * (
                1 / train.cycles if self.split.center == "phase" else train.weights[i]
            )
            self.training += train.weights[i] * values
        else:
            t = i - train.count
            _check(
                "holdout frame RMS",
                np.sqrt(values),
                [self.signal[t], self.loss[t]],
                atol=5e-12 * self.scale,
            )
            for row, field in zip(self.energy, (x, err), strict=True):
                row += self.split.weights[t] * np.einsum("ni,ni->n", field, field)

    def finish(self, checks):
        for offset in self.bias:
            _check("holdout training baseline", offset, 0 * offset, atol=5e-12 * self.scale)
        h = self.summary
        _check(
            "holdout training RMS",
            np.sqrt(self.training),
            [h["training_signal_rms_m_s"], h["train_rms_m_s"]],
            atol=5e-12 * self.scale,
        )
        for name, values in zip(("signal", "error"), self.energy, strict=True):
            _check(
                "holdout " + name + " RMS map",
                np.sqrt(values),
                self.grid[f"pod_holdout_{name}_rms_m_s"],
                atol=5e-12 * self.scale,
            )
        checks["pod_holdout_test_frames"] = len(self.split.times)
        del self.bias
