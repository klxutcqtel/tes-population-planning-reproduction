"""Shared vectorized quadratic lower-bound kernel for every v2 search method."""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PARENT))
from run_reference import INPUT, NAMES, transform  # noqa: E402

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "source_v2_plan.json").read_text())
RESERVE = PLAN["quadratic_downward_reserve"]
EIGEN_THRESHOLD = PLAN["positive_definite_eigen_threshold"]


def load_task(n, side, lam):
    freeze = json.loads((INPUT / "source_frozen_config.json").read_text())
    ids = freeze["original_20_ids"] + freeze["additional_14_ids"]
    records = [json.loads((INPUT / f"{sid}.json").read_text()) for sid in ids]
    assert len(ids) == 34 and all(z["validated"] and z["subject"] == sid for z, sid in zip(records, ids))
    assert all(z["electrode_sets"][str(n)]["electrodes"] == NAMES[:n] for z in records)
    entries = [z["electrode_sets"][str(n)]["tasks"][side] for z in records]
    g = PLAN["g_V_per_m"]
    q = (np.array([z["Q_normal"] for z in entries]) + lam * np.array([z["Q_off"] for z in entries])) / g**2
    q = (q + np.swapaxes(q, -1, -2)) / 2
    r = np.array([z["mean_normal_basis"] for z in entries]) / g
    assert np.isfinite(q).all() and np.isfinite(r).all()
    assert np.linalg.eigvalsh(q).min() >= -1e-9
    return ids, q, r


def quadratic_minimum(a, b):
    """Batched conservative lower value and unconstrained minimizer for c=1."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape[-2] == a.shape[-1] and b.shape == a.shape[:-1]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    shape = b.shape[:-1]
    eigen = np.linalg.eigvalsh(a)[..., 0]
    valid = eigen > EIGEN_THRESHOLD
    lower = np.zeros(shape)
    y = np.zeros(b.shape)
    residual_max = 0.
    if np.any(valid):
        y[valid] = np.linalg.solve(a[valid], b[valid, :, None])[..., 0]
        residual = np.einsum("...ij,...j->...i", a[valid], y[valid]) - b[valid]
        mu = np.maximum(0.99 * eigen[valid], EIGEN_THRESHOLD)
        qz = 1. - 2 * np.einsum("...i,...i->...", b[valid], y[valid]) + np.einsum("...i,...ij,...j->...", y[valid], a[valid], y[valid])
        lower[valid] = np.maximum(0., qz - np.einsum("...i,...i->...", residual, residual)/mu - RESERVE)
        residual_max = float(np.max(np.abs(residual)))
    return lower, y, {"instances": int(lower.size), "singular_fallbacks": int((~valid).sum()),
                      "max_stationarity_residual": residual_max,
                      "min_positive_eigenvalue": float(eigen[valid].min()) if valid.any() else None}


class Task:
    def __init__(self, n, side, lam, k=4):
        started = time.perf_counter()
        self.n, self.side, self.lam, self.k = n, side, lam, k
        self.ids, self.q, self.r = load_task(n, side, lam)
        self.load_seconds = time.perf_counter()-started
        started = time.perf_counter()
        self.layouts = list(itertools.combinations(range(n), k))
        self.t = np.stack([transform(n, layout) for layout in self.layouts])
        choices = np.asarray(self.layouts)
        free = choices[:, :k-1]
        pivot = choices[:, k-1]
        qext = np.zeros((len(self.ids), n, n))
        qext[:, 1:, 1:] = self.q
        rext = np.zeros((len(self.ids), n))
        rext[:, 1:] = self.r
        qff = qext[:, free[:, :, None], free[:, None, :]]
        qfp = qext[:, free[:, :, None], pivot[:, None, None]]
        qpf = qext[:, pivot[:, None, None], free[:, None, :]]
        qpp = qext[:, pivot[:, None, None], pivot[:, None, None]]
        self.ql = (qff - qfp - qpf + qpp).transpose(1, 0, 2, 3)
        self.rl = (rext[:, free] - rext[:, pivot, None]).transpose(1, 0, 2)
        self.prepare_seconds = time.perf_counter()-started
        assert self.ql.shape == (len(self.layouts), 34, k-1, k-1)

    def initial_bounds(self):
        started = time.perf_counter()
        per_subject, ys, stats = quadratic_minimum(self.ql, self.rl)
        argmax = np.argmax(per_subject, axis=1)
        indices = np.arange(len(self.layouts))
        bound = per_subject[indices, argmax]
        candidate = ys[indices, argmax]
        return bound, argmax, candidate, stats, time.perf_counter()-started

    def witness_all(self, w):
        w = normalized_weights(w, len(self.ids))
        a = np.einsum("n,mnij->mij", w, self.ql)
        b = np.einsum("n,mnj->mj", w, self.rl)
        return quadratic_minimum(a, b)

    def witness_one(self, k, w):
        w = normalized_weights(w, len(self.ids))
        a = np.einsum("n,nij->ij", w, self.ql[k])
        b = w @ self.rl[k]
        lower, y, stats = quadratic_minimum(a[None], b[None])
        return float(lower[0]), y[0], stats


def normalized_weights(w, count):
    raw = np.asarray(w, float)
    assert raw.shape == (count,) and np.isfinite(raw).all()
    assert raw.min() >= -1e-8 and raw.sum() > 0
    raw = np.maximum(raw, 0)
    return raw/raw.sum()
