"""Finite-library active-electrode layout benchmark; Cz counts as a physical electrode."""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

from legacy_minimax_solver import solve, losses

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"
NAMES = ["Cz", "C3", "C4", "F3", "F4", "P3", "P4", "FCz", "Fz", "Pz", "FC3", "FC4", "CP3", "CP4", "F7", "F8"]
G = 0.008
LAM = 0.01
TAU = 0.001


def load(n, side):
    freeze = json.loads((INPUT / "source_frozen_config.json").read_text())
    ids = freeze["original_20_ids"] + freeze["additional_14_ids"]
    records = [json.loads((INPUT / f"{sid}.json").read_text()) for sid in ids]
    assert len(ids) == 34 and all(z["validated"] and z["subject"] == sid for z, sid in zip(records, ids))
    assert all(z["electrode_sets"][str(n)]["electrodes"] == NAMES[:n] for z in records)
    entries = [z["electrode_sets"][str(n)]["tasks"][side] for z in records]
    q = (np.array([z["Q_normal"] for z in entries]) + LAM * np.array([z["Q_off"] for z in entries])) / G**2
    q = (q + q.transpose(0, 2, 1)) / 2
    r = np.array([z["mean_normal_basis"] for z in entries]) / G
    assert np.linalg.eigvalsh(q).min() >= -1e-9
    return ids, q, r


def transform(n, layout):
    """Map 3 free physical currents to the global 15-current Cz basis."""
    pivot = layout[-1]
    t = np.zeros((n - 1, len(layout) - 1))
    for j, physical in enumerate(layout[:-1]):
        if physical:
            t[physical - 1, j] += 1
        if pivot:
            t[pivot - 1, j] -= 1
    return t


def problem(q, r, t):
    return np.einsum("aj,nab,bk->njk", t, q, t), r @ t


def one(n, side):
    ids, q, r = load(n, side)
    layouts = list(itertools.combinations(range(n), 4))
    path = OUT / f"reference_{n}_{side}.jsonl"
    complete = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                complete[tuple(row["layout"])] = row
    started = time.perf_counter()
    with path.open("a") as output:
        for index, layout in enumerate(layouts):
            if layout in complete:
                continue
            t = transform(n, layout)
            qm, rm = problem(q, r, t)
            z = solve(qm, rm, lower_tolerance=2e-6)
            y = np.array(z["x"])
            physical = np.zeros(n)
            physical[list(layout[:-1])] = y
            physical[layout[-1]] = -y.sum()
            assert abs(physical.sum()) < 1e-10
            assert np.abs(physical).max() <= 1 + 1e-8 and np.abs(physical).sum() <= 2 + 1e-8
            assert np.count_nonzero(np.abs(physical) > 1e-8) <= 4
            assert abs(max(losses(y, qm, rm)) - z["upper"]) < 1e-7
            row = {"layout": layout, "names": [NAMES[k] for k in layout], "solution": z,
                   "physical_currents_mA": physical.tolist()}
            output.write(json.dumps(row, separators=(",", ":")) + "\n")
            output.flush()
            complete[layout] = row
            if (index + 1) % 25 == 0 or index + 1 == len(layouts):
                print(n, side, f"{index+1}/{len(layouts)}", "elapsed_s", round(time.perf_counter()-started, 1), flush=True)
    best = min(complete.values(), key=lambda row: row["solution"]["upper"])
    lower = min(row["solution"]["lower"] for row in complete.values())
    summary = {"n": n, "side": side, "layout_count": len(layouts), "subject_count": len(ids),
               "best_layout": best["names"], "best_upper": best["solution"]["upper"],
               "global_lower": lower, "global_gap": best["solution"]["upper"]-lower,
               "sum_solver_seconds": sum(row["solution"]["seconds"] for row in complete.values()),
               "input_sha256": hashlib.sha256(q.tobytes()+r.tobytes()).hexdigest()}
    (OUT / f"reference_{n}_{side}_summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, choices=[8, 16], required=True)
    p.add_argument("--side", choices=["left_motor", "right_motor"], required=True)
    a = p.parse_args()
    one(a.n, a.side)
