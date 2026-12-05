"""Run all original splits under the uniformly reduced, QA-eligible 15-position library."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT.parent / "prototype_layout_witness/v3"))
from kernel import Task, transform  # noqa: E402
from search_v3 import Search  # noqa: E402


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReducedTask(Task):
    def __init__(self, train: list[str], side: str, k: int, pack: dict):
        start = time.perf_counter()
        self.ids, self.side, self.k = list(train), side, k
        self.n, self.lam = len(pack["candidate_names"]), .01
        target = pack["target_names"].index(side)
        idx = [pack["subject_ids"].index(sid) for sid in train]
        self.q, self.r = pack["q"][idx, target], pack["r"][idx, target]
        assert self.q.shape == (len(train), self.n - 1, self.n - 1)
        assert np.linalg.eigvalsh(self.q).min() > -1e-9
        self.load_seconds = time.perf_counter() - start
        start = time.perf_counter()
        self.layouts = list(itertools.combinations(range(self.n), k))
        self.t = np.stack([transform(self.n, layout) for layout in self.layouts])
        self.ql = np.einsum("mai,nab,mbj->mnij", self.t, self.q, self.t, optimize=True)
        self.rl = np.einsum("na,mai->mni", self.r, self.t, optimize=True)
        self.prepare_seconds = time.perf_counter() - start


def loss(current: np.ndarray, ids: list[str], side: str, pack: dict) -> list[float]:
    idx = [pack["subject_ids"].index(sid) for sid in ids]
    target = pack["target_names"].index(side)
    x = current[1:]
    return (np.einsum("i,nij,j->n", x, pack["q"][idx, target], x)
            - 2 * pack["r"][idx, target] @ x + 1).tolist()


def main() -> None:
    protocol_path = HERE / "protocol_v2.json"
    original_path = ROOT / "protocol.json"
    coeff_path = HERE / "coefficient_manifest.json"
    protocol, original, coeff = map(read, (protocol_path, original_path, coeff_path))
    assert coeff["protocol_v2_sha256"] == sha(protocol_path)
    assert coeff["original_protocol_sha256"] == sha(original_path)
    assert coeff["coefficient_file_sha256"] == sha(Path(coeff["coefficient_file"]))
    assert protocol["candidate_names"] == coeff["candidate_names"]
    assert protocol["planning_joint_gap"] == .001 and protocol["method"] == "v2_s"
    assert len(original["planning_scenarios"]) == 20
    with np.load(coeff["coefficient_file"], allow_pickle=False) as z:
        pack = {key: z[key] for key in ("q", "r")}
        for key in ("subject_ids", "target_names", "candidate_names"):
            pack[key] = z[key].tolist()
    assert pack["subject_ids"] == original["source"]["expected_ids"]
    output_dir = HERE / "results"
    output_dir.mkdir(exist_ok=True)
    for scenario in original["planning_scenarios"]:
        train = scenario["train"]
        test = [sid for sid in pack["subject_ids"] if sid not in train]
        assert len(train) in (20, 30) and len(test) == 38 - len(train)
        for side in protocol["targets"]:
            for k in protocol["K"]:
                case = f"{scenario['id']}_{side}_k{k}"
                path = output_dir / f"{case}.json"
                if path.exists():
                    existing = read(path)
                    assert existing["provenance"]["protocol_v2_sha256"] == sha(protocol_path)
                    print(case, "already complete", flush=True)
                    continue
                task = ReducedTask(train, side, k, pack)
                print(case, "started", flush=True)
                plan = Search(task, protocol["method"]).run()
                current = np.asarray(plan["best_physical_currents_mA"])
                assert len(current) == 15 and abs(current.sum()) < 1e-8
                assert np.abs(current).max() <= 1 + 1e-8 and np.abs(current).sum() <= 2 + 1e-8
                assert np.count_nonzero(current) <= k and plan["joint_gap"] <= protocol["planning_joint_gap"] + 1e-8
                train_values = loss(current, train, side, pack)
                test_values = loss(current, test, side, pack)
                assert abs(max(train_values) - plan["upper"]) < 1e-8
                result = {"case_id": case, "analysis_type": protocol["analysis_type"],
                          "provenance": {"protocol_v2_sha256": sha(protocol_path),
                                         "original_protocol_sha256": sha(original_path),
                                         "coefficient_manifest_sha256": sha(coeff_path)},
                          "train_ids": train, "test_ids": test, "plan": plan,
                          "train_loss": dict(zip(train, train_values)), "test_loss": dict(zip(test, test_values)),
                          "train_worst": max(train_values), "test_worst": max(test_values),
                          "original_16_position_replication_still_blocked": True}
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
                tmp.replace(path)
                print(case, "complete", {"upper": plan["upper"], "gap": plan["joint_gap"],
                                         "test_worst": max(test_values), "layout_solves": plan["layout_solves"]}, flush=True)


if __name__ == "__main__":
    main()
