"""Replan and evaluate each weight on the archived matched scenarios."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parent
WEIGHTS = (0.005, 0.01, 0.05, 0.1)
MAIN_WEIGHT = 0.01
STEP = 0.01
PLAN_GAP = 0.001
FIXED_GAP = 5e-6
EPS = 1e-8
sys.path[:0] = [
    str(ROOT / "prototype_layout_witness/v3"),
    str(STUDY / "review_addendum"),
    str(STUDY / "code"),
    str(STUDY / "mri_adaptation_v1/code"),
]
from adapter import adapt
from analyze import feasible, physical, scalar, singleton_all, transform, values
from reconstruct_field_metrics import load_bases
from solver_v3 import TemplateSolver

planner_spec = importlib.util.spec_from_file_location(
    "archived_planner", ROOT / "external_replication_v1/qa_exclude_fz_v2/run.py"
)
planner = importlib.util.module_from_spec(planner_spec)
planner_spec.loader.exec_module(planner)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def objective_arrays():
    bases, candidates, reference, original_weight = load_bases()
    assert original_weight == MAIN_WEIGHT
    with np.load(STUDY / "mri_adaptation_v1/data/coefficients.npz", allow_pickle=False) as bank:
        subjects, targets = bank["subject_ids"].tolist(), bank["target_names"].tolist()
    normal, outside, direction = (np.array([
        [bases[subject, target][part] for target in targets] for subject in subjects
    ]) for part in range(3))
    packs = {
        weight: {
            "q": (normal + weight * outside) / reference**2,
            "r": direction / reference,
            "subject_ids": subjects,
            "target_names": targets,
            "candidate_names": candidates,
        }
        for weight in WEIGHTS
    }
    return packs, normal, outside, direction, reference


def initialize():
    global PACKS, NORMAL, OUTSIDE, DIRECTION, REFERENCE, ARCHIVE, INDIVIDUAL
    PACKS, NORMAL, OUTSIDE, DIRECTION, REFERENCE = objective_arrays()
    ARCHIVE = {r["case_id"]: r for r in read_csv(STUDY / "results/plans.csv")}
    INDIVIDUAL = {
        (r["subject"], r["target"], r["K"]): r
        for r in read_json(STUDY / "results/individual_full_oracles.json")
    }


def search(group, target, budget, pack):
    result = planner.Search(planner.ReducedTask(group, target, budget, pack), "v2_s").run()
    current = np.array(result["best_physical_currents_mA"])
    score = max(planner.loss(current, group, target, pack))
    lower, upper = float(result["global_lower"]), float(result["upper"])
    assert abs(score - upper) < EPS and -EPS <= upper-lower <= PLAN_GAP + EPS
    assert feasible(current) and np.count_nonzero(current) <= budget
    return current, result["best_layout"], lower, upper


@lru_cache(maxsize=None)
def individual_reference(weight, subject, target, budget):
    if weight == MAIN_WEIGHT:
        result = INDIVIDUAL[subject, target, budget]
    else:
        bank = PACKS[weight]
        pos = (bank["subject_ids"].index(subject), bank["target_names"].index(target))
        result = singleton_all(bank["q"][pos], bank["r"][pos], budget)
    return float(result["lower"]), float(result["upper"])


def fixed_group(solver, quad, linear, layout, original, direct):
    transform_matrix = transform(layout)
    q_layout = np.einsum("ai,nab,bj->nij", transform_matrix, quad, transform_matrix)
    r_layout = linear @ transform_matrix
    optimized = solver.solve(q_layout, r_layout, warm=original[layout[:-1]], lower_tolerance=1e-7)
    current = physical(layout, np.asarray(optimized["x"]))
    upper, lower = float(optimized["upper"]), float(optimized["lower"])
    assert feasible(current) and abs(float(values(quad, linear, current).max())-upper) < EPS
    assert upper <= direct+EPS and -EPS <= upper-lower <= FIXED_GAP
    return lower, upper


def field_metrics(subject_index, target_index, current, weight, loss):
    coords = current[1:]
    pos = (subject_index, target_index)
    target_sq = (coords @ NORMAL[pos] @ coords - 2*DIRECTION[pos] @ coords*REFERENCE
                 + REFERENCE**2)
    outside_sq = coords @ OUTSIDE[pos] @ coords
    assert target_sq >= 0 and outside_sq >= 0
    assert abs((target_sq + weight*outside_sq)/REFERENCE**2-loss) < EPS
    return float(1000*np.sqrt(target_sq)), float(1000*np.sqrt(outside_sq))


def individual(weight, case, subject, target, budget, layout, original):
    bank = PACKS[weight]
    subject_index, target_index = bank["subject_ids"].index(subject), bank["target_names"].index(target)
    quad, linear = bank["q"][subject_index, target_index], bank["r"][subject_index, target_index]
    lower, upper = individual_reference(weight, subject, target, budget)
    oracle = (lower + upper)/2
    adjusted = adapt(quad, linear, layout, original, STEP)
    original_loss = float(values(quad[None], linear[None], original)[0])
    amplitude = adjusted["alpha"]*original
    amp_loss = float(values(quad[None], linear[None], amplitude)[0])
    fixed = adjusted["continuous_loss"]
    assert original_loss+EPS >= amp_loss >= fixed-EPS and fixed+EPS >= oracle
    original_units, chosen_units = adjusted["units"]["baseline"], adjusted["selected_units"]
    for units in (original_units, chosen_units):
        assert sum(units) == 0 and np.abs(units).max() <= 100 and np.abs(units).sum() <= 200
        assert set(np.flatnonzero(units)) <= set(layout)
    baseline = adjusted["scores"]["baseline"]
    chosen = adjusted["scores"][adjusted["selected"]]
    assert baseline+EPS >= chosen >= fixed-EPS
    baseline_target, baseline_off = field_metrics(subject_index, target_index, original_units*STEP, weight, baseline)
    adapted_target, adapted_off = field_metrics(subject_index, target_index, chosen_units*STEP, weight, chosen)
    full_gap, fixed_gap = baseline-oracle, baseline-fixed
    return {
        "lambda": weight, "case_id": case, "subject": subject,
        "current_recovery": original_loss-fixed, "layout_recovery": fixed-oracle,
        "amplitude_recovery": original_loss-amp_loss,
        "baseline_loss": baseline, "adapted_loss": chosen,
        "fixed_recovery_fraction": (baseline-chosen)/fixed_gap if fixed_gap>EPS else None,
        "free_recovery_fraction": (baseline-chosen)/full_gap if full_gap>EPS else None,
        "baseline_target_rmse": baseline_target, "adapted_target_rmse": adapted_target,
        "baseline_offtarget_rms": baseline_off, "adapted_offtarget_rms": adapted_off,
        "individual_oracle_gap": upper-lower,
    }


def run_group(weight, target, budget, scenarios, path):
    began = time.monotonic()
    bank = PACKS[weight]
    heldout = scenarios[0]["test_ids"]
    assert all(row["test_ids"] == heldout for row in scenarios)
    idx = [bank["subject_ids"].index(subject) for subject in heldout]
    ti = bank["target_names"].index(target)
    quad, linear = bank["q"][idx, ti], bank["r"][idx, ti]
    if weight == MAIN_WEIGHT:
        prior = ARCHIVE[scenarios[0]["case"]]
        oracle_lower, oracle_upper = float(prior["O_lower"]), float(prior["O_upper"])
    else:
        _, _, oracle_lower, oracle_upper = search(heldout, target, budget, bank)
    solver = TemplateSolver(len(heldout), budget-1) if weight != MAIN_WEIGHT else None
    oracle = (oracle_lower + oracle_upper)/2
    rows, heads = [], []
    for scenario in scenarios:
        case = scenario["case"]
        assert not set(heldout) & set(scenario["train_ids"])
        if weight == MAIN_WEIGHT:
            archived = ARCHIVE[case]
            current, layout = np.array(scenario["current"]), scenario["layout"]
            training_lower, training_loss = float(archived["train_lower"]), float(archived["train"])
            fixed_lower, fixed_upper = float(archived["F_lower"]), float(archived["F_upper"])
            amp = float(archived["S"])
        else:
            current, layout, training_lower, training_loss = search(scenario["train_ids"], target, budget, bank)
        direct_scores = values(quad, linear, current)
        direct = float(direct_scores.max())
        assert feasible(current) and len(layout) == budget
        assert set(np.flatnonzero(current)) <= set(layout)
        assert abs(max(planner.loss(current, scenario["train_ids"], target, bank))-training_loss)<EPS
        if weight != MAIN_WEIGHT:
            _, amp = scalar(quad, linear, current)
            fixed_lower, fixed_upper = fixed_group(solver, quad, linear, layout, current, amp)
        else:
            assert abs(direct-float(archived["W0"]))<EPS
        fixed = (fixed_lower+fixed_upper)/2
        assert direct+EPS >= amp >= fixed-EPS and fixed+PLAN_GAP/2+FIXED_GAP >= oracle
        current_lower, current_upper = direct-fixed_upper, direct-fixed_lower
        layout_lower, layout_upper = fixed_lower-oracle_upper, fixed_upper-oracle_lower
        dominant = "unresolved"
        if current_lower > layout_upper:
            dominant = "current"
        elif layout_lower > current_upper:
            dominant = "layout"
        rows.append({
            "lambda": weight, "case_id": case, "target": target, "K": budget,
            "repeat": int(case.split("_")[0][3:]), "n_train": len(scenario["train_ids"]),
            "training_loss": training_loss, "training_lower": training_lower,
            "direct_worst": direct, "direct_mean": float(direct_scores.mean()),
            "amplitude": amp, "fixed": fixed, "fixed_lower": fixed_lower, "fixed_upper": fixed_upper,
            "oracle": oracle, "oracle_lower": oracle_lower, "oracle_upper": oracle_upper,
            "amplitude_recovery": direct-amp, "redistribution_recovery": amp-fixed,
            "current_recovery": direct-fixed, "layout_recovery": fixed-oracle, "dominance": dominant,
            "layout": layout, "current_mA": current.tolist(),
        })
        heads.extend(individual(weight, case, subject, target, budget, layout, current) for subject in heldout)
    save_json(path, {"groups": rows, "individual": heads})
    return round(time.monotonic()-began, 2)


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(weight, rows, heads):
    paired = {(r["repeat"],r["n_train"],r["target"],r["K"]):r for r in rows}
    comparisons = [(r, paired[r["repeat"],r["n_train"],r["target"],6]) for r in rows if r["K"]==4]
    dominance = [r["dominance"] for r in rows]
    assert len(rows)==200 and len(comparisons)==100 and len(heads)==1600
    return {
        "lambda": weight, "group_plans": len(rows),
        "group_current_dominant": dominance.count("current"),
        "group_layout_dominant": dominance.count("layout"),
        "group_unresolved": dominance.count("unresolved"),
        "group_mean_current": mean(r["current_recovery"] for r in rows),
        "group_mean_layout": mean(r["layout_recovery"] for r in rows),
        "group_median_amplitude_share": median(r["amplitude_recovery"]/r["current_recovery"] for r in rows if r["current_recovery"]>EPS),
        "K6_training_better": sum(six["training_loss"]<four["training_lower"] for four,six in comparisons),
        "K6_direct_better": sum(six["direct_worst"]<four["direct_worst"]-EPS for four,six in comparisons),
        "K6_fixed_better": sum(six["fixed_upper"]<four["fixed_lower"] for four,six in comparisons),
        "individual_current_dominant": sum(r["current_recovery"]>r["layout_recovery"]+EPS for r in heads),
        "individual_fixed_fraction_median": median(r["fixed_recovery_fraction"] for r in heads if r["fixed_recovery_fraction"] is not None),
        "individual_free_fraction_median": median(r["free_recovery_fraction"] for r in heads if r["free_recovery_fraction"] is not None),
        "individual_fixed_fraction_n": sum(r["fixed_recovery_fraction"] is not None for r in heads),
        "individual_free_fraction_n": sum(r["free_recovery_fraction"] is not None for r in heads),
        "baseline_target_rmse_mV_m": mean(r["baseline_target_rmse"] for r in heads),
        "adapted_target_rmse_mV_m": mean(r["adapted_target_rmse"] for r in heads),
        "baseline_offtarget_rms_mV_m": mean(r["baseline_offtarget_rms"] for r in heads),
        "adapted_offtarget_rms_mV_m": mean(r["adapted_offtarget_rms"] for r in heads),
        "mean_target_rmse_change_mV_m": mean(r["adapted_target_rmse"]-r["baseline_target_rmse"] for r in heads),
        "mean_offtarget_rms_change_mV_m": mean(r["adapted_offtarget_rms"]-r["baseline_offtarget_rms"] for r in heads),
        "max_group_oracle_gap": max(r["oracle_upper"]-r["oracle_lower"] for r in rows),
        "max_fixed_gap": max(r["fixed_upper"]-r["fixed_lower"] for r in rows),
        "max_individual_oracle_gap": max(r["individual_oracle_gap"] for r in heads),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    groups = {}
    for scenario in read_json(STUDY / "results/plan_sources.json"):
        rep, _, side, target, budget = scenario["case"].split("_")
        groups.setdefault((rep,f"{side}_{target}",int(budget[1:])), []).append(scenario)
    assert len(groups) == 40 and all(len(group)==5 for group in groups.values())
    out = HERE / "results"
    checkpoints = out / "groups"
    checkpoints.mkdir(parents=True, exist_ok=True)
    all_jobs = [
        (weight,target,budget,scenarios,checkpoints/f"{weight}_{rep}_{target}_k{budget}.json")
        for weight in (MAIN_WEIGHT, 0.005, 0.05, 0.1)
        for (rep,target,budget),scenarios in sorted(groups.items())
    ]
    with ProcessPoolExecutor(max_workers=options.workers, initializer=initialize) as executor:
        jobs = {executor.submit(run_group,*job):job[-1].stem for job in all_jobs if not job[-1].exists()}
        print(f"{len(jobs)} groups to compute, {len(all_jobs)-len(jobs)} checkpoints found", flush=True)
        for i, future in enumerate(as_completed(jobs),1):
            print(f"{i}/{len(jobs)} {jobs[future]} completed in {future.result()} s",flush=True)
    results = []
    for weight in WEIGHTS:
        data = [read_json(job[-1]) for job in all_jobs if job[0]==weight]
        rows, heads = ([r for item in data for r in item[key]] for key in ("groups","individual"))
        report = summary(weight, rows, heads)
        if weight == MAIN_WEIGHT:
            assert (report["group_current_dominant"],report["group_layout_dominant"],
                    report["K6_direct_better"],report["K6_fixed_better"]) == (180,19,36,93)
            assert round(100*report["individual_free_fraction_median"],1)==64.7
            assert round(100*report["individual_fixed_fraction_median"],1)==98.2
            assert round(report["mean_target_rmse_change_mV_m"],3)==-0.620
            assert round(report["mean_offtarget_rms_change_mV_m"],3)==4.643
        save_csv(out/f"group_{weight}.csv",rows)
        save_csv(out/f"individual_{weight}.csv",heads)
        results.append(report)
    save_csv(out/"summary.csv",results)
    save_json(out/"summary.json",results)
    print(json.dumps(results,indent=2))


if __name__ == "__main__":
    main()
