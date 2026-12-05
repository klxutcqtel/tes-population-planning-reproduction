"""Online finite-library search with shared bounds, lazy witnesses and bounded mixing."""
import heapq
import json
import statistics
import time

import numpy as np

from kernel import Task, normalized_weights, PLAN
from solver_v3 import TemplateSolver, losses


def physical_currents(layout, y, n):
    physical = np.zeros(n)
    physical[list(layout[:-1])] = y
    physical[layout[-1]] = -float(np.sum(y))
    return physical


class Search:
    def __init__(self, task: Task, method: str, trace=False):
        self.task, self.method, self.trace_enabled = task, method, trace
        self.m = len(task.layouts)
        self.lazy = method in ("v2_s", "v2_sm", "v2_s_no_upper", "v2_s_global")
        self.mix = method == "v2_sm"
        self.upper_candidates = method != "v2_s_no_upper"
        self.global_start = method in ("global_warm", "eager_cross", "v2_s_global")
        self.cross = method in ("eager_cross", "v2_s", "v2_sm", "v2_s_eager", "v2_s_no_upper", "v2_s_global")
        self.eager = method in ("eager_cross", "v2_s_eager")
        self.components = {k: 0. for k in ("coefficient_load", "layout_coefficient_prepare", "single_subject_bounds",
                    "global_relaxation", "witness_quadratic", "witness_management_heap", "cvxpy_modeling",
                    "cvxpy_wall", "solver_internal_reported", "tangent_and_other_solver", "full_library_candidate_scan",
                    "certificate_audit", "template_build", "factorization", "parameter_assignment", "tangent_lp")}
        self.components["coefficient_load"] = task.load_seconds
        self.components["layout_coefficient_prepare"] = task.prepare_seconds
        self.layout_template = TemplateSolver(len(task.ids), task.k-1)
        self.global_template = TemplateSolver(len(task.ids), task.n-1) if self.global_start else None
        self.components["template_build"] = self.layout_template.build_seconds + (self.global_template.build_seconds if self.global_template else 0.)
        self.qcount = 0
        self.singular = 0
        self.max_residual = 0.
        self.full_scans = 0
        self.solver_calls = 0
        self.layout_solves = 0
        self.full_solve_seconds = []
        self.trace = []
        self.full_solve_records = {}
        self.pool = []
        self.pool_names = []
        self.eager_y = {}
        self.eager_candidate_done = np.zeros(self.m, int)
        self.witness_values = [dict() for _ in range(self.m)]
        self.best = float("inf")
        self.best_layout = None
        self.best_y = None
        self.best_source = None
        self.solved = np.zeros(self.m, bool)
        self.mix_attempted = np.zeros(self.m, bool)
        self.base_candidate_done = np.zeros(self.m, bool)
        self.applied = np.zeros(self.m, int)
        self.version = np.zeros(self.m, int)
        self.bound_source = ["" for _ in range(self.m)]
        self.heap = []

    def _record_stats(self, stats):
        self.qcount += stats["instances"]
        self.singular += stats["singular_fallbacks"]
        self.max_residual = max(self.max_residual, stats["max_stationarity_residual"])

    def _log(self, event, k=None, **extra):
        if not self.trace_enabled:
            return
        min_l = float(np.min(self.L))
        row = {"event": event, "method": self.method, "n": self.task.n, "side": self.task.side,
               "lambda": self.task.lam, "layout_index": k,
               "layout": list(self.task.layouts[k]) if k is not None else None,
               "U": self.best if np.isfinite(self.best) else None,
               "global_min_recorded_L": min_l, "threshold_U_minus_tau": self.best-PLAN["tau"] if np.isfinite(self.best) else None,
               "layout_L": float(self.L[k]) if k is not None else None,
               "layout_bound_source": self.bound_source[k] if k is not None else None,
               "still_below_threshold": int(np.count_nonzero(self.L < self.best-PLAN["tau"])) if np.isfinite(self.best) else self.m,
               "layout_solves": self.layout_solves, "group_solver_calls": self.solver_calls,
               "quadratic_evaluations": self.qcount, "full_scans": self.full_scans}
        row.update(extra)
        self.trace.append(row)

    def _heap_push(self, k):
        self.version[k] += 1
        heapq.heappush(self.heap, (float(self.L[k]), int(k), int(self.version[k])))

    def _heap_pop(self):
        started = time.perf_counter()
        while self.heap:
            l, k, v = heapq.heappop(self.heap)
            if v == self.version[k] and not self.solved[k]:
                self.components["witness_management_heap"] += time.perf_counter()-started
                return k
        self.components["witness_management_heap"] += time.perf_counter()-started
        return None

    def _update_best(self, k, y, source):
        started = time.perf_counter()
        currents = physical_currents(self.task.layouts[k], y, self.task.n)
        scale = max(1., float(np.max(np.abs(currents))), float(np.sum(np.abs(currents))/2))
        feasible_y = np.asarray(y, float) / scale
        currents = physical_currents(self.task.layouts[k], feasible_y, self.task.n)
        assert abs(currents.sum()) < 1e-8 and np.max(np.abs(currents)) <= 1+1e-8 and np.sum(np.abs(currents)) <= 2+1e-8
        upper = float(np.max(losses(feasible_y, self.task.ql[k], self.task.rl[k])))
        self.full_scans += 1
        self.components["full_library_candidate_scan"] += time.perf_counter()-started
        changed = upper < self.best - 1e-12
        if changed:
            self.best, self.best_layout, self.best_y, self.best_source = upper, k, feasible_y.copy(), source
        return upper, changed

    def _warm(self, k):
        if self.best_y is None:
            return None
        old = physical_currents(self.task.layouts[self.best_layout], self.best_y, self.task.n)
        y = old[list(self.task.layouts[k][:-1])].copy()
        currents = np.r_[y, -y.sum()]
        y /= max(1., float(np.max(np.abs(currents))), float(np.sum(np.abs(currents))/2))
        return y

    def _solve(self, k=None, global_relaxation=False):
        started = time.perf_counter()
        if global_relaxation:
            z = self.global_template.solve(self.task.q, self.task.r)
        else:
            z = self.layout_template.solve(self.task.ql[k], self.task.rl[k], warm=self._warm(k))
        wall = time.perf_counter()-started
        self.solver_calls += 1
        self.components["cvxpy_modeling"] += z["modeling_seconds"]
        self.components["cvxpy_wall"] += z["cvxpy_wall_seconds"]
        self.components["solver_internal_reported"] += z["solver_internal_seconds"] or 0.
        self.components["factorization"] += z["factor_seconds"]
        self.components["parameter_assignment"] += z["parameter_assignment_seconds"]
        self.components["tangent_lp"] += z["tangent_lp_seconds"]
        self.components["tangent_and_other_solver"] += max(0., wall-z["cvxpy_wall_seconds"]-z["factor_seconds"]-z["parameter_assignment_seconds"]-z["tangent_lp_seconds"])
        if global_relaxation:
            self.components["global_relaxation"] += wall
            self._log("global_relaxation", solver_wall_seconds=wall,
                      solver_internal_seconds=z["solver_internal_seconds"],
                      warm_start_requested=z["warm_start_requested"],first_template_call=z["first_template_call"],
                      factor_reconstruction_max_abs=z["factor_reconstruction_max_abs"],warnings=z["warnings"])
        else:
            self.layout_solves += 1
            self.full_solve_seconds.append(wall)
            y = np.asarray(z["x"])
            upper, changed = self._update_best(k, y, "full_layout_solve")
            self.L[k] = max(self.L[k], z["lower"])
            self.bound_source[k] = "full_layout_tangent_LP"
            self.solved[k] = True
            self.full_solve_records[str(k)] = {"lower": z["lower"], "upper": z["upper"],
                    "raw_lp_lower": z["raw_lp_lower"], "lp_gap": z["gap"],
                    "current_mA": z["x"], "warm_start_requested": z["warm_start_requested"]}
            self._log("solve_layout", k, solver_wall_seconds=wall,
                      solver_internal_seconds=z["solver_internal_seconds"],
                      warm_start_requested=z["warm_start_requested"], upper=upper,
                      improved_incumbent=changed, lower=z["lower"],first_template_call=z["first_template_call"],
                      factor_reconstruction_max_abs=z["factor_reconstruction_max_abs"],warnings=z["warnings"])
        return z

    def _add_witness(self, weights, source):
        if weights is None:
            return None
        w = normalized_weights(weights, len(self.task.ids))
        for old in self.pool:
            if np.max(np.abs(w-old)) < 1e-7:
                return None
        self.pool.append(w)
        self.pool_names.append(source)
        return len(self.pool)-1

    def _witness_all(self, index):
        started = time.perf_counter()
        bounds, ys, stats = self.task.witness_all(self.pool[index])
        self.components["witness_quadratic"] += time.perf_counter()-started
        self._record_stats(stats)
        self.eager_y[index] = ys
        improved = bounds > self.L
        self.L = np.maximum(self.L, bounds)
        for k in np.where(improved)[0]:
            self.bound_source[k] = self.pool_names[index]
        self.applied[:] = len(self.pool)
        self._log("witness_all", witness=self.pool_names[index], improved_layout_count=int(improved.sum()))

    def _witness_one(self, k, index, try_upper=True):
        started = time.perf_counter()
        b, y, stats = self.task.witness_one(k, self.pool[index])
        self.components["witness_quadratic"] += time.perf_counter()-started
        self._record_stats(stats)
        self.witness_values[k][index] = b
        old = float(self.L[k])
        if b > self.L[k]:
            self.L[k] = b
            self.bound_source[k] = self.pool_names[index]
        upper_changed = False
        if try_upper and self.upper_candidates and stats["singular_fallbacks"] == 0 and self.L[k] < self.best-PLAN["tau"]:
            _, upper_changed = self._update_best(k, y, f"witness_candidate:{self.pool_names[index]}")
        self._log("witness_one", k, witness=self.pool_names[index], witness_bound=b,
                  bound_improvement=float(self.L[k]-old), upper_improved=upper_changed,
                  singular_fallback=stats["singular_fallbacks"])
        return b, upper_changed

    def _base_candidate(self, k):
        if self.base_candidate_done[k] or not self.upper_candidates or not np.isfinite(self.best):
            return
        self.base_candidate_done[k] = True
        if self.L[k] >= self.best-PLAN["tau"]:
            return
        upper, changed = self._update_best(k, self.base_y[k], f"single_subject:{self.base_subject[k]}")
        self._log("base_candidate", k, candidate_upper=upper, upper_improved=changed)

    def _eager_candidates(self, k):
        if self.lazy or not self.upper_candidates or not np.isfinite(self.best):
            return
        for index in range(int(self.eager_candidate_done[k]), len(self.pool)):
            if self.L[k] >= self.best-PLAN["tau"]:
                break
            if index in self.eager_y:
                upper, changed = self._update_best(k, self.eager_y[index][k],
                                                   f"eager_witness_candidate:{self.pool_names[index]}")
                self._log("eager_witness_candidate", k, witness=self.pool_names[index],
                          candidate_upper=upper, upper_improved=changed)
            self.eager_candidate_done[k] = index+1

    def _mix_here(self, k):
        if self.mix_attempted[k] or len(self.pool) < 2:
            return False
        self.mix_attempted[k] = True
        values = self.witness_values[k]
        if len(values) < 2:
            return False
        a = max(values, key=lambda j: (values[j], -j))
        b = next((j for j in range(len(self.pool)-1, -1, -1)
                  if j != a and np.max(np.abs(self.pool[j]-self.pool[a])) > 1e-7), None)
        if b is None:
            return False
        start_bound = float(self.L[k])
        started = time.perf_counter()
        budget = 0.1 * statistics.median(self.full_solve_seconds[-5:]) if self.full_solve_seconds else float("inf")
        used = 0
        for alpha in PLAN["mixture_alphas"]:
            if used and time.perf_counter()-started >= budget:
                break
            w = (1-alpha)*self.pool[a] + alpha*self.pool[b]
            index = self._add_witness(w, f"mix:{k}:{a}:{b}:{alpha}")
            if index is None:
                continue
            old = float(self.L[k])
            _, upper_changed = self._witness_one(k, index)
            used += 1
            self.applied[k] = len(self.pool)
            if self.L[k] <= old+1e-12 and not upper_changed:
                self.pool.pop(); self.pool_names.pop(); self.witness_values[k].pop(index, None)
                self.applied[k] = len(self.pool)
            if self.L[k] >= self.best-PLAN["tau"]:
                break
        self._log("mixture_attempt", k, tested=used, budget_seconds=budget,
                  elapsed_seconds=time.perf_counter()-started, bound_gain=float(self.L[k]-start_bound))
        return self.L[k] > start_bound+1e-8

    def run(self):
        started_total = time.perf_counter()
        self.L, self.base_subject, self.base_y, stats, secs = self.task.initial_bounds()
        self.components["single_subject_bounds"] = secs
        self._record_stats(stats)
        self.bound_source = [f"single_subject:{j}" for j in self.base_subject]
        self.heap = [(float(self.L[k]), k, 0) for k in range(self.m)]
        heapq.heapify(self.heap)
        self._log("initial_bounds", instances=stats["instances"], seconds=secs)
        if self.global_start:
            global_solution = self._solve(global_relaxation=True)
            index = self._add_witness(global_solution["dual_weights"], "global_relaxation")
            if index is not None and not self.lazy:
                self._witness_all(index)
                self.heap = [(float(self.L[k]), k, int(self.version[k])) for k in range(self.m)]
                heapq.heapify(self.heap)
        while True:
            k = self._heap_pop()
            if k is None:
                break
            if self.L[k] >= self.best-PLAN["tau"]:
                self._log("global_stop", k, certificate=float(self.best-np.min(self.L)))
                break
            if self.layout_solves > 0:
                self._base_candidate(k)
                if self.L[k] >= self.best-PLAN["tau"]:
                    self._log("prune_after_base_candidate", k)
                    self._heap_push(k)
                    continue
            self._eager_candidates(k)
            if self.L[k] >= self.best-PLAN["tau"]:
                self._log("prune_after_eager_candidate", k)
                self._heap_push(k)
                continue
            old = float(self.L[k])
            if self.lazy:
                for index in range(int(self.applied[k]), len(self.pool)):
                    self._witness_one(k, index)
                    if self.L[k] >= self.best-PLAN["tau"]:
                        break
                self.applied[k] = len(self.pool)
                if self.L[k] >= self.best-PLAN["tau"]:
                    self._log("prune_after_lazy_witness", k)
                    self._heap_push(k)
                    continue
                if self.L[k] > old+1e-10:
                    self._heap_push(k)
                    continue
            if self.mix and self._mix_here(k):
                self._heap_push(k)
                continue
            if self.L[k] >= self.best-PLAN["tau"]:
                self._heap_push(k)
                continue
            z = self._solve(k)
            if self.cross and z["dual_weights"] is not None:
                index = self._add_witness(z["dual_weights"], f"layout:{k}")
                if index is not None and self.eager:
                    self._witness_all(index)
                    self.heap = [(float(self.L[j]), j, int(self.version[j])) for j in range(self.m) if not self.solved[j]]
                    heapq.heapify(self.heap)
        audit_started = time.perf_counter()
        lower = float(np.min(self.L))
        gap = float(self.best-lower)
        assert gap <= PLAN["tau"]+1e-8
        assert self.best_layout is not None and self.best_y is not None
        current = physical_currents(self.task.layouts[self.best_layout], self.best_y, self.task.n)
        assert abs(current.sum()) < 1e-8 and np.max(np.abs(current)) <= 1+1e-8 and np.sum(np.abs(current)) <= 2+1e-8
        assert abs(max(losses(self.best_y, self.task.ql[self.best_layout], self.task.rl[self.best_layout]))-self.best) < 1e-7
        self.components["certificate_audit"] += time.perf_counter()-audit_started
        self._log("complete", certificate=gap)
        return {"n": self.task.n, "k": self.task.k, "side": self.task.side, "lambda": self.task.lam, "method": self.method,
                "layout_count": self.m, "layout_solves": self.layout_solves, "group_solver_calls": self.solver_calls,
                "witness_count": len(self.pool), "quadratic_evaluations": self.qcount,
                "singular_fallbacks": self.singular, "max_stationarity_residual": self.max_residual,
                "full_library_scans": self.full_scans, "upper": self.best, "global_lower": lower,
                "joint_gap": gap, "best_layout": list(self.task.layouts[self.best_layout]),
                "best_physical_currents_mA": current.tolist(), "best_source": self.best_source,
                "elapsed_excluding_coefficient_load": time.perf_counter()-started_total,
                "total_seconds_including_common_input": time.perf_counter()-started_total+self.task.load_seconds+self.task.prepare_seconds+self.components["template_build"],
                "components_seconds": self.components, "trace": self.trace,
                "final_bounds": self.L.tolist(), "final_bound_sources": self.bound_source,
                "witness_weights": [w.tolist() for w in self.pool], "witness_names": self.pool_names,
                "full_solve_records": self.full_solve_records}
