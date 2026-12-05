"""Reusable DPP CVXPY minimax template with v2 tangent-LP lower certificate."""
import time
import warnings

import cvxpy as cp
import numpy as np

from solver_legacy import _domain_lp, current_checks, current_vector, losses, LOWER_NUMERICAL_RESERVE


def factors(q):
    q = np.asarray(q, float)
    q = (q + np.swapaxes(q, -1, -2))/2
    eig = np.linalg.eigvalsh(q)
    if eig.min() < -1e-9:
        raise ValueError(f"significantly nonconvex Q: {eig.min()}")
    out = np.zeros_like(q)
    cholesky_count = 0
    psd_count = 0
    for i, a in enumerate(q):
        try:
            out[i] = np.linalg.cholesky(a).T
            cholesky_count += 1
        except np.linalg.LinAlgError:
            values, vectors = np.linalg.eigh(a)
            if values.min() < -1e-9:
                raise ValueError("negative eigenvalue in PSD factorization")
            out[i] = np.diag(np.sqrt(np.maximum(values, 0))) @ vectors.T
            psd_count += 1
    reconstruction = float(np.max(np.abs(np.matmul(np.swapaxes(out,-1,-2),out)-q)))
    if reconstruction > 1e-7:
        raise ValueError(f"factor reconstruction residual {reconstruction}")
    return out, {"min_Q_eigenvalue":float(eig.min()),"factor_reconstruction_max_abs":reconstruction,
                 "cholesky_count":cholesky_count,"semidefinite_factor_count":psd_count}


class TemplateSolver:
    def __init__(self, count, dim):
        t0=time.perf_counter()
        self.count,self.dim=count,dim
        self.x=cp.Variable(dim)
        self.epi=cp.Variable()
        self.c=cp.Parameter((count,dim,dim))
        self.r=cp.Parameter((count,dim))
        currents=cp.hstack([-cp.sum(self.x),self.x])
        self.constraints=[cp.abs(currents)<=1,cp.norm1(currents)<=2]
        for i in range(count):
            self.constraints.append(cp.sum_squares(self.c[i] @ self.x)-2*self.r[i]@self.x+1<=self.epi)
        self.problem=cp.Problem(cp.Minimize(self.epi),self.constraints)
        if not self.problem.is_dcp(dpp=True):
            raise RuntimeError("reusable template is not DPP compliant")
        self.build_seconds=time.perf_counter()-t0
        self.calls=0

    def solve(self,Q,r,lower_tolerance=2e-6,max_cuts=600,warm=None):
        started=time.perf_counter()
        Q=np.asarray(Q,float);r=np.asarray(r,float)
        if Q.shape!=(self.count,self.dim,self.dim) or r.shape!=(self.count,self.dim):
            raise ValueError("coefficient shape changed; new template required")
        factor_started=time.perf_counter()
        c,fac=factors(Q)
        factor_seconds=time.perf_counter()-factor_started
        assign_started=time.perf_counter()
        self.c.value=c
        self.r.value=r
        assignment_seconds=time.perf_counter()-assign_started
        if warm is not None and current_checks(np.asarray(warm))['feasible']:
            self.x.value=np.asarray(warm,float).reshape(self.dim)
        first_compile=self.calls==0
        cvx_started=time.perf_counter()
        initial_solver='CLARABEL'
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                self.problem.solve(solver='CLARABEL',tol_gap_abs=1e-9,tol_feas=1e-9,max_iter=500,
                                   warm_start=warm is not None)
            except cp.SolverError:
                initial_solver='SCS'
                try:
                    self.problem.solve(solver='SCS',eps=1e-6,max_iters=20000,
                                       warm_start=warm is not None)
                except cp.SolverError:
                    initial_solver='zero_start'
        cvx_wall=time.perf_counter()-cvx_started
        self.calls+=1
        if self.x.value is None or not np.isfinite(self.x.value).all():
            best=np.zeros(self.dim)
            initial_solver='zero_start'
        else:
            best=np.asarray(self.x.value,float).reshape(self.dim)
            i=current_vector(best)
            best/=max(1.,float(np.abs(i).max()),float(np.abs(i).sum()/2))
        if not current_checks(best)['feasible']:
            raise RuntimeError("primal current infeasible")
        weights=None
        if all(c.dual_value is not None for c in self.constraints[2:]):
            raw=np.maximum(0.,np.array([float(c.dual_value) for c in self.constraints[2:]]))
            if raw.sum()>0:
                weights=(raw/raw.sum()).tolist()
        upper=float(max(losses(best,Q,r)))
        cut_A=[];cut_b=[];point=best.copy()
        lp_started=time.perf_counter()
        for iterations in range(1,max_cuts+1):
            f=losses(point,Q,r)
            grad=2*np.einsum('nij,j->ni',Q,point)-2*r
            cut_A.extend(grad)
            cut_b.extend(grad@point-f)
            lp=_domain_lp(self.dim,cut_A,cut_b)
            lower=float(lp.fun)
            if upper-lower<=lower_tolerance:
                break
            point=np.asarray(lp.x[:self.dim])
            if not current_checks(point,tol=1e-7)['feasible']:
                raise RuntimeError("tangent LP current infeasible")
            candidate=float(max(losses(point,Q,r)))
            if candidate<upper:
                upper=candidate;best=point.copy()
        else:
            raise RuntimeError(f"tangent lower bound unfinished: {upper-lower}")
        lp_seconds=time.perf_counter()-lp_started
        lower=lower-LOWER_NUMERICAL_RESERVE
        total=time.perf_counter()-started
        return {"x":best.tolist(),"upper":upper,"lower":lower,"raw_lp_lower":lower+LOWER_NUMERICAL_RESERVE,
                "lower_numerical_reserve":LOWER_NUMERICAL_RESERVE,"gap":upper-lower,
                "tangent_iterations":iterations,"seconds":total,"currents":current_checks(best),
                "min_Q_eigenvalue":fac["min_Q_eigenvalue"],"factor_reconstruction_max_abs":fac["factor_reconstruction_max_abs"],
                "cholesky_count":fac["cholesky_count"],"semidefinite_factor_count":fac["semidefinite_factor_count"],
                "initial_solver":initial_solver,"dual_weights":weights,"modeling_seconds":self.build_seconds if first_compile else 0.,
                "cvxpy_wall_seconds":cvx_wall,"solver_internal_seconds":float(self.problem.solver_stats.solve_time) if self.problem.solver_stats and self.problem.solver_stats.solve_time is not None else None,
                "first_template_call":first_compile,"factor_seconds":factor_seconds,"parameter_assignment_seconds":assignment_seconds,
                "tangent_lp_seconds":lp_seconds,"total_template_build_seconds":self.build_seconds,
                "warnings":[str(w.message) for w in caught],"warm_start_requested":warm is not None,
                "dpp_confirmed":True}
