"""Convex minimax solver for nested 3/8/16 electrode sets.

x holds nonreference currents in mA; reference current is -sum(x).
The tangent LP supplies an independent global lower bound.
"""
import time
import numpy as np
from scipy.optimize import linprog
import cvxpy as cp

LOWER_NUMERICAL_RESERVE = 2e-6


def losses(x,Q,r):
    return np.einsum('a,nab,b->n',x,Q,x)-2*r@x+1.


def current_vector(x):
    return np.r_[-np.sum(x),x]


def current_checks(x,tol=1e-8):
    I=current_vector(x)
    return {'sum_mA':float(I.sum()),'max_abs_mA':float(np.max(np.abs(I))),
            'total_abs_mA':float(np.sum(np.abs(I))),
            'feasible':bool(np.max(np.abs(I))<=1+tol and np.sum(np.abs(I))<=2+tol)}


def _domain_lp(d,cuts_A,cuts_b):
    # z=(x, t_abs for all electrodes, epigraph).  Current t variables
    # linearize the L1 budget without changing the 3-electrode hexagon.
    nvar=2*d+2;epi=nvar-1
    rows=[];rhs=[]
    for k in range(d+1):
        v=np.zeros(nvar)
        if k==0:v[:d]=-1
        else:v[k-1]=1
        v[d+k]=-1;rows.append(v);rhs.append(0.)
        v=-v;v[d+k]=-1;rows.append(v);rhs.append(0.)
    v=np.zeros(nvar);v[d:d+d+1]=1;rows.append(v);rhs.append(2.)
    for a,b in zip(cuts_A,cuts_b):
        v=np.zeros(nvar);v[:d]=a;v[epi]=-1;rows.append(v);rhs.append(b)
    bounds=[(None,None)]*d+[(0,1)]*(d+1)+[(None,None)]
    objective=np.zeros(nvar);objective[epi]=1
    result=None
    for method,options in [('highs',{}),('highs-ipm',{'presolve':False}),
                           ('highs-ds',{'presolve':False})]:
        trial=linprog(objective,A_ub=np.array(rows),b_ub=np.array(rhs),
                      bounds=bounds,method=method,options=options)
        if trial.success:
            result=trial;break
    if result is None:raise RuntimeError('tangent LP: '+trial.message)
    return result


def solve(Q,r,lower_tolerance=2e-6,max_cuts=600,warm=None):
    start=time.perf_counter()
    Q=np.asarray(Q,float);r=np.asarray(r,float)
    n,d=r.shape
    if Q.shape!=(n,d,d):raise ValueError('coefficient shape')
    Q=(Q+Q.transpose(0,2,1))/2
    mineig=min(float(np.linalg.eigvalsh(z).min()) for z in Q)
    if mineig < -1e-9:raise ValueError('nonconvex Q')
    model_start=time.perf_counter()
    x=cp.Variable(d);t=cp.Variable()
    if warm is not None:
        candidate=np.asarray(warm,float).reshape(d)
        if current_checks(candidate)['feasible']:
            x.value=candidate
    currents=cp.hstack([-cp.sum(x),x])
    constraints=[cp.abs(currents)<=1,cp.norm1(currents)<=2]
    for i in range(n):constraints.append(cp.quad_form(x,cp.psd_wrap(Q[i]))-2*r[i]@x+1<=t)
    problem=cp.Problem(cp.Minimize(t),constraints)
    modeling_seconds=time.perf_counter()-model_start
    solve_start=time.perf_counter()
    initial_solver='CLARABEL'
    try:
        problem.solve(solver='CLARABEL',tol_gap_abs=1e-9,tol_feas=1e-9,max_iter=500,
                      warm_start=warm is not None)
    except cp.SolverError:
        initial_solver='SCS'
        try:
            problem.solve(solver='SCS',eps=1e-6,max_iters=20000,
                          warm_start=warm is not None)
        except cp.SolverError:
            initial_solver='zero_start'
    if x.value is None or not np.isfinite(x.value).all():
        best=np.zeros(d)
        initial_solver='zero_start'
    else:
        best=np.array(x.value,dtype=float).reshape(d)
        I=current_vector(best)
        scale=max(1.,float(np.max(np.abs(I))),float(np.sum(np.abs(I))/2))
        best=best/scale
    cvxpy_wall_seconds=time.perf_counter()-solve_start
    solver_internal_seconds=(float(problem.solver_stats.solve_time)
                             if problem.solver_stats is not None and problem.solver_stats.solve_time is not None else None)
    dual_weights=None
    if all(c.dual_value is not None for c in constraints[2:]):
        raw=np.maximum(0.,np.array([float(c.dual_value) for c in constraints[2:]]))
        if raw.sum()>0:
            dual_weights=(raw/raw.sum()).tolist()
    if not current_checks(best)['feasible']:raise RuntimeError('primal current infeasible')
    upper=float(max(losses(best,Q,r)))
    cut_A=[];cut_b=[];point=best.copy();iterations=0
    for iterations in range(1,max_cuts+1):
        f=losses(point,Q,r)
        grad=2*np.einsum('nij,j->ni',Q,point)-2*r
        cut_A.extend(grad)
        cut_b.extend(grad@point-f)
        lp=_domain_lp(d,cut_A,cut_b)
        lower=float(lp.fun)
        if upper-lower<=lower_tolerance:break
        point=np.array(lp.x[:d])
        if not current_checks(point,tol=1e-7)['feasible']:
            raise RuntimeError('tangent LP returned infeasible current')
        candidate=float(max(losses(point,Q,r)))
        if candidate<upper:
            upper=candidate;best=point.copy()
    else:raise RuntimeError(f'lower bound unfinished: {upper-lower}')
    conservative_lower=lower-LOWER_NUMERICAL_RESERVE
    return {'x':best.tolist(),'upper':upper,'lower':conservative_lower,
            'raw_lp_lower':lower,'lower_numerical_reserve':LOWER_NUMERICAL_RESERVE,
            'gap':upper-conservative_lower,
            'tangent_iterations':iterations,'seconds':time.perf_counter()-start,
            'currents':current_checks(best),'min_Q_eigenvalue':mineig,
            'initial_solver':initial_solver,'dual_weights':dual_weights,
            'modeling_seconds':modeling_seconds,'cvxpy_wall_seconds':cvxpy_wall_seconds,
            'solver_internal_seconds':solver_internal_seconds,
            'warm_start_requested':warm is not None}
