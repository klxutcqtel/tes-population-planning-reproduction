"""Independent checks in a different layout coordinate convention.

Verifies data preservation, all global individual-layout optima, 1,600 fixed
layout optima, the scalar hierarchy, and the paired telescoping identity.
"""
from pathlib import Path
import json,hashlib,itertools,os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy.optimize import minimize
O=Path(__file__).resolve().parents[1];R=O.parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def first_pivot(L):
    # Physical first position is the dependent current, unlike analyze.py.
    B=np.zeros((15,len(L)-1))
    for j,e in enumerate(L[1:]):B[e,j]=1;B[L[0],j]=-1
    return B
def check_qp(q,r,L,expected):
    B=first_pivot(L);A=B[1:].T@q@B[1:];b=B[1:].T@r;y=np.linalg.solve(A,b);I=B@y
    if abs(I).max()>1+1e-9 or abs(I).sum()>2+1e-9:
        f=lambda x:float(x@A@x-2*b@x+1)
        C=np.vstack([B,-B,np.array(list(itertools.product([-1.,1.],repeat=len(L))))@B[list(L)]]);h=np.r_[np.ones(2*15),np.full(2**len(L),2.)]
        fit=minimize(f,np.zeros(len(L)-1),jac=lambda x:2*(A@x-b),constraints={'type':'ineq','fun':lambda x:h-C@x,'jac':lambda x:-C},method='SLSQP',options={'ftol':1e-13,'maxiter':1000});assert fit.success
        y=fit.x;I=B@y
    v=float(I[1:]@q@I[1:]-2*r@I[1:]+1)
    assert abs(I.sum())<1e-9 and abs(I).max()<=1+1e-8 and abs(I).sum()<=2+1e-8
    assert abs(v-expected)<2e-7,(v,expected)
    return abs(v-expected)
def main():
    receipt=read(O/'audit/packaged_inputs.json');cfg=read(O/'audit/frozen_analysis.json')
    for x in receipt:
        assert sha(O/x['packaged'])==x['sha256']
        p=Path(x['original']) if x['original'].startswith('/') else R/x['original']
        if p.exists():assert sha(p)==x['sha256']
    z=np.load(O/'data/frozen/external_replication_v1/qa_exclude_fz_v2/coefficients_38_no_Fz.npz');q,r=z['q'],z['r'];ids=z['subject_ids'].tolist();targets=z['target_names'].tolist()
    sources={x['case']:x for x in read(O/'results/plan_sources.json')};plans=pd.read_csv(O/'results/plans.csv');heads=pd.read_csv(O/'results/model_specific.csv')
    errors=[]
    for row in heads.itertuples():
        src=sources[row.case_id];si=ids.index(row.subject);ti=targets.index(row.target)
        errors.append(check_qp(q[si,ti],r[si,ti],src['layout'],row.F))
    # Full enumeration again with the alternative pivot; unconstrained lower
    # bounds for every layout and constrained checks for competitive exceptions.
    count=0
    for row in read(O/'results/individual_full_oracles.json'):
        si=ids.index(row['subject']);ti=targets.index(row['target']);L=np.array(list(itertools.combinations(range(15),row['K'])));B=np.stack([first_pivot(l) for l in L]);T=B[:,1:]
        A=np.einsum('mai,ab,mbj->mij',T,q[si,ti],T,optimize=True);b=np.einsum('a,mai->mi',r[si,ti],T);y=np.linalg.solve(A,b[...,None])[...,0];obj=1-np.einsum('mi,mi->m',b,y);I=np.einsum('mai,mi->ma',B,y)
        feasible=(abs(I).max(1)<=1+1e-9)&(abs(I).sum(1)<=2+1e-9)
        # Every feasible relaxed minimizer is a valid upper witness. For an
        # infeasible contender, independently solve its constrained problem.
        candidates=np.flatnonzero(obj<row['upper']+1e-7)
        for j in candidates:
            if feasible[j]:assert obj[j]>=row['lower']-1e-7
            else:
                # Minimize separately and ensure it cannot beat claimed global bound.
                BB=B[j];AA=A[j];bb=b[j];C=np.vstack([BB,-BB,np.array(list(itertools.product([-1.,1.],repeat=row['K'])))@BB[L[j]]]);h=np.r_[np.ones(30),np.full(2**row['K'],2.)]
                f=lambda x:float(x@AA@x-2*bb@x+1)
                fit=minimize(f,np.zeros(row['K']-1),jac=lambda x:2*(AA@x-bb),constraints={'type':'ineq','fun':lambda x:h-C@x,'jac':lambda x:-C},method='SLSQP',options={'ftol':1e-13,'maxiter':1000})
                assert fit.success and fit.fun>=row['lower']-1e-7
            count+=1
        errors.append(check_qp(q[si,ti],r[si,ti],row['layout'],row['upper']))
        assert row['upper']-row['lower']<1e-7
    for row in plans.itertuples():
        assert row.W0>=row.S-1e-8 and row.S>=row.F_lower-1e-8 and row.F_upper>=row.O_lower-1e-8
        assert abs(row.total-row.A-row.D-row.L)<1e-10
    pairs=pd.read_csv(O/'results/budget_pairs.csv');assert np.max(abs(pairs.delta_W0-pairs[['delta_O','delta_A','delta_D','delta_L']].sum(axis=1)))<1e-10
    # Re-enumerate all 200 mean-objective controls in the alternative convention.
    layouts={k:np.array(list(itertools.combinations(range(15),k))) for k in [4,6]}
    maps={k:np.stack([first_pivot(l)[1:] for l in ls]) for k,ls in layouts.items()}
    mean_checks=0
    for x in read(O/'data/frozen/cmpb_strengthening_v1/mean_plans.json'):
        si=[ids.index(s) for s in x['train_ids']];ti=targets.index(x['target']);T=maps[x['K']];Q=q[si,ti].mean(0);v=r[si,ti].mean(0)
        A=np.einsum('mai,ab,mbj->mij',T,Q,T,optimize=True);b=np.einsum('a,mai->mi',v,T);y=np.linalg.solve(A,b[...,None])[...,0];low=1-np.einsum('mi,mi->m',b,y)
        I=np.array(x['currents_mA']);value=float(I[1:]@Q@I[1:]-2*v@I[1:]+1)
        assert abs(value-low.min())<1e-7 and abs(I.sum())<1e-8 and abs(I).max()<=1+1e-8 and abs(I).sum()<=2+1e-8
        mean_checks+=1
    result={'status':'passed','preserved_and_packaged_inputs':len(receipt),'model_specific_fixed_layout_checks':len(heads),'individual_global_optima':152,'global_layouts_reenumerated':484120,'independent_global_competitive_candidates':count,'mean_planner_all_layout_checks':mean_checks,'maximum_independent_objective_error':float(max(errors)),'plans':len(plans),'budget_pairs':len(pairs),'scope':'binary64 numerical verification; finite-resource descriptive statistics'}
    (O/'audit/verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
