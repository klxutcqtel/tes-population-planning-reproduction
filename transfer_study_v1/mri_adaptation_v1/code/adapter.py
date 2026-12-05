"""Single-subject MRI-informed fixed-layout current planning.

This module accepts one subject's Q/r only. No cohort, held-out group oracle,
individual full-layout reference, training labels or reference scores enter it.
Currents and steps are in mA. It produces modeled engineering commands.
"""
import itertools
import numpy as np
from scipy.optimize import minimize

def loss(q,r,I):
    x=np.asarray(I)[1:]
    return float(1-2*r@x+x@q@x)

def balanced_round(I,layout,step):
    """Nearest balanced point among neighboring floor/ceil lattice values."""
    cap=round(1/step);totalcap=round(2/step)
    assert abs(cap*step-1)<1e-10 and abs(totalcap*step-2)<1e-10
    layout=list(layout);v=np.asarray(I)[layout]/step
    # Snap near-integer floating representations before defining neighbors.
    v=np.where(abs(v-np.rint(v))<1e-10,np.rint(v),v)
    options=[sorted(set([int(np.floor(x)),int(np.ceil(x))])) for x in v]
    candidates=[]
    for u in itertools.product(*options):
        if sum(u)!=0 or max(abs(x) for x in u)>cap or sum(abs(x) for x in u)>totalcap:continue
        distance=float(np.sum((np.array(u)-v)**2));candidates.append((distance,u))
    if not candidates:raise RuntimeError('No balanced feasible neighbor; do not emit unbalanced currents')
    _,u=min(candidates,key=lambda x:(round(x[0],12),x[1]))
    units=np.zeros(15,dtype=int);units[layout]=u
    return units

def continuous_fixed_layout(q,r,layout):
    layout=list(layout);d=len(layout)-1;B=np.zeros((15,d))
    for j,e in enumerate(layout[1:]):B[e,j]=1;B[layout[0],j]=-1
    T=B[1:];A=T.T@q@T;b=T.T@r
    assert np.linalg.eigvalsh(A)[0]>1e-10
    y=np.linalg.solve(A,b);I=B@y;constrained=False
    if abs(I).max()>1+1e-9 or abs(I).sum()>2+1e-9:
        C=np.vstack([B,-B,np.array(list(itertools.product([-1.,1.],repeat=len(layout))))@B[layout]])
        h=np.r_[np.ones(30),np.full(2**len(layout),2.)]
        fit=minimize(lambda u:float(1-2*b@u+u@A@u),np.zeros(d),jac=lambda u:2*(A@u-b),constraints={'type':'ineq','fun':lambda u:h-C@u,'jac':lambda u:-C},method='SLSQP',options={'ftol':1e-13,'maxiter':1000})
        if not fit.success or np.max(C@fit.x-h)>1e-8:raise RuntimeError(str(fit.message))
        y=fit.x;I=B@y;constrained=True
    assert abs(I.sum())<1e-8 and abs(I).max()<=1+1e-8 and abs(I).sum()<=2+1e-8
    return I,constrained

def adapt(q,r,layout,original,step=.01):
    """Return integer commands and candidate scores using one model only."""
    q=np.asarray(q);r=np.asarray(r)
    assert q.shape==(14,14) and r.shape==(14,) and len(set(layout))==len(layout)
    original=np.asarray(original)
    assert original.shape==(15,) and np.isfinite(q).all() and np.isfinite(r).all() and np.isfinite(original).all()
    assert abs(original.sum())<1e-8 and abs(original).max()<=1+1e-8 and abs(original).sum()<=2+1e-8
    assert all(abs(x)<1e-10 for i,x in enumerate(original) if i not in layout)
    ideal,constrained=continuous_fixed_layout(q,r,layout)
    x=original[1:];a=float(x@q@x);b=float(r@x)
    if abs(original).max()<1e-15 or a<1e-20:alpha=0.
    else:
        hi=min(1/abs(original).max(),2/abs(original).sum());alpha=float(np.clip(b/a,0,hi))
    units={'baseline':balanced_round(original,layout,step),'amplitude':balanced_round(alpha*original,layout,step),'redistribution':balanced_round(ideal,layout,step)}
    scores={name:loss(q,r,u*step) for name,u in units.items()}
    # Deterministic no-worsening fallback; the MRI model can evaluate candidates.
    selected=min(scores,key=lambda name:round(scores[name],12))
    return {'units':units,'scores':scores,'selected':selected,'selected_units':units[selected], 'continuous':ideal,'continuous_loss':loss(q,r,ideal),'alpha':alpha,'constrained':constrained}
