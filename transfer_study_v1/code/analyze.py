"""Reconstruct frozen results and add model-specific oracle and dependence analyses.

Run with a NumPy/SciPy/pandas/matplotlib Python. Inputs are read-only. All
statistics describe this finite head-model library; no independent-plan tests.
"""
from pathlib import Path
import itertools, json, hashlib, csv, os, time, sys
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls, minimize_scalar

O=Path(__file__).resolve().parents[1]; R=O/'data/frozen' if (O/'data/frozen').exists() else O.parent
E=R/'external_replication_v1'; D=E/'generalization_oracle_decomposition_v1'
RESERVE=1e-9
def read(p): return json.loads(p.read_text())
def write(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows): pd.DataFrame(rows).to_csv(O/'results'/name,index=False)
def transform(L):
    T=np.zeros((14,len(L)-1))
    for j,e in enumerate(L[:-1]):
        if e: T[e-1,j]+=1
        if L[-1]: T[L[-1]-1,j]-=1
    return T
def physical(L,y):
    I=np.zeros(15); I[list(L[:-1])]=y; I[L[-1]]=-sum(y); return I
def feasible(I): return abs(I.sum())<1e-7 and abs(I).max()<=1+1e-8 and abs(I).sum()<=2+1e-8
def values(q,r,I): return np.einsum('i,nij,j->n',I[1:],q,I[1:])-2*r@I[1:]+1

def constrained(A,b):
    """Small convex QP; a dual lower bound remains valid even before convergence."""
    d=len(b); B=np.vstack([np.eye(d),-np.ones((1,d))])
    C=np.vstack([B,-B,np.array(list(itertools.product([-1.,1.],repeat=d+1)))@B])
    h=np.r_[np.ones(2*(d+1)),np.full(2**(d+1),2.)]
    fun=lambda y:float(1-2*b@y+y@A@y)
    jac=lambda y:2*(A@y-b)
    fit=minimize(fun,np.zeros(d),jac=jac,constraints={'type':'ineq','fun':lambda y:h-C@y,'jac':lambda y:-C},method='SLSQP',options={'ftol':1e-13,'maxiter':1000})
    y=fit.x
    if np.max(C@y-h)>1e-9: raise RuntimeError('QP primal infeasible')
    active=np.where(h-C@y<1e-6)[0]; lam=np.zeros(len(h))
    if len(active): lam[active]=nnls(C[active].T,-jac(y))[0]
    residual=jac(y)+C.T@lam
    lower=fun(y)+lam@(C@y-h)-residual@residual/(4*np.linalg.eigvalsh(A)[0])-RESERVE
    assert fun(y)-lower<1e-7, (fit.message,fun(y)-lower)
    return y,float(lower),fun(y)

def singleton_all(q,r,k):
    L=np.array(list(itertools.combinations(range(15),k))); T=np.stack([transform(l) for l in L])
    A=np.einsum('mai,ab,mbj->mij',T,q,T,optimize=True); b=np.einsum('a,mai->mi',r,T)
    eig=np.linalg.eigvalsh(A)[:,0]; assert eig.min()>1e-10
    y=np.linalg.solve(A,b[...,None])[...,0]
    residual=np.einsum('mij,mj->mi',A,y)-b
    obj=1-2*np.einsum('mi,mi->m',b,y)+np.einsum('mi,mij,mj->m',y,A,y)
    lo=obj-np.sum(residual**2,axis=1)/eig-RESERVE
    ok=(abs(y).max(1)<=1)&(abs(y.sum(1))<=1)&(abs(y).sum(1)+abs(y.sum(1))<=2)
    upper=np.where(ok,obj,np.inf); best=float(upper.min()); solves=0
    # Only layouts whose lower bound can beat the best feasible incumbent matter.
    for j in np.argsort(lo):
        if lo[j]>=best-1e-10: break
        if not ok[j]:
            y[j],lo[j],upper[j]=constrained(A[j],b[j]);best=min(best,float(upper[j]));solves+=1
    j=int(upper.argmin()); I=physical(L[j],y[j]);assert feasible(I)
    assert upper[j]-lo.min()<1e-7
    return {'K':k,'lower':float(lo.min()),'upper':float(upper[j]),'layout':L[j].tolist(),'current':I.tolist(),'layouts':len(L),'constrained_solves':solves}

def scalar(q,r,I):
    a=np.einsum('i,nij,j->n',I[1:],q,I[1:]);b=r@I[1:]
    hi=min(1/abs(I).max(),2/abs(I).sum());cand=[0.,1.,hi]+list(b/a)
    for i,j in itertools.combinations(range(len(a)),2):
        if abs(a[i]-a[j])>1e-14: cand.append(2*(b[i]-b[j])/(a[i]-a[j]))
    cand=np.array([x for x in cand if 0<=x<=hi]);v=(a[:,None]*cand**2-2*b[:,None]*cand+1).max(0);j=int(v.argmin())
    check=minimize_scalar(lambda x:float(max(a*x*x-2*b*x+1)),bounds=(0,hi),method='bounded',options={'xatol':1e-13})
    assert abs(check.fun-v[j])<1e-8
    return float(cand[j]),float(v[j])

def main():
    started=time.time()
    # Input protection is checked again at the end by verify.py.
    c=E/'qa_exclude_fz_v2/coefficients_38_no_Fz.npz';z=np.load(c);q,r=z['q'],z['r'];ids=z['subject_ids'].tolist();targets=z['target_names'].tolist()
    assert sha(c)==read(E/'qa_exclude_fz_v2/coefficient_manifest.json')['coefficient_file_sha256']
    baseline={x['case_id']:x for x in read(R/'cmpb_strengthening_v1/mean_plans.json')}
    old=pd.read_csv(R/'planning_increment_v1/three_stage.csv').set_index('case_id')
    cache=O/'results/individual_full_oracles.json'
    if cache.exists() and '--recompute-oracles' not in sys.argv: individual=read(cache)
    else:
        individual=[]
        for si,sid in enumerate(ids):
            for ti,t in enumerate(targets):
                for k in (4,6): individual.append({'subject':sid,'target':t,**singleton_all(q[si,ti],r[si,ti],k)})
            print('individual global oracles',si+1,'/38',round(time.time()-started,1),'s',flush=True)
        write(cache,individual)
    oracle={(x['subject'],x['target'],x['K']):x for x in individual}
    rows=[];headrows=[];source_records=[];max_scalar_error=0.;max_reconstruction=0.
    for p in sorted((E/'generalization_v1/learning_curve_results').glob('*.json')):
        s=read(p);case=s['case_id'];t=s['target'];k=s['K'];ti=targets.index(t);I=np.array(s['plan']['best_physical_currents_mA']);L=s['plan']['best_layout'];T=transform(L)
        assert feasible(I);tr=[ids.index(x) for x in s['train_ids']];te=[ids.index(x) for x in s['fixed_test_ids']]
        assert len(set(tr)&set(te))==0 and len(te)==8
        v=values(q[:,ti],r[:,ti],I);W=float(v[te].max());train=float(v[tr].max());max_reconstruction=max(max_reconstruction,abs(W-s['fixed_test_worst']),abs(train-s['plan']['upper']))
        assert max_reconstruction<1e-8
        f=read(D/'fixed_layout_results'/p.name);o=read(D/'oracle_results'/f"rep{s['repeat']:02}_{t}_k{k}.json")
        assert f['source_training_plan_sha256']==sha(p) and f['test_ids']==o['test_ids']==s['fixed_test_ids']
        F=f['fixed_layout_solution'];P=o['plan'];If=np.array(f['physical_currents_mA']);Io=np.array(P['best_physical_currents_mA'])
        assert feasible(If) and feasible(Io)
        assert abs(max(values(q[te,ti],r[te,ti],If))-F['upper'])<1e-8
        assert abs(max(values(q[te,ti],r[te,ti],Io))-P['upper'])<1e-8
        assert len(P['final_bounds'])==len(list(itertools.combinations(range(15),k)))
        assert s['plan']['joint_gap']<=.00100001 and P['joint_gap']<=.00100001
        alpha,S=scalar(q[te,ti],r[te,ti],I);max_scalar_error=max(max_scalar_error,abs(S-old.loc[case,'scale_upper']))
        # Reuse feasible better witnesses to make nesting explicit without clipping components.
        fu=min(float(F['upper']),S);fl=float(F['lower']);ou=min(float(P['upper']),fu);ol=float(P['global_lower'])
        fm=(fl+fu)/2;om=(ol+ou)/2
        assert fl<=fu+1e-8 and ol<=ou+1e-8 and S<=W+1e-8
        row={a:s[a] for a in ('case_id','repeat','n_train','target','K')}
        row.update(train=train,train_lower=s['plan']['global_lower'],W0=W,S=S,F=fm,O=om,F_lower=fl,F_upper=fu,O_lower=ol,O_upper=ou,alpha=alpha,A=W-S,D=S-fm,L=fm-om,C=W-fm,total=W-om,mean_loss=float(v[te].mean()),worst_subject=s['fixed_test_ids'][int(v[te].argmax())],current_l1=float(abs(I).sum()),current_l2=float(np.linalg.norm(I)),current_max=float(abs(I).max()),current_dominant=bool(W-fu>fu-ol-(fl-ou)),redistribution_dominant=bool(S-fu>W-S+RESERVE))
        # Correct interval dominance C_low > L_high (no independence assumption).
        row['current_dominant']=bool(W-fu>fu-ol)
        row['layout_dominant']=bool(fl-ou>W-fl)
        row['amplitude_fraction']=(W-S)/(W-fm)
        b=baseline[case]; BI=np.array(b['currents_mA']);bv=values(q[:,ti],r[:,ti],BI)
        assert abs(bv[te].max()-b['mean_test_worst'])<1e-8 and abs(bv[te].mean()-b['mean_test_mean'])<1e-8
        row.update(mean_planner_worst=float(bv[te].max()),mean_planner_mean=float(bv[te].mean()))
        local=[]
        for h in te:
            a_i,S_i=scalar(q[[h],ti],r[[h],ti],I);A_i=T.T@q[h,ti]@T;b_i=T.T@r[h,ti];y=np.linalg.solve(A_i,b_i);FI=physical(L,y)
            if feasible(FI):
                F_i=float(values(q[[h],ti],r[[h],ti],FI)[0]);res=A_i@y-b_i;F_lo=F_i-float(res@res/np.linalg.eigvalsh(A_i)[0])-RESERVE
            else: y,F_lo,F_i=constrained(A_i,b_i);FI=physical(L,y)
            oi=oracle[(ids[h],t,k)];O_i=(oi['lower']+oi['upper'])/2
            assert O_i<=F_i+2e-8 and F_i<=S_i+2e-8 and S_i<=v[h]+2e-8
            hr={a:row[a] for a in ('case_id','repeat','n_train','target','K')}
            hr.update(subject=ids[h],W0=float(v[h]),S=S_i,F=F_i,F_lower=F_lo,O=O_i,alpha=a_i,A=float(v[h]-S_i),D=S_i-F_i,L=F_i-O_i,C=float(v[h]-F_i),total=float(v[h]-O_i),mean_planner_loss=float(bv[h]))
            headrows.append(hr);local.append(hr)
        # max_i min_{adaptation_i} loss versus min_{common adaptation} max_i loss.
        row.update(ind_S=max(x['S'] for x in local),ind_F=max(x['F'] for x in local),ind_O=max(x['O'] for x in local))
        row.update(heterogeneity_S=S-row['ind_S'],heterogeneity_F=fm-row['ind_F'],heterogeneity_O=om-row['ind_O'])
        assert row['heterogeneity_F']>=-1e-5 and row['heterogeneity_O']>=-.0011
        rows.append(row)
        source_records.append({'case':case,'train_ids':s['train_ids'],'test_ids':s['fixed_test_ids'],'layout':L,'current':I.tolist(),'fixed_current':If.tolist(),'oracle_current':Io.tolist()})
    df=pd.DataFrame(rows);hd=pd.DataFrame(headrows);save('plans.csv',rows);save('model_specific.csv',headrows);write(O/'results/plan_sources.json',source_records)
    pairs=[]
    for key,g in df.groupby(['repeat','n_train','target']):
        a=g[g.K==4].iloc[0];b=g[g.K==6].iloc[0]
        p=dict(zip(['repeat','n_train','target'],key))
        for m in ['train','W0','S','F','O','A','D','L','C','total','mean_loss','mean_planner_worst','mean_planner_mean','current_l1','current_l2','current_max']:p['delta_'+m]=float(b[m]-a[m])
        p.update(train_certified=bool(b.train<a.train_lower),same_worst=bool(a.worst_subject==b.worst_subject),regret_higher_certified=bool(b.W0-b.O_upper>a.W0-a.O_lower),same_layout_current_higher_certified=bool(b.W0-b.F_upper>a.W0-a.F_lower))
        assert abs(p['delta_W0']-sum(p['delta_'+m] for m in ['O','A','D','L']))<1e-12
        pairs.append(p)
    pp=pd.DataFrame(pairs);save('budget_pairs.csv',pairs)
    groups=df.groupby(['target','K','n_train']).mean(numeric_only=True).reset_index();groups.to_csv(O/'results/strata.csv',index=False)
    split=df.groupby('repeat').agg(current_dominance=('current_dominant','mean'),redistribution_dominance=('redistribution_dominant','mean'),amplitude_fraction=('amplitude_fraction','median'),mean_C=('C','mean'),mean_L=('L','mean'),heterogeneity_F=('heterogeneity_F','mean'));split['budget_reversal_fraction']=pp.groupby('repeat').delta_W0.apply(lambda x:float((x>0).mean()));split.to_csv(O/'results/split_summary.csv')
    hg=hd.groupby(['subject','target','K']).mean(numeric_only=True).reset_index();hg.to_csv(O/'results/head_balanced.csv',index=False)
    # Head-balanced pairs avoid giving frequent test heads extra weight.
    hp=hd.pivot(index=['repeat','n_train','target','subject'],columns='K',values='W0');hp['delta']=hp[6]-hp[4];hdelta=hp.groupby('subject')['delta'].mean();hdelta.to_csv(O/'results/head_budget_delta.csv')
    coverage=hd.groupby('subject')['repeat'].nunique();coverage.to_csv(O/'results/head_test_coverage.csv')
    deletions=[]
    for sid in sorted(hd.subject.unique()):
        rem=hd[hd.subject!=sid];w=rem.groupby(['repeat','n_train','target','K']).W0.max().unstack('K');deletions.append({'deleted_head':sid,'remaining_pairs':len(w),'reversal_fraction':float((w[6]>w[4]).mean()),'mean_budget_delta':float((w[6]-w[4]).mean())})
    save('head_deletion.csv',deletions)
    # Split deletion is a finite-scenario stability measure, not a sampling CI.
    delete_split=[]
    for rep in range(10):
        a=df[df['repeat']!=rep];b=pp[pp['repeat']!=rep];delete_split.append({'deleted_split':rep,'current_dominance':float(a.current_dominant.mean()),'redistribution_dominance':float(a.redistribution_dominant.mean()),'budget_reversal':float((b.delta_W0>0).mean()),'amplitude_fraction_median':float(a.amplitude_fraction.median())})
    save('split_deletion.csv',delete_split)
    endpoints=[]
    for (rep,t,k),g in df.groupby(['repeat','target','K']):
        a=g[g.n_train==10].iloc[0];b=g[g.n_train==30].iloc[0];endpoints.append({'repeat':rep,'target':t,'K':k,'delta_test_n30_n10':float(b.W0-a.W0),'delta_train_n30_n10':float(b.train-a.train),'delta_gap_n30_n10':float((b.W0-b.train)-(a.W0-a.train))})
    save('learning_endpoints.csv',endpoints)
    # Worst-head removal (each plan separately) tests sensitivity to a single extremum.
    second=hd.groupby(['repeat','n_train','target','K']).W0.apply(lambda x:float(np.sort(x)[-2])).unstack('K')
    # Associations are descriptive and stratified; no regression-based causal claim.
    correlations=[]
    for (t,k),g in df.groupby(['target','K']):
        for m in ['train','current_l1','current_l2']:
            correlations.append({'target':t,'K':k,'descriptor':m,'spearman_with_test':float(g[[m,'W0']].corr(method='spearman').iloc[0,1])})
    save('correlations.csv',correlations)
    summary={'cases':len(df),'head_evaluations':len(hd),'unique_test_heads':int(hd.subject.nunique()),'test_repeat_coverage_range':[int(coverage.min()),int(coverage.max())],'training_better_K6':int(pp.train_certified.sum()),'test_worse_K6':int((pp.delta_W0>0).sum()),'test_worse_more_than_solver_tolerance':int((pp.delta_W0>.001).sum()),'regret_higher_K6_certified':int(pp.regret_higher_certified.sum()),'current_dominant':int(df.current_dominant.sum()),'layout_dominant':int(df.layout_dominant.sum()),'redistribution_dominant':int(df.redistribution_dominant.sum()),'amplitude_fraction_median':float(df.amplitude_fraction.median()),'same_worst_in_reversals':int(pp[pp.delta_W0>0].same_worst.sum()),'mean_components':{m:float(df[m].mean()) for m in ['A','D','L','C','total']},'mean_budget_components':{m:float(pp['delta_'+m].mean()) for m in ['train','W0','O','A','D','L','C','total','mean_loss']},'individual_mean_components':{m:float(hd[m].mean()) for m in ['A','D','L','C','total']},'individual_current_dominance':int((hd.C>hd.L+1e-8).sum()),'individual_redistribution_dominance':int((hd.D>hd.A+1e-8).sum()),'individual_amplitude_fraction_median':float((hd.A/hd.C).median()),'heterogeneity_penalty_means':{m:float(df['heterogeneity_'+m].mean()) for m in ['S','F','O']},'head_balanced_budget_delta':float(hdelta.mean()),'head_balanced_K6_worse_heads':int((hdelta>0).sum()),'second_worst_reversal_count':int((second[6]>second[4]).sum()),'mean_planner_worse_K6':int((pp.delta_mean_planner_worst>0).sum()),'minimax_better_worst_than_mean_planner':int((df.W0<df.mean_planner_worst).sum()),'mean_planner_better_mean':int((df.mean_planner_mean<df.mean_loss).sum()),'split_ranges':{m:[float(split[m].min()),float(split[m].max())] for m in split.columns},'head_deletion_ranges':{m:[float(min(x[m] for x in deletions)),float(max(x[m] for x in deletions))] for m in ['reversal_fraction','mean_budget_delta']},'split_deletion_ranges':{m:[float(min(x[m] for x in delete_split)),float(max(x[m] for x in delete_split))] for m in ['current_dominance','redistribution_dominance','budget_reversal','amplitude_fraction_median']},'maximum_loss_reconstruction_error':max_reconstruction,'maximum_scalar_difference_from_V5':max_scalar_error,'individual_global_max_gap':max(x['upper']-x['lower'] for x in individual),'individual_global_constrained_solves':sum(x['constrained_solves'] for x in individual),'elapsed_seconds':time.time()-started}
    assert summary['cases']==200 and summary['head_evaluations']==1600
    assert summary['test_worse_K6']==64 and summary['current_dominant']==180 and summary['redistribution_dominant']==128
    write(O/'results/summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
