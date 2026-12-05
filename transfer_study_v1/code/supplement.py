"""Reconstruct nearby-budget sensitivity and export manuscript source tables."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parents[1];R=O/'data/frozen';E=R/'external_replication_v1';D=E/'generalization_oracle_decomposition_v1';C=E/'generalization_complexity_curve_v1'
def read(p):return json.loads(p.read_text())
z=np.load(E/'qa_exclude_fz_v2/coefficients_38_no_Fz.npz');q,r=z['q'],z['r'];ids=z['subject_ids'].tolist();ts=z['target_names'].tolist()
def vals(I,idx,ti):
    I=np.array(I);assert abs(I.sum())<1e-8 and abs(I).max()<=1+1e-8 and abs(I).sum()<=2+1e-8
    return np.einsum('i,nij,j->n',I[1:],q[idx,ti],I[1:])-2*r[idx,ti]@I[1:]+1
rows=[]
for rep,t,n,k in itertools.product(range(10),ts,[20,30],[3,4,5,6]):
    case=f'rep{rep:02d}_n{n}_{t}_k{k}';new=k in [3,5]
    s=read((C/'training_results' if new else E/'generalization_v1/learning_curve_results')/(case+'.json'))
    f=read((C if new else D)/'fixed_layout_results'/(case+'.json'))
    o=read((C if new else D)/'oracle_results'/f'rep{rep:02d}_{t}_k{k}.json')
    ti=ts.index(t);tr=[ids.index(x) for x in s['train_ids']];te=[ids.index(x) for x in s['fixed_test_ids']]
    assert not set(tr)&set(te) and len(te)==8 and f['test_ids']==o['test_ids']==s['fixed_test_ids']
    v=vals(s['plan']['best_physical_currents_mA'],tr,ti);w=vals(s['plan']['best_physical_currents_mA'],te,ti)
    assert abs(max(v)-s['plan']['upper'])<1e-8
    ff=f['fixed_layout_solution'];oo=o['plan'];assert oo['joint_gap']<=.00100001
    assert abs(max(vals(f['physical_currents_mA'],te,ti))-ff['upper'])<1e-8
    assert abs(max(vals(oo['best_physical_currents_mA'],te,ti))-oo['upper'])<1e-8
    fm=(ff['upper']+ff['lower'])/2;om=(oo['upper']+oo['global_lower'])/2
    rows.append(dict(repeat=rep,target=t,n_train=n,K=k,train=max(v),test=max(w),C=max(w)-fm,L=fm-om,total=max(w)-om))
d=pd.DataFrame(rows);d.to_csv(O/'results/complexity_profiles.csv',index=False)
count=0;best=[]
for _,g in d.groupby(['repeat','target','n_train']):
    g=g.sort_values('K');assert np.max(np.diff(g.train))<=.0011;count+=1;best.append(int(g.loc[g.test.idxmin(),'K']))
group=d.groupby(['target','n_train','K'])[['train','test','C','L','total']].mean().reset_index();group.to_csv(O/'results/complexity_strata.csv',index=False)

def table(df,name,labels=None,fmt='%.4f'):
    v=df.rename(columns=labels or {}).copy()
    for col in v.select_dtypes('object'):v[col]=v[col].str.replace('_',' ',regex=False)
    txt=v.to_latex(index=False,float_format=lambda x:fmt%x,escape=True,longtable=False)
    (O/'manuscript'/name).write_text(txt)
p=pd.read_csv(O/'results/plans.csv');h=pd.read_csv(O/'results/model_specific.csv');pairs=pd.read_csv(O/'results/budget_pairs.csv')
g=p.groupby(['target','K','n_train'])[['W0','A','D','L','amplitude_fraction','current_dominant']].mean().reset_index();table(g,'table_strata.tex',{'target':'Target','n_train':'n','W0':'W','amplitude_fraction':'A/C','current_dominant':'C dominant'})
g=pairs.groupby(['target','n_train'])[['delta_W0','delta_O','delta_A','delta_D','delta_L']].mean().reset_index();table(g,'table_budget.tex',{'target':'Target','n_train':'n','delta_W0':'Delta W','delta_O':'Delta O','delta_A':'Delta A','delta_D':'Delta D','delta_L':'Delta L'})
g=h.groupby(['target','K'])[['A','D','L']].mean().reset_index();g['C dominant']=h.groupby(['target','K']).apply(lambda x:float((x.C>x.L+1e-8).mean()),include_groups=False).values;table(g,'table_individual.tex',{'target':'Target'})
table(pd.read_csv(O/'results/split_summary.csv')[['repeat','current_dominance','redistribution_dominance','amplitude_fraction','budget_reversal_fraction']],'table_splits.tex',{'repeat':'Split','current_dominance':'C dominant','redistribution_dominance':'D dominant','amplitude_fraction':'Median A/C','budget_reversal_fraction':'K6 reversal'})
table(group,'table_complexity.tex',{'target':'Target','n_train':'n','train':'Train','test':'Test','total':'R'})
table(pd.read_csv(O/'results/correlations.csv'),'table_correlations.tex',{'target':'Target','descriptor':'Descriptor','spearman_with_test':'Spearman rho'})
(O/'audit/supplement_verification.json').write_text(json.dumps({'status':'passed','reconstructed_complexity_cases':len(d),'monotone_profiles':count,'best_observed_K_counts':{str(k):best.count(k) for k in [3,4,5,6]}},indent=2)+'\n')
print('Supplement data and six source tables generated')
