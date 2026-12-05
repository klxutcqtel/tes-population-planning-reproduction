"""Replay serialized integer commands independently of the adapter's scores."""
from pathlib import Path
import json,hashlib,subprocess,sys
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
z=np.load(O/'data/coefficients.npz');ids=z['subject_ids'].tolist();ts=z['target_names'].tolist();names=z['candidate_names'].tolist();q,r=z['q'],z['r']
frozen=read(O/'audit/input_manifest.json')
for name,x in frozen['inputs'].items():assert hashlib.sha256((O/'data'/name).read_bytes()).hexdigest()==x['sha256']
assert hashlib.sha256((O/'PROTOCOL.md').read_bytes()).hexdigest()==frozen['protocol_sha256']
df=pd.read_csv(O/'results/evaluations.csv').set_index(['case_id','subject','step_mA']);sources={x['case']:x for x in read(O/'data/prescriptions.json')};commands=read(O/'results/current_commands.json');baseline_by_case={};errors=[];n=0
for c in commands:
    step=c['step_mA'];row=df.loc[(c['case_id'],c['subject'],step)];src=sources[c['case_id']]
    assert c['subject'] in src['test_ids'] and c['subject'] not in src['train_ids'] and c['allowed_layout']==src['layout']
    h=ids.index(c['subject']);t=ts.index(c['target'])
    for field,score in [('baseline_units','baseline_loss'),('amplitude_units','amplitude_loss'),('redistribution_units','redistribution_loss'),('adapted_units','adapted_loss')]:
        u=c[field];assert len(u)==15 and all(isinstance(x,int) for x in u)
        assert sum(u)==0 and max(abs(x) for x in u)<=round(1/step) and sum(abs(x) for x in u)<=round(2/step)
        assert all(x==0 for i,x in enumerate(u) if i not in c['allowed_layout'])
        I=np.array(u)*step;x=I[1:]
        v=float(1-2*r[h,t]@x+np.dot(x,q[h,t]@x));errors.append(abs(v-row[score]));assert abs(v-row[score])<1e-10
    assert np.max(abs(np.array(c['adapted_mA'])-np.array(c['adapted_units'])*step))<1e-12
    assert row.adapted_loss<=min(row.baseline_loss,row.amplitude_loss,row.redistribution_loss)+1e-10
    assert abs(row.full_recovery-(row.baseline_loss-row.adapted_loss)/(row.baseline_loss-row.full_oracle))<1e-10
    key=(c['case_id'],step)
    if key in baseline_by_case:assert baseline_by_case[key]==c['baseline_units']
    baseline_by_case[key]=c['baseline_units'];n+=1
# Exercise the standalone new-model interface with just one Q/r, layout and baseline.
c=next(x for x in commands if x['step_mA']==.01);src=sources[c['case_id']];h=ids.index(c['subject']);t=ts.index(c['target'])
example={'subject':c['subject'],'target':c['target'],'Q':q[h,t].tolist(),'r':r[h,t].tolist(),'candidate_names':names,'allowed_positions':[names[i] for i in c['allowed_layout']],'original_mA':src['current'],'units_note':'Q/r use non-Cz mA coordinates; physical Cz is minus their sum'}
(O/'example_MRI_model.json').write_text(json.dumps(example,indent=2)+'\n')
completed=subprocess.run([sys.executable,str(O/'code/plan_one.py'),'--input',str(O/'example_MRI_model.json'),'--output',str(O/'results/example_currents.json')],capture_output=True,text=True,check=True)
result=read(O/'results/example_currents.json');assert result['sum_integer_units']==0
for x in result['currents']:assert x['integer_units']==c['adapted_units'][names.index(x['position'])]
from adapter import adapt,balanced_round
zero=adapt(np.eye(14),np.full(14,.1),[0,1,2,3],np.zeros(15),.01)
assert zero['alpha']==0 and zero['scores'][zero['selected']]<1 and sum(zero['selected_units'])==0
u=balanced_round(np.array([.016,.016,-.032]+[0.]*12),[0,1,2],.01)
assert sum(u)==0 and max(abs(u*np.array(.01)-np.array([.016,.016,-.032]+[0.]*12)))<=.01
receipt={'status':'passed','serialized_scenarios':n,'physical_current_vectors_replayed':4*n,'shared_baseline_invariance_checks':len(baseline_by_case),'max_objective_replay_error':float(max(errors)),'exact_integer_balance':True,'all_current_limits_and_layouts':True,'single_model_CLI':'passed','zero_baseline_and_unbalanced_naive_rounding_cases':'passed','input_hashes':'passed','note':'No device or human stimulation performed; modeled loss replay only.'}
(O/'audit/verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
