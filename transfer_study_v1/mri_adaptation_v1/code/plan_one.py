"""Plan for one supplied MRI-derived model, with no oracle reference input.

python code/plan_one.py --input example_MRI_model.json --output currents.json
"""
import argparse,json
from pathlib import Path
import numpy as np
from adapter import adapt
p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--step',type=float,default=.01);a=p.parse_args()
z=json.loads(Path(a.input).read_text());q=np.array(z['Q']);r=np.array(z['r']);names=z['candidate_names'];L=[names.index(x) for x in z['allowed_positions']]
out=adapt(q,r,L,np.array(z['original_mA']),a.step)
result={'subject':z['subject'],'target':z['target'],'step_mA':a.step,'selected_candidate':out['selected'],'candidate_losses':out['scores'],'currents':[{'position':names[i],'integer_units':int(out['selected_units'][i]),'mA':float(out['selected_units'][i]*a.step)} for i in L],'sum_integer_units':int(out['selected_units'].sum()),'modeled_loss':out['scores'][out['selected']]}
Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
