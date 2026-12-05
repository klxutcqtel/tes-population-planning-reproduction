from pathlib import Path
import os,time,json,hashlib,shutil,itertools
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import numpy as np
import pandas as pd
from adapter import adapt,loss
O=Path(__file__).resolve().parents[1];P=O.parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
    data=O/'data';data.mkdir(exist_ok=True)
    inputs={'coefficients.npz':P/'data/frozen/external_replication_v1/qa_exclude_fz_v2/coefficients_38_no_Fz.npz','prescriptions.json':P/'results/plan_sources.json','full_layout_references.json':P/'results/individual_full_oracles.json','prior_individual.csv':P/'results/model_specific.csv'}
    if not (O/'audit/input_manifest.json').exists():
        manifest={}
        for name,p in inputs.items():
            shutil.copyfile(p,data/name);manifest[name]={'original':str(p),'sha256':sha(data/name)}
        write(O/'audit/input_manifest.json',{'protocol_sha256':sha(O/'PROTOCOL.md'),'inputs':manifest,'steps_mA':[.005,.01,.025],'primary_step_mA':.01,'scope':'retrospective MRI-informed finite-precision simulated adaptation; one subject at a time'})
    frozen=read(O/'audit/input_manifest.json');assert sha(O/'PROTOCOL.md')==frozen['protocol_sha256']
    for name,x in frozen['inputs'].items():assert sha(data/name)==x['sha256']
    z=np.load(data/'coefficients.npz');ids=z['subject_ids'].tolist();targets=z['target_names'].tolist();q,r=z['q'],z['r'];names=z['candidate_names'].tolist()
    refs={(x['subject'],x['target'],x['K']):x for x in read(data/'full_layout_references.json')}
    prior=pd.read_csv(data/'prior_individual.csv').set_index(['case_id','subject']);rows=[];commands=[];times=[]
    for src in read(data/'prescriptions.json'):
        case=src['case'];parts=case.split('_');rep=int(parts[0][3:]);n=int(parts[1][1:]);k=int(parts[-1][1:]);t='_'.join(parts[2:-1]);ti=targets.index(t);I=np.array(src['current'])
        assert not set(src['train_ids'])&set(src['test_ids']) and len(src['layout'])==k
        for sid in src['test_ids']:
            h=ids.index(sid);qq,rr=q[h,ti],r[h,ti]
            for step in frozen['steps_mA']:
                start=time.perf_counter();out=adapt(qq,rr,src['layout'],I,step);times.append(time.perf_counter()-start)
                old=prior.loc[(case,sid)];ref=refs[(sid,t,k)];oracle=(ref['lower']+ref['upper'])/2
                assert abs(out['continuous_loss']-old.F)<2e-7
                B=out['scores']['baseline'];S=out['scores']['amplitude'];Fq=out['scores']['redistribution'];V=out['scores'][out['selected']];F=out['continuous_loss'];W=loss(qq,rr,I)
                assert oracle<=F+2e-8 and V<=B+1e-10 and V<=S+1e-10 and V<=Fq+1e-10
                den=B-oracle;curden=B-F;assert den>1e-8 and curden>1e-8
                row={'case_id':case,'repeat':rep,'n_train':n,'target':t,'K':k,'subject':sid,'step_mA':step,'original_continuous_loss':W,'baseline_loss':B,'amplitude_loss':S,'redistribution_loss':Fq,'adapted_loss':V,'fixed_continuous_loss':F,'full_oracle':oracle,'full_oracle_lower':ref['lower'],'full_oracle_upper':ref['upper'],'selected':out['selected'],'alpha':out['alpha'],'gain':B-V,'amplitude_gain':B-S,'redistribution_gain':B-Fq,'full_regret':den,'current_regret':curden,'full_recovery':(B-V)/den,'current_recovery':(B-V)/curden,'amplitude_full_recovery':(B-S)/den,'quantization_penalty':V-F,'raw_redistribution_penalty':Fq-F,'baseline_rounding_change':B-W,'constrained_QP':out['constrained']}
                rows.append(row)
                # Serializable integer commands, independently replayed by verify.py.
                commands.append({'case_id':case,'subject':sid,'target':t,'K':k,'step_mA':step,'allowed_layout':src['layout'],'candidate_names':names,'selected':out['selected'],'baseline_units':out['units']['baseline'].tolist(),'amplitude_units':out['units']['amplitude'].tolist(),'redistribution_units':out['units']['redistribution'].tolist(),'adapted_units':out['selected_units'].tolist(),'adapted_mA':(out['selected_units']*step).tolist(),'continuous_mA':out['continuous'].tolist()})
    df=pd.DataFrame(rows);df.to_csv(O/'results/evaluations.csv',index=False);write(O/'results/current_commands.json',commands)
    summaries=[]
    for step,g in df.groupby('step_mA'):
        head=g.groupby('subject')[['gain','full_regret','current_regret','amplitude_gain']].mean()
        group=g.groupby(['case_id','K']).agg(baseline=('baseline_loss','max'),adapted=('adapted_loss','max'),amplitude=('amplitude_loss','max'))
        s={'step_mA':float(step),'evaluations':len(g),'improved':int((g.gain>1e-8).sum()),'worsened':int((g.gain< -1e-8).sum()),'unchanged':int((abs(g.gain)<=1e-8).sum()),'raw_redistribution_worsened':int((g.redistribution_gain< -1e-8).sum()),'amplitude_worsened':int((g.amplitude_gain< -1e-8).sum()),'selected_counts':g.selected.value_counts().to_dict(),'median_full_oracle_recovery':float(g.full_recovery.median()),'ratio_of_total_recoveries':float(g.gain.sum()/g.full_regret.sum()),'head_balanced_recovery_ratio':float(head.gain.sum()/head.full_regret.sum()),'median_current_recovery':float(g.current_recovery.median()),'median_amplitude_full_recovery':float(g.amplitude_full_recovery.median()),'mean_gain':float(g.gain.mean()),'mean_baseline_loss':float(g.baseline_loss.mean()),'mean_adapted_loss':float(g.adapted_loss.mean()),'mean_amplitude_loss':float(g.amplitude_loss.mean()),'mean_quantization_penalty':float(g.quantization_penalty.mean()),'maximum_quantization_penalty':float(g.quantization_penalty.max()),'mean_raw_redistribution_penalty':float(g.raw_redistribution_penalty.mean()),'minimum_recovery':float(g.full_recovery.min()),'max_recovery':float(g.full_recovery.max()),'group_worst_improved':int((group.baseline-group.adapted>1e-8).sum()),'mean_group_worst_gain':float((group.baseline-group.adapted).mean()),'redistribution_beats_amplitude':int((g.amplitude_loss-g.adapted_loss>1e-8).sum())}
        summaries.append(s)
    df.groupby(['step_mA','target','K','n_train'])[['gain','full_recovery','current_recovery','amplitude_full_recovery','quantization_penalty']].mean().to_csv(O/'results/strata.csv')
    split=df.groupby(['step_mA','repeat']).apply(lambda g:pd.Series({'median_full_recovery':g.full_recovery.median(),'total_recovery_ratio':g.gain.sum()/g.full_regret.sum(),'median_current_recovery':g.current_recovery.median(),'mean_gain':g.gain.mean()}),include_groups=False);split.to_csv(O/'results/splits.csv')
    df.groupby(['step_mA','subject'])[['gain','full_regret','full_recovery','current_recovery']].mean().to_csv(O/'results/head_balanced.csv')
    # An electrode-by-electrode table for the primary engineering setting.
    command_rows=[]
    for c in commands:
        if c['step_mA']!=.01:continue
        for e in c['allowed_layout']:
            command_rows.append({'case_id':c['case_id'],'subject':c['subject'],'electrode':names[e],'step_mA':.01,'baseline_units':c['baseline_units'][e],'adapted_units':c['adapted_units'][e],'baseline_mA':c['baseline_units'][e]*.01,'adapted_mA':c['adapted_units'][e]*.01})
    pd.DataFrame(command_rows).to_csv(O/'results/current_table_0p01mA.csv',index=False)
    write(O/'results/summary.json',{'primary_step_mA':.01,'summaries':summaries,'optimization_plus_rounding_seconds_median':float(np.median(times)),'optimization_plus_rounding_seconds_max':float(max(times)),'timing_scope':'given precomputed model coefficients; excludes MRI processing and leadfield computation'})
    print(json.dumps(read(O/'results/summary.json'),indent=2),flush=True)
if __name__=='__main__':main()
