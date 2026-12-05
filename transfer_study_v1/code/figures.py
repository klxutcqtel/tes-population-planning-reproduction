"""Publication figures; each plotted number is available as CSV source data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
O=Path(__file__).resolve().parents[1];F=O/'figures';D=O/'results'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'legend.fontsize':8,'pdf.fonttype':42,'savefig.dpi':200})
blue='#276887';orange='#ce6b37';green='#4c8a67';purple='#8062a5';gray='#747e87';colors=[blue,orange,green]
d=pd.read_csv(D/'plans.csv');h=pd.read_csv(D/'model_specific.csv');p=pd.read_csv(D/'budget_pairs.csv');s=pd.read_csv(D/'split_summary.csv')
def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight');fig.savefig(F/(name+'.png'),bbox_inches='tight');plt.close(fig)
def panel(ax,label,title):ax.set_title(label+'  '+title,loc='left',fontweight='bold',pad=10)

fig,ax=plt.subplots(figsize=(7.1,4.1));ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis('off')
boxes=[(.1,4.25,2.5,1.15,'38 anatomical models\n15 candidate positions\nLeft / right motor targets',blue),(3.15,4.25,2.7,1.15,'10 fixed permutations\nTrain: 10, 15, 20, 25, 30\nTest: same 8 per split',blue),(6.4,4.25,3.45,1.15,'K = 4 or 6; minimax planning\n200 trained prescriptions\nMatched mean-planner control',blue)]
for x,y,w,hh,txt,c in boxes:
    ax.add_patch(FancyBboxPatch((x,y),w,hh,boxstyle='round,pad=.08',fc='#edf3f6',ec=c,lw=1));ax.text(x+w/2,y+hh/2,txt,ha='center',va='center',fontsize=8)
for x0,x1 in [(2.7,3.0),(5.95,6.3)]:ax.annotate('',(x1,4.8),(x0,4.8),arrowprops={'arrowstyle':'->','color':blue})
ax.text(0,3.65,'Nested recovery on the held-out models',fontweight='bold',fontsize=11)
for j,(a,b,txt,c) in enumerate([('W','Original','Layout + currents\nheld fixed',gray),('S','Scale','One nonnegative\namplitude',blue),('F','Redistribute','Free currents on\noriginal positions',orange),('O','Relocate','Free positions\nand currents',green)]):
    x=.1+j*2.5;ax.add_patch(FancyBboxPatch((x,2.25),2.2,.95,boxstyle='round,pad=.07',fc='#f7f8f9',ec=c));ax.text(x+1.1,2.9,b,ha='center',fontweight='bold',color=c);ax.text(x+1.1,2.42,txt,ha='center',fontsize=8)
    if j<3:ax.annotate('',(x+2.43,2.75),(x+2.25,2.75),arrowprops={'arrowstyle':'->','color':gray})
ax.text(5,1.68,r'$W-O=(W-S)+(S-F)+(F-O)$',ha='center',fontsize=14)
ax.text(5,.83,'Two distinct oracle questions: one common adjustment for all 8 test models,\nor a separate adjustment for each model.',ha='center',fontsize=9)
ax.text(5,.22,'All oracle stages use held-out information for retrospective diagnosis.',ha='center',color=gray,fontsize=8)
save(fig,'fig1_design')

fig,axs=plt.subplots(2,2,figsize=(7.1,6.4),layout='constrained')
ax=axs[0,0]
for t,c in [('left_motor',blue),('right_motor',orange)]:
    g=p[p.target==t];ax.scatter(g.delta_train,g.delta_W0,s=21,alpha=.75,label=t.split('_')[0].title(),c=c)
ax.axhline(0,color=gray,lw=.8);ax.axvline(0,color=gray,lw=.8);ax.set(xlabel='Training worst loss: K6 - K4',ylabel='Test worst loss: K6 - K4');ax.legend(frameon=False);panel(ax,'a','Training gains and transfer reversals')
for ax,t,label in [(axs[0,1],'left_motor','b'),(axs[1,0],'right_motor','c')]:
    for k,c in [(4,blue),(6,orange)]:
        g=d[(d.target==t)&(d.K==k)]
        for _,v in g.groupby('repeat'):ax.plot(v.n_train,v.W0,color=c,alpha=.12,lw=.7)
        av=g.groupby('n_train').W0.mean();ax.plot(av.index,av.values,'o-',color=c,lw=2,label='K = '+str(k),ms=4)
    ax.set(xlabel='Planning models',ylabel='Test worst loss',xticks=[10,15,20,25,30]);ax.legend(frameon=False);panel(ax,label,t.split('_')[0].title()+' target; fixed test sets')
ax=axs[1,1];hg=pd.read_csv(D/'head_budget_delta.csv');v=np.sort(hg.delta);ax.bar(np.arange(len(v)),v,color=[orange if x>0 else blue for x in v]);ax.axhline(0,color=gray,lw=.8);ax.set(xlabel='Held-out model (ordered)',ylabel='Model-averaged loss: K6 - K4');panel(ax,'d','Average-model and worst-model effects')
save(fig,'fig2_transfer')

fig,axs=plt.subplots(1,2,figsize=(7.1,3.3),layout='constrained');ax=axs[0]
g=d.groupby(['target','K'])[['A','D','L']].mean();base=np.zeros(4)
for m,c,label in zip(['A','D','L'],colors,['Amplitude','Redistribution','Layout']):ax.bar(np.arange(4),g[m],bottom=base,color=c,label=label,width=.65);base+=g[m].values
ax.set(xticks=np.arange(4),xticklabels=['Left\nK4','Left\nK6','Right\nK4','Right\nK6'],ylabel='Mean recoverable loss',ylim=(0,.205));ax.legend(frameon=False,ncol=3,fontsize=7,loc='upper left',handlelength=1,columnspacing=.8);panel(ax,'a','Common test-group recovery')
ax=axs[1];v=[p['delta_'+x].mean() for x in ['O','A','D','L']];base=0
for j,(val,c) in enumerate(zip(v,[purple,blue,orange,green])):
    ax.bar(j,val,bottom=base,color=c,width=.65);yp=max(base,base+val)+.001 if val>0 else min(base,base+val)-.001;ax.text(j,yp,f'{val:+.4f}',ha='center',va='bottom' if val>0 else 'top',fontsize=7,color='black');base+=val
ax.bar(4,base,color=gray,width=.65);ax.text(4,base+.002,f'{base:+.4f}',ha='center',fontsize=7);ax.axhline(0,color=gray,lw=.8);ax.set(xticks=range(5),xticklabels=['Oracle','Amplitude','Redistrib.','Layout','Raw test'],ylabel='Mean K6 - K4 loss',ylim=(-.024,.034));ax.tick_params(axis='x',labelsize=7.5);panel(ax,'b','Paired budget decomposition')
save(fig,'fig3_decomposition')

fig,axs=plt.subplots(1,3,figsize=(7.1,3.1),layout='constrained')
ax=axs[0];a=np.sort(d.A/d.C);b=np.sort(h.A/h.C);ax.plot(a,np.arange(1,len(a)+1)/len(a),c=blue,label='Common group');ax.plot(b,np.arange(1,len(b)+1)/len(b),c=orange,label='Model-specific');ax.set(xlabel='Amplitude / current recovery',ylabel='Empirical cumulative fraction',xlim=(0,1));ax.legend(frameon=False,loc='lower right',fontsize=7);panel(ax,'a','Scaling recovery')
ax=axs[1];gg=pd.DataFrame([d[['A','D','L']].mean(),h[['A','D','L']].mean()]);base=np.zeros(2)
for m,c,label in zip(['A','D','L'],colors,['Amplitude','Redistribution','Layout']):ax.bar([0,1],gg[m],bottom=base,color=c,width=.6,label=label);base+=gg[m].values
ax.set(xticks=[0,1],xticklabels=['Group\nworst','Individual\nmean'],ylabel='Mean recoverable loss');panel(ax,'b','Distinct estimands')
ax=axs[2];v=d[['heterogeneity_S','heterogeneity_F','heterogeneity_O']].mean();ax.bar(range(3),v,color=[blue,orange,green]);ax.set(xticks=range(3),xticklabels=['Scale','Fixed\nlayout','Free\nlayout'],ylabel='Common - model-specific worst loss');panel(ax,'c','Cost of a common test plan')
save(fig,'fig4_individual')

fig,axs=plt.subplots(1,2,figsize=(7.1,3.2),layout='constrained');ax=axs[0]
for m,c,l in [('current_dominance',blue,'Current > layout'),('redistribution_dominance',orange,'Redistribution > amplitude'),('budget_reversal_fraction',purple,'K6 worse on test')]:ax.plot(s['repeat']+1,s[m],'o-',ms=4,color=c,label=l)
ax.set(xlabel='Permutation',ylabel='Fraction of matched scenarios',xticks=range(1,11),ylim=(0,1.08));ax.legend(frameon=False,fontsize=7);panel(ax,'a','Split-level heterogeneity')
ax=axs[1];delta=d.mean_planner_worst-d.W0;delta2=d.mean_planner_mean-d.mean_loss;ax.scatter(delta2,delta,c=d.K.map({4:blue,6:orange}),s=16,alpha=.65);ax.axhline(0,c=gray,lw=.8);ax.axvline(0,c=gray,lw=.8);ax.set(xlabel='Mean loss: mean planner - minimax',ylabel='Worst loss: mean planner - minimax');panel(ax,'b','Matched objective control')
save(fig,'fig5_robustness')

fig,axs=plt.subplots(2,2,figsize=(7.1,5.4),layout='constrained')
for ax,(t,k) in zip(axs.flat,[('left_motor',4),('left_motor',6),('right_motor',4),('right_motor',6)]):
    g=d[(d.target==t)&(d.K==k)].groupby('n_train')[['A','D','L']].mean();base=np.zeros(len(g))
    for m,c in zip(['A','D','L'],colors):ax.bar(np.arange(5),g[m],bottom=base,color=c,label={'A':'Amplitude','D':'Redistribution','L':'Layout'}[m]);base+=g[m].values
    ax.set(xticks=range(5),xticklabels=g.index,ylabel='Mean recoverable loss',xlabel='Planning models',title=t.split('_')[0].title()+f', K = {k}')
axs.flat[0].legend(frameon=False,fontsize=7);save(fig,'figS1_strata')
print('Created 6 figures as PDF + PNG')
