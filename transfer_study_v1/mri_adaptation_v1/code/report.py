from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path(__file__).resolve().parents[1];d=pd.read_csv(O/'results/evaluations.csv');g=d[d.step_mA==.01].copy();summary=json.loads((O/'results/summary.json').read_text());s=next(x for x in summary['summaries'] if x['step_mA']==.01)
g['amplitude_rule_loss']=g[['baseline_loss','amplitude_loss']].min(axis=1)
g['amplitude_rule_recovery']=(g.baseline_loss-g.amplitude_rule_loss)/g.full_regret
g.to_csv(O/'results/primary_with_amplitude_fallback.csv',index=False)
strata=g.groupby(['target','K']).apply(lambda x:pd.Series({'median_full_recovery':x.full_recovery.median(),'ratio_of_total_recovery':x.gain.sum()/x.full_regret.sum(),'median_current_recovery':x.current_recovery.median(),'median_amplitude_rule_recovery':x.amplitude_rule_recovery.median(),'mean_gain':x.gain.mean()}),include_groups=False).reset_index();strata.to_csv(O/'results/primary_target_budget_summary.csv',index=False)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans','svg.fonttype':'none'})
blue='#276887';orange='#ce6b37';green='#4c8a67';gray='#7f8790'
fig,axs=plt.subplots(2,2,figsize=(7.4,6.2),layout='constrained')
ax=axs[0,0]
for col,color,label in [('full_recovery',blue,'MRI current adaptation'),('amplitude_rule_recovery',orange,'MRI amplitude + fallback')]:
    vals=np.sort(g[col]);ax.plot(vals,np.arange(1,len(vals)+1)/len(vals),c=color,label=label)
ax.set(xlabel='Fraction of full-layout oracle recovery',ylabel='Empirical cumulative fraction',xlim=(0,1),title='a  Achieved recovery at 0.01 mA');ax.legend(frameon=False,fontsize=7,loc='lower right')
ax=axs[0,1];vals=[g.baseline_loss.mean(),g.amplitude_rule_loss.mean(),g.adapted_loss.mean(),g.fixed_continuous_loss.mean()]
ax.bar(range(4),vals,color=[gray,orange,blue,green]);ax.set(xticks=range(4),xticklabels=['Group\nquantized','MRI\namplitude','MRI\nadapted','Fixed-layout\ncontinuous'],ylabel='Mean individual loss',ylim=(0,.9),title='b  Matched engineering choices');ax.tick_params(axis='x',labelsize=8)
for j,v in enumerate(vals):ax.text(j,v+.015,f'{v:.3f}',ha='center',fontsize=8)
ax=axs[1,0];steps=[x['step_mA'] for x in summary['summaries']];full=[x['median_full_oracle_recovery'] for x in summary['summaries']];cur=[x['median_current_recovery'] for x in summary['summaries']]
ax.plot(np.array(steps)*1000,np.array(full)*100,'o-',color=blue,label='Full-layout opportunity');ax.plot(np.array(steps)*1000,np.array(cur)*100,'s-',color=green,label='Fixed-layout current opportunity');ax.set(xlabel='Current step (microampere)',ylabel='Median recovery (%)',xticks=[5,10,25],ylim=(0,105),title='c  Prespecified precision sensitivity');ax.legend(frameon=False,fontsize=7,loc='lower left')
ax=axs[1,1];x=np.arange(4);ax.bar(x,strata.median_full_recovery*100,color=[blue,green,blue,green]);ax.set(xticks=x,xticklabels=['Left\nK4','Left\nK6','Right\nK4','Right\nK6'],ylabel='Median full-oracle recovery (%)',ylim=(0,100),title='d  Target and electrode budget')
for j,v in enumerate(strata.median_full_recovery*100):ax.text(j,v+2,f'{v:.1f}',ha='center',fontsize=8)
for ext in ['png','svg']:fig.savefig(O/'figures'/('mri_adaptation.'+ext),dpi=200,bbox_inches='tight')
plt.close(fig)
splits=pd.read_csv(O/'results/splits.csv');splits=splits[splits.step_mA==.01]
table='\n'.join(f"| {'左' if row.target=='left_motor' else '右'} | {int(row.K)} | {row.median_full_recovery:.1%} | {row.median_current_recovery:.1%} | {row.median_amplitude_rule_recovery:.1%} |" for row in strata.itertuples())
precision='\n'.join(f"| {x['step_mA']:.3f} | {x['median_full_oracle_recovery']:.1%} | {x['median_current_recovery']:.1%} | {x['mean_adapted_loss']:.5f} | {x['raw_redistribution_worsened']} | {x['selected_counts'].get('baseline',0)} |" for x in summary['summaries'])
text=f'''# MRI 可得时：固定群体布局的个体电流适配

## 直接判断

这条路线在现有模型中可执行，而且能保留大部分固定布局电流优化收益。采用 **0.01 mA 步长、严格电流平衡**，MRI 知情适配实现了全布局个体 oracle 可恢复损失的中位 **{s['median_full_oracle_recovery']:.1%}**；相对于固定布局连续电流最优，保留其恢复空间的中位 **{s['median_current_recovery']:.1%}**。剩余差距主要包含布局限制，而非都能通过更精细电流消除。

这里的应用输入是新个体的 MRI 派生模型及 leadfield/目标系数，输出是原 K 个允许位置上的离散、严格平衡电流表。已提供并实际运行单个模型命令行入口。所有数值属于 MRI 知情计算情景，不代表设备或人体实验。

## 做了什么

1. 沿用 200 个原群体布局与原有划分；只在对应 8 个留出模型上适配，1,600 个相关场景，覆盖 33 个测试身份。
2. 输入单个模型 Q/r、允许位置与原电流；独立求该模型固定布局凸二次最优，不访问其他测试模型或全布局参考。
3. 预设步长 0.01 mA，枚举每个位置相邻网格值中的平衡组合，选择离连续解最近者。电流严格零和；每电极绝对值不超过 1 mA；总绝对值不超过 2 mA。允许原位置为零。
4. 用这个人的 MRI 模型比较原量化方案、量化幅值方案、量化重分配方案，选择预测损失最低者；必要时保留原方案。幅值对照也允许同样保留原方案，保证比较公平。

连续固定布局解在这个有 MRI 的场景中本身就是可计算最优；新增实施问题是有限精度电流表能保留多少收益。没有把连续解重新命名为“新方法验证”。本轮未修改原正文或上一版研究包。

## 恢复比例的定义

以同一步长的原量化方案损失 B 为起点，适配后损失 V，全布局、连续电流个体 oracle 为 O：

`全 oracle 恢复比例 = (B − V) / (B − O)`

以固定原位置的连续最优 F 为参考，则 `电流恢复比例 = (B − V) / (B − F)`。后一比例描述量化保留了多少固定布局机会，其连续参考与适配的优化目标相同，不能作为独立的预测准确率。

全 oracle 的可行域比离散电流表更宽，保留为理论上界。量化方案只搜索连续解相邻网格，不声称求出整个离散电流域的全局最优。适配代码完全不使用 O。

## 0.01 mA 主结果

| 项目 | 结果 |
|---|---:|
| 全 oracle 恢复，逐场景中位 | {s['median_full_oracle_recovery']:.2%} |
| 总恢复量 / 总可恢复量 | {s['ratio_of_total_recoveries']:.2%} |
| 先按模型等权后的总量比例 | {s['head_balanced_recovery_ratio']:.2%} |
| 固定布局电流恢复，中位 | {s['median_current_recovery']:.2%} |
| 幅值规则的全 oracle 恢复，中位 | {g.amplitude_rule_recovery.median():.2%} |
| 原量化方案平均损失 | {s['mean_baseline_loss']:.5f} |
| 幅值规则平均损失，含保留原方案 | {g.amplitude_rule_loss.mean():.5f} |
| 完整适配平均损失 | {s['mean_adapted_loss']:.5f} |
| 完整适配平均改善 | {s['mean_gain']:.5f} |
| 改善 / 不变 / 恶化，阈值 1e-8 | {s['improved']} / {s['unchanged']} / {s['worsened']} |
| 选择重分配 / 幅值 / 原方案 | {s['selected_counts']['redistribution']} / {s['selected_counts']['amplitude']} / {s['selected_counts']['baseline']} |
| 比同样保护的幅值规则更好 | {int((g.amplitude_rule_loss-g.adapted_loss>1e-8).sum())}/1600 |

不退步来自 MRI 候选复核与保留原方案的设计。真正有信息量的是恢复比例、具体改善幅度、量化代价以及例外，而不是用“零恶化”证明新模型泛化。即使完全去除量化损失，也无法消除原布局相对自由布局的差距。

每个原计划的 8 个模型在适配后各用自己的电流，200 个测试组的最坏损失均下降，平均下降 {s['mean_group_worst_gain']:.5f}。这不同于先前让 8 个测试模型共享同一电流的共同群体 oracle。

## 条件差异与稳健性

| 目标 | K | 全 oracle 恢复，中位 | 固定布局电流恢复，中位 | 幅值规则全恢复，中位 |
|---|---:|---:|---:|---:|
{table}

各划分的全恢复中位为 {splits.median_full_recovery.min():.1%}–{splits.median_full_recovery.max():.1%}；固定布局电流恢复中位为 {splits.median_current_recovery.min():.1%}–{splits.median_current_recovery.max():.1%}。全部 n、目标和 K 分层保存在 results/strata.csv。没有把 1,600 个评价当成独立受试者进行显著性检验。

| 电流步长 mA | 全 oracle 恢复中位 | 电流恢复中位 | 适配后平均损失 | 直接量化重分配的恶化数 | 最终保留原方案数 |
|---:|---:|---:|---:|---:|---:|
{precision}

粗步长增加量化误差；不能根据粗步长下较大的绝对改善量认定它更好，因为原量化基线也会变差。上述三个步长在计算前声明，未按结果选择最优步长。

## 保留的重要负结果

在 0.01 mA 下，若盲目采用量化重分配，有 1 个场景比原量化方案更差：`rep00_n30_right_motor_k4 / sub-control06`，损失增加约 0.00304。完整规则在此保留原方案。

直接量化幅值解有 322 个场景更差；幅值比较采用 `min(原量化损失, 幅值量化损失)` 后仍只实现中位 13.2% 的全布局机会。量化会轻微改变相对比例，所以这里准确称为“幅值调整后平衡量化”。在 0.025 mA 下，直接量化重分配恶化增加到 47 个场景，说明精度和候选复核值得纳入实际流程。

0.01 mA 最终电流表相对连续固定布局最优的平均损失代价是 {s['mean_quantization_penalty']:.5f}，最大 {s['maximum_quantization_penalty']:.5f}。这里仅评估电流数值网格，尚未纳入电极误放、接触阻抗、输出误差和个体模型误差。

## 可运行交付

单个模型入口：

```sh
python code/plan_one.py --input example_MRI_model.json --step 0.01 --output currents.json
```

输入只有一个模型的 Q/r、候选名称、原允许位置和原电流，不包含参考 oracle。`example_MRI_model.json` 使用真实归档模型，`results/example_currents.json` 是已经执行的输出。全部主步长电流见 `results/current_table_0p01mA.csv`；全步骤整数指令见 `results/current_commands.json`。

独立验证重放了 4,800 个精度–场景、19,200 组候选/最终整数电流，检查精确整数零和、限制、原位置、原基线不随测试身份变化及重新计算的损失。最大损失重放差 1.24e-14；单模型入口也通过重放。用预计算系数时，优化加量化的中位时间约 0.16 毫秒；这不含 MRI 分割、leadfield 建立或设备通信。

## 对论文的意义

这项结果能支撑一个具体工程结论：**当个体 MRI/leadfield 可得、愿意保留群体布局时，有限精度的个体电流适配在本资源中实现了约六成至三分之二的全布局恢复机会，并保留约 98% 的固定布局电流恢复空间。** 布局越受限，残余布局损失越重要，左 K4 约 49% 的恢复中位就体现了这一点。

它适合成为独立稿的一个应用验证小节。新研究增量是明确精度下的执行规则、量化代价、回退必要性与实现的恢复量。研究仍是同一模型资源中的回顾性计算；MRI 可得使个体系数成为合法输入，但不提供独立真实场验证。下一步最有辨别力的验证是新资源上的同流程重现及设备输出/位置扰动测试。
'''
(O/'研究结果.md').write_text(text)
print('Report and figure generated')
