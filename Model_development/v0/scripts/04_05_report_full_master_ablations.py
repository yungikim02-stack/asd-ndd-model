#!/usr/bin/env python3
"""Render completed controlled experiments; uses saved predictions only."""
from pathlib import Path
import json
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]


def render():
    folder=ROOT/'reports/additional_validation_20261130/ablations'
    marker=folder/'manifest.json'
    manifest=json.loads(marker.read_text())
    if manifest.get('complete') is not True:
        raise ValueError('ablation training is not complete')
    result=ROOT/'results/additional_validation_20261130/ablations'
    config=json.loads((ROOT/'configs/additional_validation_20261130.json').read_text())
    original=ROOT/'results/disease_20261126'
    rows=pd.read_csv(folder/'ablation_metrics.tsv',sep='\t').to_dict('records')
    expected=set((v['name'],s) for v in config['ablation_variants'] for s in config['seeds'])
    if set((v['variant'],v['seed']) for v in rows)!=expected:
        raise ValueError('not all 18 prespecified runs are present')
    for seed in config['seeds']:
        m=json.loads((original/f'seed_{seed}/run_manifest.json').read_text())
        test=m['splits']['test']
        rows.append({'variant':'original_v0','seed':seed,'updates':m['updates_completed'],
            'selected_update':m['best_update'],'balanced_accuracy':test['balanced_accuracy'],
            'macro_f1':test['macro_f1'],'macro_OVR_AUROC':test['auroc_ovr_macro'],
            'control_recall':test['confusion_matrix'][0][0]/sum(test['confusion_matrix'][0])})
    values=pd.DataFrame(rows)
    values.to_csv(folder/'all_models_metrics.tsv',sep='\t',index=False)
    labels=json.loads((ROOT/'results/prepared_20261126/preparation_manifest.json').read_text())['class_to_index']
    order=['original_v0']+[v['name'] for v in config['ablation_variants']]
    short={'original_v0':'Original v0','id_only_text':'ID-only text','no_text_random_features':'Random features',
           'shuffled_text':'Shuffled text','no_graph':'No graph prior','rewired_graph':'Rewired graph','ce_only':'CE only'}
    figures=folder/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(15,5),constrained_layout=True)
    for ax,metric,title in zip(axes,['macro_OVR_AUROC','balanced_accuracy','control_recall'],
                               ['Macro one-vs-rest AUROC','Balanced accuracy','Control recall']):
        primary=values.loc[values.seed.eq(config['primary_seed'])].set_index('variant').reindex(order)
        ax.bar(range(len(order)),primary[metric],color=['#1b3653']+['#14929c']*6,alpha=.7)
        for i,seed in enumerate(config['seeds']):
            part=values.loc[values.seed.eq(seed)].set_index('variant').reindex(order)
            ax.scatter(np.arange(len(order))+(i-1)*.12,part[metric],s=18,label=str(seed),color=['#243e5c','#ce8e25','#8b5ca5'][i])
        ax.set(xticks=range(len(order)),xticklabels=[short[n] for n in order],ylim=(0,1.05),title=title)
        plt.setp(ax.get_xticklabels(),rotation=55,ha='right')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(title='Initialization seed',fontsize=7,frameon=False)
    fig.suptitle('Prespecified ablations | same donor split | 2,580 E2 updates each\nBars: primary seed; points: seed repeats, not independent cohort confidence intervals')
    for ext in ['png','pdf']:fig.savefig(figures/f'ablation_model_comparison.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    paired=pd.read_csv(folder/'disease_vs_control_auc.tsv',sep='\t')
    baseline=pd.read_csv(original/f"seed_{config['primary_seed']}"/'test_donor_predictions.tsv',sep='\t').set_index('donor_id')
    for row in rows:
        if row['seed']!=config['primary_seed'] or row['variant']=='original_v0':continue
        table=pd.read_csv(result/row['variant']/f"seed_{row['seed']}"/'test_donor_predictions.tsv',sep='\t').set_index('donor_id')
        if set(table.index)!=set(baseline.index):raise ValueError('ablation evaluation donor set differs')
        table=table.reindex(baseline.index)
        if not np.array_equal(table.class_index,baseline.class_index):raise ValueError('ablation target labels differ')
    baseline_rows=[]
    for disease,index in sorted(labels.items(),key=lambda p:p[1]):
        if index==0:continue
        selected=baseline.loc[baseline.class_index.isin([0,index])]
        raw=selected[f'probability_{index}'].to_numpy()
        scores=raw/np.maximum(raw+selected.probability_0.to_numpy(),1e-12)
        baseline_rows.append({'variant':'original_v0','seed':config['primary_seed'],
            'disease_class_index':index,'AUROC_conditional':roc_auc_score(selected.class_index.eq(index),scores)})
    paired=pd.concat([paired,pd.DataFrame(baseline_rows)],ignore_index=True)
    paired.to_csv(folder/'all_models_disease_vs_control_auc.tsv',sep='\t',index=False)
    panel=paired.loc[paired.seed.eq(config['primary_seed'])].pivot(index='variant',columns='disease_class_index',values='AUROC_conditional').reindex(order)
    fig,ax=plt.subplots(figsize=(13,4.5),constrained_layout=True)
    im=ax.imshow(panel,vmin=0,vmax=1,cmap='viridis',aspect='auto')
    ax.set(xticks=range(13),xticklabels=[n for n,i in sorted(labels.items(),key=lambda v:v[1]) if i],
           yticks=range(len(order)),yticklabels=[short[n] for n in order],
           title='Each disease versus Control | frozen primary-seed test groups\nScore = P(disease) / [P(disease) + P(Control)]; no new threshold or classifier')
    for (r,c),v in np.ndenumerate(panel.to_numpy()):ax.text(c,r,f'{v:.2f}',ha='center',va='center',fontsize=8,color='white' if v<.55 else 'black')
    fig.colorbar(im,ax=ax,label='Conditional pairwise AUROC')
    for ext in ['png','pdf']:fig.savefig(figures/f'ablation_disease_vs_control.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    tests=pd.read_csv(folder/'paired_correctness_tests.tsv',sep='\t')
    lines=['# v0 · Text·graph·SupCon 대조실험','',
           '원래14분류 v0와 같은 전체78,414유전자·20,610,023세포의 readout, 같은 donor 분할, 같은 세 seed를 사용했다. '
           '각 대조의 E2는2,580회로 맞췄으며 검증 CE로 checkpoint를 선택했다. 원래 test를 이미 본 뒤 시행한 탐색적 후속 대조다.','',
           '| 조건 | 바꾼 정보 |','|---|---|','| original_v0 | 원래 완료한 v0를 그대로 참조 |']
    lines += [f"| {v['name']} | {v['change']} |" for v in config['ablation_variants']]
    lines += ['', '**No graph**는 생물학적 edge와 관계복원 loss를 함께 제거한 graph prior 전체 제거 조건이다. '
              '계산용 self-loop·encoder 크기·설명보존 loss는 유지했다. 순수 message edge 하나의 인과 효과만 분리한 조건으로 해석하지 않는다. '
              '**CE-only**는 원 E1·readout·표준화를 공유하며 SupCon gradient를0으로 하고 projection을 고정했다. '
              'CE batch 추출·RNG를 맞추기 위해 SupCon batch의 forward 계산은 유지했으나 이 loss로 학습하지 않았다.','',
              '| 조건 | Seed | 실제 update | 선택 update | BA | Macro F1 | Macro OVR AUROC | Control recall |',
              '|---|---|---|---|---|---|---|---|']
    for name in order:
        for row in values.loc[values.variant.eq(name)].itertuples():
            lines.append(f'| {name} | {row.seed} | {row.updates} | {row.selected_update} | {row.balanced_accuracy:.3f} | {row.macro_f1:.3f} | {row.macro_OVR_AUROC:.3f} | {row.control_recall:.3f} |')
    lines += ['', '![모듈 대조 성능](figures/ablation_model_comparison.png)','',
              '막대는 primary seed, 점은 같은 분할의 초기값 반복이다. Seed 간 분산을 독립 donor의 신뢰구간으로 해석하지 않는다.', '',
              '![질환별 대조군 AUROC](figures/ablation_disease_vs_control.png)','',
              '각 질환과 대조군만 남겨 원14분류 확률을 재평가했다. 새2분류 모델을 학습하지 않았다. '
              '같은 test에서 threshold를 조정하지 않았으며, 희소 질환의2~4개 test 그룹은 추정 불확실성이 크다.', '',
              '## 원 v0와 같은 donor에서의 정답 비교','',
              '| 대조 | v0만 정답 | 대조만 정답 | Exact p | BH q |','|---|---|---|---|---|']
    for row in tests.itertuples():
        lines.append(f'| {row.variant} | {row.baseline_only_correct} | {row.ablation_only_correct} | {row.p:.4g} | {row.q_BH_six_variants:.4g} |')
    lines += ['', '주 검정은 primary seed의 동일185개 donor 그룹 정오표에 대한 양측 exact McNemar/binomial이다. '
              'BH 군은 사전에 고정한6개 대조다. 이 검정은 AUROC 차이의 검정이 아니며, 연구 간 실제 동일인 여부의 불확실성은 남는다.', '',
              '## 재현과 범위','',
              '새 text/graph prior5개는 진단 없이 각각1,000회 학습했다. 전체 raw count를한 번씩 읽는 대신5개 prior를 연결해 한 번의 bounded sparse pass로 전체 readout을 만들었다. '
              '각 조건의 표준화는 동일 train donor·type·region 가중 모멘트만 사용했다. Primary seed는 전체 세포 E2 embedding도 저장했다. '
              '다른 두 seed는 checkpoint·예측·loss를 저장했으며 전체 세포 embedding을 중복 출력하지 않았다.', '',
              '[전체 모델 지표](all_models_metrics.tsv) · [질환별 Control 비교](all_models_disease_vs_control_auc.tsv) · [검정 원표](paired_correctness_tests.tsv)', '',
              '[설정](../../../configs/additional_validation_20261130.json) · '
              '[차수 보존 edge swap 정의](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.swap.double_edge_swap.html)', '']
    section='\n'.join(lines)
    (folder/'component_section.json').write_text(json.dumps({'title':'Text·graph·SupCon 대조실험',
        'markdown':section,'source_base':str(folder)},ensure_ascii=False,indent=2)+'\n')
    manifest.update(report=str(ROOT/'reports/full_master_20261126/report.md'),figures=[str(p) for p in sorted(figures.glob('*'))],
        section_sha256=hashlib.sha256(section.encode()).hexdigest(),
        aligned_primary_donor_predictions_checked=True)
    marker.write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    return manifest


if __name__=='__main__':
    print(json.dumps(render(),ensure_ascii=False))
