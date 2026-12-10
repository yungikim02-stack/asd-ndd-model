#!/usr/bin/env python3
"""Saved-prediction audit, fixed-panel geometry and report for v2."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ.setdefault(_key,'2')
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
V0=ROOT.parent/'v0'
V1=ROOT.parent/'v1'
sys.path.insert(0,str(V0/'scripts'))
import train_model as training
import compare_text_encoder_embeddings as geometry
from compare_text_encoder_scores import (sha,atomic_json,atomic_tsv,aligned_probabilities,
    bootstrap_score_metrics,stratified_donor_weights,paired_correctness,
    benjamini_hochberg,conditional_disease_scores,save_figure)
NAME='disease_transformer_20261201'
NEW_ARMS=('mlp_fusion','transformer_real','transformer_random_memory')
ARMS=('v1_reference',)+NEW_ARMS
LABELS={'v1_reference':'v1 reference','mlp_fusion':'MLP fusion',
    'transformer_real':'Transformer real memory','transformer_random_memory':'Transformer random memory'}
KOREAN={'v1_reference':'기존 v1 실제 연결','mlp_fusion':'MLP 결합',
    'transformer_real':'실제 질환 memory Transformer','transformer_random_memory':'무작위 memory Transformer'}
COLORS=dict(zip(ARMS,('#858d98','#d08c3b','#078995','#8161a6')))
SEEDS=(20261126,20261127,20261128)
CONTRASTS=(('transformer_real','mlp_fusion'),('transformer_real','transformer_random_memory'))
def read(path): return json.loads(Path(path).read_text())


def markdown(frame):
    def cell(value):
        if pd.isna(value): return 'NA'
        if isinstance(value, (float, np.floating)): return f'{value:.4f}'
        return str(value).replace('|', '\\|').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |',
        '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |',
        *['| ' + ' | '.join(map(cell, row)) + ' |' for row in frame.itertuples(index=False, name=None)]])

def verify_runs(root):
    output = root / 'results' / NAME
    manifest = read(output / 'training_manifest.json')
    if (not manifest.get('complete') or manifest.get('runs_completed') != 9
            or tuple(manifest.get('arms', ())) != NEW_ARMS
            or tuple(manifest.get('seeds', ())) != SEEDS):
        raise ValueError('all nine fixed-protocol disease-Transformer fits must complete first')
    inputs = {str(output / 'training_manifest.json'): sha(output / 'training_manifest.json')}
    for arm in ARMS:
        for seed in SEEDS:
            folder = output / arm / f'seed_{seed}'
            run = read(folder / 'run_manifest.json')
            if (not run.get('complete') or run.get('seed') != seed
                    or run.get('updates_completed') != 2580
                    or run.get('all_master_cells_in_readout') != 20610023):
                raise ValueError(f'completed full-cohort run required: {arm}/{seed}')
            if arm in NEW_ARMS and run.get('execution_binding') != manifest['execution_binding']:
                raise ValueError('disease-Transformer run binding differs from the frozen protocol')
            for filename in ('run_manifest.json', 'test_donor_predictions.tsv', 'best_model.pt', 'evaluation.json'):
                path = folder / filename
                inputs[str(path)] = sha(path)
    return manifest, inputs

def score_tables(root):
    output, report = root / 'results' / NAME, root / 'reports' / NAME
    report.mkdir(parents=True, exist_ok=True)
    manifest, inputs = verify_runs(root)
    preparation = read(V0 / 'results/prepared_20261126/preparation_manifest.json')
    classes = preparation['class_to_index']
    class_names = [name for name, _ in sorted(classes.items(), key=lambda pair: pair[1])]
    reference = pd.read_csv(output / 'v1_reference/seed_20261126/test_donor_predictions.tsv', sep='\t')
    donor_ids, truth = reference.donor_id.tolist(), reference.class_index.to_numpy(dtype=int)
    if len(donor_ids) != 185 or len(set(donor_ids)) != 185 or set(truth) != set(range(14)):
        raise ValueError('original 185-donor / 14-class test cohort is required')
    rows, disease_rows, per_class, matrices, probabilities = [], [], [], [], {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = output / arm / f'seed_{seed}'
            frame = pd.read_csv(folder / 'test_donor_predictions.tsv', sep='\t')
            values = aligned_probabilities(frame, donor_ids, truth)
            probabilities[(arm, seed)] = values
            aligned = frame.set_index('donor_id').reindex(donor_ids).reset_index()
            actual = training.classification_metrics(aligned, 14)
            saved = read(folder / 'run_manifest.json')
            evaluation = read(folder / 'evaluation.json')['splits']['test']
            for key in ('balanced_accuracy', 'macro_f1', 'auroc_ovr_macro'):
                if not np.isclose(evaluation[key], actual[key], rtol=1e-9, atol=1e-12):
                    raise ValueError('saved donor probabilities disagree with recorded test scores')
            matrix = np.asarray(actual['confusion_matrix'])
            rows.append({'variant': arm, 'seed': seed, 'updates': 2580,
                'selected_update': saved['best_update'], 'balanced_accuracy': actual['balanced_accuracy'],
                'macro_f1': actual['macro_f1'], 'macro_OVR_AUROC': actual['auroc_ovr_macro'],
                'control_recall': float(matrix[0, 0] / matrix[0].sum()),
                'accuracy': float(np.mean(values.argmax(1) == truth)), 'test_donors': 185,
                'legacy_reference_head_differs': arm == 'v1_reference'})
            for label in range(1, 14):
                selected = np.isin(truth, [0, label])
                scores = conditional_disease_scores(values[selected], label)
                disease_rows.append({'variant': arm, 'seed': seed, 'disease': class_names[label],
                    'disease_class_index': label, 'control_donors': int(np.sum(truth == 0)),
                    'disease_donors': int(np.sum(truth == label)),
                    'AUROC_conditional': float(roc_auc_score(truth[selected] == label, scores))})
            if seed == SEEDS[0]:
                precision, recall, f1, support = precision_recall_fscore_support(
                    truth, values.argmax(1), labels=range(14), zero_division=0)
                per_class.extend({'variant': arm, 'diagnosis': class_names[c], 'class_index': c,
                    'precision': precision[c], 'recall': recall[c], 'f1': f1[c], 'test_donors': support[c]}
                    for c in range(14))
                matrices.extend({'variant': arm, 'true_diagnosis': class_names[a],
                    'predicted_diagnosis': class_names[b], 'count': int(matrix[a, b])}
                    for a in range(14) for b in range(14))
    metrics, disease_auc = pd.DataFrame(rows), pd.DataFrame(disease_rows)
    atomic_tsv(report / 'metrics.tsv', metrics)
    atomic_tsv(report / 'disease_vs_control_auc.tsv', disease_auc)
    atomic_tsv(report / 'primary_per_class_metrics.tsv', pd.DataFrame(per_class))
    atomic_tsv(report / 'primary_confusion_matrices.tsv', pd.DataFrame(matrices))
    endpoints = ['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall', 'accuracy']
    summary = metrics.groupby('variant', sort=False)[endpoints].agg(['mean', 'std'])
    summary.columns = [f'{metric}_seed_{stat}' for metric, stat in summary.columns]
    atomic_tsv(report / 'seed_summary.tsv', summary.reset_index())
    weights = stratified_donor_weights(truth, repeats=1999, seed=20261201)
    bootstrap = {arm: bootstrap_score_metrics(truth, probabilities[(arm, SEEDS[0])], weights)
                 for arm in NEW_ARMS}
    bootstrap_rows, correctness = [], []
    for candidate, baseline in CONTRASTS:
        common = {'candidate': candidate, 'baseline': baseline, 'primary_seed': SEEDS[0],
                  'test_donors': 185}
        for metric in bootstrap[candidate]:
            differences = bootstrap[candidate][metric] - bootstrap[baseline][metric]
            lo, hi = np.quantile(differences, [.025, .975])
            original = bootstrap_score_metrics(truth, probabilities[(candidate, SEEDS[0])], np.ones((1, 185)))[metric][0]
            baseline_value = bootstrap_score_metrics(truth, probabilities[(baseline, SEEDS[0])], np.ones((1, 185)))[metric][0]
            bootstrap_rows.append({**common, 'metric': metric, 'difference': original - baseline_value,
                'ci_lower_95': lo, 'ci_upper_95': hi, 'bootstrap_repeats': 1999,
                'multiple_interval_adjustment': False})
        correctness.append({**common, **paired_correctness(truth,
            probabilities[(baseline, SEEDS[0])], probabilities[(candidate, SEEDS[0])])})
    qvalues = benjamini_hochberg([row['p_exact_McNemar'] for row in correctness])
    for row, qvalue in zip(correctness, qvalues): row['q_BH_two_predefined_contrasts'] = float(qvalue)
    atomic_tsv(report / 'paired_donor_bootstrap.tsv', pd.DataFrame(bootstrap_rows))
    atomic_tsv(report / 'paired_correctness_tests.tsv', pd.DataFrame(correctness))
    figures(report, metrics, disease_auc, matrices, class_names)
    score_manifest = {'complete': True, 'execution_binding': manifest['execution_binding'],
        'runs_completed': 9, 'legacy_reference_runs_reused': 3, 'arms': list(ARMS),
        'seeds': list(SEEDS), 'test_donors': 185, 'all_donor_ids_and_labels_aligned': True,
        'primary_contrasts': [list(pair) for pair in CONTRASTS],
        'bootstrap_repeats': 1999, 'bootstrap_seed': 20261201,
        'bootstrap_scope': 'fixed selected primary models; diagnosis-stratified paired donor samples',
        'BH_family': 'two predefined exact McNemar correctness tests, not AUROC tests',
        'legacy_v1_is_architecture_reference_not_matched_causal_control': True,
        'inputs_sha256': inputs, 'code_sha256': sha(__file__),
        'outputs_sha256': {path.name: sha(path) for path in report.glob('*.tsv')}}
    atomic_json(report / 'score_comparison_manifest.json', score_manifest)
    return metrics, disease_auc, pd.DataFrame(bootstrap_rows), pd.DataFrame(correctness)

def figures(report, metrics, disease_auc, matrices, class_names):
    directory = report / 'figures'
    plt.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), constrained_layout=True)
    for ax, key, title in zip(axes,
            ('macro_OVR_AUROC', 'balanced_accuracy', 'macro_f1', 'control_recall'),
            ('Macro OVR AUROC', 'Balanced accuracy', 'Macro F1', 'Control recall')):
        for index, arm in enumerate(ARMS):
            values = metrics.loc[metrics.variant.eq(arm), key].to_numpy()
            ax.bar(index, values.mean(), color=COLORS[arm], alpha=.75)
            ax.scatter(index + np.linspace(-.1, .1, 3), values, s=22, color='black', zorder=3)
        ax.set(ylim=(0, 1.03), title=title, xticks=range(4),
               xticklabels=['v1\nreference', 'MLP\nfusion', 'TF real\nmemory', 'TF random\nmemory'])
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Bars: three-seed mean; points: individual seeds. v1 differs in E1, inputs, loss and validation selection.')
    save_figure(fig, directory, 'metric_comparison')
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5), constrained_layout=True)
    values = pd.DataFrame(matrices)
    for ax, arm in zip(axes, ARMS):
        matrix = values.loc[values.variant.eq(arm), 'count'].to_numpy().reshape(14, 14)
        norm = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(norm, vmin=0, vmax=1, cmap='Blues')
        ax.set(title=LABELS[arm], xticks=range(14), yticks=range(14),
               xticklabels=class_names, yticklabels=class_names, xlabel='Predicted', ylabel='True')
        ax.tick_params(axis='x', rotation=90, labelsize=7); ax.tick_params(axis='y', labelsize=7)
        for a in range(14):
            for b in range(14):
                if matrix[a, b]: ax.text(b, a, str(matrix[a, b]), ha='center', va='center', fontsize=6,
                    color='white' if norm[a, b] > .5 else 'black')
    fig.suptitle('Primary seed 20261126; row-normalized colors, raw donor counts')
    save_figure(fig, directory, 'primary_confusion_matrices')
    fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
    diseases = class_names[1:]
    for index, arm in enumerate(ARMS):
        means = disease_auc[disease_auc.variant.eq(arm)].groupby('disease').AUROC_conditional.mean().reindex(diseases)
        ax.plot(range(13), means, '-o', color=COLORS[arm], label=LABELS[arm], alpha=.85)
    ax.axhline(.5, color='grey', linestyle='--', linewidth=1)
    ax.set(xticks=range(13), xticklabels=diseases, ylim=(0, 1.05), ylabel='Disease vs Control AUROC',
           title='Three-seed mean; score P(disease) / [P(disease) + P(Control)] from 14-class model')
    ax.legend(ncol=2); ax.grid(alpha=.15)
    save_figure(fig, directory, 'disease_vs_control_auc')


def compare_geometry(root, progress):
    """Compare only label-free E2; three arms share one frozen input cache."""
    output=root/'results'/NAME/'comparison'; output.mkdir(parents=True,exist_ok=True)
    figures_dir=root/'reports'/NAME/'figures'; figures_dir.mkdir(parents=True,exist_ok=True)
    panel_path=V0/'results/additional_validation_20261130/representation/sampled_cell_panel.tsv.gz'
    panel=geometry.load_panel(panel_path)
    source_metadata=V0/'results/prepared_20261126/metadata.tsv.gz'
    code_sha=sha(__file__)
    binding={'panel_sha256':sha(panel_path),'metadata':geometry.stat_identity(source_metadata),
        'implementation_sha256':code_sha,'arms':list(ARMS)}
    marker=output/'panel_alignment.json'
    if marker.exists():
        old=read(marker)
        if old['binding']!=binding: raise ValueError('fixed panel binding changed')
        alignment=old['alignment']
    else:
        progress('verifying_panel_alignment',sampled_cells=len(panel))
        alignment=geometry.validate_panel_alignment(panel,source_metadata,expected_full_cells=20610023)
        atomic_json(marker,{'binding':binding,'alignment':alignment})
    detail_tables=[];zero_tables=[];coordinates={};array_sources={};umap_facts={}
    for arm in ARMS:
        array=root/'results'/NAME/arm/'seed_20261126/cell_embeddings.npy'
        array_identity=geometry.stat_identity(array)
        array_sources[arm]=array_identity
        sample_path=output/f'{arm}_E2_sample.npy';sample_marker=sample_path.with_suffix('.json')
        sample_binding={**binding,'source':array_identity}
        if sample_marker.exists():
            old=read(sample_marker)
            if old['binding']!=sample_binding or old['sha256']!=sha(sample_path):
                raise ValueError('cached sampled E2 binding changed')
            vectors=np.load(sample_path,allow_pickle=False)
        else:
            progress('sample_E2',arm=arm)
            vectors=geometry.sample_array(array,panel.master_row.to_numpy(),expected_full_cells=20610023)
            if vectors.shape!=(16000,128):raise ValueError('all primary E2 representations must be128dimensional')
            temporary=sample_path.with_suffix('.partial.npy');np.save(temporary,vectors,allow_pickle=False);temporary.replace(sample_path)
            atomic_json(sample_marker,{'binding':sample_binding,'sha256':sha(sample_path)})
        progress('cross_donor_knn',arm=arm)
        with threadpool_limits(limits=2):
            details,zeros=geometry.query_metrics(panel,vectors,arm=arm,representation='E2')
        detail_tables.append(details);zero_tables.append(zeros)
        coordinate_path=output/f'{arm}_E2_umap.npz';coordinate_marker=coordinate_path.with_suffix('.json')
        coordinate_binding={'sample_sha256':sha(sample_path),'seed':SEEDS[0],'code_sha256':code_sha}
        if coordinate_marker.exists():
            old=read(coordinate_marker)
            if old['binding']!=coordinate_binding or old['sha256']!=sha(coordinate_path):
                raise ValueError('cached UMAP binding changed')
            with np.load(coordinate_path,allow_pickle=False) as cache:coords=cache['coordinates']
            facts=old['facts']
        else:
            progress('independent_umap',arm=arm)
            with threadpool_limits(limits=2):coords,status,facts=geometry.umap_coordinates(vectors,SEEDS[0])
            temporary=coordinate_path.with_suffix('.partial.npz')
            np.savez_compressed(temporary,coordinates=coords,status=status.astype(np.str_));temporary.replace(coordinate_path)
            atomic_json(coordinate_marker,{'binding':coordinate_binding,'sha256':sha(coordinate_path),'facts':facts})
        coordinates[arm]=coords;umap_facts[arm]=facts
    details=pd.concat(detail_tables,ignore_index=True);summary=geometry.summarize_queries(details)
    details.to_csv(output/'knn_query_metrics.tsv.gz',sep='\t',index=False,na_rep='NA')
    atomic_tsv(output/'knn_summary.tsv',summary)
    atomic_tsv(output/'zero_vector_counts.tsv',pd.concat(zero_tables,ignore_index=True))
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),sharey=True,constrained_layout=True)
    for ax,scope in zip(axes,geometry.SCOPES):
        for arm in ARMS:
            selected=summary.loc[summary.arm.eq(arm)&summary.scope.eq(scope)].sort_values('k')
            ax.plot(selected.k,selected.cell_type_donor_macro_cell_type_purity,'-o',
                color=COLORS[arm],label=LABELS[arm])
        ax.set(title=scope.replace('_',' '),xlabel='Cosine neighbors k',ylim=(0,1.02),xticks=[10,30,50])
        ax.grid(alpha=.2)
    axes[0].set_ylabel('Equal-type / equal-donor cell-type purity');axes[-1].legend(fontsize=8)
    fig.suptitle('Label-free CELL embedding; every same-donor reference excluded')
    save_figure(fig,figures_dir,'knn_cell_type_purity')
    geometry.plot_umaps(panel,coordinates,'E2',figures_dir,arms=ARMS,filename_suffix='v2_fusion')
    result={'complete':True,'representations':['E2_label_free_CELL'],'arms':list(ARMS),
        'sampled_panel_cells':len(panel),'query_cells':int(panel.is_query.sum()),
        'test_query_cells':int((panel.is_query&panel.model_split.eq('test')).sum()),
        'train_reference_cells':int(panel.model_split.eq('train').sum()),'same_donor_excluded':True,
        'k_values':[10,30,50],'input_array_identities':array_sources,'panel_alignment':alignment,
        'panel_sha256':sha(panel_path),'code_sha256':code_sha,'umap':umap_facts,
        'no_target_label_used_to_choose_embedding':True,'shared_input_geometry_not_repeated':True}
    atomic_json(output/'geometry_manifest.json',result)
    return summary,result


def render_report(root,metrics,bootstrap,correctness,knn):
    report=root/'reports'/NAME;output=root/'results'/NAME
    strict=knn.loc[knn.scope.eq('test_query_train_reference')&knn.k.eq(30)].set_index('arm')
    means=metrics.groupby('variant')[['macro_OVR_AUROC','balanced_accuracy','macro_f1','control_recall']].mean()
    std=metrics.groupby('variant')[['macro_OVR_AUROC','balanced_accuracy','macro_f1','control_recall']].std()
    table=[]
    for arm in ARMS:
        row={'조건':KOREAN[arm]}
        for key,title in [('macro_OVR_AUROC','Macro AUROC'),('balanced_accuracy','BA'),('macro_f1','Macro F1'),('control_recall','Control recall')]:
            row[title]=f'{means.loc[arm,key]:.3f} ± {std.loc[arm,key]:.3f}'
        row['kNN 순도 k=30']=float(strict.loc[arm,'cell_type_donor_macro_cell_type_purity']);table.append(row)
    delta=bootstrap.loc[bootstrap.metric.eq('macro_OVR_AUROC'),['candidate','baseline','difference','ci_lower_95','ci_upper_95']].copy()
    delta.candidate=delta.candidate.map(KOREAN);delta.baseline=delta.baseline.map(KOREAN)
    delta.columns=['비교 조건','기준','AUROC 차이','95% 구간 하한','95% 구간 상한']
    winner=means.loc[list(NEW_ARMS),'macro_OVR_AUROC'].idxmax()
    diff_mlp=float(means.loc['transformer_real','macro_OVR_AUROC']-means.loc['mlp_fusion','macro_OVR_AUROC'])
    diff_random=float(means.loc['transformer_real','macro_OVR_AUROC']-means.loc['transformer_random_memory','macro_OVR_AUROC'])
    now=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')
    text=f'''# v2 · 질환 대조학습과 Transformer 결합 비교

완료: {now} · 학습 서버 · 물리 GPU0 RTX 3090 · 전체 singlet 통합본

새 세 조건 중 평균 macro AUROC가 가장 높은 조건은 **{KOREAN[winner]}**다. 실제 질환 memory Transformer의 평균 차이는 MLP 대비 **{diff_mlp:+.4f}**, 무작위 memory Transformer 대비 **{diff_random:+.4f}**다. 평균 순위와 paired 불확실성을 함께 판단한다.

## 1. v2에서 바꾼 부분

모든 새 대조학습에 질환이 참여하도록 E1과 E2를 구성했다. E1은 질환 노드–질환 설명, 질환–유전자 관계를 정렬한다. Gene–gene 연결은 메시지 전달에 유지하지만 유전자만의 대조학습은 수행하지 않는다. 전체 gene text 특징을 보존하는 cosine 복원은 음성 쌍이 없는 재구성 목표다.

E2는 유전자별 발현을 질환별로 읽은 근거 토큰과 질환 지식 memory를 결합한다. **유전자 전체에 학습 가능한 self-attention을 적용하는 모델은 아니다.** Gene attention 요약은 고정된 E1 벡터로 계산하고, 그 뒤의 Transformer를 학습한다. 이 범위와 원 MAP의 gene-level token Transformer 구조를 구분한다. [MAP 공식 결합 구현](https://github.com/MAGIC-AI4Med/MAP/blob/629ebdc1617eaf89825185a1512d772eccc3dc7e/MAP/model/pert.py#L83)

| 조건 | 발현 근거 입력 | memory 입력 | 결합 | 대조학습의 질환 기준 |
|---|---|---|---|---|
| MLP 결합 | 공통 14개 토큰 | 실제 질환 13개 + 정상 | 파라미터 수를 맞춘 MLP | 실제 질환 벡터 + train 진단 |
| 실제 memory Transformer | 동일 | 실제 질환 13개 + 정상 | 2층·4 heads Transformer | 동일 |
| 무작위 memory Transformer | 동일 | 고정 무작위 벡터 13개 + 정상 | 같은 Transformer | **실제 질환 벡터 유지** |

무작위 조건은 입력 memory 가지의 의미 정보만 바꾼다. 공통 발현 토큰 자체도 질환 prior로 만들어졌고 NCE 기준도 실제 질환이므로, 질환 정보를 전부 제거한 조건은 아니다. MLP와 Transformer의 학습 파라미터 수는 각각 474,115 / 474,702개로 약 0.124% 차이다. 두 Transformer의 공유 학습 파라미터는 같은 seed에서 동일하게 초기화했다.

기존 v1 실제 연결 조건은 저장된 3개 모델을 참조한다. E1 목표·입력 차원·분류 head·대조학습·validation 선택 정책이 달라, v1과의 차이 전체를 Transformer 하나의 효과로 해석하지 않는다. 주 대조실험은 새 세 조건 사이의 비교다.

## 2. 전체 흐름

```text
외부 gene/disease text + gene–gene·disease–gene 관계
                    ↓
E1: 질환↔설명 CL + 질환→유전자 CL + gene 특징 복원
                    ↓ E1 고정
유전자 78,414×128 / 질환 13×128 지식 벡터
                    ↓ 전체 raw RNA를 한 번 순회
global 발현 토큰 1개 + 질환별 발현 근거 13개
                    ↓ train-only 표준화
발현 토큰 14개 + 지식 memory 14개 + CELL 1개 = 29개
                    ↓ MLP 또는 Transformer
label-free CELL embedding 128차원
                    ↓ donor×type×region 평균
        ↙ 별도 CE 분류기       ↘ 별도 projection ↔ 실제 질환 벡터
         임상 분류 CE           질환 prototype NCE
                     CE + 0.1 × NCE
```

질환 attention의 고정 가중치는 `exp(cos(disease,gene)/0.1)`이며 수치 안정을 위한 상수 이동을 적용했다. 각 세포의 logCP10K와 곱해 gene 벡터를 평균한다. 분모도 각 세포·질환마다 다시 계산한다. **HVG 선택이나 유전자 수 제한 없이 전체 78,414개를 유지**하며 발현이 0인 항의 가중치는 0이다. 동일한 연산 결과를 14×128=1,792차원 float32 캐시로 저장해 세 모델이 공유한다.

## 3. 데이터와 학습 범위

전체 **20,610,023세포 × 78,414유전자**, 원래 **train 1,271 / validation 364 / test 185 donor 그룹**, 14개 임상 진단을 유지했다. 원 RNA·기존 모델·donor 분할은 수정하지 않았다. 새 E1은 한 번 1,000 update 수행하고 세 E2 조건이 공유한다. E2는 조건당 3 seed, 각각 **2,580 update**, 총 **9회**다. 세 seed는 같은 분할의 초기값 반복이며 독립적인 test cohort 세 개가 아니다.

학습은 진단별 두 train donor, donor/type/region bag당 최대 32세포를 사용한다. 모든 train 세포를 매 epoch 통과하는 방식은 아니다. 같은 seed의 세 조건은 동일한 bag·세포 추출 schedule을 사용했다. 회전식 디스크의 무작위 접근을 줄이기 위해 예정된 train 행을 정렬해 RAM에 읽었으며 float16 양자화는 적용하지 않았다.

Checkpoint 선택에는 donor/type/region당 최대 128개 세포의 고정 validation panel을 사용했다. 행 선택에 진단값을 사용하지 않고 같은 panel을 모든 seed·조건에 적용했다. **최종 validation/test 평가와 primary seed 전체 세포 embedding은 전체 대상 세포를 사용**한다. v1의 전체 validation 세포 선택 방식과 차이가 있으므로 기존 v1은 수치 참조로만 둔다.

외부 prior는 v1에서 검증한 Open Targets 26.09의 직접 사람 유전학 관계 8,660개와 유전자 관계 183,441개를 사용했다. MS는 정확한 외부 ontology 매핑을 확인하지 못해 이름만 유지했다. Control은 E1 질환 노드로 만들지 않고 train loss로 학습하는 정상 memory·NCE anchor를 공유한다. 질환–유전자 연관을 발현 방향이나 인과 효과로 바꾸지 않았다.

## 4. 대조학습과 라벨 사용

E1의 질환–설명 정렬에는 13개 질환 노드가 모두 참여한다. 질환–유전자 CL의 query도 질환 노드이며, 후보 안의 알려진 다중 연결을 양성으로 유지한다. 관측되지 않은 유전자 관계는 확인된 비연관이라는 뜻은 아니다. E1에는 환자 RNA나 개인별 진단 라벨이 들어가지 않는다.

E2 NCE의 양성은 train donor의 실제 진단 대표 벡터, 음성 후보는 나머지 진단 대표 벡터다. 모든 조건에서 실제 질환 13개와 정상 anchor를 사용한다. CE는 별도 임상 분류기의 logits, NCE는 별도 projection의 cosine logits를 사용한다. NCE는 표준 cross entropy 형태이며 새로운 독립 감독정보나 새로운 수학적 loss를 주장하지 않는다.

모든 donor에게 같은 후보 memory 집합을 제공한다. 정답 질환을 골라 Transformer에 입력하지 않는다. `y`는 train loss에만 사용하며, kNN·UMAP에도 정답 질환 slot을 고른 벡터 대신 공통 CELL 표현을 사용한다.

## 5. 결과

{markdown(pd.DataFrame(table))}

분류 지표는 3 seed 평균 ± seed 표준편차다. Macro AUROC는 14개 진단의 one-vs-rest AUC를 동등 평균한다. BA는 진단별 recall 평균이다. kNN은 primary seed 20261126의 test query/train reference에서 유형 안의 donor 평균을 구한 뒤 유형을 동등 평균한 값이다.

![그림 1. 분류 성능 비교](figures/metric_comparison.png)

막대는 세 seed 평균, 점은 각 seed다. Control recall과 Macro F1도 함께 읽는다. 높은 AUROC만으로 정상 대조군을 안정적으로 분류한다고 판단하지 않는다.

![그림 2. 진단별 오분류](figures/primary_confusion_matrices.png)

Primary seed에서 행별 정규화한 색과 실제 test donor 수를 표시했다. 희소 진단은 test donor가 2–4개여서 오분류 한 건의 영향이 크다.

![그림 3. 질환별 Control 구분](figures/disease_vs_control_auc.png)

14분류 확률의 `P(질환)/(P(질환)+P(Control))`로 계산한 조건부 AUROC다. 질환별 이진 모델을 새로 학습한 값이 아니다.

![그림 4. CELL 표현의 세포 유형 보존](figures/knn_cell_type_purity.png)

기존과 같은 16,000개 고유 세포 패널·4,000개 query를 사용했다. 주 비교는 오른쪽 패널의 test query 454개와 train reference 10,905개, cosine k=30이다. 같은 donor의 모든 reference를 제외했다. k=10·50도 계산했다. 전체 세포쌍의 지표는 아니며 kNN 차이의 정식 검정은 하지 않았다.

![그림 5. Label-free CELL UMAP](figures/umap_E2_v2_fusion.png)

같은 패널에서 모델별 독립 UMAP을 적합했다. 위 행은 세포 유형, 아래 행은 진단이다. 좌표·회전·군집 사이 거리의 숫자를 서로 다른 패널 사이에서 직접 비교하지 않는다. 시각화에는 모든 split이 포함되며 held-out 성능은 정량 평가로 판단한다.

## 6. 같은 donor에서의 paired 차이

{markdown(delta)}

Primary seed의 고정된 모델에서 진단별 donor 수를 유지한 1,999회 paired bootstrap이다. 같은 재추출 가중치를 두 모델에 적용했다. 개별 95% 구간이며 여러 구간에 대한 동시 보정은 하지 않았다. 학습·E1 재학습 불확실성이나 새 cohort의 재현성은 포함하지 않는다.

{markdown(correctness[['candidate','baseline','baseline_only_correct','candidate_only_correct','p_exact_McNemar','q_BH_two_predefined_contrasts']])}

Exact McNemar 검정은 donor 정답/오답의 차이를 검정한다. AUROC 차이의 p값이 아니다. BH 검정군은 사전에 고정한 두 비교, 실제 memory Transformer 대 MLP / 실제 대 무작위 memory Transformer다.

## 7. 해석 범위

- Transformer 효과는 같은 1,792차원 입력·질환 NCE·데이터·검증 정책을 사용하는 MLP와 비교한다. 실제 memory의 효과는 같은 Transformer의 무작위 입력 memory 조건과 비교한다.
- 무작위 memory 조건에도 공통 질환별 발현 요약과 실제 질환 NCE가 남아 있다. 이 비교만으로 질환 지식 전체의 필요성을 판단하지 않는다.
- E1은 seed 20261126 한 번, E2만 세 seed다. 예전에 test를 확인한 뒤 수행한 확장 실험이며 새로운 독립 확인 cohort가 아니다.
- 원 통합 자료의 출처·진단 연관과 canonical/source donor ID의 실제 동일인 중복 가능성은 남아 있다.
- Attention은 고정된 유전자 요약 이후 29개 토큰 사이에서 학습한다. 유전자별 attention이 환자 라벨로 end-to-end 학습됐거나 질환 원인을 입증한 것으로 해석하지 않는다.

## 8. 실행 위치

기준 폴더: `{root}`

- 설정: `configs/disease_transformer_20261201.json`
- 구현: `src/disease_transformer/`
- E1·공유 발현 캐시·9회 학습·CELL embedding·geometry: `results/disease_transformer_20261201/`
- 로그: `logs/disease_transformer_20261201/`
- 보고서·표·PNG/PDF·검증: `reports/disease_transformer_20261201/`

학습 서버의 독립 세션 supervisor가 학습부터 보고서까지 실행했다. SSH·VS Code 종료에 의존하지 않으며 체크포인트·행 순서·원본·코드 해시를 확인해 복구한다. 서버 재부팅 뒤 자동 시작하는 서비스는 아니다. v0·v1과 원본 데이터는 보존했다.
'''
    path=report/'report.md';temporary=path.with_name('report.partial.md');temporary.write_text(text);temporary.replace(path)
    return path


def compare(root=ROOT):
    root=Path(root).resolve();report=root/'reports'/NAME;report.mkdir(parents=True,exist_ok=True)
    def progress(stage,**facts):
        value={'stage':stage,'complete':stage=='complete',
            'updated_KST':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds'),**facts}
        atomic_json(report/'comparison_status.json',value);print(json.dumps(value,ensure_ascii=False),flush=True)
    try:
        progress('saved_prediction_audit')
        with threadpool_limits(limits=2):metrics,_,bootstrap,correctness=score_tables(root)
        summary,geo=compare_geometry(root,progress)
        progress('writing_report');path=render_report(root,metrics,bootstrap,correctness,summary)
        import re
        links=[p for p in re.findall(r'\]\(([^)]+)\)',path.read_text()) if not p.startswith(('http:','https:','#'))]
        if any(not (report/p).is_file() or (report/p).stat().st_size==0 for p in links):
            raise ValueError('final report contains a missing local figure')
        result={'complete':True,'report':str(path),'report_sha256':sha(path),'new_training_runs':9,
            'legacy_v1_runs_reused':3,'all_genes':78414,'all_cells':20610023,'all_new_CL_includes_disease':True,
            'geometry_complete':geo['complete'],'code_sha256':sha(__file__),
            'score_manifest_sha256':sha(report/'score_comparison_manifest.json'),
            'figures_sha256':{p.name:sha(p) for p in (report/'figures').glob('*') if p.suffix in ('.png','.pdf')}}
        atomic_json(report/'final_verification.json',result)
        readme=root/'README.md'
        if readme.exists():
            source=readme.read_text();start,end='<!-- v2-current:start -->','<!-- v2-current:end -->'
            if start in source and end in source:
                left,tail=source.split(start,1);_,right=tail.split(end,1)
                block='\n**v2 비교 완료.** E1 1,000 update와 세 조건 × 세 seed의 E2 각 2,580 update, 전체 세포 표현·평가·보고서를 완료했다. [결과 보고서](reports/disease_transformer_20261201/report.md) · [최종 검증](reports/disease_transformer_20261201/final_verification.json)\n'
                temporary=readme.with_name('README.partial.md');temporary.write_text(left+start+block+end+right);temporary.replace(readme)
        progress('complete',report=str(path));return result
    except BaseException as error:
        progress('failed',error=repr(error));raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args();compare(args.root)


if __name__=='__main__':main()
