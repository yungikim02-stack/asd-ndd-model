#!/usr/bin/env python3
"""Expand the completed v0 report using saved outputs; never retrain a model."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / 'reports/full_master_20261126'
    extra = output / 'extended'
    figures = extra / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    (extra / 'tables').mkdir(parents=True, exist_ok=True)
    results = root / 'results/disease_20261126'
    prepared = root / 'results/prepared_20261126'
    prior_dir = root / 'assets/full_master_prior_20261126'
    config_path = root / 'configs/run_20261126.json'
    config = read(config_path)
    support = read(prepared / 'class_support.json')
    preparation = read(prepared / 'preparation_manifest.json')
    prior = read(prior_dir / 'prior_manifest.json')
    metrics_manifest = read(extra / 'metrics_manifest.json')
    embedding_manifest = read(extra / 'embedding_manifest.json')
    if preparation.get('complete') is not True or prior.get('complete') is not True:
        raise ValueError('only completed preparation/prior outputs can be reported')
    if metrics_manifest.get('complete') is not True or embedding_manifest.get('complete') is not True:
        raise ValueError('finish saved-output diagnostics and UMAP before publishing the expanded report')
    runs = [read(results / f'seed_{seed}/run_manifest.json') for seed in config['seeds']]
    if any(r.get('complete') is not True or r.get('test_used_for_selection') is not False for r in runs):
        raise ValueError('all prespecified seeds must be complete without test-based selection')
    primary = next(r for r in runs if r['seed'] == config['primary_seed'])
    test = primary['splits']['test']
    val = primary['splits']['val']
    baseline = primary['source_only_baseline']['splits']['test']
    labels = [k for k, _ in sorted(preparation['class_to_index'].items(), key=lambda v: v[1])]
    control_index = labels.index('Control')
    cm = np.asarray(test['confusion_matrix'])
    n_control = int(cm[control_index].sum())
    n_control_correct = int(cm[control_index, control_index])
    all_control_correct = [int(r['splits']['test']['confusion_matrix'][control_index][control_index]) for r in runs]
    if any(all_control_correct):
        raise ValueError('the expanded report text assumes the audited zero-control-recall result')
    splits = pd.read_csv(prepared / 'donor_splits.tsv', sep='\t')
    split_counts = splits.groupby('split').size().to_dict()
    graph = prior['graph']
    nodes = prior['nodes']
    coverage = np.array([[graph['functional_description_and_connected_genes'],
                          graph['functional_description_and_isolated_genes']],
                         [graph['identifier_only_and_connected_genes'],
                          graph['identifier_only_and_isolated_genes']]])
    first_losses = pd.read_csv(prior_dir / 'first_encoder/training.tsv', sep='\t')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    image = axes[0].imshow(coverage, cmap='YlGnBu')
    axes[0].set(xticks=[0, 1], xticklabels=['Connected', 'Isolated'],
                yticks=[0, 1], yticklabels=['Functional description', 'Identifier text only'],
                title='Gene prior coverage (all master genes)')
    for (i, j), value in np.ndenumerate(coverage):
        axes[0].text(j, i, f'{value:,}\n{100*value/prior["gene_count"]:.1f}%',
                     ha='center', va='center', color='white' if value > coverage.max()/2 else '#152a3d')
    fig.colorbar(image, ax=axes[0], label='Gene nodes', shrink=.8)
    for name, label, color in [('loss', 'Total', '#233e5b'),
                               ('relation_loss', 'Relation reconstruction', '#087f8c'),
                               ('description_loss', 'Description preservation', '#d5962f')]:
        axes[1].plot(first_losses['update'], first_losses[name], label=label, color=color)
    axes[1].set(xlabel='GNN optimizer update', ylabel='Pretraining loss',
                title='First encoder: diagnosis-free pretraining', yscale='log')
    axes[1].legend(frameon=False, fontsize=8)
    figstem = figures / 'fig07_gene_prior_coverage_and_training'
    fig.savefig(figstem.with_suffix('.png'), dpi=180, bbox_inches='tight')
    fig.savefig(figstem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame([{'functional_text': bool(i == 0), 'connected': bool(j == 0),
                   'genes': int(coverage[i, j]), 'fraction_all_genes': float(coverage[i, j] / prior['gene_count'])}
                  for i, j in np.ndindex(coverage.shape)]).to_csv(extra / 'tables/gene_prior_coverage.tsv', sep='\t', index=False)

    seed_rows = [[r['seed'], r['updates_completed'], r['best_update'],
                  f"{r['splits']['test']['balanced_accuracy']:.3f}",
                  f"{r['splits']['test']['macro_f1']:.3f}",
                  f"{r['splits']['test']['auroc_ovr_macro']:.3f}"] for r in runs]
    baseline_rows = []
    for r in runs:
        for name, m in [('v0', r['splits']['test']), ('Source-only', r['source_only_baseline']['splits']['test'])]:
            baseline_rows.append([r['seed'], name, f"{m['balanced_accuracy']:.3f}",
                                  f"{m['macro_f1']:.3f}", f"{m['auroc_ovr_macro']:.3f}"])
    seed_agreement = pd.read_csv(extra / 'tables/seed_prediction_agreement.tsv', sep='\t')
    saved_metrics = pd.read_csv(extra / 'tables/seed_metrics.tsv', sep='\t')
    primary_ap = float(saved_metrics.loc[saved_metrics['method'].eq('v0') &
                                       saved_metrics['seed'].astype(str).eq(str(config['primary_seed'])),
                                       'macro_average_precision'].iloc[0])
    precision = np.divide(np.diag(cm), cm.sum(axis=0), out=np.zeros(len(labels), dtype=float), where=cm.sum(axis=0)>0)
    recall = np.diag(cm) / cm.sum(axis=1)
    f1 = np.divide(2*precision*recall, precision+recall, out=np.zeros(len(labels)), where=precision+recall>0)
    class_rows = []
    for i, label in enumerate(labels):
        class_rows.append([label, int(cm.sum(axis=1)[i]), int(cm[i, i]),
                           f'{precision[i]:.3f}' if cm.sum(axis=0)[i] else 'NA (예측0)',
                           f'{recall[i]:.3f}', f'{f1[i]:.3f}',
                           f"{test['auroc_ovr_by_class'][str(i)]:.3f}"])
    supports = [r for r in support['class_support'] if r['included_in_supervision']]
    support_rows = [[r['class_label'], r['train_donors'], r['val_donors'], r['test_donors'],
                     '희소군 탐색' if r['exploratory_rare_class'] else '기본 기준'] for r in supports]
    contrastive_support = {label: sum(str(i) in s['donors_by_class'] for s in primary['sampling']['contrastive_strata'])
                           for i, label in enumerate(labels)}
    pd.DataFrame([{'class_label': k, 'supported_type_region_strata': v} for k, v in contrastive_support.items()]).to_csv(
        extra / 'tables/contrastive_class_support.tsv', sep='\t', index=False)
    umap_png = next((p for p in sorted(figures.glob('*.png')) if 'umap' in p.name.lower()), None)
    if umap_png is None:
        raise ValueError('embedding UMAP figure missing')
    sample_path = extra / 'tables/embedding_sample_metadata.tsv'
    # The visualization manifest contains the exact row selection and coverage;
    # its output filename is deliberately discovered without assuming an alias.
    for p in sorted((extra / 'tables').glob('*sample*metadata*.tsv')):
        sample_path = p
        break
    n_sample = int(embedding_manifest['sampled_cells'])
    if not sample_path.exists() or len(pd.read_csv(sample_path, sep='\t')) != n_sample:
        raise ValueError('UMAP sample table does not match its manifest')
    control_destinations = sorted([(labels[i], int(v)) for i, v in enumerate(cm[control_index]) if v], key=lambda x: -x[1])
    top_errors = '·'.join(f'{name} {count}개' for name, count in control_destinations[:3])
    total_updates = sum(r['updates_completed'] for r in runs)
    max_slots = primary['updates_completed'] * len(labels) * config['donors_per_class_per_batch'] * config['cells_per_bag']
    block = []
    def add(*values):
        block.extend(values)
    def picture(path, title, meaning):
        add(f'![{title}]({path})', '', f'**{title}.** {meaning}', '')

    add('# v0 · 전체 통합 자료 분석 결과', '',
        f"분석 완료: 2026-11-29 21:09 KST · 상세 보고서 갱신: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='minutes')}",
        f'서버 **d6** · 원 실행 장치 **물리 GPU0** · 보고서 추가 계산은 CPU', '',
        '**실행은 완료됐지만, 현재 결과만으로 word vector·그래프가 질환 정보를 개선했다고 판단할 수 없다.** '
        f"Primary seed의 test macro OVR AUROC는 **{test['auroc_ovr_macro']:.3f}**이지만, 대조군 **{n_control}개 donor 그룹 중 정답은 {n_control_correct}개**였다. "
        f"출처만 입력한 baseline의 balanced accuracy **{baseline['balanced_accuracy']:.3f}**가 v0의 **{test['balanced_accuracy']:.3f}**보다 높았다.", '',
        '이 문서는 기존 예측·학습 이력·저장 embedding을 이용해 결과를 자세히 정리한 것이다. '
        '모델 재학습, test 기반 checkpoint 선택, gene perturbation은 추가하지 않았다.', '',
        '## 1. 데이터와 분석 단위', '',
        table(['항목', '이번 실행'], [
            ['전체 통합본', f"{preparation['cells']:,}세포 × {preparation['genes']:,}유전자"],
            ['고정 E1 readout·E2 embedding 저장', '전체 세포, 각각128차원; 나머지 라벨 미확인 세포도 보존'],
            ['진단 감독학습·평가의 기본 적격 세포', f"{support['supervised_cells']:,}세포; train·val·test 포함"],
            ['SupCon 기본 적격 세포', f"{support['supcon_eligible_cells']:,}세포; 실제 쌍은 train 내 조건별로 구성"],
            ['학습 / 검증 / 평가 donor 그룹', f"{split_counts['train']:,} / {split_counts['val']:,} / {split_counts['test']:,}"],
            ['진단군', f"{len(labels)}개: " + ', '.join(labels)],
            ['분할', '진단별 약7:2:1, 최소 분할 donor 수를 먼저 충족; 세 seed가 같은 분할 사용'],
            ['Primary seed', str(config['primary_seed']) + '; test 성능으로 선택하지 않음']]), '',
        '**전체 세포의 embedding을 만들었다는 것과 모든 세포를 E2 학습에서 빠짐없이 사용했다는 것은 다르다.** '
        f"E2는 update마다 진단별2개 donor bag에서 최대32세포를 추출했다. Seed당 CE 입력은 최대 **{max_slots:,} cell-slot**이고 반복 추출이 가능하다. "
        f"학습 donor **{split_counts['train']:,}개 전체**의 방문은 확인했지만, 모든 학습 세포의 방문을 보장한 설계는 아니다.", '',
        '표와 그림의 donor는 **canonical/source donor 그룹**이다. 다른 연구·바이오뱅크 사이에 같은 사람이 다시 포함됐는지 외부 검증하지 못했으므로, '
        '이 수를 검증된 독립 사람 수로 바꾸어 해석하지 않는다. 같은 canonical donor의 여러 유형·영역은 같은 분할에 두었다.', '',
        table(['진단', 'Train', 'Validation', 'Test', '지원 기준'], support_rows), '')
    picture('extended/figures/fig06_donor_class_support.png', '그림 1. 진단별 donor 분할',
            '세포 수가 아니라 실제 분류·평가의 그룹 수를 보여준다. ASD test4개, Dup15q·MDD·PSP test각2개처럼 작은 군은 점수1개가 크게 움직일 수 있다. 희소 Dup15q는 최소 donor 예외를 적용한 탐색군이다.')
    add('## 2. 모델과 업데이트 범위', '', '```text',
        '유전자 기능 설명 / ID → BioBERT 고정 → MAP-KG gene GNN 사전학습',
        '                                         ↓ E1 고정: gene vector128차원',
        '세포 raw RNA counts → logCP10K 가중 평균 → E1 cell readout128차원',
        '                                         ↓ train donor만으로 표준화',
        '                                  E2 cell encoder',
        '                                   ↙             ↘',
        '                         donor bag SupCon     진단 decoder CE',
        '                                   ↘             ↙',
        '                                CE + 0.1 × SupCon',
        '```', '',
        'E1은 진단을 사용하지 않고 관계 복원·설명 정보 보존으로1,000회 학습했다. 이후 BioBERT·E1·gene prior는 고정하고 E2·projection·진단 decoder를 업데이트했다. '
        'SupCon은 같은 broad cell type·coarse region 안의 서로 다른 donor bag을 사용한다. 같은 진단을 positive, 다른 진단을 negative로 둔다.', '',
        f"지원되는 type×region stratum은 **{len(primary['sampling']['contrastive_strata'])}개**다. "
        f"Control·PD는 각각{contrastive_support['Control']}개, ASD는{contrastive_support['ASD']}개, MS는{contrastive_support['MS']}개, Dup15q는{contrastive_support['Dup15q']}개다. "
        '따라서14개 진단이 같은 양의 대조학습을 받은 것은 아니다. Dup15q도 CE에는 포함하지만 이번 조건에서 SupCon 지원 쌍은 없었다.', '',
        table(['Gene prior 항목', '수'], [
            ['전체 노드', f"{prior['gene_count']:,}"],
            ['기능 설명이 직접 매칭된 노드', f"{nodes['functional_description_genes']:,} ({100*nodes['functional_description_genes']/prior['gene_count']:.1f}%)"],
            ['이름·ID만 인코딩한 노드', f"{nodes['identifier_only_genes']:,}"],
            ['MAP-KG 무방향 고유 edge', f"{graph['canonical_undirected_edges']:,}"],
            ['연결된 노드 / 고립 노드', f"{graph['connected_genes']:,} / {graph['isolated_genes']:,}"],
            ['기능 설명도 있고 연결도 있는 노드', f"{graph['functional_description_and_connected_genes']:,}"]]), '')
    picture('extended/figures/fig07_gene_prior_coverage_and_training.png', '그림 2. Gene prior의 정보 범위와 E1 학습',
            '왼쪽은 기능 설명·연결의2×2범위, 오른쪽은 E1의 관계 복원·설명 보존 loss다. 전체 유전자를 유지했지만 모든 노드에 기능 설명과 이웃 정보가 있는 것은 아니다. '
            'E1 loss 감소는 사전학습 목표를 최적화했다는 증거이며, 유전자 관계의 독립 검증 성능이나 질환 분류 개선의 증거로 사용하지 않는다.')
    add('## 3. 학습 이력과 seed별 결과', '',
        f"E2는 세 seed에서 각각{primary['updates_completed']:,}회, 합계 **{total_updates:,}회** 업데이트했다. "
        '최대 budget은 학습 donor 수에 따른 기존 규칙으로2,580회가 됐다. 검증은258회마다 시행했고 최저 macro donor/class CE checkpoint를 선택했다. '
        '세 seed는 같은 분할을 반복하므로 독립적인3개 test cohort가 아니다.', '',
        table(['Seed', '학습 update', '선택 update', 'Balanced accuracy', 'Macro F1', 'Macro OVR AUROC'], seed_rows), '',
        f"Primary test는185개 donor 그룹 중 **{int(np.trace(cm))}개를 맞혔고 전체 accuracy는{np.trace(cm)/cm.sum():.3f}**다. "
        'Balanced accuracy0.643은 전체 그룹의64.3%를 맞혔다는 뜻이 아니라, 진단별 recall을 같은 비중으로 평균한 값이다.', '',
        'Balanced accuracy는 진단별 recall의 평균, macro F1은 진단별 precision·recall 균형의 평균이다. '
        'OVR AUROC는 해당 진단을 나머지13개 진단 전체와 구분하는 점수의 순위를 평가한다. '
        '**ASD OVR AUROC가 높아도 ASD 대 Control2분류 AUROC와 같지 않다.**', '')
    add('같은185개 test 그룹의 최종 진단 예측 일치도도 확인했다. Seed를 바꾸면 일부 예측이 바뀌지만 대조군 예측 실패는 세 seed 모두에서 유지됐다.', '',
        table(['Seed A', 'Seed B', '같은 예측 / 전체', '예측 일치율'],
              [[int(r.seed_a), int(r.seed_b), f'{int(r.same_argmax_groups)}/{int(r.test_groups)}', f'{r.argmax_agreement:.3f}']
               for r in seed_agreement.itertuples()]), '')
    picture('extended/figures/fig05_training_losses.png', '그림 3A. E2의 CE·SupCon 학습 loss',
            '진단 분류 CE와 가중된0.1×SupCon을 분리해 보여준다. 옅은 선은 raw mini-batch loss, 진한 선은 직전101update의 이동평균이다. '
            '대조학습이 실제로 수행됐는지 확인하되, 훈련 loss가 낮아졌다는 이유만으로 일반화 성능을 판단하지 않는다.')
    picture('figures/validation_selection.png', '그림 3B. 검증 CE와 선택 checkpoint',
            'Seed20261126·20261127은2,580회, seed20261128은2,322회 checkpoint를 선택했다. 최종 test 결과는 선택 이후의 한 번의 평가다. 추가 보고서 그림을 보면서 threshold·seed를 test에 맞추어 조정하지 않았다.')
    add('## 4. 저장된 embedding은 어떻게 달라졌는가', '')
    picture(str(umap_png.relative_to(output)), '그림 4. E1 readout과 E2 embedding의 UMAP',
            f'전체 master에서 고정 seed로 균등 추출한 동일 **{n_sample:,}세포**를 사용했다. 진단·세포 유형·출처·분할로 색을 바꾸어 본다. '
            '두 공간의 UMAP은 각각 독립적으로 적합했으므로 좌표·회전·군집 간2차원 거리의 숫자를 직접 비교하지 않는다. '
            '균등 추출 세포는 전체 자료 구성의 근사 표본이며 희소 진단이 작게 보일 수 있다. Train·val·test와 감독학습 제외 세포를 함께 표시한 기술적 시각화이며 held-out 성능 지표가 아니다.')
    sample_counts = embedding_manifest['sample_counts']
    unknown_types = sample_counts.get('broad_cell_type', {}).get('Unknown', 0)
    add(f"표본에는75개 dataset ID가 포함됐다. Broad type Unknown은 **{unknown_types:,}/{n_sample:,}세포**다. "
        '진단 색에는14개 학습 진단군 외에도 감독학습에서 제외된 진단·미확인 세포가 포함된다. 출처는 상위8개와 Other로 표시했다. '
        '**E1은 표준화 전 저장 readout, E2는 train 전용 표준화와 학습을 거친 출력**이므로 그림의 차이를 E2 loss 하나의 효과로 분리하지 않는다.', '')
    add('UMAP에서 분리된 모습만으로 질환 신호의 개선을 주장하지 않는다. 질환·출처·세포 유형이 함께 연관돼 있을 수 있다. '
        '이 그림은 새로 생성한 시각화이며, 기존20,610,023세포의 embedding 파일 자체를 재계산하거나 모델을 학습하지 않았다.', '',
        '## 5. 어떤 진단을 맞히고 틀렸는가', '')
    picture('figures/test_confusion.png', '그림 5A. Primary seed의 donor 수 confusion matrix',
            '행은 기록된 진단, 열은 가장 높은 예측 확률의 진단이다. 세포별 투표가 아니라 donor×type×region별 확률을 동일 가중 평균한 donor 결과다. 이 행렬의 숫자는 RNA count가 아니라 donor 그룹 수다.')
    picture('extended/figures/fig01_primary_confusion_normalized.png', '그림 5B. 진단별로 정규화한 confusion matrix',
            '각 행의 합을1로 맞춰 진단별 recall과 오분류 방향을 비교한다. Primary 대조군은 '
            f'{top_errors} 등으로 분산됐으며 대조군으로 예측된 그룹은0개였다. 큰 군·작은 군의 점유율 차이는 원 donor 수와 함께 해석한다.')
    add(table(['진단', 'Test 그룹', '정답', 'Precision', 'Recall', 'F1', 'OVR AUROC'], class_rows), '',
        '대조군처럼 해당 진단으로 예측한 경우가 없으면 precision은 정의되지 않는다(NA). Macro F1 등 집계에서는0으로 처리한다. '
        'Test2~4개인 군의 높은 AUROC·recall은 추정 불확실성이 크며, 이 표에는 새로운 p값이나 신뢰구간을 계산하지 않았다.', '')
    picture('extended/figures/fig02_per_class_metrics.png', '그림 6. 진단별 성능과 seed 변동',
            '전체 평균이 가리는 진단별 차이를 본다. 세 seed와 출처 baseline의 진단별 AUROC·recall을 함께 비교한다. '
            '서로 다른 seed의 작은 차이를 통계적으로 유의한 우열로 해석하지 않는다. 진단별 precision·recall·F1·average precision과 ROC/PR 좌표는 부속 TSV에 저장했다.')
    add(f'Primary의 진단별 average precision을 평균한 macro AP는 **{primary_ap:.3f}**다. '
        'AP는 각 진단을 높은 점수 순서로 찾아낼 때 precision·recall의 관계를 요약한다. '
        '진단 유병 비율의 영향을 받으므로 AUROC와 같은 척도로 바꾸어 읽거나,0.5를 공통 무작위 기준으로 사용하지 않는다.', '')
    add('## 6. 출처 정보만으로도 같은 진단을 예측할 수 있는가', '',
        table(['Seed', '모델', 'Balanced accuracy', 'Macro F1', 'Macro OVR AUROC'], baseline_rows), '')
    picture('extended/figures/fig03_model_vs_source_baseline.png', '그림 7. v0와 source-only baseline',
            'Baseline은 발현·gene text·graph 없이 donor의 자료 출처 구성만 사용한다. 동일 donor 분할의 test 결과다. '
            '이번 결과에서는 source-only가 v0보다 balanced accuracy·macro F1이 높다. v0의 높은 AUROC만으로 문헌 지식이나 그래프의 이득을 주장할 근거가 부족하다.')
    add('이 비교로 **출처와 진단이 강하게 얽혀 있다는 문제**를 확인한다. 그러나 v0의 예측이 전부 출처 때문이라는 인과 결론은 내리지 않는다. '
        '그 구분에는 같은 연구 내 비교, 새로운 연구를 통째로 제외하는 평가, 정보 제거 대조실험이 추가로 필요하다. '
        'Source-only의 원 예측 확률은 저장되지 않아, 이 보고서에서는 저장된 AUROC·confusion matrix를 사용했다. '
        '새로운 source-only ROC/PR곡선이나 AP를 재구성한 것처럼 표시하지 않는다.', '',
        '## 7. 대조군 분류 실패를 어떻게 읽어야 하는가', '')
    picture('extended/figures/fig04_control_diagnostics.png', '그림 8. 대조군 확률과 최종 예측의 점검',
            f'Primary test에서 대조군 정답은{n_control_correct}/{n_control}개이며, validation에서도 '
            f"{int(np.asarray(val['confusion_matrix'])[control_index, control_index])}/{int(np.asarray(val['confusion_matrix'])[control_index].sum())}개다. "
            '세 seed가 모두 같은 실패를 보여 단일 초기값의 우연만으로 설명하기 어렵다. '
            'OVR AUROC는 확률의 순위를,14분류 argmax는 다른13개 점수와의 직접 경쟁을 평가하므로 둘은 다른 현상을 나타낸다.')
    add('A는 실제 대조군과 나머지 진단의 `P(Control)` 분포가 겹치는지, B는 `P(Control)`과 가장 큰 다른 진단 확률 중 어느 쪽이 높은지 보여준다. '
        'B의 모든 점이 대각선 위에 있어 다른 진단이 선택된다. C의 margin은 `P(Control) − max P(다른 진단)`이며 모든 값이 음수다. '
        'D는 고정 확률 구간별 예측값과 관측 대조군 비율의 기술적 비교다. 표본이1~3개인 구간도 있어 그 모양을 안정적인 calibration 곡선으로 해석하지 않는다. '
        'Test를 이용한 threshold 조정이나 확률 재보정은 수행하지 않았다.', '')
    add('**확인된 사실:** 대조군 score·argmax의 실패가 있고, 출처 baseline도 더 높으며, 진단별 donor·SupCon 지원이 다르다. '
        '**아직 원인을 분리하지 못한 부분:** 대조군의 이질성, 자료 출처, 발현 가중 readout의 압축, 진단 균등 sampling, CE와 SupCon의 역할이 각각 얼마나 영향을 줬는지는 재학습 대조가 없다. '
        '따라서 특정 모듈 하나를 원인으로 확정하지 않는다. Test 결과를 본 뒤 임의 threshold를 적용한 보정 성능도 보고하지 않는다.', '',
        '## 8. 이번 실행에 포함된 결과와 아직 없는 실험', '',
        table(['항목', '상태와 해석 범위'], [
            ['전체 세포 E1/E2 embedding·모델 checkpoint', '완료. 원래 순서와128차원을 보존'],
            ['진단 donor 그룹 held-out 평가·3seed', '완료. 같은 분할의 초기값 반복'],
            ['진단별 AUROC·recall·F1·Control 진단', '저장 예측으로 상세 계산·보고서 추가'],
            ['출처 baseline', '기존 실행에서 완료. 발현 모델의 출처 교란을 점검'],
            ['학습 전후 UMAP', '저장 embedding의 고정15,000세포 시각화 추가'],
            ['kNN 순도·batch ASW·분포 거리·shift 재현성', '이번 전체 master 실행에는 미수행. 과거 pilot 결과를 대신 넣지 않음'],
            ['텍스트 없음/섞음·graph 없음/연결 섞음·CE-only 대조', '미수행. Word vector·graph·SupCon 각각의 이득은 아직 분리되지 않음'],
            ['C3 marker 양성 대조·C4 단일 유전자 perturbation', '미수행. 질환 축 반응·표적 특이성 결과는 아직 없음'],
            ['DEG·pathway·외부 atlas 일반화', '이번 실행에 대한 별도 검증 없음']]), '',
        '## 9. 결론과 다음 검증', '',
        '이번 결과는 **전체 입력을 처리하는 모델 파이프라인이 실제로 끝까지 실행됐다는 것**을 보여준다. '
        '현재 decoder는 정상 대조군을 분류하지 못했고 source-only baseline을 넘지 못했다. '
        '따라서 질환 분류기의 유효성, word vector의 추가 가치, 그래프 구조의 이득을 입증한 결과로 정리하지 않는다.', '',
        '다음에는 우선 대조군 실패와 출처 영향을 확인하고, 같은 세포·donor 분할·학습 budget에서 text·graph·SupCon을 하나씩 바꾸는 대조실험이 필요하다. '
        '그다음 C3·C4를 연결해 embedding의 입력 반응과 질환 축 방향을 평가할 수 있다. 이 추가 학습·perturbation은 이번 보고서 보완 작업에서는 실행하지 않았다.', '',
        '## 10. 결과 파일과 재현', '',
        table(['산출물', '위치'], [
            ['추가 그림 PNG·PDF', '[extended/figures](extended/figures/)'],
            ['진단별 지표·ROC/PR 좌표·대조군·seed 일치도', '[extended/tables](extended/tables/)'],
            ['진단별 대조학습 지원', '[contrastive_class_support.tsv](extended/tables/contrastive_class_support.tsv)'],
            ['추가 지표 검증·출처', '[metrics_manifest.json](extended/metrics_manifest.json)'],
            ['UMAP 표본·차원 축소 설정', '[embedding_manifest.json](extended/embedding_manifest.json)'],
            ['전체 세포 저장·seed별 원 예측·checkpoint', f'`{results}`'],
            ['고정 readout·전체 metadata·donor 분할', f'`{prepared}`'],
            ['전체 gene prior·연결 근거', f'`{prior_dir}`']]), '',
        '보고서 추가 계산은 `.envs/gnn`의 Python으로 아래 스크립트를 순서대로 실행한다. 모델 학습을 다시 호출하지 않는다.', '',
        '```bash', f"cd '{root}'",
        '../../.envs/gnn/bin/python scripts/summarize_full_master_results.py',
        '../../.envs/gnn/bin/python scripts/plot_full_master_embeddings.py',
        '../../.envs/gnn/bin/python scripts/extend_full_master_report.py',
        '```', '',
        '표본 추출·UMAP 설정의 정확한 CLI와 입력 경로는 각 `--help` 및 manifest에 기록한다. '
        '최초 요약 보고서는 `extended/archive/`에 보존했다. 원래 학습·예측·checkpoint·전체 embedding은 변경하지 않았다.', '')

    archive = extra / 'archive'
    archive.mkdir(exist_ok=True)
    report_path = output / 'report.md'
    manifest_path = output / 'report_manifest.json'
    for path in [report_path, manifest_path]:
        backup = archive / ('before_expansion_' + path.name)
        if path.exists() and not backup.exists():
            shutil.copy2(path, backup)
    text = '\n'.join(block)
    image_paths = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', text)
    if any(not (output / path).is_file() for path in image_paths):
        raise ValueError('a report figure is missing')
    temporary = report_path.with_suffix('.md.partial')
    temporary.write_text(text)
    temporary.replace(report_path)
    manifest = {'model_name': 'v0', 'complete': True, 'report': str(report_path),
                'primary_seed': config['primary_seed'], 'input_cells': preparation['cells'],
                'genes': preparation['genes'], 'figures': [str(output / p) for p in image_paths],
                'expanded_report_updated_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                'training_rerun': False, 'original_model_outputs_modified': False,
                'metrics_manifest': str(extra / 'metrics_manifest.json'),
                'embedding_manifest': str(extra / 'embedding_manifest.json'),
                'report_sha256': sha(report_path), 'report_builder_sha256': sha(Path(__file__)),
                'figure_sha256': {p: sha(output / p) for p in image_paths}}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    validation_state=root/'reports/additional_validation_20261130/workflow_status.json'
    if validation_state.exists():
        from publish_validation_in_existing_report import publish
        publish(root, read(validation_state))
    print(json.dumps({'complete': True, 'report': str(report_path), 'figure_count': len(image_paths)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
