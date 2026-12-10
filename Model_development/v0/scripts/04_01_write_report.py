"""Write the v0 report and figures from completed, prespecified seed runs."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def write_report(config_path, results, output):
    config_path = Path(config_path).resolve(); results = Path(results).resolve(); output = Path(output).resolve()
    config = json.loads(config_path.read_text())
    summary = json.loads((results/'seed_summary.json').read_text())
    if summary.get('complete') is not True or [r['seed'] for r in summary['runs']] != config['seeds']:
        raise ValueError('all prespecified seed runs must finish before a final report')
    prepared = json.loads((results.parent/'prepared_20261126/preparation_manifest.json').read_text())
    support = json.loads((results.parent/'prepared_20261126/class_support.json').read_text())
    prior = json.loads((Path(config['model_root'])/'assets/full_master_prior_20261126/prior_manifest.json').read_text())
    runs = []
    for seed in config['seeds']:
        folder = results/f'seed_{seed}'
        run = json.loads((folder/'run_manifest.json').read_text())
        if run.get('complete') is not True or run.get('test_used_for_selection') is not False:
            raise ValueError(f'seed {seed} is incomplete or used test data for selection')
        runs.append((seed, folder, run))
    labels = [label for label,index in sorted(prepared['class_to_index'].items(),key=lambda item:item[1])]
    output.mkdir(parents=True, exist_ok=True); figures = output/'figures'; figures.mkdir(exist_ok=True)
    primary = next(run for seed,_,run in runs if seed == config['primary_seed'])
    cm = np.asarray(primary['splits']['test']['confusion_matrix'])
    fig, ax = plt.subplots(figsize=(max(5,len(labels)*.6), max(4,len(labels)*.55)))
    image = ax.imshow(cm,cmap='Blues'); fig.colorbar(image,ax=ax,label='Donor groups')
    ax.set(xticks=np.arange(len(labels)),yticks=np.arange(len(labels)),xticklabels=labels,yticklabels=labels,
        xlabel='Predicted diagnosis',ylabel='Recorded diagnosis',title=f"v0 held-out donors | seed {config['primary_seed']}")
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
    if len(labels)<=16:
        for (row,col),value in np.ndenumerate(cm): ax.text(col,row,str(value),ha='center',va='center')
    fig.tight_layout(); fig.savefig(figures/'test_confusion.png',dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1,len(runs),figsize=(5*len(runs),3.7),squeeze=False)
    for ax,(seed,folder,run) in zip(axes[0],runs):
        history = json.loads((folder/'validation_history.json').read_text())
        ax.plot([v['update'] for v in history],[v['macro_donor_class_ce'] for v in history],marker='.')
        ax.axvline(run['best_update'],color='#008895',ls='--',label='Selected checkpoint')
        ax.set(xlabel='Optimizer updates',ylabel='Validation macro donor/class CE',title=str(seed)); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figures/'validation_selection.png',dpi=170); plt.close(fig)
    rows = []
    for seed,_,run in runs:
        metrics = run['splits']['test']; baseline = run.get('source_only_baseline',{})
        rows.append({'seed':seed,'primary':seed==config['primary_seed'],'updates':run['updates_completed'],
            'selected_update':run['best_update'],'test_donors':metrics['donors'],
            'balanced_accuracy':metrics['balanced_accuracy'],'macro_f1':metrics['macro_f1'],
            'macro_OVR_AUROC':metrics['auroc_ovr_macro'],
            'source_only_balanced_accuracy':baseline.get('splits',{}).get('test',{}).get('balanced_accuracy'),
            'SupCon_updates':run['updates_with_valid_contrastive_anchors']})
    pd.DataFrame(rows).to_csv(output/'seed_metrics.tsv',sep='\t',index=False)
    lines = ['# v0 · 전체 통합 자료 학습 결과','',
        f"작성: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='minutes')} · 학습 서버 · 물리 GPU0",'',
        f"설정: `{config_path}`",f"입력: `{config['master_h5ad']}`",'',
        f"최종 통합본 **{prepared['cells']:,}세포·{prepared['genes']:,}유전자**의 고정 readout과 전체 세포 embedding을 생성했다. "
        f"진단 학습은 donor·단일 진단·표본 수 기준을 만족하는 **{len(labels)}개 진단군**을 사용했다. "
        '나머지 세포도 embedding에는 보존했다.','',
        '고정 BioBERT → 진단을 사용하지 않은 유전자 GNN 사전학습 → 첫 인코더 고정 → 발현 가중 readout → train 전용 표준화 → 두 번째 인코더·projection·진단 분류기를 사용했다. '
        '두 번째 단계의 loss는 CE + 0.1×donor SupCon이다.','',
        'Donor 분할은 세 seed에서 동일하다. 검증 CE로 checkpoint를 선택하고 test donor를 평가했다. '
        f"사전 지정 primary seed는 **{config['primary_seed']}**이며 test 점수로 seed를 선택하지 않았다.",'',
        '| Seed | 학습 update | 선택 update | Test donor | Balanced accuracy | Macro F1 | Macro OVR AUROC |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        auc = 'NA' if row['macro_OVR_AUROC'] is None else f"{row['macro_OVR_AUROC']:.3f}"
        lines.append(f"| {row['seed']} | {row['updates']} | {row['selected_update']} | {row['test_donors']} | {row['balanced_accuracy']:.3f} | {row['macro_f1']:.3f} | {auc} |")
    lines += ['', 'AUROC는 각 진단을 나머지 진단 전체와 구분하는 one-vs-rest AUROC의 평균이다. '
        '분류 정확도·macro F1·진단별 donor 수와 함께 해석한다.','',
        '![Primary seed의 test donor confusion matrix](figures/test_confusion.png)','',
        '행은 원래 진단, 열은 예측 진단이다. 값은 세포 수가 아니라 donor 그룹 수다.','',
        '![Seed별 검증 CE와 선택 checkpoint](figures/validation_selection.png)','',
        '점선은 최저 검증 CE로 선택한 update다. 조기 종료와 선택 update를 결과에 함께 기록했다.','',
        '자료 출처만으로 진단을 예측하는 source-only baseline을 seed별 `evaluation.json`과 `seed_metrics.tsv`에 기록했다. '
        '출처와 진단이 강하게 연관되면 높은 분류 점수에도 이 영향이 포함될 수 있다. '
        '이번 donor 분할만으로 새로운 연구 출처에 대한 일반화를 입증하지는 않는다.','',
        '명시적인 donor 대응은 같은 분할에 두었다. 별도 출처 사이의 실제 개인 일치 여부가 확인되지 않은 경우에는 그 한계를 유지했다. '
        '작은 진단군의 test donor 수와 대조학습 쌍 지원 여부도 함께 확인한다.','',
        f"전체 진단별 지원·제외 기준: `{results.parent/'prepared_20261126/class_support.json'}`",'',
        f"전체 결과: `{results}`",f"유전자 prior: `{Path(config['model_root'])/'assets/full_master_prior_20261126'}`",'',
        '이 문서는 전체 통합 실행의 결과만 사용한다. 초기 제한 자료의 결과는 `archive/initial_prototype_20261126/`에 별도 보존한다.','']
    (output/'report.md').write_text('\n'.join(lines))
    manifest = {'model_name':'v0','complete':True,'report':str(output/'report.md'),
        'primary_seed':config['primary_seed'],'input_cells':prepared['cells'],'genes':prepared['genes'],
        'figures':[str(figures/'test_confusion.png'),str(figures/'validation_selection.png')]}
    (output/'report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    # Reproducing the base report must preserve user-requested detailed and
    # additional results in the same canonical report.
    canonical=Path(config['model_root'])/'reports/full_master_20261126'
    if output==canonical.resolve() and all((output/'extended'/name).is_file()
            for name in ['metrics_manifest.json','embedding_manifest.json']):
        subprocess.run([sys.executable,str(Path(config['model_root'])/'scripts/extend_full_master_report.py'),
                        '--root',str(Path(config['model_root']))],check=True)
        manifest=json.loads((output/'report_manifest.json').read_text())
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(write_report(args.config,args.results,args.output),ensure_ascii=False))


if __name__ == '__main__':
    main()
