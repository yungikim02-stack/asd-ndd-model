#!/usr/bin/env python
"""Validate ten completed primary-protocol analyses and produce a comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.provenance import recorded_source_status

import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
MODELS = ['genept', 'scelmo', 'langcell', 'pca', 'biolord']


def markdown(frame):
    rows = ['| '+' | '.join(frame.columns)+' |', '| '+' | '.join(['---']*len(frame.columns))+' |']
    for row in frame.itertuples(index=False,name=None):
        rows.append('| '+' | '.join(f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(rows)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    args=parser.parse_args();run=args.input.resolve()
    manifest=json.loads((run/'batch_manifest.json').read_text())
    if len(manifest['jobs'])!=10 or not all(j['status']=='completed' for j in manifest['jobs']):
        raise RuntimeError('All ten analyses must complete before summary/validation.')
    checks={};rows=[];anchors=[];seeds=[];reference={};pca_fits=0;source_evidence={}
    for job in manifest['jobs']:
        dataset,model=job['dataset'],job['model'];root=run/dataset/model;key=f'{dataset}_{model}'
        result=json.loads((root/'metrics/evaluation.json').read_text());app=result['protocol']
        metrics=pd.read_csv(root/'tables/within_split_metrics.tsv',sep='\t')
        pred=pd.read_csv(root/'tables/group_predictions.tsv',sep='\t',dtype={'group_id':str})
        per_seed=pd.read_csv(root/'tables/seed_metrics.tsv',sep='\t')
        splits=json.loads((root/'protocol/splits.json').read_text())
        checks[key+'_completed']=result['status']=='completed_primary_protocol_evaluation'
        checks[key+'_primary_only_scope']=result['full_protocol_implemented'] is False
        checks[key+'_split_anchor_count']=len(metrics)==len(splits)*3
        checks[key+'_metric_range']=metrics[['auroc','balanced_accuracy']].apply(lambda x:x.between(0,1).all()).all()
        checks[key+'_finite_predictions']=np.isfinite(pred.probability).all() and pred.probability.between(0,1).all()
        expected=metrics.loc[metrics.seed.eq(result['primary_seed'])].groupby('anchor').auroc.mean().mean()
        checks[key+'_primary_aggregation']=np.isclose(expected,result['primary_macro_within_split_auroc'])
        audit=pred[['split','anchor','group_id','y_true']].sort_values(['split','anchor','group_id']).reset_index(drop=True)
        if dataset not in reference:reference[dataset]=(app,audit)
        base,baseline=reference[dataset]
        checks[key+'_same_cells_genes_splits']=(app['selected_cell_id_sha256']==base['selected_cell_id_sha256'] and app['common_gene_file_sha256']==base['common_gene_file_sha256'] and audit.equals(baseline))
        checks[key+'_group_exclusion']=all(not set(s['train'])&set(s['test']) for s in splits)
        for s in splits:
            split_predictions=pred.loc[pred.split.eq(s['id'])]
            assert set(split_predictions.group_id)==set(s['test'])
        checks[key+'_test_predictions_match_splits']=True
        execution=json.loads((root/'execution_metadata.json').read_text())
        source_evidence[key]={p:recorded_source_status(p,v) for p,v in execution['code_sha256'].items()}
        checks[key+'_code_snapshot']=all(v!='missing_or_changed' for v in source_evidence[key].values())
        if model=='pca':
            fits=list((root/'artifacts').glob('*/fit.json'));pca_fits+=len(fits)
            checks[key+'_train_only_PCA']=len(fits)==len(splits)
            for f in fits:
                fit=json.loads(f.read_text());assert not set(fit['train_groups'])&set(fit['test_groups'])
                assert fit['components']==50
        else:
            embedding=root/'embeddings'/f'{model}.h5ad'
            data=ad.read_h5ad(embedding)
            checks[key+'_finite_embedding']=np.isfinite(data.X).all() and len(data)==app['selected_cells']
            source=json.loads(embedding.with_suffix('.run.json').read_text())
            if model in ['genept','scelmo']:
                genes=pd.read_csv(embedding.with_suffix('.genes.tsv'),sep='\t')
                frozen=pd.read_csv(root/'protocol/common_gene_symbols.tsv',sep='\t')
                checks[key+'_PP1_common_genes']=genes.gene_key.tolist()==frozen.gene_symbol.tolist() and source['pooling']=='wa' and app['condition']=='PP1'
                checks[key+'_original_library']=source['library_size_denominator']=='all_original_feature_counts_before_common_gene_subsetting'
            if model=='langcell':checks[key+'_verified_reuse']=source['execution_mode']=='verified_frozen_cell_subset' and source['encoder_reexecuted'] is False and bool(source['prepared_input_sha256'])
            if model=='biolord':checks[key+'_transductive_flag']=source['fit_scope']=='provided_cells_transductive' and source['known_attributes']==[] and source['epochs']==50
        image=root/'figures/primary_anchor_auroc.png';Image.open(image).verify()
        checks[key+'_figure_and_report']=image.is_file() and (root/'report.md').is_file()
        rows.append(dict(dataset=dataset,model=model,cells=app['selected_cells'],groups=sum(app['groups_by_condition'].values()),
                         primary_auroc=result['primary_macro_within_split_auroc'],primary_balanced_accuracy=result['primary_macro_balanced_accuracy'],
                         seed_mean_auroc=per_seed.auroc.mean(),seed_min_auroc=per_seed.auroc.min(),seed_max_auroc=per_seed.auroc.max(),
                         splits=len(splits),fit_scope=result['representation_fit_scope'],runtime_seconds=result['runtime_seconds']))
        anchors.append(pd.read_csv(root/'tables/anchor_metrics.tsv',sep='\t').assign(dataset=dataset,model=model))
        seeds.append(per_seed.assign(dataset=dataset,model=model))
    summary=run/'summary';(summary/'tables').mkdir(parents=True,exist_ok=True);(summary/'figures').mkdir(exist_ok=True)
    table=pd.DataFrame(rows).sort_values(['dataset','model']);all_anchors=pd.concat(anchors,ignore_index=True);all_seeds=pd.concat(seeds,ignore_index=True)
    table.to_csv(summary/'tables/model_comparison.tsv',sep='\t',index=False)
    all_anchors.to_csv(summary/'tables/anchor_metrics.tsv',sep='\t',index=False)
    all_seeds.to_csv(summary/'tables/seed_metrics.tsv',sep='\t',index=False)
    fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for i,dataset in enumerate(['velmeshev','dup15q']):
        part=table[table.dataset.eq(dataset)].set_index('model').reindex(MODELS)
        for ax,column,title in zip(axes[i],['primary_auroc','primary_balanced_accuracy'],['Within-split macro AUROC','Balanced accuracy']):
            ax.bar(part.index,part[column],color=['#277da1']*4+['#999999']);ax.set_ylim(0,1)
            ax.axhline(.5,color='black',ls='--',lw=.8);ax.set_title(f'{dataset}: {title}');ax.tick_params(axis='x',rotation=30)
    fig.suptitle('PP1 common projection; LangCell native vocabulary; biolord conditional/transductive')
    fig.savefig(summary/'figures/model_comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for model in MODELS:
        part=all_seeds[all_seeds.dataset.eq('velmeshev')&all_seeds.model.eq(model)].sort_values('seed')
        ax.plot(np.arange(len(part)),part.auroc,label=model,lw=1)
        ax.scatter(np.arange(len(part)),part.auroc,s=2)
    ax.axhline(.5,color='black',ls='--',lw=.8);ax.set(ylim=(0,1),xlabel='Prespecified split seed index',ylabel='Macro within-split AUROC',title='Velmeshev: split sensitivity; seeds are dependent')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(summary/'figures/seed_sensitivity.png',dpi=170);plt.close(fig)
    comparison=table[['dataset','model','primary_auroc','primary_balanced_accuracy','seed_min_auroc','seed_max_auroc']]
    comparison=comparison.copy()
    comparison['model']=[f'[{m}](../../{d}/{m}/report.md)' for d,m in zip(comparison.dataset,comparison.model)]
    primary_anchor=all_anchors[all_anchors.seed.eq(20261105)].pivot(index=['dataset','model'],columns='anchor',values='auroc').reindex(columns=['upper','layer4','deep']).reset_index()
    primary_anchor.to_csv(summary/'tables/primary_anchor_comparison.tsv',sep='\t',index=False)
    lines=['# 공통 전처리 파일럿 재실행 결과','',
           '두 singlet 데이터셋×5모델의 공통 cohort 주평가를 완료했다. GenePT/scELMo는 PP1, PCA는 훈련 fold별 HVG·PCA, biolord는 새 cohort 학습, LangCell은 count/checkpoint 해시가 일치하는 고정 embedding의 해당 세포를 재사용했다.',
           '이 실행의 범위는 공통 전처리와 split 안의 AUROC/BA다. 질환 축·입력 perturbation·Milo·CI/순열 검정은 이번 실행에 포함하지 않았다.','',
           '## 입력과 평가 조건','',
           '- Velmeshev: PFC 세 anchor 12,608세포, ASD 12/control 9 donor; 고정 10 seed×3 fold. 주 수치는 사전 지정 seed 20261105다.',
           '- Perez (`dup15q`): 150 DIV 세 anchor 10,148세포, Dup15q 3/control 3 iPSC line; control+disease 한 line씩 제외하는 9개 pair.',
           '- 공통 annotation 교집합 22,838 symbol. 중복 symbol count 합산 후 원래 전체 feature library size로 CP10K·log1p. PP1은 wa pooling이며 세포별 L2를 추가하지 않았다.',
           '- LangCell은 같은 cohort에서 공식 tokenizer·native vocabulary를 유지하는 참조이며 common gene로 입력을 강제 제한하지 않았다.',
           '- donor/line×유형 평균을 분류한다. 각 split의 scaler·logistic regression은 훈련 그룹에서만 fit한다.','',
           '## 결과','',markdown(comparison),
           '![모델별 주평가](figures/model_comparison.png)','',
           '## 세포 유형별 주 AUROC','',
           'Upper/layer4/deep은 각각 뇌 L2/3·L4·L5/6, 오가노이드 L2-3·L4·L5-6이다. 계통 대응 후보이며 성숙도 일치를 가정하지 않는다. 아래는 주 seed의 split 평균이다.','',markdown(primary_anchor),
           '## 결과 해석','']
    for dataset,title in [('velmeshev','Velmeshev'),('dup15q','Perez')]:
        part=table[table.dataset.eq(dataset)&table.model.ne('biolord')]
        best=part.loc[part.primary_auroc.idxmax()]
        lines += [f"- {title}: 독립 표현 추출/훈련 fold PCA 조건의 주 AUROC 관찰값은 {best.model}가 {best.primary_auroc:.3f}로 가장 높았다. 모델 간 차이의 검정이나 유의한 우위 판정은 하지 않았다."]
    brain=table[table.dataset.eq('velmeshev')]
    brain_inductive=brain[brain.model.ne('biolord')]
    primary_best=brain_inductive.loc[brain_inductive.primary_auroc.idxmax()]
    seed_best=brain_inductive.loc[brain_inductive.seed_mean_auroc.idxmax()]
    lines += [f"- Velmeshev의 주 seed 최고 관찰값은 {primary_best.model} {primary_best.primary_auroc:.3f}이지만, 이 모델의 10개 seed 평균은 {primary_best.seed_mean_auroc:.3f}이다. 10개 seed 평균이 가장 높은 모델은 {seed_best.model} {seed_best.seed_mean_auroc:.3f}로, 주 seed의 순위가 분할 전반에서 유지된다고 판단하기 어렵다."]
    for row in brain.itertuples():
        lines += [f'- Velmeshev {row.model}: 분할 seed에 따른 macro AUROC 범위 {row.seed_min_auroc:.3f}–{row.seed_max_auroc:.3f}.']
    for dataset,model in [('velmeshev','langcell'),('dup15q','langcell'),('dup15q','pca')]:
        anchor=primary_anchor[primary_anchor.dataset.eq(dataset)&primary_anchor.model.eq(model)].iloc[0]
        lines += [f'- {dataset} {model}의 upper/layer4/deep AUC는 {anchor.upper:.3f}/{anchor.layer4:.3f}/{anchor.deep:.3f}다. 유형별 차이가 크므로 macro 값만으로 모든 세포 유형의 신호를 대표하지 않는다.']
    lines += ['', '![Velmeshev 분할 민감도](figures/seed_sensitivity.png)','',
              '- 위 min/max는 사전 지정 seed의 관찰 범위이며 신뢰구간이 아니다. 같은 donor를 재사용하므로 10개 독립 반복으로 세지 않는다.',
              '- Perez의 독립 단위는 6개 line이다. 9개 pair의 반복 사용으로 독립 표본 수가 늘어나지 않으며, 높은 순위 AUC만으로 새 개인 일반화나 확증적 성능을 주장하지 않는다.',
              '- Biolord는 평가 line/donor의 세포까지 포함해 표현을 학습했다. 후단 분류를 나눴어도 완전한 미관측 donor encoder 실험은 아니며 다른 네 모델과 같은 일반화 순위로 선정하지 않는다.',
              '- 모델별 gene support·표현 차원·사전학습·학습 방식은 다르다. 같은 PP1의 GenePT/scELMo 비교도 text 의미의 효과를 분리한 ablation은 아니다.',
              '- LangCell의 사전학습 corpus와 현재 donor의 중복은 검증하지 않았다. 고정 모델을 사용했다는 사실만으로 사전학습 중복이 없다고 판단하지 않는다.',
              '- 비교표의 LangCell 소요 시간은 고정 표현의 검증·추출과 후단 평가 비용이다. Encoder를 새로 실행한 비용이 아니며, 다른 모델의 전체 실행 시간과 직접 비교하지 않는다. 원래 추출 비용은 개별 embedding run JSON에 보존했다.',
              '- 기존 native 분석 및 disease_signal_v1은 cohort와 지표가 다르다. 이번 AUC를 이전 질환 축 AUC와 직접 빼서 공통 전처리의 개선 효과로 해석하지 않는다.',
              '- 이번 데이터는 앞선 분석에서도 관찰한 개발 자료다. 사전 고정 분할을 지켰더라도 새 독립 cohort의 외부 검증으로 간주하지 않는다.',
              '- 이번 실행은 PP1만 사용했다. PP0/PP2 대비 효과, text/graph 의미 대조, QC·공변량 강건성은 후속 평가가 필요하다.','',
              '## 결론과 다음 단계','',
              '공통 유전자·cohort·명시적 그룹 분할을 실제 모델 실행에 적용하고 주 지표를 산출했다. 현재 모델 차이는 개발 우선순위를 정할 관찰 결과이며, 최종 모델 선택이나 prior의 생물학적 기여를 입증한 결과로 사용하지 않는다.',
              '다음 비교는 같은 cohort·prior·분할에서 PP0/PP1/PP2를 대조하고 QC·공변량 영향을 함께 확인하는 것이다. 이후 질환 축·입력 민감도와 독립 자료의 재현성을 별도 검증한다.','',
              '## 산출물','',
              '- `tables/model_comparison.tsv`, `tables/anchor_metrics.tsv`, `tables/seed_metrics.tsv`: 모델·anchor·분할 요약.',
              '- `../{velmeshev,dup15q}/{model}/`: 각 분석의 report·figures·tables·metrics·logs·protocol 사본.',
              '- `../validation.json`: cohort·유전자·분할·집계·표현·PCA 훈련 범위 검증.']
    (summary/'report.md').write_text('\n'.join(lines)+'\n')
    for figure in (summary/'figures').glob('*.png'):Image.open(figure).verify()
    checks['summary_figures_valid']=True
    checks={k:bool(v) for k,v in checks.items()}
    validation={'status':'passed' if all(checks.values()) else 'failed','passed':sum(checks.values()),'total':len(checks),
                'checks':checks,'analyses':len(table),'pca_training_fits':pca_fits,'scientific_significance_tested':False,
                'source_verification':source_evidence}
    (run/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    if not all(checks.values()):raise RuntimeError([k for k,v in checks.items() if not v])
    print(json.dumps({k:v for k,v in validation.items() if k!='checks'}))


if __name__=='__main__':main()
