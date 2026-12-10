"""Summaries keep representation geometry, axis CV and input sensitivity distinct."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import platform
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from asd_ndd.model_io import CountReader
from .common import ROOT,folder,save_table,write_json,bh_adjust


def markdown(frame,columns):
    header='| '+' | '.join(columns)+' |\n| '+' | '.join(['---']*len(columns))+' |\n'
    rows=[]
    for row in frame[columns].itertuples(index=False,name=None):
        rows.append('| '+' | '.join('NA' if pd.isna(x) else f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |')
    return header+'\n'.join(rows)+'\n'


def input_mass_audit(cfg,run,dataset,model,cache):
    """Actual edited RNA amount can differ despite training-expression matching."""
    dest=run/dataset/model
    inputs=pd.read_csv(dest/'tables/perturbation_inputs.tsv',sep='\t',dtype={'donor_id':str})
    reader=CountReader(ROOT/cfg['datasets'][dataset]['input'])
    try:
        symbols=reader.var.gene_symbol.astype(str).to_numpy()
        for cell in inputs.cell_id.unique():
            key=(dataset,cell)
            if key in cache:continue
            row=reader.obs.index.get_loc(cell);counts=reader.block([row])
            mass={}
            for i,v in zip(counts.indices,counts.data):mass[symbols[i]]=mass.get(symbols[i],0)+float(v)
            cache[key]=(mass,float(counts.sum()))
        values=[]
        for r in inputs.itertuples():
            masses,total=cache[dataset,r.cell_id]
            target=sum(masses.get(g,0) for g in r.genes.split(';'))
            values.append((target,total,target*(r.factor-1),target*(r.factor-1)/total))
        audit=inputs[['context','cell_type','donor_id','cell_id','fold','condition_name','kind','factor','normalization','axis_scaled_shift']].copy()
        audit[['raw_target_mass','original_library_size','signed_raw_mass_change','relative_raw_mass_change']]=values
        save_table(audit,dest/'tables/perturbation_input_mass_audit.tsv')
        correlations=[]
        for key,part in audit[audit.kind.eq('matched_bundle')].groupby(['cell_type','donor_id','fold','factor','normalization'],observed=True):
            rho=spearmanr(part.relative_raw_mass_change,part.axis_scaled_shift).statistic if part.relative_raw_mass_change.nunique()>1 and part.axis_scaled_shift.nunique()>1 else np.nan
            correlations.append(dict(zip(['cell_type','donor_id','fold','factor','normalization'],key),spearman_mass_vs_axis_shift=rho))
        save_table(pd.DataFrame(correlations),dest/'tables/perturbation_mass_sensitivity.tsv')
    finally:reader.close()


def model_figures(cfg,dest,n,a,p,dataset,model):
    setting=cfg['datasets'][dataset]
    for column,k,filename,title in [
        ('within_diagnosis_purity',cfg['neighborhood']['primary_k'],'01_diagnosis_purity.png','Cell-type purity within diagnosis'),
        ('same_diagnosis_fraction',cfg['neighborhood']['diagnosis_primary_k'],'02_diagnosis_proximity.png','Same-diagnosis fraction within cell type')]:
        values=n[n.k.eq(k)].groupby(['context','cell_type','condition'],observed=True)[column].mean().unstack('condition')
        fig,ax=plt.subplots(figsize=(max(9,len(values)*.3),4))
        values.plot.bar(ax=ax,width=.8)
        if column=='same_diagnosis_fraction':ax.axhline(.5,color='black',lw=.8,ls='--')
        ax.set_ylim(0,1);ax.set_title(f'{dataset} / {model}: {title}, k={k}')
        ax.set_xlabel('context / cell type');ax.tick_params(axis='x',labelsize=6)
        fig.tight_layout();fig.savefig(dest/'figures'/filename,dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(max(9,len(a)*.28),4))
    ax.bar(np.arange(len(a)),a.auroc)
    ax.axhline(.5,color='black',lw=.8,ls='--');ax.set_ylim(0,1)
    ax.set_xticks(np.arange(len(a)),a.context.astype(str)+' / '+a.cell_type,rotation=90,fontsize=6)
    suffix='conditional transductive latent' if model=='biolord' else 'held-out direction'
    ax.set_title(f'{dataset} / {model}: {suffix} AUROC')
    fig.tight_layout();fig.savefig(dest/'figures/03_disease_axis_auc.png',dpi=160);plt.close(fig)
    if p is not None and len(p):
        # Average repeated LPO folds first, then independent groups with equal weight.
        cols=['cell_type','donor_id','factor','normalization']
        g=p.groupby(cols,observed=True)[['bundle_percentile','donor_gene_ranking_auc','target_bundle_axis_shift']].mean().reset_index()
        g['direction_positive']=g.target_bundle_axis_shift.gt(0)
        g['direction_zero']=g.target_bundle_axis_shift.eq(0)
        strata=g.groupby(['cell_type','factor','normalization'],observed=True).agg(
            independent_control_groups=('donor_id','nunique'),
            mean_bundle_percentile=('bundle_percentile','mean'),
            mean_gene_ranking_auc=('donor_gene_ranking_auc','mean'),
            positive_group_fraction=('direction_positive','mean'),
            zero_group_fraction=('direction_zero','mean'),
            mean_axis_scaled_shift=('target_bundle_axis_shift','mean')).reset_index()
        save_table(strata,dest/'tables/perturbation_strata_summary.tsv')
        q=g[g.normalization.eq(cfg['perturbation']['primary_normalization'])]
        chart=q.groupby(['cell_type','factor'],observed=True)[['bundle_percentile','donor_gene_ranking_auc']].mean()
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,column in zip(axes,['bundle_percentile','donor_gene_ranking_auc']):
            chart[column].plot.bar(ax=ax);ax.set_ylim(0,1);ax.axhline(.5,color='black',ls='--',lw=.8)
            ax.set_title('Mean percentile among 100 matched sets' if column=='bundle_percentile' else 'Within-donor single-gene ranking AUROC')
            ax.set_xlabel('Cell type / expression factor');ax.tick_params(axis='x',labelsize=7)
        fig.suptitle(f'{dataset} / {model}: small input sensitivity; no biological-response ground truth',fontsize=10)
        fig.tight_layout();fig.savefig(dest/'figures/05_perturbation_matched_controls.png',dpi=160);plt.close(fig)
        save_table(g,dest/'tables/perturbation_group_summary.tsv')


def summarize(cfg,run):
    run=Path(run);summary=run/'summary'
    missing=[f'{dataset}/{model}/metrics/{stage}.json'
             for dataset in cfg['datasets'] for model in cfg['models']
             for stage in ['neighborhood','axes','perturbation']
             if not (run/dataset/model/f'metrics/{stage}.json').exists()]
    if missing:raise RuntimeError('Stages are incomplete; inspect 68_status_disease_signal.py: '+', '.join(missing))
    (summary/'figures').mkdir(parents=True,exist_ok=True);(summary/'tables').mkdir(exist_ok=True)
    all_n=[];all_a=[]
    for dataset in cfg['datasets']:
        for model in cfg['models']:
            dest=folder(run,dataset,model)
            n=pd.read_csv(dest/'tables/neighborhood_tests.tsv',sep='\t',dtype={'context':str}).assign(dataset=dataset,model=model)
            a=pd.read_csv(dest/'tables/axis_tests.tsv',sep='\t',dtype={'context':str}).assign(dataset=dataset,model=model)
            all_n.append(n);all_a.append(a)
    all_n=pd.concat(all_n,ignore_index=True);all_a=pd.concat(all_a,ignore_index=True)
    all_n['q_bh']=np.nan;all_a['q_bh']=np.nan
    for dataset in cfg['datasets']:
        for metric,k in [('purity_disease_minus_control',cfg['neighborhood']['primary_k']),('same_diagnosis_excess_over_half',cfg['neighborhood']['diagnosis_primary_k'])]:
            mask=all_n.dataset.eq(dataset)&all_n.metric.eq(metric)&all_n.k.eq(k)&all_n.p.notna()
            all_n.loc[mask,'q_bh']=bh_adjust(all_n.loc[mask,'p'])
        mask=all_a.dataset.eq(dataset)&all_a.p.notna()
        all_a.loc[mask,'q_bh']=bh_adjust(all_a.loc[mask,'p'])
    save_table(all_n,summary/'tables/neighborhood_tests_all_models.tsv')
    save_table(all_a,summary/'tables/axis_tests_all_models.tsv')
    rows=[];availability=[];mass_cache={};all_perturbation=[]
    for dataset,setting in cfg['datasets'].items():
        for model in cfg['models']:
            dest=folder(run,dataset,model)
            n=pd.read_csv(dest/'tables/neighborhood_groups.tsv',sep='\t',dtype={'context':str,'donor_id':str})
            a=all_a[all_a.dataset.eq(dataset)&all_a.model.eq(model)]
            nt=all_n[all_n.dataset.eq(dataset)&all_n.model.eq(model)]
            save_table(nt.drop(columns=['dataset','model']),dest/'tables/neighborhood_tests_with_fdr.tsv')
            save_table(a.drop(columns=['dataset','model']),dest/'tables/axis_tests_with_fdr.tsv')
            pfile=dest/'tables/perturbation_matched_comparison.tsv'
            p=pd.read_csv(pfile,sep='\t',dtype={'donor_id':str}) if pfile.exists() else None
            perturb=json.loads((dest/'metrics/perturbation.json').read_text()) if (dest/'metrics/perturbation.json').exists() else {'status':'not_run'}
            if perturb['status']=='completed':input_mass_audit(cfg,run,dataset,model,mass_cache)
            native=n[n.k.eq(cfg['neighborhood']['primary_k'])]
            purity=native.groupby(['context','cell_type','condition'],observed=True).within_diagnosis_purity.mean().reset_index()
            control=purity.loc[purity.condition.eq('control'),'within_diagnosis_purity'].mean()
            disease=purity.loc[~purity.condition.eq('control'),'within_diagnosis_purity'].mean()
            proximity=n[n.k.eq(cfg['neighborhood']['diagnosis_primary_k'])].groupby(['context','cell_type'],observed=True).same_diagnosis_fraction.mean().mean()
            primary=a[a.context.eq(setting['primary_context'])&a.cell_type.isin(setting['primary_types'])]
            row=dict(dataset=dataset,model=model,purity_control=control,purity_disease=disease,
                     same_diagnosis_fraction=proximity,axis_macro_auroc=a.auroc.mean(),
                     axis_primary_anchor_auroc=primary.auroc.mean() if len(primary)==len(setting['primary_types']) else np.nan,
                     axis_strata=len(a),axis_primary_anchors=len(primary),axis_q05=int(a.q_bh.lt(.05).sum()),
                     proximity_q05=int(nt.loc[nt.metric.eq('same_diagnosis_excess_over_half')&nt.k.eq(cfg['neighborhood']['diagnosis_primary_k']),'q_bh'].lt(.05).sum()),
                     perturbation_status=perturb['status'],biolord_inductive=model!='biolord')
            rows.append(row)
            model_figures(cfg,dest,n,a,p,dataset,model)
            strata=None
            if perturb['status']=='completed':
                strata=pd.read_csv(dest/'tables/perturbation_strata_summary.tsv',sep='\t')
                all_perturbation.append(strata.assign(dataset=dataset,model=model))
            lines=['# 질환 신호 평가와 소규모 입력 민감도',
                   '',f'- 데이터셋: {dataset}; 모델: {model}.',
                   '- 독립 단위: donor; Perez는 iPSC line이며 독립 개인 수로 확인된 것은 아니다.',
                   f"- 이웃 평가: 그룹×유형×context당 reference {cfg['neighborhood']['reference_cells_per_group_type_context']}개, query {cfg['neighborhood']['query_cells_per_group_type_context']}개.",
                   f"- 진단군별 cell type 순도 k={cfg['neighborhood']['primary_k']}; 같은 유형 내 진단 근접도 k={cfg['neighborhood']['diagnosis_primary_k']}.",
                   '- Query의 donor를 제외한 뒤 유형별로 두 진단의 reference donor 수와 세포 수를 맞췄다.',
                   '- 기존 native 표현에서 이웃을 평가했다. Native PCA/biolord는 전체 데이터에서 학습한 표현이다.',
                   '- 질환 축은 훈련 두 군의 중간점을 기준으로 투영하고 훈련 축 길이로 정규화했다.',
                   '- PCA 축은 각 제외 그룹마다 새로 학습한 HVG/PCA를 사용했다. 훈련 패널은 그룹×유형×context당 최대 12세포다.',
                   '- Biolord 축은 기존 전체 학습 unknown latent에 조건부인 참고 결과이며 미관측 donor 전체 파이프라인 검증이 아니다.',
                   '- 고정 사전학습 모델은 이번 자료로 추가 학습하지 않았지만, 사전학습 corpus와의 donor 중복은 검증하지 않았다.',
                   '', '## 결과', '',markdown(pd.DataFrame([row]),['purity_control','purity_disease','same_diagnosis_fraction','axis_macro_auroc','axis_primary_anchor_auroc','axis_q05']),
                   '## 순열과 해석',
                   '', '- 같은 donor/line의 진단은 모든 유형과 context에서 함께 이동한다. 라벨 의존적인 축 계산은 매 순열에서 다시 수행한다.',
                   '- Perez는 균형 라벨 배치 20개를 전수 열거했다. 9개 pair는 독립 반복 9개가 아니다.',
                   '- P값은 진단 교환 가능성을 가정하는 탐색적 검정이다. 부위/DIV를 나눠도 batch·연령·출처 등의 교란이 모두 제거되지는 않는다.',
                   '- BH 보정은 데이터셋별로 모든 모델·유형·context에 적용하며 순도 차이, 진단 근접도, 축 AUC는 별도 family다.',
                   '- 후보 reference 수가 부족하거나 일부 라벨 배치에서 계산이 불가능하면 NA와 사유를 남기고 p값을 억제했다.',
                   '- 이번 단계는 그룹 라벨 순열과 그룹별 점수를 제공하며 bootstrap 신뢰구간은 계산하지 않았다.',
                   '', '## Perturbation', '',f"- 실행 상태: {perturb['status']}."]
            if perturb['status']=='completed':
                lines+=['- 원본 count는 수정하지 않았다. 원래 세포의 library size를 고정한 변환을 주 분석, 변경 후 library size 재계산을 민감도로 사용했다.',
                        '- Control 그룹과 사전 지정한 세 anchor에서 그룹당 세포 1개를 사용한 소규모 실험이다.',
                        '- 질환 후보 4개, 개별 후보, matched 묶음 100개와 개별 대조를 비교했다. 평균 발현·검출률 매칭은 평가 control을 제외한 훈련 control 패널에서 수행했다. 같은 control을 평가하는 Perez의 세 LPO pair는 대조 유전자를 공유한다.',
                        '- GenePT/scELMo/LangCell의 공통 지원 유전자를 대조 후보로 삼았다. PCA HVG 지원 여부는 별도 열로 기록했다.',
                        '- 훈련 평균 발현·검출률을 맞춰도 query 세포에서 실제 바뀐 RNA 양은 다를 수 있다. input_mass_audit와 mass_sensitivity 표에 변경량과 축 점수의 연관을 기록했다.',
                        '- 유전자 묶음 경험적 p값은 matched 유전자 대조의 값이며 donor 진단 순열 p값으로 해석하지 않는다. Perturbation 효과 자체의 확증적 donor-label 검정은 수행하지 않았다.',
                        '- 개별 유전자 순위 AUC는 같은 held-out donor의 표적 유전자와 matched 개별 대조를 구분하는 보조 지표다.',
                        '- 발현 변화에 따른 embedding 민감도이며 후속 유전자 반응·치료 효과의 정답은 없다.',
                        '- 원래 발현 0, PCA HVG 밖 유전자, LangCell 순위가 그대로인 경우를 구분해서 확인한다.']
                if model=='langcell':lines+=['- 같은 float32 가중치와 2,048 token 한도를 유지하고 별도 CPU 환경의 optimized attention을 사용했다. 기존 frozen 표현과의 수치 검증은 실행 루트 logs/langcell_backend_validation.json에 있다.']
                if dataset=='perez':lines+=['- UBE3A·GABRB3·GABRA5·GABRG3는 canonical 영역 후보다. 실제 line별 CNV 경계·RNA 배수는 검증하지 않아 ×1.5/2를 실제 dosage로 주장하지 않는다. CYFIP1은 주 표적에서 제외했다.']
                else:lines+=['- CHD8·SHANK3·SYNGAP1·ARID1B는 SFARI 1S와 기능 감소 근거를 확인한 소수 후보다. 모든 ASD나 모든 세포 유형의 녹다운 정답을 뜻하지 않는다.']
                primary_strata=strata[strata.normalization.eq(cfg['perturbation']['primary_normalization'])]
                lines+=['','### 입력 민감도 수치 요약','',
                        '원래 library size를 고정한 주 분석이다. 아래 비율의 분모는 각 cell type의 평가 control donor/line 수다. 같은 그룹이 여러 유형에 반복되므로 행들을 독립 표본으로 합치지 않는다.',
                        '',markdown(primary_strata,['cell_type','factor','independent_control_groups','mean_bundle_percentile','mean_gene_ranking_auc','positive_group_fraction','zero_group_fraction']),
                        '- bundle percentile은 표적 묶음의 disease 방향 이동이 100개 대조 묶음 중 차지하는 상대 위치다. 0.5가 대조 중앙 수준이다.',
                        '- positive fraction은 disease 방향으로 이동한 그룹의 비율, zero fraction은 이동하지 않은 그룹의 비율이다. 이 값은 통계적 유의성이나 실제 질환 반응을 뜻하지 않는다.']
            else:lines+=[f"- 사유: {perturb.get('reason','Not run')}."]
            if model in ['genept','scelmo']:
                status=json.loads((dest/'text_ablation/disease_terms_removed/status.json').read_text())
                lines+=['','## 질환 언급 의존성 대조','',f"- 상태: {status['status']}. {status['reason']}",'- 원문·삭제문을 서로 다른 embedding 모델로 대체 비교하지 않았다.']
                availability.append(dict(dataset=dataset,model=model,stage='text_control',status=status['status'],reason=status['reason']))
            (dest/'report.md').write_text('\n'.join(lines)+'\n')
            write_json(dest/'metrics/summary.json',row)
            availability.append(dict(dataset=dataset,model=model,stage='perturbation',status=perturb['status'],reason=perturb.get('reason','')))
    table=pd.DataFrame(rows);save_table(table,summary/'tables/model_comparison.tsv')
    perturbation_strata=pd.concat(all_perturbation,ignore_index=True)
    save_table(perturbation_strata,summary/'tables/perturbation_strata_all_models.tsv')
    primary_perturbation=perturbation_strata[perturbation_strata.normalization.eq(cfg['perturbation']['primary_normalization'])]
    perturbation_comparison=primary_perturbation.groupby(['dataset','model','factor'],sort=False,observed=True).agg(
        cell_types=('cell_type','nunique'),
        min_control_groups_per_type=('independent_control_groups','min'),
        max_control_groups_per_type=('independent_control_groups','max'),
        mean_bundle_percentile=('mean_bundle_percentile','mean'),
        mean_gene_ranking_auc=('mean_gene_ranking_auc','mean'),
        mean_positive_group_fraction=('positive_group_fraction','mean'),
        mean_zero_group_fraction=('zero_group_fraction','mean')).reset_index()
    save_table(perturbation_comparison,summary/'tables/perturbation_comparison.tsv')
    save_table(pd.DataFrame(availability),summary/'tables/stage_availability.tsv')
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for i,dataset in enumerate(cfg['datasets']):
        t=table[table.dataset.eq(dataset)].set_index('model').reindex(cfg['models'])
        for ax,col,title in zip(axes[i],['purity_control','same_diagnosis_fraction','axis_primary_anchor_auroc'],['control cell-type purity','same-diagnosis fraction','primary-anchor axis AUROC']):
            ax.bar(t.index,t[col]);ax.set_ylim(0,1);ax.tick_params(axis='x',rotation=45);ax.set_title(f'{dataset}: {title}',fontsize=9)
            if col!='purity_control':ax.axhline(.5,color='black',ls='--',lw=.8)
    fig.suptitle('Balanced-panel geometry and centroid-axis CV are different evaluations; biolord axis is transductive',fontsize=10)
    fig.savefig(summary/'figures/model_comparison.png',dpi=180);plt.close(fig)
    lines=['# 질환 신호 평가·입력 민감도 실행 결과','',
           '두 singlet 데이터셋에서 5개 모델의 진단군별 순도·진단 근접도·질환 축을 평가했다.',
           '입력 민감도는 재입력 가능한 네 모델에서 수행하며 biolord는 현재 unknown latent 구조상 제외한다.',
           '텍스트 대조는 설명문 준비와 재현 가능성 점검까지 수행했고 벡터 재생성이 불가능해 성능 실험은 미완료다.','',
           markdown(table,['dataset','model','purity_control','purity_disease','same_diagnosis_fraction','axis_primary_anchor_auroc','axis_q05']),
           f"질환 축 {len(all_a)}개 검정에서 BH 보정 q<0.05를 충족한 결과는 {int(all_a.q_bh.lt(.05).sum())}개다. 높은 주 anchor 평균 AUC만으로 재현 가능한 질환 축이 검증됐다고 결론 내릴 수 없다.",
           '## 읽는 방법','',
           '- 순도는 같은 진단 안에서 cell type이 이웃에 남는 정도다. 질환 구분 성능과 다른 질문이다.',
           '- 진단 근접도는 같은 cell type에서 자기 donor를 제외하고 균형 reference를 만든 뒤 계산한다. 기준선은 0.5다.',
           '- 축 AUC는 새 donor에서 훈련 두 군의 평균 차이 방향이 유지되는지 평가한다. 이전 logistic regression AUC와 다른 지표다.',
           '- Axis 주 anchor는 뇌 PFC의 L2/3·L4·L5/6, 오가노이드 150 DIV의 L2-3·L4·L5-6이다. 성숙도가 같다는 가정은 하지 않는다.',
           '- 기존 native PCA 이웃 평가와 fold-local PCA 축 평가의 학습 범위를 구분한다. Biolord의 축은 transductive 참고값이다.',
           '- 사전학습 모델의 학습 corpus와 현재 cohort의 중복은 검증하지 않았다.',
           '- 라벨 순열은 교란요인 보정을 대신하지 않는다. 적은 line과 이미 관찰된 개발 데이터로 확증적 일반화를 주장하지 않는다.',
           '- Perturbation은 입력 민감도이며 실제 반응 예측 검증은 아니다. 질환 축이 약하면 방향 점수도 불안정할 수 있다.',
           '', '## 입력 민감도 비교','',
           '원래 library size를 고정한 주 분석이다. 제외 fold들을 donor/line 안에서 먼저 평균하고, 세 anchor cell type에 같은 가중치를 주었다. 같은 donor/line이 여러 유형에 반복되므로 유형 수를 독립 표본 수로 세지 않는다.',
           '',markdown(perturbation_comparison,['dataset','model','factor','mean_bundle_percentile','mean_gene_ranking_auc','mean_positive_group_fraction','mean_zero_group_fraction']),
           '- mean_bundle_percentile: 표적 묶음의 disease 방향 이동이 100개 matched 대조 묶음 중 차지한 상대 위치다. 0.5가 대조 중앙 수준이며 p값이 아니다.',
           '- mean_gene_ranking_auc: 개별 표적과 matched 개별 대조를 구분한 순위 AUC의 평균이다. 인과 유전자 발견 성능으로 해석하지 않는다.',
           '- mean_positive_group_fraction / mean_zero_group_fraction: 유형별로 계산한 disease 방향 이동 그룹 비율 / 이동하지 않은 그룹 비율의 평균이다.',
           '- 표적과 대조가 실제 query에서 바꾼 RNA 양은 다를 수 있다. 각 모델의 input_mass_audit와 mass_sensitivity 표를 함께 확인한다. 주 질환 축이 유의하지 않으므로 이 방향 점수들은 탐색적 입력 민감도다.',
           '', '## 파일','',
           '- `tables/model_comparison.tsv`: 공통 비교 요약.',
           '- `tables/perturbation_comparison.tsv`, `tables/perturbation_strata_all_models.tsv`: 입력 민감도 요약과 유형별 그룹 수·두 정규화 조건.',
           '- `tables/neighborhood_tests_all_models.tsv`, `tables/axis_tests_all_models.tsv`: 모델별·유형별 검정과 BH q값.',
           '- `tables/stage_availability.tsv`: 완료·적용 불가·원문/생성 경로 부족 구분.',
           '- 각 데이터셋/모델의 `report.md`, `figures/`, `tables/`, `metrics/`, `artifacts/`: 분석별 근거.',
           '', '## 유전자 선정 근거','',
           '[CHD8](https://gene.sfari.org/database/human-gene/CHD8), [SHANK3](https://gene.sfari.org/database/human-gene/SHANK3), [SYNGAP1](https://gene.sfari.org/database/human-gene/SYNGAP1), [ARID1B](https://gene.sfari.org/database/human-gene/ARID1B)의 공식 SFARI 항목에서 고신뢰도와 기능 감소 관련 근거를 확인했다.',
           'Dup15q 후보의 영역·발현 변화는 [Perez 원논문](https://www.nature.com/articles/s41467-025-61184-4)을 참고했으며 line별 CNV 경계의 독립 검증을 대신하지 않는다.']
    (summary/'report.md').write_text('\n'.join(lines)+'\n')
    own=list((ROOT/'Common/src/asd_ndd/disease_signal').glob('*.py'))+[ROOT/'LLM_pilot/configs/disease_signal_v1.yaml']
    write_json(run/'execution_metadata.json',dict(status='analysis_complete_validation_pending',
               python=platform.python_version(),run_epoch=time.time(),full_umap_executed=False,
               analysis_versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','scanpy','anndata','h5py']},
               bootstrap_confidence_intervals='not_computed',
               code_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in own},
               comparison_rows=len(table),axis_tests=len(all_a),neighborhood_tests=len(all_n)))
    manifest=json.loads((run/'manifest.json').read_text())
    manifest.update(status='analysis_complete_validation_pending',completed_epoch=time.time(),
                    evaluated_dataset_model_pairs=len(table),text_model_ablation_completed=False,
                    validation_file='validation.json',summary_report='summary/report.md')
    write_json(run/'manifest.json',manifest)
    print(table.to_string(index=False))
