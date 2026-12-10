"""Exp2: frozen donor-level covariate-increment probes, never new encoders."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .evaluation import donor_centroids, _predict
from .extra_io import (LABELS, MODELS, SEEDS, ROOT, load_cohort, load_embedding,
                       output_dir, safe_write_json, sha256, source_record, source_specs)

SCHEMAS = {
    "velmeshev": {"numeric": ["age", "pmi_hours", "rin", "log1p_total_counts", "log1p_n_genes"]},
    "perez": {"numeric": ["log1p_total_counts", "log1p_n_genes"]},
}
BATCH_FIELDS = ("batch_capture", "batch_sequencing")
PREDICTORS = ("covariates_only", "embedding_only", "covariates_plus_embedding")
BOOTSTRAP_SEED = 20261112
BOOTSTRAP_REPEATS = 1000
MISSING = "__MISSING__"


def _token(value):
    if pd.isna(value):
        return None
    value = str(value).strip()
    return None if value.lower() in {"", "nan", "none", "na", "n/a", "unknown", "unk"} else value


def _sex(value):
    value = _token(value)
    if value is None:
        return None
    return {"male": "M", "m": "M", "female": "F", "f": "F"}.get(value.lower(), value)


def metadata_profiles(data):
    """Unsupervised group means/fractions; no test-driven fitted vocabulary."""
    obs, dataset = data["obs"], data["dataset"]
    schema = {"numeric": [f for f in SCHEMAS[dataset]["numeric"] if f in obs],
              "sex": "sex" in obs, "batches": [f for f in BATCH_FIELDS if f in obs]}
    numerical = {f: pd.to_numeric(obs[f], errors="coerce").to_numpy(float) for f in schema["numeric"]}
    sexes = obs.sex.map(_sex).to_numpy(object) if schema["sex"] else None
    batches = {f: obs[f].map(_token).fillna(MISSING).to_numpy(object) for f in schema["batches"]}
    fields, clinical, mixtures, overlap, profiles = [], [], [], [], {}
    for field in ["age", "pmi_hours", "rin", "log1p_total_counts", "log1p_n_genes", "sex", *BATCH_FIELDS]:
        selected = field in schema["numeric"] or (field == "sex" and schema["sex"]) or field in schema["batches"]
        fields.append({"dataset": dataset, "field": field, "present": field in obs,
                       "selected": selected, "missing_cells": int(obs[field].isna().sum()) if field in obs else len(obs),
                       "reason": "fixed_schema" if selected else "absent_prepared_field" if field not in obs else "not_in_fixed_dataset_schema"})
    # Patient attributes must not silently become inconsistent cell averages.
    for donor, idx in obs.groupby("donor_id", observed=True, sort=True).indices.items():
        for field in ["age", "pmi_hours", "rin", "sex"]:
            if field not in obs:
                continue
            values = sexes[idx] if field == "sex" else pd.to_numeric(obs.iloc[idx][field], errors="coerce").to_numpy(float)
            valid = [v for v in values if v is not None] if field == "sex" else values[np.isfinite(values)]
            unique = set(valid) if field == "sex" else np.unique(valid)
            consistent = len(unique) <= 1 or (field != "sex" and float(np.ptp(unique)) <= 1e-8)
            clinical.append({"dataset": dataset, "donor_id": str(donor), "field": field,
                             "observed_values": len(unique), "missing_cells": len(idx)-len(valid), "consistent": bool(consistent)})
            if not consistent:
                raise ValueError(f"Contradictory patient metadata: {dataset}/{donor}/{field}")
    for (donor, typ), idx in obs.groupby(["donor_id", "cell_type"], observed=True, sort=True).indices.items():
        numeric = {f: float(np.mean(v[idx][np.isfinite(v[idx])])) if np.isfinite(v[idx]).any() else np.nan for f, v in numerical.items()}
        known_sex = [s for s in sexes[idx] if s is not None] if sexes is not None else []
        fractions = {}
        for field, values in batches.items():
            counts = Counter(values[idx]);fractions[field] = {str(k): v/len(idx) for k, v in counts.items()}
            mixtures.append({"dataset": dataset, "donor_id": str(donor), "cell_type": str(typ), "field": field,
                             "cells": len(idx), "levels": len(counts), "mixed": len(counts)>1,
                             "fractions_json": json.dumps(fractions[field], sort_keys=True)})
        profiles[str(donor), str(typ)] = {"numeric": numeric, "sex": known_sex[0] if known_sex else None,
                                         "batches": fractions, "cells": len(idx)}
    for field, values in batches.items():
        frame = pd.DataFrame({"donor_id": obs.donor_id.astype(str), "y": obs.y.to_numpy(), "level": values}).drop_duplicates()
        for level, part in frame.groupby("level", sort=True):
            n0, n1 = int(part.loc[part.y.eq(0), "donor_id"].nunique()), int(part.loc[part.y.eq(1), "donor_id"].nunique())
            overlap.append({"dataset": dataset, "field": field, "level": level, "control_groups": n0,
                            "disease_groups": n1, "condition_pure_level": n0==0 or n1==0,
                            "both_conditions_present": n0>0 and n1>0})
    return profiles, schema, {"feature_schema": fields, "clinical_consistency": clinical,
                               "batch_mixtures": mixtures, "batch_condition_overlap": overlap}


class CovariateDesign:
    """Fitted on training donor/type profiles only; batch unknowns are ignored."""
    def __init__(self, schema):
        self.schema = schema

    def fit(self, profiles):
        self.medians = {}
        self.all_missing_train = []
        for field in self.schema["numeric"]:
            values = np.array([p["numeric"][field] for p in profiles], float)
            self.medians[field] = float(np.median(values[np.isfinite(values)])) if np.isfinite(values).any() else 0.
            if not np.isfinite(values).any():self.all_missing_train.append(field)
        self.vocabulary = {}
        self.sex_mode = None
        if self.schema["sex"]:
            counts = Counter(p["sex"] for p in profiles if p["sex"] is not None)
            self.sex_mode = sorted(counts, key=lambda s: (-counts[s], s))[0] if counts else MISSING
            self.vocabulary["sex"] = sorted({p["sex"] or self.sex_mode for p in profiles})
        for field in self.schema["batches"]:
            self.vocabulary[field] = sorted({level for p in profiles for level in p["batches"][field]})
        self.feature_names = ["numeric::"+f for f in self.schema["numeric"]]
        self.feature_names += [field+"::"+level for field, levels in self.vocabulary.items() for level in levels]
        if not self.feature_names:raise ValueError("No prespecified covariate feature is available.")
        return self

    def transform(self, profiles):
        rows, diagnostics = [], []
        for i, profile in enumerate(profiles):
            row = []
            for field in self.schema["numeric"]:
                value = profile["numeric"][field];missing = not np.isfinite(value)
                row.append(self.medians[field] if missing else value)
                diagnostics.append({"row": i, "field": field, "missing": bool(missing), "unknown_fraction": 0., "unknown_levels": "[]"})
            for field, levels in self.vocabulary.items():
                if field == "sex":
                    value = profile["sex"] or self.sex_mode
                    row.extend(float(value==level) for level in levels)
                    unknown = [] if value in levels else [value]
                    diagnostics.append({"row": i, "field": field, "missing": profile["sex"] is None,
                                        "unknown_fraction": float(bool(unknown)), "unknown_levels": json.dumps(unknown)})
                else:
                    values = profile["batches"][field]
                    row.extend(float(values.get(level, 0.)) for level in levels)
                    unknown = sorted(set(values)-set(levels))
                    diagnostics.append({"row": i, "field": field, "missing": MISSING in values,
                                        "unknown_fraction": float(sum(values[v] for v in unknown)), "unknown_levels": json.dumps(unknown)})
            rows.append(row)
        return np.asarray(rows, float), diagnostics


def fit_lr(train_x, test_x, train_y, seed):
    scaler = StandardScaler().fit(train_x)
    a, b = scaler.transform(train_x), scaler.transform(test_x)
    estimator = LogisticRegression(C=1, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=seed)
    with warnings.catch_warnings(record=True) as captured, threadpool_limits(limits=2):
        warnings.simplefilter("always");estimator.fit(a, train_y)
    probability = estimator.predict_proba(b)[:, 1]
    singular = np.linalg.svd(a,compute_uv=False)
    rank_tolerance = 100*max(a.shape)*np.finfo(float).eps*max(float(singular[0]) if len(singular) else 0.,1.)
    rank = int((singular>rank_tolerance).sum())
    return probability, {"features": a.shape[1], "training_groups": len(a), "train_matrix_rank": rank,
                         "rank_deficient": rank < a.shape[1], "rank_tolerance":rank_tolerance,"iterations": int(estimator.n_iter_.max()),
                         "warnings": "; ".join(str(w.message) for w in captured),
                         "scaler_mean_sha256": hashlib.sha256(scaler.mean_.tobytes()).hexdigest(),
                         "scaler_scale_sha256": hashlib.sha256(scaler.scale_.tobytes()).hexdigest()}, scaler


def _wins(pos, neg):
    return (pos[:, None] > neg[None, :]).astype(float) + .5*(pos[:, None] == neg[None, :])


def weighted_auc_draws(y, scores, weights):
    pos, neg = np.flatnonzero(y==1), np.flatnonzero(y==0)
    a, b = weights[:, pos], weights[:, neg]
    return np.einsum("bi,ij,bj->b", a, _wins(scores[pos], scores[neg]), b) / (a.sum(1)*b.sum(1))


def bootstrap_blocks(data, repeats=BOOTSTRAP_REPEATS):
    donors = sorted(set(data["obs"].donor_id.astype(str)))
    labels = data["obs"].drop_duplicates("donor_id").set_index("donor_id").y
    lookup = {d: i for i, d in enumerate(donors)}
    counts = np.zeros((repeats, len(donors)), np.int16);rng = np.random.default_rng(BOOTSTRAP_SEED)
    for split in data["splits"]:
        for condition in [0, 1]:
            group = sorted(d for d in map(str, split["test"]) if int(labels.loc[d])==condition)
            if not group:raise ValueError("Empty bootstrap diagnosis stratum.")
            draws = rng.multinomial(len(group), np.full(len(group), 1/len(group)), size=repeats)
            counts[:, [lookup[d] for d in group]] = draws
    return donors, counts


def paired_bootstrap(predictions, data, repeats=BOOTSTRAP_REPEATS):
    if data["dataset"] != "velmeshev":
        return {"status": "not_reported_six_overlapping_lines", "low": None, "high": None}
    donors, counts = bootstrap_blocks(data, repeats);lookup = {d: i for i, d in enumerate(donors)}
    combined, covariate = [], []
    keys = ["seed_key", "split", "cell_type"]
    for _, case in predictions.groupby(keys, sort=True):
        pivot = case.pivot(index="donor_id", columns="predictor", values="probability").sort_index()
        y = case.drop_duplicates("donor_id").set_index("donor_id").loc[pivot.index, "y"].to_numpy(int)
        w = counts[:, [lookup[d] for d in pivot.index]]
        combined.append(weighted_auc_draws(y, pivot.covariates_plus_embedding.to_numpy(), w))
        covariate.append(weighted_auc_draws(y, pivot.covariates_only.to_numpy(), w))
    delta = np.mean(combined, axis=0)-np.mean(covariate, axis=0)
    return {"status": "conditional_fixed_predictions", "low": float(np.quantile(delta,.025)),
            "high": float(np.quantile(delta,.975)), "repeats": repeats, "seed": BOOTSTRAP_SEED,
            "donor_order": donors, "weights_sha256": hashlib.sha256(counts.tobytes()).hexdigest(),
            "scope": "paired fixed encoder/probe predictions; no encoder/probe refit or model selection uncertainty"}


def self_checks():
    schema={"numeric":["age"],"sex":True,"batches":["batch_capture"]}
    def p(age,sex,batch):return {"numeric":{"age":age},"sex":sex,"batches":{"batch_capture":batch}}
    training=[p(0.,"M",{"CB1":1.}),p(np.nan,"F",{"CB2":1.}),p(2.,None,{"CB1":.5,"CB2":.5}),p(4.,"M",{"CB1":1.})]
    a=CovariateDesign(schema).fit(training);train,_=a.transform(training)
    first,_=a.transform([p(1e6,"UNSEEN",{"CB_TEST":1.})]);second,diagnostic=a.transform([p(-1e12,"OTHER",{"CB_OTHER":1.})])
    _,_,s1=fit_lr(train,first,np.array([0,1,0,1]),7);_,_,s2=fit_lr(train,second,np.array([0,1,0,1]),7)
    assert a.medians["age"]==2. and "CB_TEST" not in a.vocabulary["batch_capture"]
    assert np.array_equal(s1.mean_,s2.mean_) and np.array_equal(s1.scale_,s2.scale_)
    assert np.array_equal(s1.mean_,train.mean(0))
    batch_col=[i for i,n in enumerate(a.feature_names) if n.startswith('batch_capture::')]
    assert np.all(first[0,batch_col]==0) and any(d['unknown_fraction']==1 for d in diagnostic)
    y=np.array([0,1,0,1,0,1]);score=np.array([.1,.7,.7,.7,.9,.2]);weights=np.array([[1,1,1,1,1,1],[2,1,0,3,1,2],[0,2,3,1,1,0]])
    fast=weighted_auc_draws(y,score,weights)
    slow=np.array([roc_auc_score(y,score,sample_weight=w) for w in weights]);assert np.allclose(fast,slow,atol=1e-14,rtol=0)
    assert np.array_equal(weighted_auc_draws(y,score,weights)-weighted_auc_draws(y,score,weights),np.zeros(3))
    fixture=np.arange(24,dtype=float).reshape(6,4);tr=np.array([True,True,True,True,False,False]);te=~tr
    actual,_,_=fit_lr(fixture[tr],fixture[te],y[tr],7);expected=_predict(fixture,y,tr,te,7)
    assert np.allclose(actual,expected,atol=1e-14,rtol=0)
    # Contradictory clinical metadata must fail, not be averaged away.
    bad=pd.DataFrame({'donor_id':['A','A'],'cell_type':['T','T'],'y':[0,0],'age':[10,11]})
    try:metadata_profiles({'dataset':'velmeshev','obs':bad})
    except ValueError:clinical_rejected=True
    else:clinical_rejected=False
    assert clinical_rejected
    return {"status":"passed","test_only_values_do_not_change_train_imputation_or_scaling":True,
            "unseen_categories_not_added_to_training_vocabulary":True,"mixed_batch_fractions_preserved_unknown_ignored":True,
            "weighted_auc_pair_wins_matches_sklearn_with_ties":True,"identical_predictor_paired_delta_exactly_zero":True,
            "public_probe_math_matches":True,"contradictory_patient_metadata_rejected":True}


def summarize(scores, predictions, datasets):
    by_type=scores.groupby(['dataset','model','seed_key','predictor','cell_type'],sort=True).auroc.mean().reset_index()
    per_seed=by_type.groupby(['dataset','model','seed_key','predictor'],sort=True).auroc.mean().reset_index()
    rows=[]
    for (dataset,model,predictor),p in per_seed.groupby(['dataset','model','predictor'],sort=True):
        rows.append({'dataset':dataset,'model':model,'predictor':predictor,'seeds':len(p),'mean_auroc':p.auroc.mean(),
                     'seed_sd':p.auroc.std(ddof=1) if model!='pca50' else np.nan,'reference_kind':'fixed' if model=='pca50' else 'three_learning_seeds'})
    methods=pd.DataFrame(rows);paired=[];per_seed_delta=[]
    for (dataset,model),p in per_seed.groupby(['dataset','model'],sort=True):
        pivot=p.pivot(index='seed_key',columns='predictor',values='auroc');delta=pivot.covariates_plus_embedding-pivot.covariates_only
        for key,value in delta.items():per_seed_delta.append({'dataset':dataset,'model':model,'seed_key':key,'delta_auroc':value})
        ci=paired_bootstrap(predictions.loc[predictions.dataset.eq(dataset)&predictions.model.eq(model)],datasets[dataset])
        paired.append({'dataset':dataset,'model':model,'seeds':len(pivot),'covariates_only_auroc':pivot.covariates_only.mean(),
                       'embedding_only_auroc':pivot.embedding_only.mean(),'combined_auroc':pivot.covariates_plus_embedding.mean(),
                       'delta_auroc':delta.mean(),'delta_seed_sd':delta.std(ddof=1) if model!='pca50' else np.nan,
                       'combined_minus_embedding':(pivot.covariates_plus_embedding-pivot.embedding_only).mean(),
                       'conditional_ci_low':ci['low'],'conditional_ci_high':ci['high'],'ci_status':ci['status'],
                       'bootstrap_weights_sha256':ci.get('weights_sha256'),'p':np.nan,'q':np.nan})
    return methods,pd.DataFrame(paired),per_seed,pd.DataFrame(per_seed_delta),by_type


def figures_and_report(out,pipeline,summary,group_changes,overlap,schemas,validation,diagnostics):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lines=[f'# {pipeline} · 추가분석 2: 공변량을 넘는 진단 예측 정보','',
           '기존 checkpoint와 원래 donor/line 분할을 고정하고, donor×cell type 평균 embedding을 비교했다. Encoder를 새로 학습하지 않았다. 아래 차이는 공변량을 넘는 예측 정보이며 교란이 제거된 질환 특이성이나 인과 기전의 증거는 아니다.','',
           '공변량만 / embedding만 / 공변량+embedding에 같은 balanced L2 logistic regression(C=1, liblinear, max_iter=2000, 원 학습 seed)을 적용했다. 결측 처리·범주 vocabulary·StandardScaler는 각 fold×type의 훈련 그룹에서만 fit했다. Numeric은 훈련 중앙값, sex는 훈련 최빈값으로 대체한다. Batch는 훈련에서 관측한 category의 세포 비율이며 test-only category는 all-zero로 처리하고 별도 기록한다.','']
    for dataset in ['velmeshev','perez']:
        part=summary.loc[summary.dataset.eq(dataset)].set_index('model').reindex(MODELS).dropna(subset=['delta_auroc'])
        if part.empty:continue
        x=np.arange(len(part));fig,axes=plt.subplots(1,2,figsize=(13,4.5))
        for key,label,color,offset in [('covariates_only_auroc','Covariates only','#b88c32',-.16),('embedding_only_auroc','Embedding only','#467cac',0),('combined_auroc','Covariates + embedding','#be4c63',.16)]:
            axes[0].scatter(x+offset,part[key],label=label,color=color,s=34)
        axes[0].set_ylim(-.03,1.03);axes[0].set_ylabel('Donor AUROC\n(macro within split)',fontsize=10);axes[0].tick_params(axis='y',labelleft=True);axes[0].legend(fontsize=8)
        axes[1].bar(x,part.delta_auroc,color=['#467cac' if v>=0 else '#9b9fa5' for v in part.delta_auroc]);axes[1].axhline(0,color='gray',lw=1)
        for i,(_,row) in enumerate(part.iterrows()):
            if dataset=='velmeshev' and np.isfinite(row.conditional_ci_low):axes[1].plot([i,i],[row.conditional_ci_low,row.conditional_ci_high],color='black',lw=1)
            elif dataset=='perez' and np.isfinite(row.delta_seed_sd):axes[1].errorbar(i,row.delta_auroc,yerr=row.delta_seed_sd,fmt='none',ecolor='black',capsize=3)
        axes[1].set_ylabel('Paired delta AUROC\ncombined - covariates',fontsize=10)
        axes[1].set_title('95% conditional donor-block CI' if dataset=='velmeshev' else 'Three-seed SD; no line/LPO CI')
        for ax in axes:ax.set_xticks(x,[LABELS[m] for m in part.index],rotation=25,ha='right')
        fig.suptitle(f'{pipeline} / {dataset} / frozen embeddings; original diagnosis-label holdout')
        fig.tight_layout();fig.savefig(out/f'figures/{dataset}_covariate_increment.png',dpi=180,bbox_inches='tight');fig.savefig(out/f'figures/{dataset}_covariate_increment.pdf',bbox_inches='tight');plt.close(fig)
        lines += [f'## {dataset}','', '| 모델 | 공변량만 | embedding만 | 결합 | ΔAUROC ± seed SD | 조건부 95% 구간 |', '|---|---:|---:|---:|---:|---|']
        for model,row in part.iterrows():
            delta_text=f'{row.delta_auroc:+.4f} (고정 참조)' if model=='pca50' else f'{row.delta_auroc:+.4f} ± {row.delta_seed_sd:.4f}'
            interval=f'[{row.conditional_ci_low:.4f}, {row.conditional_ci_high:.4f}]' if dataset=='velmeshev' else '제시하지 않음'
            lines.append(f'| {LABELS[model]} | {row.covariates_only_auroc:.4f} | {row.embedding_only_auroc:.4f} | {row.combined_auroc:.4f} | {delta_text} | {interval} |')
        lines += ['',f'![{dataset} covariate increment](figures/{dataset}_covariate_increment.png)','']
        selected=schemas.loc[schemas.dataset.eq(dataset)&schemas.selected].field.tolist()
        absent=schemas.loc[schemas.dataset.eq(dataset)&~schemas.present].field.tolist()
        lines += ['사용한 공변량: '+', '.join(selected)+'. '+('준비자료에 없어 보정하지 않은 항목: '+', '.join(absent)+'.' if absent else '사전 고정 항목은 모두 준비자료에 존재한다.'),'']
        local_diag=diagnostics.loc[diagnostics.dataset.eq(dataset)]
        lines += ['| 입력 | Feature 수 범위 | 훈련 그룹 수 | 수치 rank 범위 |','|---|---:|---:|---:|']
        for method,part_diag in local_diag.groupby('predictor',sort=False):
            lines.append(f'| {method} | {int(part_diag.features.min())}–{int(part_diag.features.max())} | {int(part_diag.training_groups.min())} | {int(part_diag.train_matrix_rank.min())}–{int(part_diag.train_matrix_rank.max())} |')
        lines += ['','Rank는 훈련 표준화 행렬의 수치 rank다. 작은 표본에서 L2 정규화로 예측하며 독립적인 공변량 효과 추정으로 해석하지 않는다.','']
        capture=overlap.loc[overlap.dataset.eq(dataset)&overlap.field.eq('batch_capture')]
        lines += ['| Capture batch | 대조 그룹 | 질환 그룹 | 두 조건 존재 |','|---|---:|---:|---|']
        for _,entry in capture.iterrows():lines.append(f'| {entry.level} | {entry.control_groups} | {entry.disease_groups} | {entry.both_conditions_present} |')
        td=pd.read_csv(out/'tables/test_feature_diagnostics.tsv',sep='\t')
        unknown=td.loc[td.dataset.eq(dataset)&td.unknown_fraction.gt(0)]
        lines += ['',f'Test-only category가 발생한 분할: {unknown.split.nunique()}개. 이는 모든 모델·seed의 같은 분할에서 반복 기록될 수 있으므로 행 수를 독립 그룹 수로 세지 않는다.','']
        local=group_changes.loc[group_changes.dataset.eq(dataset)]
        if dataset=='perez':
            heat=local.pivot(index='donor_id',columns='model',values='truth_aligned_probability_gain').reindex(columns=MODELS)
            fig,ax=plt.subplots(figsize=(10,4));im=ax.imshow(heat.to_numpy(),cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
            ax.set_xticks(range(len(heat.columns)),[LABELS[m] for m in heat.columns],rotation=25,ha='right');ax.set_yticks(range(len(heat)),[str(d).split(':')[-1] for d in heat.index]);ax.set_title(f'{pipeline} / Perez: exploratory line probability changes')
            fig.colorbar(im,ax=ax,label='Truth-aligned probability gain\n(combined - covariates)');fig.tight_layout();fig.savefig(out/'figures/perez_line_probability_changes.png',dpi=180,bbox_inches='tight');fig.savefig(out/'figures/perez_line_probability_changes.pdf',bbox_inches='tight');plt.close(fig)
            lines += ['![Perez line changes](figures/perez_line_probability_changes.png)','', '이 그림은 정답 방향으로의 예측확률 변화이며 line별 AUROC가 아니다. 같은 line의 LPO·유형·seed를 먼저 묶었다. 여섯 line은 독립 환자 여섯 명으로 확인된 단위가 아니며 반복 LPO를 독립 표본으로 늘리지 않는다.','']
    lines += ['## 검증과 해석 범위','',f'- 기존 embedding-only AUROC 재현 최대 오차: {validation.auc_abs_error.max():.3g}; 확률 최대 오차: {validation.probability_max_abs_error.max():.3g}. 모든 원 fold×type을 검증했다.',
              '- 현재 encoder는 전체 cohort 발현에 조건부인 transductive 표현이다. 이 후처리가 새 donor 발현까지 제외한 일반화 평가로 바꾸지는 않는다.',
              '- Velmeshev 구간은 동일한 fold×condition donor 가중치를 모든 predictor·모델·seed에 공유한 1,000회 조건부 paired bootstrap이다. Encoder·probe를 다시 fit하지 않으며 전체 모델 선정 불확실성은 포함하지 않는다.',
              '- Perez는 6개 line·9개 겹치는 LPO이므로 CI·p/q를 제시하지 않는다. Neural seed SD와 line별 변화만 탐색적으로 본다. PCA50은 한 고정 참조라 seed SD가 없다.',
              '- Batch와 diagnosis의 중첩이 없는 범주에서는 통계적 조정으로 질환 효과를 식별할 수 없다. Test-only batch는 훈련 vocabulary에 넣지 않았다. Category support·결측·혼합 batch·rank 기록을 함께 확인해야 한다.',
              '- 작은 훈련 그룹 수(Vel 14, Perez 4)에 비해 embedding+공변량 차원은 클 수 있다. C=1 L2 정규화의 예측 비교이며 유일한 임상 효과 추정이 아니다. 추가 HPO는 수행하지 않았다.',
              '- 진단·donor/line/sample ID는 feature에 넣지 않았다. 공변량·결측 처리는 사전 고정 schema이며 성능을 본 뒤 선택하지 않았다.',
              '', '## 산출물','', '[주 비교표](tables/model_comparison.tsv) · [원 fold/type 점수](tables/within_split_metrics.tsv) · [paired 차이](tables/paired_deltas_by_split.tsv) · [그룹 예측](tables/donor_predictions.tsv) · [공변량 QA](tables/feature_schema.tsv) · [임상값 일관성](tables/clinical_consistency.tsv) · [batch 중첩](tables/batch_condition_overlap.tsv) · [훈련 vocabulary·rank](tables/fit_diagnostics.tsv) · [test category/결측](tables/test_feature_diagnostics.tsv) · [원 probe 재현](tables/reference_validation.tsv)','']
    (out/'report.md').write_text('\n'.join(lines))


def run(pipeline,run_id='run_20261111',datasets=('velmeshev','perez')):
    out=output_dir(pipeline,'02_covariate_increment');out.mkdir(parents=True,exist_ok=True)
    for d in ['tables','figures']:(out/d).mkdir(exist_ok=True)
    started=time.monotonic();tests=self_checks();all_scores=[];all_predictions=[];references=[];fit_log=[];test_log=[];source_log=[];dataset_data={};qa={k:[] for k in ['feature_schema','clinical_consistency','batch_mixtures','batch_condition_overlap']}
    safe_write_json(out/'metrics.json',{'status':'running','pipeline':pipeline,'self_checks':tests})
    for dataset in datasets:
        data=load_cohort(dataset);dataset_data[dataset]=data;profiles,schema,checks=metadata_profiles(data)
        for key in qa:qa[key].extend(checks[key])
        specs=source_specs(pipeline,dataset,run_id,data);types=sorted(data['manifest']['cell_types'])
        for number,spec in enumerate(specs,1):
            z=load_embedding(spec,data);groups,centroids=donor_centroids(z,data['obs']);old_scores=pd.read_csv(spec['evaluation_dir']/'tables/within_split_metrics.tsv',sep='\t');old_preds=pd.read_csv(spec['evaluation_dir']/'tables/donor_predictions.tsv',sep='\t',dtype={'donor_id':str});seed_key='reference' if spec['seed'] is None else str(spec['seed'])
            for split in spec['splits']:
                for typ in types:
                    keep=groups.cell_type.eq(typ);local=groups.loc[keep].reset_index(drop=True);emb=centroids[keep.to_numpy()];y=local.y.to_numpy(int);train=local.donor_id.isin(split['train']).to_numpy();test=local.donor_id.isin(split['test']).to_numpy()
                    if train.sum()+test.sum()!=len(local) or (train&test).any() or set(y[train])!={0,1} or set(y[test])!={0,1}:raise ValueError('Invalid fixed donor/type diagnosis partition.')
                    ps=[profiles[str(d),typ] for d in local.donor_id];design=CovariateDesign(schema).fit([p for p,t in zip(ps,train) if t]);cov,covdiag=design.transform(ps)
                    tag={'pipeline':pipeline,'dataset':dataset,'model':spec['model'],'seed':spec['seed'],'seed_key':seed_key,'source_seed':spec['source_seed'],'split':split['id'],'cell_type':typ,'source_id':spec['source_id']}
                    for item in covdiag:
                        if test[item['row']]:test_log.append({**tag,'donor_id':str(local.iloc[item['row']].donor_id),**{k:v for k,v in item.items() if k!='row'}})
                    matrices={'covariates_only':cov,'embedding_only':emb,'covariates_plus_embedding':np.c_[cov,emb]}
                    for predictor,features in matrices.items():
                        probability,fit,scaler=fit_lr(features[train],features[test],y[train],spec['source_seed']);auc=float(roc_auc_score(y[test],probability));ba=float(balanced_accuracy_score(y[test],probability>=.5))
                        all_scores.append({**tag,'predictor':predictor,'auroc':auc,'balanced_accuracy':ba,'train_groups':int(train.sum()),'test_groups':int(test.sum()),'feature_dim':features.shape[1]})
                        fit_log.append({**tag,'predictor':predictor,**fit,'test_groups':int(test.sum()),'numeric_medians_json':json.dumps(design.medians,sort_keys=True),'all_missing_numeric_train_json':json.dumps(design.all_missing_train),'sex_mode':design.sex_mode,'train_category_vocabulary_json':json.dumps(design.vocabulary,sort_keys=True),'scaler_fit_scope':'training_donor_type_rows_only'})
                        for donor,actual,p in zip(local.loc[test,'donor_id'],y[test],probability):all_predictions.append({**tag,'predictor':predictor,'donor_id':str(donor),'y':int(actual),'probability':float(p)})
                        if predictor=='embedding_only':
                            expected=old_scores.loc[old_scores.split.eq(split['id'])&old_scores.cell_type.eq(typ)&old_scores.predictor.eq('embedding')]
                            if len(expected)!=1:raise ValueError('Missing/duplicate original embedding-only score.')
                            prior=old_preds.loc[old_preds.split.eq(split['id'])&old_preds.cell_type.eq(typ)&old_preds.predictor.eq('embedding')].set_index('donor_id').loc[local.loc[test,'donor_id']]
                            error=abs(auc-float(expected.auroc.iloc[0]));perror=float(np.max(np.abs(probability-prior.probability.to_numpy())))
                            if error>1e-12 or perror>1e-7 or not np.array_equal(y[test],prior.y.to_numpy()):raise ValueError(f'Original embedding probe not reproduced: {tag}, auc {error}, probability {perror}')
                            references.append({**tag,'original_auroc':float(expected.auroc.iloc[0]),'recomputed_auroc':auc,'auc_abs_error':error,'probability_max_abs_error':perror,'passed':True})
            source_log.append(source_record(spec));print(f'Exp2 {pipeline}/{dataset} {number}/{len(specs)} {spec["model"]} seed={seed_key} complete',flush=True)
    scores=pd.DataFrame(all_scores);predictions=pd.DataFrame(all_predictions);reference=pd.DataFrame(references);diagnostics=pd.DataFrame(fit_log)
    keys=['dataset','model','seed_key','split','cell_type'];assert not scores.duplicated(keys+['predictor']).any()
    for (dataset,model,seed_key,predictor),part in scores.groupby(['dataset','model','seed_key','predictor']):
        expected={s['id'] for s in dataset_data[dataset]['splits']}
        if len(part)!=3*len(expected) or set(part.cell_type)!=set(dataset_data[dataset]['manifest']['cell_types']) or any(set(p.split)!=expected for _,p in part.groupby('cell_type')):raise ValueError('Incomplete folds/types: denominator cannot be changed.')
    methods,summary,per_seed,seed_delta,by_type=summarize(scores,predictions,dataset_data)
    paired=scores.pivot(index=keys,columns='predictor',values='auroc').reset_index();paired['delta_auroc']=paired.covariates_plus_embedding-paired.covariates_only;paired['combined_minus_embedding']=paired.covariates_plus_embedding-paired.embedding_only
    group_pred=predictions.pivot(index=keys+['donor_id','y'],columns='predictor',values='probability').reset_index();group_pred['probability_change']=group_pred.covariates_plus_embedding-group_pred.covariates_only;group_pred['truth_aligned_probability_gain']=(2*group_pred.y-1)*group_pred.probability_change
    group_change=group_pred.groupby(['dataset','model','seed_key','donor_id','cell_type']).truth_aligned_probability_gain.mean().groupby(['dataset','model','seed_key','donor_id']).mean().groupby(['dataset','model','donor_id']).mean().reset_index()
    frames={'within_split_metrics':scores,'donor_predictions':predictions,'paired_deltas_by_split':paired,'per_seed_metrics':per_seed,'per_seed_delta':seed_delta,'per_type_scores':by_type,'method_summary':methods,'model_comparison':summary,'reference_validation':reference,'fit_diagnostics':diagnostics,'test_feature_diagnostics':pd.DataFrame(test_log),'group_prediction_changes':group_pred,'group_prediction_changes_summary':group_change,**{k:pd.DataFrame(v) for k,v in qa.items()}}
    for name,frame in frames.items():frame.to_csv(out/f'tables/{name}.tsv',sep='\t',index=False)
    figures_and_report(out,pipeline,summary,group_change,pd.DataFrame(qa['batch_condition_overlap']),pd.DataFrame(qa['feature_schema']),reference,diagnostics)
    for spec in source_log:
        if sha256(spec['embedding_path'])!=spec['embedding_sha256'] or sha256(spec['manifest_path'])!=spec['manifest_sha256'] or sha256(Path(spec['evaluation_dir'])/'metrics/evaluation.json')!=spec['original_evaluation_sha256']:raise ValueError('A frozen original source changed during Exp2.')
    metrics={'status':'complete','pipeline':pipeline,'datasets':list(datasets),'source_count':len(source_log),'fold_type_cases':len(reference),'probe_fits':len(scores),'source_embedding_and_original_metrics_unchanged':True,'self_checks':tests,'reference_max_auroc_error':reference.auc_abs_error.max(),'reference_max_probability_error':reference.probability_max_abs_error.max(),'all_clinical_metadata_consistent':all(r['consistent'] for r in qa['clinical_consistency']),'summary':summary.to_dict('records'),'p_q':'not_computed','elapsed_seconds':time.monotonic()-started}
    safe_write_json(out/'metrics.json',metrics)
    safe_write_json(out/'manifest.json',{'status':'complete','pipeline':pipeline,'source_run_id':run_id,'analysis':'02_covariate_increment','module_sha256':sha256(__file__),'shared_io_sha256':sha256(Path(__file__).with_name('extra_io.py')),'scope':'frozen full-cohort-expression transductive; original donor diagnosis-label holdout','new_encoder_training':False,'protocol_sha256':json.loads((out.parent/'protocol.json').read_text())['protocol_sha256'],'clinical_and_qc_unit':'donor x cell type means; patient metadata checked constant per donor','categorical_strategy':'sex train-mode imputation/OHE; batch train-vocabulary OHE cell fractions, missing as category if observed in training, unknown categories ignored and recorded','numeric_imputation':'training donor/type median; all-missing training field becomes constant zero and is flagged','scaling':'StandardScaler fitted on training rows of each predictor/fold/type only','bootstrap':{'repeats':BOOTSTRAP_REPEATS,'seed':BOOTSTRAP_SEED,'velmeshev':'paired fold x condition donor blocks shared across methods, models and seeds; fixed predictions','perez':'not reported; six overlapping lines'},'sources':source_log,'prepared_input_sha256':{d:x['input_sha256'] for d,x in dataset_data.items()},'output_sha256':{str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file() and p.name not in {'manifest.json','metrics.json'}},'elapsed_seconds':metrics['elapsed_seconds']})
    return metrics
