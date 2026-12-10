#!/usr/bin/env python
"""Add paired donor-bootstrap uncertainty, common-cohort checks and figures."""
import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "4"
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
import h5py
import numpy as np
import pandas as pd
import yaml
from anndata._io.specs import read_elem
from asd_ndd.metrics.classification import heldout_classification
from asd_ndd.evaluation import write_json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def paired_macro_bootstrap(frames, repeats, seed):
    """Shared condition-stratified GROUP weights across cell types and models."""
    frames = {name: data.assign(donor_id=data.donor_id.astype(str)) for name,data in frames.items()}
    models = list(frames)
    baseline = frames[models[0]]
    donors = baseline[["donor_id", "y_true"]].drop_duplicates().sort_values("donor_id")
    ids = donors.donor_id.astype(str).tolist()
    y = donors.y_true.to_numpy(int)
    rng = np.random.default_rng(seed)
    weights = np.zeros((repeats, len(ids)))
    for condition in (0, 1):
        positions = np.flatnonzero(y == condition)
        for r in range(repeats):
            weights[r] += np.bincount(rng.choice(positions, len(positions)), minlength=len(ids))
    type_scores = []
    for typ in sorted(baseline.cell_type.unique()):
        part = baseline[baseline.cell_type == typ]
        negative = part[part.y_true == 0].donor_id.astype(str).tolist()
        positive = part[part.y_true == 1].donor_id.astype(str).tolist()
        w0 = weights[:, [ids.index(d) for d in negative]]
        w1 = weights[:, [ids.index(d) for d in positive]]
        denominator = w0.sum(1) * w1.sum(1)
        all_models = []
        for model in models:
            data = frames[model]
            data = data[data.cell_type == typ].set_index("donor_id")
            p0 = data.loc[negative, "probability"].to_numpy()
            p1 = data.loc[positive, "probability"].to_numpy()
            kernel = (p1[:, None] > p0[None, :]).astype(float) + .5*(p1[:, None] == p0[None, :])
            numerator = np.einsum("bi,ij,bj->b", w1, kernel, w0)
            all_models.append(np.divide(numerator, denominator, out=np.full(repeats, np.nan), where=denominator > 0))
        type_scores.append(all_models)
    scores = np.mean(np.asarray(type_scores), axis=0)
    valid = np.isfinite(scores).all(0)
    if valid.sum() < .95*repeats:
        raise ValueError("Too many bootstrap samples lack both conditions in a cell type.")
    rows = []
    ref = models.index("pca")
    for i, model in enumerate(models):
        delta = scores[i, valid] - scores[ref, valid]
        rows.append({"model": model, "native_macro_auc_ci_low": np.quantile(scores[i,valid], .025),
                     "native_macro_auc_ci_high": np.quantile(scores[i,valid], .975),
                     "paired_auc_difference_vs_pca_ci_low": np.quantile(delta, .025),
                     "paired_auc_difference_vs_pca_ci_high": np.quantile(delta, .975),
                     "valid_bootstrap_repeats": int(valid.sum()),
                     "uncertainty": "fixed_OOF_predictions_group_bootstrap_omits_training_variability"})
    return pd.DataFrame(rows)


def primary_comparison(root, config, dataset):
    setting = config["datasets"][dataset]
    eligibility = pd.read_csv(root / "primary_group_eligibility.tsv", sep="\t")
    groups = eligibility[eligibility.eligible_all_primary_types].donor_id.astype(str).tolist()
    rows, predictions = [], []
    for model in config["models"]:
        source = ROOT / "LLM_pilot/results/analyses" / f"{setting['prefix']}_{model}"
        fold_table = pd.read_csv(source / "tables/donor_folds.tsv", sep="\t", dtype={"donor_id":str})
        folds = fold_table.set_index("donor_id").fold
        with h5py.File(source / "embeddings" / f"{model}.h5ad", "r") as f:
            obs = read_elem(f["obs"])
            mask = obs.donor_id.astype(str).isin(groups) & obs[setting["context_key"]].astype(str).eq(str(setting["primary_context"])) & obs.cell_type.astype(str).isin(setting["primary_types"])
            indices = np.flatnonzero(mask)
            obs = obs.iloc[indices]
            z = np.asarray(f["obsm"][f"X_{model}"][indices], float)
        for typ in setting["primary_types"]:
            records, means, y, ff = [], [], [], []
            for donor in groups:
                take = (obs.donor_id.astype(str).eq(donor) & obs.cell_type.astype(str).eq(typ)).to_numpy()
                if take.sum() < config["min_cells"]:
                    raise ValueError("Common primary cohort does not meet cell count criterion.")
                means.append(z[take].mean(0));records.append(donor)
                y.append(int(str(obs.loc[take, "condition"].iloc[0]) == setting["disease"]))
                ff.append(int(folds.loc[donor]))
            for scheme in ["shared_3fold", "lodo"] + (["lpo"] if dataset == "perez" else []):
                score, pred = heldout_classification(np.stack(means), np.array(y), records, np.array(ff), scheme, config["seed"])
                rows.append({"model": model, "cell_type": typ, "context": str(setting["primary_context"]), "scheme": scheme, **score})
                predictions.extend({"model": model, "cell_type": typ, "scheme": scheme, **p} for p in pred)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "primary_anchor_classification.tsv", sep="\t", index=False)
    pd.DataFrame(predictions).to_csv(root / "primary_anchor_predictions.tsv", sep="\t", index=False)
    macro = frame.groupby(["model", "scheme"], sort=False).agg(auroc=("auroc", "mean"), groups=("groups", "first"), types=("cell_type", "nunique")).reset_index()
    macro["context"] = str(setting["primary_context"])
    macro.to_csv(root / "primary_anchor_comparison.tsv", sep="\t", index=False)
    return macro


def heatmap(ax, matrix, columns, title, vmin, vmax, cmap):
    image = ax.imshow(matrix.to_numpy(float), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(columns)), columns, rotation=25, ha="right")
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set_title(title)
    for i in range(len(matrix)):
        for j in range(len(columns)):
            value = matrix.iloc[i,j]
            ax.text(j, i, f"{value:.3f}" if np.isfinite(value) else "NA", ha="center", va="center", fontsize=10,
                    color="black", bbox={"facecolor":"white","alpha":.65,"edgecolor":"none","pad":1})
    return image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    args=parser.parse_args();root=args.input.resolve()
    config=yaml.safe_load((root/"config.yaml").read_text())
    manifest=json.loads((root/"manifest.json").read_text());dataset=manifest["dataset"]
    settings=config["datasets"][dataset]
    summary=pd.read_csv(root/"comparison.tsv",sep="\t")
    frames={}
    for model in config["models"]:
        source=ROOT/"LLM_pilot/results/analyses"/f"{settings['prefix']}_{model}"
        f=pd.read_csv(source/"tables/donor_oof_predictions.tsv",sep="\t")
        frames[model]=f[f.predictor=="embedding"].copy()
    uncertainty=paired_macro_bootstrap(frames,config["bootstrap"],config["seed"])
    uncertainty.to_csv(root/"paired_native_auc_uncertainty.tsv",sep="\t",index=False)
    primary=primary_comparison(root,config,dataset)
    merged=summary.merge(uncertainty,on="model",validate="one_to_one")
    merged["native_auc_difference_vs_pca"]=merged.auroc_native_pooled_oof_macro-float(merged.loc[merged.model=="pca","auroc_native_pooled_oof_macro"].iloc[0])
    merged.to_csv(root/"comparison_with_uncertainty.tsv",sep="\t",index=False,na_rep="NA")
    definitions="""# 비교 지표 읽기

`comparison.tsv`는 5개 모델의 전체 지표, `comparison_with_uncertainty.tsv`는 native AUC 구간을 추가한 표다.

| 열 | 의미 |
|---|---|
| knn_purity_k10/k30/k50 | 같은 donor/line을 제외한 이웃 중 같은 cell type 비율. Group 평균 후 type×context 균형 평균. |
| asw_batch_capture / asw_batch_sequencing | 같은 type×condition×context 안의 1−평균 절대 silhouette. 단일 batch 층은 제외하고 가용 층을 명시. |
| auroc_native_pooled_oof_macro | 기존 고정 3-fold의 pooled OOF AUC를 유형별 동일 가중 평균. |
| auroc_shared_3fold_all_contexts_pooled_macro | 전체 context의 donor 평균을 분류하고, fold 안의 AUC를 평균한 뒤 유형별 평균. |
| auroc_lodo_all_contexts_pooled_macro | 한 group씩 남긴 예측을 모은 OOF AUC의 유형별 평균. 단일 test group에는 별도 AUC가 없음. |
| auroc_lpo_all_contexts_pooled_macro | Perez의 control·disease 각 1 line을 test로 둔 9개 pair의 split 내 AUC 평균. |
| *_primary_context_macro | PFC/150 DIV에서 유형마다 적격 group을 사용하는 보조 분류. |
| *_primary_anchors_macro | 위 보조 분류 중 세 anchor 유형만 평균. 유형 사이의 group 교집합을 강제한 값은 별도 파일. |
| energy/mmd/sliced_wasserstein_null_z_macro | 각 모델의 donor-label null 대비 관찰 거리를 표준화하고 가용 type×context 층을 동일 가중 평균. |
| *_q05_strata | 사전 정의한 BH family에서 q<0.05인 type×context 층의 수. 모델 성능 점수가 아님. |
| shift_direction_cosine_native_macro | 기존 pooled-context shift 방향 재현성의 유형별 평균. |
| auroc_covariates_only_macro / auroc_residualized_macro | 기존 공변량 기준선·train-fold 선형 보정 후 AUC. |
| native_macro_auc_ci_* | 같은 donor 재표집 가중치를 모델·유형에 공유한 고정 OOF macro AUC의 조건부 95% 구간. |
| paired_auc_difference_vs_pca_ci_* | 같은 재표집에서 얻은 모델−PCA native AUC 차이의 조건부 구간. |
| milo_spatial_fdr_01_fraction | Milo condition 단독 모형에서 SpatialFDR<0.1인 이웃 비율. 생물학적 해석용이며 순위 점수가 아님. |

`primary_anchor_comparison.tsv`는 세 anchor 모두에 세포 20개 이상인 동일 group 집합으로 분류를 다시 계산한다.
원래 모든 유형/전체 context 지표와 이 제한된 공통 cohort 지표를 섞어 해석하지 않는다.
Milo logFC가 양수이면 disease 쪽의 해당 이웃 비율이 높다는 뜻이다. 배양일/영역은 나눠 검정한다.
Milo는 공식 graph refinement와 원 native 차원 전체를 사용한다. Euclidean 거리는 원 miloR 수식과 동등한 compiled stats::dist로 계산한다.
모델 간 raw 거리를 비교하거나 여러 지표를 임의 가중 합산한 순위를 만들지 않는다.
"""
    (root/"metric_definitions.md").write_text(definitions)
    milo=[]
    for model in config["models"]:
        p=root/'models'/model/"milo/milo_neighborhoods.tsv"
        if not p.exists():continue
        table=pd.read_csv(p,sep="\t")
        for (ctx,design),part in table.groupby(["context","design"]):
            milo.append({"model":model,"context":ctx,"design":design,"neighborhoods":len(part),
                         "spatial_fdr_01_neighborhoods":int((part.SpatialFDR<.1).sum()),
                         "spatial_fdr_01_fraction":float((part.SpatialFDR<.1).mean()),
                         "median_abs_logFC":float(part.logFC.abs().median())})
    pd.DataFrame(milo).to_csv(root/"milo_comparison.tsv",sep="\t",index=False)
    figures=root/"figures";figures.mkdir(exist_ok=True)
    table=summary.set_index("model")
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    fig.subplots_adjust(left=.09,right=.98,bottom=.28,top=.88,wspace=.42)
    i=heatmap(axes[0],table[["knn_purity_k30","asw_batch_capture","auroc_native_pooled_oof_macro"]],
        ["kNN purity","Batch ASW","Native donor AUC"],f"{dataset}: conservation and prediction",0,1,"viridis")
    fig.colorbar(i,ax=axes[0],shrink=.65)
    i=heatmap(axes[1],table[["energy_null_z_macro","mmd_null_z_macro","sliced_wasserstein_null_z_macro"]],
        ["Energy","MMD","Sliced W1"],"Within-model permutation z (context strata)",-3,3,"coolwarm")
    fig.colorbar(i,ax=axes[1],shrink=.65)
    fig.savefig(figures/"five_model_metrics.png",dpi=180,bbox_inches="tight");fig.savefig(figures/"five_model_metrics.pdf",bbox_inches="tight");plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    x=merged.auroc_native_pooled_oof_macro.to_numpy();low=merged.native_macro_auc_ci_low.to_numpy();high=merged.native_macro_auc_ci_high.to_numpy()
    # Percentile intervals can miss a point estimate: draw endpoints independently.
    for j in range(len(x)):ax.plot([low[j],high[j]],[j,j],color="C0")
    ax.scatter(x,np.arange(len(x)),color="C0");ax.set_yticks(range(len(x)),merged.model)
    ax.axvline(.5,color="gray",linestyle="--");ax.set_xlim(0,1)
    ax.set_xlabel("Native macro donor AUC; fixed-OOF group bootstrap 95% interval")
    ax.set_title(dataset+": predictive information in the supplied representations")
    fig.savefig(figures/"native_auc_uncertainty.png",dpi=180,bbox_inches="tight");plt.close(fig)
    distances=pd.read_csv(root/"distribution_all_models.tsv",sep="\t")
    e=distances[distances.metric=="energy"].copy();e["stratum"]=e.context.astype(str)+":"+e.cell_type
    pivot=e.pivot(index="model",columns="stratum",values="null_z").reindex(config["models"])
    fig,ax=plt.subplots(figsize=(max(10,len(pivot.columns)*.38),4),layout="constrained")
    image=ax.imshow(pivot.to_numpy(float),aspect="auto",vmin=-3,vmax=3,cmap="coolwarm")
    ax.set_xticks(range(len(pivot.columns)),pivot.columns,rotation=90,fontsize=8)
    ax.set_yticks(range(len(pivot)),pivot.index);ax.set_title(dataset+": energy null z by cell type and context")
    fig.colorbar(image,ax=ax);fig.savefig(figures/"energy_by_context_cell_type.png",dpi=180,bbox_inches="tight");plt.close(fig)
    report=root/"report.md";text=report.read_text()
    marker="\n## 공통 주분석 cohort와 불확실성\n"
    text=text.split(marker)[0]
    lines=[marker,"",f"Primary context: {settings['primary_context']}; 세 주유형을 모두 충족하는 동일 그룹으로 재평가했다.",
        "`primary_anchor_comparison.tsv`의 값은 공통 그룹 기준이며, `comparison.tsv`의 유형별 적격 그룹 결과와 구분한다.","",
        "| Model | Scheme | Primary anchor macro AUC | Groups |", "|---|---|---:|---:|"]
    for _,r in primary.iterrows():lines.append(f"| {r.model} | {r.scheme} | {r.auroc:.3f} | {r.groups} |")
    lines += ["","Native 전체 유형 macro AUC의 95% 구간과 PCA 대비 paired 차이는 `paired_native_auc_uncertainty.tsv`에 있다.",
        "동일 donor 재표집 가중치를 모든 모델·유형에 공유했다. 고정 OOF 예측의 조건부 구간이며 encoder·분류 재학습 변동을 반영하지 않는다.",
        "Perez의 6개 line 구간은 탐색적이며 모델 우수성 확정에 사용하지 않는다.","",
        "![Five-model metrics](figures/five_model_metrics.png)","",
        "![Native AUC uncertainty](figures/native_auc_uncertainty.png)","",
        "![Energy by context and cell type](figures/energy_by_context_cell_type.png)","",
        "Milo의 context·design별 수치는 `milo_comparison.tsv`에 있다. 유의 이웃 수·비율은 성능 순위가 아니다.",
        "열별 정의는 [지표 설명](metric_definitions.md)을 참고한다. Milo는 공식 graph refinement를 사용했고 Euclidean 거리의 벡터 구현은 원 구현과 결과가 일치함을 별도 검증했다."]
    report.write_text(text+"\n".join(lines)+"\n")
    manifest["supplementary_summary_status"]="completed"
    manifest["summary_code_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    write_json(root/"manifest.json",manifest)
    print("SUMMARY COMPLETE",root)


if __name__=="__main__":main()
