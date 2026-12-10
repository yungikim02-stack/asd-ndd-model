#!/usr/bin/env python3
"""Build report figures from saved GNN evaluation tables; no fitting/inference."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "Common/reports/gnn_execution_20261111/run_20261111/summary"
FIG = BASE / "figures/report_sections"
TAB = BASE / "tables/report_sections"
MODELS = ["scnet", "scgnn", "scgae", "cgc", "gcn", "mlp"]
LABEL = {"scnet": "scNET", "scgnn": "scGNN 2.0", "scgae": "scGAE",
         "cgc": "CGCompass", "gcn": "GCN", "mlp": "MLP", "pca50": "PCA50"}
VERSIONS = {"P1": "p1_native_loss_v1", "P2": "p2_diagnosis_loss_v1"}
DATASETS = ["velmeshev", "perez"]
sources: dict[str, str] = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    sources[str(path)] = sha(path)
    return pd.read_csv(path, sep="\t")


def json_read(path):
    path = Path(path)
    sources[str(path)] = sha(path)
    return json.loads(path.read_text())


def summary_folder(pipeline):
    return ROOT / "GNN_pilot" / pipeline / "results/benchmarks" / VERSIONS[pipeline] / "run_20261111/summary"


def table(name, frame):
    frame.to_csv(TAB / f"{name}.tsv", sep="\t", index=False)


def save(fig, name):
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def md(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def link(path):
    return os.path.relpath(path, BASE)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    comparisons, c3s, c4s, counts, bins = [], [], [], [], []
    for pip in VERSIONS:
        folder = summary_folder(pip)
        comparisons.append(read(folder / "tables/model_comparison.tsv"))
        for filename, bucket in (("c3_summary", c3s), ("c4_summary", c4s),
                                 ("c4_query_status", counts), ("input_audit", bins)):
            frame = read(folder / f"tables/{filename}.tsv")
            bucket.append(frame.loc[frame.normalization.eq("library_fixed")].copy())
    comparison = pd.concat(comparisons, ignore_index=True)
    assert len(comparison) == 24 and comparison.status.eq("complete").all()
    c3, c4 = pd.concat(c3s), pd.concat(c4s)
    raw_counts, bin_audit = pd.concat(counts), pd.concat(bins)
    supervisor = json_read(BASE.parent / "supervisor.json")
    assert supervisor["status"] == "complete" and len(supervisor["jobs"]) == 252
    distances = []
    for job in supervisor["jobs"]:
        assert job["state"] == "complete"
        frame = read(Path(job["out"]) / "evaluation/tables/distribution_distances.tsv")
        for metric in ("energy", "mmd", "sliced_wasserstein"):
            local = frame.loc[frame.metric.eq(metric)]
            assert len(local) == 3 and local.value.notna().all(), job["id"]
            distances.append({"pipeline": job["pipeline"], "dataset": job["dataset"],
                              "model": job["model"], "seed": job["seed"], "split": job["split_id"] or "all_splits",
                              "metric": metric, "value": float(local.value.mean())})
    run_distances = pd.DataFrame(distances)
    seed_distances = run_distances.groupby(["pipeline", "dataset", "model", "seed", "metric"], as_index=False).value.mean()
    distance_summary = seed_distances.groupby(["pipeline", "dataset", "model", "metric"], as_index=False).value.mean()
    qc_rows = []
    for dataset in DATASETS:
        ref = ROOT / "Common/reports/gnn_benchmark/pca50/run_20261111" / dataset
        scores = read(ref / "tables/within_split_metrics.tsv")
        values = scores.groupby(["predictor", "cell_type"]).auroc.mean().groupby("predictor").mean()
        qc_rows.append({"dataset": dataset, "qc_only": values["qc_only"],
                        "batch_only": values["batch_only"], "pca50": values["embedding"]})
        dist = read(ref / "tables/distribution_distances.tsv")
        for pip in VERSIONS:
            for metric in ("energy", "mmd", "sliced_wasserstein"):
                local = dist.loc[dist.metric.eq(metric)]
                assert len(local) == 3 and local.value.notna().all()
                distance_summary.loc[len(distance_summary)] = [pip, dataset, "pca50", metric, float(local.value.mean())]
    qc = pd.DataFrame(qc_rows).set_index("dataset")
    coverage = raw_counts.groupby(["pipeline", "dataset", "model", "status"], as_index=False).query_conditions.sum()
    piv = coverage.pivot_table(index=["pipeline", "dataset", "model"], columns="status", values="query_conditions", fill_value=0).reset_index()
    coverage_rows = []
    for ds in DATASETS:
        local = piv.loc[piv.dataset.eq(ds)]
        fields = ["computed", "zero_input_change", "insufficient_controls"]
        for field in fields:
            if field not in local: local[field] = 0
            assert local[field].nunique() == 1, (ds, field)
        row = {"dataset": ds, **{field: int(local[field].iloc[0]) for field in fields}}
        row["total"] = sum(row[field] for field in fields)
        row["computed_percent"] = 100 * row["computed"] / row["total"]
        coverage_rows.append(row)
    coverage_summary = pd.DataFrame(coverage_rows)
    ube = c4.loc[c4.dataset.eq("perez") & c4.gene.eq("UBE3A") & c4.factor.eq(1.5)].copy()
    assert len(ube) == 12
    table("c3_summary", c3); table("c4_ube3a_1_5", ube)
    table("c4_query_coverage", coverage_summary); table("confounder_auroc", qc.reset_index())
    table("distribution_distances_by_run", run_distances); table("distribution_distances", distance_summary)
    table("c4_gene_coverage", raw_counts.groupby(["pipeline", "dataset", "model", "gene", "status"], as_index=False).query_conditions.sum())

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for row, pip in enumerate(VERSIONS):
        for col, ds in enumerate(DATASETS):
            ax = axes[row, col]
            part = c3.loc[c3.pipeline.eq(pip) & c3.dataset.eq(ds)].set_index("model").loc[MODELS]
            y = part.c3_effect.to_numpy(); x = np.arange(len(MODELS))
            ax.bar(x, y, color=["#397fa6"] * 4 + ["#9ba6af"] * 2)
            ax.errorbar(x, y, yerr=np.vstack([y-part.conditional_ci_low, part.conditional_ci_high-y]),
                        fmt="none", color="#202830", capsize=3, lw=1)
            ax.axhline(0, color="#555555", lw=.8)
            ax.set_title(f"{pip} | {ds.title()}")
            ax.set_ylabel("Marker gain minus matched-control gain")
            ax.set_xticks(x, [LABEL[m] for m in MODELS], rotation=18, ha="right")
            ax.set_ylim((-.015, .215) if pip == "P1" else (-.083, .045))
    fig.suptitle("C3 marker positive control | original-library-fixed normalization", fontsize=14)
    fig.text(.5, .005, "Error bars: stored conditional donor/line-block intervals; Perez is exploratory (6 lines). P1 and P2 use different y limits.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .025, 1, .96)); save(fig, "c3_marker_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(17, 9))
    gene_order = {"velmeshev": ["CHD8", "SHANK3", "SYNGAP1", "ARID1B"],
                  "perez": ["UBE3A", "GABRB3", "GABRA5", "GABRG3"]}
    for row, pip in enumerate(VERSIONS):
        for col, ds in enumerate(DATASETS):
            ax = axes[row, col]; part = c4.loc[c4.pipeline.eq(pip) & c4.dataset.eq(ds)]
            factors = [.25, .5] if ds == "velmeshev" else [1.5, 2.]
            columns = [(g, f) for g in gene_order[ds] for f in factors]
            p = part.pivot(index="model", columns=["gene", "factor"], values="rank_conditional_on_valid").reindex(index=MODELS, columns=columns)
            z = p.to_numpy() * 100
            image = ax.imshow(np.ma.masked_invalid(z), vmin=0, vmax=100, cmap="RdBu_r", aspect="auto")
            for i in range(len(MODELS)):
                for j in range(len(columns)):
                    ax.text(j, i, f"{z[i,j]:.1f}" if np.isfinite(z[i,j]) else "NA", ha="center", va="center",
                            fontsize=9, color="white" if abs(z[i,j]-50)>31 else "black")
            ax.set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])
            ax.set_xticks(range(len(columns)), [f"{g}\n{f:g}x" for g, f in columns], fontsize=9)
            ax.set_title(f"{pip} | {ds.title()}")
    fig.subplots_adjust(left=.09, right=.9, top=.9, bottom=.12, hspace=.35, wspace=.28)
    bar = fig.add_axes([.92, .18, .015, .62]); fig.colorbar(image, cax=bar, label="Matched-control percentile (50 = control median)")
    fig.suptitle("C4 single-gene input sensitivity | conditional on valid raw-count changes", fontsize=14)
    fig.text(.5, .035, "Percentile is not response probability, causal validation, or an unconditional success rate. Unchanged bins remain in the raw-change denominator.", ha="center", fontsize=9)
    save(fig, "c4_gene_sensitivity")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    for row, pip in enumerate(VERSIONS):
        for col, ds in enumerate(DATASETS):
            ax = axes[row, col]; part = comparison.loc[comparison.pipeline.eq(pip) & comparison.dataset.eq(ds)].set_index("model").loc[MODELS]
            x = np.arange(6)
            ax.bar(x, part.macro_auroc, yerr=part.seed_auroc_sd, capsize=3,
                   color=["#397fa6"]*4+["#9ba6af"]*2, label="Embedding: mean +/- training-seed SD")
            for field, color, style, text in [("qc_only", "#9b5e91", "--", "QC only"),
                                             ("batch_only", "#697986", ":", "Batch only"),
                                             ("pca50", "#ce8134", "-.", "PCA50")]:
                ax.axhline(qc.loc[ds, field], color=color, ls=style, lw=1.5, label=f"{text}: {qc.loc[ds,field]:.3f}")
            ax.set_ylim(0, 1.08); ax.set_ylabel("Within-split donor/line AUROC")
            ax.set_xticks(x, [LABEL[m] for m in MODELS], rotation=18, ha="right")
            ax.set_title(f"{pip} | {ds.title()}"); ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("Disease classification and QC/batch-only reference classifiers", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .96)); save(fig, "confounder_auroc")

    metrics = [("energy", "E-distance"), ("mmd", "MMD squared"), ("sliced_wasserstein", "Sliced Wasserstein")]
    fig, axes = plt.subplots(4, 3, figsize=(16, 15))
    for row, (pip, ds) in enumerate((p, d) for p in VERSIONS for d in DATASETS):
        for col, (metric, title) in enumerate(metrics):
            ax = axes[row, col]
            part = distance_summary.loc[distance_summary.pipeline.eq(pip) & distance_summary.dataset.eq(ds) & distance_summary.metric.eq(metric)].set_index("model").loc[MODELS+["pca50"]]
            ax.bar(np.arange(7), part.value, color=["#397fa6"]*4+["#9ba6af"]*2+["#ce8134"])
            ax.set_xticks(range(7), [LABEL[m] for m in MODELS+["pca50"]], rotation=30, ha="right", fontsize=8)
            ax.set_title(f"{pip} | {ds.title()} | {title}")
            ax.set_ylabel("Descriptive distance"); ax.set_ylim(bottom=0)
    fig.suptitle("Full-cohort disease/control distances | descriptive, including training donors in P2", fontsize=14)
    fig.tight_layout(rect=(0, .035, 1, .97))
    fig.text(.5, .015, "Equal cell-type mean within a run; then equal fold mean within seed and mean over 3 seeds. Distances are not a generalization score; no p/q.", ha="center", fontsize=10)
    save(fig, "distribution_distances")

    write_report(c3, ube, coverage_summary, qc, comparison, distance_summary, bin_audit)
    assert all(sha(Path(p)) == h for p, h in sources.items()), "An original evaluation table changed."
    outputs = [BASE / "marker_perturbation_confounders_report.md", *FIG.glob("*"), *TAB.glob("*.tsv")]
    validation = {"status": "passed", "sources": sources, "source_tables_unchanged": True,
                  "model_training_or_inference": False, "statistical_tests_or_bootstrap_rerun": False,
                  "new_operation": "Display-only aggregation of existing tables and report figures",
                  "distribution_aggregation": "Equal type within run, then equal fold within seed, then mean of three seeds; P1 one all_splits encoder per seed",
                  "outputs": {str(p.relative_to(ROOT)): sha(p) for p in outputs}}
    (TAB / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "passed", "source_tables": len(sources), "new_figures": 4,
                      "report": str(outputs[0].relative_to(ROOT))}, ensure_ascii=False))


def write_report(c3, ube, coverage, qc, comparison, distances, audit):
    c3_rows = []
    for model in MODELS:
        cells = []
        for pip, ds in ((p, d) for p in VERSIONS for d in DATASETS):
            r = c3.loc[c3.pipeline.eq(pip) & c3.dataset.eq(ds) & c3.model.eq(model)].iloc[0]
            cells.append(f"{r.c3_effect:+.5f} ({int(r.positive_donors)}/{int(r.donors)})")
        c3_rows.append([LABEL[model], *cells])
    ube_rows = []
    for model in MODELS:
        vals = [ube.loc[ube.pipeline.eq(pip) & ube.model.eq(model)].iloc[0].rank_conditional_on_valid*100 for pip in VERSIONS]
        ube_rows.append([LABEL[model], *[f"{v:.1f}" for v in vals]])
    coverage_rows = [[r.dataset.title(), int(r.total), int(r.computed), f"{r.computed_percent:.1f}%", int(r.zero_input_change), int(r.insufficient_controls)] for r in coverage.itertuples()]
    qc_rows = []
    for ds in DATASETS:
        best = []
        for pip in VERSIONS:
            d = comparison.loc[comparison.pipeline.eq(pip) & comparison.dataset.eq(ds) & comparison.model.isin(MODELS[:4])]
            r = d.loc[d.macro_auroc.idxmax()];best.append(f"{LABEL[r.model]} {r.macro_auroc:.3f}")
        qc_rows.append([ds.title(), f"{qc.loc[ds,'qc_only']:.3f}", f"{qc.loc[ds,'batch_only']:.3f}", f"{qc.loc[ds,'pca50']:.3f}", *best])
    distance_rows = []
    for model in MODELS+["pca50"]:
        values = []
        for ds in DATASETS:
            for metric in ("energy", "mmd", "sliced_wasserstein"):
                r = distances.loc[distances.pipeline.eq("P2") & distances.dataset.eq(ds) & distances.model.eq(model) & distances.metric.eq(metric)].iloc[0]
                values.append(f"{r.value:.4f}")
        distance_rows.append([LABEL[model], *values])
    pdfs = " · ".join(f"[{name} PDF](figures/report_sections/{stem}.pdf)" for name, stem in
                      [("C3", "c3_marker_comparison"), ("C4", "c4_gene_sensitivity"), ("교란요인", "confounder_auroc"), ("분포 거리", "distribution_distances")])
    text = f'''# GNN pilot Marker와 유전자 입력 교란 및 교란요인 분석

Velmeshev PFC 12,608세포·21 donor와 Perez 150 DIV 10,148세포·6 line의 주분석 결과다. C3·C4는 원래 library size를 고정한 조건을 제시한다. 본문은 저장된 결과의 집계·시각화를 추가한 것이며 encoder·분류기·평가·bootstrap을 다시 실행하지 않았다.

### 3.3 Marker·유전자 입력 교란 반응

#### C3 Marker 양성 대조

목표 세포 유형의 marker 발현을 높인 뒤, 임베딩이 훈련 donor에서 구한 목표 유형 중심에 얼마나 가까워지는지 측정했다. 같은 RNA 양을 증가시킨 대조 유전자의 효과를 빼서 marker의 상대 효과를 평가했다.

**C3 효과 = marker 증가에 따른 거리 감소 − RNA 변경량을 맞춘 대조의 거리 감소**

양수는 marker의 효과가 대조보다 크다는 뜻이다. 음수는 marker의 효과가 대조보다 작다는 뜻이며, marker 변경 자체가 반드시 목표 유형에서 멀어졌다는 의미는 아니다.

![C3 Marker 양성 대조](figures/report_sections/c3_marker_comparison.png)

**그림 3.3-1. Marker 증가의 대조 대비 효과.** 위 행은 P1, 아래 행은 P2이며 왼쪽은 Velmeshev, 오른쪽은 Perez다. 파란 막대는 주비교 GNN, 회색은 GCN·MLP 기준선이다. 막대는 C3 평균, 오차 막대는 저장된 조건부 donor/line-block 구간이다. P1과 P2는 세로축 범위가 다르다. 구간은 고정 표현에 조건부이며 Perez 6개 line의 구간은 탐색적으로 해석한다.

**표 3.3-1. C3 평균 효과와 양수 donor/line 수.** 괄호는 seed·유형쌍·반복 fold를 집계한 뒤 평균 효과가 양수인 독립 그룹 수다.

{md(['모델','P1 Velmeshev','P1 Perez','P2 Velmeshev','P2 Perez'],c3_rows)}

P1 CGCompass는 Velmeshev 21/21 donor·Perez 6/6 line에서 효과가 양수였고 평균도 각각 +0.09578·+0.17961이었다. 그러나 질환 AUROC의 상위 GNN과 일치하지 않아, marker 입력 반응과 질환 구분 능력은 별도로 평가해야 한다.

P2 scGNN은 두 자료에서 GNN 중 질환 AUROC가 가장 높았지만 C3 평균은 −0.00900·−0.01569였다. Velmeshev 구간은 −0.01799~+0.00123으로 0을 포함했고, Perez 구간은 −0.01945~−0.00879였다. 반면 P2 scGAE는 Perez 6/6 line에서 양수(+0.00595)였고 구간은 +0.00237~+0.00838이었다. Velmeshev의 scGAE 구간은 −0.00157~+0.00810으로 0을 포함했다.

이 결과는 질환 분류 성능이 높은 표현이 marker의 유형 특이적 반응도 잘 보존한다는 보장이 없음을 보여준다. P1·P2의 여러 학습 절차가 다르므로 이 차이를 loss 하나의 영향으로 확정하지 않는다.

#### C4 단일 유전자 입력 교란

Velmeshev에서는 CHD8·SHANK3·SYNGAP1·ARID1B를 0.25·0.5배로, Perez에서는 UBE3A·GABRB3·GABRA5·GABRG3를 1.5·2배로 변경했다. 이동을 훈련 donor의 질환 축에 투영하고, 실제 변경 count를 맞춘 대조 유전자들과 비교했다.

![C4 단일 유전자 입력 민감도](figures/report_sections/c4_gene_sensitivity.png)

**그림 3.3-2. 유전자·배수별 대조 대비 투영 순위.** 각 숫자는 저장된 상대 순위를 백분위로 표시한 값이다. 50은 대조의 중앙이며 반응 성공률이나 생물학적 정확도가 아니다. 유효 raw-count 변경 조건에 조건부인 값이며, CGCompass의 bin 불변 사례도 이 분모에 포함된다.

**표 3.3-2. Perez UBE3A 1.5배 증가의 대조 대비 백분위.** 높은 값은 질환 축 투영이 대조에서 상대적으로 높은 순위라는 뜻이다.

{md(['모델','P1 백분위','P2 백분위'],ube_rows)}

P2 scGNN의 약 94백분위와 MLP의 약 93백분위는 비슷한 범위다. GCN·scGAE도 약 93백분위로 높아, 이 예시만으로 GNN이나 특정 attention 구조의 고유한 이득을 주장하기 어렵다. 유효 donor는 대조군 3개 line이며 반복 LPO·seed·세포 유형을 독립 사람 반복으로 세지 않는다.

**표 3.3-3. 입력 변경과 계산 가능 조건의 분모.** 모델별·파이프라인별 `library_fixed` 조건에서 유전자·배수·query·반복 fold·세 seed를 합친 query 조건 수다. 각 모델과 두 파이프라인에서 아래 분모가 동일하며 독립 donor 수를 뜻하지 않는다.

{md(['자료','전체','계산 가능','계산 가능 비율','입력 변경 0','대조 부족'],coverage_rows)}

표적의 원 발현이 0이면 곱셈으로 값을 바꾸어도 실제 입력 변경이 없다. 이런 사례는 투영·백분위를 N/A로 남겼다. CGCompass에서는 count가 변해도 cell별 quantile bin이 유지될 수 있으므로, 이 경우의 작은 반응은 입력 변환의 한계와 함께 해석한다. 자세한 분모는 [유전자별 표](tables/report_sections/c4_gene_coverage.tsv)에 있다.

**C3·C4는 frozen encoder의 입력 민감도 평가다.** 실제 유전자 교란 후 전사체 변화나 질환의 인과적 변화를 검증한 결과로 확대하지 않는다.

### 3.4 교란요인·분포 거리·시각화

#### 교란요인 대조 분류

log1p 변환한 총 count·검출 유전자 수만 사용한 QC-only 분류기와 capture·sequencing batch만 사용한 분류기를 같은 donor/line 분할에서 평가했다. 임베딩의 질환 구분이 측정·처리 특성과 겹치는지 점검하는 보조 대조다.

![질환 분류와 교란요인 대조](figures/report_sections/confounder_auroc.png)

**그림 3.4-1. 임베딩 분류와 QC-only·batch-only 대조.** 막대는 세 seed 평균 AUROC, 오차 막대는 학습 seed의 표본 SD다. 수평선은 같은 자료의 고정 참조 분류기다. 이 SD를 환자 수준 신뢰구간으로 해석하지 않는다.

**표 3.4-1. 보조 대조와 GNN 상위 평균 AUROC.** PCA50은 두 파이프라인이 공유하는 참조다.

{md(['자료','QC-only','Batch-only','PCA50','P1 상위 GNN','P2 상위 GNN'],qc_rows)}

Velmeshev에서는 QC-only AUROC가 0.713으로, 측정 깊이·검출 유전자 수만으로도 질환 라벨과 관련된 차이를 포착했다. 이 값이 임베딩의 교란 정도를 직접 추정하는 것은 아니지만, 높은 질환 AUROC를 생물학적 신호만으로 설명하기 어렵게 하는 점검 결과다. Batch-only 결과만으로 모든 기술·임상 교란요인이 제거됐다고 판단하지 않는다.

#### 질환군과 대조군의 분포 거리

각 세포 유형에서 donor/line별 최대 40개 세포를 추출해 E-distance·MMD²·sliced Wasserstein을 계산했다. 기존 결과의 `mmd` 열은 RBF kernel 평균의 이차형식으로 계산한 MMD²이며 제곱근을 취하지 않았다. 저장된 거리의 세 유형을 동일 가중 평균하고, P2는 fold 평균을 구한 뒤 세 seed를 평균했다. P1은 seed별 하나의 label-free encoder를 사용했다. 거리는 모델별 표현의 pooled RMS 정규화를 거친 값이며 서로 다른 표현 공간의 절대값 순위만으로 생물학적 우열을 정하지 않는다.

![질환군과 대조군 분포 거리](figures/report_sections/distribution_distances.png)

**그림 3.4-2. 전체 주분석 cohort의 질환군·대조군 분포 거리.** 행은 P1 Velmeshev·P1 Perez·P2 Velmeshev·P2 Perez, 열은 세 거리 지표다. 각 축의 단위·범위가 다르므로 서로 다른 지표의 막대 높이를 직접 비교하지 않는다. PCA50은 고정 참조다.

**표 3.4-2. P2의 기술적 분포 거리 평균.** 큰 값이 독립적인 질환 일반화 성능이나 좋은 생물학적 표현을 의미하지는 않는다.

{md(['모델','Vel E-distance','Vel MMD²','Vel SW','Perez E-distance','Perez MMD²','Perez SW'],distance_rows)}

예를 들어 P2 Perez에서 CGCompass의 E-distance는 1.5325, MMD²는 0.8271로 컸지만 질환 AUROC는 0.679였다. scGNN은 각각 1.4904·0.7707이면서 AUROC0.951이었다. 전체 cohort의 거리 순위와 donor/line 진단 분류 순위가 일치하지 않는 사례다.

P2의 분포 거리에는 진단 학습에 사용한 donor/line도 포함된다. 따라서 이 표는 학습 후 전체 cohort에서 진단군이 어떻게 배치됐는지를 설명하는 기술통계다. 평가 donor만의 분포 검증이나 새 donor 일반화 결과로 쓰지 않으며, 정식 재학습 순열 검정을 수행하지 않아 p/q를 제시하지 않는다. P1을 포함한 전체 수치는 [거리 표](tables/report_sections/distribution_distances.tsv)에 있다.

#### UMAP에서 본 세포 유형과 질환 조건

각 모델을 같은 세포·cosine 거리·k=30·min_dist=0.3·UMAP seed20261112로 각각 투영했다. 학습 seed는20261111로 고정했고, P1은 all_splits, P2는 Velmeshev fold0·Perez pair0의 대표 실행이다. AUROC 표의 전체 fold·세 seed 평균과 이 대표 시각화의 범위를 구분한다.
'''
    for pip in VERSIONS:
        for ds in DATASETS:
            folder = summary_folder(pip)
            png = folder / f"figures/umap/{ds}_seven_model_umap.png"
            text += f"\n![{pip} {ds} 7모델 UMAP]({link(png)})\n\n**그림 3.4-{3 + (0 if pip=='P1' else 2) + DATASETS.index(ds)}. {pip} {ds.title()} UMAP.** 위 행은 세포 유형, 아래 행은 질환 조건이며 두 행은 같은 좌표다.\n"
    text += f'''
P2 Velmeshev의 scGNN은 질환 색상의 분리와 세포 유형 색상의 혼합이 함께 나타난다. scGAE는 세포 유형별 구조가 상대적으로 유지되며, 이는 원 임베딩의 kNN 결과와 함께 해석할 수 있다. UMAP은 국소 이웃 관계의 시각화이므로 질환 축의 유의성이나 원 공간의 분포 거리를 대신하지 않는다.

모델마다 UMAP을 독립적으로 계산했으므로 모델 사이의 축 방향·좌표·군집 간 거리를 직접 비교하지 않는다. P2 주패널에는 학습 donor도 포함된다. 평가 donor만 표시한 [Velmeshev 보조 패널]({link(summary_folder('P2')/'figures/umap/velmeshev_seven_model_umap_heldout.png')})·[Perez 보조 패널]({link(summary_folder('P2')/'figures/umap/perez_seven_model_umap_heldout.png')})도 같은 전체 좌표에서 점만 선택한 것이며 평가 발현까지 제외한 새 donor 검증은 아니다.

그림 원본: {pdfs}

[P1 상세 결과]({link(summary_folder('P1')/'report.md')}) · [P2 상세 결과]({link(summary_folder('P2')/'report.md')}) · [수치·원본 보존 검증](tables/report_sections/validation.json)
'''
    (BASE / "marker_perturbation_confounders_report.md").write_text(text)


if __name__ == "__main__":
    main()
