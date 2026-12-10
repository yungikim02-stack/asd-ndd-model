"""Evaluate only the completed R0--R4 edge screen; never launch training.

Validation donor Macro AUROC ranks the five predeclared configurations. Test
predictions describe the already inspected cohort, rather than selecting a new
graph or claiming independent confirmatory performance.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from . import reporting as base

ARMS = ("R0", "R1", "R2", "R3", "R4")
CONTRASTS = (("R1", "R0"), ("R2", "R1"), ("R3", "R1"),
             ("R4", "R2"), ("R4", "R3"))
LABELS = {"R0": "R0: no GG / no DG", "R1": "R1: DG only",
          "R2": "R2: MAP-KG + DG", "R3": "R3: coexpression + DG",
          "R4": "R4: mixed GG + DG"}
DESCRIPTIONS = {"R0": "GG·DG 관계 없음", "R1": "질환–유전자 관계만",
                "R2": "MAP-KG + 질환–유전자", "R3": "공발현 + 질환–유전자",
                "R4": "MAP-KG·공발현 결합 + 질환–유전자"}
METRICS = (*base.METRICS, "asd_vs_control_auroc", "dup15q_vs_control_auroc")


def _progress(callback, stage, **detail):
    if callback is not None:
        callback(stage, **detail)


def extended_metrics(frame):
    result = base.classification_metrics(frame.class_index,
        frame[[f"probability_{c}" for c in range(3)]])
    result["asd_vs_control_auroc"] = result["disease_vs_control_auc"]["ASD"]
    result["dup15q_vs_control_auroc"] = result["disease_vs_control_auc"]["Dup15q"]
    return result


def source_metrics(record):
    """The inherited source-only classifier stores recall through its confusion matrix."""
    result = {name: float(record[name]) for name in base.METRICS if name != "control_recall"}
    if "control_recall" in record:
        result["control_recall"] = float(record["control_recall"])
    else:
        matrix = np.asarray(record["confusion_matrix"], dtype=float)
        base.require(matrix.shape == (3, 3) and matrix[0].sum() > 0,
                     "Source baseline requires the three-class confusion matrix")
        result["control_recall"] = float(matrix[0, 0] / matrix[0].sum())
    return result


def metric_summary(metrics):
    """Rank ONLY validation predictions, with arm ID as a deterministic tie break."""
    rows = []
    for split in ("val", "test"):
        for arm in ARMS:
            frame = metrics.loc[metrics.split.eq(split) & metrics.arm.eq(arm)]
            base.require(len(frame) == 3, "Exactly three seed metrics per arm/split are required")
            row = {"split": split, "arm": arm, "donors": int(frame.donors.iloc[0])}
            for metric in METRICS:
                row[metric + "_mean"] = float(frame[metric].mean())
                row[metric + "_std"] = float(frame[metric].std(ddof=1))
            rows.append(row)
    summary = pd.DataFrame(rows)
    ranking = summary.loc[summary.split.eq("val")].sort_values(
        ["auroc_ovr_macro_mean", "arm"], ascending=[False, True]).reset_index(drop=True)
    ranking.insert(0, "validation_point_rank", np.arange(1, len(ranking) + 1))
    return summary, ranking


def graph_inventory(root, settings):
    assets = base.resolve(root, settings.get("graph_assets", settings.get("edge_assets",
        "assets/edge_screen_20261202")))
    path = assets / "manifest.json"
    record = base.read_json(path)
    base.require(record.get("complete") is True and set(record.get("arms", {})) == set(ARMS),
                 "All five graph assets must be complete")
    rows = []
    for arm in ARMS:
        item = record["arms"][arm]
        base.require(item.get("unit_edge_weights") is True, "First screen requires unit edge weights")
        row = {"arm": arm, "description": DESCRIPTIONS[arm],
               "gg_edges": int(item["gg_edges"]), "dg_edges": int(item["dg_edges"])}
        for key in ("connected_genes", "isolated_genes", "allocated_mapkg_pairs",
                    "allocated_coexpression_pairs", "pairs_supported_by_both_sources"):
            if key in item:
                row[key] = int(item[key])
        rows.append(row)
    table = pd.DataFrame(rows).set_index("arm")
    base.require(table.loc["R0", "gg_edges"] == table.loc["R0", "dg_edges"] == 0,
                 "R0 must omit both relation sets")
    base.require(table.loc["R1", "gg_edges"] == 0 and table.loc["R1", "dg_edges"] > 0,
                 "R1 must use DG only")
    base.require(table.loc[["R1", "R2", "R3", "R4"], "dg_edges"].nunique() == 1,
                 "DG endpoints/counts must remain common outside R0")
    base.require(table.loc[["R2", "R3", "R4"], "gg_edges"].nunique() == 1
                 and table.loc["R2", "gg_edges"] > 0, "GG pair budgets must match")
    for name, expected in record.get("outputs_sha256", {}).items():
        base.require(base.sha(assets / name) == expected, f"Prepared graph changed: {name}")
    return table.reset_index(), record, path


def make_figures(report, settings, metrics, predictions, labels, intervals,
                 run_paths, knn, coordinates, panel_metadata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    folder = report / "figures"
    figures = {}
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis("off")
    texts = [(0.015, .67, "R0: no edges; R1: DG only\nR2: MAP; R3: coexpression; R4: mixed\nR2--R4 equal GG pair budget; unit weights"),
             (.37, .67, "Frozen BioBERT; name-only disease view\nNew E1 projection / relation learning\nNo GNN; same 1,000-update budget"),
             (.74, .67, "Frozen E1 knowledge vectors\nFull RNA logCP10K gene mean128\nIdentical frozen SysVI30"),
             (.015, .13, "Train-only feature standardization\nSysVI30 ->128; fusion / sqrt(2)\nSame E2 / diagnosis classifier"),
             (.37, .13, "CE + 0.1 donor SupCon\n2,580 updates; validation CE checkpoint\nSame donor sampling trajectory"),
             (.74, .13, "Validation donor Macro AUROC ranking\nTest cohort: exploratory readout\nThree seeds; 15 complete pipelines")]
    for x, y, text in texts:
        ax.text(x, y, text, transform=ax.transAxes, va="center", fontsize=9,
            bbox={"boxstyle": "round,pad=.7", "facecolor": "#eef5f7", "edgecolor": "#2f6878"})
    for y in (.67, .13):
        for x in (.30, .67):
            ax.annotate("", (x + .055, y), (x, y), xycoords="axes fraction",
                        arrowprops={"arrowstyle": "->"})
    ax.set_title("v4 R0--R4: first edge-composition screen only", pad=18)
    figures["pipeline"] = base._save_figure(fig, folder, "pipeline")

    plotted = ("auroc_ovr_macro", "asd_vs_control_auroc", "balanced_accuracy", "macro_f1")
    for split in ("val", "test"):
        data = metrics.loc[metrics.split.eq(split)]
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        for ax, metric in zip(axes.ravel(), plotted):
            mean = [data.loc[data.arm.eq(arm), metric].mean() for arm in ARMS]
            std = [data.loc[data.arm.eq(arm), metric].std(ddof=1) for arm in ARMS]
            ax.bar(range(len(ARMS)), mean, yerr=std, capsize=3, color="#2b8190")
            for i, arm in enumerate(ARMS):
                values = data.loc[data.arm.eq(arm), metric].to_numpy()
                ax.scatter(i + np.linspace(-.12, .12, len(values)), values, color="#143a52", s=18)
            ax.set(ylim=(0, 1), xticks=range(len(ARMS)), xticklabels=ARMS, ylabel=metric)
        fig.suptitle("Validation: predeclared graph ranking" if split == "val"
                     else "Test: previously inspected cohort; exploratory comparison")
        figures[f"metrics_{split}"] = base._save_figure(fig, folder, f"seed_metrics_{split}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)
    for ax, split in zip(axes, ("val", "test")):
        frame = intervals.loc[intervals.split.eq(split) & intervals.metric.eq("auroc_ovr_macro")]
        for i, row in enumerate(frame.itertuples()):
            ax.plot([row.ci_lower_95, row.ci_upper_95], [i, i], color="#2b8190", lw=2)
            ax.scatter(row.difference, i, color="#143a52")
        ax.axvline(0, color="gray", ls="--")
        ax.set(title=split, yticks=range(len(frame)),
            yticklabels=[f"{a} - {b}" for a, b in zip(frame.candidate, frame.baseline)],
            xlabel="Mean-seed donor Macro AUROC difference; individual paired 95% CI")
        ax.invert_yaxis()
    figures["intervals"] = base._save_figure(fig, folder, "paired_auroc_intervals")

    primary = list(map(int, settings["seeds"])).index(int(settings["primary_seed"]))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for ax, arm in zip(axes.ravel(), ARMS):
        cm = confusion_matrix(labels["test"], predictions["test"][arm][primary].argmax(1), labels=range(3))
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center")
        ax.set(title=LABELS[arm], xticks=range(3), yticks=range(3),
            xticklabels=base.CLASSES, yticklabels=base.CLASSES, xlabel="Predicted", ylabel="Donor diagnosis")
    axes.ravel()[-1].axis("off")
    figures["confusion"] = base._save_figure(fig, folder, "confusion_matrices")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    for ax, split in zip(axes, ("val", "test")):
        frame = metrics.loc[metrics.split.eq(split)]
        for j, (metric, disease) in enumerate((("asd_vs_control_auroc", "ASD"),
                                             ("dup15q_vs_control_auroc", "Dup15q"))):
            means = [frame.loc[frame.arm.eq(arm), metric].mean() for arm in ARMS]
            std = [frame.loc[frame.arm.eq(arm), metric].std(ddof=1) for arm in ARMS]
            ax.bar(np.arange(len(ARMS)) + (j - .5) * .35, means, width=.35,
                   yerr=std, capsize=3, label=disease)
        ax.axhline(.5, color="gray", ls="--")
        ax.set(title=split, ylim=(0, 1), xticks=range(len(ARMS)), xticklabels=ARMS,
               ylabel="Disease vs Control AUROC")
        ax.legend()
    figures["binary"] = base._save_figure(fig, folder, "disease_vs_control_auc")

    if knn:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(range(len(knn)), [row["donor_mean_cell_type_purity"] for row in knn], color="#2b8190")
        ax.set(ylim=(0, 1), xticks=range(len(knn)), xticklabels=[row["arm"] for row in knn],
            ylabel=f"Other-donor cell-type purity, k={settings.get('knn_k', 30)}")
        figures["knn"] = base._save_figure(fig, folder, "knn_cell_type_purity")
    for key in ("diagnosis", "broad_cell_type", "dataset"):
        if not coordinates or key not in panel_metadata:
            continue
        categories = sorted(panel_metadata[key].astype(str).unique())
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        order = np.random.default_rng(0).permutation(len(panel_metadata))
        for ax, (arm, xy) in zip(axes.ravel(), coordinates.items()):
            for i, category in enumerate(categories):
                selected = order[panel_metadata[key].astype(str).to_numpy()[order] == category]
                ax.scatter(xy[selected, 0], xy[selected, 1], s=2, alpha=.55, linewidths=0,
                    color=plt.get_cmap("tab10")(i % 10), label=category, rasterized=True)
            ax.set(title=LABELS[arm], xticks=[], yticks=[])
        axes.ravel()[-1].axis("off")
        handles, legends = axes.ravel()[0].get_legend_handles_labels()
        fig.legend(handles, legends, loc="lower center", ncol=min(5, len(categories)), markerscale=4)
        fig.tight_layout(rect=(0, .05, 1, 1))
        figures[f"umap_{key}"] = base._save_figure(fig, folder, f"umap_{key}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    any_curve = False
    for arm in ARMS:
        folder_run = run_paths[(arm, int(settings["primary_seed"]))]
        path = folder_run / "training.tsv"
        if path.exists():
            history = pd.read_csv(path, sep="\t")
            axes[0].plot(history["update"], history.loss.rolling(100, min_periods=1).mean(), label=arm)
            any_curve = True
        path = folder_run / "validation_history.json"
        if path.exists():
            history = pd.DataFrame(base.read_json(path))
            axes[1].plot(history["update"], history.macro_donor_class_ce, marker=".", label=arm)
            any_curve = True
    if any_curve:
        axes[0].set(xlabel="E2 update", ylabel="Training CE + 0.1 SupCon, 100-update mean")
        axes[1].set(xlabel="E2 update", ylabel="Validation macro donor/class CE")
        axes[1].legend()
        figures["training"] = base._save_figure(fig, folder, "training_validation_curves")
    else:
        plt.close(fig)
    return figures


def _table(frame, columns, labels=None):
    labels = labels or {}
    lines = ["| " + " | ".join(labels.get(c, c) for c in columns) + " |", "|" + "---|" * len(columns)]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                value = f"{value:.4f}"
            values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def render_report(report, settings, metadata, metrics, summary, ranking, graph_table,
                  intervals, formal, figures, source_only, selection):
    counts = metadata[["donor_id", "model_split", "class_index"]].drop_duplicates().groupby(
        ["model_split", "class_index"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    counts.columns = [base.CLASSES[int(c)] for c in counts.columns]
    counts = counts.reset_index()
    best = selection["validation_point_top_arm"]
    top = ranking.iloc[0]
    chunks = ["# v4 · R0–R4 엣지 구성 비교", "",
        f"완료: {base.now()} · 학습 서버 · 모델 학습 GPU0 · 평가 후처리 CPU", "",
        f"**사용자가 지정한 R0–R4 × 3 seed, 총 15회만 비교했다. Validation donor Macro AUROC 점추정 1위는 {best}"
        f"({top.auroc_ovr_macro_mean:.4f} ± {top.auroc_ovr_macro_std:.4f})다.** "
        "이 순위는 validation 기준이며 test 점수로 조건을 선택하지 않는다. 구간과 seed 간 재현성을 함께 보며, "
        "점추정 1위를 검증된 우월성으로 해석하지 않는다.", "",
        "## 비교 질문과 공통 모델", "",
        "질환 설명은 이름만 조건으로 고정하고, 외부 MAP-KG 유전자 관계와 학습 RNA에서 추정한 공발현 관계의 "
        "추가 효과를 비교했다. R0는 E1의 GG·DG 관계 loss가 모두 없고, R1은 DG만 사용한다. "
        "R2–R4는 동일한 GG 유전자 쌍 예산을 사용한다. 중복 endpoint는 한 번만 표본화하고 두 출처의 근거는 보존한다.", "",
        _table(graph_table, ["arm", "description", "gg_edges", "dg_edges"] +
               [name for name in ("connected_genes", "isolated_genes") if name in graph_table],
               {"arm": "조건", "description": "관계 구성", "gg_edges": "고유 GG 쌍", "dg_edges": "DG 연결",
                "connected_genes": "GG 연결 유전자", "isolated_genes": "GG 고립 유전자"}), "",
        "모든 관계 가중치는 1이며 GG 관계 설명은 같은 일반 문장이다. MAP 신뢰도와 Pearson 상관계수를 "
        "다른 척도 그대로 섞지 않았다. BioBERT 원래 특징과 SysVI는 고정하고, 조건·seed마다 E1과 E2를 새로 학습했다. "
        "현재 E1에는 GNN 이웃 메시지 전달이 없다. 그래프는 관계 대조학습 쌍으로 사용한다.", "",
        "![그림 1. 분석 파이프라인](" + figures["pipeline"] + ")", "",
        "E1 1,000 update와 E2 2,580 update, 동일한 donor bag 추출 순서를 유지한다. "
        "GG 연결이 있는 조건의 총 GG 추출 예산과 loss 계수를 맞춘다. R0·R1에서 없는 GG 항은 0으로 두고 "
        "그 예산을 다른 loss에 재분배하지 않는다. 최종 E2 checkpoint는 validation macro donor/class CE로 고른다.", "",
        "## 데이터와 평가 단위", "",
        f"기존 세 사후 뇌 자료의 {len(metadata):,}세포·{metadata.donor_id.nunique()} donor를 동일하게 사용한다. "
        "혼합 진단 donor 3명 제외 정책과 기존 분할을 유지한다. 독립 평가 단위는 세포 수가 아니라 donor다.", "",
        _table(counts, ["model_split", *base.CLASSES]), "",
        "공발현 연결은 학습 donor의 raw RNA에서만 구성했다. 연결 생성·유전자 필터·상관 선택에 validation/test 발현량이나 "
        "진단 라벨을 사용하지 않았다. 다만 E1이 이 연결을 사용하면 환자 RNA에서 유래한 관계를 사용하는 것이므로 "
        "기존의 외부 지식만 사용하는 E1과 구분한다.", "",
        "**SysVI는 원래 96 donor 전체에서 적합한 고정 표현을 재사용한다.** 현재 test donor도 이전 분석에서 이미 평가했다. "
        "따라서 이번 비교는 같은 통합 표현과 재사용 cohort에서의 탐색 비교이며, 전처리부터 분리된 독립 확증 검증이 아니다.", "",
        "## Validation 기준 조건 순위", "",
        _table(ranking, ["validation_point_rank", "arm", "auroc_ovr_macro_mean", "auroc_ovr_macro_std",
                        "asd_vs_control_auroc_mean", "balanced_accuracy_mean", "macro_f1_mean"]), "",
        "3분류 Macro AUROC는 Control·ASD·Dup15q 각각의 one-vs-rest AUROC를 같은 비중으로 평균한다. "
        "ASD vs Control은 두 진단만 선택하고 P(ASD)/(P(ASD)+P(Control))로 계산한 추가 평가다. "
        "새 이진 분류기를 학습한 값이 아니다. 세 seed는 같은 donor를 재사용하며 독립 cohort 세 개가 아니다.", "",
        "![그림 2. Validation 성능](" + figures["metrics_val"] + ")", "",
        "막대는 seed 평균, 오차막대는 seed 표준편차, 점은 각 seed다. 설명이나 연결을 추가하는 후속 실험은 "
        "이번 승인 범위에 포함하지 않았으며 이 보고서가 추가 학습을 시작하지 않는다.", "",
        "## Test cohort의 탐색적 결과", "",
        _table(summary.loc[summary.split.eq("test")], ["arm", "auroc_ovr_macro_mean", "auroc_ovr_macro_std",
                "asd_vs_control_auroc_mean", "dup15q_vs_control_auroc_mean", "balanced_accuracy_mean",
                "macro_f1_mean", "control_recall_mean"]), "",
        "![그림 3. Test 성능](" + figures["metrics_test"] + ")", "",
        "Test Macro AUROC가 높아도 ASD와 대조군의 구분이 좋아졌는지 별도로 확인해야 한다. "
        "Dup15q 평가 donor가 적고 진단과 연구 출처가 연관되어 있어, 전체 평균 상승을 질환 기전 학습의 증거로 단정하지 않는다.", "",
        "![그림 4. 질환별 Control 대비 AUROC](" + figures["binary"] + ")", "",
        "![그림 5. Primary seed 혼동행렬](" + figures["confusion"] + ")", "",
        "혼동행렬의 숫자는 donor 수이며 색은 실제 진단별 비율이다. Control recall도 함께 확인한다.", "",
        "## 사전 고정 대조와 불확실성", "",
        "대조는 R1−R0, R2−R1, R3−R1, R4−R2, R4−R3의 다섯 개다. 진단별 donor 수를 유지해 "
        "donor를 대응 재추출하고, 모든 조건과 seed에 같은 추출을 사용했다. 값은 seed별 지표 차이의 평균이다. "
        "구간은 완료된 모델과 현재 cohort에 조건부인 개별 95% bootstrap 구간이며, 동시 구간이나 새 학습의 불확실성이 아니다.", "",
        "![그림 6. 대응 AUROC 차이](" + figures["intervals"] + ")", "",
        _table(intervals.loc[intervals.metric.eq("auroc_ovr_macro")],
               ["split", "candidate", "baseline", "difference", "ci_lower_95", "ci_upper_95"]), "",
        "Primary seed의 동일 donor 정답/오답에 대한 exact McNemar 검정도 각 split의 다섯 대조에서 BH-FDR로 보정했다. "
        "**이 p/q는 AUROC 차이의 검정값이 아니다.** Test 검정도 재사용 cohort의 탐색적 수치로 해석한다.", "",
        _table(formal, ["split", "candidate", "baseline", "baseline_only_correct", "candidate_only_correct",
                       "p_exact_mcnemar", "q_BH"]), ""]
    if source_only:
        source = pd.DataFrame(source_only).drop_duplicates(subset=["split", *base.METRICS], keep="first")
        chunks += ["## 연구 출처만 사용하는 참고 분류", "",
            "Donor의 연구 출처별 세포 비율만으로 진단을 분류한 참고 결과다. 출처만으로도 점수가 높으면 "
            "질환 신호와 연구 차이를 분리하기 어렵다. 이 결과 자체는 정보 누출이나 모델의 출처 의존을 입증하지 않는다.", "",
            _table(source, ["split", "auroc_ovr_macro", "balanced_accuracy", "macro_f1", "control_recall"]), ""]
    if "knn" in figures:
        chunks += ["## 세포 유형과 embedding", "",
            "![그림 7. 다른 donor 이웃의 kNN 순도](" + figures["knn"] + ")", "",
            "Primary seed의 동일한 test 세포를 query·reference로 사용하고 같은 donor의 이웃은 제외했다. "
            "순도는 donor별 평균을 같은 비중으로 요약한다. 유형 보존이 높아도 질환 구분이 좋아졌다는 뜻은 아니다.", ""]
    for key, label in (("diagnosis", "진단"), ("broad_cell_type", "세포 유형"), ("dataset", "연구 출처")):
        if f"umap_{key}" in figures:
            chunks += [f"![UMAP. {label}]({figures['umap_' + key]})", "",
                f"{label} UMAP은 모든 조건에 같은 세포 ID 패널을 사용하고 조건별로 독립 적합했다. "
                "모든 분할을 포함한 기술적 시각화이며, 서로 다른 패널의 좌표·거리값을 직접 비교하지 않는다.", ""]
    if "training" in figures:
        chunks += ["![학습·검증 곡선](" + figures["training"] + ")", "",
            "왼쪽은 E2 학습 loss의 이동 평균, 오른쪽은 전체 validation 세포에서 계산한 macro donor/class CE다.", ""]
    chunks += ["## 해석 범위와 재현 위치", "",
        "이번 결과는 정해진 학습 예산에서 연결 구성을 비교한다. 연결 수를 맞춰도 연결된 유전자의 범위나 degree 분포까지 "
        "같아지는 것은 아니다. 큰 그래프의 개별 연결 노출량과 학습 표본화 근거도 원 실행 기록에서 확인해야 한다. "
        "공발현은 RNA의 공변화이며 물리적 결합·직접 조절·인과관계를 입증하지 않는다.", "",
        "연결량 sweep, 관계 유형별 제거, 가중치·설명·재배선 대조는 **이번 실행에서 수행하지 않았다**. "
        "현재 조건만으로 특정 관계 문장의 의미나 개별 유형이 기여했다고 결론내리지 않는다.", "",
        f"- 모델 위치: `{Path(report).parents[1]}`",
        "- 원 지표: [metrics.tsv](tables/metrics.tsv) · [seed_summary.tsv](tables/seed_summary.tsv)",
        "- Validation 순위: [validation_ranking.tsv](tables/validation_ranking.tsv)",
        "- 대응 비교: [paired_intervals.tsv](tables/paired_intervals.tsv) · [formal_tests.tsv](tables/formal_tests.tsv)",
        "- 그래프 구성: [graph_inventory.tsv](tables/graph_inventory.tsv)",
        "- 입력·출력 해시: [report_manifest.json](report_manifest.json)",
        "- 최종 검증: [final_verification.json](final_verification.json)", ""]
    (report / "report.md").write_text("\n".join(chunks))


def evaluate(root, settings, run_manifest_path=None, progress=None):
    root = Path(root).resolve()
    settings = dict(settings)
    base.require(root.name == "v4", "This evaluator belongs to v4")
    base.require(tuple(settings["arms"]) == ARMS and len(settings["seeds"]) == 3
                 and len(set(settings["seeds"])) == 3, "Exactly R0--R4 and three distinct seeds are authorized")
    base.require(int(settings["primary_seed"]) in list(map(int, settings["seeds"])), "Primary seed absent")
    output = base.resolve(root, settings["output"])
    report = base.resolve(root, settings["report"])
    base.require(report.resolve().is_relative_to(root), "Report writes must stay inside v4")
    run_manifest_path = Path(run_manifest_path) if run_manifest_path else output / "training_runs.json"
    run_manifest = base.read_json(run_manifest_path)
    base.require(run_manifest.get("complete") is True, "All fifteen training runs must finish before reporting")
    expected = {(arm, int(seed)) for arm in ARMS for seed in settings["seeds"]}
    run_paths = {}
    for row in run_manifest["runs"]:
        key = (row["arm"], int(row["seed"]))
        base.require(key not in run_paths, "Duplicate training run")
        path = base.resolve(root, row["path"]).resolve()
        base.require(path.is_relative_to(output.resolve()), "Edge-screen runs must belong to this output directory")
        run_paths[key] = path
    base.require(set(run_paths) == expected and len(run_paths) == 15,
                 "Only the fifteen R0--R4 runs are accepted")
    for directory in (report, report / "figures", report / "tables"):
        directory.mkdir(parents=True, exist_ok=True)
    base.atomic_json(report / "final_verification.json", {"complete": False, "stage": "evaluating", "started_KST": base.now()})
    metadata_path = base.resolve(root, settings.get("metadata_path", settings.get("source_metadata",
        "results/disease_text_views_20261202/metadata.tsv")))
    metadata = pd.read_csv(metadata_path, sep="\t", keep_default_na=False, dtype={"cell_id": str, "donor_id": str})
    base.require({"cell_id", "donor_id", "class_index", "model_split", "broad_cell_type"} <= set(metadata),
                 "Incomplete retained-cell metadata")
    base.require(metadata.cell_id.is_unique and metadata.groupby("donor_id").class_index.nunique().max() == 1,
                 "Ambiguous cell or donor diagnoses")
    base.require(metadata.groupby("donor_id").model_split.nunique().max() == 1, "Donor split leakage")
    graphs, graph_manifest, graph_path = graph_inventory(root, settings)
    graphs.to_csv(report / "tables/graph_inventory.tsv", sep="\t", index=False)
    inputs = {str(metadata_path): base.sha(metadata_path), str(run_manifest_path): base.sha(run_manifest_path),
              str(graph_path): base.sha(graph_path), str(Path(__file__)): base.sha(__file__),
              str(Path(base.__file__)): base.sha(base.__file__)}
    predictions = {"val": {}, "test": {}}
    ids = {"val": None, "test": None}
    labels = {"val": None, "test": None}
    rows, source_only = [], []
    for arm in ARMS:
        frames = {"val": [], "test": []}
        for seed in settings["seeds"]:
            folder = run_paths[(arm, int(seed))]
            evaluation_path = folder / "evaluation.json"
            record = base.read_json(evaluation_path)
            base.require(record.get("complete") is True and record.get("test_used_for_selection") is False,
                         "Incomplete training or test-selection contract violated")
            if "updates_completed" in record:
                base.require(int(record["updates_completed"]) == int(settings.get("E2_updates", 2580)),
                             "E2 update budgets differ")
            prior = folder / "prior/prior_manifest.json"
            if prior.exists():
                prior_record = base.read_json(prior)
                base.require(prior_record.get("complete") is True and int(prior_record["updates"]) ==
                    int(settings.get("first_encoder_updates", 1000)), "E1 update budgets differ")
                inputs[str(prior)] = base.sha(prior)
            inputs[str(evaluation_path)] = base.sha(evaluation_path)
            for split in ("val", "test"):
                path = folder / f"{split}_donor_predictions.tsv"
                frame = base.donor_frame(path)
                desired = metadata.loc[metadata.model_split.eq(split), ["donor_id", "class_index"]].drop_duplicates().sort_values("donor_id")
                base.require(frame.donor_id.tolist() == desired.donor_id.tolist() and
                    np.array_equal(frame.class_index, desired.class_index), "Prediction donor population or diagnoses differ")
                metric = extended_metrics(frame)
                rows.append({"arm": arm, "seed": int(seed), "split": split, "donors": metric["donors"],
                             **{name: metric[name] for name in METRICS}})
                frames[split].append(frame)
                inputs[str(path)] = base.sha(path)
                source = record.get("source_only_baseline", {})
                if source.get("available") and split in source.get("splits", {}):
                    source_only.append({"arm": arm, "seed": int(seed), "split": split,
                        **source_metrics(source["splits"][split])})
        for split in ("val", "test"):
            array, ids[split], labels[split] = base.align_predictions(frames[split],
                reference_ids=ids[split], reference_labels=labels[split])
            predictions[split][arm] = array
    metrics = pd.DataFrame(rows)
    summary, ranking = metric_summary(metrics)
    selection = {"criterion": "validation mean of seed-wise donor three-class Macro OVR AUROC",
                 "validation_point_top_arm": ranking.arm.iloc[0], "test_used_for_graph_selection": False,
                 "point_rank_is_not_proven_superiority": True, "extra_training_launched": False}
    base.atomic_json(report / "selection.json", selection)
    intervals, formal = [], []
    primary = list(map(int, settings["seeds"])).index(int(settings["primary_seed"]))
    for split in ("val", "test"):
        counts = base.stratified_bootstrap_counts(labels[split], int(settings.get("bootstrap_replicates", 1999)), 20261202)
        for candidate, baseline in CONTRASTS:
            _progress(progress, "edge_screen_paired_bootstrap", split=split, candidate=candidate, baseline=baseline)
            for row in base.paired_interval(predictions[split][candidate], predictions[split][baseline], labels[split], counts):
                intervals.append({"split": split, "candidate": candidate, "baseline": baseline, **row})
            formal.append({"split": split, "candidate": candidate, "baseline": baseline,
                **base.exact_mcnemar(labels[split], predictions[split][candidate][primary], predictions[split][baseline][primary])})
    intervals = pd.DataFrame(intervals)
    formal = pd.DataFrame(formal)
    formal["q_BH"] = np.nan
    for split, index in formal.groupby("split").groups.items():
        formal.loc[index, "q_BH"] = base.bh_adjust(formal.loc[index, "p_exact_mcnemar"])
    for name, table in (("metrics", metrics), ("seed_summary", summary), ("validation_ranking", ranking),
                        ("paired_intervals", intervals), ("formal_tests", formal)):
        table.to_csv(report / "tables" / f"{name}.tsv", sep="\t", index=False)
    if source_only:
        pd.DataFrame(source_only).to_csv(report / "tables/source_only_baseline.tsv", sep="\t", index=False)
    knn, coordinates, panel = [], {}, metadata.iloc[:0]
    if settings.get("make_geometry", True):
        knn, coordinates, panel = base.geometry(root, settings, metadata, run_paths, None, None, report, progress)
    figures = make_figures(report, settings, metrics, predictions, labels, intervals, run_paths, knn, coordinates, panel)
    render_report(report, settings, metadata, metrics, summary, ranking, graphs, intervals,
                  formal, figures, source_only, selection)
    broken = []
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', (report / "report.md").read_text()):
        if target.startswith(("http:", "https:", "#")) or target in ("report_manifest.json", "final_verification.json"):
            continue
        if not (report / target.split("#")[0]).exists():
            broken.append(target)
    base.require(not broken, f"Broken edge-screen report links: {broken}")
    report_manifest = {"complete": True, "completed_KST": base.now(), "arms": list(ARMS),
        "seeds": list(settings["seeds"]), "completed_training_runs_verified": 15, "input_sha256": inputs,
        "graph_manifest": str(graph_path), "graph_binding": graph_manifest.get("binding"),
        "selection": selection, "figures": figures, "test_donor_ids": ids["test"],
        "val_donor_ids": ids["val"], "output_sha256": base.report_artifact_hashes(report),
        "evaluator_launched_training": False, "test_cohort_previously_inspected": True,
        "SysVI_fit_scope": "all original96 donors; frozen transductive integration reused"}
    report_manifest["output_sha256"]["selection.json"] = base.sha(report / "selection.json")
    base.atomic_json(report / "report_manifest.json", report_manifest)
    result = {"complete": True, "completed_KST": base.now(), "runs_completed": 15, "expected_runs": 15,
        "figures": len(figures), "report": str(report / "report.md"), "report_links_broken": broken,
        "identical_donor_ids_and_labels": True, "validation_ranked": True,
        "validation_point_top_arm": selection["validation_point_top_arm"], "test_used_for_graph_selection": False,
        "evaluator_launched_training": False, "extra_experiments_performed": False,
        "source_data_modified": False, "test_results_exploratory": True}
    base.atomic_json(report / "final_verification.json", result)
    _progress(progress, "edge_screen_report_complete", **result)
    return result


__all__ = ["evaluate", "ARMS", "CONTRASTS", "metric_summary", "graph_inventory"]
