"""Read-only scientific evaluation of the completed three-projector study.

The unit of uncertainty is the donor.  This evaluator never trains a model,
opens raw patient RNA, or changes the older graph/text-view experiments.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from . import reporting as base

NAME = "projector_comparison_20261202"
ARMS = ("simple", "mlp", "gated_residual")
LABELS = {"simple": "A: current projection", "mlp": "B: matched-size MLP",
          "gated_residual": "C: gated residual"}
COUNTS = {"simple": 98688, "mlp": 887441, "gated_residual": 887424}
CONTRASTS = (("gated_residual", "mlp", "primary_structure"),
             ("gated_residual", "simple", "secondary_practical"))
METRICS = (*base.METRICS, "asd_vs_control_auroc", "dup15q_vs_control_auroc")


def _progress(callback, stage, **detail):
    if callback:
        callback(stage, **detail)


def _extended(frame):
    record = base.classification_metrics(frame.class_index,
        frame[[f"probability_{i}" for i in range(3)]])
    record["asd_vs_control_auroc"] = record["disease_vs_control_auc"]["ASD"]
    record["dup15q_vs_control_auroc"] = record["disease_vs_control_auc"]["Dup15q"]
    return record


def metric_summary(metrics):
    """Choose an arm using validation mean AUROC only, never test results."""
    rows = []
    for split in ("val", "test"):
        for arm in ARMS:
            group = metrics.loc[metrics.split.eq(split) & metrics.arm.eq(arm)]
            base.require(len(group) == 3 and group.seed.nunique() == 3,
                         "Exactly three seed metrics per arm/split are required")
            row = dict(split=split, arm=arm, donors=int(group.donors.iloc[0]))
            for name in METRICS:
                row[name + "_mean"] = float(group[name].mean())
                row[name + "_std"] = float(group[name].std(ddof=1))
            rows.append(row)
    summary = pd.DataFrame(rows)
    ranking = summary.loc[summary.split.eq("val")].sort_values(
        ["auroc_ovr_macro_mean", "arm"], ascending=[False, True]).reset_index(drop=True)
    ranking.insert(0, "validation_point_rank", np.arange(1, len(ranking) + 1))
    return summary, ranking


def _verified_outputs(folder, record, inputs, field):
    outputs = record.get(field, {})
    base.require(bool(outputs), f"Missing recorded output hashes: {folder}")
    for name, value in outputs.items():
        path = (folder / name).resolve()
        base.require(path.is_relative_to(folder.resolve()), "Output hash path escapes run directory")
        expected = value.get("sha256") if isinstance(value, dict) else value
        base.require(isinstance(expected, str) and len(expected) == 64,
                     f"Missing output SHA256: {path}")
        base.require(path.is_file() and base.sha(path) == expected,
                     f"Completed model output changed: {path}")
        inputs[str(path)] = expected


def load_runs(root, settings):
    """Reject partial, extra, stale, or hash-mismatched fits before scoring."""
    output = base.resolve(root, settings["output"]).resolve()
    path = output / "training_runs.json"
    manifest = base.read_json(path)
    base.require(manifest.get("complete") is True, "All nine training runs must finish before reporting")
    base.require(tuple(settings["arms"]) == ARMS and len(set(settings["seeds"])) == 3,
                 "Exactly the predeclared three arms and three seeds are required")
    expected = {(arm, int(seed)) for arm in ARMS for seed in settings["seeds"]}
    paths = {}
    for row in manifest["runs"]:
        key = (row["arm"], int(row["seed"]))
        folder = base.resolve(root, row["path"]).resolve()
        base.require(key not in paths and folder.is_relative_to(output), "Duplicate or foreign training run")
        paths[key] = folder
    base.require(set(paths) == expected and len(paths) == 9, "Only the nine predeclared projector runs are accepted")
    inputs = {str(path): base.sha(path)}
    records, parameter_rows = {}, []
    for (arm, seed), folder in paths.items():
        evaluation_path, run_path = folder / "evaluation.json", folder / "run_manifest.json"
        prior_path = folder / "prior/prior_manifest.json"
        evaluation, run, prior = map(base.read_json, (evaluation_path, run_path, prior_path))
        for record in (evaluation, run):
            base.require(record.get("complete") is True and record.get("test_used_for_selection") is False,
                         "Incomplete model or test-selection contract violated")
            base.require(int(record["updates_completed"]) == int(settings.get("E2_updates", 2580)),
                         "E2 update budgets differ")
        base.require(prior.get("complete") is True and
            int(prior["updates"]) == int(settings.get("first_encoder_updates", 1000)),
            "E1 update budgets differ")
        _verified_outputs(folder, run, inputs, "output_files")
        _verified_outputs(folder / "prior", prior, inputs, "outputs_sha256")
        for p in (evaluation_path, run_path, prior_path):
            inputs[str(p)] = base.sha(p)
        params = prior.get("projector_parameters", evaluation.get("projector_parameters"))
        if params is None:
            architecture = prior.get("projector_architecture", prior.get("architecture", {}))
            params = architecture.get("projector_parameters", architecture.get("parameters"))
        base.require(params is not None and int(params) == COUNTS[arm],
                     f"Runtime projector parameter count differs for {arm}")
        parameter_rows.append(dict(arm=arm, seed=seed, projector_parameters=int(params),
            E1_trainable_parameters=prior.get("trainable_parameters", np.nan),
            E2_trainable_parameters=evaluation.get("trainable_parameters", evaluation.get("E2_trainable_parameters", np.nan)),
            run_elapsed_seconds=evaluation.get("run_elapsed_seconds", np.nan),
            E1_elapsed_seconds=prior.get("elapsed_seconds", np.nan),
            peak_cuda_allocated_mib=evaluation.get("peak_cuda_allocated_mib", np.nan),
            best_E2_update=int(evaluation.get("best_update", -1))))
        records[(arm, seed)] = evaluation
    return paths, records, pd.DataFrame(parameter_rows), inputs


def graph_inventory(root, settings):
    path = base.resolve(root, settings.get("graph_assets", "assets/edge_screen_20261202")) / "manifest.json"
    manifest = base.read_json(path)
    base.require(manifest.get("complete") is True, "Fixed graph assets must be complete")
    item = manifest["arms"][settings.get("graph_arm", "R2")]
    base.require(item.get("unit_edge_weights") is True and int(item["gg_edges"]) == 50000
        and int(item["dg_edges"]) == 918, "All projector arms require identical R2 graph inputs")
    for name, expected in manifest.get("outputs_sha256", {}).items():
        base.require(base.sha(path.parent / name) == expected, f"Fixed graph asset changed: {name}")
    return {"graph_arm": settings.get("graph_arm", "R2"),
        **{key: item[key] for key in ("gg_edges", "dg_edges", "connected_genes", "isolated_genes")}}, path


def _source_metrics(record):
    values = {name: float(record[name]) for name in base.METRICS if name != "control_recall"}
    cm = np.asarray(record["confusion_matrix"])
    values["control_recall"] = float(cm[0, 0] / cm[0].sum())
    return values


def read_baseline_reproduction(report, inputs=None):
    """Include the optional read-only A/R2 audit only after it is complete."""
    report = Path(report)
    table = report / "tables/baseline_reproduction.tsv"
    candidates = (report / "tables/baseline_reproduction.json", report / "baseline_reproduction.json")
    manifest_path = next((path for path in candidates if path.exists()), None)
    if not table.exists() and manifest_path is None:
        return None
    base.require(table.is_file() and manifest_path is not None,
                 "Baseline reproduction table/audit must both be complete")
    record = base.read_json(manifest_path)
    base.require(record.get("complete") is True, "Baseline reproduction audit is incomplete")
    frame = pd.read_csv(table, sep="\t")
    required = {"seed", "split", "max_abs_probability_difference", "same_predicted_class_fraction"}
    base.require(required <= set(frame) and len(frame) == 6 and
        not frame.duplicated(["seed", "split"]).any(), "Expected six paired A/R2 baseline comparisons")
    if inputs is not None:
        for path in (table, manifest_path):
            inputs[str(path)] = base.sha(path)
        for name, expected in record.get("input_sha256", {}).items():
            source = Path(name)
            base.require(source.is_file() and base.sha(source) == expected,
                         f"Baseline audit input changed: {source}")
            inputs[str(source)] = expected
    return {"table": frame, "record": record, "table_path": str(table.relative_to(report)),
            "manifest_path": str(manifest_path.relative_to(report))}


def _table(frame, columns):
    result = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            if isinstance(value, (float, np.floating)):
                value = (f"{value:.3e}" if column == "max_abs_probability_difference" else f"{value:.4f}") if np.isfinite(value) else "—"
            cells.append(str(value).replace("|", "\\|"))
        result.append("| " + " | ".join(cells) + " |")
    return "\n".join(result)


def make_figures(report, settings, metrics, predictions, labels, intervals, knn,
                 coordinates, panel, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from sklearn.metrics import confusion_matrix
    colors = ("#91a9b6", "#d49a34", "#158a91")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                        "pdf.fonttype": 42, "savefig.facecolor": "white"})
    figures = {}

    def save(fig, name):
        for extension in ("png", "pdf", "svg"):
            fig.savefig(report / "figures" / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)
        figures[name] = f"figures/{name}.png"

    fig, ax = plt.subplots(figsize=(14, 4.5)); ax.axis("off"); ax.set(xlim=(0, 1), ylim=(0, 1))
    boxes = [(0.02, "Same fixed inputs", "BioBERT masked-mean features\nR2: 50k GG + 918 DG\nSame disease names; no GNN"),
             (.27, "Only projector changes", "A: current Linear / LN / GELU\nB: size-matched two-layer MLP\nC: gated residual projector"),
             (.52, "Fresh E1 and E2", "1,000 E1 + 2,580 E2 updates\nFrozen H/P; new RNA readout\nSame SysVI30 and donor split"),
             (.77, "Paired donor evaluation", "3 paired seeds; 9 pipelines\nC-B: primary; C-A: secondary\nVal selection; test exploratory")]
    for i, (x, title, body) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((x, .35), .20, .43, boxstyle="round,pad=.012",
            facecolor="#edf5f6", edgecolor="#297b88"))
        ax.text(x + .10, .70, title, ha="center", weight="bold", fontsize=10)
        ax.text(x + .10, .52, body, ha="center", va="center", fontsize=8, linespacing=1.7)
        if i < 3:
            ax.add_patch(FancyArrowPatch((x + .215, .55), (boxes[i + 1][0] - .016, .55),
                arrowstyle="-|>", mutation_scale=14, color="#496c78"))
    ax.text(.02, .95, "Projector-only comparison: all output dimensions fixed at 128", weight="bold", fontsize=16)
    ax.text(.02, .17, "93 retained donors / 69,740 cells / 30,031 genes; original SysVI96 held fixed.")
    ax.text(.02, .07, "Attribute/relation projectors, relation conditioner, reconstruction loss and E2 stay unchanged.", fontsize=9)
    save(fig, "pipeline")

    plotted = ("auroc_ovr_macro", "macro_f1", "asd_vs_control_auroc", "control_recall", "balanced_accuracy")
    fig, axes = plt.subplots(2, len(plotted), figsize=(18, 7), constrained_layout=True)
    for row, split in enumerate(("val", "test")):
        frame = metrics.loc[metrics.split.eq(split)]
        for column, name in enumerate(plotted):
            ax = axes[row, column]
            for i, arm in enumerate(ARMS):
                values = frame.loc[frame.arm.eq(arm), name].to_numpy()
                ax.bar(i, values.mean(), yerr=values.std(ddof=1), capsize=4, width=.6, color=colors[i])
                ax.scatter(i + np.linspace(-.12, .12, len(values)), values, s=18, color="#17374c", zorder=3)
            ax.set(ylim=(0, 1), xticks=range(3), xticklabels=("A", "B", "C"), title=f"{split}: {name}")
            if "auroc" in name:
                ax.axhline(.5, color="gray", lw=.8, ls="--")
    save(fig, "classification_metrics")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, split in zip(axes, ("val", "test")):
        subset = intervals.loc[intervals.split.eq(split) & intervals.metric.eq("auroc_ovr_macro")]
        for i, row in enumerate(subset.itertuples()):
            ax.plot([row.ci_lower_95, row.ci_upper_95], [i, i], color="#158a91", lw=2)
            ax.scatter(row.difference, i, color="#17374c", zorder=3)
        ax.axvline(0, color="gray", ls="--")
        ax.set(title=split, yticks=range(len(subset)), yticklabels=("C - B (primary)", "C - A (secondary)"),
            xlabel="Mean-seed Macro AUROC difference; paired donor 95% interval")
        ax.invert_yaxis()
    save(fig, "paired_auroc_intervals")

    primary = list(map(int, settings["seeds"])).index(int(settings["primary_seed"]))
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    for i, split in enumerate(("val", "test")):
        for j, arm in enumerate(ARMS):
            cm = confusion_matrix(labels[split], predictions[split][arm][primary].argmax(1), labels=range(3))
            ax = axes[i, j]; ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, str(cm[a, b]), ha="center", va="center")
            ax.set(title=f"{split}: {LABELS[arm]}", xticks=range(3), yticks=range(3),
                xticklabels=base.CLASSES, yticklabels=base.CLASSES, xlabel="Predicted", ylabel="Diagnosis")
    save(fig, "confusion_matrices")

    if knn:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(len(knn)), [x["donor_mean_cell_type_purity"] for x in knn], color=colors)
        ax.set(ylim=(0, 1), xticks=range(len(knn)), xticklabels=[LABELS[x["arm"]] for x in knn],
            ylabel=f"Other-donor cell-type purity, k={settings.get('knn_k', 30)}")
        save(fig, "knn_cell_type_purity")

    for key in ("diagnosis", "broad_cell_type", "dataset"):
        if not coordinates or key not in panel:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        order = np.random.default_rng(0).permutation(len(panel))
        categories = sorted(panel[key].astype(str).unique())
        for ax, arm in zip(axes, ARMS):
            xy = coordinates[arm]
            for i, category in enumerate(categories):
                pick = order[panel[key].astype(str).to_numpy()[order] == category]
                ax.scatter(xy[pick, 0], xy[pick, 1], s=2, alpha=.55, linewidths=0,
                    color=plt.get_cmap("tab10")(i % 10), label=category, rasterized=True)
            ax.set(title=LABELS[arm], xticks=[], yticks=[])
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="lower center", ncol=min(5, len(categories)), markerscale=4)
        fig.tight_layout(rect=(0, .08, 1, 1)); save(fig, f"umap_{key}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for arm in ARMS:
        folder = paths[(arm, int(settings["primary_seed"]))]
        e1 = pd.read_csv(folder / "prior/training.tsv", sep="\t")
        update = "update" if "update" in e1 else "step"
        axes[0].plot(e1[update], e1.loss.rolling(25, min_periods=1).mean(), label=LABELS[arm])
        e2 = pd.read_csv(folder / "training.tsv", sep="\t")
        axes[1].plot(e2["update"], e2.loss.rolling(100, min_periods=1).mean(), label=LABELS[arm])
        history = pd.DataFrame(base.read_json(folder / "validation_history.json"))
        axes[2].plot(history["update"], history.macro_donor_class_ce, marker=".", label=LABELS[arm])
    axes[0].set(xlabel="E1 update", ylabel="Prior loss (25-update mean)")
    axes[1].set(xlabel="E2 update", ylabel="CE + 0.1 SupCon (100-update mean)")
    axes[2].set(xlabel="E2 update", ylabel="Validation macro donor/class CE")
    axes[2].legend(fontsize=8); save(fig, "training_validation_curves")
    return figures


def render_report(report, settings, metadata, summary, ranking, parameters, graph,
                  intervals, formal, figures, knn, source_only, baseline_audit=None):
    best = str(ranking.arm.iloc[0])
    test = summary.loc[summary.split.eq("test")].copy()
    donors = metadata[["donor_id", "class_index", "model_split"]].drop_duplicates()
    population = donors.groupby(["model_split", "class_index"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    population.columns = [base.CLASSES[int(c)] for c in population.columns]
    population = population.reset_index()
    contrast = intervals.loc[intervals.split.eq("test") & intervals.metric.eq("auroc_ovr_macro")]
    primary = contrast.loc[contrast.family.eq("primary_structure")].iloc[0]
    secondary = contrast.loc[contrast.family.eq("secondary_practical")].iloc[0]
    decision = ("현재 test에서 C의 구조상 이득을 확정하기 어렵다." if primary.ci_lower_95 <= 0 <= primary.ci_upper_95 else
        "개별 구간의 방향은 관찰되지만 재사용 cohort의 탐색 결과이며 외부 검증이 필요하다.")
    lines = ["# v4 · Projector 구조 비교", "",
        f"완료: {base.now()} · 학습 서버 · 물리 GPU{settings.get('physical_gpu', 1)} · 평가 후처리 CPU", "",
        f"**A(기존 projection)·B(동일 규모 MLP)·C(gated residual)를 각 세 seed에서 새로 학습했다. Validation 평균 Macro AUROC의 점추정 상위 조건은 `{best}`다.**", "",
        f"주 비교 C−B의 test 평균 Macro AUROC 차이는 **{primary.difference:+.4f}**, 대응 donor 95% 구간은 "
        f"**[{primary.ci_lower_95:+.4f}, {primary.ci_upper_95:+.4f}]**다. {decision}", "",
        "## 비교한 구조와 고정한 조건", "",
        "| 조건 | 주 projector 구조 | 학습 파라미터 수 | 질문 |", "|---|---|---:|---|",
        "| A · simple | Linear768→128 → LN128 → GELU | 98,688 | 현재 기준 성능 |",
        "| B · mlp | Linear768→987 → LN987 → GELU → Dropout0.1 → Linear987→128 | 887,441 | 용량을 늘린 일반 MLP |",
        "| C · gated_residual | MLP768→768→128 + 선형768→128 + sigmoid gate768→128 | 887,424 | 비슷한 용량에서 gated residual 구조의 기여 |", "",
        "C의 출력은 `g(x)×F(x)+(1−g(x))×R(x)`다. B와 C의 projector 파라미터 수 차이는 17개다. "
        "MAP-KG의 ResidualProjector 구조를 출력128로 적용했으며, 공식 설정의 출력1024·BioBERT 부분 미세조정을 모두 재현한 실험은 아니다. "
        "C−B는 gated residual 설계 전체의 비교로, gate 하나의 독립 효과를 뜻하지 않는다.", "",
        f"세 조건 모두 R2의 GG **{graph['gg_edges']:,}쌍**, DG **{graph['dg_edges']:,}쌍**, unit weight와 같은 관계 설명을 쓴다. "
        "질환명 입력, 고정 BioBERT의 padding 제외 token 평균, 고정 SysVI와 같은 손실을 쓴다. "
        "속성·관계용 별도 projector, 관계 결합 MLP, 복원 decoder는 구조를 동일하게 유지하고 가중치는 각 E1에서 함께 학습한다. "
        "텍스트 특징 복원·속성/GG/DG 대조 손실과 가중치도 유지했다. E1의 공유 유전자·질환 주 projector 구조만 바꿨다. GNN 메시지 전달은 없다.", "",
        "현재 v4 R2의 질환 이름–view 대조 항도 가중치 1로 동일하게 유지했다. `name_only` 조건이므로 이 view에는 긴 질환 설명을 추가하지 않고 "
        "같은 질환명 특징을 사용한다. 전체 E1 loss는 `복원 + 0.1×노드 속성 대조 + GG 관계 대조 + DG 관계 대조 + 1×질환 이름–view 대조`다. "
        "마지막 항은 원래 full-master v3에 없던 v4의 기존 학습 항이며, 이번 세 조건 모두에 공통으로 적용된다.", "",
        f"![그림 1. 비교 파이프라인]({figures['pipeline']})", "",
        "그림 1. 조건·seed마다 E1을 1,000 update 새로 학습해 H/P를 고정하고, RNA logCP10K 가중 평균과 train scaler를 다시 계산했다. "
        "동일한 SysVI30을 결합한 E2를 2,580 update 새로 학습했다. 같은 seed의 GG/DG·속성 표본과 donor bag 순서를 맞춘 총 9개 파이프라인이다.", "",
        "## 데이터와 모델 선택", "",
        _table(population, ["model_split", *base.CLASSES]), "",
        f"Velmeshev2019·Wamsley2024·Perez2025의 사후 뇌 자료에서 {len(metadata):,}세포·{metadata.donor_id.nunique()} donor·30,031유전자를 사용했다. "
        "여기의 Perez2025는 이전 LLM 오가노이드 파일럿과 다르다. 사전 제외한 혼합 진단 donor 세 명과 원래 55/19/19 분할 정책을 유지했다. "
        "한 donor의 모든 유형·영역은 같은 분할에 둔다.", "",
        "표준화는 train donor에서만 적합했다. 각 seed의 checkpoint는 전체 적격 validation donor/type/region 세포의 macro donor/class CE가 가장 낮은 시점으로 선택했다. "
        "그 후 세 seed의 validation Macro AUROC 평균으로 조건을 정렬했다. Test로 checkpoint나 projector를 선택하지 않았다.", "",
        "**SysVI는 원래 96명 전체로 학습된 고정 표현을 재사용한다.** 현재 93 donor의 test도 이전 분석에서 확인한 cohort다. "
        "이 결과는 고정 SysVI 결합 환경의 탐색적 구조 비교이며, 통합 단계부터 분리된 새 donor나 외부 연구에 대한 검증이 아니다. Test Dup15q donor는 2명이다.", "",
        "## 질환 분류", "",
        "Validation 순위:", "",
        _table(ranking, ["validation_point_rank", "arm", "auroc_ovr_macro_mean", "auroc_ovr_macro_std", "macro_f1_mean", "asd_vs_control_auroc_mean"]), "",
        "Test의 탐색적 결과:", "",
        _table(test, ["arm", "auroc_ovr_macro_mean", "auroc_ovr_macro_std", "macro_f1_mean", "balanced_accuracy_mean", "control_recall_mean", "asd_vs_control_auroc_mean", "dup15q_vs_control_auroc_mean"]), "",
        "Macro AUROC는 Control·ASD·Dup15q의 one-vs-rest AUROC를 동일 가중 평균한 값이다. Macro F1과 BA도 진단별 값을 동일 가중한다. "
        "ASD/Dup15q vs Control AUROC는 기존 3분류 확률의 `P(질환)/(P(질환)+P(Control))`로 계산하며 새 이진 분류기는 학습하지 않았다. "
        "각 donor의 확률은 donor×세포 유형×영역 그룹 확률을 동일 가중 평균한다.", "",
        f"![그림 2. 분류 지표]({figures['classification_metrics']})", "",
        "그림 2. 막대와 오차막대는 세 seed의 평균±표준편차, 점은 개별 seed다. AUROC 점선은 0.5다. "
        "seed 반복은 같은 donor를 재사용하므로 독립 cohort 세 개의 재현성을 뜻하지 않는다.", "",
        f"![그림 3. 진단별 혼동행렬]({figures['confusion_matrices']})", "",
        "그림 3. Primary seed의 donor 진단별 정규화 비율과 실제 donor 수다. AUROC와 함께 Control 또는 희소 진단의 분류 실패를 확인한다.", "",
        "## 대응 비교와 불확실성", "",
        _table(intervals.loc[intervals.metric.eq("auroc_ovr_macro")], ["split", "candidate", "baseline", "family", "difference", "ci_lower_95", "ci_upper_95"]), "",
        f"![그림 4. 대응 donor 차이]({figures['paired_auroc_intervals']})", "",
        f"그림 4. 진단별 donor 수를 유지한 {settings.get('bootstrap_replicates', 1999):,}회 bootstrap에서 동일 donor 추출을 모든 조건·seed에 적용했다. "
        "차이의 추정 대상은 seed별 지표 차이의 평균이다. 구간은 완료된 모델과 현재 cohort에 조건부인 개별 95% 구간으로, "
        "다중 비교 동시 구간이나 새 학습·새 cohort의 불확실성을 포함하지 않는다. 주 비교는 C−B, 보조 비교는 C−A다.", "",
        _table(formal, ["split", "candidate", "baseline", "baseline_only_correct", "candidate_only_correct", "p_exact_mcnemar", "q_BH_two_correctness_comparisons"]), "",
        "Exact McNemar는 primary seed에서 donor 정답/오답의 차이를 검정하며, 각 split의 두 사전 대조에 BH를 적용했다. "
        "**이 p/q값은 AUROC 차이의 검정값이 아니다.** Test 검정도 탐색적으로 해석한다.", "",
        "## 세포 유형 보존과 embedding", ""]
    if knn:
        lines += [_table(pd.DataFrame(knn), ["arm", "test_cells", "test_donors", "k", "donor_mean_cell_type_purity"]), "",
            f"![그림 5. 다른 donor 이웃 순도]({figures['knn_cell_type_purity']})", "",
            "그림 5. 같은 전체 test 세포에서 cosine 거리의 이웃을 찾고 같은 donor의 세포를 후보에서 제외했다. "
            "세포별 순도를 donor 안에서 평균한 뒤 donor별 값을 동일 가중했다. 높은 순도만으로 질환 분류 성능을 판정하지 않는다.", ""]
    for key, description in (("diagnosis", "진단"), ("broad_cell_type", "세포 유형"), ("dataset", "연구 출처")):
        name = f"umap_{key}"
        if name in figures:
            lines += [f"![UMAP: {description}]({figures[name]})", ""]
    if any(k.startswith("umap_") for k in figures):
        lines += ["UMAP은 모든 조건에 같은 최대 12,000개 cell ID를 사용하고 각 조건에서 독립 적합했다. "
            "모든 분할을 포함한 기술적 시각화이며 조건 간 축·방향·거리 자체를 직접 비교하지 않는다.", ""]
    lines += [f"![그림 6. 학습·검증 곡선]({figures['training_validation_curves']})", "",
        "그림 6. Primary seed의 E1 손실, E2 CE+0.1 SupCon 손실과 validation CE다. 학습 손실이 낮다는 이유로 test 성능을 확정하지 않는다.", "",
        "## 계산 비용과 출처 진단", "",
        _table(parameters, ["arm", "seed", "projector_parameters", "E1_trainable_parameters", "E2_trainable_parameters", "run_elapsed_seconds", "peak_cuda_allocated_mib", "best_E2_update"]), "",
        "파라미터 수는 저장된 실제 모델 manifest에서 검산했다. A와 B/C는 용량과 dropout 경로가 함께 달라진다. "
        "B와 C는 projector 용량을 거의 맞췄지만 구조가 달라 실제 GPU 시간·메모리까지 같다는 뜻은 아니다.", ""]
    if source_only:
        source = pd.DataFrame(source_only).groupby("split", as_index=False)[list(base.METRICS)].mean()
        lines += [_table(source, ["split", *base.METRICS]), "",
            "위 분류기는 donor의 연구 출처별 세포 비율만 사용한다. 진단과 연구 출처의 연관을 확인하는 진단용 기준이며, "
            "새 projector가 이 점수에 못 미치거나 약간 높다는 사실만으로 생물학적 신호나 누출을 확정하지 않는다. "
            "Source-only는 E2 입력 분기가 아니다.", ""]
    if baseline_audit:
        frame = baseline_audit["table"]
        maximum = float(frame.max_abs_probability_difference.max())
        same_classes = bool(np.allclose(frame.same_predicted_class_fraction.to_numpy(), 1.))
        agreement = "모두 일치했다" if same_classes else "일부 달랐다"
        lines += ["## A 기준조건의 재현 확인", "",
            f"이번에 새로 학습한 A와 기존 GPU1 R2의 같은 seed·donor 예측을 비교했다. "
            f"최대 진단 확률 차이는 **{maximum:.3e}**이며, 예측 진단은 **{agreement}**. "
            "기존 R2 모델을 A 결과로 대신 사용한 것이 아니라 새 학습의 재현성을 검산한 것이다. 같은 cohort의 재실행이므로 외부 검증을 뜻하지 않는다.", "",
            _table(frame, [column for column in ("seed", "split", "donors", "max_abs_probability_difference",
                "same_predicted_class_fraction", "simple_best_update", "reference_best_update") if column in frame]), "",
            f"전체 지식벡터·예측 차이 원표: [baseline_reproduction.tsv]({baseline_audit['table_path']}) · "
            f"입력 해시·검산 기록: [baseline_reproduction.json]({baseline_audit['manifest_path']}).", ""]
    lines += ["## 결론과 후속 판단", "",
        f"현재 validation 기준 점추정 상위 조건은 `{best}`다. C−B의 test AUROC 차이는 {primary.difference:+.4f}, "
        f"C−A의 차이는 {secondary.difference:+.4f}다. {decision} "
        "C가 A보다 좋아도 B와 비슷하면 gated residual 구조보다 용량 증가가 설명할 여지가 있다. "
        "C가 B보다 안정적으로 좋아야 현재 환경에서 해당 구조를 차용할 근거가 생기며, gate 하나의 효과는 고정 gate 대조가 필요하다.", "",
        "본 실험은 projector만의 비교다. Pooler 변경, BioBERT 부분 미세조정, 복원 loss 제거 또는 Transformer 도입의 효과는 검정하지 않았다. "
        "기존 2,061만 세포·14진단 v3와 데이터·E2 입력이 다르므로 절대 점수를 직접 비교하지 않는다.", "",
        "## 결과 위치", "",
        f"- 학습·체크포인트·전체 세포 embedding: `{base.resolve(report.parents[1], settings['output'])}`",
        f"- 보고서·그림·원표: `{report}`",
        "- 지표: [metrics.tsv](tables/metrics.tsv) · [seed_summary.tsv](tables/seed_summary.tsv)",
        "- 대응 차이: [paired_intervals.tsv](tables/paired_intervals.tsv) · [formal_tests.tsv](tables/formal_tests.tsv)",
        "- 구조·비용: [parameter_runtime.tsv](tables/parameter_runtime.tsv)",
        "- 검증: [report_manifest.json](report_manifest.json) · [final_verification.json](final_verification.json)", ""]
    (report / "report.md").write_text("\n".join(lines))


def evaluate(root, settings, progress=None):
    root = Path(root).resolve()
    output, report = base.resolve(root, settings["output"]), base.resolve(root, settings["report"])
    paths, records, parameters, inputs = load_runs(root, settings)
    for directory in (report, report / "figures", report / "tables"):
        directory.mkdir(parents=True, exist_ok=True)
    base.atomic_json(report / "final_verification.json", dict(complete=False, stage="evaluating", started_KST=base.now()))
    metadata_path = base.resolve(root, settings.get("metadata_path", str(output / "metadata.tsv")))
    metadata = pd.read_csv(metadata_path, sep="\t", keep_default_na=False, dtype={"cell_id": str, "donor_id": str})
    base.require(metadata.cell_id.is_unique and metadata.groupby("donor_id").class_index.nunique().max() == 1,
                 "Ambiguous cell IDs or donor diagnoses")
    base.require(metadata.groupby("donor_id").model_split.nunique().max() == 1, "Donor split leakage")
    base.require(len(metadata) == int(settings.get("retained_cells", 69740)) and
        metadata.donor_id.nunique() == int(settings.get("retained_donors", 93)), "Retained cohort changed")
    graph, graph_path = graph_inventory(root, settings)
    inputs.update({str(metadata_path): base.sha(metadata_path), str(graph_path): base.sha(graph_path),
        str(Path(__file__)): base.sha(__file__), str(Path(base.__file__)): base.sha(base.__file__)})
    predictions, ids, labels = {"val": {}, "test": {}}, {"val": None, "test": None}, {"val": None, "test": None}
    rows, source_only = [], []
    for arm in ARMS:
        frames = {"val": [], "test": []}
        for seed in settings["seeds"]:
            folder, record = paths[(arm, int(seed))], records[(arm, int(seed))]
            for split in ("val", "test"):
                path = folder / f"{split}_donor_predictions.tsv"
                frame = base.donor_frame(path)
                wanted = metadata.loc[metadata.model_split.eq(split), ["donor_id", "class_index"]].drop_duplicates().sort_values("donor_id")
                base.require(frame.donor_id.tolist() == wanted.donor_id.tolist() and
                    np.array_equal(frame.class_index, wanted.class_index), "Prediction donor population or diagnoses differ")
                metric = _extended(frame)
                rows.append(dict(arm=arm, seed=int(seed), split=split, donors=metric["donors"],
                    **{name: metric[name] for name in METRICS}))
                frames[split].append(frame); inputs[str(path)] = base.sha(path)
                source = record.get("source_only_baseline", {})
                if source.get("available") and split in source.get("splits", {}):
                    source_only.append(dict(arm=arm, seed=int(seed), split=split,
                        **_source_metrics(source["splits"][split])))
        for split in ("val", "test"):
            array, ids[split], labels[split] = base.align_predictions(frames[split],
                reference_ids=ids[split], reference_labels=labels[split])
            predictions[split][arm] = array
    metrics = pd.DataFrame(rows)
    summary, ranking = metric_summary(metrics)
    selection = dict(criterion="validation mean seed donor three-class Macro OVR AUROC",
        validation_point_top_arm=str(ranking.arm.iloc[0]), test_used_for_projector_selection=False,
        point_rank_is_not_proven_superiority=True, primary_comparison=["gated_residual", "mlp"])
    base.atomic_json(report / "selection.json", selection)
    intervals, formal = [], []
    primary = list(map(int, settings["seeds"])).index(int(settings["primary_seed"]))
    for split in ("val", "test"):
        counts = base.stratified_bootstrap_counts(labels[split], int(settings.get("bootstrap_replicates", 1999)), 20261202)
        for candidate, baseline, family in CONTRASTS:
            _progress(progress, "projector_paired_bootstrap", split=split, candidate=candidate, baseline=baseline)
            intervals += [dict(split=split, candidate=candidate, baseline=baseline, family=family, **row)
                for row in base.paired_interval(predictions[split][candidate], predictions[split][baseline], labels[split], counts)]
            formal.append(dict(split=split, candidate=candidate, baseline=baseline, family=family,
                **base.exact_mcnemar(labels[split], predictions[split][candidate][primary], predictions[split][baseline][primary])))
    intervals, formal = pd.DataFrame(intervals), pd.DataFrame(formal)
    formal["q_BH_two_correctness_comparisons"] = np.nan
    for _, index in formal.groupby("split").groups.items():
        formal.loc[index, "q_BH_two_correctness_comparisons"] = base.bh_adjust(formal.loc[index, "p_exact_mcnemar"])
    for name, frame in (("metrics", metrics), ("seed_summary", summary), ("validation_ranking", ranking),
        ("paired_intervals", intervals), ("formal_tests", formal), ("parameter_runtime", parameters)):
        frame.to_csv(report / "tables" / f"{name}.tsv", sep="\t", index=False)
    pd.DataFrame([graph]).to_csv(report / "tables/graph_inventory.tsv", sep="\t", index=False)
    if source_only:
        pd.DataFrame(source_only).to_csv(report / "tables/source_only_baseline.tsv", sep="\t", index=False)
    knn, coordinates, panel = [], {}, metadata.iloc[:0]
    if settings.get("make_geometry", True):
        knn, coordinates, panel = base.geometry(root, settings, metadata, paths, None, None, report, progress)
    figures = make_figures(report, settings, metrics, predictions, labels, intervals, knn, coordinates, panel, paths)
    baseline_audit = read_baseline_reproduction(report, inputs)
    render_report(report, settings, metadata, summary, ranking, parameters, graph, intervals, formal, figures, knn, source_only, baseline_audit)
    broken = []
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)', (report / "report.md").read_text()):
        if target.startswith(("http:", "https:", "#")) or target in ("report_manifest.json", "final_verification.json"):
            continue
        if not (report / target.split("#")[0]).exists():
            broken.append(target)
    base.require(not broken, f"Broken projector report links: {broken}")
    manifest = dict(complete=True, completed_KST=base.now(), arms=list(ARMS), seeds=list(settings["seeds"]),
        completed_training_runs_verified=9, input_sha256=inputs, selection=selection, figures=figures,
        test_donor_ids=ids["test"], val_donor_ids=ids["val"], output_sha256=base.report_artifact_hashes(report),
        evaluator_launched_training=False, source_data_modified=False, SysVI_fit_scope="all original96 donors; frozen",
        test_cohort_previously_inspected=True, graph_arm="R2", projector_only_comparison=True,
        evaluator_code_path=str(Path(__file__).resolve()), evaluator_code_sha256=base.sha(__file__))
    manifest["output_sha256"]["selection.json"] = base.sha(report / "selection.json")
    if baseline_audit:
        manifest["baseline_reproduction"] = {key: baseline_audit[key] for key in ("table_path", "manifest_path")}
        for key in ("table_path", "manifest_path"):
            path = baseline_audit[key]
            manifest["output_sha256"][path] = base.sha(report / path)
    base.atomic_json(report / "report_manifest.json", manifest)
    result = dict(complete=True, completed_KST=base.now(), runs_completed=9, expected_runs=9,
        figures=len(figures), report=str(report / "report.md"), report_links_broken=broken,
        identical_donor_ids_and_labels=True, validation_point_top_arm=selection["validation_point_top_arm"],
        test_used_for_projector_selection=False, evaluator_launched_training=False,
        source_data_modified=False, test_results_exploratory=True, all_recorded_model_hashes_verified=True)
    base.atomic_json(report / "final_verification.json", result)
    _progress(progress, "projector_report_complete", **result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--config", type=Path, default=root / f"configs/{NAME}.json")
    args = parser.parse_args(argv)
    print(json.dumps(evaluate(args.root, base.read_json(args.config)), ensure_ascii=False, indent=2))
    return 0


__all__ = ["evaluate", "main", "load_runs", "metric_summary", "ARMS", "COUNTS", "CONTRASTS"]
