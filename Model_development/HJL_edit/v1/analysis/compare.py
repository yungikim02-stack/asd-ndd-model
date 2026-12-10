"""Compare the frozen original HJL v0 with the completed HJL v1 run on CPU.

The primary AUROC/AP definition and values are supplied by primary_evaluation.json.
This module never guesses a matching definition or chooses a model checkpoint.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import textwrap
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hjl_v1.clinical_evaluation import evaluate_clinical, paired_donor_bootstrap

COMMON_FIELDS = ("source_h5ad", "source_split", "genes", "expression_mode", "expr_npy", "class_labels",
                 "disease_nodes", "backbone", "seed", "epochs", "batch_size", "d", "d_z", "dropout",
                 "learning_rate", "weight_decay", "mask_ratio", "celltype_weight", "dg_weight",
                 "legacy_risk_anchor_enabled", "diagnosis_classification_loss_enabled",
                 "metadata_condition_tokens", "checkpoint_selection")
OBS_COLUMNS = ("cell_type", "donor", "diagnosis", "fold", "dataset")
SELECTION = "minimum_validation_masked_reconstruction_MSE"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def validate_configurations(baseline, modified):
    for name in COMMON_FIELDS:
        require(name in baseline and name in modified and baseline[name] == modified[name],
                f"Common training configuration differs: {name}")
    require(baseline["checkpoint_selection"] == SELECTION, "Both arms must use minimum validation masked RNA MSE")
    require(not baseline["diagnosis_classification_loss_enabled"], "Patient diagnosis supervision is outside this comparison")
    require(baseline["expr_npy"] is None and baseline["expression_mode"] == "original_raw_counts_full_library_CP10k_log1p",
            "Both arms must use the original raw RNA input")
    require(baseline["gnn_layers"] == 2 and modified["gnn_layers"] == 0, "Expected original v0 R-GCN and projection-only v1")
    require(baseline["prior"] == "both" and modified["prior"] == "projection_only_graph_contrastive", "Unexpected comparison arm")


def validate_observations(baseline, modified, metadata, *, expected_cells=73340, expected_donors=96):
    require(len(baseline) == len(modified) == expected_cells, "The two frozen runs must contain all original cell rows")
    for name in OBS_COLUMNS:
        require(name in baseline and name in modified and name in metadata, f"Missing observation column: {name}")
        require(np.array_equal(baseline[name].to_numpy(), modified[name].to_numpy())
                and np.array_equal(baseline[name].to_numpy(), metadata[name]), f"Cell row or observation code differs: {name}")
    for name in ("age", "sex", "region", "species"):
        if name in modified:
            require(np.allclose(modified[name].to_numpy(), metadata[name], atol=1e-7, rtol=1e-7),
                    f"v1 condition metadata differs from the shared cache: {name}")
    require(baseline.donor.nunique() == expected_donors, "Original donor count differs")
    require(not baseline.groupby("donor").fold.nunique().gt(1).any(), "Donor overlap between partitions")
    require(set(baseline.fold) == {0, 1, 2}, "All original donor partitions are required")
    return {name: {"cells": int(baseline.fold.eq(code).sum()),
                   "donors": int(baseline.loc[baseline.fold.eq(code), "donor"].nunique())}
            for name, code in (("train", 2), ("validation", 1), ("test", 0))}


def validate_checkpoint_selection(metrics, history, settings, training_cells):
    require(metrics.get("complete") is True, "Frozen run is incomplete")
    require(len(history) == settings["epochs"] and [row["epoch"] for row in history] == list(range(1, settings["epochs"] + 1)),
            "Every configured epoch needs an original validation record")
    updates = int(np.ceil(training_cells / settings["batch_size"]))
    require(metrics["total_training_steps"] == updates * settings["epochs"], "Training update budgets differ")
    for row in history:
        require(row["step"] == row["epoch"] * updates, "Epoch validation update count differs")
    mse = np.asarray([row["validation"]["reconstruction_MSE"] for row in history], dtype=float)
    require(np.isfinite(mse).all(), "Validation MSE must be finite")
    selected = history[int(np.argmin(mse))]  # Original strict-less policy keeps the earliest tie.
    require(metrics["selected_epoch"] == selected["epoch"] and metrics["selected_step"] == selected["step"],
            "Checkpoint selection is not the original minimum validation MSE policy")
    for name in ("reconstruction_MSE", "celltype_accuracy"):
        require(np.isclose(metrics["validation"][name], selected["validation"][name], atol=1e-12, rtol=0),
                f"Selected validation metric differs: {name}")
    for split in ("validation", "test"):
        require(np.isfinite(metrics[split]["reconstruction_MSE"]) and metrics[split]["reconstruction_MSE"] >= 0,
                "Invalid reconstruction MSE")
        require(0 <= metrics[split]["celltype_accuracy"] <= 1, "Invalid cell-type accuracy")


def validate_primary(value):
    require(value.get("complete") is True, "Primary evaluation is incomplete")
    require(bool(value.get("primary_definition")), "Primary matching definition must be supplied explicitly")
    require(isinstance(value.get("source_sha256"), dict) and value["source_sha256"], "Primary evaluation needs source hashes")
    for key in ("primary", "main_secondary"):
        metric = value[key]
        require(isinstance(metric.get("label"), str) and metric["label"], f"Missing authoritative {key} label")
        for field in ("baseline_v0", "modified_v1", "delta"):
            require(isinstance(metric.get(field), (int, float)) and np.isfinite(metric[field]), f"Invalid {key}/{field}")
        require(0 <= metric["baseline_v0"] <= 1 and 0 <= metric["modified_v1"] <= 1, "AUROC/AP values must lie in [0,1]")
        require(np.isclose(metric["delta"], metric["modified_v1"] - metric["baseline_v0"], atol=1e-12, rtol=0),
                f"Primary delta must be modified v1 minus frozen v0: {key}")
        low, high = metric.get("ci95_lower"), metric.get("ci95_upper")
        require((low is None) == (high is None), "Both confidence bounds must be supplied together")
        if low is not None:
            require(np.isfinite(low) and np.isfinite(high) and -1 <= low <= high <= 1, "Invalid difference confidence interval")


def validate_contract(v0_root, v1_root):
    roots = {"v0": Path(v0_root).resolve(), "v1": Path(v1_root).resolve()}
    settings = {"v0": read(roots["v0"] / "configs/v0_transformer_raw.json"),
                "v1": read(roots["v1"] / "configs/v1_transformer_raw.json")}
    outputs = {arm: resolve(roots[arm], config["output"]) for arm, config in settings.items()}
    reports = {arm: resolve(roots[arm], config["report"]) for arm, config in settings.items()}
    protocols = {arm: read(path / "protocol.json") for arm, path in outputs.items()}
    validate_configurations(protocols["v0"]["configuration"], protocols["v1"]["configuration"])
    sources = {}
    for arm in roots:
        require(settings[arm] == protocols[arm]["configuration"], f"Run configuration changed since training: {arm}")
        require(protocols[arm].get("smoke_steps") == 0, "Smoke results cannot enter the final comparison")
        for relative, digest in protocols[arm]["source_code_sha256"].items():
            path = roots[arm] / relative
            require(sha(path) == digest, f"Scientific training source changed: {path}")
        sources[str(outputs[arm] / "protocol.json")] = sha(outputs[arm] / "protocol.json")
        sources[str(outputs[arm] / "best.pt")] = sha(outputs[arm] / "best.pt")
    require(protocols["v0"]["source_h5ad"] == protocols["v1"]["source_h5ad"], "Original H5AD source identities differ")
    source = Path(settings["v0"]["source_h5ad"])
    identity = protocols["v0"]["source_h5ad"]
    require(str(source) == identity["path"] and source.stat().st_size == identity["bytes"]
            and source.stat().st_mtime_ns == identity["mtime_ns"], "Original H5AD source identity changed")
    split_sha = sha(settings["v0"]["source_split"])
    require(protocols["v0"]["source_split_sha256"] == protocols["v1"]["source_split_sha256"] == split_sha,
            "Original donor split SHA differs")
    sources[str(Path(settings["v0"]["source_split"]))] = split_sha
    knowledge_sha = [sha(resolve(roots[arm], settings[arm]["knowledge"])) for arm in roots]
    require(knowledge_sha[0] == knowledge_sha[1] == protocols["v0"]["knowledge_sha256"] == protocols["v1"]["knowledge_sha256"],
            "The external graph/text knowledge assets differ")
    cache = Path(settings["v1"]["data_cache"])
    manifest = read(cache / "manifest.json")
    require(manifest.get("complete") is True, "Original local cache must be complete")
    require(sha(cache / "manifest.json") == protocols["v1"]["data_cache_manifest_sha256"], "Shared cache manifest changed")
    for name in ("metadata.npz", "genes.json", "names.json"):
        require(sha(cache / name) == manifest["files"][name]["sha256"], f"Cached metadata changed: {name}")
        sources[str(cache / name)] = sha(cache / name)
    names = read(cache / "names.json")
    with np.load(cache / "metadata.npz", allow_pickle=False) as archive:
        metadata = {name: archive[name] for name in archive.files}
    genes = read(cache / "genes.json")
    original_genes = [line.strip() for line in Path(settings["v0"]["genes"]).read_text().splitlines() if line.strip()]
    require(genes == original_genes == read(outputs["v1"] / "genes.json") and len(genes) == 3000 and len(set(genes)) == 3000,
            "The exact original 3,000-gene order must be preserved")
    for arm in roots:
        with np.load(resolve(roots[arm], settings[arm]["knowledge"]), allow_pickle=False) as archive:
            require(archive["genes"].astype(str).tolist() == genes, f"Knowledge gene order differs: {arm}")
        require(read(reports[arm] / "data_manifest.json")["names"] == names, f"Observation category vocabularies differ: {arm}")
    observations = {arm: pd.read_csv(path / "obs.tsv", sep="\t") for arm, path in outputs.items()}
    partitions = validate_observations(observations["v0"], observations["v1"], metadata)
    metrics = {arm: read(path / "metrics.json") for arm, path in outputs.items()}
    histories = {arm: [json.loads(line) for line in (path / "epochs.jsonl").read_text().splitlines() if line.strip()]
                 for arm, path in outputs.items()}
    runtime = {arm: read(path / "gpu_runtime.json") for arm, path in reports.items()}
    for name in ("amp_dtype", "torch_version", "numpy_version"):
        require(runtime["v0"][name] == runtime["v1"][name], f"Numeric training configuration differs: {name}")
    for arm in roots:
        require(metrics[arm]["cells"] == 73340 and metrics[arm]["genes"] == 3000, f"Final dimensions differ: {arm}")
        validate_checkpoint_selection(metrics[arm], histories[arm], settings[arm], partitions["train"]["cells"])
        for split in ("validation", "test"):
            require(metrics[arm][split]["cells"] == partitions[split]["cells"], f"Evaluation cell count differs: {arm}/{split}")
        for name in ("metrics.json", "epochs.jsonl", "obs.tsv", "embeddings.npy"):
            sources[str(outputs[arm] / name)] = sha(outputs[arm] / name)
        sources[str(resolve(roots[arm], settings[arm]["knowledge"]))] = knowledge_sha[0]
    data = SimpleNamespace(names=names, **{name: value for name, value in metadata.items() if name != "fold"})
    return dict(roots=roots, settings=settings, outputs=outputs, reports=reports, protocols=protocols,
                metrics=metrics, histories=histories, runtime=runtime, partitions=partitions,
                data=data, fold=metadata["fold"], source_sha256=sources,
                architectures={arm: read(path / "architecture.json") for arm, path in reports.items()})


def _ci(metric):
    return "—" if metric.get("ci95_lower") is None else f"[{metric['ci95_lower']:+.4f}, {metric['ci95_upper']:+.4f}]"


def _label(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def make_figures(folder, comparison, histories):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ("NanumGothic", "Noto Sans CJK JP", "Noto Sans CJK KR", "Malgun Gothic") if name in available), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 10})
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    for arm, label, color in (("v0", "Frozen v0", "#54728d"), ("v1", "Projection + MAP graph v1", "#c27a28")):
        rows = histories[arm]
        x = [row["epoch"] for row in rows]
        axes[0].plot(x, [row["validation"]["reconstruction_MSE"] for row in rows], "o-", color=color, label=label)
        axes[1].plot(x, [100 * row["validation"]["celltype_accuracy"] for row in rows], "o-", color=color, label=label)
    for axis, title, ylabel in zip(axes, ("Validation masked RNA reconstruction", "Validation cell-type classification"), ("MSE (lower is better)", "Accuracy (%)")):
        axis.set(title=title, xlabel="Epoch", ylabel=ylabel)
        axis.grid(alpha=.2)
        axis.legend(frameon=False)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"learning_curves.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    endpoints = [comparison["primary"], comparison["main_secondary"]]
    labels = ["\n".join(textwrap.wrap(metric["label"], 26)) for metric in endpoints]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(2)
    for offset, key, label, color in ((-.1, "baseline_v0", "Frozen v0", "#54728d"), (.1, "modified_v1", "v1", "#c27a28")):
        values = [metric[key] for metric in endpoints]
        axes[0].plot(x + offset, values, "o", markersize=9, color=color, label=label)
        for pos, val in zip(x + offset, values):
            axes[0].annotate(f"{val:.4f}", (pos, val), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9)
    axes[0].set(xticks=x, xticklabels=labels, ylim=(-.03, 1.12), ylabel="Point estimate", title="Prespecified primary and main secondary")
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color="#6a6a6a", linewidth=1)
    for pos, metric in enumerate(endpoints):
        axes[1].plot(pos, metric["delta"], "o", color="#3b7357", markersize=8)
        if metric.get("ci95_lower") is not None:
            axes[1].vlines(pos, metric["ci95_lower"], metric["ci95_upper"], color="#3b7357", linewidth=2)
            axes[1].hlines([metric["ci95_lower"], metric["ci95_upper"]], pos - .07, pos + .07, color="#3b7357")
    axes[1].set(xticks=x, xticklabels=labels, ylabel="v1 minus frozen v0", title="Difference; supplied 95% intervals")
    axes[1].set_xlim(-.5, 1.5)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"primary_AUROC_AP_comparison.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_report(comparison):
    primary, secondary = comparison["primary"], comparison["main_secondary"]
    training = comparison["training"]
    clinical = comparison["supplemental"]["clinical"]
    bootstrap_count = next(iter(clinical["bootstrap"].values()))["valid_repetitions"]
    definition = comparison["primary_definition"]
    if isinstance(definition, dict):
        definition = "\n".join(f"- **{_label(key)}**: {_label(value)}" for key, value in definition.items())
    interval = _ci(primary)
    if primary.get("ci95_lower") is None:
        interpretation = "변화량의 구간은 제공되지 않았으므로 점추정만 기술했다."
    elif primary["ci95_lower"] <= 0 <= primary["ci95_upper"]:
        interpretation = "변화량 구간이 0을 포함한다. 현재 표본만으로 개선 방향이 안정적으로 확인됐다고 판단하기 어렵다."
    else:
        interpretation = "구간과 점추정은 아래에 명시한 고정 모델·평가 정책의 범위에서 해석한다."
    rows = ["# HJL v0와 R-GCN 제거 v1 비교 결과", "",
            f"주 지표 **{_label(primary['label'])}**는 기존 동결 v0 **{primary['baseline_v0']:.4f}**, v1 **{primary['modified_v1']:.4f}**다. "
            f"변화량 v1−v0는 **{primary['delta']:+.4f}**, 95% 구간은 **{interval}**다. {interpretation}", "",
            "## 실험 목적과 공통 조건", "",
            "기존 v0의 원래 최선 checkpoint를 고정하고, R-GCN을 제거한 v1을 같은 입력·도너 분할·학습량으로 학습해 비교했다. "
            "v1은 그래프를 메시지 전달에 쓰지 않고 GG·DG 대조 손실에 사용한다. 변경은 R-GCN 제거와 GG/DG 손실 변경을 함께 포함하므로 R-GCN 하나의 효과로 해석하지 않는다.", "",
            "| 항목 | 동결 v0 | v1 |", "| --- | --- | --- |",
            f"| 입력 | 원본 raw RNA 73,340세포·3,000유전자·96도너 | 동일 |",
            "| 세포 모델 | Transformer 4층·128차원, 세포 표현 64차원 | 동일 |",
            "| 조건 토큰 | 나이·성별·영역·종·데이터셋 | 동일 |",
            "| 유전자 prior | 텍스트 투영 + R-GCN 2층 | 텍스트 투영, GNN 0층 |",
            "| 그래프 학습 | 질환 query와 전체 유전자 key의 DG 손실 | GG·DG별 MAP 방식의 배치 대조 손실 |",
            f"| 학습량 | seed {training['seed']}, {training['epochs']} epoch, batch {training['batch_size']}, {training['total_steps']:,} step | 동일 |",
            f"| 파라미터 | {training['parameters']['v0']:,} | {training['parameters']['v1']:,} |",
            f"| 선택 epoch | {training['selected_epoch']['v0']} | {training['selected_epoch']['v1']} |", "",
            "## v1의 노드 투영과 MAP 관계 대조 손실", "",
            "고정 LangCell 특징을 유전자 3,000행과 질환 2행으로 연결한 **3,002×256** 행렬에 행별 L2 정규화와 "
            "`Linear(256→128) → GELU → Linear(128→128)`를 적용한다. 설명이 없는 유전자 행은 공통 학습 벡터로 대체하고 "
            "`LayerNorm(128)`을 거쳐 **3,002×128** 노드 표현을 만든다. 이웃 집계와 메시지 전달은 없으며, 유전자 3,000행을 원래 세포 Transformer에 전달한다.", "",
            "그래프의 학습 표본은 중복 역방향을 제거한 GG **14,386개**와 DG **445개**(ASD 442개·Dup15q 3개)다. "
            "RNA 학습 step마다 GG·DG를 따로, 각 집합에서 최대 128개 엣지를 균등하게 비복원 추출한다. PPI는 방향을 무작위로 정하고 "
            "TF는 생물학적 정방향, DG는 질환→유전자 방향을 유지한다. 질환별 엣지 수를 균등하게 맞추지는 않는다.", "",
            "고정 관계 텍스트는 L2 정규화 뒤 `Linear(256→128)`에 넣는다. 각 엣지는 독립적으로 50% 확률로 "
            "`fuse(source, relation) ↔ target`, 나머지는 `source ↔ fuse(relation, target)`를 사용한다. "
            "GatedFusion의 gate는 `Concat → Linear(256→128) → LayerNorm → GELU → Linear(128→128) → Sigmoid`다. "
            "첫 입력과 gate를 곱한 두 번째 입력을 다시 연결해 "
            "`Linear(256→128) → LayerNorm → GELU → Linear(128→128)`로 fusion 출력을 만든다.", "",
            "Positive는 배치에서 **대응 endpoint ID가 같은 예제들**이다. source를 관계와 합친 가지에서는 target ID, "
            "target을 관계와 합친 가지에서는 source ID를 비교한다. 그래프 전체의 알려진 이웃을 모두 positive로 지정하지 않으며, "
            "나머지 배치 후보는 실험으로 검증된 생물학적 음성을 뜻하지 않는다. 양쪽 표현을 L2 정규화해 cosine 행렬을 만들고 "
            "학습 `logit_scale`을 직접 곱한다(초기값 `log(1/0.07)`; exp를 적용하지 않음). ID 일치 label 행렬을 열 방향 L2로 정규화한 뒤 "
            "양방향 soft cross-entropy를 평균한다. 원래 confidence 값은 파일에 보존하지만 표본 추출·label·손실 가중에는 사용하지 않는다. "
            "Fusion과 손실의 기준은 [고정 commit의 MAP 원본](https://github.com/MAGIC-AI4Med/MAP/blob/335cb2de3e6b3be41a5cabe07fdd8a9f81ae3f1f/MAP-KG/model/model.py)이다.", "",
            "이는 MAP의 관계 대조 목적함수를 HJL의 LangCell 특징과 질환–유전자·임상 세포 모델에 적용한 구현이다. "
            "MAP 원래 drug–gene 입력과 전체 멀티모달 모델을 재현하는 실험은 아니다. "
            "v0는 질환별 전체 3,000개 유전자 후보를 비교하고 알려진 positive의 confidence 가중 평균 뒤 질환별 손실을 동일 비중으로 평균한다. "
            "v1은 엣지를 균등 추출한 배치의 endpoint ID 대응을 학습한다. 후보 집합·positive 구성·가중·label 정규화가 달라 **총손실 절대값을 두 모델의 우열로 비교하지 않는다**. "
            "[구현 설명과 코드](../../README.md)에 계산 순서와 원본 대비 적용 범위를 기록했다.", "",
            "두 모델 모두 validation의 가린 RNA 복원 MSE가 최소인 checkpoint를 사용했다. 아래 AUROC·AP로 epoch를 재선택하지 않았다. "
            "별도 clinical_selection 실험 결과는 이 대조군에 포함하지 않았다. 같은 seed는 구조가 다른 두 모델의 초기 가중치·dropout 난수가 완전히 같음을 뜻하지 않는다.", "",
            "## 주 비교: AUROC와 AP", "", str(definition), "",
            "AUROC와 AP는 높을수록 좋다. 변화량은 모두 **v1 − 동결 v0**다.", "",
            "| 지표 | 동결 v0 | v1 | 변화량 | 변화량 95% 구간 |", "| --- | ---: | ---: | ---: | --- |"]
    for metric in (primary, secondary):
        rows.append(f"| {_label(metric['label'])} | {metric['baseline_v0']:.4f} | {metric['modified_v1']:.4f} | {metric['delta']:+.4f} | {_ci(metric)} |")
    rows += ["", "![주 AUROC·AP와 변화량](figures/primary_AUROC_AP_comparison.png)", "",
             "## 보조 결과: 기존 임상 도너 지표", "",
             "이 절은 기존 cell type별 ASD–Control 도너 평가다. 주 지표의 매칭 평가와 구분한다. "
             "각 모델에서 pure ASD/Control train 도너의 평균 임베딩을 도너별 동일 비중으로 집계해 ASD−Control 축을 만들었다. "
             "validation·test는 해당 축에 투영하며, 평가 결과를 보고 축의 부호를 뒤집지 않았다. mixed 진단 도너와 Dup15q는 이 임상 평가에서 제외했다. "
             "도너·유형당 10세포 이상, 진단군당 2도너 이상을 요구하고 고정 3유형이 모두 유효할 때만 macro를 계산했다.", "",
             "AP는 ASD=1인 sklearn average_precision_score다. 사다리꼴 PR-AUC와 다르며 ASD 비율에 영향을 받는다. "
             f"구간은 고정 checkpoint와 train 축을 조건으로 같은 도너를 두 모델·3유형에 함께 재표집한 진단층화 bootstrap {bootstrap_count:,}회 결과다. "
             "학습 seed 변동과 다중비교 보정은 포함하지 않는다.", "",
             "| 분할 | 지표 | 동결 v0 | v1 | 변화량 | 변화량 95% 도너 구간 |", "| --- | --- | ---: | ---: | ---: | --- |"]
    for record in clinical["paired_differences"]:
        if record["cell_type"] == "macro":
            rows.append(f"| {record['split']} | 도너 macro {record['metric']} | {record['v0']:.4f} | {record['v1']:.4f} | {record['difference']:+.4f} | {_ci(record)} |")
    rows += ["", "Test 결과는 모델 선택에 사용하지 않은 고정 checkpoint의 후속 평가다. "
             "기존 v0 결과를 관찰한 뒤 계획된 비교이며 새로운 독립 코호트의 확증 결과로 해석하지 않는다.", "",
             "| 분할 | 유형 | ASD / Control 도너 | ASD 비율 | v0 AUROC / AP | v1 AUROC / AP |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for split in ("validation", "test"):
        for kind in clinical["v0"]["cell_types"]:
            left = clinical["v0"]["splits"][split]["by_cell_type"][kind]
            right = clinical["v1"]["splits"][split]["by_cell_type"][kind]
            rows.append(f"| {split} | {kind} | {left['n_ASD']} / {left['n_Control']} | {left['ASD_prevalence']:.3f} | "
                        f"{left['AUROC']:.4f} / {left['AP']:.4f} | {right['AUROC']:.4f} / {right['AP']:.4f} |")
    rows += ["", "## 보조 결과: RNA 복원과 세포 유형", "",
             "RNA MSE는 낮을수록, 세포 유형 정확도는 높을수록 좋다. 세포 유형 정확도는 ASD 진단 정확도가 아니다. "
             "이 지표는 전체 분할을 평가하므로 pure ASD/Control만 남긴 위 임상 도너 평가와 표본 범위가 다르다.", "",
             "| 분할 | 지표 | 동결 v0 | v1 | 변화량 |", "| --- | --- | ---: | ---: | ---: |"]
    for split, values in comparison["supplemental"]["reconstruction_and_celltype"].items():
        for name, metric in values.items():
            rows.append(f"| {split} | {name} | {metric['v0']:.6f} | {metric['v1']:.6f} | {metric['difference']:+.6f} |")
    rows += ["", "![공통 validation 지표 학습 곡선](figures/learning_curves.png)", "",
             "총 학습 손실은 그래프 목적함수가 달라 직접 우열 지표로 비교하지 않았다.", "",
             "## 보조 결과: 학습에 사용한 DG 연결", "",
             "아래 AUROC/AP는 각 모델의 source+relation 질환 query로 3,000개 유전자를 순위화한 뒤, 학습에 사용한 외부 DG 연결을 다시 평가한 값이다. "
             "연결이 알려지지 않은 유전자는 생물학적으로 검증된 음성이 아니다. 이 수치는 학습 적합도이며 새로운 연결 예측이나 임상 성능의 근거가 아니다.", "",
             "| 모델 | 학습 DG macro AUROC | 학습 DG macro AP |", "| --- | ---: | ---: |"]
    for arm, values in comparison["supplemental"]["training_links"].items():
        rows.append(f"| {arm} | {values['macro_AUROC']:.4f} | {values['macro_AP']:.4f} |")
    rows += ["", "Macro는 ASD와 Dup15q를 동일 비중으로 평균한다. 양성 연결이 ASD 442개, Dup15q 3개로 크게 다르므로 질환별 결과를 함께 읽어야 한다.", "",
             "| 질환 | 양성 / 미관측 유전자 | 양성 비율(AP 기준선) | v0 AUROC | v0 AP | v1 AUROC | v1 AP |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    links = comparison["supplemental"]["training_links"]
    for disease, left in links["v0"]["by_disease"].items():
        right = links["v1"]["by_disease"][disease]
        rows.append(f"| {_label(disease)} | {left['positive_genes']} / {left['unobserved_candidates']} | "
                    f"{left['positive_prevalence']:.4f} | {left['AUROC']:.4f} | {left['AP']:.4f} | {right['AUROC']:.4f} | {right['AP']:.4f} |")
    rows += ["", "## 검증과 해석 범위", "",
             "공통 학습 설정, 원본 H5AD 파일 identity, donor split SHA256, 외부 knowledge SHA256, 3,000개 유전자 순서, "
             "전체 73,340개 관측 행의 cell_type·donor·diagnosis·fold·dataset, 수치 설정과 전체 학습량 및 최소 validation MSE 선택 정책을 확인했다. "
             "v0의 나이·성별·영역·종 개별 행은 원래 관측 파일에 없으므로 직접 대조하지 않았고 같은 원본 loader·캐시 identity로 확인했다. "
             "기존 age 조건의 표준화는 원본 loader의 전체 retained input cells 기준을 유지했다. train-only라는 표현은 이 보고서의 질환축 적합에 해당한다.", "",
             f"두 구조 모두 seed{training['seed']} 단일 실행이다. R-GCN 제거와 그래프 손실 변경을 묶어 비교하며 개별 효과나 재학습 재현성을 추정하지 않았다. "
             "주 비교의 상세 표본·매칭·구간 정의는 원본 primary_evaluation.json에 보존했다.", "",
             "- [전체 비교 수치](comparison.json), [주 평가 원기록](primary_evaluation.json)",
             "- [임상 도너 점수](clinical_donor_scores.tsv), [AUROC/AP 변화와 구간](clinical_paired_differences.tsv)",
             "- [검증 계약](comparison_contract.json), [산출물 해시](comparison_report_manifest.json)", ""]
    return "\n".join(rows)


def compare(root=ROOT, *, repetitions=1999, seed=20261203):
    root = Path(root).resolve()
    folder = root / "reports/v0_vs_v1"
    primary_path = folder / "primary_evaluation.json"
    primary = read(primary_path)
    validate_primary(primary)
    contract = validate_contract(root.parent / "v0", root)
    clinical, scores = {}, []
    for arm, output in contract["outputs"].items():
        embedding = np.load(output / "embeddings.npy", mmap_mode="r", allow_pickle=False)
        require(embedding.shape == (73340, contract["settings"][arm]["d_z"]), f"Wrong exported embedding shape: {arm}")
        result = evaluate_clinical(embedding, contract["data"], contract["fold"], model=arm)
        require(all(result["metrics"]["splits"][split]["all_cell_types_valid"] for split in ("validation", "test")),
                f"All three prespecified clinical cell types must be valid: {arm}")
        clinical[arm] = result["metrics"]
        scores.append(result["donor_scores"])
        np.save(folder / f"{arm}_clinical_train_axes.npy", result["axes"], allow_pickle=False)
    scores = pd.concat(scores, ignore_index=True)
    differences, bootstrap = paired_donor_bootstrap(scores, repetitions=repetitions, seed=seed)
    links = {}
    for arm in ("v0", "v1"):
        path = folder / f"supplemental/{arm}_training_links.json"
        links[arm] = read(path)
        require(links[arm].get("complete") is True and links[arm].get("model") == arm
                and links[arm].get("evaluation_set") == "training_links"
                and links[arm].get("not_held_out_link_prediction") is True, "Training link results must be explicitly labeled in-sample")
        require(links[arm]["selected_epoch"] == contract["metrics"][arm]["selected_epoch"]
                and links[arm]["selected_step"] == contract["metrics"][arm]["selected_step"], "Training link checkpoint differs")
        for source, digest in links[arm]["source_sha256"].items():
            require(sha(source) == digest, f"Training link evaluation source changed: {source}")
        contract["source_sha256"][str(path)] = sha(path)
    for source, digest in primary["source_sha256"].items():
        if Path(source).is_absolute():
            require(sha(source) == digest, f"Primary evaluation source changed: {source}")
    reconstruction = {}
    for split in ("validation", "test"):
        reconstruction[split] = {}
        for metric in ("reconstruction_MSE", "celltype_accuracy"):
            left, right = (contract["metrics"][arm][split][metric] for arm in ("v0", "v1"))
            reconstruction[split][metric] = {"v0": left, "v1": right, "difference": right - left}
    settings = contract["settings"]["v0"]
    comparison = {
        "complete": True, "created_KST": now(), "primary": primary["primary"], "main_secondary": primary["main_secondary"],
        "primary_definition": primary["primary_definition"], "primary_details": primary.get("details", {}),
        "primary_source_sha256": primary["source_sha256"], "source_sha256": contract["source_sha256"],
        "training": {"seed": settings["seed"], "epochs": settings["epochs"], "batch_size": settings["batch_size"],
                     "total_steps": contract["metrics"]["v0"]["total_training_steps"], "checkpoint_selection": SELECTION,
                     "selected_epoch": {arm: value["selected_epoch"] for arm, value in contract["metrics"].items()},
                     "selected_step": {arm: value["selected_step"] for arm, value in contract["metrics"].items()},
                     "parameters": {arm: value["parameters"] for arm, value in contract["architectures"].items()},
                     "partitions": contract["partitions"], "baseline": "original frozen HJL v0; not separate clinical_selection experiment",
                     "changed_bundle": "remove R-GCN plus replace graph objective with GG and DG MAP-style contrastive losses"},
        "supplemental": {"clinical": {**clinical, "paired_differences": differences.to_dict(orient="records"), "bootstrap": bootstrap},
                         "reconstruction_and_celltype": reconstruction, "training_links": links},
    }
    for path in (primary_path, Path(__file__), ROOT / "src/hjl_v1/clinical_evaluation.py", root / "scripts/05_link_metrics.py"):
        comparison["source_sha256"][str(path)] = sha(path)
    scores.to_csv(folder / "clinical_donor_scores.tsv", sep="\t", index=False)
    differences.to_csv(folder / "clinical_paired_differences.tsv", sep="\t", index=False)
    save(folder / "comparison_contract.json", {"complete": True, "checked_KST": now(), "common_training_fields": list(COMMON_FIELDS),
         "cells": 73340, "genes": 3000, "donors": 96, "partitions": contract["partitions"], "checkpoint_selection": SELECTION,
         "source_sha256": contract["source_sha256"], "baseline_original_frozen_v0": True,
         "H5AD_verification": "path/bytes/mtime identity; RNA expression was not reloaded for evaluation",
         "observation_columns_compared": list(OBS_COLUMNS),
         "v0_condition_row_limitation": "original obs export omits age/sex/region/species; common source and cache identity verified"})
    make_figures(folder / "figures", comparison, contract["histories"])
    report = folder / "comparison_report.md"
    temporary = report.with_name(report.name + ".partial")
    temporary.write_text(render_report(comparison))
    temporary.replace(report)
    save(folder / "comparison.json", comparison)
    artifacts = [report, folder / "comparison.json", folder / "comparison_contract.json", folder / "clinical_donor_scores.tsv",
                 folder / "clinical_paired_differences.tsv", folder / "v0_clinical_train_axes.npy", folder / "v1_clinical_train_axes.npy",
                 *sorted((folder / "figures").glob("*.png")), *sorted((folder / "figures").glob("*.pdf"))]
    save(folder / "comparison_report_manifest.json", {"complete": True, "created_KST": now(),
         "comparison_sha256": sha(folder / "comparison.json"), "report_sha256": sha(report),
         "artifacts_sha256": {str(path.relative_to(folder)): sha(path) for path in artifacts},
         "source_sha256": comparison["source_sha256"]})
    return comparison


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=15.)
    parser.add_argument("--bootstrap", type=int, default=1999)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args(argv)
    require(0 < args.poll_seconds <= 60, "Polling interval must be in (0,60] seconds")
    root = args.root.resolve()
    folder = root / "reports/v0_vs_v1"
    status_path = folder / "comparison_status.json"
    try:
        config = read(root / "configs/v1_transformer_raw.json")
        required = [resolve(root, config["output"]) / "metrics.json", folder / "primary_evaluation.json",
                    folder / "supplemental/v0_training_links.json", folder / "supplemental/v1_training_links.json"]
        while True:
            missing = [str(path) for path in required if not path.exists() or read(path).get("complete") is not True]
            if not missing:
                break
            save(status_path, {"complete": False, "stage": "waiting_for_frozen_results_and_primary_definition", "waiting_for": missing, "updated_KST": now()})
            if not args.wait:
                raise FileNotFoundError("Incomplete comparison inputs: " + ", ".join(missing))
            training_status = resolve(root, config["report"]) / "status.json"
            if training_status.exists() and read(training_status).get("stage") == "failed":
                raise RuntimeError("v1 training reported failure; comparison cannot continue")
            time.sleep(args.poll_seconds)
        save(status_path, {"complete": False, "stage": "evaluating_frozen_models", "updated_KST": now()})
        result = compare(root, repetitions=args.bootstrap, seed=args.seed)
        save(status_path, {"complete": True, "stage": "complete", "updated_KST": now(),
             "report": str(folder / "comparison_report.md"), "primary": result["primary"], "main_secondary": result["main_secondary"]})
        print(json.dumps({"complete": True, "primary": result["primary"], "main_secondary": result["main_secondary"],
                          "report": str(folder / "comparison_report.md")}, ensure_ascii=False), flush=True)
    except Exception as error:
        save(status_path, {"complete": False, "stage": "failed", "error": f"{type(error).__name__}: {error}", "updated_KST": now()})
        raise


if __name__ == "__main__":
    main()
