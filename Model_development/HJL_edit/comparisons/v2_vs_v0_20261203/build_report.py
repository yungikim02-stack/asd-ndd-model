#!/usr/bin/env python3
"""Render the completed matched v2/v0 comparison; never fit a model."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
V0 = ROOT.parents[1] / "v0"


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    folder = ROOT / "reports"
    result = read(folder / "comparison.json")
    assert result["complete"]
    arms = result["metrics"]
    baseline = arms["baseline_v2"]
    modified = arms["modified_v0"]
    differences = result["paired_differences"]
    macro = {split: next(row for row in differences if row["split"] == split and row["cell_type"] == "macro")
             for split in ("validation", "test")}
    primary = macro["validation"]
    baseline_output = ROOT / "results/baseline_v2_raw_s0"
    modified_output = V0 / "results/v0_transformer_both_raw_s0"
    baseline_arch = read(ROOT / "reports/baseline_v2_raw_s0/architecture.json")
    modified_arch = read(V0 / "reports/v0_transformer_both_raw_s0/architecture.json")
    epochs = {"baseline_v2": rows(baseline_output / "epochs.jsonl"),
              "modified_v0": rows(modified_output / "epochs.jsonl")}
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    colors = {"baseline_v2": "#778495", "modified_v0": "#2858ad"}
    labels = {"baseline_v2": "Original v2 (matched retraining)", "modified_v0": "Disease-graph v0"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for model in epochs:
        x = [row["epoch"] for row in epochs[model]]
        axes[0].plot(x, [row["validation"]["reconstruction_MSE"] for row in epochs[model]],
                     marker="o", color=colors[model], label=labels[model], linewidth=1.5)
        axes[1].plot(x, [100 * row["validation"]["celltype_accuracy"] for row in epochs[model]],
                     marker="o", color=colors[model], label=labels[model], linewidth=1.5)
    axes[0].set(title="Validation RNA reconstruction", xlabel="Epoch", ylabel="Masked MSE")
    axes[1].set(title="Validation cell-type classification", xlabel="Epoch", ylabel="Accuracy (%)")
    for axis in axes:
        axis.set_xticks(range(1, 9))
        axis.grid(axis="y", color="#e5e5e5", linewidth=.6)
        axis.legend(frameon=False, fontsize=8)
    for suffix in ("png", "pdf"):
        figure.savefig(figures / f"matched_learning_curves.{suffix}", dpi=220)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for axis, split in zip(axes, ("validation", "test")):
        selected = [row for row in differences if row["split"] == split]
        for index, row in enumerate(selected):
            axis.plot([row["ci95_lower"], row["ci95_upper"]], [index, index], color="#778495", linewidth=1.4)
            axis.scatter(row["modified_minus_baseline"], index,
                color="#2858ad" if row["cell_type"] == "macro" else "#778495", s=35, zorder=3)
        axis.axvline(0, color="#555555", linestyle="--", linewidth=1)
        axis.set(yticks=np.arange(len(selected)),
            yticklabels=["Macro mean" if row["cell_type"] == "macro" else row["cell_type"] for row in selected],
            xlabel="AUROC difference (v0 minus v2)",
            title="Validation (primary)" if split == "validation" else "Test (exploratory)")
        axis.invert_yaxis()
        axis.grid(axis="x", color="#e5e5e5", linewidth=.6)
    for suffix in ("png", "pdf"):
        figure.savefig(figures / f"paired_donor_differences.{suffix}", dpi=220)
    plt.close(figure)

    delta = primary["modified_minus_baseline"]
    direction = "높았다" if delta > 0 else "낮았다" if delta < 0 else "같았다"
    if primary["ci95_lower"] <= 0 <= primary["ci95_upper"]:
        uncertainty = "도너 재표집 구간이 0을 포함해 이 평가 표본에서 차이의 방향을 안정적으로 확인하기는 어렵다."
    else:
        uncertainty = "도너 재표집 구간은 0을 포함하지 않았다. 다만 고정된 두 모델에 조건부인 결과이며, 여러 seed에서 재현된 변화는 아니다."

    def table(split):
        lines = []
        for metric, title, unit in [("donor_AUROC", "ASD–Control 도너 macro AUROC", "AUROC"),
                                    ("reconstruction_MSE", "가린 RNA 복원 MSE", "MSE"),
                                    ("celltype_accuracy", "세포 유형 분류 정확도", "accuracy")]:
            if metric == "donor_AUROC":
                row = macro[split]
                first, second = row["baseline_v2"], row["modified_v0"]
                interval = f"[{row['ci95_lower']:+.4f}, {row['ci95_upper']:+.4f}]"
            else:
                first = baseline["reconstruction_and_celltype"][split][metric]
                second = modified["reconstruction_and_celltype"][split][metric]
                interval = "—"
            if unit == "accuracy":
                formatted = f"{100*first:.2f}% | {100*second:.2f}% | {100*(second-first):+.2f}%p"
            else:
                formatted = f"{first:.4f} | {second:.4f} | {second-first:+.4f}"
            lines.append(f"| {title} | {formatted} | {interval} |")
        return "\n".join(lines)

    per_type = "\n".join(f"| {'Validation' if row['split']=='validation' else 'Test'} | {row['cell_type']} | {row['baseline_v2']:.4f} | {row['modified_v0']:.4f} | {row['modified_minus_baseline']:+.4f} | [{row['ci95_lower']:+.4f}, {row['ci95_upper']:+.4f}] |"
        for row in differences)
    counts = []
    for split in ("validation", "test"):
        info = baseline["clinical"][split]
        counts.append(f"| {split} | {info['eligible_cells']:,} | {info['eligible_donors']} |")
    selected_epochs = {model: arms[model]["reconstruction_and_celltype"]["selected_epoch"] for model in arms}
    text = f"""# 기존 v2와 질환 그래프 v0 비교 결과

동일한 원본 RNA·세포·유전자·도너 분할·학습량으로 재학습한 기존 v2와 질환 그래프를 추가한 v0를 비교했다. Validation 도너 macro AUROC는 **기존 v2 {primary['baseline_v2']:.4f}, 수정 v0 {primary['modified_v0']:.4f}**로, 수정 모델이 {abs(delta):.4f} {direction}. 변화량 v0−v2의 도너 bootstrap 95% 구간은 **[{primary['ci95_lower']:+.4f}, {primary['ci95_upper']:+.4f}]**다. {uncertainty}

## 같은 조건으로 맞춘 기준 모델

기존 저장 결과에는 현재와 같은 raw RNA·Transformer·both prior·ASD anchor 조합이 없어, 원본 v2 구조와 손실을 새로 학습했다. scVI 입력이나 MLP 결과를 현재 v0의 직접 대조군으로 사용하지 않았다.

| 항목 | 기존 v2 기준 모델 | 질환 그래프 v0 |
| --- | --- | --- |
| 입력과 분할 | 원본 73,340세포·3,000유전자·96도너 | 동일 |
| Train / validation / test | 44,038 / 13,126 / 16,176세포, 57 / 19 / 20도너 | 동일 |
| 백본 | Transformer 4층, 세포 임베딩 64차원 | 동일 |
| 조건 토큰 | 나이·성별·영역·종·데이터셋 | 동일 |
| 노드 | 유전자 3,000개 | 유전자 3,000개 + ASD·Dup15q |
| 그래프 메시지 | GG 28,772개, 관계 7종 | GG 유지 + DG/GD 890개, 관계 9종 |
| 유전자 수준 대조 손실 | 원본 ASD anchor, positive113 / negative267 | 외부 DG 445쌍, 두 질환이 전체3,000유전자와 비교 |
| 공통 손실 | RNA 복원 MSE + 세포 유형 CE | 동일 |
| 학습량 | seed0, 8 epoch, batch16, 총22,024step | 동일 |
| Optimizer와 수치 설정 | AdamW lr0.0003·wd0.01, OneCycleLR, mask0.15, clip1, BF16 | 동일 |
| 파라미터 수 | {baseline_arch['parameters']:,} | {modified_arch['parameters']:,} |
| 최선 checkpoint | validation 복원 MSE 최소, epoch {selected_epochs['baseline_v2']} | 같은 선택 정책, epoch {selected_epochs['modified_v0']} |

기존 v2는 원본 constructor와 seed 초기화를 그대로 사용했다. 구조가 다른 두 모델의 초기 가중치와 dropout 난수가 완전히 같다는 뜻은 아니다. 비교 대상은 질환 노드·양방향 DG/GD 메시지·기존 anchor를 대체한 DG 손실을 함께 바꾼 구조다. 개별 요소 하나의 인과 효과로 해석하지 않는다.

## Validation 주 비교

AUROC와 정확도는 높을수록, MSE는 낮을수록 좋다. 변화량은 모두 **수정 v0 − 기존 v2**다. 총손실은 두 모델의 positive 집합과 목적함수가 달라 우열 지표로 직접 비교하지 않았다.

| 지표 | 기존 v2 | 수정 v0 | 변화량 | 변화량의 95% 도너 구간 |
| --- | ---: | ---: | ---: | --- |
{table('validation')}

## Test 탐색적 비교

두 모델의 선택된 checkpoint를 고정한 뒤 같은 test 도너에서 평가했다. Test 진단 AUROC는 이번 비교에서 공통 정책으로 계산한 값이며, test 지표로 모델·epoch·축 방향을 선택하지 않았다. 현재 수정 모델의 validation 결과를 관찰한 뒤 계획한 비교이므로 탐색적으로 제시한다.

| 지표 | 기존 v2 | 수정 v0 | 변화량 | 변화량의 95% 도너 구간 |
| --- | ---: | ---: | ---: | --- |
{table('test')}

세포 유형 정확도는 ASD 진단 정확도가 아니다. RNA 복원·세포 유형 지표는 전체 분할을 평가하며, 아래의 ASD–Control AUROC는 진단 조건을 만족하는 도너만 포함한다.

![공통 validation 지표의 학습 곡선](figures/matched_learning_curves.png)

## 도너 AUROC의 계산과 표본

각 모델의 임베딩 공간에서 같은 train 도너를 사용해 세포 유형별 ASD−Control 축을 따로 만들었다. 도너별 세포 평균을 먼저 계산해 도너를 균등하게 반영했다. 이후 같은 validation·test 도너의 세포 유형별 평균 임베딩을 해당 축에 투영했다. 평가 도너의 진단을 이용해 축을 다시 맞추거나, AUROC가 0.5보다 낮다는 이유로 부호를 뒤집지 않았다.

진단이 섞인 도너 D_EXAMPLE003·D_EXAMPLE001·D_EXAMPLE002 및 Dup15q를 진단 AUROC에서 제외했다. 축에는 순수 ASD/Control train51도너·37,328세포를 사용했다. 유형별 평가는 세포10개 이상인 도너만 포함하므로 유형별 인원은 다를 수 있다.

| 분할 | 진단 AUROC 대상 세포 | 대상 도너 |
| --- | ---: | ---: |
{chr(10).join(counts)}

| 분할 | 세포 유형 | 기존 v2 AUROC | 수정 v0 AUROC | v0−v2 | 변화량 95% 구간 |
| --- | --- | ---: | ---: | ---: | --- |
{per_type}

![같은 도너를 짝지은 AUROC 변화량](figures/paired_donor_differences.png)

## 불확실성과 해석 범위

진단군별로 도너를 복원추출하는 bootstrap 1,999회를 수행했고, 매번 같은 도너 표집을 두 모델과 모든 세포 유형에 함께 적용했다. 95% 구간은 변화량의 percentile 구간이다. 두 학습 모델과 train 질환축을 고정한 평가 표본의 불확실성이며, 모델 재학습·seed 변동이나 다중비교 보정을 포함하지 않는다.

이번 비교는 각 구조의 seed0 단일 실행이다. 학습 연결 AUROC는 학습 그래프를 다시 평가하는 지표이므로 새로운 연결의 예측이나 도너 구분 개선의 근거로 삼지 않았다. 개선 여부는 위 공통 도너 지표의 변화와 구간을 기준으로 해석한다.

## 검증과 원기록

비교 전 원본 RNA 파일 identity, donor split SHA, 3,000개 유전자 순서, 모든 세포 행과 내보낸 관측 코드 5종(cell_type·donor·diagnosis·fold·dataset), 공통 학습 설정, Torch·NumPy·AMP, 총update와 validation 복원 최소 checkpoint 선택을 확인했다. 나이·성별·영역 조건의 개별 행 값은 수정 v0의 관측 파일에 내보내지 않았으므로 직접 대조하지 않았으며, 같은 원본 RNA와 원본 loader·캐시 identity를 사용했다.

- [전체 비교 수치와 원기록 해시](comparison.json)
- [공통 지표 표](metrics.tsv), [짝지은 도너 점수](donor_scores.tsv), [AUROC 변화와 구간](paired_differences.tsv)
- [기준 v2 실행 설정](../configs/baseline_v2_raw_s0.json), [기준 모델 결과](../results/baseline_v2_raw_s0/metrics.json)
- [기존 v2 학습 코드](../baseline_runner.py), [공통 비교 코드](../compare_results.py)
- [수정 v0 원래 보고서](../../../v0/reports/v0_transformer_both_raw_s0/report.md)
"""
    (folder / "comparison_report.md").write_text(text)
    manifest = {"complete": True, "comparison_sha256": sha(folder / "comparison.json"),
        "report_sha256": sha(folder / "comparison_report.md"),
        "code_sha256": {name: sha(ROOT / name) for name in ("baseline_runner.py", "compare_results.py", "build_report.py")},
        "figures": [str(path.relative_to(folder)) for path in sorted(figures.iterdir())]}
    (folder / "comparison_report_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    original_report = V0 / "reports/v0_transformer_both_raw_s0/report.md"
    archive = original_report.with_name("report_initial_before_comparison.md")
    if not archive.exists():
        shutil.copy2(original_report, archive)
    subprocess.run([sys.executable, str(V0 / "scripts/05_report.py")], cwd=V0, check=True)
    print(folder / "comparison_report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    while not (ROOT / "reports/comparison.json").is_file():
        if not args.wait:
            raise FileNotFoundError("Comparison has not completed")
        status = ROOT / "reports/comparison_status.json"
        if status.exists() and read(status).get("stage") == "failed":
            raise RuntimeError(read(status).get("error"))
        time.sleep(10)
    build()


if __name__ == "__main__":
    main()
