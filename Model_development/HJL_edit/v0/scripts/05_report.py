#!/usr/bin/env python3
"""Build a source-backed result report; no training or model evaluation."""
from datetime import datetime
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = "v0_transformer_both_raw_s0"
OUT = ROOT / "results" / NAME
REPORT = ROOT / "reports" / NAME
FIGURES = REPORT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    result = read(OUT / "metrics.json")
    config = read(ROOT / "configs/v0_transformer_raw.json")
    data = read(REPORT / "data_manifest.json")
    architecture = read(REPORT / "architecture.json")
    status = read(REPORT / "status.json")
    epochs = rows(OUT / "epochs.jsonl")
    steps = rows(OUT / "steps.jsonl")
    clinical = rows(REPORT / "monitor/clinical_auroc.jsonl")[-1]
    link = [row for row in rows(REPORT / "monitor/link_auroc.jsonl") if row["checkpoint"] == "best"][-1]
    assert result["complete"] and len(epochs) == config["epochs"] == 8
    assert result["selected_step"] == clinical["step"] == link["step"] == 22024
    assert clinical["test_cells_embedded_or_scored"] == 0
    assert np.isclose(clinical["clinical_macro"], np.mean(list(clinical["clinical_by_celltype"].values())))
    entropies = {}
    with np.load(ROOT / "assets/knowledge.npz", allow_pickle=False) as knowledge:
        for index, label in enumerate(knowledge["disease_labels"]):
            weights = knowledge["dg_weight"][knowledge["dg_disease"] == index].astype(np.float64)
            probability = weights / weights.sum()
            entropies[str(label)] = float(-(probability * np.log(probability)).sum())
    bound = float(np.mean(list(entropies.values())))
    first, last = steps[0], steps[-1]
    decrease = 100 * (1 - epochs[-1]["validation"]["reconstruction_MSE"] / epochs[0]["validation"]["reconstruction_MSE"])
    comparison_path = ROOT.parent / "comparisons/v2_vs_v0_20261203/reports/comparison.json"
    comparison = read(comparison_path) if comparison_path.is_file() else None
    comparison_link = "../../../comparisons/v2_vs_v0_20261203/reports/comparison_report.md"
    if comparison and comparison.get("complete"):
        baseline_auc = comparison["metrics"]["baseline_v2"]["clinical"]["validation"]["macro_AUROC"]
        test_auc = comparison["metrics"]["modified_v0"]["clinical"]["test"]["macro_AUROC"]
        test_auc_cell = f"{test_auc:.4f} (탐색적)"
        test_scope = ("위 validation 도너 AUROC에는 test 도너를 포함하지 않았다. "
            f"이후 같은 정책으로 산출한 test 도너 AUROC {test_auc:.4f}와 기존 v2의 비교는 "
            f"[동일 조건 비교 보고서]({comparison_link})에 탐색적으로 제시했다.")
        diagnostic_observations = (f"진단 관련 관측값은 validation 도너 macro AUROC {clinical['clinical_macro']:.4f}와 "
            f"추가 산출한 탐색적 test macro AUROC {test_auc:.4f}다.")
        comparison_intro = (f"같은 조건으로 재학습한 기존 v2의 validation 도너 AUROC는 {baseline_auc:.4f}였다. "
            f"변경 전후 차이와 도너 불확실성 구간은 [동일 조건 비교 보고서]({comparison_link})에 제시했다.")
        comparison_scope = (f"원본 v2의 모델과 ASD anchor를 같은 RNA·도너 분할·백본·학습량·평가 정책으로 재학습해 비교했다. "
            f"[비교 보고서]({comparison_link})는 질환 노드·DG/GD 메시지·대조 손실 변경을 함께 비교한 단일 seed 결과다. "
            "각 변경 요소의 독립 효과나 여러 seed에서의 재현성을 뜻하지 않는다.")
    else:
        test_auc_cell = "미산출"
        test_scope = ("이 validation 도너 AUROC에는 test 도너를 사용하지 않았다. "
            "Test의 RNA 복원·세포 유형 분류 평가는 위 주요 결과 표에 따로 제시했다.")
        diagnostic_observations = f"이번 실행의 진단 관련 관측값은 validation 도너 macro AUROC {clinical['clinical_macro']:.4f}다."
        comparison_intro = "이번 한 번의 실행만으로 질환 노드 추가가 기존 v2의 진단 성능을 개선했다고 판단할 수는 없다."
        comparison_scope = ("질환 노드·DG 손실 추가의 효과를 판단하려면 같은 RNA 입력·도너 분할·백본·평가 정책으로 기존 v2와 비교해야 한다. "
            "현재 결과는 그 대조 실험이나 여러 seed 평균을 포함하지 않는다.")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.bbox": "tight"})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for key, label, color in [("loss", "Total", "#2858ad"), ("DG_CL", "Disease-gene CL", "#c36d16"),
                              ("reconstruction", "RNA reconstruction", "#12816e"), ("celltype_CE", "Cell-type CE", "#8358a3")]:
        axes[0].plot([row["step"] for row in steps], [row[key] for row in steps], label=label,
                     color=color, linewidth=1, alpha=.9)
    axes[0].set(xlabel="Training step", ylabel="Loss", title="Training losses (logged every 25 steps)")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[0].grid(axis="y", color="#e5e5e5", linewidth=.6)
    axes[1].plot([row["epoch"] for row in epochs],
                 [row["validation"]["reconstruction_MSE"] for row in epochs],
                 marker="o", color="#2858ad", linewidth=1.6)
    axes[1].set(xlabel="Epoch", ylabel="Masked reconstruction MSE",
                title="Validation reconstruction", xticks=list(range(1, 9)))
    axes[1].grid(axis="y", color="#e5e5e5", linewidth=.6)
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURES / f"learning_curves.{suffix}", dpi=220)
    plt.close(figure)

    labels = [*clinical["clinical_by_celltype"], "Macro mean"]
    values = [*clinical["clinical_by_celltype"].values(), clinical["clinical_macro"]]
    figure, axis = plt.subplots(figsize=(8, 3.2), constrained_layout=True)
    locations = np.arange(len(labels))
    axis.barh(locations, values, color=["#8d9bad"] * 3 + ["#2858ad"], height=.62)
    axis.axvline(.5, color="#717171", linestyle="--", linewidth=1)
    axis.set(yticks=locations, yticklabels=labels, xlim=(0, 1), xlabel="Donor-level AUROC",
             title="Validation ASD vs Control (train-derived disease axes)")
    axis.invert_yaxis()
    for location, value in zip(locations, values):
        axis.text(value + .015, location, f"{value:.4f}", va="center", fontsize=10)
    axis.grid(axis="x", color="#e5e5e5", linewidth=.6)
    axis.set_axisbelow(True)
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURES / f"validation_auroc.{suffix}", dpi=220)
    plt.close(figure)

    partition_rows = "\n".join(f"| {name} | {data['partitions'][key]['cells']:,} | {data['partitions'][key]['donors']} |"
        for name, key in [("Train", "train"), ("Validation", "val"), ("Test", "test")])
    clinical_rows = "\n".join(f"| {name} | {value['auroc']:.4f} | {value['n_asd']} | {value['n_ctrl']} |"
        for name, value in clinical["clinical_donor_counts_by_celltype"].items())
    epoch_rows = "\n".join(f"| {row['epoch']} | {row['step']:,} | {row['validation']['reconstruction_MSE']:.4f} | {100*row['validation']['celltype_accuracy']:.2f}% |"
        for row in epochs)
    loss_rows = "\n".join(f"| {label} | {first[key]:.6f} | {last[key]:.6f} |"
        for key, label in [("loss", "전체 손실"), ("reconstruction", "RNA 복원 MSE"),
                           ("celltype_CE", "세포 유형 CE"), ("DG_CL", "DG 대조 손실")])
    wall_seconds = int((datetime.fromisoformat(result["updated_KST"]) - datetime.fromisoformat(status["started_KST"])).total_seconds())
    text = f"""# HJL v0 질환 유전자 그래프 모델 결과보고서

2026년 12월 3일 실행 결과. 협업 모델 v2의 유전자 그래프에 ASD·Dup15q 질환 노드를 추가하고, 외부 질환–유전자 연결을 positive로 사용하는 대조 손실로 학습했다.

**세포 유형 분류와 학습 연결 구분은 학습되었지만, validation의 ASD–Control 도너 구분 AUROC는 {clinical['clinical_macro']:.4f}이었다.** {comparison_intro}

## 주요 결과

| 지표 | Validation | Test | 평가 대상 |
| --- | ---: | ---: | --- |
| 세포 유형 분류 정확도 | {100*result['validation']['celltype_accuracy']:.2f}% | {100*result['test']['celltype_accuracy']:.2f}% | L2/3 IT, L4-5 IT, Pvalb 세포 유형 |
| 가린 RNA 발현 복원 MSE | {result['validation']['reconstruction_MSE']:.4f} | {result['test']['reconstruction_MSE']:.4f} | mask 비율 15% |
| ASD–Control 도너 AUROC | **{clinical['clinical_macro']:.4f}** | {test_auc_cell} | 세포 유형별 AUROC의 단순 평균 |

세포 유형 정확도는 ASD 진단 정확도가 아니다. 질환–유전자 **학습 연결** AUROC는 ASD와 Dup15q 모두 {link['link_macro']:.4f}이었다. 같은 연결이 GNN 메시지와 대조 손실에도 사용되므로, 이 값은 새로운 연결이나 새로운 환자에 대한 일반화 성능을 뜻하지 않는다.

## 입력과 모델 변경

입력은 원본 RNA count에 전체 유전자 기준 CP10k·log1p를 적용한 뒤 선택한 3,000개 유전자다. 총 73,340세포·96도너를 유지했고 원래 도너 분할을 사용했다. 나이·성별·영역·종·데이터셋의 조건 토큰 5개도 유지했다.

| 분할 | 세포 수 | 도너 수 |
| --- | ---: | ---: |
{partition_rows}

유전자 3,000개와 질환 2개를 같은 LangCell 256차원 공간에서 시작해 128차원으로 투영하고, 관계별 R-GCN 2층으로 처리했다. 기존 GG 메시지 엣지 28,772개에 DG·GD 각 445개를 추가해 총 29,662개, 관계 9종을 사용했다. DG 연관 쌍은 ASD 442개와 Dup15q 3개다. 이 양방향 메시지는 연관 정보의 전달 방향이며 인과 효과를 뜻하지 않는다.

세포 인코더는 원래의 Transformer 4층이며, 3,000개 유전자 토큰과 조건 토큰 5개, CLS 토큰을 입력해 64차원 세포 임베딩을 만든다. 원래의 위험 유전자 목록 기반 ASD anchor 손실을 새 DG 대조 손실로 교체했고, RNA 복원과 세포 유형 분류 손실을 유지했다.

`전체 손실 = masked RNA 복원 MSE + 세포 유형 CE + DG 대조 손실`

DG 대조학습은 질환 임베딩과 관계 임베딩으로 만든 query를 유전자 3,000개 전체와 비교한다. 외부 연결표의 유전자들은 모두 positive, 나머지는 연결이 관측되지 않은 비교 후보다. 질환별 positive의 −log 확률을 연결 가중치로 평균한 뒤 두 질환을 동일 비중으로 평균했다. 개인별 진단은 모델 입력 토큰이나 학습 손실에 넣지 않았다.

## 학습 설정과 수렴

Transformer·텍스트와 그래프 prior, seed 0 한 조건을 학습했다. 학습 파라미터는 {architecture['parameters']:,}개, batch size 16, AdamW learning rate 0.0003, weight decay 0.01, OneCycleLR, gradient clip 1.0, DG temperature 0.1을 사용했다. GPU 0의 RTX 3090에서 BF16으로 8 epoch·22,024 step을 완료했다.

최선 모델은 **validation RNA 복원 MSE 최소값**으로 선택한 epoch 8, step 22,024다. 진단 AUROC로 checkpoint를 선택하지 않았다. 실행은 17:04:13 KST에 완료되었고, 데이터 로딩과 결과 저장을 포함해 {wall_seconds//60}분 {wall_seconds%60}초가 걸렸다.

| Epoch | 누적 step | Validation 복원 MSE | 세포 유형 정확도 |
| --- | ---: | ---: | ---: |
{epoch_rows}

Validation 복원 MSE는 epoch 1의 {epochs[0]['validation']['reconstruction_MSE']:.4f}에서 epoch 8의 {epochs[-1]['validation']['reconstruction_MSE']:.4f}으로 {decrease:.1f}% 감소했다. 이 변화는 복원 성능의 변화이며 진단 AUROC의 epoch별 개선을 뜻하지 않는다.

![학습 손실과 validation 복원 MSE](figures/learning_curves.png)

학습 손실은 매 25 step 기록했다. 아래 마지막 기록은 **step {last['step']:,}**이고, 저장된 최종 모델의 step 22,024와 구분한다. 서로 다른 미니배치의 순간값이므로 epoch 평균이 아니다.

| 손실 | 첫 기록 step 1 | 마지막 기록 step {last['step']:,} |
| --- | ---: | ---: |
{loss_rows}

다중 positive DG 목적함수의 이상적 하한은 0이 아니라 positive 목표 분포의 엔트로피다. 실제 연결 가중치로 계산한 두 질환의 평균 하한은 {bound:.6f}이며, 마지막 DG 손실은 {last['DG_CL']:.6f}였다. 따라서 3.38에 머문다는 사실만으로 미수렴이라고 해석할 수 없다. 이 관찰은 학습 연결에 대한 적합을 설명한다.

## Validation 도너 AUROC

완료된 최선 모델의 세포 임베딩을 사용했다. 훈련 도너에서 세포 유형별 ASD 평균과 Control 평균의 차이를 질환 축으로 만들고, validation 도너의 세포 유형별 평균 임베딩을 그 축에 투영해 AUROC를 계산했다. 도너 중심을 먼저 계산해 세포가 많은 도너의 영향이 커지지 않도록 했다. validation에서 점수가 낮은 유형의 축 방향을 뒤집거나 재학습하지 않았다.

Dup15q와 진단이 섞인 도너를 제외한 평가 범위는 train {clinical['n_train_donors']}도너·{clinical['n_train_cells']:,}세포, validation {clinical['n_val_donors']}도너·{clinical['n_val_cells']:,}세포다. 해당 유형의 세포가 10개 이상인 도너를 사용해 유형별 도너 수가 다를 수 있다.

| 세포 유형 | Validation AUROC | ASD 도너 | Control 도너 |
| --- | ---: | ---: | ---: |
{clinical_rows}
| Macro 평균 | **{clinical['clinical_macro']:.4f}** | 유형별 인원 적용 | 유형별 인원 적용 |

![세포 유형별 validation 도너 AUROC](figures/validation_auroc.png)

L2/3 IT의 AUROC는 0.5보다 낮고, L4-5 IT와 Pvalb는 각각 0.6806과 0.6406이었다. 전체 macro 0.5608은 이 validation 표본에서 강한 ASD–Control 구분을 보여주지는 않는다. 도너 수가 작고 단일 seed 실행이므로 유형별 차이를 확정적인 생물학적 차이나 재현된 성능 차이로 해석하지 않는다.

도너 AUROC는 최종 best 모델 한 건에 대해서만 계산했다. 연결 AUROC 관측도 step 17,400 이후부터 시작했으므로 초기 epoch의 AUROC 곡선은 제공하지 않는다. {test_scope}

## 판단과 비교 범위

연결 대조 손실은 학습 연결을 잘 구분하도록 작동했고, 세포 유형 분류와 RNA 복원도 학습되었다. 그러나 그 결과만으로 질환을 구분하는 세포 표현이 충분히 만들어졌다고 볼 수는 없다. {diagnostic_observations}

{comparison_scope} 학습에 사용한 유전자·엣지를 새로운 미관측 대상으로 간주하는 held-out 검증도 아니다.

## 수치 출처와 결과 파일

- [학습 설정](../../configs/v0_transformer_raw.json)
- [최종 validation 및 test 지표](../../results/{NAME}/metrics.json)
- [Epoch별 평가](../../results/{NAME}/epochs.jsonl), [학습 손실 원기록](../../results/{NAME}/steps.jsonl)
- [Validation 도너 AUROC 원기록](monitor/clinical_auroc.jsonl), [학습 연결 AUROC 원기록](monitor/link_auroc.jsonl)
- [입력과 분할](data_manifest.json), [그래프와 모델 구조](architecture.json), [외부 지식 출처](../../assets/knowledge_manifest.json)
- [최선 checkpoint](../../results/{NAME}/best.pt), [전체 세포 임베딩](../../results/{NAME}/embeddings.npy)

그림은 위 저장 수치를 그대로 사용했다. 세포 임베딩은 73,340×64, 유전자 임베딩은 3,000×128, 질환 임베딩은 2×128이다. 코드·설정·입력의 실행 identity는 [protocol.json](../../results/{NAME}/protocol.json)에 저장되어 있다.
"""
    (REPORT / "report.md").write_text(text)
    sources = [OUT / name for name in ("metrics.json", "epochs.jsonl", "steps.jsonl", "protocol.json")]
    sources += [REPORT / "monitor" / name for name in ("clinical_auroc.jsonl", "link_auroc.jsonl")]
    sources += [REPORT / "data_manifest.json", REPORT / "architecture.json", ROOT / "assets/knowledge.npz"]
    manifest = {"complete": True, "run": NAME, "new_training_or_inference_performed": False,
        "selected_epoch": result["selected_epoch"], "selected_step": result["selected_step"],
        "last_logged_training_step": last["step"], "clinical_validation_macro_AUROC": clinical["clinical_macro"],
        "training_link_macro_AUROC": link["link_macro"], "DG_target_entropies": entropies,
        "DG_loss_entropy_lower_bound": bound, "source_sha256": {str(path.relative_to(ROOT)): sha(path) for path in sources},
        "report_sha256": sha(REPORT / "report.md"),
        "matched_comparison": {"path": str(comparison_path), "sha256": sha(comparison_path)} if comparison else None,
        "figures": [str(path.relative_to(REPORT)) for path in sorted(FIGURES.iterdir())]}
    (REPORT / "report_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(REPORT / "report.md")
    print(json.dumps({"validation_donor_AUROC": clinical["clinical_macro"],
        "test_celltype_accuracy": result["test"]["celltype_accuracy"], "entropy_lower_bound": bound}, indent=2))


if __name__ == "__main__":
    main()
