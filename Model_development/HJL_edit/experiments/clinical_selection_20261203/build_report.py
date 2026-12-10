#!/usr/bin/env python3
"""Report the two prespecified checkpoint policies without recomputing scores."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo


DEFAULT_ROOT = Path(__file__).resolve().parent
POLICIES = ("clinical", "reconstruction")
POLICY_LABELS = {
    "clinical": "Validation 도너 AUROC 최대",
    "reconstruction": "Validation RNA 복원 MSE 최소",
}


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required completed experiment file is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _number(value, digits: int = 4, *, percentage: bool = False) -> str:
    if value is None:
        return "미산출"
    value = float(value)
    if not math.isfinite(value):
        return "미산출"
    return f"{100 * value:.2f}%" if percentage else f"{value:.{digits}f}"


def _metric(policy: dict, split: str, name: str = "clinical_macro"):
    return policy.get("donor_metrics", {}).get(split, {}).get(name)


def _finite_pair(first, second) -> bool:
    return first is not None and second is not None and all(math.isfinite(float(value)) for value in (first, second))


def _relative_link(path: Path, report_dir: Path) -> str:
    return Path(os.path.relpath(path, report_dir)).as_posix()


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _load_inputs(root: Path) -> tuple[dict, dict, list[dict]]:
    comparison = _read_json(root / "results/comparison.json")
    if comparison.get("complete") is not True:
        raise ValueError("The experiment has not completed; comparison.json complete must be true.")
    for name in ("training_loss_unchanged", "selection_frozen_before_test"):
        if comparison.get(name) is not True:
            raise ValueError(f"Cannot report the prespecified comparison: {name} must be true.")
    if not isinstance(comparison.get("policies"), dict):
        raise ValueError("comparison.json is missing its policies object.")
    for name in POLICIES:
        policy = comparison["policies"].get(name)
        if not isinstance(policy, dict):
            raise ValueError(f"comparison.json is missing policy {name!r}.")
        for key in ("selected_epoch", "selected_step", "validation", "donor_metrics", "test_reconstruction"):
            if key not in policy:
                raise ValueError(f"Policy {name!r} is missing {key!r}.")
        for split in ("train", "validation", "test"):
            if split not in policy["donor_metrics"]:
                raise ValueError(f"Policy {name!r} has no {split!r} donor metrics.")

    settings = _read_json(root / "settings.json")
    epoch_path = root / "results/epochs.jsonl"
    if not epoch_path.is_file():
        raise FileNotFoundError(f"Epoch history is missing: {epoch_path}")
    epochs = []
    for line_number, line in enumerate(epoch_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Expected an epoch object at {epoch_path}:{line_number}")
        for group, key in (("validation", "reconstruction_MSE"), ("clinical", "clinical_macro")):
            if group not in row or key not in row[group]:
                raise ValueError(f"Missing {group}.{key} at {epoch_path}:{line_number}")
            if not math.isfinite(float(row[group][key])):
                raise ValueError(f"Nonfinite {group}.{key} at {epoch_path}:{line_number}")
        row["epoch"] = int(row["epoch"])
        epochs.append(row)
    if not epochs:
        raise ValueError(f"Epoch history is empty: {epoch_path}")
    epochs.sort(key=lambda row: row["epoch"])
    observed = [row["epoch"] for row in epochs]
    if len(set(observed)) != len(observed):
        raise ValueError("Epoch history contains duplicate epochs; resolve the history before reporting.")
    for name in POLICIES:
        if int(comparison["policies"][name]["selected_epoch"]) not in observed:
            raise ValueError(f"Selected epoch for {name!r} is absent from epochs.jsonl.")
    return comparison, settings, epochs


def _plot_validation(epochs: list[dict], policies: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [row["epoch"] for row in epochs]
    auc = [float(row["clinical"]["clinical_macro"]) for row in epochs]
    mse = [float(row["validation"]["reconstruction_MSE"]) for row in epochs]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    axes[0].plot(x, auc, marker="o", color="#386cb0", label="Validation donor macro AUROC")
    axes[0].axhline(0.5, color="#777777", linestyle=":", linewidth=1, label="AUROC = 0.5")
    axes[0].set(title="ASD-Control discrimination", xlabel="Epoch", ylabel="Validation donor macro AUROC", ylim=(0, 1))
    axes[1].plot(x, mse, marker="o", color="#386cb0", label="Validation masked RNA MSE")
    axes[1].set(title="RNA reconstruction", xlabel="Epoch", ylabel="Validation masked RNA MSE")
    axes[1].set_ylim(0, max(mse) * 1.1 if max(mse) > 0 else 1)

    clinical_epoch = int(policies["clinical"]["selected_epoch"])
    recon_epoch = int(policies["reconstruction"]["selected_epoch"])
    markers = [(clinical_epoch, "Clinical policy", "#d95f02"), (recon_epoch, "Reconstruction policy", "#1b9e77")]
    if clinical_epoch == recon_epoch:
        markers = [(clinical_epoch, "Both policies", "#7570b3")]
    for axis, values in zip(axes, (auc, mse)):
        for epoch, label, color in markers:
            axis.axvline(epoch, color=color, linestyle="--", linewidth=1.2, alpha=0.8, label=f"{label}: epoch {epoch}")
            axis.scatter([epoch], [values[x.index(epoch)]], color=color, s=65, zorder=4)
        axis.set_xticks(x)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8, loc="best")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def build_report(experiment_root: Path) -> Path:
    """Write Markdown and validation curves from completed stored metrics only."""
    root = Path(experiment_root).resolve()
    comparison, settings, epochs = _load_inputs(root)
    policies = comparison["policies"]
    report_dir = root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_path = report_dir / "figures/selection_validation_curves.png"
    _plot_validation(epochs, policies, figure_path)

    clinical = policies["clinical"]
    recon = policies["reconstruction"]
    generated = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    lines = [
        "# HJL v0: 도너 진단 AUROC 기준 checkpoint 선택 비교",
        "",
        f"보고서 생성: {generated}",
        "",
        "같은 재학습 경로의 checkpoint를 두 가지 사전 정의 정책으로 선택했다. 학습 loss는 기존 HJL v0의 masked RNA 복원 MSE + 세포 유형 CE + DG 대조 손실을 유지했다. 개인 진단 분류 손실을 추가하지 않았으며, validation 진단 라벨은 clinical checkpoint 선택에 사용했다.",
        "",
        "## 선택 결과",
        "",
        "| 선택 기준 | Epoch | Step | Train 도너 AUROC | Validation 도너 AUROC | Test 도너 AUROC | Test RNA 복원 MSE | Test 세포 유형 정확도 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in POLICIES:
        policy = policies[name]
        test_recon = policy["test_reconstruction"]
        lines.append("| " + " | ".join([
            POLICY_LABELS[name], str(policy["selected_epoch"]), str(policy["selected_step"]),
            _number(_metric(policy, "train")), _number(_metric(policy, "validation")),
            _number(_metric(policy, "test")), _number(test_recon.get("reconstruction_MSE")),
            _number(test_recon.get("celltype_accuracy"), percentage=True),
        ]) + " |")

    lines += [
        "",
        "Train 도너 AUROC는 질환 축을 만든 train 도너를 다시 채점한 학습 내 평가다. Validation·test의 일반화 성능과 구분한다. 도너 AUROC는 세포 유형별 도너 평균 임베딩을 train-only ASD−Control 축에 투영한 값의 AUROC를 유형 간 단순 평균한 것이다.",
        "",
    ]
    val_c, val_r = _metric(clinical, "validation"), _metric(recon, "validation")
    test_c, test_r = _metric(clinical, "test"), _metric(recon, "test")
    if _finite_pair(val_c, val_r):
        lines.append(f"Clinical 선택 − 복원 선택의 validation macro AUROC 차이는 **{float(val_c) - float(val_r):+.4f}**다.")
    if _finite_pair(test_c, test_r):
        difference = float(test_c) - float(test_r)
        lines.append(f"두 사전 정의 정책의 최종 test macro AUROC 차이는 **{difference:+.4f}**다.")
        if difference <= 0:
            lines.append("이번 test 결과에서는 clinical 선택 정책의 개선이 관측되지 않았다. 이 결과를 유지하며 test에서 더 높은 정책이나 epoch로 다시 선택하지 않았다.")
        else:
            lines.append("이번 test 표본에서는 clinical 선택 정책의 점추정이 높았다. 단일 seed·소규모 도너의 한 번의 결과이므로 재현된 개선이나 일반화 우위를 확정하지 않는다.")
    if int(clinical["selected_epoch"]) == int(recon["selected_epoch"]):
        lines.append("두 정책이 같은 epoch를 선택했다. 따라서 이번 실행에서는 선택 기준 변경이 서로 다른 checkpoint를 만들지 않았다.")

    lines += [
        "",
        "## Epoch별 validation 경로",
        "",
        "![Epoch별 validation 도너 AUROC와 RNA 복원 MSE](figures/selection_validation_curves.png)",
        "",
        "| Epoch | Step | Validation 도너 macro AUROC | Validation RNA 복원 MSE | Validation 세포 유형 정확도 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in epochs:
        lines.append("| " + " | ".join([
            str(row["epoch"]), str(row.get("step", "")), _number(row["clinical"]["clinical_macro"]),
            _number(row["validation"]["reconstruction_MSE"]),
            _number(row["validation"].get("celltype_accuracy"), percentage=True),
        ]) + " |")

    lines += [
        "",
        "## 세포 유형별 도너 AUROC",
        "",
        "| 선택 기준 | 분할 | 세포 유형 | AUROC | ASD 도너 | Control 도너 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for name in POLICIES:
        for split, split_label in (("train", "Train"), ("validation", "Validation"), ("test", "Test")):
            metrics = policies[name]["donor_metrics"][split]
            by_type = metrics.get("clinical_by_celltype", {})
            counts = metrics.get("clinical_donor_counts_by_celltype", {})
            for cell_type in sorted(set(by_type) | set(counts)):
                count = counts.get(cell_type, {})
                value = by_type.get(cell_type, count.get("auroc"))
                lines.append("| " + " | ".join([
                    POLICY_LABELS[name], split_label, str(cell_type).replace("|", "\\|"), _number(value),
                    str(count.get("n_asd", "")), str(count.get("n_ctrl", "")),
                ]) + " |")

    selected_epochs = f"clinical epoch {clinical['selected_epoch']} / reconstruction epoch {recon['selected_epoch']}"
    lines += [
        "",
        "## 실험 조건과 해석 범위",
        "",
        f"- Backbone/prior: `{settings.get('backbone', 'transformer')}` / `{settings.get('prior', 'both')}`; seed `{settings.get('seed', 0)}`; epoch 상한 `{settings.get('epochs', len(epochs))}`; batch size `{settings.get('batch_size', 16)}`; 전체 학습 update `{comparison.get('total_training_steps', '미기록')}`.",
        "- 두 정책은 같은 학습 경로를 공유한다. 선택 기준 외의 학습 loss·입력·도너 분할·optimizer·학습률 schedule을 바꾸지 않는 비교다.",
        "- Clinical 축의 ASD−Control 방향은 train 도너만으로 정했다. Validation·test 점수 방향을 뒤집거나 해당 도너로 축을 다시 적합하지 않는다.",
        "- 혼합 진단 도너와 Dup15q를 ASD–Control 평가에서 제외하며, 유형별 최소 10세포 조건을 유지한다.",
        "- Validation은 17도너의 작은 표본이고 Pvalb의 유효 도너 수는 더 작을 수 있다. 단일 seed 결과만으로 일반화 성능이나 선택 정책의 우위를 확정할 수 없다. 이 보고서는 기록되지 않은 신뢰구간을 생성하거나 유의성을 주장하지 않는다.",
        f"- Test 평가 전에 두 정책의 checkpoint 선택을 고정했다({selected_epochs}). 두 정책의 test 수치는 사전 정의된 선택 절차의 최종 평가이며, test를 확인한 뒤 epoch·정책을 재선택하지 않았다.",
        "- 원본 HJL v0 보고서의 validation macro AUROC **0.5608**은 완료된 이전 실행의 참고값이다. 이번 결과는 별도 재학습이며, 그 역사적 수치와의 차이를 선택 기준 하나의 효과로 단정하지 않는다. 선택 기준 효과의 직접 비교는 이번 동일 경로에서 고른 두 checkpoint 사이의 차이다.",
        "- DG 학습 연결 AUROC와 도너 진단 AUROC는 다른 과제다. 높은 학습 연결 회복 성능을 환자 진단 일반화 성능으로 해석하지 않는다.",
        "- 개선이 없거나 성능이 낮아진 결과도 그대로 보고하며, 결과에 따라 대조군·분할·평가 기준을 변경하지 않는다.",
        "",
        "## 수치와 설정",
        "",
        "- [최종 정책별 비교 JSON](../results/comparison.json)",
        "- [Epoch별 원기록](../results/epochs.jsonl)",
        "- [실행 설정](../settings.json)",
    ]
    original = root.parents[1] / "v0/reports/v0_transformer_both_raw_s0/report.md"
    if original.is_file():
        lines.append(f"- [원본 HJL v0 보고서]({_relative_link(original, report_dir)})")
    for name in POLICIES:
        checkpoint = root / "results" / f"best_{'clinical' if name == 'clinical' else 'recon'}.pt"
        if checkpoint.is_file():
            lines.append(f"- [{POLICY_LABELS[name]} checkpoint]({_relative_link(checkpoint, report_dir)})")
    lines += ["", "본 보고서는 저장된 결과 JSON만 읽어 작성했다. RNA 입력을 다시 읽거나 점수를 재산출하지 않았다.", ""]
    report_path = report_dir / "report.md"
    _atomic_text(report_path, "\n".join(lines))
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    report = build_report(args.root)
    print(json.dumps({"report": str(report), "complete": True}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
