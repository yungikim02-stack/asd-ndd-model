"""Paired test-donor uncertainty for two already-fixed checkpoint policies.

This postprocessing program never reads model weights, fits a disease axis, or
chooses a checkpoint.  It accepts only a completed comparison whose selections
were frozen before test evaluation.  It resamples the same diagnosis-stratified
donor draws for both policies and all cell types, preserving the dependence
between multiple cell-type observations from the same donor.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.metrics import roc_auc_score


POLICIES = ("clinical", "reconstruction")
DEFAULT_DRAWS = 2000
DEFAULT_SEED = 20261203


def _key(value):
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("donor_code must be an integer or string")
    return json.dumps(value, ensure_ascii=False)


def _read_test_rows(comparison):
    if comparison.get("complete") is not True:
        raise ValueError("comparison.json must describe a completed experiment")
    if comparison.get("selection_frozen_before_test") is not True:
        raise ValueError("Checkpoint selections must be frozen before test evaluation")
    if comparison.get("test_used_for_checkpoint_selection") is not False:
        raise ValueError("Test data must not have been used for checkpoint selection")
    if comparison.get("training_loss_unchanged") is not True:
        raise ValueError("The comparison must preserve the original training loss")

    policies = comparison.get("policies")
    if not isinstance(policies, dict) or any(p not in policies for p in POLICIES):
        raise ValueError("Both clinical and reconstruction policies are required")
    parsed = {}
    expected_names = None
    donor_labels = {}
    for policy in POLICIES:
        record = policies[policy]
        for field in ("selected_epoch", "selected_step"):
            if isinstance(record.get(field), bool) or not isinstance(record.get(field), int) or record[field] < 1:
                raise ValueError(f"{policy} must identify its selected epoch and step")
        metrics = record.get("donor_metrics", {})
        if metrics.get("test_used_for_checkpoint_selection") is not False:
            raise ValueError(f"{policy} donor metrics do not confirm test-independent selection")
        test = metrics.get("test", {})
        if test.get("all_cell_types_valid") is not True:
            raise ValueError(f"{policy} must have valid test scores for every cell type")
        source_rows = test.get("clinical_donor_scores_by_celltype")
        if not isinstance(source_rows, dict) or len(source_rows) != 3:
            raise ValueError("Exactly the three prespecified cell types are required")
        names = tuple(sorted(source_rows))
        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise ValueError("Policies have different cell types")
        parsed[policy] = {}
        for name in names:
            rows = source_rows[name]
            if not isinstance(rows, list):
                raise ValueError("Cell-type donor scores must be a list")
            mapping = {}
            for row in rows:
                donor = _key(row.get("donor_code"))
                label = row.get("diagnosis")
                if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
                    raise ValueError("Test diagnoses must be Control=0 or ASD=1")
                score = row.get("score")
                if isinstance(score, bool) or not isinstance(score, (int, float)) or not np.isfinite(score):
                    raise ValueError("Every test score must be finite")
                if donor in mapping:
                    raise ValueError(f"Duplicate donor in {policy}/{name}")
                if donor in donor_labels and donor_labels[donor] != label:
                    raise ValueError("A donor has inconsistent diagnoses across policies or cell types")
                donor_labels[donor] = label
                mapping[donor] = (label, float(score))
            labels = [item[0] for item in mapping.values()]
            if labels.count(0) < 2 or labels.count(1) < 2:
                raise ValueError(f"{policy}/{name} needs at least two observed donors per diagnosis")
            parsed[policy][name] = mapping

    for name in expected_names:
        a, b = (parsed[p][name] for p in POLICIES)
        if set(a) != set(b):
            raise ValueError(f"Policies have different observed donors for {name}")
        if any(a[d][0] != b[d][0] for d in a):
            raise ValueError(f"Policies have different diagnoses for {name}")

    donors = tuple(sorted(donor_labels))
    labels = np.asarray([donor_labels[d] for d in donors], dtype=np.int64)
    matrices = {}
    for policy in POLICIES:
        matrices[policy] = np.asarray([
            [parsed[policy][name][d][1] if d in parsed[policy][name] else np.nan for d in donors]
            for name in expected_names], dtype=np.float64)
    same_selection = all(policies["clinical"][f] == policies["reconstruction"][f]
                         for f in ("selected_epoch", "selected_step"))
    declared_same_weights = same_selection or any(
        policies[p].get("same_weights_as_other_policy") is True for p in POLICIES)
    scores_identical = np.array_equal(matrices["clinical"], matrices["reconstruction"], equal_nan=True)
    if declared_same_weights and not scores_identical:
        raise ValueError("Policies declared to share weights have different test donor scores")
    return expected_names, donors, labels, matrices, declared_same_weights, scores_identical


def paired_test_uncertainty(comparison, *, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """Compute paired percentile CIs from stored test scores only.

    ``draws`` is the number attempted, not the number accepted.  A whole draw is
    skipped if any of the three cell types loses a diagnosis after its missing
    donors are removed.  This keeps every accepted macro based on all three
    prespecified types.  Reported intervals condition on these fitted models
    and this one training seed; they do not cover training-seed variability.
    """
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError("draws must be a positive integer")
    names, donors, labels, scores, same_weights, scores_identical = _read_test_rows(comparison)
    indices = np.arange(len(donors))
    groups = [indices[labels == d] for d in (0, 1)]
    observed = {}
    for policy in POLICIES:
        values = []
        for c in range(len(names)):
            keep = np.isfinite(scores[policy][c])
            values.append(float(roc_auc_score(labels[keep], scores[policy][c, keep])))
        observed[policy] = np.asarray(values)
        stored = comparison["policies"][policy]["donor_metrics"]["test"]
        if not np.isclose(float(stored.get("clinical_macro", np.nan)), np.mean(values), atol=1e-12, rtol=0):
            raise ValueError(f"{policy} reported macro AUROC does not match its stored donor scores")
        for c, name in enumerate(names):
            given = stored.get("clinical_by_celltype", {}).get(name)
            if given is None or not np.isclose(float(given), values[c], atol=1e-12, rtol=0):
                raise ValueError(f"{policy}/{name} reported AUROC does not match its stored donor scores")

    rng = np.random.default_rng(seed)
    samples = {p: [] for p in POLICIES}
    skipped_by_type = {name: 0 for name in names}
    for _ in range(draws):
        # One donor draw is shared by both policies and every cell type.
        chosen = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        usable = []
        failed = []
        for c, name in enumerate(names):
            keep = np.isfinite(scores["clinical"][c, chosen])
            selected = chosen[keep]
            usable.append(selected)
            if len(np.unique(labels[selected])) != 2:
                skipped_by_type[name] += 1
                failed.append(name)
        if failed:
            continue
        for policy in POLICIES:
            samples[policy].append([float(roc_auc_score(labels[selected], scores[policy][c, selected]))
                                    for c, selected in enumerate(usable)])
    accepted = len(samples["clinical"])
    if accepted == 0:
        raise ValueError("No bootstrap draw retained both diagnoses in all three cell types")
    samples = {policy: np.asarray(values, dtype=np.float64) for policy, values in samples.items()}
    delta_samples = samples["clinical"] - samples["reconstruction"]

    def estimate_ci(value, values):
        return {"estimate": float(value), "ci95": [float(x) for x in np.quantile(values, [0.025, 0.975])]}

    by_type = {}
    for c, name in enumerate(names):
        keep = np.isfinite(scores["clinical"][c])
        by_type[name] = {
            "n_asd": int(np.sum(labels[keep] == 1)),
            "n_ctrl": int(np.sum(labels[keep] == 0)),
            "missing_from_global_donor_union": int(np.sum(~keep)),
            **{policy: estimate_ci(observed[policy][c], samples[policy][:, c]) for policy in POLICIES},
            "delta_clinical_minus_reconstruction": estimate_ci(
                observed["clinical"][c] - observed["reconstruction"][c], delta_samples[:, c]),
        }
    macro = {policy: estimate_ci(np.mean(observed[policy]), samples[policy].mean(axis=1)) for policy in POLICIES}
    macro["delta_clinical_minus_reconstruction"] = estimate_ci(
        np.mean(observed["clinical"] - observed["reconstruction"]), delta_samples.mean(axis=1))
    return {
        "complete": True,
        "evaluation_split": "test",
        "selection_frozen_before_test": True,
        "test_used_for_checkpoint_selection": False,
        "method": "diagnosis-stratified paired donor percentile bootstrap; common draws across policies and cell types",
        "bootstrap_seed": int(seed),
        "attempted_draws": draws,
        "valid_draws": accepted,
        "skipped_draws": draws - accepted,
        "skipped_draws_by_celltype": skipped_by_type,
        "n_unique_test_donors": len(donors),
        "n_asd_in_donor_union": int(np.sum(labels == 1)),
        "n_ctrl_in_donor_union": int(np.sum(labels == 0)),
        "cell_types": list(names),
        "selected_checkpoints": {p: {k: comparison["policies"][p][k]
                                      for k in ("selected_epoch", "selected_step")} for p in POLICIES},
        "same_weights_declared": same_weights,
        "test_scores_identical": scores_identical,
        "macro": macro,
        "by_celltype": by_type,
        "limitations": [
            "Intervals condition on the two fixed checkpoints and one training seed; training-seed uncertainty is not estimated.",
            "No validation confidence interval or validation-selection-bias correction is claimed.",
            "Every accepted macro uses all three cell types; draws losing a diagnosis in any type are excluded and counted.",
            "Bootstrap uncertainty does not establish external-cohort generalization or correct cohort confounding.",
        ],
    }


def render_uncertainty(result):
    def formatted(item):
        lo, hi = item["ci95"]
        return f"{item['estimate']:.4f} [{lo:.4f}, {hi:.4f}]"

    lines = [
        "# 고정 checkpoint의 test 도너 AUROC 불확실성",
        "",
        "학습과 validation 모델 선택을 마친 두 checkpoint의 저장된 test 도너 점수만 사용했다. 이 분석은 checkpoint를 재선택하거나 질환 축을 다시 학습하지 않는다.",
        "",
        "| 평가 | Clinical 선택 | 복원 MSE 선택 | 차이: Clinical − 복원 |",
        "|---|---:|---:|---:|",
        "| 3개 유형 Macro | " + " | ".join(formatted(result["macro"][k]) for k in (*POLICIES, "delta_clinical_minus_reconstruction")) + " |",
    ]
    for name in result["cell_types"]:
        values = result["by_celltype"][name]
        lines.append("| " + name + " | " + " | ".join(formatted(values[k]) for k in (*POLICIES, "delta_clinical_minus_reconstruction")) + " |")
    lines.extend([
        "",
        "대괄호는 도너 단위 paired bootstrap의 95% percentile 구간이다. ASD·Control 도너를 각각 원래 수만큼 복원추출하고, 같은 도너 추출을 두 정책과 세 세포 유형에 공통으로 적용했다. 특정 유형에 없는 도너는 그 유형에서 제외했다.",
        "",
        f"- 도너 합집합: {result['n_unique_test_donors']}명(ASD {result['n_asd_in_donor_union']}, Control {result['n_ctrl_in_donor_union']}).",
        f"- 재표집: {result['attempted_draws']}회 시도, {result['valid_draws']}회 유효, {result['skipped_draws']}회 제외. Seed는 {result['bootstrap_seed']}다.",
        "- 한 유형이라도 ASD 또는 Control이 없어지는 재표집은 전체 macro 계산에서 제외했다. 유형별 해당 횟수는 " + ", ".join(f"{k}: {v}" for k, v in result["skipped_draws_by_celltype"].items()) + "이다.",
        "- 이 구간은 고정된 모델과 현재 test 도너 표본에 조건부인 불확실성이다. 학습 seed 변동이나 외부 코호트 일반화는 평가하지 않는다.",
        "- Validation 성능의 선택 편향을 보정한 구간으로 해석하지 않는다. Test 결과를 본 뒤 checkpoint나 선택 정책을 바꾸지 않는다.",
    ])
    if result["same_weights_declared"]:
        lines.extend(["", "두 정책이 동일한 가중치를 선택했고 저장된 도너 점수도 같다. 따라서 차이와 그 paired 구간은 0이다."])
    return "\n".join(lines) + "\n"


def build_uncertainty(experiment_root, *, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    root = Path(experiment_root).resolve()
    source = root / "results/comparison.json"
    raw = source.read_bytes()
    comparison = json.loads(raw)
    result = paired_test_uncertainty(comparison, draws=draws, seed=seed)
    result["source"] = str(source)
    result["source_sha256"] = hashlib.sha256(raw).hexdigest()
    result["created_KST"] = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
    output = root / "analysis/paired_uncertainty.json"
    report = root / "report/uncertainty.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    report.write_text(render_uncertainty(result))
    return output, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    output, report = build_uncertainty(args.root, draws=args.draws, seed=args.seed)
    print(json.dumps({"complete": True, "analysis": str(output), "report": str(report)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
