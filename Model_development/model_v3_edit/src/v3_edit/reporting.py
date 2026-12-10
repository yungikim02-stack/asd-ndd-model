"""Report-only, donor-paired evaluation of the fixed-v3 E1 loss ablation.

No model, corrected-expression array, CUDA context or previous-version runner is
loaded here. All biological resampling is at donor level. A single stratified
donor draw is shared across every arm and seed, and metrics are averaged over
the prespecified seeds AFTER computing each seed's donor metric.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


ARMS = ("full", "no_attribute", "no_feature", "relation_only")
SEEDS = (20261126, 20261127, 20261128)
METRICS = ("auroc_ovr_macro", "balanced_accuracy", "macro_f1")
TITLES = {"auroc_ovr_macro": "Macro OVR AUROC", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro F1"}
ARM_NAMES = {"full": "Full", "no_attribute": "No attribute", "no_feature": "No feature", "relation_only": "Relation only"}
ARM_KOREAN = {"full": "원래 손실 전체", "no_attribute": "속성 손실 제거", "no_feature": "복원 손실 제거", "relation_only": "관계 손실만"}
COLORS = {"full": "#24669b", "no_attribute": "#d58c28", "no_feature": "#2d8a73", "relation_only": "#975ba1"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _tsv(path, frame):
    temporary = path.with_name(path.name + ".partial")
    frame.to_csv(temporary, sep="\t", index=False)
    temporary.replace(path)


def _resolve(root, value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def metric_values(truth, probabilities):
    """Same donor metrics as v0 train_model.classification_metrics, in NumPy.

    Pairwise rank AUC handles exact ties without changing their ordering. This
    implementation also permits cheap, mathematically equivalent weighted
    donor bootstrap draws without repeatedly fitting/thresholding anything.
    """
    truth = np.asarray(truth, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    _require(probabilities.ndim == 2 and len(truth) == len(probabilities) and len(truth) > 0,
             "Nonempty donor truth and [donors, classes] probabilities required")
    classes = probabilities.shape[1]
    _require(np.isfinite(probabilities).all() and (probabilities >= 0).all()
             and np.allclose(probabilities.sum(1), 1, atol=1e-5), "Invalid donor probabilities")
    _require(((truth >= 0) & (truth < classes)).all(), "Diagnosis index outside class vocabulary")
    prediction = probabilities.argmax(1)
    confusion = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(confusion, (truth, prediction), 1)
    row = confusion.sum(1)
    col = confusion.sum(0)
    tp = np.diag(confusion)
    recall = np.divide(tp, row, out=np.zeros(classes, dtype=float), where=row > 0)
    f1 = np.divide(2 * tp, row + col, out=np.zeros(classes, dtype=float), where=row + col > 0)
    auc = {}
    for label in range(classes):
        positive = truth == label
        if positive.any() and (~positive).any():
            difference = probabilities[positive, label, None] - probabilities[~positive, label][None, :]
            auc[str(label)] = float(((difference > 0) + .5 * (difference == 0)).mean())
    _require(auc, "Macro OVR AUROC needs at least two diagnosis classes in this split")
    nll = -np.log(np.clip(probabilities[np.arange(len(truth)), truth], 1e-12, 1))
    return {"donors": len(truth), "auroc_ovr_macro": float(np.mean(list(auc.values()))),
            "balanced_accuracy": float(recall[row > 0].mean()), "macro_f1": float(f1.mean()),
            "accuracy": float((prediction == truth).mean()),
            "macro_donor_class_ce": float(np.mean([nll[truth == label].mean() for label in np.unique(truth)])),
            "auroc_ovr_by_class": auc, "recall_by_class": {str(i): float(recall[i]) for i in range(classes)},
            "confusion_matrix": confusion.tolist(),
            "donor_counts_by_class": {str(i): int(row[i]) for i in range(classes)}}


def _bootstrap_counts(truth, repetitions, seed):
    """Class-stratified donor multiplicities, preserving observed class sizes."""
    rng = np.random.default_rng(seed)
    truth = np.asarray(truth)
    counts = np.zeros((repetitions, len(truth)), dtype=np.int64)
    for label in np.unique(truth):
        positions = np.flatnonzero(truth == label)
        counts[:, positions] = rng.multinomial(len(positions), np.full(len(positions), 1 / len(positions)), size=repetitions)
    return counts


def bootstrap_metric_values(truth, probabilities, counts):
    """Return [bootstrap draw, METRICS] using exact repeated-donor weights."""
    truth = np.asarray(truth, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=float)
    counts = np.asarray(counts)
    _require(counts.ndim == 2 and counts.shape[1] == len(truth), "Bootstrap donor shape mismatch")
    classes = probabilities.shape[1]
    prediction = probabilities.argmax(1)
    present = np.unique(truth)
    aucs = []
    recalls = []
    f1s = []
    for label in range(classes):
        positive = truth == label
        selected = prediction == label
        tp = counts[:, positive & selected].sum(1)
        actual = counts[:, positive].sum(1)
        called = counts[:, selected].sum(1)
        f1s.append(np.divide(2 * tp, actual + called, out=np.zeros(len(counts)), where=actual + called > 0))
        if positive.any():
            recalls.append(tp / actual)
        if positive.any() and (~positive).any():
            delta = probabilities[positive, label, None] - probabilities[~positive, label][None, :]
            wins = (delta > 0) + .5 * (delta == 0)
            numerator = np.einsum("bi,ij,bj->b", counts[:, positive], wins, counts[:, ~positive], optimize=True)
            aucs.append(numerator / (actual * counts[:, ~positive].sum(1)))
    _require(len(present) >= 2 and aucs, "Bootstrap AUROC requires at least two classes")
    return np.stack((np.mean(aucs, axis=0), np.mean(recalls, axis=0), np.mean(f1s, axis=0)), axis=1)


def _markdown_table(columns, rows):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |" for row in rows]
    return "\n".join(lines)


def _figures(report, seed_table, comparisons, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    folder = report / "figures"
    folder.mkdir(exist_ok=True)
    outputs = []

    def save(fig, name):
        for extension in ("png", "pdf"):
            path = folder / f"{name}.{extension}"
            temporary = path.with_name(path.name + ".partial")
            fig.savefig(temporary, format=extension, dpi=220, bbox_inches="tight")
            temporary.replace(path)
            outputs.append(path)
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7), sharey=True)
    for row, split in enumerate(("val", "test")):
        for column, metric in enumerate(METRICS):
            ax = axes[row, column]
            for x, arm in enumerate(ARMS):
                values = seed_table.loc[(seed_table.split == split) & (seed_table.arm == arm), metric].to_numpy()
                ax.bar(x, values.mean(), width=.64, color=COLORS[arm], alpha=.78)
                ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt="none", color="#25313c", capsize=4, lw=1.2)
                offsets = np.linspace(-.12, .12, len(values))
                ax.scatter(x + offsets, values, s=21, facecolor="white", edgecolor="#25313c", zorder=3)
            ax.set_ylim(0, 1.05)
            ax.set_xticks(range(len(ARMS)), [ARM_NAMES[a] for a in ARMS], rotation=19, ha="right")
            ax.set_title(f"{'Validation' if split == 'val' else 'Test (exploratory)'}: {TITLES[metric]}")
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.18)
    fig.suptitle("Fixed-v3 E1 loss ablation: paired seeds, donor-level metrics", y=1.01)
    fig.text(.5, -.02, "Bars: seed mean; error bars: seed SD; points: individual prespecified seeds. Validation selects checkpoints; test is descriptive.", ha="center", fontsize=9)
    fig.tight_layout()
    save(fig, "performance_summary")

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for row, split in enumerate(("val", "test")):
        for column, metric in enumerate(METRICS):
            ax = axes[row, column]
            frame = comparisons.loc[(comparisons.split == split) & (comparisons.metric == metric)]
            for y, item in enumerate(frame.itertuples()):
                color = "#525b66" if item.contrast_type == "factorial_interaction" else COLORS[item.arm]
                ax.plot([item.ci95_low, item.ci95_high], [y, y], color=color, lw=2)
                ax.plot(item.estimate, y, "o", color=color, ms=6)
            ax.axvline(0, color="#6f7880", ls="--", lw=1)
            ax.set_yticks(range(len(frame)), ["2×2 interaction" if r.contrast_type == "factorial_interaction" else ARM_NAMES[r.arm] + " − Full" for r in frame.itertuples()])
            ax.invert_yaxis()
            ax.set_title(f"{'Validation' if split == 'val' else 'Test (exploratory)'}: {TITLES[metric]}")
            ax.set_xlabel("Difference; paired donor-bootstrap 95% CI", fontsize=9)
            ax.grid(axis="x", alpha=.18)
    fig.suptitle("Shared, class-stratified donor resampling across all arms and seeds", y=1.01)
    fig.tight_layout()
    save(fig, "paired_differences")

    # Display the RAW shared objective components, never compare the four
    # differently defined total E1 losses as though their scales were equal.
    panels = (("E1", "feature_loss", "E1 raw reconstruction loss"),
              ("E1", "attribute_loss", "E1 raw attribute loss"),
              ("E1", "relation_loss", "E1 raw GG+DG relation loss"),
              ("E2", "classification_loss", "E2 classification CE"),
              ("E2", "contrastive_loss", "E2 donor SupCon"))
    curves = {}
    for arm, seed, run in runs:
        candidates = [run / "prior/training.tsv", run / "E1/prior/training.tsv", run / "E1/training.tsv"]
        e1 = next((p for p in candidates if p.is_file()), None)
        for stage, path in (("E1", e1), ("E2", run / "training.tsv")):
            if path is not None and path.is_file():
                frame = pd.read_csv(path, sep="\t")
                if "update" in frame:
                    curves[(stage, arm, seed)] = frame
    if curves:
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7))
        for ax, (stage, metric, title) in zip(axes.flat, panels):
            for arm in ARMS:
                if stage == "E1" and ((metric == "feature_loss" and arm in ("no_feature", "relation_only"))
                                      or (metric == "attribute_loss" and arm in ("no_attribute", "relation_only"))):
                    # Disabled objectives are logged as zero without being
                    # evaluated. Such zeros are not measured improvements.
                    continue
                arrays = []
                for key, frame in curves.items():
                    if key[:2] == (stage, arm) and metric in frame:
                        arrays.append(frame[["update", metric]].rename(columns={metric: str(key[2])}).set_index("update"))
                if arrays:
                    merged = pd.concat(arrays, axis=1).sort_index()
                    ax.plot(merged.index, merged.mean(axis=1), color=COLORS[arm], lw=1.35, label=ARM_NAMES[arm])
            ax.set_title(title)
            ax.set_xlabel("Update")
            ax.grid(alpha=.18)
        axes.flat[-1].axis("off")
        unique = {}
        for ax in axes.flat:
            handles, labels = ax.get_legend_handles_labels()
            unique.update(zip(labels, handles))
        if unique:
            axes.flat[-1].legend([unique[ARM_NAMES[a]] for a in ARMS if ARM_NAMES[a] in unique],
                                [ARM_NAMES[a] for a in ARMS if ARM_NAMES[a] in unique], loc="center", frameon=False)
        fig.suptitle("Active unweighted objective components (seed means; disabled terms omitted)", y=1.01)
        fig.tight_layout()
        save(fig, "learning_curves")
    return outputs


def build_report(root, settings):
    """Validate all twelve completed runs, recompute metrics, and save reports."""
    root = Path(root).resolve()
    output = _resolve(root, settings.get("output", "results/loss_ablation_20261203"))
    report = _resolve(root, settings.get("report", "reports/loss_ablation_20261203"))
    _require(output.is_relative_to(root) and report.is_relative_to(root), "Report and results must remain inside this independent project")
    _require(tuple(settings.get("arms", ARMS)) == ARMS, "Expected the four prespecified E1 loss conditions")
    seeds = tuple(int(s) for s in settings.get("seeds", SEEDS))
    _require(len(seeds) >= 2 and len(set(seeds)) == len(seeds), "At least two distinct paired model seeds required")
    repeats = int(settings.get("bootstrap_replicates", settings.get("report_bootstraps", 1999)))
    _require(repeats >= 20, "At least 20 donor-bootstrap repetitions required")
    bootstrap_seed = int(settings.get("bootstrap_seed", settings.get("report_bootstrap_seed", 20261203)))
    index = _read_json(output / "training_runs.json")
    _require(index.get("complete", True) is True, "All runs must finish before the final report")
    items = index["runs"]
    lookup = {(str(r["arm"]), int(r["seed"])): r for r in items}
    expected = {(a, s) for a in ARMS for s in seeds}
    _require(len(items) == len(lookup) and set(lookup) == expected, "Incomplete or duplicate arm/seed run matrix")
    metadata_path = output / "metadata.tsv"
    metadata = pd.read_csv(metadata_path, sep="\t", dtype={"donor_id": str}, keep_default_na=False)
    _require({"donor_id", "model_split", "class_index"} <= set(metadata), "Shared metadata lacks donor/split/diagnosis")
    for column in ("model_split", "class_index"):
        _require(metadata.groupby("donor_id")[column].nunique().max() == 1, "A donor crosses split or diagnosis labels")
    donors = metadata[["donor_id", "model_split", "class_index"]].drop_duplicates()
    sources = {str(metadata_path): _sha(metadata_path), str(output / "training_runs.json"): _sha(output / "training_runs.json")}
    seed_rows = []
    prior_rows = []
    predictions = {}
    run_paths = []
    classes = None
    for arm in ARMS:
        for seed in seeds:
            run = Path(lookup[(arm, seed)]["path"])
            if not run.is_absolute():
                run = root / run if (root / run).exists() else output / run
            run = run.resolve()
            _require(run.is_relative_to(output), "Run path must remain in this new experiment's results")
            run_paths.append((arm, seed, run))
            prior_candidates = (run / "prior/prior_manifest.json", run / "E1/prior/prior_manifest.json")
            prior_path = next((p for p in prior_candidates if p.is_file()), None)
            if prior_path is not None:
                prior = _read_json(prior_path)
                coverage = {k: value for k, value in prior.items()
                            if ("valid_anchors" in k or "valid_anchor" in k)
                            and isinstance(value, (int, float))}
                prior_rows.append({"arm": arm, "seed": seed, "updates": int(prior.get("updates", 1000)), **coverage})
                sources[str(prior_path)] = _sha(prior_path)
            for training_path in (run / "training.tsv", run / "prior/training.tsv", run / "E1/prior/training.tsv", run / "E1/training.tsv"):
                if training_path.is_file():
                    sources[str(training_path)] = _sha(training_path)
            evaluation_path = run / "evaluation.json"
            evaluation = _read_json(evaluation_path)
            _require(evaluation.get("test_used_for_selection") is False, "Run must explicitly prohibit test-based checkpoint selection")
            _require("validation" in str(evaluation.get("selection", "")).lower(), "Checkpoint selection must use validation")
            sources[str(evaluation_path)] = _sha(evaluation_path)
            for split in ("val", "test"):
                path = run / f"{split}_donor_predictions.tsv"
                frame = pd.read_csv(path, sep="\t", dtype={"donor_id": str}, keep_default_na=False)
                _require({"donor_id", "class_index"} <= set(frame) and frame.donor_id.is_unique, "Exactly one prediction row per donor required")
                columns = sorted((c for c in frame if c.startswith("probability_")), key=lambda c: int(c.rsplit("_", 1)[1]))
                _require(columns == [f"probability_{i}" for i in range(len(columns))] and len(columns) >= 2, "Contiguous all-class probability columns required")
                if classes is None:
                    classes = len(columns)
                _require(len(columns) == classes, "Class universe changed across runs")
                expected_donors = donors.loc[donors.model_split.eq(split)].set_index("donor_id").class_index.astype(int)
                _require(set(frame.donor_id) == set(expected_donors.index), "Predictions must cover all shared held-out donors")
                frame = frame.set_index("donor_id").loc[sorted(expected_donors.index)]
                truth = frame.class_index.to_numpy(dtype=int)
                _require(np.array_equal(truth, expected_donors.loc[frame.index].to_numpy()), "Prediction diagnoses differ from immutable shared metadata")
                probabilities = frame[columns].to_numpy(dtype=float)
                values = metric_values(truth, probabilities)
                recorded = evaluation["splits"][split]
                for metric in (*METRICS, "macro_donor_class_ce"):
                    _require(recorded.get(metric) is not None and np.isclose(values[metric], recorded[metric], atol=1e-8, rtol=1e-8), f"Stored/recomputed {split} {metric} differ in {arm}/{seed}")
                row = {"arm": arm, "seed": seed, "split": split, "n_donors": len(truth),
                       "best_update": int(evaluation.get("best_update", -1)),
                       **{m: values[m] for m in (*METRICS, "accuracy", "macro_donor_class_ce")}}
                row.update({"recall_" + str(i): values["recall_by_class"][str(i)] for i in range(classes)})
                seed_rows.append(row)
                predictions[(split, arm, seed)] = (truth, probabilities)
                sources[str(path)] = _sha(path)
    seed_frame = pd.DataFrame(seed_rows)
    summary_rows = []
    for split in ("val", "test"):
        for arm in ARMS:
            selected = seed_frame.loc[(seed_frame.split == split) & (seed_frame.arm == arm)]
            row = {"arm": arm, "split": split, "n_seeds": len(seeds), "n_donors": int(selected.n_donors.iloc[0])}
            for metric in (*METRICS, "accuracy", "macro_donor_class_ce", *(f"recall_{i}" for i in range(classes))):
                row[metric + "_mean"] = float(selected[metric].mean())
                row[metric + "_sd"] = float(selected[metric].std(ddof=1))
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    comparison_rows = []
    for split_number, split in enumerate(("val", "test")):
        truth = predictions[(split, "full", seeds[0])][0]
        counts = _bootstrap_counts(truth, repeats, bootstrap_seed + split_number)
        boot = {}
        point = {}
        for arm in ARMS:
            boot[arm] = []
            point[arm] = []
            for seed in seeds:
                y, probabilities = predictions[(split, arm, seed)]
                _require(np.array_equal(y, truth), "Paired donor order differs across seeds or conditions")
                boot[arm].append(bootstrap_metric_values(y, probabilities, counts))
                actual = metric_values(y, probabilities)
                point[arm].append(np.array([actual[m] for m in METRICS]))
            boot[arm] = np.stack(boot[arm])
            point[arm] = np.stack(point[arm])
        contrasts = [(a, "vs_full", {a: 1, "full": -1}) for a in ARMS if a != "full"]
        contrasts.append(("interaction", "factorial_interaction", {"full": 1, "no_attribute": -1, "no_feature": -1, "relation_only": 1}))
        for arm, contrast_type, coefficients in contrasts:
            seed_difference = sum(coefficient * point[a] for a, coefficient in coefficients.items())
            boot_difference = sum(coefficient * boot[a] for a, coefficient in coefficients.items()).mean(axis=0)
            for column, metric in enumerate(METRICS):
                low, high = np.quantile(boot_difference[:, column], [.025, .975])
                comparison_rows.append({"split": split, "arm": arm, "baseline": "full" if contrast_type == "vs_full" else "additive_2x2",
                    "contrast_type": contrast_type, "metric": metric, "n_donors": len(truth), "n_seeds": len(seeds),
                    "estimate": float(seed_difference[:, column].mean()), "seed_difference_sd": float(seed_difference[:, column].std(ddof=1)),
                    "ci95_low": float(low), "ci95_high": float(high), "bootstrap_replicates": repeats,
                    "bootstrap_unit": "diagnosis-stratified donor; identical draw across all arms/seeds",
                    "bootstrap_seed": bootstrap_seed + split_number,
                    "contrast": " + ".join(f"{coefficient:+d}*{a}" for a, coefficient in coefficients.items())})
    comparisons = pd.DataFrame(comparison_rows)
    report.mkdir(parents=True, exist_ok=True)
    _tsv(report / "seed_metrics.tsv", seed_frame)
    _tsv(report / "metrics.tsv", summary)
    _tsv(report / "paired_differences.tsv", comparisons)
    if prior_rows:
        _tsv(report / "e1_supervision_coverage.tsv", pd.DataFrame(prior_rows))
    figures = _figures(report, seed_frame, comparisons, run_paths)
    labels = list(settings.get("class_labels", ["Control", "ASD", "Dup15q"] if classes == 3 else [str(i) for i in range(classes)]))
    _require(len(labels) == classes, "Configured class labels differ from prediction columns")
    validation = summary.loc[summary.split.eq("val")].sort_values("auroc_ovr_macro_mean", ascending=False)
    winner = str(validation.iloc[0].arm)
    sections = [
        "# v3 E1 손실 제거 비교",
        "",
        f"작성 시각: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')}",
        "",
        "협업 모델 원본 scVI `corrected_expr`(logCP10k 단위)의 3,000 유전자를 이용하고, latent fusion 없이 RNA readout만 사용하는 v3 `DiseasePriorClassifier` 구조로 비교했다. 조건마다 E1을 다시 학습하여 고정한 뒤 같은 E2 구조·학습 설정·donor 분할·seed를 사용한다. **같은 scVI 자료의 full 기준과 다른 세 조건 사이에서는 활성화한 E1 손실 항만 다르다.** 기존 full-master v3 실행과 비교하면 3,000 유전자·질환2종·scVI 입력이라는 데이터 범위도 달라지므로, 기존 full-master 성능과의 차이를 손실 변경 하나로 해석하지 않는다. 원본 scVI는 이 실험에서 다시 학습하지 않는다.",
        "",
        "입력 readout은 저장된 보정 logCP10k 값 `x`를 직접 사용한 `r_i = (x_i / sum_g x_ig) @ H`다. 이미 저장된 보정 발현에 CP10k나 log1p를 추가 적용하지 않는다. `H`는 해당 조건의 E1 학습 후 고정한 유전자 지식벡터다.",
        "",
        "분석 대상은 진단이 섞인 3 donor를 제외한 69,740세포·93 donor이며 train55/val19/test19 분할을 유지한다. E1의 고정 유전자 우주는3,000개, GG 엣지는7,334개, DG 엣지는445개(ASD442, Dup15q3)다. 원본 scVI는 제외 전96 donor 전체로 적합되어 보정 단계에서는 test donor도 포함하는 transductive 입력이다. 아래의 donor-disjoint 평가는 E2 진단학습의 분리이며, scVI 자체를 새 test cohort에 독립적으로 적합한 결과는 아니다.",
        "",
        f"조건 {len(ARMS)}개 × 미리 정한 seed {len(seeds)}개 = {len(items)}개 실행. Seed: {', '.join(map(str, seeds))}. 분류 순서: {', '.join(labels)}.",
        "",
        _markdown_table(["조건", "E1 목적함수"], [
            ["full", "L_feature + 0.1 L_attribute + L_GG + L_DG"],
            ["no_attribute", "L_feature + L_GG + L_DG"],
            ["no_feature", "0.1 L_attribute + L_GG + L_DG"],
            ["relation_only", "L_GG + L_DG"]]),
        "",
        "`L_feature`는 고정 텍스트 특징을 decoder로 복원하는 cosine 손실이고, `L_attribute`는 원래 v3의 동일 노드 특징에 대한 두 투영을 맞추는 대칭 대조항이다. 별도의 실제 이름–기능설명 쌍으로 입력을 교체하는 v5 실험과 다르다. GG·DG는 관계 대조항이며 GNN 메시지 전달 층은 없다.",
        "",
        "## 평가 단위와 선택 정책",
        "",
        "E2 checkpoint는 validation의 macro donor/class CE가 가장 작은 시점으로 선택한다. 테스트는 선택된 checkpoint에서만 평가한다. 세포를 독립 표본으로 세지 않으며, donor·세포유형·영역별 전체 유효 세포의 임베딩을 평균한 뒤 그룹별 진단 확률을 donor 안에서 동일 가중 평균한다. 학습 bag의 최대32세포 제한은 이 평가에 적용하지 않는다.",
        "",
        _markdown_table(["분할", "donor 수", "진단별 donor 수"], [[split, len(donors.loc[donors.model_split.eq(split)]), ", ".join(f"{labels[i]}={int((donors.loc[donors.model_split.eq(split)].class_index.astype(int) == i).sum())}" for i in range(classes))] for split in ("train", "val", "test")]),
        "",
        "## Seed 평균과 표준편차",
        "",
        "각 지표는 seed별 donor 성능을 먼저 계산한 뒤 평균했다. ±는 seed 사이의 표본 표준편차이며 신뢰구간이 아니다. AUROC는 전체 질환 후보에 대한 class별 one-vs-rest AUROC의 평균이다.",
        "",
    ]
    for split in ("val", "test"):
        sections += [f"### {'Validation' if split == 'val' else 'Test — 탐색적 결과'}", "", _markdown_table(["조건", "Macro OVR AUROC", "Balanced accuracy", "Macro F1"], [[ARM_KOREAN[a], *(f"{summary.loc[(summary.arm == a) & (summary.split == split), m + '_mean'].iloc[0]:.4f} ± {summary.loc[(summary.arm == a) & (summary.split == split), m + '_sd'].iloc[0]:.4f}" for m in METRICS)] for a in ARMS]), ""]
    sections += [
        f"검증 seed 평균 macro OVR AUROC의 기술적 순위에서 가장 높은 조건은 **{winner}**다. 이는 위 손실 조건들 안에서의 validation 비교이며 test로 조건이나 seed를 선택한 결과가 아니다.",
        "",
        "![Seed별 성능과 평균](figures/performance_summary.png)",
        "",
        "## Donor를 짝지은 차이와 95% 구간",
        "",
        f"각 진단군 안에서 donor를 복원추출하는 층화 bootstrap을 {repeats:,}회 수행했다. 매번 동일한 donor 표집을 모든 조건과 모든 seed에 적용하고, 각 seed의 지표 차이를 계산한 뒤 seed 평균을 냈다. 95% 구간은 이 평균 차이의 percentile 구간이다. Seed를 donor처럼 독립 생물학 표본으로 추가하지 않았으며, 구간은 정해진 seed 집합에 조건부다. 이는 추가 모델 재학습이나 보정 모델 적합을 포함하지 않는 평가 표본의 불확실성이다.",
        "",
    ]
    for split in ("val", "test"):
        selected = comparisons.loc[(comparisons.split == split) & comparisons.contrast_type.eq("vs_full")]
        sections += [f"### {'Validation' if split == 'val' else 'Test — 탐색적'}: 조건 − full", "", _markdown_table(["조건", "지표", "평균 차이", "Donor bootstrap 95% 구간"], [[str(r.arm), TITLES[r.metric], f"{r.estimate:+.4f}", f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]"] for r in selected.itertuples()]), ""]
    interaction = comparisons.loc[comparisons.contrast_type.eq("factorial_interaction")]
    sections += [
        "### 2×2 가법 상호작용",
        "",
        "복원 항의 유무와 속성 항의 유무를 두 요인으로 보면, 관계 항은 모든 조건에 남아 있다. 성능 척도에서의 가법 상호작용은 `full − no_attribute − no_feature + relation_only`로 정의했다. 이것은 해당 비선형 성능 척도에서 관찰된 네 학습 결과의 대비이며, 유전자 기전의 인과적 상호작용이나 손실값 자체의 상호작용을 뜻하지 않는다.",
        "",
        _markdown_table(["분할", "지표", "상호작용 대비", "Donor bootstrap 95% 구간"], [[r.split, TITLES[r.metric], f"{r.estimate:+.4f}", f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]"] for r in interaction.itertuples()]),
        "",
        "![Donor paired difference intervals](figures/paired_differences.png)",
        "",
        "## 해석 범위",
        "",
        "- 모든 조건은 동일한 원본 scVI 보정 입력을 사용한다. 따라서 이 비교는 E1 손실 제거에 대한 비교이며 보정 방법 자체의 우열이나 새 cohort에서의 재현성을 평가하지 않는다.",
        "- Test 결과는 탐색적으로 제시한다. scVI가 원래96 donor 전체에 적합된 사실과 동일 데이터의 이전 분석을 감안해야 하며, donor ID의 cohort 간 동일인 여부도 원본 provenance와 함께 해석해야 한다.",
        "- DG 정답은 ASD442개와 Dup15q3개로 불균형하다. 원래 관계 손실은 한 anchor에 positive와 미관측 candidate가 모두 있어야 유효하다고 판단한다. 표집된 후보가 그 질환의 알려진 positive뿐이면 해당 anchor를 제외하며, 유효 anchor가 없는 batch의 DG 손실은0이다. 이는 원본 정책을 유지한 결과이므로 손실0을 성공적인 관계학습으로 해석하지 않는다.",
        "- Seed 표준편차와 donor-bootstrap 구간은 서로 다른 불확실성을 나타낸다. 여러 조건·지표의 구간은 동시 신뢰구간 또는 다중검정 보정 p값이 아니다.",
        "- 제거한 항이 있는 조건들의 E1 총손실은 정의와 척도가 다르다. 총손실의 절대값을 조건 사이 성능 지표로 비교하지 않는다.",
        "",
        "## 파일",
        "",
        "- `metrics.tsv`: 분할·조건별 seed 평균과 표준편차.",
        "- `seed_metrics.tsv`: seed별 donor 성능, class별 recall, 선택 update.",
        "- `paired_differences.tsv`: full 대비 차이와 2×2 가법 대비, donor-bootstrap 구간.",
        "- `figures/`: PNG와 PDF. 수치 출처·재계산 검증·코드 해시는 `report_manifest.json`에 기록.",
    ]
    if any(p.stem == "learning_curves" for p in figures):
        sections += ["", "## 공통 손실 항의 학습 곡선", "", "가중치 적용 전 활성 구성요소를 seed 평균으로 그렸다. 꺼진 항은 실제 계산 없이0으로 기록되므로 해당 조건의 곡선을 생략했다. 따라서 feature 곡선은 full/no_attribute, attribute 곡선은 full/no_feature만 표시한다. 서로 정의가 다른 E1 총손실을 직접 비교하지 않는다.", "", "![Common objective components](figures/learning_curves.png)"]
    if prior_rows:
        sections += ["", "## E1 관계학습의 유효 anchor 범위", "", "각 실행의 prior manifest에서 유효 anchor가 있었던 update 수를 읽었다. 세부 합계와 원래 필드명은 `e1_supervision_coverage.tsv`에 보존했다. 표의 `미기록`은0을 뜻하지 않는다.", "",
            _markdown_table(["조건", "seed", "E1 update 수", "GG 유효 update", "DG 유효 update"],
                [[r["arm"], r["seed"], r["updates"], r.get("gg_updates_with_valid_anchors", "미기록"), r.get("dg_updates_with_valid_anchors", "미기록")] for r in prior_rows])]
    temporary = report / "report.md.partial"
    temporary.write_text("\n".join(sections) + "\n")
    temporary.replace(report / "report.md")
    artifacts = [report / name for name in ("report.md", "metrics.tsv", "seed_metrics.tsv", "paired_differences.tsv")] + figures
    if prior_rows:
        artifacts.append(report / "e1_supervision_coverage.tsv")
    manifest = {"complete": True, "created_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "root": str(root), "conditions": list(ARMS), "seeds": list(seeds), "classes": labels,
        "runs": len(items), "donor_counts": {s: int((donors.model_split == s).sum()) for s in ("train", "val", "test")},
        "stored_metrics_recomputed_and_matched": True, "test_used_for_selection": False,
        "descriptive_validation_auroc_winner": winner, "bootstrap_replicates": repeats,
        "bootstrap_unit": "diagnosis-stratified donor; shared across every arm/seed",
        "seed_uncertainty": "separate sample SD; bootstrap conditions on the fixed seed set",
        "E1_relation_supervision_coverage": prior_rows,
        "input_scope": "Hyejung original scVI corrected logCP10k, 3000 genes; RNA readout only; no latent fusion",
        "scvi_fit_scope": "all original96 donors; transductive; no refit in this loss study",
        "GG_edges": 7334, "DG_edges": 445, "DG_by_disease": {"ASD": 442, "Dup15q": 3},
        "bootstrap_seed": bootstrap_seed, "source_sha256": sources,
        "reporting_code_sha256": _sha(Path(__file__)),
        "outputs_sha256": {str(p.relative_to(report)): _sha(p) for p in artifacts}}
    _json(report / "report_manifest.json", manifest)
    return {"complete": True, "report": str(report / "report.md"), "runs": len(items),
            "validation_auroc_winner": winner, "bootstrap_replicates": repeats}
