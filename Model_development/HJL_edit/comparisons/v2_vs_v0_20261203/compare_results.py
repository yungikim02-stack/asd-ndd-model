#!/usr/bin/env python3
"""Compare frozen v2 and HJL v0 using identical cells and donor evaluation.

No training, model selection, or neural-network inference is performed here.
The disease axes are fitted on training donors separately for each embedding
space. Paired intervals resample evaluation donors with those axes fixed.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

COMPARISON = Path(__file__).resolve().parent
HJL = COMPARISON.parents[1]
V0 = HJL / "v0"
VENDOR = V0 / "vendor/collaborator_v2/scripts/model"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

OBS_COLUMNS = ("cell_type", "donor", "diagnosis", "fold", "dataset")
COMMON_FIELDS = (
    "source_h5ad", "source_split", "genes", "expression_mode", "expr_npy",
    "class_labels", "backbone", "prior", "seed", "epochs", "batch_size",
    "d", "d_z", "gnn_layers", "dropout", "learning_rate", "weight_decay",
    "mask_ratio", "celltype_weight", "metadata_condition_tokens", "checkpoint_selection",
)
PATH_FIELDS = {"source_h5ad", "source_split", "genes", "expr_npy"}
MODELS = ("baseline_v2", "modified_v0")
SPLITS = {"validation": 1, "test": 0}


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def configuration(protocol):
    for key in ("configuration", "config", "settings"):
        if isinstance(protocol.get(key), dict):
            return protocol[key]
    raise ValueError("A saved training configuration is required for each arm")


def validate_contract(baseline_protocol, modified_protocol, baseline_genes, modified_genes,
                      original_genes, *, baseline_runtime=None, modified_runtime=None):
    """Fail closed on changed training settings or gene order."""
    baseline = configuration(baseline_protocol)
    modified = configuration(modified_protocol)
    for key in COMMON_FIELDS:
        if key not in baseline or key not in modified:
            raise ValueError(f"Missing shared configuration field: {key}")
        first, second = baseline[key], modified[key]
        if key in PATH_FIELDS:
            first = str(Path(first).resolve()) if first is not None else None
            second = str(Path(second).resolve()) if second is not None else None
        if first != second:
            raise ValueError(f"Training configurations differ: {key}: {first!r} != {second!r}")
    baseline_genes = list(map(str, baseline_genes))
    modified_genes = list(map(str, modified_genes))
    original_genes = list(map(str, original_genes))
    if not baseline_genes or len(set(baseline_genes)) != len(baseline_genes):
        raise ValueError("Baseline genes must be nonempty and unique")
    if baseline_genes != modified_genes or baseline_genes != original_genes:
        raise ValueError("Baseline, modified, and original gene order must agree exactly")
    if baseline_protocol.get("source_split_sha256") != modified_protocol.get("source_split_sha256"):
        raise ValueError("Original donor split contents differ")
    if not baseline_protocol.get("source_split_sha256"):
        raise ValueError("Original donor split content hash is required")
    first_source = baseline_protocol.get("source_h5ad")
    second_source = modified_protocol.get("source_h5ad")
    if not isinstance(first_source, dict) or not isinstance(second_source, dict):
        raise ValueError("Raw RNA file identities are required")
    for key in ("path", "bytes", "mtime_ns"):
        if key not in first_source or first_source[key] != second_source.get(key):
            raise ValueError(f"Raw RNA source identity differs: {key}")
    if baseline_runtime is not None and modified_runtime is not None:
        for key in ("amp_dtype", "torch_version", "numpy_version"):
            if key not in baseline_runtime or baseline_runtime[key] != modified_runtime.get(key):
                raise ValueError(f"Execution environment differs: {key}")
    return {"shared_configuration_fields": list(COMMON_FIELDS),
            "original_gene_order_equal": True, "genes": len(original_genes),
            "raw_RNA_source_identity_equal": True, "donor_split_content_equal": True,
            "execution_environment_equal": baseline_runtime is not None and modified_runtime is not None,
            "seed_equal": baseline["seed"],
            "initialization": "original constructors with the same seed; different architectures do not have bitwise-paired random streams"}


def validate_observations(baseline, modified, baseline_names, modified_names):
    """Every exported cell must retain exactly the same codes and row position."""
    for key in OBS_COLUMNS:
        if key not in baseline or key not in modified:
            raise ValueError(f"Missing exported observation column: {key}")
        first = baseline[key].to_numpy()
        second = modified[key].to_numpy()
        if not np.array_equal(first, second):
            raise ValueError(f"Exported observation rows differ: {key}")
        if not np.isfinite(first).all() or not np.equal(first, first.astype(np.int64)).all():
            raise ValueError(f"Observation codes must be finite integers: {key}")
    for key in ("cell_type", "donor", "region", "dataset", "diagnosis"):
        if baseline_names.get(key) != modified_names.get(key):
            raise ValueError(f"Observation category names differ: {key}")
    if set(np.unique(baseline.fold)) != {0, 1, 2}:
        raise ValueError("Original train, validation, and test partitions must all be present")
    for donor, group in baseline.groupby("donor", observed=True):
        if group.fold.nunique() != 1:
            raise ValueError(f"A donor crosses data partitions: {donor}")
    for column, names in (("donor", baseline_names["donor"]), ("cell_type", baseline_names["cell_type"]),
                          ("dataset", baseline_names["dataset"]), ("diagnosis", baseline_names["diagnosis"])):
        values = baseline[column].to_numpy()
        if (values < 0).any() or (values >= len(names)).any():
            raise ValueError(f"Observation index is outside its category vocabulary: {column}")
    return {"identical_cell_rows": len(baseline), "identical_code_columns": list(OBS_COLUMNS),
            "donor_partition_disjoint": True, "category_names_identical": True}


def validate_arm_definitions(baseline_config, modified_config, baseline_architecture, modified_architecture):
    """Ensure the control really retains the original risk-list v2 objective."""
    if baseline_config.get("legacy_risk_anchor_enabled") is not True:
        raise ValueError("The v2 control must retain the original ASD risk-list anchor")
    if modified_config.get("legacy_risk_anchor_enabled") is not False:
        raise ValueError("The modified arm must replace the original risk-list anchor")
    if baseline_config.get("anchor_weight") != 1. or baseline_config.get("anchor_temperature") != .1:
        raise ValueError("Original v2 anchor weight and temperature changed")
    if modified_config.get("dg_weight") != 1. or modified_config.get("dg_temperature") != .1:
        raise ValueError("The completed modified arm's DG objective changed")
    if baseline_config.get("diagnosis_classification_loss_enabled") or modified_config.get("diagnosis_classification_loss_enabled"):
        raise ValueError("This comparison must not add patient-diagnosis supervision")
    if baseline_architecture.get("disease_nodes") != [] or baseline_architecture.get("DG_edges") != 0:
        raise ValueError("Disease nodes or DG edges leaked into the original v2 control")
    if baseline_architecture.get("anchor_positive_count") != 113 or baseline_architecture.get("anchor_negative_count") != 267:
        raise ValueError("Original risk-list anchor gene sets changed")
    if len(baseline_architecture.get("GG_relation_types", [])) != 7:
        raise ValueError("Original v2 requires seven GG relation types")
    if modified_architecture.get("disease_nodes") != ["ASD", "Dup15q"] or modified_architecture.get("disease_gene_pairs") != 445:
        raise ValueError("The completed modified graph's disease vocabulary changed")
    if baseline_architecture.get("GG_edges") != 28772 or modified_architecture.get("total_directed_message_edges") != 29662:
        raise ValueError("The compared graph edge counts differ from the declared experiment")
    return {"baseline_GG_edges": 28772, "baseline_DG_edges": 0, "modified_DG_pairs": 445,
            "baseline_risk_positive": 113, "baseline_risk_negative": 267,
            "compared_change_is_bundle": True}


def donor_axis_scores(embeddings, observations, names, *, model, min_cells=10):
    """Reuse original train-only axes and AUROC, and expose their donor scores."""
    from perturb import disease_axes
    from evaluate import disease_metrics

    embedding = np.asarray(embeddings)
    if embedding.ndim != 2 or len(embedding) != len(observations):
        raise ValueError("Embeddings must have one row per exported cell")
    donor = observations.donor.to_numpy(dtype=np.int64)
    diagnosis = observations.diagnosis.to_numpy(dtype=np.int64)
    celltype = observations.cell_type.to_numpy(dtype=np.int64)
    fold = observations.fold.to_numpy(dtype=np.int64)
    mixed = np.asarray([d for d in np.unique(donor) if len(np.unique(diagnosis[donor == d])) > 1], dtype=np.int64)
    eligible = np.isin(diagnosis, [0, 1]) & ~np.isin(donor, mixed)
    if not np.isfinite(embedding[eligible]).all():
        raise ValueError("Eligible train/evaluation embeddings must be finite")
    train = eligible & (fold == 2)
    if not train.any():
        raise ValueError("No eligible training donors for the disease axes")
    axes = disease_axes(embedding[train], celltype[train], donor[train], diagnosis[train], len(names["cell_type"]))
    data = SimpleNamespace(donor=donor, diagnosis=diagnosis, cell_type=celltype, names=names)
    evaluation_fold = np.where(eligible, fold, -1)
    scores = []
    summaries = {}
    for split, split_code in SPLITS.items():
        original = disease_metrics(embedding, data, evaluation_fold, axes,
                                   split_code=split_code, min_cells=min_cells)
        selected = np.where(eligible & (fold == split_code))[0]
        for c, celltype_name in enumerate(names["cell_type"]):
            for d in np.unique(donor[selected]):
                rows = selected[(donor[selected] == d) & (celltype[selected] == c)]
                if len(rows) < min_cells:
                    continue
                label = int(diagnosis[rows[0]])
                score = float(embedding[rows].mean(0) @ axes[c])
                scores.append({"model": model, "split": split, "cell_type": celltype_name,
                    "donor_id": names["donor"][int(d)], "donor_code": int(d),
                    "diagnosis": label, "diagnosis_label": names["diagnosis"][label],
                    "n_cells": len(rows), "score": score, "axis_defined": bool(np.abs(axes[c]).sum() > 0)})
        summaries[split] = {"macro_AUROC": original["disease_auroc_mean"],
            "by_cell_type": original["disease_by_type"],
            "eligible_donors": int(len(np.unique(donor[selected]))),
            "eligible_cells": len(selected)}
    information = {"train_donors": int(len(np.unique(donor[train]))), "train_cells": int(train.sum()),
        "excluded_mixed_diagnosis_donors": [names["donor"][int(d)] for d in mixed],
        "excluded_other_diagnoses": [name for index, name in enumerate(names["diagnosis"]) if index not in (0, 1)],
        "minimum_cells_per_donor_type": min_cells,
        "axis_fit_partition": "train", "axis_direction": "ASD minus Control; never flipped on evaluation data"}
    return summaries, pd.DataFrame(scores), axes, information


def validate_score_pairs(scores):
    keys = ["split", "cell_type", "donor_id"]
    first = scores.loc[scores.model.eq(MODELS[0])].sort_values(keys).reset_index(drop=True)
    second = scores.loc[scores.model.eq(MODELS[1])].sort_values(keys).reset_index(drop=True)
    if first.duplicated(keys).any() or second.duplicated(keys).any():
        raise ValueError("Donor/type prediction rows must be unique within each arm")
    for column in [*keys, "diagnosis", "n_cells"]:
        if not np.array_equal(first[column].to_numpy(), second[column].to_numpy()):
            raise ValueError(f"Paired evaluation rows differ: {column}")
    if not first.axis_defined.all() or not second.axis_defined.all():
        raise ValueError("Every compared cell type needs a nonzero training-derived axis in both arms")
    if not np.isfinite(first.score).all() or not np.isfinite(second.score).all():
        raise ValueError("Paired donor scores must be finite")


def draw_donor_counts(labels, rng):
    """One class-stratified donor draw, shared by all arms and cell types."""
    labels = np.asarray(labels)
    counts = np.zeros(len(labels), dtype=np.int64)
    for label in (0, 1):
        positions = np.where(labels == label)[0]
        if not len(positions):
            raise ValueError("Both diagnosis classes are required for donor bootstrap")
        chosen = rng.choice(positions, size=len(positions), replace=True)
        counts += np.bincount(chosen, minlength=len(labels))
    return counts


def weighted_pair_auc(positive_scores, negative_scores, positive_weights, negative_weights):
    """Mann–Whitney AUROC including ties and duplicate sampled donors."""
    positive_weights = np.asarray(positive_weights, dtype=np.float64)
    negative_weights = np.asarray(negative_weights, dtype=np.float64)
    denominator = positive_weights.sum() * negative_weights.sum()
    if denominator <= 0:
        return None
    first = np.asarray(positive_scores)[:, None]
    second = np.asarray(negative_scores)[None, :]
    comparisons = (first > second).astype(np.float64) + .5 * (first == second)
    return float((positive_weights[:, None] * comparisons * negative_weights[None, :]).sum() / denominator)


def paired_bootstrap(scores, *, repetitions=1999, seed=20261203):
    """Stratified donor bootstrap of modified-minus-baseline AUROC differences."""
    if repetitions < 1:
        raise ValueError("Bootstrap repetitions must be positive")
    validate_score_pairs(scores)
    rng = np.random.default_rng(seed)
    output = []
    diagnostics = {}
    for split in SPLITS:
        selected = scores.loc[scores.split.eq(split)].copy()
        if selected.empty:
            continue
        donor_labels = selected[["donor_id", "diagnosis"]].drop_duplicates()
        if donor_labels.donor_id.duplicated().any():
            raise ValueError("A clinical bootstrap donor cannot have conflicting diagnoses")
        donor_labels = donor_labels.sort_values("donor_id").reset_index(drop=True)
        donor_position = {name: index for index, name in enumerate(donor_labels.donor_id)}
        types = sorted(selected.cell_type.unique())
        cells = {}
        for model in MODELS:
            for celltype in types:
                frame = selected.loc[selected.model.eq(model) & selected.cell_type.eq(celltype)]
                positive = frame.loc[frame.diagnosis.eq(1)]
                negative = frame.loc[frame.diagnosis.eq(0)]
                if len(positive) < 2 or len(negative) < 2:
                    raise ValueError("Original AUROC requires at least two donors/class in every compared type")
                cells[model, celltype] = (positive.score.to_numpy(), negative.score.to_numpy(),
                    np.asarray([donor_position[d] for d in positive.donor_id]),
                    np.asarray([donor_position[d] for d in negative.donor_id]))

        def metrics(counts):
            result = {model: {} for model in MODELS}
            for model in MODELS:
                for celltype in types:
                    pos, neg, pi, ni = cells[model, celltype]
                    value = weighted_pair_auc(pos, neg, counts[pi], counts[ni])
                    if value is None:
                        return None
                    result[model][celltype] = value
                result[model]["macro"] = float(np.mean(list(result[model].values())))
            return result

        point = metrics(np.ones(len(donor_labels), dtype=np.int64))
        samples = {name: [] for name in [*types, "macro"]}
        attempts = 0
        while len(samples["macro"]) < repetitions:
            attempts += 1
            if attempts > repetitions * 100:
                raise ValueError("Too few valid paired donor bootstrap samples")
            # This one draw is reused by every model/type: no cell-level resampling.
            counts = draw_donor_counts(donor_labels.diagnosis.to_numpy(), rng)
            result = metrics(counts)
            if result is None:
                continue
            for name in samples:
                samples[name].append(result[MODELS[1]][name] - result[MODELS[0]][name])
        for name, differences in samples.items():
            lower, upper = np.quantile(np.asarray(differences), [.025, .975])
            output.append({"split": split, "metric": "donor_AUROC", "cell_type": name,
                "baseline_v2": point[MODELS[0]][name], "modified_v0": point[MODELS[1]][name],
                "modified_minus_baseline": point[MODELS[1]][name] - point[MODELS[0]][name],
                "ci95_lower": float(lower), "ci95_upper": float(upper),
                "bootstrap_repetitions": repetitions})
        diagnostics[split] = {"unique_donors": len(donor_labels),
            "n_ASD": int(donor_labels.diagnosis.eq(1).sum()), "n_Control": int(donor_labels.diagnosis.eq(0).sum()),
            "attempts": attempts, "valid_repetitions": repetitions,
            "sampling_unit": "donor, stratified by diagnosis; same draw across both models and all cell types"}
    return pd.DataFrame(output), diagnostics


def locate_report(output, explicit=None):
    candidates = [explicit] if explicit is not None else []
    candidates += [output.parents[1] / "reports" / output.name, output]
    for candidate in candidates:
        if candidate is not None and (Path(candidate) / "data_manifest.json").is_file():
            return Path(candidate)
    raise FileNotFoundError(f"No data_manifest.json for {output}")


def validate_checkpoint_selection(output, metrics):
    if not metrics.get("complete"):
        raise ValueError("Both frozen runs must be complete")
    history = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines() if line.strip()]
    if not history:
        raise ValueError("Epoch history is required to verify checkpoint selection")
    best = min(history, key=lambda row: row["validation"]["reconstruction_MSE"])
    if (metrics["selected_epoch"], metrics["selected_step"]) != (best["epoch"], best["step"]):
        raise ValueError("Checkpoint selection was not minimum validation reconstruction MSE")
    if not np.isclose(metrics["validation"]["reconstruction_MSE"], best["validation"]["reconstruction_MSE"], rtol=0, atol=1e-10):
        raise ValueError("Selected checkpoint's recorded validation metric differs")


def compare(baseline_output, modified_output, output_directory, *, baseline_report=None,
            modified_report=None, repetitions=1999, seed=20261203):
    baseline_output, modified_output = Path(baseline_output).resolve(), Path(modified_output).resolve()
    output_directory = Path(output_directory).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    baseline_report = locate_report(baseline_output, baseline_report)
    modified_report = locate_report(modified_output, modified_report)
    inputs = {}
    for model, output, report in ((MODELS[0], baseline_output, baseline_report),
                                   (MODELS[1], modified_output, modified_report)):
        inputs[model] = {"output": output, "report": report,
            "protocol": read_json(output / "protocol.json"), "metrics": read_json(output / "metrics.json"),
            "data_manifest": read_json(report / "data_manifest.json"),
            "architecture": read_json(report / "architecture.json"),
            "runtime": read_json(report / "gpu_runtime.json"),
            "obs": pd.read_csv(output / "obs.tsv", sep="\t"),
            "embedding": np.load(output / "embeddings.npy", mmap_mode="r", allow_pickle=False)}
        validate_checkpoint_selection(output, inputs[model]["metrics"])
    baseline, modified = inputs[MODELS[0]], inputs[MODELS[1]]
    arm_contract = validate_arm_definitions(configuration(baseline["protocol"]), configuration(modified["protocol"]),
        baseline["architecture"], modified["architecture"])
    genes = read_json(baseline_output / "genes.json")
    modified_root = modified_output.parents[1]
    with np.load(modified_root / configuration(modified["protocol"])["knowledge"], allow_pickle=False) as knowledge:
        modified_genes = knowledge["genes"].astype(str).tolist()
    original = [line.strip() for line in Path(configuration(baseline["protocol"])["genes"]).read_text().splitlines() if line.strip()]
    contract = validate_contract(baseline["protocol"], modified["protocol"], genes, modified_genes, original,
        baseline_runtime=baseline["runtime"], modified_runtime=modified["runtime"])
    observation_contract = validate_observations(baseline["obs"], modified["obs"],
        baseline["data_manifest"]["names"], modified["data_manifest"]["names"])
    expected_steps = int(configuration(baseline["protocol"])["epochs"]) * int(np.ceil(
        (baseline["obs"].fold == 2).sum() / configuration(baseline["protocol"])["batch_size"]))
    for arm in inputs.values():
        if arm["embedding"].shape != (len(arm["obs"]), configuration(arm["protocol"])["d_z"]):
            raise ValueError("Embedding dimension differs from the shared evaluation contract")
        if arm["metrics"]["total_training_steps"] != expected_steps:
            raise ValueError("Total training updates differ from the shared training budget")

    all_scores = []
    axis_info = {}
    summaries = {}
    for model, arm in inputs.items():
        clinical, scores, axes, information = donor_axis_scores(arm["embedding"], arm["obs"],
            arm["data_manifest"]["names"], model=model)
        summaries[model] = {"clinical": clinical, "reconstruction_and_celltype": arm["metrics"]}
        all_scores.append(scores)
        axis_info[model] = information
        np.save(output_directory / f"{model}_train_disease_axes.npy", axes)
    scores = pd.concat(all_scores, ignore_index=True)
    validate_score_pairs(scores)
    paired, diagnostics = paired_bootstrap(scores, repetitions=repetitions, seed=seed)
    table = []
    for split in SPLITS:
        for celltype in [*modified["data_manifest"]["names"]["cell_type"], "macro"]:
            row = paired.loc[paired.split.eq(split) & paired.cell_type.eq(celltype)].iloc[0].to_dict()
            row.update(scope="validation_primary" if split == "validation" else "test_exploratory", unit="AUROC")
            table.append(row)
        key = "validation" if split == "validation" else "test"
        for metric in ("reconstruction_MSE", "celltype_accuracy"):
            first = baseline["metrics"][key][metric]
            second = modified["metrics"][key][metric]
            table.append({"split": split, "metric": metric, "cell_type": "all_source_cells",
                "baseline_v2": first, "modified_v0": second, "modified_minus_baseline": second - first,
                "ci95_lower": None, "ci95_upper": None, "bootstrap_repetitions": 0,
                "scope": "full_source_partition_including_Dup15q_and_mixed_diagnoses",
                "unit": "MSE" if metric == "reconstruction_MSE" else "fraction"})
    pd.DataFrame(table).to_csv(output_directory / "metrics.tsv", sep="\t", index=False, float_format="%.17g")
    scores.to_csv(output_directory / "donor_scores.tsv", sep="\t", index=False, float_format="%.17g")
    paired.to_csv(output_directory / "paired_differences.tsv", sep="\t", index=False, float_format="%.17g")

    sources = []
    for arm in inputs.values():
        sources += [arm["output"] / name for name in ("protocol.json", "metrics.json", "epochs.jsonl", "obs.tsv", "embeddings.npy", "best.pt")]
        sources += [arm["report"] / "data_manifest.json", arm["report"] / "gpu_runtime.json",
                    arm["report"] / "architecture.json"]
    sources.append(baseline_output / "genes.json")
    result = {"complete": True, "created_KST": now(),
        "contrast": "modified_v0 minus baseline_v2", "primary_split": "validation",
        "primary_metric": "unweighted mean of cell-type ASD-vs-Control donor AUROCs",
        "test_analysis": "exploratory comparison after the modified validation result was observed; test does not select either frozen checkpoint",
        "bundle_compared": "disease nodes plus DG/GD message relations plus replacement of risk-list ASD anchor supervision with external DG supervision",
        "isolated_component_causal_effect_claimed": False,
        "runs_per_arm": 1, "seed": configuration(baseline["protocol"])["seed"],
        "multiple_seed_reproducibility_estimated": False,
        "training_contract": contract, "observation_contract": observation_contract,
        "arm_definition_contract": arm_contract,
        "axis_and_evaluation_policy": axis_info, "metrics": summaries,
        "paired_differences": paired.to_dict(orient="records"),
        "bootstrap": {"repetitions": repetitions, "seed": seed, "diagnostics": diagnostics,
            "conditioning": "fixed trained models and fixed train-derived disease axes; evaluation donor sampling only",
            "interval": "95% marginal percentile; no simultaneous or multiple-comparison correction",
            "model_retraining_or_seed_variance_included": False},
        "source_sha256": {str(path): sha256(path) for path in sources}}
    write_json(output_directory / "comparison.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-output", type=Path, default=COMPARISON / "results/baseline_v2_raw_s0")
    parser.add_argument("--modified-output", type=Path, default=V0 / "results/v0_transformer_both_raw_s0")
    parser.add_argument("--baseline-report", type=Path)
    parser.add_argument("--modified-report", type=Path)
    parser.add_argument("--output", type=Path, default=COMPARISON / "reports")
    parser.add_argument("--bootstrap", type=int, default=1999)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / "comparison_status.json"

    def status(stage, **values):
        record = {"stage": stage, "updated_KST": now(), **values}
        write_json(status_path, record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    with (args.output / "comparison.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while True:
                ready = []
                for output in (args.baseline_output, args.modified_output):
                    path = output / "metrics.json"
                    ready.append(path.is_file() and read_json(path).get("complete", False))
                if all(ready):
                    break
                if not args.wait:
                    raise FileNotFoundError("Both frozen model runs must finish before comparison")
                status("waiting_for_completed_runs", baseline_ready=ready[0], modified_ready=ready[1])
                report = args.baseline_report or COMPARISON / "reports/baseline_v2_raw_s0"
                failure = report / "status.json"
                if failure.is_file() and read_json(failure).get("stage") == "failed":
                    raise RuntimeError(f"Baseline training failed: {read_json(failure).get('error')}")
                time.sleep(15)
            status("comparing_frozen_models", bootstrap_repetitions=args.bootstrap)
            result = compare(args.baseline_output, args.modified_output, args.output,
                baseline_report=args.baseline_report, modified_report=args.modified_report,
                repetitions=args.bootstrap, seed=args.seed)
            status("complete", complete=True, result=str(args.output / "comparison.json"),
                validation_macro_delta=next(row["modified_minus_baseline"] for row in result["paired_differences"]
                    if row["split"] == "validation" and row["cell_type"] == "macro"))
        except BaseException as error:
            status("failed", complete=False, error=repr(error))
            raise


if __name__ == "__main__":
    main()
