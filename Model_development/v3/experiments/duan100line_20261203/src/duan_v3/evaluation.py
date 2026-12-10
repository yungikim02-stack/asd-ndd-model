"""Read completed native-v3 fits and report donor-level SCZ classification.

Only the sequencing-batch reference classifier is fitted here, on train donors.
Neural checkpoints, source RNA, frozen priors and existing predictions are read
only. kNN uses a fixed test-query/train-reference panel shared across seeds.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve)
from sklearn.neighbors import NearestNeighbors


METRICS = ("AUROC", "balanced_accuracy", "macro_F1", "control_recall", "SCZ_recall", "accuracy")
TIMES = ("0h", "1h", "6h")


def _require(value, message):
    if not value:
        raise ValueError(message)


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _safe(value.tolist())
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return str(value) if isinstance(value, Path) else value


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def _progress(callback, stage, **details):
    if callback:
        callback({"stage": stage, **{k: v for k, v in details.items() if k not in ("stage", "complete")}})


def classification_metrics(labels, probabilities):
    y, p = np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)
    _require(p.shape == (len(y), 2) and np.isin(y, [0, 1]).all(), "Expected two diagnostic probabilities")
    _require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
             and np.allclose(p.sum(1), 1., atol=2e-5), "Invalid diagnostic probabilities")
    if not len(y):
        return {"n": 0, **{key: None for key in METRICS}, "confusion_matrix": [[0, 0], [0, 0]]}
    pred = p.argmax(1)
    matrix = confusion_matrix(y, pred, labels=[0, 1])
    result = {"n": len(y), "n_control": int((y == 0).sum()), "n_SCZ": int((y == 1).sum()),
              "AUROC": float(roc_auc_score(y, p[:, 1])) if len(np.unique(y)) == 2 else None,
              "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
              "macro_F1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
              "accuracy": float(accuracy_score(y, pred)), "confusion_matrix": matrix.tolist()}
    for key, label in [("control_recall", 0), ("SCZ_recall", 1)]:
        result[key] = float(matrix[label, label] / matrix[label].sum()) if matrix[label].sum() else None
    return result


def normalize_metadata(frame):
    m = frame.copy().reset_index(drop=True)
    required = {"master_row", "cell_id", "donor_id", "class_index", "cell_type", "condition", "model_split", "split_group_id"}
    _require(required <= set(m), "Missing evaluation metadata: " + str(sorted(required - set(m))))
    _require(np.array_equal(pd.to_numeric(m.master_row).to_numpy(), np.arange(len(m))), "Embedding row order changed")
    _require(m.cell_id.is_unique, "Cell IDs must be unique")
    m["class_index"] = pd.to_numeric(m.class_index).astype(int)
    _require(m.class_index.isin([0, 1]).all(), "Unexpected diagnostic labels")
    for name in ("cell_id", "donor_id", "cell_type", "condition", "model_split", "split_group_id"):
        _require(not m[name].isna().any(), "Missing " + name)
        m[name] = m[name].astype(str)
    if "diagnosis_eligible" in m:
        eligible = m.diagnosis_eligible.astype(str).str.casefold().isin(["true", "1"])
    else:
        eligible = m.model_split.isin(["train", "val", "test"])
    m["diagnosis_eligible"] = eligible
    part = m.loc[eligible]
    _require(part.model_split.isin(["train", "val", "test"]).all(), "Eligible cells have no learning split")
    _require(part.groupby("donor_id").class_index.nunique().max() == 1, "A donor has conflicting diagnoses")
    for key in ("donor_id", "split_group_id"):
        _require(part.groupby(key).model_split.nunique().max() == 1, key + " leaks across splits")
    return m


def balanced_indices(metadata, indices, cap, seed):
    """Round robin across donor/type groups; no large donor dominates a panel."""
    _require(cap > 0, "Panel cap must be positive")
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) <= cap:
        return np.sort(indices)
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(group.index.to_numpy())
              for _, group in metadata.iloc[indices].groupby(["cell_type", "donor_id"], sort=True, observed=True)]
    groups = [groups[i] for i in rng.permutation(len(groups))]
    rows = []
    for offset in range(max(map(len, groups))):
        for group in groups:
            if offset < len(group):
                rows.append(int(group[offset]))
                if len(rows) == cap:
                    return np.sort(rows)
    return np.sort(rows)


def knn_panels(metadata, query_cap=3000, reference_cap=12000, seed=20261203):
    m = normalize_metadata(metadata)
    q = balanced_indices(m, np.flatnonzero((m.diagnosis_eligible & m.model_split.eq("test")).to_numpy()), query_cap, seed)
    ref = balanced_indices(m, np.flatnonzero((m.diagnosis_eligible & m.model_split.eq("train")).to_numpy()), reference_cap, seed + 1)
    for key in ("donor_id", "split_group_id"):
        _require(not set(m.iloc[q][key]) & set(m.iloc[ref][key]), "kNN shares " + key + " across query/reference")
    return q, ref


def knn_purity(embedding, metadata, queries, references, k=30):
    """Cosine purity, equal donor means within type, then equal type means."""
    m = metadata
    q, ref = np.asarray(queries), np.asarray(references)
    _require(k > 0 and len(q) > 0 and len(ref) > 0, "kNN needs positive k and nonempty panels")
    _require(not set(m.iloc[q].donor_id) & set(m.iloc[ref].donor_id), "kNN donor leakage")
    _require(not set(m.iloc[q].split_group_id) & set(m.iloc[ref].split_group_id), "kNN culture leakage")
    zq, zr = np.asarray(embedding[q], dtype=np.float32), np.asarray(embedding[ref], dtype=np.float32)
    _require(np.isfinite(zq).all() and np.isfinite(zr).all(), "Nonfinite panel embeddings")
    effective = min(k, len(ref))
    near = NearestNeighbors(n_neighbors=effective, metric="cosine", algorithm="brute", n_jobs=4).fit(zr).kneighbors(zq, return_distance=False)
    types = m.cell_type.to_numpy()
    neighbors, truth = types[ref][near], types[q]
    purity = (neighbors == truth[:, None]).mean(1)
    predicted = []
    for labels in neighbors:
        values, counts = np.unique(labels, return_counts=True)
        predicted.append(values[np.argmax(counts)])
    panel = m.iloc[q][["donor_id", "cell_type", "split_group_id"]].copy()
    panel["purity"], panel["accuracy"] = purity, np.asarray(predicted) == truth
    donor_type = panel.groupby(["cell_type", "donor_id"], observed=True)[["purity", "accuracy"]].mean()
    per_type = donor_type.groupby(level="cell_type", observed=True).mean()
    return {"purity": float(per_type.purity.mean()), "accuracy": float(per_type.accuracy.mean()),
            "requested_k": k, "effective_k": effective, "n_queries": len(q), "n_references": len(ref),
            "n_query_donors": int(panel.donor_id.nunique()), "n_query_types": len(per_type),
            "per_type": per_type.to_dict(orient="index"),
            "aggregation": "mean cells within donor/type, donors within type, then equal types",
            "distance": "cosine", "donor_and_coculture_disjoint": True}, panel


def batch_reference(metadata, seed=20261203):
    """Fit train-donor clinical labels from sequencing-batch proportions only."""
    m = metadata.loc[metadata.diagnosis_eligible].copy()
    column = next((c for c in ("batch", "sequencing_batch", "seq_batch", "seq.batch.ident") if c in m), None)
    if column is None:
        return {"available": False, "reason": "no sequencing-batch metadata"}, pd.DataFrame()
    donor = m.groupby("donor_id", observed=True).agg(class_index=("class_index", "first"), model_split=("model_split", "first"), split_group_id=("split_group_id", "first"))
    train_ids = donor.index[donor.model_split.eq("train")]
    vocabulary = sorted(m.loc[m.donor_id.isin(train_ids), column].astype(str).unique())
    count = pd.crosstab(m.donor_id, m[column].astype(str)).reindex(index=donor.index, fill_value=0)
    features = count.reindex(columns=vocabulary, fill_value=0).div(count.sum(1), axis=0).to_numpy(dtype=float)
    train = donor.model_split.eq("train").to_numpy()
    _require(donor.loc[train, "class_index"].nunique() == 2, "Batch reference needs both train classes")
    estimator = LogisticRegression(C=1., class_weight="balanced", max_iter=2000, random_state=seed).fit(features[train], donor.class_index.to_numpy()[train])
    p = estimator.predict_proba(features)
    predicted = donor.reset_index().assign(prob_Control=p[:, 0], prob_SCZ=p[:, 1])
    report = {"available": True, "feature": "donor sequencing-batch proportions", "batch_column": column,
              "training_batch_vocabulary": vocabulary, "fit_split": "train", "diagnosis_labels_used": "train only",
              "unseen_batch_policy": "unseen batch columns absent, all known-batch proportions can be zero",
              "splits": {}}
    for split in ("train", "val", "test"):
        part = predicted.loc[predicted.model_split.eq(split)]
        report["splits"][split] = classification_metrics(part.class_index, part[["prob_Control", "prob_SCZ"]])
    return report, predicted


def per_batch_metrics(predictions, metadata):
    m = metadata.loc[metadata.diagnosis_eligible]
    column = next((c for c in ("batch", "sequencing_batch", "seq_batch", "seq.batch.ident") if c in m), None)
    if column is None:
        return pd.DataFrame()
    membership = m[["donor_id", column]].drop_duplicates().rename(columns={column: "batch"})
    frame = predictions.merge(membership, on="donor_id", how="left", validate="one_to_many")
    rows = []
    for batch, part in frame.groupby("batch", observed=True):
        rows.append({"batch": batch, **classification_metrics(part.class_index, part[["prob_Control", "prob_SCZ"]])})
    return pd.DataFrame(rows)


def _prediction(path):
    frame = pd.read_csv(path, sep="\t", dtype={"donor_id": str, "split_group_id": str})
    _require(not frame.donor_id.duplicated().any(), "Repeated donor predictions: " + str(path))
    classification_metrics(frame.class_index, frame[["prob_Control", "prob_SCZ"]])
    return frame


def _table(frame, columns=None):
    if columns:
        frame = frame[columns]
    if frame.empty:
        return "평가 가능한 항목 없음."
    def fmt(value):
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return "—"
        return f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value)
    return "| " + " | ".join(map(str, frame.columns)) + " |\n|" + "---|" * len(frame.columns) + "\n" + "\n".join("| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))


def _save_figure(fig, folder, name):
    import matplotlib.pyplot as plt
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}.png"


def _make_figures(config, runs, metrics, times, knn, umap_frame, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    families = {f.name for f in font_manager.fontManager.ttflist}
    if "Noto Sans CJK KR" in families:
        plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"})
    folder, figures = output / "figures", {}
    seeds, primary = list(map(int, config["seeds"])), int(config["primary_seed"])
    colors = ["#067f8b", "#7561a5", "#d6a83c"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    test = metrics.loc[metrics.split.eq("test")]
    for i, metric in enumerate(METRICS):
        values = test[metric].dropna().to_numpy()
        ax.bar(i, np.mean(values) if len(values) else np.nan, width=.65, color="#8eb9c3")
        if len(values) > 1:
            ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), color="#253443", capsize=4)
        ax.scatter(np.linspace(i-.14, i+.14, len(values)), values, color=colors[:len(values)], zorder=4)
    ax.set_xticks(range(len(METRICS)), ["AUROC", "Balanced\naccuracy", "Macro F1", "Control\nrecall", "SCZ recall", "Accuracy"])
    ax.set_ylim(0, 1.05); ax.set_title("v3 test diagnosis: donor-level metrics"); ax.set_ylabel("Mean ± SD across training seeds")
    figures["classification_metrics"] = _save_figure(fig, folder, "classification_metrics")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, seed in enumerate(seeds):
        d = runs[seed]["predictions"]["test"]
        if d.class_index.nunique() == 2:
            fpr, tpr, _ = roc_curve(d.class_index, d.prob_SCZ)
            axes[0].plot(fpr, tpr, color=colors[i % len(colors)], label=f"{seed}: {roc_auc_score(d.class_index,d.prob_SCZ):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="#999999")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Test donor ROC"); axes[0].legend(fontsize=8)
    d = runs[primary]["predictions"]["test"]
    cm = confusion_matrix(d.class_index, d[["prob_Control", "prob_SCZ"]].to_numpy().argmax(1), labels=[0, 1])
    fractions = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    axes[1].imshow(fractions, vmin=0, vmax=1, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f"{cm[i,j]}\n({fractions[i,j]:.2f})", ha="center", va="center", color="white" if fractions[i,j]>.6 else "black")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Control", "SCZ"], yticklabels=["Control", "SCZ"], xlabel="Predicted", ylabel="Actual", title=f"Primary seed {primary}")
    fig.tight_layout(); figures["donor_roc_confusion"] = _save_figure(fig, folder, "donor_roc_confusion")

    fig, ax = plt.subplots(figsize=(7, 4))
    for i, seed in enumerate(seeds):
        part = times.loc[(times.seed == seed) & times.split.eq("test")].set_index("condition").reindex(TIMES)
        ax.plot(range(3), part.AUROC, "o-", color=colors[i % len(colors)], label=str(seed))
    ax.axhline(.5, ls="--", color="#999999"); ax.set(xticks=range(3), xticklabels=TIMES, ylim=(0, 1.05), ylabel="SCZ vs Control AUROC", title="Test diagnosis by activation time"); ax.legend(fontsize=8)
    figures["time_auroc"] = _save_figure(fig, folder, "time_auroc")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, seed in enumerate(seeds):
        root = runs[seed]["folder"]
        history = pd.read_csv(root / "training.tsv", sep="\t")
        axes[0].plot(history["update"], history["loss"], alpha=.7, color=colors[i % len(colors)], label=str(seed))
        validation = pd.DataFrame(json.loads((root / "validation_history.json").read_text()))
        axes[1].plot(validation["update"], validation["macro_class_CE"], "o-", color=colors[i % len(colors)], label=str(seed))
    axes[0].set(title="Training CE + 0.1 SupCon", xlabel="Optimizer updates", ylabel="Loss")
    axes[1].set(title="Full validation donor/class CE", xlabel="Optimizer updates", ylabel="CE"); axes[1].legend(fontsize=8)
    fig.tight_layout(); figures["training_validation"] = _save_figure(fig, folder, "training_validation")

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, key in enumerate(("purity", "accuracy")):
        values = knn[key].to_numpy()
        ax.bar(i, values.mean(), color="#8eb9c3", width=.6)
        ax.errorbar(i, values.mean(), yerr=values.std(ddof=1) if len(values)>1 else 0., color="#253443", capsize=4)
        ax.scatter(np.linspace(i-.12, i+.12, len(values)), values, color=colors[:len(values)], zorder=3)
    ax.set(xticks=[0, 1], xticklabels=["kNN purity", "Type vote accuracy"], ylim=(0, 1.05), ylabel="Donor/type balanced score", title=f"Cell-type information, cosine k={config.get('knn_k',30)}")
    figures["knn_purity"] = _save_figure(fig, folder, "knn_purity")
    if umap_frame is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, column, title in zip(axes, ["diagnosis", "cell_type", "batch"], ["Diagnosis", "Author cell type", "Sequencing batch"]):
            if column not in umap_frame:
                ax.axis("off"); continue
            for i, (name, part) in enumerate(umap_frame.groupby(column, sort=True, observed=True)):
                ax.scatter(part.UMAP1, part.UMAP2, s=3, alpha=.65, label=str(name), rasterized=True, color=plt.get_cmap("tab10")(i % 10))
            ax.set(title=title, xlabel="UMAP1", ylabel="UMAP2"); ax.legend(markerscale=3, fontsize=7, loc="best")
        fig.tight_layout(); figures["umap_primary"] = _save_figure(fig, folder, "umap_primary")
    return figures


def render(config, prepared, results_root, output_dir, progress=None):
    """Generate figures, tables and a Korean report from completed v3 seeds."""
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text())
    if isinstance(prepared, (str, Path)):
        prepared = json.loads(Path(prepared).read_text())
    root, output = Path(results_root), Path(output_dir)
    tables, figures_dir = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True); figures_dir.mkdir(parents=True, exist_ok=True)
    m = normalize_metadata(pd.read_csv(prepared["metadata_path"], sep="\t", keep_default_na=False,
        dtype={k: str for k in ("donor_id", "split_group_id", "pool_id", "batch", "seq_batch", "seq.batch.ident")}))
    _require(len(m) == int(config.get("source_expected_cells", len(m))), "Source cell count changed")
    seeds, primary = list(map(int, config["seeds"])), int(config["primary_seed"])
    _require(primary in seeds and len(seeds) == len(set(seeds)), "Invalid seed declaration")
    runs, rows, time_rows, batch_rows, runtimes = {}, [], [], [], []
    inputs = {str(Path(prepared["metadata_path"]).resolve()): _sha(prepared["metadata_path"])}
    for seed in seeds:
        _progress(progress, "evaluation_load_runs", seed=seed)
        folder = root / f"seed_{seed}"
        record = json.loads((folder / "run_manifest.json").read_text())
        _require(record.get("complete") is True and record.get("model_name") == "v3", "Incomplete native v3 run")
        _require(record.get("test_used_for_selection") is False, "Test-selected model is not allowed")
        _require(record.get("E1_frozen") is True and record.get("E1_retrained") is False, "Frozen E1 policy changed")
        _require(int(record["updates_completed"]) == int(config["max_updates"]), "Update budget changed")
        _require(bool(record.get("artifacts")), "Completed run has no artifact hashes")
        for name, item in record["artifacts"].items():
            path = (folder / name).resolve()
            _require(path.is_relative_to(folder.resolve()), "Artifact path escapes the run")
            _require(path.is_file() and _sha(path) == item["sha256"], "Changed committed artifact: " + str(path))
        predictions = {}
        for split in ("train", "val", "test"):
            pred = _prediction(folder / f"{split}_donor_predictions.tsv")
            expected = m.loc[m.diagnosis_eligible & m.model_split.eq(split), ["donor_id", "class_index", "split_group_id"]].drop_duplicates()
            joined = pred.merge(expected, on="donor_id", how="outer", suffixes=("", "_source"), indicator=True)
            _require(joined["_merge"].eq("both").all(), "Prediction donors differ from metadata")
            _require((joined.class_index == joined.class_index_source).all() and (joined.split_group_id == joined.split_group_id_source).all(), "Prediction labels/components differ from metadata")
            calculated = classification_metrics(pred.class_index, pred[["prob_Control", "prob_SCZ"]])
            for metric in ("AUROC", "balanced_accuracy", "macro_F1"):
                stored = record["splits"][split].get(metric)
                observed = calculated.get(metric)
                _require((stored is None and observed is None) or (stored is not None and observed is not None and np.isclose(stored, observed, atol=1e-10)), "Stored and recomputed donor metric differ")
            rows.append({"seed": seed, "split": split, **{key: calculated.get(key) for key in METRICS}, "n_donors": len(pred), "n_components": int(pred.split_group_id.nunique())})
            times = pd.read_csv(folder / f"{split}_donor_time_predictions.tsv", sep="\t", dtype={"donor_id": str})
            _require(not times.duplicated(["donor_id", "condition"]).any(), "Repeated donor/time predictions")
            for time, part in times.groupby("condition", observed=True):
                time_rows.append({"seed": seed, "split": split, "condition": time, **classification_metrics(part.class_index, part[["prob_Control", "prob_SCZ"]])})
            if split == "test":
                bybatch = per_batch_metrics(pred, m)
                if len(bybatch):
                    batch_rows.extend(bybatch.assign(seed=seed).to_dict(orient="records"))
            predictions[split] = pred
        embedding_path = folder / "cell_embeddings.npy"
        z = np.load(embedding_path, mmap_mode="r", allow_pickle=False)
        _require(z.shape == (len(m), 128) and z.dtype == np.float32, "Incomplete cell embedding export")
        del z
        runs[seed] = {"folder": folder, "record": record, "predictions": predictions}
        inputs[str((folder / "run_manifest.json").resolve())] = _sha(folder / "run_manifest.json")
        runtimes.append({"seed": seed, "updates_completed": record["updates_completed"], "best_selected_update": record["best_selected_update"]})
    metrics, times = pd.DataFrame(rows), pd.DataFrame(time_rows)
    summary = metrics.groupby("split")[list(METRICS)].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(x).rstrip("_") if isinstance(x, tuple) else x for x in summary.columns]
    metrics.to_csv(tables / "metrics.tsv", sep="\t", index=False)
    summary.to_csv(tables / "seed_summary.tsv", sep="\t", index=False)
    times.to_csv(tables / "time_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(batch_rows).to_csv(tables / "test_batch_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(runtimes).to_csv(tables / "training_updates.tsv", sep="\t", index=False)
    bootstrap = [{"seed": seed, **runs[seed]["record"]["splits"]["test"].get("cluster_bootstrap", {})} for seed in seeds]
    _save(tables / "test_cluster_bootstrap.json", bootstrap)
    baseline, baseline_predictions = batch_reference(m, primary)
    _save(tables / "sequencing_batch_baseline.json", baseline)
    baseline_predictions.to_csv(tables / "sequencing_batch_baseline_predictions.tsv", sep="\t", index=False)

    queries, references = knn_panels(m, int(config.get("knn_query_max_cells", 3000)), int(config.get("knn_reference_max_cells", 12000)), primary)
    m.iloc[queries][["master_row", "cell_id", "donor_id", "cell_type"]].to_csv(tables / "knn_query_panel.tsv", sep="\t", index=False)
    m.iloc[references][["master_row", "cell_id", "donor_id", "cell_type"]].to_csv(tables / "knn_reference_panel.tsv", sep="\t", index=False)
    knn_rows, umap_frame = [], None
    panel = balanced_indices(m, np.arange(len(m)), int(config.get("umap_max_cells", 10000)), primary)
    for seed in seeds:
        _progress(progress, "evaluation_knn", seed=seed, queries=len(queries), references=len(references))
        z = np.load(runs[seed]["folder"] / "cell_embeddings.npy", mmap_mode="r", allow_pickle=False)
        result, panel_scores = knn_purity(z, m, queries, references, int(config.get("knn_k", 30)))
        _save(tables / f"knn_seed_{seed}.json", result)
        panel_scores.to_csv(tables / f"knn_query_scores_{seed}.tsv", sep="\t", index=False)
        knn_rows.append({"seed": seed, **{key: value for key, value in result.items() if key != "per_type"}})
        if seed == primary and config.get("make_umap", True):
            _progress(progress, "evaluation_umap", seed=seed, cells=len(panel))
            umap_path = tables / "umap_primary.tsv.gz"
            binding = {"embedding_sha256": _sha(runs[seed]["folder"] / "cell_embeddings.npy"), "panel_cells_sha256": hashlib.sha256("\n".join(m.iloc[panel].cell_id).encode()).hexdigest(), "seed": seed, "n_neighbors": min(30, len(panel)-1), "metric": "cosine", "min_dist": .3}
            marker = tables / "umap_binding.json"
            if marker.exists() and umap_path.exists() and json.loads(marker.read_text()) == binding:
                umap_frame = pd.read_csv(umap_path, sep="\t", dtype={"batch": str})
            else:
                block_tf = "tensorflow" not in sys.modules
                if block_tf:
                    sys.modules["tensorflow"] = None
                try:
                    import umap
                finally:
                    if block_tf:
                        sys.modules.pop("tensorflow", None)
                from threadpoolctl import threadpool_limits
                with threadpool_limits(limits=int(config.get("torch_threads", 4))):
                    xy = umap.UMAP(n_neighbors=binding["n_neighbors"], n_components=2, min_dist=.3,
                        metric="cosine", random_state=primary, n_jobs=1, low_memory=True).fit_transform(np.asarray(z[panel], dtype=np.float32))
                _require(np.isfinite(xy).all(), "Nonfinite UMAP coordinates")
                umap_frame = m.iloc[panel].copy().assign(UMAP1=xy[:, 0], UMAP2=xy[:, 1])
                umap_frame.to_csv(umap_path, sep="\t", index=False)
                _save(marker, binding)
        del z
    knn = pd.DataFrame(knn_rows)
    knn.to_csv(tables / "knn_metrics.tsv", sep="\t", index=False)
    figures = _make_figures(config, runs, metrics, times, knn, umap_frame, output)
    _progress(progress, "evaluation_report")

    counts = m.loc[m.diagnosis_eligible, ["donor_id", "model_split", "class_index", "split_group_id"]].drop_duplicates()
    split_rows = []
    for split, part in counts.groupby("model_split", observed=True):
        split_rows.append({"split": split, "Control": int(part.class_index.eq(0).sum()), "SCZ": int(part.class_index.eq(1).sum()), "components": int(part.split_group_id.nunique())})
    splits = pd.DataFrame(split_rows)
    splits.to_csv(tables / "split_donor_counts.tsv", sep="\t", index=False)
    test_summary = summary.loc[summary.split.eq("test")].iloc[0]
    table_mean = pd.DataFrame([{ "지표": key, "평균": test_summary[key+"_mean"], "seed SD": test_summary[key+"_std"]} for key in METRICS])
    primary_record = runs[primary]["record"]
    primary_test = primary_record["splits"]["test"]
    ci = primary_test.get("cluster_bootstrap", {})
    ci_text = (f"대표 seed의 co-culture component bootstrap AUROC 95% 구간은 **{ci['AUROC_95_percentile_interval'][0]:.3f}–{ci['AUROC_95_percentile_interval'][1]:.3f}**다. 유효 재추출 {ci.get('valid_resamples')}회이며, 학습 모델을 고정한 donor 집단의 불확실성이다.") if ci.get("available") else "대표 seed의 co-culture bootstrap 구간은 계산 조건을 충족하지 못했다. 자세한 이유는 bootstrap JSON에 기록했다."
    batch_text = f"배치 구성만 이용한 train-donor 분류기의 test AUROC는 **{baseline['splits']['test'].get('AUROC')}**다." if baseline.get("available") else "sequencing-batch-only 참고 분류는 metadata 지원이 없어 계산하지 않았다."
    mapping = prepared.get("gene_mapping", prepared.get("mapping", prepared.get("mapping_status_counts", {})))
    report = f"""# iPSC 100 line v3 질환 분류 결과

완료: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')} · v3 단일 모델 · {len(seeds)}개 E2 seed

**Test donor SCZ–Control AUROC는 {test_summary['AUROC_mean']:.3f} ± {test_summary['AUROC_std']:.3f}다.** 같은 donor·공동배양군을 학습과 평가에 나누지 않은 고정 분할 결과다. 소수 test donor의 탐색적 결과이며 다른 데이터셋의 모델 성능과 직접 순위를 비교하지 않는다.

## 입력과 학습

원본 H5AD의 {len(m):,}세포를 모두 readout과 최종 embedding에 유지했다. 원시 RNA counts의 전체 library size로 log1p CP10K를 계산하고 기존 v3 지식 벡터로 발현 가중 readout을 만들었다. **scVI 보정 입력은 아니며, upstream doublet 제거 여부는 확인되지 않았다.**

원래 5개 coarse annotation 중 GABA·NEFM+ glut·NEFM- glut은 감독학습에, 모호한 glut?·unidentified는 readout 전용으로 유지했다. 감독학습 적격 세포는 {int(m.diagnosis_eligible.sum()):,}개다. 같은 donor의 0·1·6시간과 같은 co-culture component는 모두 같은 분할에 둔다.

{_table(splits)}

기존 v3 E1의 78,414개 유전자 지식 벡터와 SCZ 질환 벡터는 고정했다. Control prototype은 학습 가능한 정상군 파라미터다. 새 E2·projection·prototype 결합층만 **CE + 0.1×donor SupCon**으로 seed별 {config['max_updates']:,} update 학습했다. 대조학습은 같은 세포 유형·같은 시간의 서로 다른 donor를 비교한다. 표준화 통계는 적격 train 세포로만 추정하고 checkpoint는 전체 validation donor/class CE가 가장 낮은 상태를 선택했다. Test는 checkpoint·seed 선택에 사용하지 않았다.

유전자 매핑 상세: [준비 manifest]({Path(prepared.get('manifest_path', Path(prepared['metadata_path']).parent/'preparation_manifest.json')).resolve()})의 mapping 항목과 준비 gene 표를 확인한다. 매핑 요약은 보고서 manifest에도 보존했다. 모호한 symbol을 임의의 유전자에 연결하지 않았다.

## 질환 분류

동일 donor×시간×유형의 **세포 embedding 평균 → native prototype head → softmax**를 계산하고, donor 안에서 유형을 동일 가중한 뒤 시간을 동일 가중해 최종 진단 확률을 만든다. 독립 평가 단위는 세포가 아닌 donor이며 test는 {primary_test['n']} donor·{primary_test['independent_components']} co-culture component다.

{_table(table_mean)}

![진단 분류 지표]({figures['classification_metrics']})

그림 1. 세 E2 seed 평균±표준편차와 각 seed 점이다. 같은 donor 분할을 공유하므로 독립 cohort 세 번의 재현성은 아니다. AUROC는 순위 구분, recall·F1·balanced accuracy는 실제 분류 경계를 함께 평가한다.

![Donor ROC와 혼동행렬]({figures['donor_roc_confusion']})

그림 2. ROC는 각 seed의 test donor 예측이며 대각선은 AUROC 0.5 기준이다. 혼동행렬은 사전에 지정한 대표 seed {primary}의 실제 donor 수와 행 정규화 비율이다. {ci_text}

![시간별 질환 AUROC]({figures['time_auroc']})

그림 3. 동일한 test donor에서 0·1·6시간별 진단 구분을 평가했다. 시간별 donor 수와 진단 지원은 [시간별 지표](tables/time_metrics.tsv)에 기록했다.

## 세포 유형 정보와 배치

Cosine k={config.get('knn_k',30)}의 kNN 순도는 **{knn.purity.mean():.3f} ± {knn.purity.std(ddof=1):.3f}**다. 고정 test query {len(queries):,}세포와 train reference {len(references):,}세포를 세 seed에 공통으로 사용했다. donor와 공동배양군이 query/reference 사이에 겹치지 않는다. 세포 점수를 donor×유형 안에서 평균하고 유형 안 donor 평균을 낸 뒤 유형들을 동일 가중했다.

![kNN 순도]({figures['knn_purity']})

그림 4. kNN 순도와 이웃 다수결의 세포 유형 정확도다. 두 지표는 진단 정확도가 아니며, 전자는 같은 유형의 이웃 비율이다. 확실한 세 유형만 평가했다.

"""
    if "umap_primary" in figures:
        report += f"""![대표 seed UMAP]({figures['umap_primary']})

그림 5. 동일한 {len(umap_frame):,}세포를 진단·원래 세포 유형·sequencing batch로 색칠했다. 모든 분할·readout 전용 유형을 포함하는 donor×유형 균형 표본의 기술적 시각화다. 임상 성능 검정이나 실제 전체 집단의 세포 비율을 대신하지 않는다.

"""
    report += f"""**Batch 018·029는 대조군만 포함한다.** 질환과 배치가 겹칠 수 있으므로 높은 AUROC만으로 생물학적 질환 신호를 확정하지 않는다. {batch_text} 이 분류기는 train donor의 진단만으로 적합했다. 평가 배치가 train에 없으면 알려진 배치 특징이 0이 되므로 낮은 baseline도 배치 교란 부재의 증거는 아니다. [배치 참고 분류](tables/sequencing_batch_baseline.json)와 [같은 test 배치 안 AUROC](tables/test_batch_metrics.tsv)를 함께 확인한다. 한 진단만 있는 배치의 이진 AUROC는 미정의로 남겼다.

## 학습과 결과 위치

![학습 및 validation 곡선]({figures['training_validation']})

그림 6. 모든 seed에 같은 전체 update 예산을 적용했다. 낮은 학습 loss만으로 일반화 성능을 판정하지 않는다. [업데이트·선택 checkpoint](tables/training_updates.tsv).

- [전체 지표](tables/metrics.tsv) · [seed 평균과 표준편차](tables/seed_summary.tsv)
- [kNN 지표](tables/knn_metrics.tsv) · [고정 query](tables/knn_query_panel.tsv) · [고정 reference](tables/knn_reference_panel.tsv)
- [test co-culture bootstrap](tables/test_cluster_bootstrap.json)
- seed별 checkpoint·전체 세포 embedding·예측: `{root.resolve()}/seed_<seed>/`
- 원본 H5AD: `t2:{config.get('source_h5ad','')}`

이번 실행은 같은 분할의 v3를 평가한 결과다. v0–v4 또는 다른 모델과 같은 입력·분할로 비교한 구조 대조실험은 포함하지 않는다. Doublet 처리 기록과 배치 영향을 반영한 추가 검증이 필요하다.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    manifest = {"schema_version": 1, "complete": True, "completed_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                "model": "v3", "seeds": seeds, "primary_seed": primary, "report": str((output / "report.md").resolve()),
                "n_input_cells": len(m), "n_supervised_cells": int(m.diagnosis_eligible.sum()), "n_donor_ids": int(m.donor_id.nunique()),
                "test_donors": int(primary_test["n"]), "test_components": int(primary_test["independent_components"]),
                "input_mode": "raw RNA log1p CP10K; no scVI", "singlet_status": "upstream_doublet_removal_unknown",
                "gene_mapping": mapping, "figures": figures, "inputs_sha256": inputs,
                "evaluator_sha256": _sha(__file__), "test_used_for_selection": False,
                "outputs_sha256": {str(p.relative_to(output)): _sha(p) for p in sorted(output.rglob("*")) if p.is_file() and p.name != "report_manifest.json"}}
    _save(output / "report_manifest.json", manifest)
    _progress(progress, "evaluation_complete", report=manifest["report"])
    return manifest
