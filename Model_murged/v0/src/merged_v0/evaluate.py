"""Donor-level evaluation for the first merged model.

All diagnostic metrics use held-out donors, not cells as independent replicates.
The training runner supplies exact group predictions: mean cell embeddings in
donor/type/region groups -> prototype head -> probabilities.  Group probabilities
are averaged with equal weight.  Cell-probability averaging is available only as
an explicitly marked fallback.  The kNN panel is chosen from metadata alone, so
every arm uses the same test queries and train references.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors


LABEL_NAMES = {0: "Control", 1: "ASD", 2: "Dup15q"}
PROB_COLUMNS = ("p_control", "p_asd", "p_dup15q")
ARM_NAMES = {
    "knowledge": "A: knowledge readout",
    "structure": "B: structural branch",
    "fusion": "C: fusion",
    "fusion_aux": "D: fusion + structural objectives",
}


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _metadata(metadata: pd.DataFrame | str | Path) -> pd.DataFrame:
    m = pd.read_csv(metadata, sep="\t") if isinstance(metadata, (str, Path)) else metadata.copy()
    aliases = {"donor": "donor_id", "model_split": "split", "diagnosis_code": "diagnosis"}
    m = m.rename(columns={old: new for old, new in aliases.items() if old in m and new not in m})
    required = {"donor_id", "diagnosis", "cell_type", "region", "dataset", "split"}
    missing = required - set(m)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")
    m = m.reset_index(drop=True)
    if m[list(required)].isna().any().any():
        raise ValueError("Evaluation metadata must not contain missing donor/label/group/split values")
    m["donor_id"] = m.donor_id.astype(str)
    if not pd.api.types.is_numeric_dtype(m.diagnosis):
        converted = m.diagnosis.map({name: code for code, name in LABEL_NAMES.items()})
        if converted.notna().all():
            m["diagnosis"] = converted
    numeric_dx = pd.to_numeric(m.diagnosis, errors="raise")
    if not np.equal(numeric_dx, np.floor(numeric_dx)).all():
        raise ValueError("Diagnosis codes must be integers")
    m["diagnosis"] = numeric_dx.astype(int)
    m["split"] = m.split.astype(str).replace({"validation": "val"})
    m["dataset"] = m.dataset.astype(str)
    if not m.split.isin(["train", "val", "test"]).all():
        raise ValueError("Metadata split must be train/val/test")
    if (m.groupby("donor_id").split.nunique() > 1).any():
        raise ValueError("The same donor occurs in multiple splits")
    if (m.groupby("donor_id").diagnosis.nunique() > 1).any():
        raise ValueError("A donor has conflicting diagnoses; resolve this before evaluation")
    if "cell_id" not in m:
        m["cell_id"] = np.arange(len(m)).astype(str)
    elif m.cell_id.astype(str).duplicated().any():
        raise ValueError("cell_id must uniquely identify each row")
    return m


def _probabilities(probabilities: np.ndarray, n: int, n_classes: int = 3) -> np.ndarray:
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != (n, n_classes):
        raise ValueError(f"Expected probabilities shape {(n, n_classes)}, got {p.shape}")
    if not np.isfinite(p).all() or (p < -1e-7).any():
        raise ValueError("Probabilities must be finite and nonnegative")
    p = np.maximum(p, 0)
    total = p.sum(axis=1)
    if (total <= 0).any():
        raise ValueError("Each probability row must have positive total mass")
    return p / total[:, None]


def _binary_auc(y: np.ndarray, score: np.ndarray, positive: int = 1) -> float | None:
    target = np.asarray(y) == positive
    if not target.any() or target.all():
        return None
    return float(roc_auc_score(target, score))


def classification_metrics(y: np.ndarray, probabilities: np.ndarray,
                           labels: Iterable[int] = (0, 1, 2)) -> dict:
    """Return JSON-safe metrics; undefined AUROCs/recalls are ``None``.

    ``asd_vs_control_*`` restricts to true Control/ASD donors and renormalizes
    their probabilities, whereas unprefixed metrics use the full classifier.
    """
    labels = tuple(int(v) for v in labels)
    if len(set(labels)) != len(labels) or not labels:
        raise ValueError("labels must be nonempty and unique")
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, labels).all():
        raise ValueError("y must be a vector of the supplied labels")
    y = y.astype(int)
    p = _probabilities(probabilities, len(y), len(labels))
    if not len(y):
        return {"n_donors": 0, "auroc_ovr_macro": None, "balanced_accuracy": None,
                "macro_f1": None, "control_recall": None, "asd_recall": None,
                "accuracy": None, "asd_vs_control_auroc": None,
                "asd_vs_control_balanced_accuracy": None,
                "asd_vs_control_control_recall": None, "asd_vs_control_asd_recall": None,
                "cross_entropy": None, "macro_class_ce": None,
                "per_class": {}, "confusion_matrix": np.zeros((len(labels), len(labels)), int).tolist(),
                "labels": list(labels), "n_auc_classes": 0}
    pred = np.asarray(labels)[p.argmax(axis=1)]
    per_class = {}
    recalls, aucs, ces = [], [], []
    for column, label in enumerate(labels):
        positive = y == label
        recall = float((pred[positive] == label).mean()) if positive.any() else None
        auc = _binary_auc(y, p[:, column], label)
        ce = float(-np.log(p[positive, column].clip(1e-12)).mean()) if positive.any() else None
        per_class[LABEL_NAMES.get(label, str(label))] = {
            "label": label, "support": int(positive.sum()), "recall": recall,
            "auroc_ovr": auc, "cross_entropy": ce,
        }
        if recall is not None:
            recalls.append(recall)
            ces.append(ce)
        if auc is not None:
            aucs.append(auc)
    label_index = {label: column for column, label in enumerate(labels)}
    result = {
        "n_donors": int(len(y)), "labels": list(labels),
        "auroc_ovr_macro": float(np.mean(aucs)) if aucs else None,
        "n_auc_classes": len(aucs),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else None,
        "macro_f1": float(f1_score(y, pred, labels=list(labels), average="macro", zero_division=0)),
        "accuracy": float((pred == y).mean()),
        "control_recall": per_class.get("Control", {}).get("recall"),
        "asd_recall": per_class.get("ASD", {}).get("recall"),
        "cross_entropy": float(-np.log(p[np.arange(len(y)), [label_index[v] for v in y]].clip(1e-12)).mean()),
        "macro_class_ce": float(np.mean(ces)) if ces else None,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y, pred, labels=list(labels)).tolist(),
        "asd_vs_control_auroc": None, "asd_vs_control_balanced_accuracy": None,
        "asd_vs_control_control_recall": None, "asd_vs_control_asd_recall": None,
    }
    if 0 in label_index and 1 in label_index:
        use = np.isin(y, [0, 1])
        yy = y[use]
        pp = p[use][:, [label_index[0], label_index[1]]]
        total = pp.sum(1)
        s = np.divide(pp[:, 1], total, out=np.full(len(pp), .5), where=total > 0)
        binary_pred = (s > .5).astype(int)  # ties use Control, consistent with argmax order
        rec = {}
        for label in (0, 1):
            m = yy == label
            rec[label] = float((binary_pred[m] == label).mean()) if m.any() else None
        valid_rec = [v for v in rec.values() if v is not None]
        result.update(asd_vs_control_auroc=_binary_auc(yy, s),
                      asd_vs_control_balanced_accuracy=float(np.mean(valid_rec)) if valid_rec else None,
                      asd_vs_control_control_recall=rec[0], asd_vs_control_asd_recall=rec[1],
                      n_asd_control_donors=int(use.sum()))
    return _json_safe(result)


def _group_predictions(metadata: pd.DataFrame, probabilities: np.ndarray, split: str,
                       keep_dataset: bool = False) -> pd.DataFrame:
    m = _metadata(metadata)
    p = _probabilities(probabilities, len(m))
    m = m.assign(**{column: p[:, i] for i, column in enumerate(PROB_COLUMNS)})
    m = m[m.split == split].copy()
    keys = ["donor_id"] + (["dataset"] if keep_dataset else [])
    columns = keys + ["diagnosis", *PROB_COLUMNS, "n_cells", "n_groups", "datasets"]
    if m.empty:
        return pd.DataFrame(columns=columns)
    group_keys = keys + ["cell_type", "region"]
    grouped = m.groupby(group_keys, sort=True, dropna=False)
    means = grouped[list(PROB_COLUMNS)].mean().reset_index()
    result = means.groupby(keys, sort=True)[list(PROB_COLUMNS)].mean().reset_index()
    info = m.groupby(keys, sort=True).agg(diagnosis=("diagnosis", "first"), n_cells=("diagnosis", "size"),
                                       datasets=("dataset", lambda v: ",".join(sorted(set(v)))))
    info["n_groups"] = means.groupby(keys).size()
    result = result.merge(info.reset_index(), on=keys, validate="one_to_one")
    return result[columns]


def group_donor_predictions(metadata: pd.DataFrame, cell_probabilities: np.ndarray,
                            split: str = "test") -> pd.DataFrame:
    """Fallback: average cell probabilities within groups, then groups.

    This is NOT equivalent to applying a nonlinear prototype head after mean
    embeddings. Actual-model evaluation should supply group/donor predictions.
    """
    return _group_predictions(metadata, cell_probabilities, split)


def donor_predictions_from_groups(groups: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """Aggregate exact runner-supplied bag probabilities equally by donor."""
    required = {"donor_id", "cell_type", "region", "diagnosis", "split", *PROB_COLUMNS}
    if required - set(groups):
        raise ValueError(f"Group predictions are missing columns: {sorted(required - set(groups))}")
    g = groups[groups.split.astype(str) == split].copy()
    g["donor_id"] = g.donor_id.astype(str)
    if g.duplicated(["donor_id", "cell_type", "region"]).any():
        raise ValueError("Exact group predictions have duplicate donor/type/region rows")
    if (g.groupby("donor_id").diagnosis.nunique() > 1).any():
        raise ValueError("Group predictions contain conflicting donor diagnoses")
    g.loc[:, list(PROB_COLUMNS)] = _probabilities(g[list(PROB_COLUMNS)].to_numpy(), len(g))
    result = g.groupby("donor_id", sort=True)[list(PROB_COLUMNS)].mean()
    result["diagnosis"] = g.groupby("donor_id").diagnosis.first()
    result["n_groups"] = g.groupby("donor_id").size()
    if "n_cells" in g:
        result["n_cells"] = g.groupby("donor_id").n_cells.sum()
    return result.reset_index()


def within_dataset_metrics_from_donors(predictions: pd.DataFrame, split: str = "test") -> dict:
    """Source-specific metrics from exact donor/source bag-head predictions."""
    required = {"donor_id", "dataset", "diagnosis", *PROB_COLUMNS}
    if required - set(predictions):
        raise ValueError(f"Source predictions are missing columns: {sorted(required - set(predictions))}")
    frame = predictions.copy()
    if "split" in frame:
        frame = frame[frame.split.astype(str) == split]
    if frame.duplicated(["donor_id", "dataset"]).any():
        raise ValueError("Source predictions must have one row per donor/dataset")
    by_dataset = {str(dataset): classification_metrics(value.diagnosis.to_numpy(dtype=int),
                                                       value[list(PROB_COLUMNS)].to_numpy())
                  for dataset, value in frame.groupby("dataset", sort=True)}
    usable = [v["asd_vs_control_auroc"] for v in by_dataset.values() if v["asd_vs_control_auroc"] is not None]
    return {"split": split, "by_dataset": by_dataset,
            "within_dataset_asd_vs_control_auroc": float(np.mean(usable)) if usable else None,
            "n_datasets_with_asd_and_control": len(usable),
            "aggregation": "exact runner donor/dataset predictions; equal defined source AUROC mean"}


def within_dataset_metrics(metadata: pd.DataFrame, cell_probabilities: np.ndarray,
                           split: str = "test") -> dict:
    """Evaluate each source separately; a donor present twice forms two units."""
    units = _group_predictions(metadata, cell_probabilities, split, keep_dataset=True)
    by_dataset = {}
    for dataset, frame in units.groupby("dataset", sort=True):
        by_dataset[str(dataset)] = classification_metrics(frame.diagnosis.to_numpy(), frame[list(PROB_COLUMNS)].to_numpy())
    usable = [value["asd_vs_control_auroc"] for value in by_dataset.values()
              if value["asd_vs_control_auroc"] is not None]
    return {"split": split, "by_dataset": by_dataset,
            "within_dataset_asd_vs_control_auroc": float(np.mean(usable)) if usable else None,
            "n_datasets_with_asd_and_control": len(usable),
            "aggregation": "equal mean of defined per-dataset ASD-vs-Control AUROCs; donor/dataset units"}


def _balanced_indices(metadata: pd.DataFrame, indices: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    if cap <= 0:
        raise ValueError("Panel cap must be positive")
    if len(indices) <= cap:
        return np.sort(indices)
    groups = []
    for _, frame in metadata.iloc[indices].groupby(["cell_type", "donor_id"], sort=True):
        groups.append(rng.permutation(frame.index.to_numpy()))
    groups = [groups[i] for i in rng.permutation(len(groups))]
    selected = []
    for offset in range(max(map(len, groups))):
        for group in groups:
            if offset < len(group):
                selected.append(group[offset])
                if len(selected) == cap:
                    return np.sort(selected)
    return np.sort(selected)


def make_knn_panels(metadata: pd.DataFrame, query_cap: int = 3000,
                    reference_cap: int = 12000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    m = _metadata(metadata)
    train = np.flatnonzero(m.split.to_numpy() == "train")
    test = np.flatnonzero(m.split.to_numpy() == "test")
    rng = np.random.default_rng(seed)
    queries = _balanced_indices(m, test, query_cap, rng)
    references = _balanced_indices(m, train, reference_cap, rng)
    return queries, references


def _panel_digest(metadata: pd.DataFrame, indices: np.ndarray) -> str:
    return hashlib.sha256("\n".join(metadata.iloc[indices].cell_id.astype(str)).encode()).hexdigest()


def knn_purity(embedding: np.ndarray, metadata: pd.DataFrame, k: int = 30,
               query_cap: int = 3000, reference_cap: int = 12000,
               seed: int = 0) -> dict:
    """Cosine test-query -> train-reference type purity and classification.

    Scores are averaged within donor/type, then across donors within each type,
    then equally across types. This is not the historical 3-type 15-NN accuracy.
    """
    m = _metadata(metadata)
    z = np.asarray(embedding)
    if z.ndim != 2 or len(z) != len(m) or not np.isfinite(z).all():
        raise ValueError("Embedding must be a finite [metadata rows, dimensions] matrix")
    if k < 1:
        raise ValueError("k must be positive")
    q, ref = make_knn_panels(m, query_cap, reference_cap, seed)
    if not len(q) or not len(ref):
        return {"purity": None, "accuracy": None, "k": k, "n_queries": len(q), "n_references": len(ref)}
    effective_k = min(k, len(ref))
    # Donor splits have already been checked, so no query donor can be a reference.
    model = NearestNeighbors(n_neighbors=effective_k, metric="cosine", algorithm="brute", n_jobs=4)
    model.fit(np.asarray(z[ref], dtype=np.float32))
    near = model.kneighbors(np.asarray(z[q], dtype=np.float32), return_distance=False)
    neighbor_type = m.cell_type.to_numpy()[ref][near]
    truth = m.cell_type.to_numpy()[q]
    purity = (neighbor_type == truth[:, None]).mean(1)
    predicted = []
    for labels in neighbor_type:
        values, counts = np.unique(labels, return_counts=True)
        predicted.append(values[np.argmax(counts)])
    panel = m.iloc[q][["donor_id", "cell_type"]].copy()
    panel["purity"] = purity
    panel["accuracy"] = np.asarray(predicted) == truth
    per_donor_type = panel.groupby(["cell_type", "donor_id"])[["purity", "accuracy"]].mean()
    per_type = per_donor_type.groupby(level="cell_type").mean()
    return _json_safe({"purity": float(per_type.purity.mean()), "accuracy": float(per_type.accuracy.mean()),
                       "k": effective_k, "requested_k": k, "n_queries": len(q), "n_references": len(ref),
                       "n_query_donors": panel.donor_id.nunique(), "n_query_types": len(per_type),
                       "query_panel_sha256": _panel_digest(m, q),
                       "reference_panel_sha256": _panel_digest(m, ref),
                       "split": "test query -> train reference; no shared donors",
                       "aggregation": "within donor/type, donors within type, then equal type mean",
                       "per_type": {str(t): row.to_dict() for t, row in per_type.iterrows()}})


def _fast_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    def auc(target, score):
        pos, neg = score[target], score[~target]
        if not len(pos) or not len(neg):
            return np.nan
        difference = pos[:, None] - neg[None, :]
        return float(((difference > 0).sum() + .5 * (difference == 0).sum()) / difference.size)
    predicted = p.argmax(1)
    present = np.unique(y)
    per_recall = {c: float((predicted[y == c] == c).mean()) for c in present}
    use = np.isin(y, [0, 1])
    pp = p[use, :2]
    total = pp.sum(1)
    score = np.divide(pp[:, 1], total, out=np.full(len(pp), .5), where=total > 0)
    class_aucs = [auc(y == c, p[:, c]) for c in range(3)]
    valid_aucs = [value for value in class_aucs if np.isfinite(value)]
    return {"auroc_ovr_macro": float(np.mean(valid_aucs)) if valid_aucs else np.nan,
            "asd_vs_control_auroc": auc(y[use] == 1, score),
            "balanced_accuracy": float(np.mean(list(per_recall.values()))),
            "control_recall": per_recall.get(0, np.nan), "accuracy": float((predicted == y).mean())}


def paired_donor_bootstrap(baseline: pd.DataFrame, candidate: pd.DataFrame,
                           n_bootstrap: int = 999, seed: int = 0) -> dict:
    """Stratified paired donor bootstrap for candidate-minus-baseline metrics."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    frames = []
    for frame in (baseline, candidate):
        f = frame.copy()
        f["donor_id"] = f.donor_id.astype(str)
        if f.donor_id.duplicated().any():
            raise ValueError("Bootstrap requires one row per donor")
        frames.append(f.set_index("donor_id").sort_index())
    a, b = frames
    if not a.index.equals(b.index):
        raise ValueError("Paired comparison donor IDs differ")
    if not np.array_equal(a.diagnosis.to_numpy(), b.diagnosis.to_numpy()):
        raise ValueError("Paired comparison donor labels differ")
    y = a.diagnosis.to_numpy(dtype=int)
    if not len(y) or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Bootstrap requires at least one donor with valid diagnosis")
    pa = _probabilities(a[list(PROB_COLUMNS)].to_numpy(), len(a))
    pb = _probabilities(b[list(PROB_COLUMNS)].to_numpy(), len(b))
    ma, mb = _fast_metrics(y, pa), _fast_metrics(y, pb)
    replicates = {key: [] for key in ma}
    strata = [np.flatnonzero(y == c) for c in np.unique(y)]
    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        indices = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        aa, bb = _fast_metrics(y[indices], pa[indices]), _fast_metrics(y[indices], pb[indices])
        for key in replicates:
            delta = bb[key] - aa[key]
            if np.isfinite(delta):
                replicates[key].append(delta)
    return _json_safe({"n_donors": len(y), "bootstrap_replicates": n_bootstrap, "seed": seed,
                       "estimand": "candidate - baseline; fixed trained models; paired, diagnosis-stratified donor bootstrap",
                       "metrics": {key: {"difference": mb[key] - ma[key],
                                         "ci_lower_95": float(np.quantile(values, .025)) if values else None,
                                         "ci_upper_95": float(np.quantile(values, .975)) if values else None,
                                         "valid_replicates": len(values)}
                                   for key, values in replicates.items()}})


def paired_within_dataset_bootstrap(baseline: pd.DataFrame, candidate: pd.DataFrame,
                                    n_bootstrap: int = 999, seed: int = 0) -> dict:
    """Compare mean source-specific ASD/Control AUC by paired donor blocks.

    The same person's predictions in multiple sources move together. Resampling
    source units independently would overstate the number of independent people.
    Sources with both labels in the original cohort are held fixed; a resample
    missing a required class in one such source is skipped, never redefined as a
    different source average.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    frames = []
    for value in (baseline, candidate):
        f = value.copy()
        if "split" in f:
            f = f[f.split.astype(str) == "test"].copy()
        f["donor_id"] = f.donor_id.astype(str)
        f["dataset"] = f.dataset.astype(str)
        if f.duplicated(["donor_id", "dataset"]).any():
            raise ValueError("Source bootstrap needs one prediction per donor/dataset")
        if (f.groupby("donor_id").diagnosis.nunique() > 1).any():
            raise ValueError("Source bootstrap donor diagnoses conflict across datasets")
        frames.append(f.set_index(["donor_id", "dataset"]).sort_index())
    a, b = frames
    if not a.index.equals(b.index) or not a.diagnosis.astype(int).equals(b.diagnosis.astype(int)):
        raise ValueError("Paired source prediction IDs or labels differ")
    y = a.diagnosis.to_numpy(dtype=int)
    if not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Source diagnoses must be Control/ASD/Dup15q codes")
    pa = _probabilities(a[list(PROB_COLUMNS)].to_numpy(), len(a))
    pb = _probabilities(b[list(PROB_COLUMNS)].to_numpy(), len(b))
    source = np.asarray(a.index.get_level_values("dataset"))
    donor = np.asarray(a.index.get_level_values("donor_id"))
    eligible = [s for s in np.unique(source) if set(y[source == s]) >= {0, 1}]
    base_result = {"metric": "within_dataset_asd_vs_control_auroc",
                   "bootstrap_replicates": n_bootstrap, "seed": seed,
                   "datasets": list(eligible), "n_donors": int(len(np.unique(donor))),
                   "estimand": "candidate - baseline mean source-specific ASD/Control AUROC; paired diagnosis-stratified donor blocks",
                   "difference": None, "ci_lower_95": None, "ci_upper_95": None,
                   "valid_replicates": 0}
    if not eligible:
        return {**base_result, "reason": "No test source contains both ASD and Control"}

    def measure(indices, probabilities):
        values = []
        for dataset in eligible:
            ids = indices[(source[indices] == dataset) & np.isin(y[indices], [0, 1])]
            if set(y[ids]) != {0, 1}:
                return None
            pp = probabilities[ids, :2]
            total = pp.sum(1)
            score = np.divide(pp[:, 1], total, out=np.full(len(pp), .5), where=total > 0)
            positive, negative = score[y[ids] == 1], score[y[ids] == 0]
            delta = positive[:, None] - negative[None, :]
            values.append(float(((delta > 0).sum() + .5 * (delta == 0).sum()) / delta.size))
        return float(np.mean(values))

    original = np.arange(len(y))
    base_result["difference"] = measure(original, pb) - measure(original, pa)
    donor_label = a.reset_index().groupby("donor_id").diagnosis.first()
    strata = [donor_label.index[donor_label == label].to_numpy() for label in np.unique(donor_label)]
    block = {d: np.flatnonzero(donor == d) for d in donor_label.index}
    rng, values = np.random.default_rng(seed), []
    for _ in range(n_bootstrap):
        sampled = np.concatenate([rng.choice(group, len(group), replace=True) for group in strata])
        indices = np.concatenate([block[d] for d in sampled])
        aa, bb = measure(indices, pa), measure(indices, pb)
        if aa is not None and bb is not None:
            values.append(bb - aa)
    if values:
        base_result.update(ci_lower_95=float(np.quantile(values, .025)),
                           ci_upper_95=float(np.quantile(values, .975)), valid_replicates=len(values))
    return _json_safe(base_result)


def source_only_baseline(metadata: pd.DataFrame, seed: int = 0) -> dict:
    """Train-only donor source-fraction reference; RNA is never used."""
    m = _metadata(metadata)
    counts = pd.crosstab(m.donor_id, m.dataset).astype(float)
    x = counts.div(counts.sum(axis=1), axis=0)
    info = m.groupby("donor_id").agg(diagnosis=("diagnosis", "first"), split=("split", "first"))
    info = info.reindex(x.index)
    tr = info.split.to_numpy() == "train"
    if len(np.unique(info.diagnosis.to_numpy()[tr])) < 2:
        return {"available": False, "reason": "Fewer than two train diagnoses"}
    classifier = LogisticRegression(C=1., class_weight="balanced", max_iter=2000, random_state=seed)
    classifier.fit(x.to_numpy()[tr], info.diagnosis.to_numpy()[tr])
    probabilities = np.zeros((len(x), 3))
    probabilities[:, classifier.classes_.astype(int)] = classifier.predict_proba(x.to_numpy())
    results = {}
    for split in ("val", "test"):
        take = info.split.to_numpy() == split
        results[split] = classification_metrics(info.diagnosis.to_numpy()[take], probabilities[take])
    return {"available": True, "method": "train-fitted balanced multinomial logistic regression, C=1; donor dataset fractions only",
            "dataset_columns": list(x), **results}


def evaluate_run(run_dir: str | Path, metadata: pd.DataFrame, *, arm: str | None = None,
                 seed: int = 0, k: int = 30, query_cap: int = 3000,
                 reference_cap: int = 12000) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    m = _metadata(metadata)
    probability_path = run_dir / "cell_probabilities.npy"
    probabilities = np.load(probability_path, mmap_mode="r") if probability_path.is_file() else None
    group_path = run_dir / "group_predictions.tsv"
    groups = pd.read_csv(group_path, sep="\t", dtype={"donor_id": str}) if group_path.is_file() else None
    metrics = {}
    for split in ("val", "test"):
        destination = run_dir / ("donor_predictions.tsv" if split == "test" else "donor_predictions_val.tsv")
        if destination.is_file():
            frame = pd.read_csv(destination, sep="\t", dtype={"donor_id": str})
            method = "runner exact mean-embedding -> prototype head -> equal group-probability mean"
        elif groups is not None:
            frame = donor_predictions_from_groups(groups, split)
            frame.to_csv(destination, sep="\t", index=False)
            method = "exact group mean-embedding -> prototype probabilities -> equal group mean"
        elif probabilities is not None:
            frame = group_donor_predictions(m, probabilities, split)
            frame.to_csv(destination, sep="\t", index=False)
            method = "FALLBACK cell probabilities -> group mean -> equal group mean; not exact bag head"
        else:
            raise ValueError("No donor/group/cell predictions available for evaluation")
        expected = set(m.loc[m.split == split, "donor_id"])
        if frame.donor_id.duplicated().any() or set(frame.donor_id.astype(str)) != expected:
            raise ValueError(f"{split} donor prediction IDs do not match prepared metadata")
        expected_dx = m[m.split == split].groupby("donor_id").diagnosis.first()
        actual_dx = frame.assign(donor_id=frame.donor_id.astype(str)).set_index("donor_id").diagnosis
        if not expected_dx.sort_index().equals(actual_dx.astype(int).sort_index()):
            raise ValueError(f"{split} donor prediction diagnoses do not match metadata")
        metrics[("val_" if split == "val" else "") + "prediction_aggregation"] = method
        value = classification_metrics(frame.diagnosis.to_numpy(dtype=int), frame[list(PROB_COLUMNS)].to_numpy())
        metrics.update({("val_" if split == "val" else "") + key: v
                        for key, v in value.items() if not isinstance(v, (dict, list))})
        _save_json(run_dir / f"{split}_classification.json", value)
    source_path = run_dir / "donor_dataset_predictions.tsv"
    if source_path.is_file():
        within = within_dataset_metrics_from_donors(pd.read_csv(source_path, sep="\t", dtype={"donor_id": str}))
        metrics["within_dataset_prediction_aggregation"] = "runner exact donor/dataset predictions"
    elif probabilities is not None:
        within = within_dataset_metrics(m, probabilities)
        metrics["within_dataset_prediction_aggregation"] = "FALLBACK cell-probability aggregation"
    else:
        within = {"split": "test", "by_dataset": {}, "within_dataset_asd_vs_control_auroc": None,
                  "n_datasets_with_asd_and_control": 0, "aggregation": "unavailable"}
        metrics["within_dataset_prediction_aggregation"] = "unavailable"
    rows = [{"dataset": key, **{k: v for k, v in value.items() if not isinstance(v, (list, dict))}}
            for key, value in within["by_dataset"].items()]
    pd.DataFrame(rows).to_csv(run_dir / "within_dataset_metrics.tsv", sep="\t", index=False)
    metrics["within_dataset_asd_vs_control_auroc"] = within["within_dataset_asd_vs_control_auroc"]
    _save_json(run_dir / "within_dataset_metrics.json", within)
    if (run_dir / "cell_embeddings.npy").is_file():
        z = np.load(run_dir / "cell_embeddings.npy", mmap_mode="r")
        knn = knn_purity(z, m, k, query_cap, reference_cap, seed=0)
        _save_json(run_dir / "knn_metrics.json", knn)
        metrics["celltype_knn_purity"] = knn["purity"]
        metrics["celltype_knn_accuracy"] = knn["accuracy"]
        metrics["knn_query_panel_sha256"] = knn.get("query_panel_sha256")
        metrics["knn_reference_panel_sha256"] = knn.get("reference_panel_sha256")
    if arm != "knowledge" and (run_dir / "z_struct.npy").is_file():
        structural = knn_purity(np.load(run_dir / "z_struct.npy", mmap_mode="r"), m,
                                k, query_cap, reference_cap, seed=0)
        _save_json(run_dir / "structure_knn_metrics.json", structural)
        metrics["structure_knn_purity"] = structural["purity"]
        metrics["structure_knn_accuracy"] = structural["accuracy"]
    metrics = _json_safe(metrics)
    _save_json(run_dir / "metrics.json", metrics)
    return {"arm": arm or run_dir.parent.name, "seed": int(seed), "run_dir": str(run_dir), "metrics": metrics}


def _table_markdown(frame: pd.DataFrame) -> list[str]:
    columns = list(frame)
    def display(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}"
        return str(value)
    return ["| " + " | ".join(map(str, columns)) + " |", "| " + " | ".join(["---"] * len(columns)) + " |",
            *["| " + " | ".join(display(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)]]


def _input_report_lines(manifest: dict, config: dict) -> list[str]:
    """Describe the actual prepared input, including corrected-expression runs.

    Source h5ad dimensions and readout dimensions can differ: the h5ad may be
    used only to establish cell identities for an existing 3,000-gene corrected
    matrix. Never infer the readout's gene universe from that h5ad alone.
    """
    protocol = manifest.get("protocol") or {}
    def value(key, default=None):
        return manifest.get(key, protocol.get(key, config.get(key, default)))
    def count(v):
        try:
            return f"{int(v):,}"
        except (TypeError, ValueError):
            return "manifest에서 확인"
    selected = value("selected_genes", value("n_genes"))
    readout_genes = value("readout_genes")
    source_genes = value("source_genes", value("expected_source_genes"))
    mode = str(value("input_mode", value("expression_mode", "")))
    normalization = str(value("normalization", ""))
    synthetic = bool(manifest.get("synthetic", False))
    corrected = ("scvi" in mode.lower() or bool(value("scvi_corrected_expression", False)))
    gene_selection = value("gene_selection", "")
    if isinstance(gene_selection, dict):
        gene_selection = json.dumps(gene_selection, ensure_ascii=False)
    lines = ["## 실제 입력과 분석 범위", "",
             f"- 분석 세포: {count(value('cells', value('n_cells')))}개, donor {count(value('donors', value('n_donors')))}명."]
    split_donors = value("split_donors", value("expected_split_donors"))
    if isinstance(split_donors, dict):
        lines.append("- Donor 분할: " + " / ".join(f"{name} {count(split_donors.get(name))}" for name in ("train", "val", "test")) + ".")
    excluded = value("excluded_donors", [])
    if excluded:
        lines.append("- 사전에 정한 제외 donor: " + ", ".join(map(str, excluded)) + ". 원본 보정 파일 전체와 실제 분석 코호트의 크기를 구분한다.")
    if synthetic:
        lines += ["- 입력은 합성 데이터다. 여기의 수치는 코드 동작 검증용이며 실제 생물학적 성능이 아니다.",
                  f"- 구조 경로의 합성 유전자 {count(selected)}개와 합성 128차원 readout을 사용한다."]
    elif corrected:
        if readout_genes is None:
            readout_genes = selected
        lines += ["- 협업 모델 원본의 **scVI 보정 발현**을 사용한다. 값의 단위는 기존 보정 파일의 log1p CP10k이며 보정된 값을 raw count로 간주해 다시 정규화하지 않는다.",
                  f"- 지식 경로: 동일한 보정 발현의 고정 유전자 {count(readout_genes)}개를 가중치로 사용하는 128차원 readout.",
                  f"- 구조 경로: 같은 보정 발현에서 원본과 순서를 맞춘 고정 유전자 {count(selected)}개 → 연속 발현 토큰 → 공유 MLP → 64차원 표현.",
                  "- 두 경로에 동일한 유전자·보정 발현을 제공하는 대조다. 더 큰 raw-count 유전자 집합을 지식 경로에 추가하지 않는다.",
                  "- SysVI latent embedding을 사용하지 않는다. scVI 보정 발현을 사용하는 것과 SysVI latent를 입력하는 것은 구분한다.",
                  "- 기존 scVI 보정 파일을 재사용한 탐색 비교이며, 이 실행에서 train donor만으로 보정 모델을 새로 적합한 검증은 아니다."]
        fit_scope = value("corrected_fit_scope")
        if fit_scope:
            lines.append(f"- 보정 모델의 기록된 원래 적합 범위: {fit_scope}.")
    elif "raw" in mode.lower() or normalization.startswith("log1p CP10k using all source genes"):
        if readout_genes is None:
            readout_genes = source_genes
        lines += [f"- Raw count에서 전체 source 유전자 기준 log1p CP10k를 계산한다. 입력 모드: {mode or 'raw-logCP10k'}.",
                  f"- 지식 경로: 전체 입력 유전자 {count(readout_genes)}개의 발현 가중 128차원 readout.",
                  f"- 구조 경로: train에서 선정한 고정 유전자 {count(selected)}개 → 연속 발현 토큰 → 공유 MLP → 64차원 표현.",
                  "- scVI 보정 발현이나 SysVI latent embedding을 입력하지 않는 raw-count 실험이다."]
    else:
        lines += [f"- 입력 모드: {mode or '별도 입력 manifest 확인'}. 정규화: {normalization or '입력 manifest 확인'}.",
                  f"- 지식 경로 readout 유전자: {count(readout_genes)}개, 구조 경로 유전자: {count(selected)}개.",
                  "- 입력의 보정 여부와 두 경로의 유전자 범위는 prepared_manifest.json에 기록된 실제 조건을 따른다."]
    if gene_selection:
        lines.append(f"- 유전자 집합 정책: {gene_selection}.")
    lines += ["- 결합: 192→128 표현 → donor×세포 유형×영역 평균 → 질환/Control prototype 분류.",
              "- 복원은 구조 경로만 사용하며, 가리지 않은 지식 readout으로 정답을 우회하지 않는다.",
              "- 기존에 평가한 donor 코호트의 새 모델 비교이며, 독립적인 새 외부 검증이 아니다.", ""]
    return lines


def summarize_runs(run_records: list[dict], report_dir: str | Path,
                   prepared_manifest: dict, config: dict) -> dict:
    """Write traceable tables, standalone figures, and an exploratory report."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    table_dir, figure_dir = report_dir / "tables", report_dir / "figures"
    table_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(exist_ok=True)
    # Keep the preparation manifest passed to training immutable: its digest is
    # part of resume identity. Source-only evaluation belongs to the report copy.
    prepared_manifest = dict(prepared_manifest)
    if "source_only_baseline" not in prepared_manifest:
        metadata_path = prepared_manifest.get("metadata_path")
        if metadata_path and Path(metadata_path).is_file():
            prepared_manifest["source_only_baseline"] = source_only_baseline(metadata_path)
    records, donor_frames, source_frames = [], {}, {}
    for record in run_records:
        record = dict(record)
        run_dir = Path(record["run_dir"])
        metrics = record.get("metrics") or json.loads((run_dir / "metrics.json").read_text())
        arm, seed = str(record["arm"]), int(record["seed"])
        records.append({"arm": arm, "seed": seed, "run_dir": str(run_dir), **metrics})
        predictions = run_dir / "donor_predictions.tsv"
        if predictions.is_file():
            donor_frames[(arm, seed)] = pd.read_csv(predictions, sep="\t", dtype={"donor_id": str})
        source_predictions = run_dir / "donor_dataset_predictions.tsv"
        if source_predictions.is_file():
            source_frames[(arm, seed)] = pd.read_csv(source_predictions, sep="\t", dtype={"donor_id": str})
    if not records:
        raise ValueError("No completed runs to summarize")
    frame = pd.DataFrame(records)
    if frame.duplicated(["arm", "seed"]).any():
        raise ValueError("Each arm/seed may appear only once in the evaluation summary")
    frame.to_csv(table_dir / "metrics.tsv", sep="\t", index=False)
    keys = [key for key in ["asd_vs_control_auroc", "within_dataset_asd_vs_control_auroc", "auroc_ovr_macro",
                            "balanced_accuracy", "macro_f1", "control_recall", "asd_recall", "accuracy",
                            "asd_vs_control_balanced_accuracy", "celltype_knn_purity", "celltype_knn_accuracy"]
            if key in frame]
    summary_rows = []
    for arm, group in frame.groupby("arm", sort=False):
        row = {"arm": arm, "n_seeds": group.seed.nunique()}
        for key in keys:
            numeric = pd.to_numeric(group[key], errors="coerce")
            row[key + "_mean"] = numeric.mean()
            row[key + "_std"] = numeric.std(ddof=1) if len(numeric.dropna()) > 1 else np.nan
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(table_dir / "seed_summary.tsv", sep="\t", index=False)
    primary_seed = int(config.get("primary_seed", min(frame.seed)))
    comparisons = config.get("primary_comparisons")
    if comparisons is None:
        comparisons = [config.get("primary_comparison", ["fusion_aux", "knowledge"])]
    bootstrap_rows = []
    for candidate, baseline in comparisons:
        if (baseline, primary_seed) not in donor_frames or (candidate, primary_seed) not in donor_frames:
            continue
        value = paired_donor_bootstrap(donor_frames[(baseline, primary_seed)], donor_frames[(candidate, primary_seed)],
                                       int(config.get("bootstrap_replicates", 999)), seed=0)
        for key, result in value["metrics"].items():
            bootstrap_rows.append({"candidate": candidate, "baseline": baseline, "seed": primary_seed,
                                   "bootstrap_rng_seed": value["seed"],
                                   "metric": key, **result, "estimand": value["estimand"]})
        if (baseline, primary_seed) in source_frames and (candidate, primary_seed) in source_frames:
            source_value = paired_within_dataset_bootstrap(
                source_frames[(baseline, primary_seed)], source_frames[(candidate, primary_seed)],
                int(config.get("bootstrap_replicates", 999)), seed=0)
            bootstrap_rows.append({"candidate": candidate, "baseline": baseline,
                                   **{key: value for key, value in source_value.items() if key != "seed"},
                                   "seed": primary_seed, "bootstrap_rng_seed": source_value["seed"]})
    pd.DataFrame(bootstrap_rows).to_csv(table_dir / "paired_donor_bootstrap.tsv", sep="\t", index=False)
    # Matplotlib is loaded only for reporting, never in the training worker import.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plotted = [key for key in ["asd_vs_control_auroc", "balanced_accuracy", "control_recall", "celltype_knn_purity"] if key in keys]
    if plotted:
        fig, axes = plt.subplots(1, len(plotted), figsize=(4 * len(plotted), 4), squeeze=False)
        for ax, key in zip(axes[0], plotted):
            x = np.arange(len(summary))
            means = pd.to_numeric(summary[key + "_mean"], errors="coerce").to_numpy()
            deviations = pd.to_numeric(summary[key + "_std"], errors="coerce").fillna(0).to_numpy()
            ax.bar(x, means, yerr=deviations, color="#427b9b", capsize=3)
            for i, arm in enumerate(summary.arm):
                values = pd.to_numeric(frame.loc[frame.arm == arm, key], errors="coerce")
                ax.scatter(np.repeat(i, len(values)), values, color="#182f40", s=18, zorder=3)
            ax.set_xticks(x, summary.arm, rotation=30, ha="right")
            ax.set_title(key.replace("_", " "), fontsize=10)
            ax.set_ylim(0, 1.05)
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        for extension in ("png", "svg"):
            fig.savefig(figure_dir / f"performance.{extension}", dpi=170, bbox_inches="tight")
        plt.close(fig)
    present_keys = ["arm", "n_seeds"] + [key + "_mean" for key in keys]
    shown = summary[present_keys].rename(columns={key + "_mean": key for key in keys})
    title = "# Model_murged v0 · 합성 동작 검증" if prepared_manifest.get("synthetic") else "# Model_murged v0 · 최초 결합 모델 평가"
    introduction = ("합성 prior·합성 발현으로 지식 경로와 세포 구조 경로의 결합 계산을 점검한 코드 동작 검증이다."
                    if prepared_manifest.get("synthetic") else
                    "로컬 v3의 고정 외부 유전자·질환 지식과 협업 모델 방식의 세포 구조 학습을 결합한 탐색적 비교다.")
    lines = [title, "", introduction, "",
             *_input_report_lines(prepared_manifest, config),
             "## Donor test 성능", "",
             "각 진단의 one-vs-rest AUROC를 평균한 Macro AUROC와 실제 분류 정확도를 구분한다. 정상군 recall과 ASD–Control 구분을 함께 확인한다.", "",
             *_table_markdown(shown), "",
             "표는 seed 평균이다. 한 seed만 있으면 seed 간 불확실성을 추정할 수 없다. seed 표준편차는 donor 신뢰구간이 아니다.", "",
             "![주요 성능](figures/performance.png)", "",
             "## 평가 정의", "",
             "- 정식 예측은 donor/type/region의 평균 cell embedding을 prototype head에 넣은 확률을 얻고, 각 donor 안에서 그룹을 동일 가중 평균한다.",
             "- runner의 정확한 donor/group 예측이 없을 때만 셀 확률 평균을 fallback으로 사용하며, 실행별 metrics.json에 그 사실을 표시한다.",
             "- ASD–Control AUROC는 실제 Control/ASD donor만 선택해 P(ASD)/(P(ASD)+P(Control))를 사용한다.",
             "- 데이터셋 내부 AUROC는 donor×dataset 단위를 만들고, 두 진단이 있는 출처의 AUROC를 동일 평균한다.",
             "- kNN은 metadata로 고정한 test query→train reference, cosine 거리, 유형 안 donor 평균→유형 평균이다. 다른 프로젝트의 kNN 정확도/순도와 직접 비교하지 않는다.",
             "- 정상군이 적고 출처와 진단이 연관된 코호트이므로 전체 AUROC 상승만으로 질환 생물학 학습을 입증하지 않는다.", "",
             "## 사전 비교의 donor 불확실성", "",
             f"아래 구간은 primary seed {primary_seed}의 고정된 예측에 대해 진단별 donor 수를 유지한 대응 bootstrap이다. seed 평균 차이의 구간이나 새 코호트 일반화 구간이 아니다.",
             "데이터셋 내부 AUROC의 bootstrap은 같은 donor가 여러 출처에 나타나면 그 출처별 예측들을 한 block으로 함께 재추출한다. 원래 두 진단이 있는 출처를 고정하며, 재추출에서 특정 출처의 한 진단이 사라진 반복은 제외한다.", ""]
    if bootstrap_rows:
        columns = ["candidate", "baseline", "metric", "difference", "ci_lower_95", "ci_upper_95"]
        lines += _table_markdown(pd.DataFrame(bootstrap_rows)[columns]) + [""]
    else:
        lines += ["사전 비교의 두 조건이 모두 완료되지 않아 대응 구간을 계산하지 않았다.", ""]
    source = prepared_manifest.get("source_only_baseline")
    if source:
        _save_json(report_dir / "source_only_baseline.json", source)
        lines += ["## 출처 비율만 사용하는 참고 분류", "",
                  "RNA를 사용하지 않고 train donor의 데이터셋별 세포 비율로 학습한 참고 결과다. 모델의 출처 의존이나 정보 누출을 단독으로 증명하지는 않는다.", ""]
        if source.get("available"):
            rows = [{"split": split, **{key: source[split].get(key) for key in ["auroc_ovr_macro", "asd_vs_control_auroc", "balanced_accuracy", "control_recall"]}}
                    for split in ("val", "test")]
            lines += _table_markdown(pd.DataFrame(rows)) + [""]
    lines += ["## 재현 자료", "",
              "- [실행별 지표](tables/metrics.tsv)", "- [Seed 요약](tables/seed_summary.tsv)",
              "- [Primary seed 대응 donor bootstrap](tables/paired_donor_bootstrap.tsv)",
              "- [입력 manifest](prepared_manifest.json)", "- [실행 설정](configuration.json)", ""]
    (report_dir / "report.md").write_text("\n".join(lines))
    _save_json(report_dir / "prepared_manifest.json", prepared_manifest)
    _save_json(report_dir / "configuration.json", config)
    expected_arms = config.get("arms", frame.arm.unique().tolist())
    expected_seeds = config.get("seeds", sorted(frame.seed.unique().tolist()))
    expected = {(str(arm), int(seed)) for arm in expected_arms for seed in expected_seeds}
    completed = {(str(row.arm), int(row.seed)) for row in frame.itertuples()}
    status = {"complete": expected <= completed, "evaluation_complete_for_available_runs": True,
              "expected_runs": len(expected), "completed_runs": len(frame), "arms": frame.arm.unique().tolist(),
              "seeds": sorted(frame.seed.unique().tolist()), "report": str(report_dir / "report.md"),
              "new_external_validation": False,
              "test_used_for_selection": False,
              "bootstrap_scope": "primary seed; fixed trained models; paired donor resampling"}
    _save_json(report_dir / "evaluation_status.json", status)
    return status
