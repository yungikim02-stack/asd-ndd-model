"""Recompute donor metrics and render the completed v4 text-view experiment.

This module never opens raw RNA or trains a model.  The historical reference is
the three-cohort SysVI v3-prior condition, not the 20-million-cell v3 run.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

CLASSES = ("Control", "ASD", "Dup15q")
ARMS = ("legacy_v3", "name_only", "definition", "molecular", "cellular",
        "phenotype", "all", "all_shuffled")
LABELS = {"legacy_v3": "Legacy text (refit)", "name_only": "Name only",
          "definition": "Definition", "molecular": "Molecular",
          "cellular": "Cell changes", "phenotype": "Phenotype",
          "all": "All four", "all_shuffled": "All, swapped IDs",
          "historical_v3": "Previous v3-prior/SysVI"}
KOREAN = {"legacy_v3": "기존 v3 문장 재학습", "name_only": "이름만",
          "definition": "질환 정의", "molecular": "분자 기전",
          "cellular": "세포 수준 변화", "phenotype": "임상 표현형",
          "all": "네 설명 모두", "all_shuffled": "네 설명·질환 대응 교환",
          "historical_v3": "과거 96-donor v3-prior/SysVI"}
METRICS = ("auroc_ovr_macro", "balanced_accuracy", "macro_f1", "control_recall")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def report_artifact_hashes(report):
    """Pin scientific outputs; operational status/log files remain mutable."""
    report = Path(report)
    artifacts = [report / "report.md"]
    for folder in (report / "figures", report / "tables"):
        artifacts.extend(path for path in folder.rglob("*") if path.is_file())
    return {str(path.relative_to(report)): sha(path) for path in sorted(artifacts)
            if path.is_file() and not path.name.endswith(".partial")}


def classification_metrics(labels, probabilities):
    """Exactly one equally weighted prediction per donor; no cell weighting."""
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    require(p.shape == (len(y), 3), "Three explicit class probabilities are required")
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all(), "Invalid probabilities")
    require(np.allclose(p.sum(1), 1, atol=2e-5), "Probabilities do not sum to one")
    require(set(y) == {0, 1, 2}, "All three diagnostic classes must be present")
    predicted = p.argmax(1)
    cm = confusion_matrix(y, predicted, labels=range(3))
    aucs = {str(c): float(roc_auc_score(y == c, p[:, c])) for c in range(3)}
    binary = {}
    for c in (1, 2):
        keep = (y == 0) | (y == c)
        score = p[keep, c] / np.maximum(p[keep, c] + p[keep, 0], 1e-15)
        binary[CLASSES[c]] = float(roc_auc_score(y[keep] == c, score))
    return {"donors": len(y), "donor_counts_by_class": {str(c): int((y == c).sum()) for c in range(3)},
        "auroc_ovr_macro": float(np.mean(list(aucs.values()))), "auroc_ovr_by_class": aucs,
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, labels=range(3), average="macro", zero_division=0)),
        "control_recall": float(cm[0, 0] / cm[0].sum()), "confusion_matrix": cm.tolist(),
        "disease_vs_control_auc": binary,
        "macro_donor_class_ce": float(np.mean([-np.log(np.maximum(p[y == c, c], 1e-15)).mean() for c in range(3)]))}


def donor_frame(path):
    frame = pd.read_csv(path, sep="\t", dtype={"donor_id": str})
    columns = {"donor_id", "class_index", *[f"probability_{c}" for c in range(3)]}
    require(columns <= set(frame), f"Missing prediction columns: {path}")
    require(not frame.donor_id.duplicated().any(), f"Duplicate donor predictions: {path}")
    frame = frame.sort_values("donor_id").reset_index(drop=True)
    classification_metrics(frame.class_index, frame[[f"probability_{c}" for c in range(3)]])
    return frame


def align_predictions(frames, *, reference_ids=None, reference_labels=None, allow_subset=False):
    """Cross-model comparisons require explicit equal donor IDs AND labels."""
    arrays = []
    ids, labels = reference_ids, reference_labels
    for frame in frames:
        frame = frame.copy().sort_values("donor_id").reset_index(drop=True)
        if ids is None:
            ids = frame.donor_id.tolist()
            labels = frame.class_index.to_numpy(dtype=int)
        if allow_subset:
            require(set(ids) <= set(frame.donor_id), "Reference does not cover every current test donor")
            frame = frame.set_index("donor_id").loc[ids].reset_index()
        require(frame.donor_id.tolist() == list(ids), "Test donor IDs differ across compared runs")
        require(np.array_equal(frame.class_index.to_numpy(dtype=int), labels), "Compared donor diagnoses differ")
        arrays.append(frame[[f"probability_{c}" for c in range(3)]].to_numpy(dtype=float))
    return np.stack(arrays), list(ids), np.asarray(labels, dtype=int)


def stratified_bootstrap_counts(labels, replicates, seed):
    y = np.asarray(labels, dtype=int)
    require(set(y) == {0, 1, 2} and replicates >= 199, "Need all classes and >=199 donor draws")
    rng = np.random.default_rng(seed)
    counts = np.zeros((replicates, len(y)), dtype=np.int64)
    for c in range(3):
        rows = np.flatnonzero(y == c)
        sampled = rng.choice(rows, size=(replicates, len(rows)), replace=True)
        rr = np.repeat(np.arange(replicates), len(rows))
        np.add.at(counts, (rr, sampled.ravel()), 1)
    return counts


def bootstrap_metrics(probabilities, labels, counts):
    """Weighted-rank AUROC equals bootstrap-with-replacement sklearn AUROC.

    Precomputing donor pair kernels avoids repeatedly invoking sklearn hundreds
    of thousands of times.  The point is the mean of seed-wise metrics, not the
    metric of an ensemble prediction.
    """
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=int)
    weights = np.asarray(counts, dtype=float)
    require(p.ndim == 3 and p.shape[1:] == (len(y), 3), "Need [seeds, donors, 3] predictions")
    require(weights.ndim == 2 and weights.shape[1] == len(y), "Invalid bootstrap donor counts")
    kernels = []
    for c in range(3):
        scores = p[:, :, c]
        difference = scores[:, :, None] - scores[:, None, :]
        rank = (difference > 0).astype(float) + .5 * (difference == 0)
        valid = (y[:, None] == c) & (y[None, :] != c)
        kernels.append(rank * valid[None])
    kernels = np.stack(kernels, axis=1)
    numerator = np.einsum("ri,scij,rj->rsc", weights, kernels, weights, optimize=True)
    support = np.stack([weights[:, y == c].sum(1) for c in range(3)], axis=1)
    denominator = support * (weights.sum(1)[:, None] - support)
    require((denominator > 0).all(), "Bootstrap draw lost a class")
    auc = (numerator / denominator[:, None, :]).mean(axis=(1, 2))
    predictions = p.argmax(2)
    indicators = np.zeros((len(p), len(y), 3, 3), dtype=float)
    for s in range(len(p)):
        indicators[s, np.arange(len(y)), y, predictions[s]] = 1
    cm = np.einsum("rn,snij->rsij", weights, indicators, optimize=True)
    true = cm.sum(3)
    guessed = cm.sum(2)
    diagonal = np.diagonal(cm, axis1=2, axis2=3)
    recalls = np.divide(diagonal, true, out=np.zeros_like(diagonal), where=true > 0)
    f1 = np.divide(2 * diagonal, true + guessed, out=np.zeros_like(diagonal), where=(true + guessed) > 0)
    return {"auroc_ovr_macro": auc, "balanced_accuracy": recalls.mean(axis=(1, 2)),
            "macro_f1": f1.mean(axis=(1, 2)), "control_recall": recalls[:, :, 0].mean(1)}


def paired_interval(candidate, baseline, labels, counts):
    candidate_draws = bootstrap_metrics(candidate, labels, counts)
    baseline_draws = bootstrap_metrics(baseline, labels, counts)
    point_weights = np.ones((1, len(labels)))
    candidate_point = bootstrap_metrics(candidate, labels, point_weights)
    baseline_point = bootstrap_metrics(baseline, labels, point_weights)
    rows = []
    for metric in METRICS:
        difference = candidate_draws[metric] - baseline_draws[metric]
        lo, hi = np.quantile(difference, [.025, .975])
        rows.append({"metric": metric, "difference": float(candidate_point[metric][0] - baseline_point[metric][0]),
            "ci_lower_95": float(lo), "ci_upper_95": float(hi), "replicates": len(counts),
            "unit": "paired donors, diagnosis-stratified; identical rows across arms and seeds",
            "estimand": "mean of seed-wise metrics; conditional on completed models and inherited cohort",
            "simultaneous_interval": False})
    return rows


def exact_mcnemar(labels, candidate, baseline):
    from scipy.stats import binomtest
    y = np.asarray(labels, dtype=int)
    correct_a = np.asarray(candidate).argmax(1) == y
    correct_b = np.asarray(baseline).argmax(1) == y
    b = int((correct_b & ~correct_a).sum())
    c = int((correct_a & ~correct_b).sum())
    p = float(binomtest(b, b + c, .5).pvalue) if b + c else 1.
    return {"baseline_only_correct": b, "candidate_only_correct": c,
            "p_exact_mcnemar": p, "hypothesis": "paired donor correctness; not AUROC equality"}


def bh_adjust(pvalues):
    values = np.asarray(pvalues, dtype=float)
    require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "Invalid p values")
    if not len(values):
        return values
    order = np.argsort(values, kind="stable")
    adjusted = values[order] * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1].clip(0, 1)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def cross_donor_purity(embeddings, metadata, k=30, threads=4):
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import normalize
    from threadpoolctl import threadpool_limits
    x = np.asarray(embeddings, dtype=np.float32)
    require(x.ndim == 2 and len(x) == len(metadata) and np.isfinite(x).all(), "Invalid geometry input")
    donors = metadata.donor_id.astype(str).to_numpy()
    types = metadata.broad_cell_type.astype(str).to_numpy()
    maximum = int(metadata.groupby("donor_id", observed=True).size().max())
    require(len(x) - maximum >= k, "Not enough other-donor cells for requested k")
    x = normalize(x)
    with threadpool_limits(limits=threads):
        index = NearestNeighbors(n_neighbors=min(len(x), k + maximum), metric="euclidean",
            algorithm="brute", n_jobs=threads).fit(x)
        neighbors = index.kneighbors(x, return_distance=False)
    purity = np.empty(len(x), dtype=float)
    for i, candidates in enumerate(neighbors):
        candidates = candidates[donors[candidates] != donors[i]][:k]
        require(len(candidates) == k, "Insufficient cross-donor neighbors")
        purity[i] = np.mean(types[candidates] == types[i])
    return pd.DataFrame({"cell_id": metadata.cell_id.astype(str).to_numpy(), "donor_id": donors,
                         "cell_type": types, "purity": purity})


def balanced_panel(metadata, maximum=12000, seed=20261202):
    if len(metadata) <= maximum:
        return np.arange(len(metadata), dtype=int)
    rng = np.random.default_rng(seed)
    keys = [key for key in ("model_split", "donor_id", "broad_cell_type") if key in metadata]
    groups = [rng.permutation(np.asarray(rows, dtype=int)).tolist()
              for _, rows in sorted(metadata.groupby(keys, observed=True).indices.items())]
    rows = []
    while len(rows) < maximum and groups:
        remaining = []
        for group in groups:
            if len(rows) == maximum:
                break
            rows.append(group.pop())
            if group:
                remaining.append(group)
        groups = remaining
    return np.sort(np.asarray(rows, dtype=int))


def _progress(callback, stage, **detail):
    if callback:
        callback(stage, **detail)


def _embedding_source(folder, current_metadata, historical_metadata=None):
    path = Path(folder) / "cell_embeddings.npy"
    require(path.is_file(), f"Primary-seed cell embeddings are missing: {path}")
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    source_metadata = current_metadata if historical_metadata is None else historical_metadata
    require(x.shape == (len(source_metadata), 128) and x.dtype == np.float32,
            f"Embedding rows/dimension mismatch: {path}")
    if historical_metadata is None:
        positions = np.arange(len(current_metadata))
    else:
        lookup = pd.Series(np.arange(len(source_metadata)), index=source_metadata.cell_id.astype(str))
        require(lookup.index.is_unique and set(current_metadata.cell_id.astype(str)) <= set(lookup.index),
                "Historical reference does not cover identical current cells")
        positions = lookup.loc[current_metadata.cell_id.astype(str)].to_numpy(dtype=int)
        old = source_metadata.iloc[positions]
        require(np.array_equal(old.donor_id.astype(str), current_metadata.donor_id.astype(str)),
                "Historical cell-to-donor mapping differs")
        require(np.array_equal(old.class_index.astype(int), current_metadata.class_index.astype(int)),
                "Historical donor labels differ for common cells")
    return x, positions, path


def geometry(root, settings, metadata, run_paths, historical_path, historical_metadata, report, progress):
    tables, figures = report / "tables", report / "figures"
    primary = int(settings["primary_seed"])
    test_rows = np.flatnonzero(metadata.model_split.astype(str).eq("test").to_numpy())
    test_meta = metadata.iloc[test_rows]
    panel = balanced_panel(metadata, int(settings.get("umap_max_cells", 12000)))
    metadata.iloc[panel].to_csv(tables / "shared_umap_panel.tsv.gz", sep="\t", index=False)
    sources = [(arm, run_paths[(arm, primary)], None) for arm in settings["arms"]]
    if historical_path:
        sources.append(("historical_v3", historical_path / f"seed_{primary}", historical_metadata))
    summary, coordinates = [], {}
    for arm, folder, old_meta in sources:
        _progress(progress, "v4_geometry", arm=arm)
        embeddings, positions, path = _embedding_source(folder, metadata, old_meta)
        source_hash = sha(path)
        binding = {"embeddings_sha256": source_hash, "selected_cell_ids": digest(test_meta.cell_id.tolist()),
            "umap_panel_cell_ids": digest(metadata.iloc[panel].cell_id.tolist()), "k": int(settings.get("knn_k", 30)),
            "reporting_code_sha256": sha(__file__), "scope": "all current test cells as query/reference; same donor excluded"}
        marker = tables / f"geometry_{arm}.json"
        purity_path, umap_path = tables / f"knn_purity_{arm}.tsv.gz", tables / f"umap_{arm}.tsv.gz"
        cached = read_json(marker) if marker.exists() else {}
        if cached.get("complete") and cached.get("binding") == binding and purity_path.exists() and umap_path.exists():
            row = cached["summary"]
            coordinates[arm] = pd.read_csv(umap_path, sep="\t")[["UMAP1", "UMAP2"]].to_numpy()
        else:
            purity = cross_donor_purity(np.asarray(embeddings[positions[test_rows]], dtype=np.float32), test_meta,
                k=int(settings.get("knn_k", 30)), threads=int(settings.get("torch_threads", 4)))
            purity["arm"] = arm
            purity.to_csv(purity_path, sep="\t", index=False)
            row = {"arm": arm, "test_cells": len(test_rows), "test_donors": test_meta.donor_id.nunique(),
                "k": int(settings.get("knn_k", 30)), "same_donor_excluded": True,
                "donor_mean_cell_type_purity": float(purity.groupby("donor_id").purity.mean().mean()),
                "query_reference_scope": "all current test cells; query and reference share cohort",
                "umap_cells": len(panel)}
            if settings.get("make_umap", True):
                import umap
                from threadpoolctl import threadpool_limits
                _progress(progress, "v4_umap", arm=arm, cells=len(panel))
                with threadpool_limits(limits=int(settings.get("torch_threads", 4))):
                    coordinates[arm] = umap.UMAP(n_neighbors=30, n_components=2, min_dist=.3,
                        metric="cosine", random_state=0, n_jobs=1, low_memory=True).fit_transform(
                            np.asarray(embeddings[positions[panel]], dtype=np.float32))
                require(np.isfinite(coordinates[arm]).all(), "Nonfinite UMAP coordinates")
                frame = metadata.iloc[panel].copy()
                frame["UMAP1"], frame["UMAP2"] = coordinates[arm].T
                frame.to_csv(umap_path, sep="\t", index=False)
            atomic_json(marker, {"complete": True, "binding": binding, "summary": row})
        summary.append(row)
        del embeddings
    pd.DataFrame(summary).to_csv(tables / "knn_purity_summary.tsv", sep="\t", index=False)
    return summary, coordinates, metadata.iloc[panel].reset_index(drop=True)


def _save_figure(fig, folder, name):
    import matplotlib.pyplot as plt
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(folder / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}.png"


def make_figures(report, settings, metrics, predictions, labels, intervals, knn, coordinates,
                 panel_metadata, run_paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    folder = report / "figures"
    names = list(settings["arms"]) + (["historical_v3"] if "historical_v3" in predictions else [])
    primary_i = list(map(int, settings["seeds"])).index(int(settings["primary_seed"]))
    result = {}
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")
    boxes = [(0.01, .64, "External gene text + disease names/views\nFixed GG/DG associations"),
        (.36, .64, "Frozen BioBERT -> learned projectors\nNo GNN; reconstruction + attribute/relation CL"),
        (.73, .64, "Frozen E1 gene / disease priors\nNew E1 fit for every arm and seed"),
        (.01, .1, "Full raw RNA -> logCP10K gene mean128\nShared frozen SysVI30 -> trainable projection128"),
        (.36, .1, "Train-only scaling; sum / sqrt(2)\nSame E2 -> donor/type/region mean"),
        (.73, .1, "All disease + Control prototypes\nCE + 0.1 donor SupCon -> three-class diagnosis")]
    for x, y, text in boxes:
        ax.text(x, y, text, transform=ax.transAxes, va="center", fontsize=10,
                bbox={"boxstyle": "round,pad=.7", "facecolor": "#eef5f7", "edgecolor": "#2f6878"})
    for x in (.29, .65):
        ax.annotate("", (x + .055, .64), (x - .01, .64), xycoords="axes fraction", arrowprops={"arrowstyle": "->"})
        ax.annotate("", (x + .055, .1), (x - .01, .1), xycoords="axes fraction", arrowprops={"arrowstyle": "->"})
    ax.annotate("", (.86, .25), (.86, .48), xycoords="axes fraction", arrowprops={"arrowstyle": "->"})
    ax.set_title("v4: text-view ablation on one fixed three-cohort integration", pad=20)
    result["pipeline"] = _save_figure(fig, folder, "pipeline")
    test = metrics.loc[metrics.split.eq("test") & metrics.scope.eq("current_test_donors")]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        means = [test.loc[test.arm.eq(a), metric].mean() for a in names]
        std = [test.loc[test.arm.eq(a), metric].std() for a in names]
        ax.bar(np.arange(len(names)), means, yerr=std, capsize=3, color=["#9099a8" if a == "historical_v3" else "#2b8190" for a in names])
        for i, arm in enumerate(names):
            values = test.loc[test.arm.eq(arm), metric].to_numpy()
            ax.scatter(i + np.linspace(-.13, .13, len(values)), values, s=13, color="black", zorder=3)
        ax.set(ylim=(0, 1), ylabel=metric, xticks=range(len(names)), xticklabels=[LABELS[a] for a in names])
        ax.tick_params(axis="x", rotation=65)
    result["metrics"] = _save_figure(fig, folder, "seed_metrics")
    auc = intervals.loc[intervals.metric.eq("auroc_ovr_macro")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, max(4, len(auc) * .55)))
    for i, row in auc.iterrows():
        ax.plot([row.ci_lower_95, row.ci_upper_95], [i, i], color="#2b8190", lw=2)
        ax.scatter(row.difference, i, color="#143a52", s=30)
    ax.axvline(0, color="gray", ls="--")
    ax.set(yticks=range(len(auc)), yticklabels=[f"{LABELS[a]} - {LABELS[b]}" for a,b in zip(auc.candidate,auc.baseline)],
           xlabel="Mean-seed donor macro AUROC difference; individual paired 95% interval")
    ax.invert_yaxis()
    result["intervals"] = _save_figure(fig, folder, "paired_auroc_intervals")
    columns = 3
    fig, axes = plt.subplots(int(np.ceil(len(names) / columns)), columns, figsize=(14, 4.1 * np.ceil(len(names) / columns)))
    for ax, arm in zip(np.asarray(axes).ravel(), names):
        cm = confusion_matrix(labels, predictions[arm][primary_i].argmax(1), labels=range(3))
        fractions = cm / cm.sum(1, keepdims=True)
        ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha="center",va="center")
        ax.set(title=LABELS[arm], xticks=range(3), yticks=range(3), xticklabels=CLASSES,
               yticklabels=CLASSES, xlabel="Predicted", ylabel="Donor diagnosis")
    for ax in np.asarray(axes).ravel()[len(names):]:ax.axis("off")
    fig.tight_layout()
    result["confusion"] = _save_figure(fig, folder, "confusion_matrices")
    fig, ax = plt.subplots(figsize=(12, 5))
    for j, disease in enumerate(("ASD", "Dup15q")):
        values=[];errors=[]
        for arm in names:
            v=[classification_metrics(labels,p)["disease_vs_control_auc"][disease] for p in predictions[arm]]
            values.append(np.mean(v));errors.append(np.std(v,ddof=1) if len(v)>1 else 0)
        ax.bar(np.arange(len(names))+(j-.5)*.35,values,width=.35,yerr=errors,capsize=3,label=disease)
    ax.axhline(.5,color="gray",ls="--")
    ax.set(ylim=(0,1),xticks=range(len(names)),xticklabels=[LABELS[a] for a in names],
           ylabel="Disease vs Control AUROC from renormalized three-class probabilities")
    ax.tick_params(axis="x",rotation=55);ax.legend()
    result["binary"] = _save_figure(fig,folder,"disease_vs_control_auc")
    if knn:
        fig,ax=plt.subplots(figsize=(12,4))
        ax.bar(range(len(knn)),[r["donor_mean_cell_type_purity"] for r in knn],color="#2b8190")
        ax.set(ylim=(0,1),xticks=range(len(knn)),xticklabels=[LABELS[r["arm"]] for r in knn],
               ylabel=f"Other-donor cell-type purity, k={settings.get('knn_k',30)}")
        ax.tick_params(axis="x",rotation=55)
        result["knn"]=_save_figure(fig,folder,"knn_cell_type_purity")
    for key in ("diagnosis","broad_cell_type","dataset"):
        if not coordinates or key not in panel_metadata:continue
        categories=sorted(panel_metadata[key].astype(str).unique())
        fig,axes=plt.subplots(int(np.ceil(len(coordinates)/3)),3,figsize=(15,4.2*np.ceil(len(coordinates)/3)))
        order=np.random.default_rng(0).permutation(len(panel_metadata))
        for ax,(arm,xy) in zip(np.asarray(axes).ravel(),coordinates.items()):
            for i,category in enumerate(categories):
                pick=order[panel_metadata[key].astype(str).to_numpy()[order]==category]
                ax.scatter(xy[pick,0],xy[pick,1],s=2,alpha=.55,linewidths=0,
                           color=plt.get_cmap("tab10")(i%10),label=category,rasterized=True)
            ax.set(title=LABELS[arm],xticks=[],yticks=[])
        for ax in np.asarray(axes).ravel()[len(coordinates):]:ax.axis("off")
        handles,labels_legend=np.asarray(axes).ravel()[0].get_legend_handles_labels()
        fig.legend(handles,labels_legend,loc="lower center",ncol=min(5,len(categories)),markerscale=4)
        fig.tight_layout(rect=(0,.05,1,1))
        result[f"umap_{key}"]=_save_figure(fig,folder,f"umap_{key}")
    fig,axes=plt.subplots(1,2,figsize=(14,4.5));any_history=False
    for arm in settings["arms"]:
        folder_run=run_paths[(arm,int(settings["primary_seed"]))]
        path=folder_run/"training.tsv"
        if path.exists():
            history=pd.read_csv(path,sep="\t");smooth=history.loss.rolling(100,min_periods=1).mean()
            axes[0].plot(history["update"],smooth,label=LABELS[arm]);any_history=True
        path=folder_run/"validation_history.json"
        if path.exists():
            history=pd.DataFrame(read_json(path))
            axes[1].plot(history["update"],history.macro_donor_class_ce,marker=".",label=LABELS[arm])
    axes[0].set(xlabel="E2 update",ylabel="Training CE + 0.1 SupCon (100-update mean)")
    axes[1].set(xlabel="E2 update",ylabel="Full validation macro donor/class CE")
    if axes[1].lines:
        axes[1].legend(fontsize=7)
    if any_history:result["training"]=_save_figure(fig,folder,"training_validation_curves")
    else:plt.close(fig)
    return result


def _markdown_table(frame, columns, formatters=None):
    formatters=formatters or {}
    lines=["| "+" | ".join(columns)+" |","|"+"---|"*len(columns)]
    for _,row in frame.iterrows():
        values=[]
        for key in columns:
            value=row[key]
            if key in formatters:value=formatters[key](value)
            elif isinstance(value,(float,np.floating)):value=f"{value:.4f}"
            values.append(str(value).replace("|","/"))
        lines.append("| "+" | ".join(values)+" |")
    return "\n".join(lines)


def render_report(report,settings,metadata,metrics,summary,intervals,tests,knn,figures,reference,manifest):
    tests_current=metrics.loc[metrics.split.eq("test") & metrics.scope.eq("current_test_donors")]
    def mean_metric(arm,metric):return float(tests_current.loc[tests_current.arm.eq(arm),metric].mean())
    delta=mean_metric("all","auroc_ovr_macro")-mean_metric("name_only","auroc_ovr_macro")
    main_interval=intervals.loc[intervals.candidate.eq("all") & intervals.baseline.eq("name_only")
        & intervals.metric.eq("auroc_ovr_macro")].iloc[0]
    lo,hi=float(main_interval.ci_lower_95),float(main_interval.ci_upper_95)
    if lo>0:
        interval_interpretation="주 비교의 개별 구간은 0보다 높지만, 이미 확인한 cohort에 조건부인 탐색적 결과다."
    elif hi<0:
        interval_interpretation="주 비교의 개별 구간은 0보다 낮아, 이번 cohort에서는 ALL의 AUROC가 낮은 방향이다."
    else:
        interval_interpretation="주 비교의 개별 구간이 0을 포함하므로, 이번 cohort에서 ALL과 NAME의 AUROC 우위를 확정하기 어렵다."
    knowledge = manifest.get("knowledge_prior")
    knowledge_description = ""
    if knowledge:
        by_disease = knowledge["dg_edges_by_disease"]
        knowledge_description = (
            f"실제 E1 자산은 **유전자 {knowledge['genes']:,}개·질환 {knowledge['diseases']}개**, "
            f"저장된 gene–gene 관계 **{knowledge['gg_edges']:,}건**, disease–gene 관계 **{knowledge['dg_edges']:,}건**이다. "
            f"질환–유전자 관계는 ASD {by_disease.get('ASD',0):,}건, Dup15q {by_disease.get('Dup15q',0):,}건으로 근거량이 크게 다르다. "
            "이 관계들은 GNN 이웃 메시지 전달이 아니라 관계 대조학습의 쌍으로 사용한다. "
            "지식 관계가 적은 질환의 성능 한계를 설명 정보의 부족이나 질환 생물학만으로 단정하지 않는다.")
    donor_table=metadata[["donor_id","model_split","class_index"]].drop_duplicates()
    counts=pd.crosstab(donor_table.model_split,donor_table.class_index).reindex(index=["train","val","test"],columns=range(3),fill_value=0)
    counts.columns=CLASSES;counts=counts.reset_index().rename(columns={"model_split":"split"})
    summary_display=summary.copy();summary_display["조건"]=summary_display.arm.map(KOREAN)
    if knn:
        purity={r["arm"]:r["donor_mean_cell_type_purity"] for r in knn}
        summary_display["kNN 순도"]=summary_display.arm.map(purity)
    for metric in METRICS:
        summary_display[metric]=[f"{m:.4f} ± {s:.4f}" for m,s in zip(summary_display[metric+"_mean"],summary_display[metric+"_std"])]
    lines=["# v4 · 질환 설명 네 종류의 대조실험과 v3 비교", "",f"완료: {now()} · 학습 서버 · GPU0", "",
        f"**네 설명을 모두 사용한 조건의 이름만 조건 대비 세 seed 평균 Macro AUROC 차이는 {delta:+.4f}, 대응 donor 95% 구간은 [{lo:+.4f}, {hi:+.4f}]다.** {interval_interpretation} Control recall을 함께 해석한다. 이 보고서는 테스트 값을 이용해 설명을 선택하거나 모델을 다시 학습하지 않는다.","",
        "## 분석 질문과 모델", "",
        "v3의 GNN 없는 지식 사전학습 구조를 바탕으로, 질환 정의·분자 기전·세포 변화·임상 표현형을 추가했을 때 질환 분류와 세포 유형 표현이 어떻게 달라지는지 비교했다. 모든 새 조건에서 같은 유전자 정보와 외부 GG/DG 관계를 유지한다. 그래프는 학습쌍과 관계 대조학습에 쓰이며 이웃 메시지 전달은 없다.","",
        knowledge_description,"",
        "기존 v3는 질환명과 짧은 정의·증상 설명을 이어 붙인 벡터를 사용했다. `legacy_v3`는 그 문장을 이번 분석 범위에서 새로 학습한 기준조건이며, 과거 완료된 v3-prior/SysVI 결과는 별도 참고조건으로 연결한다. 같은 93/96명 코호트인지와 E1 범위가 같은지는 아래에서 구분한다.","",
        "네 설명은 서로 다른 모달리티가 아니라 **동일한 text encoder가 처리하는 서로 다른 text view**다. BioBERT는 고정하고, v4의 projector·관계 결합 및 E2를 학습한다. 이름만과 새 설명 조건은 질환명에서 최종 질환 벡터를 추출해, 추론 시 넣는 문장 길이의 차이와 학습 중 정보 차이를 구분한다.","",
        f"![그림 1. 분석 파이프라인]({figures['pipeline']})","",
        "그림 1. E1에는 외부 지식만 들어가며 환자 RNA·개별 진단 정답을 넣지 않는다. E1을 고정한 뒤 RNA의 logCP10K 유전자 가중 평균과 동일한 SysVI 표현을 결합한다. 질환 정답은 E2 loss의 채점에만 사용하고, forward는 모든 질환·Control 대표 벡터를 비교한다.","",
        "## 데이터·독립 분석 단위", "",
        f"Velmeshev2019·Wamsley2024·Perez2025의 3개 **사후 뇌** 자료를 합친 통합본에서 **{len(metadata):,}세포·{metadata.donor_id.nunique()} donor**를 분석했다. 원래 RNA의 30,031개 유전자와 원래 세포 유형·영역 주석을 유지한다. 여기의 Perez2025는 이전 LLM 파일럿의 피질 오가노이드 자료와 다르다.","",
        _markdown_table(counts,["split",*CLASSES]),"",
        "세포가 많아도 질환 비교의 반복 단위는 donor다. 한 donor의 모든 영역·세포 유형을 같은 분할에 둔다. 표준화는 train donor만 사용한다. 같은 donor/type/region의 모든 적격 validation 세포에서 macro donor/class CE가 가장 낮은 checkpoint를 고른 뒤 test를 평가했다.","",
        f"현재 donor 정책: `{settings.get('diagnosis_policy','see protocol identity')}`. 제외 donor: `{', '.join(settings.get('excluded_donors',[])) or 'protocol identity에 기록'}`. 원래 세포 진단과 donor 최종 진단의 대응은 별도 audit에 보존한다.","",
        "**SysVI는 원래 96명 전체로 학습된 고정 통합 표현**이다. 분석에서 donor를 제외했더라도 기존 SysVI에는 그 donor의 영향이 남는다. 이 실험은 고정 통합 표현에서의 모델 비교이며 통합 학습부터 완전히 분리한 새 donor 검증이 아니다.","",
        "## 비교 조건과 공통 예산", "",
        "| 조건 | 사용 정보 | 비교 목적 |","|---|---|---|",
        "| legacy_v3 | 질환명 + 기존의 짧은 정의·증상 설명 | v3 문장 기반 기준조건 |",
        "| name_only | 질환명 및 이름 view | 추가 설명 없는 현대 기준조건 |",
        "| definition | 질환 정의 | 정의의 단독 효과 |",
        "| molecular | 분자 기전 | 분자 기전의 단독 효과 |",
        "| cellular | 세포 수준 변화 | 세포 변화의 단독 효과 |",
        "| phenotype | 임상 표현형 | 임상 표현형의 단독 효과 |",
        "| all | 네 설명을 균형 추출 | 결합한 효과 |",
        "| all_shuffled | 같은 문장·view, 질환 대응 교환 | 올바른 대응의 필요성 |","",
        f"새 조건은 각 {len(settings['seeds'])}개 seed에서 E1과 E2를 각각 새로 학습했다. 총 {len(settings['arms'])*len(settings['seeds'])}회 파이프라인이다. E1 {settings.get('first_encoder_updates',1000):,} update, E2 {settings.get('E2_updates',settings.get('max_updates',settings.get('disease_encoder_updates',2580))):,} update를 고정하고 같은 seed에서는 같은 환자 bag 추출 순서를 사용한다. 세 seed는 같은 donor를 재사용하므로 세 독립 cohort를 뜻하지 않는다.","",
        f"이 보고서는 완료된 {manifest['runs_completed']}회 학습의 저장 예측을 다시 읽고 지표를 검산해 작성했다. 평가·보고서 스크립트 자체는 추가 학습을 시작하지 않는다. 보고서 해시는 그림·표·본문만 고정하며 실행 중 갱신되는 상태·로그 파일은 포함하지 않는다.","",
        "`legacy_v3`와 새 조건의 차이에는 이름–설명 학습 형식의 변경도 포함된다. 네 종류 설명 자체의 주 비교는 같은 형식을 쓰는 `name_only` 대비 각 추가 설명 조건이다. 공유 projector를 학습하므로 질환 설명의 변경이 유전자 표현에도 영향을 줄 수 있으며, 결과는 공동 지식 모델에 정보를 추가한 효과로 해석한다.","",
        "## 질환 분류 결과", "",
        "다음 값은 현재 test donor에서의 **seed 평균 ± seed 표준편차**다. Macro AUROC는 Control·ASD·Dup15q 각각의 one-vs-rest AUROC를 같은 비중으로 평균한다. 질환 두 개만의 AUROC 평균과 다르다. BA는 진단별 recall 평균, Macro F1은 진단별 F1 평균이다.","",
        _markdown_table(summary_display,["조건",*METRICS]+(["kNN 순도"] if knn else [])),"",
        f"![그림 2. 조건별 질환 분류 지표]({figures['metrics']})","",
        "그림 2. 막대는 seed 평균, 오차막대는 seed 표준편차, 점은 각 seed다. Control recall과 BA를 함께 확인해 특정 클래스만 예측하는 경우를 구분한다. AUROC 순위가 높은 것이 최종 진단 정답률도 가장 높다는 뜻은 아니다.","",
        f"![그림 3. 조건 간 대응 AUROC 차이]({figures['intervals']})","",
        "그림 3. 차이는 그림에 적힌 candidate − baseline이다. 같은 test donor를 진단별 수를 유지하며 재추출하고, 각 추출에서 모든 조건·seed에 같은 donor를 사용했다. 점은 seed별 AUROC 차이의 평균, 선은 개별 95% bootstrap 구간이다. 0을 포함하면 해당 비교의 우위를 확정하지 않는다. 새 학습·새 cohort의 불확실성이나 동시 구간 보정을 포함하지 않는다.","",
        _markdown_table(intervals.loc[intervals.metric.eq('auroc_ovr_macro')],["candidate","baseline","family","difference","ci_lower_95","ci_upper_95"]),"",
        f"![그림 4. Primary seed의 혼동행렬]({figures['confusion']})","",
        "그림 4. 색은 실제 진단별 비율, 숫자는 donor 수다. 모든 새 조건은 같은 test donor를 사용한다. 과거 v3 참고조건이 포함되면 현재 test donor와 겹치는 subset에서 다시 계산한 예측을 표시한다.","",
        f"![그림 5. 질환별 Control 대비 AUROC]({figures['binary']})","",
        "그림 5. 기존 3분류 확률에서 해당 질환과 Control만 선택한 뒤 P(질환)/(P(질환)+P(Control))로 계산한다. 새로운 이진 분류기를 학습한 결과가 아니다. 특히 Dup15q test donor가 적어 점추정의 불확실성이 크다.","",
        "## 정식 검정과 다중검정", "",
        "사전 주 검정군은 네 단독 설명과 ALL을 NAME과 비교하는 다섯 대조다. Primary seed의 동일 donor 정답/오답을 exact McNemar로 검정하고 이 다섯 p값에 BH-FDR을 적용한다. ALL–기존 문장과 ALL–대응 교환은 별도 보조 검정군이다. **McNemar p/q는 AUROC 차이의 검정값이 아니다.** AUROC bootstrap 구간을 p값으로 바꾸거나 서로 다른 가설을 한 검정군처럼 보고하지 않는다.","",
        _markdown_table(tests,["candidate","baseline","family","baseline_only_correct","candidate_only_correct","p_exact_mcnemar","q_BH"],
            {"p_exact_mcnemar":lambda v:f"{v:.5g}","q_BH":lambda v:f"{v:.5g}"}),"",
        "## 세포 유형과 embedding", ""]
    if knn:
        lines += [f"![그림 6. 다른 donor 이웃의 세포 유형 순도]({figures['knn']})","",
            "그림 6. Primary seed의 현재 test 세포 전체를 query와 reference로 사용하고 동일 donor 이웃을 제외한다. Cosine 거리의 가까운 k개 중 같은 세포 유형 비율을 계산한 뒤 donor별 평균을 동일 비중으로 요약한다. 질환 분류의 성공을 직접 뜻하는 지표는 아니다. 과거 v3도 같은 현재 세포 ID에서 다시 계산해 패널을 맞췄다.","",
            _markdown_table(pd.DataFrame(knn),["arm","test_cells","test_donors","k","donor_mean_cell_type_purity"]),""]
    for key,title in (("diagnosis","진단"),("broad_cell_type","세포 유형"),("dataset","자료 출처")):
        if f"umap_{key}" in figures:
            lines += [f"![UMAP. {title}]({figures['umap_'+key]})","",
                f"UMAP ({title}). 모든 조건에 동일한 세포 ID 패널을 쓰고 조건별로 독립 적합했다. 패널은 split·donor·유형을 균형 추출한 최대 {settings.get('umap_max_cells',12000):,}세포이며 전체 69,740/73,340세포의 모든 쌍을 나타내지 않는다. 축 방향·좌표·조건 간 거리값은 직접 비교하지 않는다. 모든 분할이 포함된 기술적 시각화다.",""]
    if "training" in figures:
        lines += [f"![학습·검증 곡선]({figures['training']})","",
            "학습·검증 곡선. 왼쪽은 E2 학습 loss의 이동 평균, 오른쪽은 전체 validation 평가의 macro donor/class CE다. Test 수치를 checkpoint 선택에 사용하지 않았다.",""]
    lines += ["## v3와의 비교를 해석하는 범위", "",
        "1. **이번 legacy_v3 재학습:** 같은 현재 donor·분할·세포·gene 범위·SysVI와 학습 예산을 사용하는 새 기준조건이다. 다만 기존 v3의 짧은 설명과 새 다중 view 학습의 차이도 포함하므로 설명 내용 하나의 효과로 한정하지 않는다.",
        "2. **과거 완료된 v3-prior/SysVI:** 동일 3자료 통합본의 GNN-off 결과를 읽기 전용으로 연결했다. 20,610,023세포 전체 v3 결과를 이번 수치의 직접 대조로 넣지 않았다. 과거 E1은 더 큰 외부 gene/disease 범위에서 학습했고 E2는 96 donor를 사용했다. 현재 제외 정책과 다르면 공통 test donor에 한해서만 예측 차이를 계산하며, 같은 E2 train cohort를 쓴 통제실험으로 해석하지 않는다.",""]
    if reference:
        native=pd.DataFrame(reference["native_seed_metrics"])
        lines += [f"과거 참고 결과의 원래 test donor 수: **{reference['native_test_donors']}명**, 이번 비교에 공통으로 포함된 test donor: **{reference['common_test_donors']}명**. 원래 test 평가와 공통 subset 평가는 별도 원표로 저장했다.","",
            _markdown_table(native,["seed","donors",*METRICS]),""]
    source_baseline=[]
    for record in manifest.get("source_only_baseline",[]):
        if record.get("split")=="test":source_baseline.append(record)
    if source_baseline:
        source_table=pd.DataFrame(source_baseline).drop_duplicates(subset=["auroc_ovr_macro","balanced_accuracy","macro_f1"]).copy()
        if len(source_table)==1:
            source_table["arm"]="shared_source_only"
            source_table["seed"]="all runs identical"
        lines += ["## 출처 정보만 사용하는 참고 분류", "",
            "기존 최적화 코드가 계산하는 donor별 자료 출처 비율 분류기를 함께 기록한다. 자료 출처만으로도 진단을 어느 정도 구분할 수 있다면, 새 모델의 질환 분류를 순수한 질환 생물학으로 해석하기 어렵다. 이 분류기는 지식 설명을 사용하지 않는다.","",
            _markdown_table(source_table,["arm","seed","auroc_ovr_macro","balanced_accuracy","macro_f1"]),""]
    assets=Path(settings.get("_root","."))/"assets/disease_text_views_20261202"
    if (assets/"views.tsv").is_file():
        views=pd.read_csv(assets/"views.tsv",sep="\t",keep_default_na=False)
        if {"class_label","view","text"}<=set(views):
            view_counts=views.groupby(["class_label","view"],sort=True).size().unstack(fill_value=0).reset_index()
            lines += ["## 실제 질환 설명 입력", "",
                "같은 질환의 정의·기전·세포 변화·임상 표현형을 독립 text view로 보존했다. 모든 추가 설명은 외부 자료의 근거를 따라 작성하며 현재 환자 발현·DEG·test 성능으로 문장을 생성하지 않는다. 근거의 확립 수준과 Dup15q parent-of-origin·하위유형 범위를 입력 자산에 기록한다.","",
                _markdown_table(view_counts,list(view_counts.columns)),"",
                "[실제 view 문장·근거](../../assets/disease_text_views_20261202/views.tsv) · [원 자료·해시·정리 정책](../../assets/disease_text_views_20261202/manifest.json) · [기존 v3 문장](../../assets/disease_text_views_20261202/legacy_v3.tsv)",""]
    lines += ["## 결론과 한계", "",
        f"ALL의 NAME 대비 평균 Macro AUROC 차이는 **{delta:+.4f}**, 개별 95% 구간은 **[{lo:+.4f}, {hi:+.4f}]**다. {interval_interpretation} 네 정보의 효용은 단독 조건·결합 조건·질환 대응 교환·기존 설명 재학습을 함께 비교해 판단한다. 가장 높은 test 점수를 얻은 조건을 다시 선택해 검증된 모델로 선언하지 않는다.","",
        "질환은 ASD와 Dup15q 두 종류이며 설명 문장이 늘어도 질환 종류나 독립 donor 수가 늘지 않는다. 서로 겹치는 발달·시냅스 관련 특징을 강한 음성으로 구분하는 목표의 한계가 있다. 외부 설명의 근거·하위유형 범위·문장 선택에 따른 불확실성은 이번 seed 표준편차에 포함되지 않는다.","",
        "SysVI의 transductive 학습, 재사용한 test cohort, 적은 Dup15q donor, 연구 출처·뇌 영역과 진단의 연관, 서로 다른 biobank donor의 실제 동일인 여부가 남아 있다. 실험은 고정 통합 표현에서 설명 정보의 기여를 평가하며 독립 외부 일반화·인과적 질환 기전·실제 교란 효과를 입증하지 않는다.","",
        "## 재현 위치", "",
        f"- 모델·설정: `{Path(settings.get('_root','')).resolve()}`",
        f"- 현재 입력 metadata: `{settings['_metadata_path']}`",
        "- 조건별 지표·seed 원표: [metrics.tsv](tables/metrics.tsv) · [seed_summary.tsv](tables/seed_summary.tsv)",
        "- 대응 비교: [paired_intervals.tsv](tables/paired_intervals.tsv) · [formal_tests.tsv](tables/formal_tests.tsv)",
        "- 질환별 Control 비교: [disease_vs_control.tsv](tables/disease_vs_control.tsv)",
        "- 보고서 입력·출력 해시: [report_manifest.json](report_manifest.json)",
        "- 최종 검증: [final_verification.json](final_verification.json)", ""]
    path=report/"report.md";temporary=path.with_suffix(".md.partial");temporary.write_text("\n".join(lines));temporary.replace(path)


def evaluate(root,settings,run_manifest_path=None,progress=None):
    root=Path(root).resolve();settings=dict(settings);settings["_root"]=str(root)
    output=resolve(root,settings["output"]);report=resolve(root,settings["report"])
    require(report.resolve().is_relative_to(root) and root.name=="v4", "Evaluation writes must stay inside v4")
    for directory in (report,report/"figures",report/"tables"):directory.mkdir(parents=True,exist_ok=True)
    atomic_json(report/"final_verification.json",{"complete":False,"stage":"recalculating_completed_predictions","started_KST":now()})
    metadata_path=resolve(root,settings.get("metadata_path",str(output/"metadata.tsv")))
    settings["_metadata_path"]=str(metadata_path)
    metadata=pd.read_csv(metadata_path,sep="\t",keep_default_na=False,dtype={"cell_id":str,"donor_id":str})
    require({"cell_id","donor_id","class_index","model_split","broad_cell_type"}<=set(metadata),"Incomplete analysis metadata")
    require(metadata.cell_id.is_unique and metadata.groupby("donor_id").class_index.nunique().max()==1,"Ambiguous current cells/donor labels")
    require(metadata.groupby("donor_id").model_split.nunique().max()==1,"Donor split leakage")
    run_manifest_path=Path(run_manifest_path) if run_manifest_path else output/"training_runs.json"
    manifest=read_json(run_manifest_path);runs=manifest["runs"] if isinstance(manifest,dict) else manifest
    expected={(arm,int(seed)) for arm in settings["arms"] for seed in settings["seeds"]}
    run_paths={}
    for record in runs:
        key=(record.get("arm",record.get("variant")),int(record["seed"]))
        require(key not in run_paths,"Duplicate completed training run")
        run_paths[key]=resolve(root,record["path"])
    require(set(run_paths)==expected,"Training manifest does not contain exactly all configured arm/seed runs")
    input_files={str(metadata_path):sha(metadata_path),str(run_manifest_path):sha(run_manifest_path),str(Path(__file__)):sha(__file__)}
    rows=[];predictions={};reference_ids=None;reference_labels=None;source_only=[]
    for arm in settings["arms"]:
        frames=[]
        for seed in settings["seeds"]:
            folder=run_paths[(arm,int(seed))]
            marker=read_json(folder/"evaluation.json")
            require(marker.get("complete") is True,"Incomplete E2 result")
            require(marker.get("test_used_for_selection") is False,"Test-selection contract violated")
            for split in ("val","test"):
                path=folder/f"{split}_donor_predictions.tsv";frame=donor_frame(path)
                desired=metadata.loc[metadata.model_split.astype(str).eq(split),["donor_id","class_index"]].drop_duplicates().sort_values("donor_id")
                require(frame.donor_id.tolist()==desired.donor_id.tolist() and np.array_equal(frame.class_index,desired.class_index),"Prediction population differs from current metadata")
                metric=classification_metrics(frame.class_index,frame[[f"probability_{c}" for c in range(3)]])
                rows.append({"arm":arm,"seed":int(seed),"split":split,"scope":"current_test_donors" if split=="test" else "current_validation_donors",**{k:metric[k] for k in ("donors",*METRICS)}})
                input_files[str(path)]=sha(path)
                if split=="test":frames.append(frame)
                baseline=marker.get("source_only_baseline",{})
                if baseline.get("available") and split in baseline.get("splits",{}):
                    b=baseline["splits"][split]
                    source_only.append({"arm":arm,"seed":int(seed),"split":split,**{k:b[k] for k in ("auroc_ovr_macro","balanced_accuracy","macro_f1")}})
        array,reference_ids,reference_labels=align_predictions(frames,reference_ids=reference_ids,reference_labels=reference_labels)
        predictions[arm]=array
    historical_path=Path(settings["source_reference"]) if settings.get("source_reference") else None
    if historical_path is None:
        default=root.parent/"v1/results/sysvi_prior_gnn_ablation_20261201/gnn_off"
        historical_path=default if default.is_dir() else None
    historical_metadata=None;reference=None
    if historical_path:
        historical_frames=[];native=[]
        for seed in settings["seeds"]:
            path=historical_path/f"seed_{seed}/test_donor_predictions.tsv";frame=donor_frame(path)
            historical_frames.append(frame);m=classification_metrics(frame.class_index,frame[[f"probability_{c}" for c in range(3)]])
            native.append({"seed":int(seed),**{k:m[k] for k in ("donors",*METRICS)}});input_files[str(path)]=sha(path)
        array,_,_=align_predictions(historical_frames,reference_ids=reference_ids,reference_labels=reference_labels,allow_subset=True)
        predictions["historical_v3"]=array
        for seed,p in zip(settings["seeds"],array):
            m=classification_metrics(reference_labels,p)
            rows.append({"arm":"historical_v3","seed":int(seed),"split":"test","scope":"current_test_donors",**{k:m[k] for k in ("donors",*METRICS)}})
        reference={"path":str(historical_path),"native_seed_metrics":native,"native_test_donors":native[0]["donors"],
            "common_test_donors":len(reference_labels),"same_E2_training_cohort":False,"same_E1_universe":False,
            "interpretation":"context only; original E1 larger gene/disease universe, E2 originally96donors"}
        historical_metadata_path=Path(settings.get("source_reference_metadata",historical_path.parent/"metadata.tsv"))
        historical_metadata=pd.read_csv(historical_metadata_path,sep="\t",keep_default_na=False,dtype={"cell_id":str,"donor_id":str})
        input_files[str(historical_metadata_path)]=sha(historical_metadata_path)
        pd.DataFrame(native).to_csv(report/"tables/historical_v3_native_metrics.tsv",sep="\t",index=False)
    metrics=pd.DataFrame(rows)
    summary=[]
    for arm,frame in metrics.loc[metrics.split.eq('test')].groupby('arm',sort=False):
        row={"arm":arm}
        for metric in METRICS:row[metric+"_mean"]=float(frame[metric].mean());row[metric+"_std"]=float(frame[metric].std())
        summary.append(row)
    summary=pd.DataFrame(summary)
    contrasts=[(arm,"name_only","five_description_vs_name") for arm in ("definition","molecular","cellular","phenotype","all")]
    contrasts += [("all","legacy_v3","two_secondary_comparisons"),("all","all_shuffled","two_secondary_comparisons")]
    if "historical_v3" in predictions:contrasts.append(("all","historical_v3","historical_context_only"))
    counts=stratified_bootstrap_counts(reference_labels,int(settings.get('bootstrap_replicates',1999)),20261202)
    intervals=[];formal=[];primary_index=list(map(int,settings['seeds'])).index(int(settings['primary_seed']))
    for candidate,baseline,family in contrasts:
        _progress(progress,'v4_paired_donor_bootstrap',candidate=candidate,baseline=baseline)
        for row in paired_interval(predictions[candidate],predictions[baseline],reference_labels,counts):
            intervals.append({"candidate":candidate,"baseline":baseline,"family":family,**row})
        if family!='historical_context_only':formal.append({"candidate":candidate,"baseline":baseline,"family":family,
            **exact_mcnemar(reference_labels,predictions[candidate][primary_index],predictions[baseline][primary_index])})
    formal=pd.DataFrame(formal);formal['q_BH']=np.nan
    for family,index in formal.groupby('family').groups.items():formal.loc[index,'q_BH']=bh_adjust(formal.loc[index,'p_exact_mcnemar'])
    intervals=pd.DataFrame(intervals)
    binary=[]
    for arm,array in predictions.items():
        for seed,p in zip(settings['seeds'],array):
            m=classification_metrics(reference_labels,p)
            for disease,auc in m['disease_vs_control_auc'].items():binary.append({'arm':arm,'seed':int(seed),'disease':disease,'auroc':auc,
                'control_donors':int((reference_labels==0).sum()),'disease_donors':int((reference_labels==CLASSES.index(disease)).sum())})
    for name,table in [('metrics',metrics),('seed_summary',summary),('paired_intervals',intervals),('formal_tests',formal),('disease_vs_control',pd.DataFrame(binary))]:
        table.to_csv(report/'tables'/f'{name}.tsv',sep='\t',index=False)
    for code in (root.parent/'v3/src/no_gnn_prior/model.py',root.parent/'v1/src/sysvi_prior/model.py',root.parent/'v0/scripts/train_model.py'):
        if code.exists():input_files[str(code)]=sha(code)
    knn,coordinates,panel_metadata=([],{},metadata.iloc[:0])
    if settings.get('make_geometry',True):
        knn,coordinates,panel_metadata=geometry(root,settings,metadata,run_paths,historical_path,historical_metadata,report,progress)
    figures=make_figures(report,settings,metrics,predictions,reference_labels,intervals,knn,coordinates,panel_metadata,run_paths)
    report_manifest={'schema_version':1,'complete':True,'completed_KST':now(),'input_sha256':input_files,
        'runs_completed':len(run_paths),'seeds':list(settings['seeds']),'arms':list(settings['arms']),
        'test_donors':len(reference_labels),'test_donor_ids':reference_ids,'historical_reference':reference,
        'source_only_baseline':source_only,'figures':figures,'evaluator_launched_training':False,
        'completed_training_runs_verified':len(run_paths),
        'output_hash_scope':'report.md and files within figures/ and tables/; excludes mutable operational files',
        'bootstrap_estimand':'mean of seed-wise metric differences, paired diagnosis-stratified donor counts',
        'formal_test_hypothesis':'primary-seed paired correctness, not AUROC equality'}
    encoded_manifest=resolve(root,settings.get('encoded_assets','assets/encoded_text_20261202'))/'encoded_manifest.json'
    if encoded_manifest.exists():
        encoded=read_json(encoded_manifest)
        require(encoded.get('complete') is True,'Incomplete encoded knowledge assets')
        report_manifest['knowledge_prior']={key:encoded[key] for key in
            ('genes','diseases','views','gg_edges','dg_edges','dg_edges_by_disease')}
        input_files[str(encoded_manifest)]=sha(encoded_manifest)
    render_report(report,settings,metadata,metrics,summary,intervals,formal,knn,figures,reference,report_manifest)
    broken=[]
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',(report/'report.md').read_text()):
        if target.startswith(('http:','https:','#')):continue
        if not (report/target.split('#')[0]).exists() and target!='report_manifest.json' and target!='final_verification.json':broken.append(target)
    require(not broken,f'Broken report links: {broken}')
    report_manifest['output_sha256']=report_artifact_hashes(report)
    atomic_json(report/'report_manifest.json',report_manifest)
    final={'complete':True,'completed_KST':now(),'runs_completed':len(run_paths),'expected_runs':len(expected),
        'recomputed_metrics':True,'identical_test_donor_ids_and_labels':True,'test_used_for_selection':False,
        'report_links_broken':broken,'report':str(report/'report.md'),'figures':len(figures),
        'historical_v3_context_only':bool(historical_path),'source_data_modified':False,
        'evaluator_launched_training':False,'completed_training_runs_verified':len(run_paths),
        'training_launched':False,'training_launched_scope':'this evaluator only; completed upstream runs verified separately'}
    atomic_json(report/'final_verification.json',final)
    _progress(progress,'v4_report_complete',**final)
    return final
