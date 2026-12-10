"""Donor-level, within-cell-type evaluation of a fixed representation.

These are observational, exploratory analyses. Cross-validation here fits only
the downstream predictors; it does not refit a transductive representation.
"""
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import shutil
import time

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .validation import make_donor_folds, validate_obs


@dataclass
class EvaluationConfig:
    donor_key: str = "donor_id"
    condition_key: str = "condition"
    cell_type_key: str = "cell_type"
    control_label: str = "control"
    disease_label: str = "ASD"
    region_key: str = "brain_region"
    region: str | None = None
    covariates: tuple = ("age", "sex", "brain_region", "batch_capture", "batch_sequencing", "pmi_hours", "rin")
    numeric_covariates: tuple = ("age", "pmi_hours", "rin")
    folds: int = 3
    min_cells: int = 20
    min_donors: int = 5
    bootstrap: int = 1000
    permutations: int = 1000
    seed: int = 20261105
    max_plot_cells: int = 20000
    point_size: float = 2.0
    umap: bool = True


def write_json(path, value):
    # Never emit NaN/Infinity as if they were valid JSON numbers.
    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, np.ndarray)):
            return [clean(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (float, np.floating)):
            return float(obj) if np.isfinite(obj) else None
        return obj
    Path(path).write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def stable_seed(seed, name):
    return (seed + int(hashlib.sha256(str(name).encode()).hexdigest()[:8], 16)) % (2**32)


def donor_centroids(z, obs, config):
    """Each returned row is one donor x cell type, irrespective of cell count."""
    records, means, groups = [], [], []
    for (cell_type, donor), positions in obs.groupby(
        [config.cell_type_key, config.donor_key], observed=True, sort=True
    ).indices.items():
        cells = obs.iloc[positions]
        records.append({"cell_type": str(cell_type), "donor_id": str(donor),
                        "condition": str(cells[config.condition_key].iloc[0]), "n_cells": len(positions)})
        means.append(np.asarray(z[positions], dtype=np.float64).mean(axis=0))
        groups.append(positions)
    return pd.DataFrame(records), np.asarray(means), groups


def aggregate_covariates(obs, groups, config):
    """Numeric donor means and categorical cell fractions, without diagnosis.

    Region/batch can vary within a donor. A single modal label would discard
    this information, so categorical values become composition fractions.
    Imputation and scaling are subsequently fit on training donors only.
    """
    features = {}
    for key in config.covariates:
        if key not in obs:
            continue
        if key in config.numeric_covariates:
            values = pd.to_numeric(obs[key], errors="coerce")
            features[f"{key}:mean"] = [values.iloc[g].mean() for g in groups]
            features[f"{key}:missing_fraction"] = [values.iloc[g].isna().mean() for g in groups]
        else:
            values = obs[key].astype("string").fillna("<missing>")
            # Enumerating category names is label-free; regression fitting is fold-local.
            for category in sorted(values.unique()):
                features[f"{key}:fraction:{category}"] = [float(values.iloc[g].eq(category).mean()) for g in groups]
    return pd.DataFrame(features, index=np.arange(len(groups)), dtype=float)


def classify_donors(z, y, folds, covariates, seed):
    """Return OOF probabilities with a single globally fixed donor fold map."""
    predictions = {"embedding": np.full(len(y), np.nan)}
    if covariates.shape[1]:
        predictions.update({"covariates_only": np.full(len(y), np.nan),
                            "embedding_residualized": np.full(len(y), np.nan)})
    for fold in sorted(np.unique(folds)):
        test = folds == fold
        train = ~test
        if not test.any() or len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
            raise ValueError(f"Fold {fold} lacks both conditions in train or test after cell-count filtering.")

        def fit_predict(train_x, test_x):
            classifier = make_pipeline(StandardScaler(), LogisticRegression(
                C=1.0, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=seed))
            classifier.fit(train_x, y[train])
            return classifier.predict_proba(test_x)[:, 1]

        predictions["embedding"][test] = fit_predict(z[train], z[test])
        if covariates.shape[1]:
            transform = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
            c_train = transform.fit_transform(covariates.iloc[np.flatnonzero(train)])
            c_test = transform.transform(covariates.iloc[np.flatnonzero(test)])
            predictions["covariates_only"][test] = fit_predict(c_train, c_test)
            adjustment = Ridge(alpha=1.0).fit(c_train, z[train])
            predictions["embedding_residualized"][test] = fit_predict(
                z[train] - adjustment.predict(c_train), z[test] - adjustment.predict(c_test))
    return predictions


def prediction_metrics(y, probability, repeats, rng):
    from scipy.stats import rankdata
    labels = probability >= 0.5
    output = {"balanced_accuracy": float(balanced_accuracy_score(y, labels)),
              "auroc": float(roc_auc_score(y, probability))}
    negative, positive = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    samples = []
    for _ in range(repeats):
        neg = rng.choice(negative, len(negative), replace=True)
        pos = rng.choice(positive, len(positive), replace=True)
        ba = ((~labels[neg]).mean() + labels[pos].mean()) / 2
        ranks = rankdata(np.r_[probability[neg], probability[pos]])
        auc = (ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos))
        samples.append([ba, auc])
    low, high = np.quantile(samples, [0.025, 0.975], axis=0)
    for i, metric in enumerate(["balanced_accuracy", "auroc"]):
        output[f"{metric}_ci_low"] = float(low[i])
        output[f"{metric}_ci_high"] = float(high[i])
    return output


def cosine(a, b):
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    numerator = np.sum(a * b, axis=-1)
    return np.divide(numerator, denominator, out=np.full(np.shape(numerator), np.nan), where=denominator > 0)


def shift_statistics(z, y, bootstrap, permutations, rng):
    """Resample/permutate whole donors, never cells. All labels are exploratory."""
    control, disease = z[y == 0], z[y == 1]
    delta = disease.mean(axis=0) - control.mean(axis=0)
    observed = float(np.linalg.norm(delta))
    boot_norm, split_cos, null = [], [], []
    for _ in range(bootstrap):
        a = control[rng.integers(len(control), size=len(control))].mean(axis=0)
        b = disease[rng.integers(len(disease), size=len(disease))].mean(axis=0)
        boot_norm.append(np.linalg.norm(b - a))
        # Disjoint donor halves: direction reproducibility in one fixed space.
        a_idx, b_idx = rng.permutation(len(control)), rng.permutation(len(disease))
        a_cut, b_cut = len(control) // 2, len(disease) // 2
        da = disease[b_idx[:b_cut]].mean(axis=0) - control[a_idx[:a_cut]].mean(axis=0)
        db = disease[b_idx[b_cut:]].mean(axis=0) - control[a_idx[a_cut:]].mean(axis=0)
        split_cos.append(float(cosine(da, db)))
    for _ in range(permutations):
        shuffled = rng.permutation(y)
        null.append(np.linalg.norm(z[shuffled == 1].mean(axis=0) - z[shuffled == 0].mean(axis=0)))
    null = np.asarray(null)
    spread = null.std(ddof=1)
    finite_cos = np.asarray(split_cos)[np.isfinite(split_cos)]
    result = {
        "shift_norm": observed, "shift_norm_ci_low": np.quantile(boot_norm, .025),
        "shift_norm_ci_high": np.quantile(boot_norm, .975),
        "permutation_null_mean": null.mean(), "permutation_null_sd": spread,
        "permutation_standardized_shift": (observed - null.mean()) / spread if spread > 0 else None,
        "unadjusted_permutation_p": (1 + np.count_nonzero(null >= observed)) / (len(null) + 1),
        "split_half_cosine_mean": finite_cos.mean() if len(finite_cos) else None,
        "split_half_cosine_low": np.quantile(finite_cos, .025) if len(finite_cos) else None,
        "split_half_cosine_high": np.quantile(finite_cos, .975) if len(finite_cos) else None,
    }
    lodo = []
    for i in range(len(z)):
        keep = np.arange(len(z)) != i
        other = z[keep & (y == 1)].mean(axis=0) - z[keep & (y == 0)].mean(axis=0)
        lodo.append({"removed_row": i, "shift_norm": float(np.linalg.norm(other)),
                     "cosine_to_full_shift": float(cosine(delta, other))})
    return result, delta, null, np.asarray(split_cos), lodo


def bh_adjust(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    adjusted = np.minimum.accumulate((values[order] * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    output = np.empty(len(values))
    output[order] = np.minimum(adjusted, 1)
    return output


def confounding_table(obs, config):
    """Category x condition overlap in independent donor presence counts.

    A donor spanning categories can appear in several rows, but contributes
    at most once per category. This is a diagnostic, not a test of independence.
    """
    records = []
    for key in config.covariates:
        if key not in obs or key in config.numeric_covariates:
            continue
        presence = obs[[config.donor_key, config.condition_key, key]].copy()
        presence[key] = presence[key].astype("string").fillna("<missing>")
        presence = presence.drop_duplicates()
        for category, subset in presence.groupby(key, observed=True):
            counts = subset[config.condition_key].astype(str).value_counts()
            records.append({"covariate": key, "category": category,
                            "control_donors": int(counts.get(config.control_label, 0)),
                            "disease_donors": int(counts.get(config.disease_label, 0))})
    return pd.DataFrame(records, columns=["covariate", "category", "control_donors", "disease_donors"])


def load_embedding(path, embedding_key=None):
    data = ad.read_h5ad(path, backed="r")
    try:
        provenance = json.loads(data.uns.get("model_run_json", "{}"))
        key = embedding_key or provenance.get("obsm_key")
        if key is None:
            raise ValueError("No model embedding provenance. Supply --embedding-key for an explicit .obsm representation.")
        if key not in data.obsm:
            raise ValueError(f"Embedding key {key!r} is absent from .obsm.")
        matrix = data.obsm[key]
        z = matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)
        obs = data.obs.copy()
    finally:
        data.file.close()
    if len(z.shape) != 2 or len(z) != len(obs) or not np.isfinite(z).all():
        raise ValueError("Expected one finite embedding vector per cell.")
    if z.shape[1] < 1:
        raise ValueError("Embedding has no dimensions.")
    return z, obs, provenance, key


def plot_cell_coordinates(coordinates, plot_obs, root, config, method):
    """Draw saved or newly calculated coordinates with the same plotting style."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if not np.isfinite(config.point_size) or config.point_size <= 0:
        raise ValueError("Point size must be finite and positive.")
    coordinates = np.asarray(coordinates)
    if coordinates.shape != (len(plot_obs), 2) or not np.isfinite(coordinates).all():
        raise ValueError("Expected two finite coordinates per plotted cell.")
    figures = Path(root) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    # One seeded order for all panels prevents the last category hiding others.
    order = np.random.default_rng(config.seed).permutation(len(plot_obs))
    files = []
    for key in dict.fromkeys([config.condition_key, config.cell_type_key, config.donor_key,
                              config.region_key, "batch", "batch_capture", "batch_sequencing", "age", "sex"]):
        if key not in plot_obs:
            continue
        fig, ax = plt.subplots(figsize=(8, 6))
        values = plot_obs[key]
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 6:
            points = ax.scatter(*coordinates[order].T, c=values.to_numpy(float)[order],
                                s=config.point_size, linewidths=0, edgecolors="none",
                                cmap="viridis", rasterized=True)
            fig.colorbar(points, ax=ax, label=key)
        else:
            labels = values.astype("string").fillna("<missing>")
            categories = sorted(labels.unique())
            colors = plt.get_cmap("turbo")(np.linspace(.03, .97, max(2, len(categories))))
            codes = pd.Categorical(labels, categories=categories).codes
            ax.scatter(*coordinates[order].T, s=config.point_size, c=colors[codes][order],
                       linewidths=0, edgecolors="none", rasterized=True)
            if len(categories) <= 35:
                handles = [Line2D([], [], linestyle="none", marker="o", markersize=6,
                                  markerfacecolor=color, markeredgewidth=0, label=category)
                           for category, color in zip(categories, colors)]
                ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1, .5), fontsize=7)
        ax.set(title=f"{method}: {key} (visualization only)", xlabel=f"{method} 1", ylabel=f"{method} 2")
        fig.tight_layout()
        safe_key = hashlib.sha256(key.encode()).hexdigest()[:6] if "/" in key else key
        path = figures / f"{method.lower()}_{safe_key}.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        files.append(path)
    return files


def plot_shift_summary(summary, root):
    """Draw existing shift statistics; no statistics are recalculated here."""
    if not len(summary):
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, max(3, len(summary) * .35)))
    positions = np.arange(len(summary))
    axes[0].barh(positions, summary["permutation_standardized_shift"].fillna(0))
    axes[0].set(yticks=positions, yticklabels=summary.cell_type, xlabel="Shift z-score vs donor-label null (exploratory)")
    axes[1].scatter(summary.split_half_cosine_mean, positions, s=12, linewidths=0)
    for i, row in enumerate(summary.itertuples()):
        if pd.notna(row.split_half_cosine_low):
            axes[1].plot([row.split_half_cosine_low, row.split_half_cosine_high], [i, i], color="C0", alpha=.5)
    axes[1].axvline(0, color="gray", linestyle="--")
    axes[1].set(yticks=positions, yticklabels=[], xlabel="Disjoint donor split-half direction cosine", xlim=(-1.05, 1.05))
    fig.tight_layout()
    path = Path(root) / "figures/disease_shift.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return [path]


def create_figures(z, obs, centroids, donor_z, summary, predictions, root, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    figures = root / "figures"
    plot_log = {"point_size": config.point_size, "point_linewidth": 0,
                "draw_order": "seeded_random", "shift_point_size": 12}

    counts = pd.crosstab(obs[config.cell_type_key], obs[config.condition_key])
    ax = counts.plot.barh(figsize=(8, max(3, len(counts) * .32)), stacked=False)
    ax.set(xlabel="Cells (descriptive, not independent replicates)", ylabel="Cell type")
    plt.tight_layout()
    plt.savefig(figures / "cell_counts.png", dpi=160)
    plt.close()

    rng = np.random.default_rng(config.seed)
    indices = np.sort(rng.choice(len(z), min(len(z), config.max_plot_cells), replace=False))
    plot_obs = obs.iloc[indices]
    plot_z = z[indices]
    coordinates = None
    method = "PCA"
    if len(plot_z) >= 4:
        dimension = min(50, plot_z.shape[1], len(plot_z) - 1)
        components = PCA(n_components=dimension, random_state=config.seed).fit_transform(plot_z)
        coordinates = np.zeros((len(plot_z), 2))
        coordinates[:, :min(2, dimension)] = components[:, :2]
        if config.umap:
            # This PCA/UMAP fit is for plots only, never for donor prediction.
            import umap
            coordinates = umap.UMAP(n_neighbors=min(15, len(plot_z) - 1), n_components=2,
                                    init="random", random_state=config.seed, n_jobs=1).fit_transform(components)
            method = "UMAP"
        pd.DataFrame({"cell_id": plot_obs.index.astype(str), "axis_1": coordinates[:, 0],
                      "axis_2": coordinates[:, 1]}).to_csv(root / "tables/plot_coordinates.tsv", sep="\t", index=False)
        plot_cell_coordinates(coordinates, plot_obs, root, config, method)
        plot_log.update({"method": method, "cells": len(indices), "seed": config.seed,
                         "subsampled_only_for_plot": len(indices) < len(z), "pca_components_before_plot": dimension})

    plot_shift_summary(summary, root)
    if len(predictions):
        fig, ax = plt.subplots(figsize=(6, 5))
        for cell_type, group in predictions[predictions.predictor == "embedding"].groupby("cell_type"):
            fpr, tpr, _ = roc_curve(group.y_true, group.probability)
            ax.plot(fpr, tpr, label=f"{cell_type} ({roc_auc_score(group.y_true, group.probability):.2f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Donor OOF ROC; fixed embedding")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, .5))
        fig.tight_layout()
        fig.savefig(figures / "donor_roc.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    return plot_log


def resolve_donor_folds(obs, config, folds_file=None):
    """Validate an external map or create a label-stratified, donor-only map."""
    validate_obs(obs, config.donor_key, config.condition_key, config.cell_type_key)
    labels = set(obs[config.condition_key].astype(str))
    if labels != {config.control_label, config.disease_label}:
        raise ValueError(f"Observed conditions {sorted(labels)} must match the two requested labels. Set --control-label/--disease-label.")
    # Lock global donor folds before any region or per-cell-type filtering.
    if folds_file is None:
        fold_table = make_donor_folds(obs, config.folds, config.seed, config.donor_key, config.condition_key, config.cell_type_key)
        fold_table = fold_table.rename(columns={config.donor_key: "donor_id", config.condition_key: "condition"})
    else:
        fold_table = pd.read_csv(folds_file, sep="\t", dtype={"donor_id": str, "condition": str})
    required = {"donor_id", "condition", "fold"}
    if required.issubset(fold_table):
        if fold_table[["donor_id", "condition"]].isna().any().any():
            raise ValueError("Fold file contains missing donor IDs or conditions.")
        fold_table[["donor_id", "condition"]] = fold_table[["donor_id", "condition"]].astype(str)
    if not required.issubset(fold_table) or not fold_table.donor_id.is_unique:
        raise ValueError("Fold file must contain unique donor_id, condition, fold columns.")
    if fold_table["fold"].isna().any() or not pd.api.types.is_integer_dtype(fold_table["fold"]) or (fold_table["fold"] < 0).any() or fold_table["fold"].nunique() < 2:
        raise ValueError("Fold IDs must be nonnegative integers with at least two distinct folds.")
    by_donor = fold_table.set_index("donor_id")
    for donor, condition in obs[[config.donor_key, config.condition_key]].drop_duplicates().astype(str).itertuples(index=False, name=None):
        if donor not in by_donor.index or by_donor.at[donor, "condition"] != condition:
            raise ValueError(f"Fold map is missing donor {donor} or has a conflicting condition.")
    return fold_table


def evaluate_embedding(input_path, root, config, embedding_key=None, folds_file=None):
    started = time.perf_counter()
    root, input_path = Path(root), Path(input_path).resolve()
    z, obs, provenance, key = load_embedding(input_path, embedding_key)
    centroid_path = root / "embeddings/donor_centroids.h5ad"
    if input_path == centroid_path.resolve():
        raise ValueError("Cell embedding input must not be the reserved donor-centroid output file.")
    # Lock global donor folds before any region or per-cell-type filtering.
    fold_table = resolve_donor_folds(obs, config, folds_file)
    by_donor = fold_table.set_index("donor_id")
    if config.region is not None:
        if config.region_key not in obs:
            raise ValueError(f"Missing region column {config.region_key}.")
        selected = obs[config.region_key].astype(str).eq(config.region).to_numpy()
        z, obs = z[selected], obs.loc[selected].copy()
        if len(obs) == 0:
            raise ValueError(f"Region {config.region!r} contains no cells.")
    for directory in ["embeddings", "figures", "tables", "metrics", "logs"]:
        (root / directory).mkdir(parents=True, exist_ok=True)
    write_json(root / "evaluation_config.json", {**asdict(config), "embedding_key": key, "folds_file": str(folds_file) if folds_file else None})
    fold_table.to_csv(root / "tables/donor_folds.tsv", sep="\t", index=False)
    copy_path = root / "embeddings" / ("cell_embedding.h5ad" if input_path.name == "donor_centroids.h5ad" else input_path.name)
    if input_path != copy_path.resolve():
        if copy_path.exists():
            raise ValueError(f"Embedding destination already exists: {copy_path}")
        shutil.copy2(input_path, copy_path)
        for suffix in [".run.json", ".genes.tsv"]:
            source = input_path.with_suffix(suffix)
            if source.exists():
                shutil.copy2(source, copy_path.with_suffix(suffix))
    table, means, groups = donor_centroids(z, obs, config)
    covariates = aggregate_covariates(obs, groups, config)
    table["eligible_cell_count"] = table.n_cells >= config.min_cells
    table["fold"] = table.donor_id.map(by_donor["fold"])
    table.to_csv(root / "tables/donor_cell_type_counts.tsv", sep="\t", index=False)
    pd.concat([table[["cell_type", "donor_id"]], covariates], axis=1).to_csv(root / "tables/donor_covariates.tsv", sep="\t", index=False)
    centroid_data = ad.AnnData(means.astype(np.float32), obs=table.set_index(table.cell_type + "::" + table.donor_id))
    centroid_data.write_h5ad(centroid_path, compression="gzip")
    confusion = confounding_table(obs, config)
    confusion.to_csv(root / "tables/confounder_overlap.tsv", sep="\t", index=False)
    perfect = [name for name, part in confusion.groupby("covariate")
               if ((part.control_donors == 0) | (part.disease_donors == 0)).all()]
    # Also check within cell type: dataset-wide overlap can conceal local confounding.
    per_type_overlap = []
    summaries, scores, predictions, statuses, null_tables, lodo_tables, directions = [], [], [], [], [], [], []
    for cell_type in sorted(table.cell_type.unique()):
        mask = table.cell_type.eq(cell_type) & table.eligible_cell_count
        part = table.loc[mask].reset_index(drop=True)
        counts = part.condition.value_counts()
        status = {"cell_type": cell_type, "control_donors": int(counts.get(config.control_label, 0)),
                  "disease_donors": int(counts.get(config.disease_label, 0)), "shift_status": "skipped", "classification_status": "skipped", "reason": ""}
        if min(status["control_donors"], status["disease_donors"]) < config.min_donors:
            status["reason"] = f"Fewer than {config.min_donors} donors/condition with >= {config.min_cells} cells."
            statuses.append(status)
            continue
        local_obs = obs.loc[obs[config.cell_type_key].astype(str).eq(cell_type) & obs[config.donor_key].astype(str).isin(part.donor_id)]
        overlap = confounding_table(local_obs, config)
        overlap.insert(0, "cell_type", cell_type)
        per_type_overlap.append(overlap)
        local_perfect = [name for name, p in overlap.groupby("covariate")
                         if ((p.control_donors == 0) | (p.disease_donors == 0)).all()]
        local_z = means[mask]
        y = part.condition.eq(config.disease_label).to_numpy(int)
        rng = np.random.default_rng(stable_seed(config.seed, cell_type))
        shift, delta, null, split_cos, lodo = shift_statistics(local_z, y, config.bootstrap, config.permutations, rng)
        shift.update({"cell_type": cell_type, "control_donors": status["control_donors"], "disease_donors": status["disease_donors"],
                      "complete_confounders": ",".join(local_perfect), "permutation_interpretation": "unadjusted_donor_exchangeability_required"})
        # Perfectly confounded categories invalidate interpretation as a disease-specific null.
        if local_perfect:
            shift["unadjusted_permutation_p"] = None
            shift["permutation_interpretation"] = "p_suppressed_complete_categorical_confounding"
        summaries.append(shift)
        directions.append((cell_type, delta))
        null_tables.append(pd.DataFrame({"cell_type": cell_type, "repeat": np.arange(config.permutations), "permuted_shift_norm": null}))
        pd.DataFrame({"repeat": np.arange(config.bootstrap), "direction_cosine": split_cos}).assign(cell_type=cell_type).to_csv(
            root / "tables" / ("split_half_" + hashlib.sha256(cell_type.encode()).hexdigest()[:10] + ".tsv"), sep="\t", index=False)
        for row in lodo:
            row["removed_donor_id"] = part.iloc[row.pop("removed_row")].donor_id
            row["cell_type"] = cell_type
        lodo_tables.extend(lodo)
        status["shift_status"] = "completed"
        try:
            probability = classify_donors(local_z, y, part.fold.to_numpy(int), covariates.loc[mask].reset_index(drop=True), config.seed)
        except ValueError as error:
            status["reason"] = str(error)
            statuses.append(status)
            continue
        for predictor, values in probability.items():
            score = prediction_metrics(y, values, config.bootstrap, np.random.default_rng(stable_seed(config.seed, f"{cell_type}/{predictor}")))
            scores.append({"cell_type": cell_type, "predictor": predictor, "n_donors": len(y), **score})
            predictions.append(part[["cell_type", "donor_id", "condition", "fold", "n_cells"]].assign(
                predictor=predictor, y_true=y, probability=values, predicted_disease=values >= .5))
        status["classification_status"] = "completed"
        statuses.append(status)
    summary, score_table = pd.DataFrame(summaries), pd.DataFrame(scores)
    if len(summary):
        summary["unadjusted_permutation_q_bh"] = np.nan
        tested = summary.unadjusted_permutation_p.notna()
        if tested.any():
            summary.loc[tested, "unadjusted_permutation_q_bh"] = bh_adjust(summary.loc[tested, "unadjusted_permutation_p"])
    predictions = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(columns=["cell_type", "donor_id", "predictor", "y_true", "probability"])
    # Write readable headers even when every cell type was skipped.
    if summary.empty:
        summary = pd.DataFrame(columns=["cell_type", "shift_norm", "permutation_standardized_shift", "unadjusted_permutation_p", "split_half_cosine_mean"])
    if score_table.empty:
        score_table = pd.DataFrame(columns=["cell_type", "predictor", "n_donors", "balanced_accuracy", "auroc"])
    summary.to_csv(root / "tables/disease_shift.tsv", sep="\t", index=False)
    score_table.to_csv(root / "tables/donor_classification.tsv", sep="\t", index=False)
    predictions.to_csv(root / "tables/donor_oof_predictions.tsv", sep="\t", index=False)
    pd.DataFrame(statuses).to_csv(root / "tables/cell_type_status.tsv", sep="\t", index=False)
    pd.concat(null_tables, ignore_index=True).to_csv(root / "tables/permutation_null.tsv", sep="\t", index=False) if null_tables else None
    pd.DataFrame(lodo_tables, columns=["cell_type", "removed_donor_id", "shift_norm", "cosine_to_full_shift"]).to_csv(root / "tables/leave_one_donor_out.tsv", sep="\t", index=False)
    if per_type_overlap:
        pd.concat(per_type_overlap, ignore_index=True).to_csv(root / "tables/confounder_overlap_by_cell_type.tsv", sep="\t", index=False)
    if directions:
        np.savez_compressed(root / "embeddings/disease_directions.npz", cell_types=np.array([x[0] for x in directions]), directions=np.stack([x[1] for x in directions]))
    plot_details = create_figures(z, obs, table, means, summary, predictions, root, config)
    fit_scope = provenance.get("fit_scope", "unknown")
    disease_input = bool(provenance.get("disease_labels_used")) or bool(
        {config.condition_key, "diagnosis", "condition"}.intersection(provenance.get("known_attributes", [])))
    limitations = [
        "UMAP/PCA plots are descriptive; separation is not an independent performance metric.",
        "Permutation p/q values assume donor-label exchangeability and are unadjusted/exploratory; covariates may invalidate that assumption.",
        "Norm bootstrap intervals describe magnitude uncertainty; excluding zero is not a significance test.",
        "Prediction confidence intervals resample fixed OOF donor predictions; they omit model-training variability.",
        "Linear fold-local residualization is a sensitivity analysis, not proof of a causal or disease-specific effect.",
        "Raw shift norms are not comparable across model spaces. No model ranking or therapeutic interpretation is produced.",
        "Biological DEG/pathway validation, external-dataset replication, integration benchmarks, and encoder refitting across seeds are not performed.",
    ]
    if fit_scope != "frozen_no_target_training":
        limitations.append(f"Representation fit_scope={fit_scope}: downstream donor CV does not establish unseen-donor end-to-end generalization.")
    if disease_input:
        limitations.append("Diagnosis was supplied to the representation: diagnosis prediction cannot be independent disease-detection evidence.")
    if provenance.get("cell_selection") not in {None, "all"}:
        limitations.append("The embedding uses a cell subset. Results are exploratory pilot estimates, not full-cohort performance.")
    if perfect:
        limitations.append("Complete categorical confounding in supplied cells: " + ", ".join(perfect))
    result = {
        "status": "completed" if len(scores) else "completed_no_eligible_classification",
        "input_embedding": str(input_path), "embedding_key": key, "evaluated_cells": len(obs), "embedding_dimension": z.shape[1],
        "evaluated_donors": int(obs[config.donor_key].nunique()), "statistical_unit": "donor",
        "representation_fit_scope": fit_scope, "disease_labels_used_in_representation": disease_input,
        "source_model_run": provenance, "cell_type_status": statuses, "classification": score_table.to_dict("records"),
        "shift": summary.to_dict("records"), "covariates_present": [c for c in config.covariates if c in obs],
        "covariates_missing": [c for c in config.covariates if c not in obs], "perfect_categorical_confounders": perfect,
        "classifier": "train-fold StandardScaler + balanced L2 logistic regression C=1; threshold=0.5",
        "residualization": "train-fold imputation/scaling, ridge alpha=1 covariance prediction, then residual classifier",
        "bootstrap_unit": "donor within condition", "permutation_unit": "donor labels within cell type; no covariate blocking",
        "plot": plot_details, "limitations": limitations, "seed": config.seed,
        "evaluated_cell_id_sha256": hashlib.sha256("\n".join(obs.index.astype(str)).encode()).hexdigest(),
        "fold_map_sha256": hashlib.sha256((root / "tables/donor_folds.tsv").read_bytes()).hexdigest(),
        "runtime_seconds": time.perf_counter() - started,
        "process_peak_memory_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "versions": {name: importlib.metadata.version(name) for name in
                     ["numpy", "scipy", "pandas", "anndata", "scikit-learn", "matplotlib", "umap-learn"]},
        "evaluation_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    write_json(root / "metrics/evaluation.json", result)
    lines = ["# 분석 결과", "", f"- 입력: `{input_path}`", f"- 표현: `{key}` / fit scope: `{fit_scope}`",
             f"- 평가: {len(obs):,} cells, {result['evaluated_donors']} donors; 독립 단위는 donor.",
             f"- 질환 비교: {config.disease_label} − {config.control_label}; cell type 안에서 donor별 평균 후 비교.",
             f"- 기준: donor×cell type당 {config.min_cells} cells 이상, 조건별 {config.min_donors} donors 이상.",
             f"- 분류 완료 cell types: {sum(s['classification_status'] == 'completed' for s in statuses)}/{len(statuses)}.",
             "", "## Donor holdout 평가", "",
             "Embedding 분류, 공변량만 사용한 분류, 공변량을 train fold에서 선형 보정한 표현의 분류를 같은 donor fold로 비교한다.",
             "Balanced accuracy와 AUROC, donor bootstrap 95% 구간은 `tables/donor_classification.tsv`에 있다.",
             "OOF 예측과 실제 fold는 `tables/donor_oof_predictions.tsv`, `tables/donor_folds.tsv`에 저장했다.",
             "", "## Disease shift", "",
             "Donor 균형 centroid 차이, 모델 내부 permutation null, donor bootstrap, 서로 겹치지 않는 donor 절반의 방향 재현성,",
             "donor 하나씩 제외했을 때의 민감도를 계산했다. Raw norm으로 다른 모델을 순위화하지 않는다.",
             "완전한 범주형 공변량 혼동이 감지된 cell type의 permutation p값은 기록하지 않는다.",
             "", "## Cell type별 실행 상태", "", "| Cell type | Control donors | Disease donors | Shift | Classification | 사유 |",
             "|---|---:|---:|---|---|---|"]
    if disease_input or fit_scope != "frozen_no_target_training":
        lines[4:4] = ["- **이 실행의 donor CV는 representation의 미관측 donor 일반화 근거로 사용하지 않는다.**"]
    if disease_input:
        lines[4:4] = ["- **Representation 학습에 질환 label이 입력됨: 질환 분류를 독립 질환 검출 근거로 해석하지 않는다.**"]
    for s in statuses:
        lines.append(f"| {s['cell_type']} | {s['control_donors']} | {s['disease_donors']} | {s['shift_status']} | {s['classification_status']} | {s['reason']} |")
    lines += ["", "## 해석 범위", ""] + [f"- {item}" for item in limitations]
    lines += ["", "## 파일", "", "`figures/`: 그림 / `tables/`: 평가·분할·민감도 표 / `metrics/evaluation.json`: 지표와 조건 /",
              "`embeddings/`: 세포 표현·donor centroid·shift 방향 / `logs/`: 실행 기록.", ""]
    (root / "report.md").write_text("\n".join(lines))
    return result
