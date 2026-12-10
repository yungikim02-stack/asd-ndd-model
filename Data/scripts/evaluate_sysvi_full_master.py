#!/usr/bin/env python3
"""Compare PCA30 and SysVI30 on one frozen panel from the full RNA master.

This module has no import-time numerical imports, I/O or model fitting. The
entry point reads only the supplied panel and embedding arrays, never RNA X.
All integration metrics are descriptive on the fixed transductive panel.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo


MISSING = {"", "unknown", "nan", "none", "<na>", "na", "nat", "readout_only"}
REQUIRED = ("master_row", "cell_id", "study_id", "dataset", "donor_id",
            "broad_cell_type", "coarse_region", "class_label", "model_split",
            "supervised_eligible")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino}


def clean(value):
    import math
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if hasattr(value, "item"):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def progress(stage, **detail):
    print(json.dumps({"stage": stage, **clean(detail)}, ensure_ascii=False), flush=True)


def known(values):
    return ~values.astype(str).str.strip().str.casefold().isin(MISSING)


def bool_values(values):
    converted = values.map({True: True, False: False, "True": True, "False": False,
                            "true": True, "false": False, "1": True, "0": False,
                            1: True, 0: False})
    require(not converted.isna().any(), "supervised_eligible must contain explicit booleans")
    return converted.astype(bool)


def validate_metadata(frame):
    import numpy as np
    import pandas as pd
    require(set(REQUIRED) <= set(frame), f"Panel metadata lacks {sorted(set(REQUIRED) - set(frame))}")
    require(0 < len(frame) <= 100000, "The fixed panel must contain 1..100000 cells")
    frame = frame.copy().reset_index(drop=True)
    numeric = pd.to_numeric(frame.master_row, errors="raise").to_numpy()
    require(np.isfinite(numeric).all() and (numeric >= 0).all()
            and np.equal(numeric, numeric.astype(np.int64)).all(), "Invalid master_row")
    frame["master_row"] = numeric.astype(np.int64)
    require(frame.master_row.is_unique and frame.cell_id.is_unique, "Duplicate panel cells")
    for col in REQUIRED[1:-1]:
        frame[col] = frame[col].astype(str).str.strip()
    require(known(frame.cell_id).all() and known(frame.study_id).all()
            and known(frame.dataset).all(), "Missing cell/study/dataset IDs")
    frame["supervised_eligible"] = bool_values(frame.supervised_eligible)
    clinical = frame.loc[frame.supervised_eligible]
    require(known(clinical.donor_id).all() and known(clinical.class_label).all(),
            "Supervised cells require donor and canonical diagnosis")
    require(clinical.model_split.isin(["train", "val", "test"]).all(),
            "Supervised cells require the original train/val/test split")
    require(not clinical.groupby("donor_id").model_split.nunique().gt(1).any(),
            "Donor split leakage in evaluation panel")
    require(not clinical.groupby("donor_id").class_label.nunique().gt(1).any(),
            "Conflicting canonical diagnoses within a supervised donor")
    return frame


def load_embedding(path, frame, layout="auto"):
    import numpy as np
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    require(array.ndim == 2 and array.shape[1] == 30,
            f"Expected a 30-dimensional embedding: {path}")
    mode = layout
    if mode == "auto":
        mode = "panel" if len(array) == len(frame) else "master"
    if mode == "panel":
        require(len(array) == len(frame), "Panel embedding rows do not match metadata")
        selected = np.array(array, dtype=np.float32, order="C", copy=True)
    else:
        require(frame.master_row.max() < len(array), "master_row exceeds full embedding rows")
        selected = np.array(array[frame.master_row.to_numpy()], dtype=np.float32, order="C", copy=True)
    require(np.isfinite(selected).all(), f"Nonfinite embedding: {path}")
    require((np.linalg.norm(selected, axis=1) > 0).all(), f"Zero-norm embedding: {path}")
    digest = hashlib.sha256(memoryview(selected).cast("B")).hexdigest()
    return selected, {**identity(path), "layout": mode, "full_shape": list(array.shape),
                      "selected_shape": list(selected.shape), "selected_array_sha256": digest}


def balanced_subsample(frame, maximum, seed, columns):
    """Fixed equal-stratum subsample, filling spare capacity deterministically."""
    import numpy as np
    if len(frame) <= maximum:
        return np.arange(len(frame), dtype=np.int64)
    rng = np.random.default_rng(seed)
    groups = [np.asarray(rows, dtype=np.int64) for rows in
              frame.reset_index(drop=True).groupby(list(columns), sort=True, observed=True).indices.values()]
    groups = [rng.permutation(rows) for rows in groups]
    order = rng.permutation(len(groups))
    used = np.zeros(len(groups), dtype=np.int64)
    chosen = []
    # Round-robin draws keep tiny strata represented without replacement.
    while len(chosen) < maximum:
        changed = False
        for index in order:
            if used[index] < len(groups[index]):
                chosen.append(int(groups[index][used[index]]))
                used[index] += 1
                changed = True
                if len(chosen) == maximum:
                    break
        require(changed, "Unable to fill a nonduplicate evaluation subsample")
    return np.sort(np.asarray(chosen, dtype=np.int64))


def nearest_without_self(z, count, threads):
    import numpy as np
    from sklearn.neighbors import NearestNeighbors
    require(len(z) > count, "Too few cells for requested neighbors")
    nn = NearestNeighbors(n_neighbors=count + 1, algorithm="brute", metric="euclidean",
                          n_jobs=threads).fit(z)
    distances, rows = nn.kneighbors(z)
    selected = np.stack([row[row != i][:count] for i, row in enumerate(rows)])
    values = np.stack([distance[row != i][:count]
                       for i, (row, distance) in enumerate(zip(rows, distances))])
    require(selected.shape == (len(z), count), "Self exclusion failed")
    return values, selected


def perplexity_weights(distances, perplexity=30, tolerance=1e-5):
    """Gaussian neighborhood probabilities with a fixed entropy target.

    Distances are Euclidean (as in harmonypy LISI), rather than squared.
    Subtracting each row's minimum keeps the exponential numerically stable.
    """
    import numpy as np
    distance = np.asarray(distances, dtype=np.float64)
    require(distance.ndim == 2 and np.isfinite(distance).all() and (distance >= 0).all(),
            "Invalid neighbor distances")
    require(1 < perplexity < distance.shape[1], "Perplexity must be smaller than neighbor count")
    distance = distance - distance.min(axis=1, keepdims=True)
    beta = np.ones(len(distance))
    low = np.zeros(len(distance))
    high = np.full(len(distance), np.inf)
    target = np.log(perplexity)
    for _ in range(60):
        mass = np.exp(-distance * beta[:, None])
        total = mass.sum(axis=1)
        weights = mass / total[:, None]
        entropy = np.log(total) + beta * (distance * weights).sum(axis=1)
        difference = entropy - target
        active = np.abs(difference) > tolerance
        if not active.any():
            break
        above = active & (difference > 0)
        below = active & ~above
        low[above] = beta[above]
        high[below] = beta[below]
        beta[above] = np.where(np.isfinite(high[above]),
                               (beta[above] + high[above]) / 2, beta[above] * 2)
        beta[below] = (beta[below] + low[below]) / 2
    require(np.isfinite(weights).all() and np.allclose(weights.sum(axis=1), 1.),
            "Invalid LISI kernel weights")
    return weights, np.abs(entropy - target) <= tolerance


def inverse_simpson(weights, neighbors, labels, categories):
    import numpy as np
    require(weights.shape == neighbors.shape, "LISI neighbor/weight mismatch")
    row_offsets = np.arange(len(weights), dtype=np.int64)[:, None] * categories
    codes = row_offsets + np.asarray(labels, dtype=np.int64)[neighbors]
    mass = np.bincount(codes.ravel(), weights=weights.ravel(),
                       minlength=len(weights) * categories).reshape(len(weights), categories)
    value = 1. / np.square(mass).sum(axis=1)
    require(np.isfinite(value).all() and (value >= 1 - 1e-7).all()
            and (value <= categories + 1e-7).all(), "Invalid inverse Simpson values")
    return value


def lisi_with_null(z, batches, *, perplexity, permutations, seed, threads):
    import numpy as np
    import pandas as pd
    codes, categories = pd.factorize(batches, sort=True)
    require(len(categories) >= 2, "LISI requires at least two batches")
    distances, neighbors = nearest_without_self(z, 3 * perplexity, threads)
    weights, converged = perplexity_weights(distances, perplexity)
    actual = inverse_simpson(weights, neighbors, codes, len(categories))
    rng = np.random.default_rng(seed)
    null = np.zeros(len(z), dtype=np.float64)
    for _ in range(permutations):
        null += inverse_simpson(weights, neighbors, rng.permutation(codes), len(categories))
    null /= permutations
    return actual, null, (actual - 1) / (len(categories) - 1), converged


def donor_balanced_mean(values, frame, batch_key):
    import numpy as np
    selected = frame[[batch_key, "donor_id", "cell_id"]].copy()
    selected["value"] = np.asarray(values)
    selected = selected.loc[np.isfinite(selected.value)]
    if selected.empty:
        return float("nan")
    missing = ~known(selected.donor_id)
    selected.loc[missing, "donor_id"] = "unmapped_cell:" + selected.loc[missing, "cell_id"]
    means = selected.groupby([batch_key, "donor_id"], observed=True).value.mean()
    return float(means.groupby(level=0).mean().mean())


def same_batch_donor_excluded(z, frame, batch_key, k, threads):
    """Known-donor-only batch purity and exact allowed-neighbor expectation."""
    import numpy as np
    import pandas as pd
    from sklearn.neighbors import NearestNeighbors
    okay = known(frame.donor_id).to_numpy()
    rows = np.flatnonzero(okay)
    observed = np.full(len(frame), np.nan)
    expected = observed.copy()
    if not len(rows):
        return observed, expected, 0
    local = frame.iloc[rows]
    donors, donor_names = pd.factorize(local.donor_id, sort=True)
    batches, batch_names = pd.factorize(local[batch_key], sort=True)
    donor_count = np.bincount(donors)
    if (len(local) - donor_count[donors]).min() < k:
        return observed, expected, 0
    count = min(len(local), int(donor_count.max()) + k)
    nn = NearestNeighbors(n_neighbors=count, algorithm="brute", metric="euclidean",
                          n_jobs=threads).fit(z[rows])
    candidates = nn.kneighbors(z[rows], return_distance=False)
    neighbor_rows = np.stack([group[donors[group] != donors[i]][:k]
                              for i, group in enumerate(candidates)])
    require(neighbor_rows.shape == (len(local), k), "Donor-excluded neighbor count mismatch")
    observed[rows] = (batches[neighbor_rows] == batches[:, None]).mean(axis=1)
    batch_count = np.bincount(batches, minlength=len(batch_names))
    donor_batch = np.bincount(donors * len(batch_names) + batches,
                             minlength=len(donor_names) * len(batch_names)).reshape(len(donor_names), -1)
    expected[rows] = ((batch_count[batches] - donor_batch[donors, batches]) /
                      (len(local) - donor_count[donors]))
    return observed, expected, len(local)


def evaluate_mixing(method, z, frame, args):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import silhouette_samples
    known_biology = known(frame.broad_cell_type) & known(frame.coarse_region)
    records, cells, support = [], [], []
    scopes = [("type_region", ["broad_cell_type", "coarse_region"], known_biology)]
    if not args.skip_diagnosis_stratified_mixing:
        scopes.append(("type_region_diagnosis", ["broad_cell_type", "coarse_region", "class_label"],
                       known_biology & frame.supervised_eligible))
    for scope, keys, selection in scopes:
        for batch_key in ("study_id", "dataset"):
            if scope == "type_region_diagnosis" and batch_key == "dataset":
                continue
            for values, original in frame.loc[selection].groupby(keys, sort=True, observed=True):
                values = values if isinstance(values, tuple) else (values,)
                strata = dict(zip(keys, values))
                counts = original[batch_key].value_counts()
                supported = counts[counts >= args.minimum_batch_cells].index
                local = original.loc[original[batch_key].isin(supported)]
                reason = ""
                if len(supported) < 2:
                    reason = "fewer_than_two_supported_batches"
                elif len(local) <= 3 * args.perplexity:
                    reason = "too_few_cells_for_fixed_perplexity"
                support.append({"method": method, "scope": scope, "batch_key": batch_key, **strata,
                                "original_cells": len(original), "included_cells": len(local),
                                "supported_batches": len(supported), "included": not reason, "reason": reason})
                if reason:
                    continue
                positions = local.index.to_numpy()
                stable = hashlib.sha256(json.dumps([scope, batch_key, list(values)], ensure_ascii=False).encode()).digest()
                seed = (args.seed + int.from_bytes(stable[:4], "little")) % (2**32)
                actual, null, standard, converged = lisi_with_null(z[positions], local[batch_key],
                    perplexity=args.perplexity, permutations=args.lisi_permutations, seed=seed, threads=args.threads)
                same, expected, n_known = same_batch_donor_excluded(z[positions], local, batch_key,
                                                                   args.knn_k, args.threads)
                mean = lambda value: donor_balanced_mean(value, local, batch_key)
                observed_mean, null_mean = mean(actual), mean(null)
                ratio = (observed_mean - 1) / (null_mean - 1) if null_mean > 1 + 1e-8 else float("nan")
                sample = balanced_subsample(local, args.batch_asw_max_cells, seed,
                                            [batch_key, "donor_id"])
                sampled = local.iloc[sample]
                label_counts = sampled[batch_key].value_counts()
                valid = sampled[batch_key].isin(label_counts[label_counts >= 2].index).to_numpy()
                sample = sample[valid]
                asw = float("nan")
                if len(sample) > 2 and 1 < local.iloc[sample][batch_key].nunique() < len(sample):
                    silhouettes = silhouette_samples(z[positions[sample]], local.iloc[sample][batch_key], metric="euclidean")
                    asw = donor_balanced_mean(1 - np.abs(silhouettes), local.iloc[sample], batch_key)
                records.append({"method": method, "scope": scope, "batch_key": batch_key, **strata,
                    "cells": len(local), "batches": len(supported), "known_donor_knn_cells": n_known,
                    "ilisi_raw": observed_mean, "ilisi_normalized": mean(standard),
                    "ilisi_permutation_null": null_mean, "ilisi_null_ratio": ratio,
                    "lisi_entropy_converged_fraction": float(converged.mean()),
                    "same_batch_knn": mean(same), "same_batch_expected": mean(expected),
                    "same_batch_excess": mean(same - expected), "batch_asw_score": asw,
                    "batch_asw_cells": len(sample)})
                cell = local[["master_row", "cell_id"]].copy()
                cell = cell.assign(method=method, scope=scope, batch_key=batch_key,
                    **strata, ilisi_raw=actual, ilisi_normalized=standard, ilisi_null_mean=null,
                    same_batch_knn=same, same_batch_expected=expected)
                cells.append(cell)
            progress("mixing", method=method, scope=scope, batch_key=batch_key,
                     included_strata=sum(v["method"] == method and v["scope"] == scope
                                         and v["batch_key"] == batch_key for v in records))
    return pd.DataFrame(records), pd.concat(cells, ignore_index=True) if cells else pd.DataFrame(), pd.DataFrame(support)


def evaluate_biology(method, z, frame, args):
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score, silhouette_samples
    from sklearn.neighbors import KNeighborsClassifier
    selected = known(frame.broad_cell_type) & known(frame.coarse_region)
    train = selected & frame.model_split.eq("train") & known(frame.donor_id)
    test = selected & frame.model_split.eq("test") & known(frame.donor_id)
    require(not set(frame.loc[train, "donor_id"]) & set(frame.loc[test, "donor_id"]),
            "Known donors overlap between cell-type transfer reference and query")
    result = {"method": method, "known_type_region_cells": int(selected.sum()),
              "knn_train_cells": int(train.sum()), "knn_test_cells": int(test.sum()),
              "knn_test_donors": int(frame.loc[test, "donor_id"].nunique())}
    predictions = []
    if train.any() and test.any():
        clf = KNeighborsClassifier(n_neighbors=min(args.knn_k, int(train.sum())),
            algorithm="brute", metric="euclidean", n_jobs=args.threads)
        clf.fit(z[train], frame.loc[train, "broad_cell_type"])
        guess = clf.predict(z[test])
        truth = frame.loc[test, "broad_cell_type"].to_numpy()
        result.update(cell_type_knn_accuracy=float(accuracy_score(truth, guess)),
                      cell_type_knn_macro_f1=float(f1_score(truth, guess, average="macro", zero_division=0)),
                      unsupported_test_type_cells=int((~frame.loc[test, "broad_cell_type"].isin(clf.classes_)).sum()))
        table = frame.loc[test, ["master_row", "cell_id", "donor_id", "broad_cell_type"]].copy()
        table["prediction"] = guess
        table["correct"] = guess == truth
        result["cell_type_knn_donor_mean_accuracy"] = float(table.groupby("donor_id").correct.mean().mean())
        predictions = table.assign(method=method)
    else:
        result["cell_type_knn_reason"] = "No supported disjoint train/test panel cells"
    known_frame = frame.loc[selected]
    rows = balanced_subsample(known_frame, args.cell_type_asw_max_cells, args.seed,
                              ["broad_cell_type", "study_id", "coarse_region"])
    sample = known_frame.iloc[rows]
    counts = sample.broad_cell_type.value_counts()
    sample = sample.loc[sample.broad_cell_type.isin(counts[counts >= 2].index)]
    result["cell_type_asw_cells"] = len(sample)
    if 1 < sample.broad_cell_type.nunique() < len(sample):
        score = silhouette_samples(z[sample.index], sample.broad_cell_type, metric="euclidean")
        # Equal cell-type mean; retain signed raw silhouette as well.
        table = sample[["broad_cell_type"]].copy().assign(value=score)
        raw = float(table.groupby("broad_cell_type").value.mean().mean())
        result.update(cell_type_asw_raw=raw, cell_type_asw_scaled=(raw + 1) / 2)
    else:
        result["cell_type_asw_reason"] = "Fewer than two supported cell types"
    return result, predictions, sample.master_row.to_numpy()


def diagnosis_probe(method, z, frame, args):
    import warnings
    import numpy as np
    import pandas as pd
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, log_loss
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    eligible = frame.supervised_eligible & known(frame.donor_id) & known(frame.class_label)
    groups, averages, excluded = [], [], []
    for donor, group in frame.loc[eligible].groupby("donor_id", sort=True, observed=True):
        if len(group) < args.probe_minimum_cells:
            excluded.append({"donor_id": donor, "cells": len(group), "reason": "too_few_panel_cells"})
            continue
        require(group.model_split.nunique() == group.class_label.nunique() == 1,
                "Inconsistent original donor diagnosis/split")
        groups.append({"donor_id": donor, "class_label": group.class_label.iloc[0],
                       "model_split": group.model_split.iloc[0], "panel_cells": len(group),
                       "studies": ",".join(sorted(group.study_id.unique()))})
        averages.append(z[group.index].mean(axis=0))
    donors = pd.DataFrame(groups, columns=["donor_id", "class_label", "model_split", "panel_cells", "studies"])
    reference_path = getattr(args, "reference_class_support", None)
    reference = json.loads(reference_path.read_text()) if reference_path else None
    expected_classes = (sorted(reference["class_to_index"], key=reference["class_to_index"].get)
                        if reference else sorted(frame.loc[eligible, "class_label"].unique()))
    support_index = pd.MultiIndex.from_product([expected_classes, ["train", "val", "test"]],
                                               names=["class_label", "model_split"])
    support = donors.groupby(["class_label", "model_split"], observed=True).size().reindex(
        support_index, fill_value=0).rename("donors").reset_index()
    reference_counts = {}
    if reference:
        reference_counts = {(item["class_label"], split): int(item.get(f"{split}_donors", 0))
                            for item in reference["class_support"] if item["class_label"] in expected_classes
                            for split in ["train", "val", "test"]}
        support["original_reference_donors"] = [reference_counts[(r.class_label, r.model_split)]
                                                 for r in support.itertuples()]
        support["donors_missing_from_panel"] = support.original_reference_donors - support.donors
        require((support.donors_missing_from_panel >= 0).all(),
                "Panel donor support exceeds the original diagnosis/split support")
    result = {"method": method, "estimator": "fixed StandardScaler(train only) + LogisticRegression(C=1,class_weight=balanced)",
              "hyperparameter_search": False, "diagnosis_model_E2_retrained": False,
              "donor_representation": "arithmetic mean of the same fixed-panel cells, raw 30D latent",
              "minimum_panel_cells_per_donor": args.probe_minimum_cells,
              "donors": len(donors), "excluded_donors": excluded, "class_support": support.to_dict(orient="records"),
              "reference_classes": expected_classes,
              "all_reference_donor_counts_covered": bool(support.donors_missing_from_panel.eq(0).all()) if reference else None,
              "original_donor_support_reference": str(reference_path) if reference_path else None,
              "splits": {}}
    if donors.empty or donors.loc[donors.model_split.eq("train"), "class_label"].nunique() < 2:
        result.update(status="skipped", reason="Fewer than two supported train diagnosis classes")
        return result, pd.DataFrame(), support
    values = np.asarray(averages, dtype=np.float32)
    train = donors.model_split.eq("train").to_numpy()
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1., class_weight="balanced", max_iter=2000,
                                                                  random_state=args.seed, solver="lbfgs"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        estimator.fit(values[train], donors.loc[train, "class_label"])
    result["converged"] = not any(isinstance(item.message, ConvergenceWarning) for item in caught)
    classes = estimator.classes_
    result["trained_classes"] = classes.tolist()
    tables = []
    for split in ("val", "test"):
        mask = donors.model_split.eq(split).to_numpy()
        if not mask.any():
            result["splits"][split] = {"status": "skipped", "reason": "No panel donors in split"}
            continue
        actual = donors.loc[mask, "class_label"].to_numpy()
        probabilities = estimator.predict_proba(values[mask])
        predicted = classes[probabilities.argmax(axis=1)]
        aucs, unavailable = {}, []
        for label in expected_classes:
            target = actual == label
            if label not in classes or not target.any() or target.all():
                unavailable.append(label)
            else:
                aucs[label] = float(roc_auc_score(target, probabilities[:, list(classes).index(label)]))
        supported = np.isin(actual, classes)
        record = {"status": "complete", "donors": len(actual), "observed_classes": sorted(set(actual)),
            "accuracy": float(accuracy_score(actual, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
            "macro_f1_present_true_classes": float(f1_score(actual, predicted, labels=sorted(set(actual)),
                                                           average="macro", zero_division=0)),
            "macro_ovr_auroc_supported_classes": float(np.mean(list(aucs.values()))) if aucs else None,
            "per_class_ovr_auroc": aucs, "auroc_supported_classes": len(aucs), "auroc_unavailable_classes": unavailable,
            "unseen_train_class_donors": int((~supported).sum()),
            "control_recall": float((predicted[actual == "Control"] == "Control").mean()) if (actual == "Control").any() else None,
            "log_loss_trained_classes_only": float(log_loss(actual[supported], probabilities[supported], labels=classes)) if supported.any() else None}
        result["splits"][split] = record
        table = donors.loc[mask].copy().assign(method=method, prediction=predicted)
        for i, label in enumerate(classes):
            table[f"probability_{label}"] = probabilities[:, i]
        tables.append(table)
    result["status"] = "complete"
    return result, pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(), support


def setup_plotting():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    candidates = ("Noto Sans CJK JP", "Noto Sans CJK KR", "NanumGothic", "Noto Sans KR")
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in candidates if name in available), None)
    if font:
        matplotlib.rcParams["font.family"] = font
    matplotlib.rcParams["axes.unicode_minus"] = False
    return font


def plot_umaps(embeddings, frame, output, args):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from umap import UMAP
    rows = balanced_subsample(frame, args.umap_max_cells, args.seed,
                              ["study_id", "broad_cell_type", "coarse_region"])
    np.save(output / "umap_master_rows.npy", frame.iloc[rows].master_row.to_numpy(), allow_pickle=False)
    panel = frame.iloc[rows]
    coords, tables = {}, []
    for method, z in embeddings.items():
        progress("umap", method=method, cells=len(rows))
        if len(rows) < 4:
            continue
        values = UMAP(n_neighbors=min(30, len(rows) - 1), n_components=2, metric="cosine",
                      min_dist=.3, random_state=args.seed, n_jobs=1).fit_transform(z[rows])
        require(values.shape == (len(rows), 2) and np.isfinite(values).all(), "Invalid panel UMAP")
        coords[method] = values
        table = panel[["master_row", "cell_id", "study_id", "dataset", "broad_cell_type", "coarse_region", "class_label"]].copy()
        table = table.assign(method=method, UMAP1=values[:, 0], UMAP2=values[:, 1])
        tables.append(table)
    if not coords:
        return {"status": "skipped", "reason": "Fewer than four UMAP cells"}
    pd.concat(tables, ignore_index=True).to_csv(output / "umap_coordinates.tsv.gz", sep="\t", index=False)
    keys = ("study_id", "broad_cell_type", "coarse_region", "class_label")
    labels = ("연구 출처", "세포 유형", "뇌 영역", "원래 공여자 진단")
    fig, axes = plt.subplots(2, 4, figsize=(25, 13))
    order = np.random.default_rng(args.seed).permutation(len(panel))
    for col, (key, title) in enumerate(zip(keys, labels)):
        values = panel[key].replace("", "Unknown").astype(str).to_numpy()
        categories = sorted(set(values))
        palette = plt.get_cmap("turbo")
        colors = {label: palette(i / max(1, len(categories) - 1)) for i, label in enumerate(categories)}
        for row, (method, xy) in enumerate(coords.items()):
            ax = axes[row, col]
            for label in categories:
                selected = order[values[order] == label]
                ax.scatter(xy[selected, 0], xy[selected, 1], c=[colors[label]], s=1.2,
                           alpha=.65, linewidths=0, rasterized=True)
            ax.set(title=f"{method}: {title}", xticks=[], yticks=[])
        handles = [Line2D([], [], marker="o", linestyle="", color=colors[label], markersize=4, label=label)
                   for label in categories]
        axes[-1, col].legend(handles=handles, bbox_to_anchor=(.5, -.03), loc="upper center",
                             ncol=2 if len(categories) > 12 else 1, fontsize=6, frameon=False)
    fig.suptitle("동일한 고정 세포 패널의 보정 전후 비교 · 각 행 UMAP 독립 적합", fontsize=15)
    fig.subplots_adjust(wspace=.15, hspace=.18, bottom=.27, top=.94)
    fig.savefig(output / "umap_before_after.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "umap_before_after.svg", bbox_inches="tight")
    plt.close(fig)
    return {"status": "complete", "cells": len(rows), "identical_ids_in_both_methods": True,
            "independent_axes": True}


def summarize_mixing(records):
    if records.empty:
        return []
    cols = ["ilisi_raw", "ilisi_normalized", "ilisi_permutation_null", "ilisi_null_ratio",
            "same_batch_knn", "same_batch_expected", "same_batch_excess", "batch_asw_score"]
    summaries = []
    for values, group in records.groupby(["method", "scope", "batch_key"], sort=True):
        record = dict(zip(("method", "scope", "batch_key"), values))
        record.update(strata=len(group), cells=int(group.cells.sum()),
                      **{col: float(group[col].mean()) for col in cols})
        summaries.append(record)
    return clean(summaries)


def write_report(output, summary):
    def f(value):
        return "측정 불가" if value is None else f"{value:.4f}"
    mixing = [r for r in summary["mixing"] if r["scope"] == "type_region" and r["batch_key"] == "study_id"]
    lines = ["# 전체 RNA master의 SysVI 배치 보정 전후 비교", "",
        f"평가 패널: {summary['panel']['cells']:,}개 세포 · {summary['panel']['studies']}개 연구 · {summary['panel']['datasets']}개 데이터 묶음.", "",
        "원래 전체 데이터에서 고정한 같은 세포 ID를 PCA30(보정 전)과 SysVI30(보정 후)에서 비교했다. "
        "이 보고서의 수치는 평가 부분집합에 대한 값이며 전체 세포의 성능 추정치로 해석하지 않는다. "
        "SysVI는 테스트 공여자를 포함하는 통합이므로, 완전히 독립한 외부 검증이나 학습에서 분리한 통합 평가가 아니다.", "",
        "## 연구 간 혼합도", "",
        "원래 주석을 고정한 세포 유형×뇌 영역 안에서만 연구 출처의 혼합도를 계산했다. "
        "각 층에 최소 두 연구가 있어야 하고, 연구당 최소 세포 수를 만족한 공통 지지만 사용했다. "
        "층 안에서는 연구를 동일 가중하고 알려진 공여자를 동일 가중한 뒤, 층별 값을 동일 가중했다.", "",
        "| 방법 | 평가 세포 | 평가 층 | 정규화 iLISI | 순열 기준 혼합도 비율 | 동일 연구 kNN 비율 | 무작위 기대 비율 | 배치 ASW 점수 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in mixing:
        lines.append(f"| {r['method']} | {r['cells']:,} | {r['strata']} | {f(r['ilisi_normalized'])} | {f(r['ilisi_null_ratio'])} | {f(r['same_batch_knn'])} | {f(r['same_batch_expected'])} | {f(r['batch_asw_score'])} |")
    lines += ["", "정규화 iLISI는 `(원래 iLISI−1)/(해당 층의 연구 수−1)`이다. "
        "연구 수, 세포 구성과 국소 이웃 수에 영향을 받으므로 정규화 값 하나만으로 통합을 평가하지 않는다. "
        "순열 기준 비율은 같은 국소 거리·가중치를 유지하고 연구 라벨만 섞었을 때의 iLISI와 비교한 "
        "`(관측 iLISI−1)/(순열 평균 iLISI−1)`이다. 1이 해당 패널 구성의 무작위 혼합 기준이며, 1을 넘는 값을 자르지 않았다. "
        "동일 연구 kNN과 기대 비율은 공여자 ID가 알려진 세포만 사용하고 같은 공여자의 모든 세포를 이웃에서 제외했다. "
        "배치 ASW 점수는 층별 연구 실루엣의 `1−절댓값`으로, 클수록 연구 출처에 따른 분리가 작다.", "",
        "연구(`study_id`)와 별도로 데이터 묶음(`dataset`) 기준 결과, 진단까지 맞춘 층의 연구 혼합도, "
        "평가에서 빠진 층과 이유는 [전체 혼합도 원표](mixing_strata.tsv)와 [공통 지지 점검표](mixing_support.tsv)에 보존했다.", "",
        "## 세포 유형 보존", "",
        "| 방법 | 학습 참조 세포 | 테스트 질의 세포 | 세포 유형 kNN 정확도 | 세포 유형 kNN Macro F1 | 공여자 평균 정확도 | 세포 유형 ASW 점수 |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in summary["biology"]:
        lines.append(f"| {r['method']} | {r['knn_train_cells']:,} | {r['knn_test_cells']:,} | {f(r.get('cell_type_knn_accuracy'))} | {f(r.get('cell_type_knn_macro_f1'))} | {f(r.get('cell_type_knn_donor_mean_accuracy'))} | {f(r.get('cell_type_asw_scaled'))} |")
    lines += ["", "세포 유형 kNN은 원래 공여자 분할의 학습 세포를 참조하고 테스트 세포를 질의했다. "
        "같은 공여자가 양쪽에 나타나지 않음을 확인했다. 세포 유형·영역을 확인할 수 없는 세포는 주 생물학 지표에서 제외했다. "
        "세포 유형 ASW는 두 방법에 동일한 고정 소패널에서 계산하고, 유형별 평균을 동일 가중한 실루엣을 `(값+1)/2`로 변환했다. "
        "원본 세포 주석의 정확성을 새로 검증한 지표는 아니다.", "",
        "## 진단 신호의 선형 분류 탐색", "",
        "원래 임상 적격 여부·진단·공여자 분할을 유지했다. 같은 패널에서 공여자별 30차원 표현의 산술 평균을 만들고, "
        "학습 공여자만으로 표준화와 고정된 로지스틱 회귀를 적합했다. C=1, 클래스 균형 가중치를 사전에 고정했으며 "
        "하이퍼파라미터 탐색, 기존 v1/E2 진단 모델의 재학습 또는 테스트 결과에 따른 모델 선택을 하지 않았다.", "",
        "| 방법 | 테스트 공여자 | 테스트 진단 수 | AUROC 측정 가능 진단 수 | 지원 진단 Macro AUROC | 균형 정확도 | Macro F1 | 대조군 재현율 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in summary["diagnosis_probe"]:
        t = r["splits"].get("test", {})
        lines.append(f"| {r['method']} | {t.get('donors', 0)} | {len(t.get('observed_classes', []))} | {t.get('auroc_supported_classes', 0)} | {f(t.get('macro_ovr_auroc_supported_classes'))} | {f(t.get('balanced_accuracy'))} | {f(t.get('macro_f1_present_true_classes'))} | {f(t.get('control_recall'))} |")
    lines += ["", "AUROC는 학습에 존재하고 테스트에서 양성·음성이 모두 있는 진단만 평균했다. "
        "희소 진단이나 패널에 빠진 공여자 때문에 모든 원래 진단을 포함하지 않을 수 있다. "
        "클래스별 학습·검증·테스트 공여자 수와 누락 사유는 [진단 지원 원표](diagnosis_class_support.tsv), "
        "개별 공여자 예측은 [진단 예측 원표](diagnosis_donor_predictions.tsv)에 기록했다. "
        "이 탐색 결과는 진단 관련 표현이 얼마나 남는지 점검하는 보조 지표이며 임상 성능 검증이 아니다.", "",
        "## 같은 세포의 보정 전후 UMAP", "",
        "최대 12,000개의 같은 세포 ID를 사용했다. 위는 PCA30, 아래는 SysVI30이며 각 열은 연구 출처·세포 유형·뇌 영역·원래 공여자 진단이다. "
        "같은 라벨에는 같은 색을 사용했다. 각 행에서 UMAP을 독립 적합했으므로 행 사이 축의 방향이나 점 사이 거리를 직접 비교하지 않는다.", "",
        "![동일 세포 패널의 PCA30와 SysVI30 비교](umap_before_after.png)", "",
        "## 해석의 한계", "",
        "- 연구와 진단·영역·세포 구성은 서로 연관되어 있다. 혼합도 상승만으로 기술적 배치 효과만 제거했다고 판단할 수 없다.",
        "- 전체 패널과 지표별 공통 지지 부분집합의 세포 수가 다르다. 원래 master 전체에 계산한 지표로 표현하지 않는다.",
        "- 공여자 연결의 불확실성, 공여자 결측, 원래 세포 유형 주석의 불일치를 그대로 계승한다. Unknown은 새로 추정해 채우지 않았다.",
        "- SysVI 통합은 전이적(transductive)이다. 원래 테스트 공여자 분할을 사용해도 통합 모델에 대한 독립 일반화 평가는 아니다.",
        "- 순열 iLISI 기준은 패널 구성과 이웃 커널에 조건부인 기술적 기준이다. 유의성 검정의 p값이나 신뢰구간이 아니다.",
        "- 세포 유형·진단 신호 보존과 배치 혼합을 함께 해석하며, 어떤 평가 지표로도 통합 모델을 재학습하거나 선택하지 않았다.", ""]
    (output / "report.md").write_text("\n".join(lines))


def run(args):
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import normalize
    from threadpoolctl import threadpool_limits
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame = validate_metadata(pd.read_csv(args.panel_metadata, sep="\t", keep_default_na=False))
    embeddings, evidence = {}, {}
    for method, path in (("PCA30", args.before_embeddings), ("SysVI30", args.after_embeddings)):
        embeddings[method], evidence[method] = load_embedding(path, frame, args.embedding_layout)
    protocol = {"schema_version": 1, "code_sha256": sha(__file__),
        "panel_metadata": {**identity(args.panel_metadata), "sha256": sha(args.panel_metadata)},
        "embedding_inputs": evidence, "settings": {key: str(value) if isinstance(value, Path) else value
                                                   for key, value in vars(args).items()}}
    if args.reference_class_support:
        protocol["reference_class_support"] = {**identity(args.reference_class_support),
                                                "sha256": sha(args.reference_class_support)}
    protocol_path = output / "evaluation_protocol.json"
    if protocol_path.exists():
        require(json.loads(protocol_path.read_text()) == protocol, "Evaluation inputs/settings changed; use a new output directory")
    else:
        save_json(protocol_path, protocol)
    normalized = {name: normalize(values, norm="l2") for name, values in embeddings.items()}
    mixing, per_cell, support, biology, probes, diagnoses, class_support, type_predictions = [], [], [], [], [], [], [], []
    with threadpool_limits(limits=args.threads):
        for method, z in normalized.items():
            progress("evaluate_embedding", method=method, cells=len(frame))
            rows, scores, coverage = evaluate_mixing(method, z, frame, args)
            mixing.append(rows); per_cell.append(scores); support.append(coverage)
            result, guesses, asw_rows = evaluate_biology(method, z, frame, args)
            biology.append(result)
            np.save(output / f"cell_type_asw_master_rows_{method}.npy", asw_rows, allow_pickle=False)
            if len(guesses):
                type_predictions.append(guesses)
            clinical, prediction, counts = diagnosis_probe(method, embeddings[method], frame, args)
            probes.append(clinical)
            diagnoses.append(prediction)
            class_support.append(counts.assign(method=method))
        setup_plotting()
        umap = plot_umaps(normalized, frame, output, args)
    rows = pd.concat(mixing, ignore_index=True)
    rows.to_csv(output / "mixing_strata.tsv", sep="\t", index=False)
    pd.concat(support, ignore_index=True).to_csv(output / "mixing_support.tsv", sep="\t", index=False)
    pd.concat(per_cell, ignore_index=True).to_csv(output / "mixing_cell_scores.tsv.gz", sep="\t", index=False)
    pd.DataFrame(biology).to_csv(output / "biology_metrics.tsv", sep="\t", index=False)
    pd.concat(diagnoses, ignore_index=True).to_csv(output / "diagnosis_donor_predictions.tsv", sep="\t", index=False)
    pd.concat(class_support, ignore_index=True).to_csv(output / "diagnosis_class_support.tsv", sep="\t", index=False)
    if type_predictions:
        pd.concat(type_predictions, ignore_index=True).to_csv(output / "cell_type_knn_predictions.tsv.gz", sep="\t", index=False)
    summary = clean({"complete": True, "completed_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "panel": {"cells": len(frame), "studies": frame.study_id.nunique(), "datasets": frame.dataset.nunique(),
                  "known_donors": frame.loc[known(frame.donor_id), "donor_id"].nunique(),
                  "unknown_cell_type_cells": int((~known(frame.broad_cell_type)).sum()),
                  "unknown_region_cells": int((~known(frame.coarse_region)).sum()),
                  "unknown_donor_cells": int((~known(frame.donor_id)).sum())},
        "integration_scope": "all-cell transductive integration; test donors included in the unsupervised integration",
        "evaluation_scope": "same fixed maximum-100k panel; metric-specific common-support subsets; not all-cell estimates",
        "mixing": summarize_mixing(rows), "biology": biology, "diagnosis_probe": probes, "umap": umap,
        "metric_geometry": "L2-normalized 30D Euclidean for LISI/kNN/ASW; cosine for UMAP; raw30D/train-only-scaled donor means for probe",
        "mixing_aggregation": "equal supported type/region strata; within each stratum equal batches and equal known donors; unknown donors retain per-cell weights",
        "ilisi_null": "Fixed-neighbor Gaussian weights, study/dataset labels permuted within each supported stratum; ratio is not clamped and is not a p-value",
        "original_sources_modified": False, "RNA_matrix_read": False})
    pd.DataFrame(summary["mixing"]).to_csv(output / "mixing_summary.tsv", sep="\t", index=False)
    save_json(output / "summary.json", summary)
    write_report(output, summary)
    artifacts = {str(path.relative_to(output)): sha(path) for path in output.rglob("*")
                 if path.is_file() and path.name != "evaluation_verification.json" and not path.name.endswith(".partial")}
    verification = {"complete": True, "same_panel_both_methods": True, "source_inputs_unchanged": all(identity(path) == {
        key: value for key, value in evidence[name].items() if key in ["path", "bytes", "mtime_ns", "inode"]}
        for name, path in (("PCA30", args.before_embeddings), ("SysVI30", args.after_embeddings))),
        "panel_cells": len(frame), "RNA_matrix_read": False, "artifacts_sha256": artifacts,
        "completed_KST": summary["completed_KST"]}
    require(verification["source_inputs_unchanged"], "An embedding input changed during evaluation")
    save_json(output / "evaluation_verification.json", verification)
    progress("complete", panel_cells=len(frame), output=str(output))
    return summary


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--panel-metadata", type=Path, required=True)
    value.add_argument("--before-embeddings", type=Path, required=True)
    value.add_argument("--after-embeddings", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    value.add_argument("--reference-class-support", type=Path,
                       help="Original v0 class_support.json; report all original classes and missing panel donors")
    value.add_argument("--embedding-layout", choices=("auto", "panel", "master"), default="auto")
    value.add_argument("--seed", type=int, default=20261202)
    value.add_argument("--threads", type=int, default=4)
    value.add_argument("--knn-k", type=int, default=15)
    value.add_argument("--perplexity", type=int, default=30)
    value.add_argument("--lisi-permutations", type=int, default=20)
    value.add_argument("--minimum-batch-cells", type=int, default=30)
    value.add_argument("--batch-asw-max-cells", type=int, default=1500)
    value.add_argument("--cell-type-asw-max-cells", type=int, default=5000)
    value.add_argument("--umap-max-cells", type=int, default=12000)
    value.add_argument("--probe-minimum-cells", type=int, default=3)
    value.add_argument("--skip-diagnosis-stratified-mixing", action="store_true")
    return value


def main(argv=None):
    args = parser().parse_args(argv)
    require(args.threads >= 1 and args.knn_k >= 1 and args.perplexity > 1,
            "threads/knn/perplexity must be positive")
    require(args.lisi_permutations >= 1 and args.minimum_batch_cells >= 2,
            "Invalid LISI null/support configuration")
    require(4 <= args.umap_max_cells <= 12000 and args.batch_asw_max_cells >= 4
            and args.cell_type_asw_max_cells >= 4 and args.probe_minimum_cells >= 1,
            "Invalid subsample settings")
    run(args)


if __name__ == "__main__":
    main()
