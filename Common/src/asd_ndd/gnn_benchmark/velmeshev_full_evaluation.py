"""Full-Velmeshev P2 evaluation with explicit ragged donor/type eligibility.

Original cell order and all17 annotations remain in every encoder output. Only
predeclared >=20-cell donor/type strata enter donor diagnosis and C3/C4. New raw
large audit tables are losslessly gzipped; frozen Perez code is never edited.
"""
from __future__ import annotations

import importlib.util
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from threadpoolctl import threadpool_limits

from .data import load_dataset, sha256_file, write_json
from .evaluation import (_draw_figures, _finite_json, descriptive_distributions,
                         donor_centroids, evaluate_primary)
from asd_ndd.metrics.neighborhood import knn_purity, batch_asw

from .velmeshev_full_data import load_full_velmeshev, support_tables

from .evaluation import _predict

PROTOCOL = "velmeshev_all_regions_supported128_v1"
EXPECTED_CELLS = 99634
EXPECTED_CONTEXTS = {"ACC", "PFC"}

class _SparseRowView:
    def __init__(self, matrix, rows):
        self.matrix, self.rows = matrix, np.asarray(rows, np.int64)
        self.shape = (len(self.rows), matrix.shape[1])

    def getrow(self, row):
        return self.matrix.getrow(int(self.rows[int(row)]))

    def __getitem__(self, item):
        if isinstance(item, tuple):
            rows, columns = item
            return self.matrix[self.rows[rows]][:, columns]
        return self.matrix[self.rows[item]]

class _FullIndexAdapter:
    def __init__(self, adapter, source_rows):
        self.adapter, self.source_rows = adapter, np.asarray(source_rows, np.int64)

    def reencode(self, query_index, count_row, normalization="library_fixed", force=False):
        return self.adapter.reencode(int(self.source_rows[int(query_index)]), count_row, normalization, force=force)

def load_full(prepared, matrices=False):
    data = load_full_velmeshev(prepared, counts=matrices)
    obs = data["obs"]
    if len(obs) != 99634 or obs.donor_id.nunique() != 31 or obs.cell_type.nunique() != 17 or set(obs.context) != {"ACC", "PFC"}:
        raise ValueError("Full-Velmeshev requires every original cell, person, region and annotation.")
    return data


def supported_types(data, context="all"):
    table = pd.read_csv(Path(data["root"]) / "diagnosis_type_eligibility.tsv", sep="\t", dtype={"context": str})
    return table.loc[table.context.eq(str(context)) & table.eligible_for_diagnosis, "cell_type"].astype(str).tolist()


def eligibility_table(data):
    return pd.read_csv(Path(data["root"]) / "diagnosis_eligibility.tsv", sep="\t", dtype={"context": str, "donor_id": str})


def diagnosis_indices(data, context="all"):
    obs = data["obs"]
    part = obs if context == "all" else obs.loc[obs.context.eq(context)]
    counts = part.groupby(["donor_id", "cell_type"], observed=True).size()
    eligible = set(counts.index[counts.ge(20)])
    supported = set(supported_types(data, context))
    mask = np.asarray([(str(d), str(t)) in eligible and str(t) in supported for d, t in zip(obs.donor_id, obs.cell_type)])
    if context != "all": mask &= obs.context.eq(context).to_numpy()
    return np.flatnonzero(mask)


def _subset(data, indices):
    indices = np.asarray(indices, np.int64)
    view = dict(data)
    view["obs"] = data["obs"].iloc[indices].reset_index(drop=True).copy()
    view["counts"] = _SparseRowView(data["counts"], indices)
    for name in ["library_sizes", "source_rows"]: view[name] = data[name][indices]
    view["manifest"] = {**data["manifest"], "cells": len(indices), "cell_types": sorted(view["obs"].cell_type.unique())}
    return view


def _save_table(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    compression = {"method": "gzip", "mtime": 0} if path.name.endswith(".gz") else None
    frame.to_csv(temporary, sep="\t", index=False, compression=compression)
    temporary.replace(path)


def evaluate_primary_ragged(z, obs, splits, seed=20261111):
    groups, values = donor_centroids(z, obs)
    scores, predictions, axes, directions = [], [], [], []
    qc = obs.groupby(["donor_id", "cell_type"], observed=True)[["log1p_total_counts", "log1p_n_genes"]].mean()
    batch = pd.get_dummies(obs[["batch_capture", "batch_sequencing"]].astype(str), dtype=float)
    batch["donor_id"] = obs.donor_id.to_numpy(); batch["cell_type"] = obs.cell_type.to_numpy()
    batch_means = batch.groupby(["donor_id", "cell_type"], observed=True).mean()
    for split in splits:
        for typ in sorted(set(obs.cell_type)):
            keep = groups.cell_type.eq(typ).to_numpy()
            local, embeddings = groups.loc[keep].reset_index(drop=True), values[keep]
            train = local.donor_id.isin(split["train"]).to_numpy()
            test = local.donor_id.isin(split["test"]).to_numpy()
            if not train.any() or not test.any() or (train & test).any():
                raise ValueError("Invalid train/test donor partition.")
            # Donor/type support is predeclared at >=20 cells. The eligible
            # donor union is a subset of the global donor split, never padded.
            if not set(local.donor_id).issubset(set(split["train"]) | set(split["test"])):
                raise ValueError("An eligible donor escaped the predeclared split.")
            y = local.y.to_numpy(int)
            if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
                raise ValueError("Both conditions are required in each primary train/test split.")
            index = pd.MultiIndex.from_frame(local[["donor_id", "cell_type"]])
            candidates = {"embedding": embeddings, "qc_only": qc.loc[index].to_numpy(),
                          "batch_only": batch_means.loc[index].to_numpy()}
            for predictor, features in candidates.items():
                probability = _predict(features, y, train, test, seed)
                scores.append({"split": split["id"], "cell_type": typ, "predictor": predictor,
                               "auroc": float(roc_auc_score(y[test], probability)),
                               "balanced_accuracy": float(balanced_accuracy_score(y[test], probability >= .5)),
                               "train_groups": int(train.sum()), "test_groups": int(test.sum())})
                for donor, actual, p in zip(local.loc[test, "donor_id"], y[test], probability):
                    predictions.append({"split": split["id"], "cell_type": typ, "predictor": predictor,
                                        "donor_id": donor, "y": int(actual), "probability": float(p)})
            control = embeddings[train & (y == 0)].mean(0)
            disease = embeddings[train & (y == 1)].mean(0)
            axis = disease - control
            squared = float(axis @ axis)
            midpoint = .5 * (control + disease)
            axis_score = ((embeddings[test] - midpoint) @ axis / squared if squared > 1e-20
                          else np.full(test.sum(), np.nan))
            axes.append({"split": split["id"], "cell_type": typ, "axis_norm": float(np.sqrt(squared)),
                         "heldout_axis_auroc": float(roc_auc_score(y[test], axis_score)) if np.isfinite(axis_score).all() else np.nan,
                         "status": "computed" if squared > 1e-20 else "axis_undefined"})
            # Donor halves use the same random assignments for every model.
            rng = np.random.default_rng(seed)
            pos, neg = np.flatnonzero(train & (y == 1)), np.flatnonzero(train & (y == 0))
            for repeat in range(100):
                a, b = rng.permutation(pos), rng.permutation(neg)
                a1, a2 = np.array_split(a, 2); b1, b2 = np.array_split(b, 2)
                if min(len(a1), len(a2), len(b1), len(b2)) == 0:
                    directions.append({"split": split["id"], "cell_type": typ, "repeat": repeat,
                                       "cosine": np.nan, "status": "not_estimable",
                                       "reason": "fewer_than_two_training_donors_in_a_condition"})
                    continue
                first = embeddings[a1].mean(0) - embeddings[b1].mean(0)
                second = embeddings[a2].mean(0) - embeddings[b2].mean(0)
                denominator = np.linalg.norm(first) * np.linalg.norm(second)
                directions.append({"split": split["id"], "cell_type": typ, "repeat": repeat,
                                   "cosine": float(first @ second / denominator) if denominator > 1e-20 else np.nan,
                                   "status": "computed" if denominator > 1e-20 else "not_estimable",
                                   "reason": "" if denominator > 1e-20 else "undefined_zero_norm_split_half_axis"})
    return pd.DataFrame(scores), pd.DataFrame(predictions), pd.DataFrame(axes), pd.DataFrame(directions)

def evaluate_main(embedding, prepared, output, split_id=None, model="unknown", seed=20261111):
    data = load_full(prepared)
    z = np.asarray(np.load(embedding) if isinstance(embedding, (str, Path)) else embedding, np.float32)
    if z.ndim != 2 or len(z) != EXPECTED_CELLS or not np.isfinite(z).all():
        raise ValueError("Embedding must be finite and retain the complete source row order.")
    if np.max(z.std(axis=0, dtype=np.float64)) <= 1e-12:
        raise ValueError("Constant encoder representation.")
    out = Path(output)
    for name in ["tables", "metrics", "figures"]:
        (out / name).mkdir(parents=True, exist_ok=True)
    splits = [s for s in data["splits"] if split_id is None or s["id"] == split_id]
    if not splits:
        raise ValueError("Unknown line split.")
    score_frames, prediction_frames, axis_frames, direction_frames = [], [], [], []
    for context in ["all", "ACC", "PFC"]:
        types = supported_types(data, context)
        indices = diagnosis_indices(data, context)
        scores, predictions, axes, directions = evaluate_primary_ragged(
            z[indices], data["obs"].iloc[indices].reset_index(drop=True), splits, seed)
        for frame in [scores, predictions, axes, directions]:
            frame["context"] = context
        score_frames.append(scores); prediction_frames.append(predictions)
        axis_frames.append(axes); direction_frames.append(directions)
    scores = pd.concat(score_frames, ignore_index=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    axes = pd.concat(axis_frames, ignore_index=True)
    directions = pd.concat(direction_frames, ignore_index=True)
    obs = data["obs"]
    purity, panel = knn_purity(z, obs, "context", seed=seed)
    batches = batch_asw(z, obs, "context", seed=seed)
    distributions = []
    for context in ["all", "ACC", "PFC"]:
        mask = np.zeros(len(obs), bool)
        mask[diagnosis_indices(data, context)] = True
        part = obs.loc[mask].reset_index(drop=True)
        support = part.groupby("cell_type", observed=True).condition.nunique()
        valid = part.cell_type.isin(support.index[support.eq(2)]).to_numpy()
        frame = descriptive_distributions(z[mask][valid], part.loc[valid].reset_index(drop=True), seed=seed)
        unavailable = [{"cell_type": str(typ), "metric": metric, "value": np.nan,
                        "status": "not_estimable", "reason": "one_condition_only_in_this_region",
                        "p": np.nan, "p_status": "not_computed"}
                       for typ in support.index[support.lt(2)]
                       for metric in ["energy", "mmd", "sliced_wasserstein"]]
        unavailable.extend({"cell_type": str(typ), "metric": metric, "value": np.nan,
                            "status": "not_estimable", "reason": "outside_fixed_region_donor_type_support",
                            "p": np.nan, "p_status": "not_computed"}
                           for typ in sorted(set(obs.cell_type) - set(part.cell_type))
                           for metric in ["energy", "mmd", "sliced_wasserstein"])
        if unavailable:
            frame = pd.concat([frame, pd.DataFrame(unavailable)], ignore_index=True)
        frame["context"] = context
        distributions.append(frame)
    distributions = pd.concat(distributions, ignore_index=True)
    for name, frame in [
            ("within_split_metrics", scores.loc[scores.context.eq("all")]),
            ("donor_predictions", predictions.loc[predictions.context.eq("all")]),
            ("per_region_metrics", scores.loc[~scores.context.eq("all")]),
            ("per_region_predictions", predictions.loc[~predictions.context.eq("all")]),
            ("disease_axes", axes), ("split_half_directions", directions),
            ("knn_purity", purity), ("batch_asw", batches),
            ("distribution_distances", distributions), ("diagnosis_eligibility", eligibility_table(data))]:
        _save_table(frame, out / "tables" / (name + ".tsv"))
    np.save(out / "tables/knn_reference_panel.npy", panel)
    main = scores.loc[scores.context.eq("all") & scores.predictor.eq("embedding")]
    expected = len(splits) * len(supported_types(data))
    if len(main) != expected or not np.isfinite(main.auroc).all():
        raise ValueError("Primary diagnosis denominator changed or is incomplete.")
    by_context = {}
    for context in ["all", "ACC", "PFC"]:
        part = scores.loc[scores.context.eq(context) & scores.predictor.eq("embedding")]
        by_context[context] = {"cell_types": supported_types(data, context),
                               "macro_auroc": float(part.groupby("cell_type").auroc.mean().mean()),
                               "cases": len(part)}
    result = {"status": "embedding_evaluated_perturbation_pending", "pipeline": "P2", "dataset": "velmeshev",
              "model": model, "seed": seed, "split_id": split_id, "evaluation_protocol": PROTOCOL,
              "cells": len(obs), "cell_types_retained": sorted(set(obs.cell_type)),
              "diagnosis_cell_types": supported_types(data), "excluded_diagnosis_types": sorted(set(obs.cell_type)-set(supported_types(data))),
              "contexts": ["ACC", "PFC"], "splits": len(splits), "embedding_dimension": z.shape[1],
              "macro_auroc": float(main.groupby("cell_type").auroc.mean().mean()),
              "macro_balanced_accuracy": float(main.groupby("cell_type").balanced_accuracy.mean().mean()),
              "knn_purity_k30": float(purity.loc[purity.k.eq(30)].groupby(["context", "cell_type"]).purity.mean().mean()),
              "by_context": by_context,
              "split_half_direction_status_counts": directions.status.value_counts().to_dict(),
              "primary_aggregation": "pooled_all_regions_eligible_donor_type_cell_mean; within_split_mean_then_equal_fixed_primary_types",
              "fitting_scope": "full_cohort_expression_transductive_diagnosis_label_holdout",
              "diagnosis_CI": None, "diagnosis_CI_status": "aggregate_frozen_donor_bootstrap_deferred;ragged_support_requires_fixed_denominator",
              "permutation_p": None, "permutation_status": "conditional_heldout_association_tests_in_prespecified_external_followup;not_full_encoder_pipeline_null",
              "source_embedding_sha256": sha256_file(embedding) if isinstance(embedding, (str, Path)) else None,
              "prepared_manifest_sha256": sha256_file(Path(prepared) / "manifest.json"),
              "evaluator_sha256": sha256_file(Path(__file__))}
    result["evaluation_runtime"] = {"python": sys.executable,
                                    **{name: importlib.metadata.version(name) for name in ["numpy", "scipy", "scikit-learn", "pandas"]}}
    _draw_figures(z, obs, main.assign(predictor="embedding"), purity, out / "figures")
    write_json(out / "metrics/evaluation.json", _finite_json(result))
    return result

def evaluate_input_changes(adapter, embedding, prepared, output, split_id=None, seed=20261111,
                           query_cap=2, controls=20):
    """Keep the legacy scientific recipe; adapt only its complete-type row view."""
    from . import velmeshev_full_perturbation as perturbation
    data = getattr(adapter, "data", None)
    if data is None:
        data = load_full(prepared, matrices=True)
    if len(data["obs"]) != EXPECTED_CELLS or data["obs"].cell_type.nunique() != 17:
        raise ValueError("Input adapter does not own the full Velmeshev cohort.")
    data["obs"]["context"] = data["obs"].context.astype(str)
    indices = diagnosis_indices(data)
    view = _subset(data, indices)
    z = np.load(embedding) if isinstance(embedding, (str, Path)) else np.asarray(embedding)
    name = "asd_ndd.gnn_benchmark._velmeshev_full_perturbation_private"
    spec = importlib.util.spec_from_file_location(name, Path(perturbation.__file__))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.load_dataset = lambda _: view
    module.EVALUATION_PROTOCOL = PROTOCOL
    # Cache changed-input forward calls durably so a restarted evaluation can
    # reconstruct its tables without repeating completed encoder work.  Forced
    # no-op calls always bypass the cache and still measure real numerical noise.
    cache_path = Path(output) / "metrics/perturbation_forward_cache.sqlite3"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = sqlite3.connect(cache_path)
    cache.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    cache.execute("CREATE TABLE IF NOT EXISTS predictions (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
    import inspect
    adapter_source = inspect.getsourcefile(type(adapter))
    embedding_digest = sha256_file(embedding) if isinstance(embedding, (str, Path)) else hashlib.sha256(np.asarray(embedding).tobytes()).hexdigest()
    identity = json.dumps({"protocol": PROTOCOL, "embedding": embedding_digest,
                           "prepared": sha256_file(Path(prepared) / "manifest.json"),
                           "legacy_math": sha256_file(Path(perturbation.__file__)),
                           "evaluator": sha256_file(Path(__file__)),
                           "adapter_source": sha256_file(adapter_source) if adapter_source else None,
                           "split": split_id, "seed": seed}, sort_keys=True)
    existing = cache.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
    if existing is not None and existing[0] != identity:
        cache.close(); raise ValueError("Perturbation forward cache belongs to a different frozen run.")
    cache.execute("INSERT OR IGNORE INTO metadata VALUES ('identity',?)", (identity,)); cache.commit()
    original_call = module._call
    counters = {"cache_hits": 0, "new_encoder_calls": 0, "forced_noop_calls": 0}
    def durable_call(local_adapter, query, row, normalization, force=False):
        if force:
            counters["forced_noop_calls"] += 1
            return original_call(local_adapter, query, row, normalization, force=True)
        digest = hashlib.sha256(str((int(query), normalization)).encode() + row.indices.tobytes() + row.data.tobytes()).hexdigest()
        stored = cache.execute("SELECT value FROM predictions WHERE key=?", (digest,)).fetchone()
        if stored is not None:
            counters["cache_hits"] += 1
            blob = stored[0]
            if blob[:1] == b"F": return np.frombuffer(blob[1:], np.float32).astype(np.float64)
            if blob[:1] == b"D": return np.frombuffer(blob[1:], np.float64).copy()
            raise ValueError("Unknown exact forward-cache dtype tag.")
        value = np.asarray(original_call(local_adapter, query, row, normalization), np.float64)
        single = value.astype(np.float32)
        payload = b"F" + single.tobytes() if np.array_equal(single.astype(np.float64), value) else b"D" + value.tobytes()
        cache.execute("INSERT OR REPLACE INTO predictions VALUES (?,?)", (digest, payload))
        counters["new_encoder_calls"] += 1
        if counters["new_encoder_calls"] % 50 == 0:
            cache.commit()
        return value
    module._call = durable_call
    try:
        result = module.evaluate_perturbations(
            _FullIndexAdapter(adapter, indices), z[indices], prepared, output,
            split_id=split_id, query_cap=query_cap, matched_controls=controls, seed=seed)
    finally:
        cache.commit(); cache.close()
    for path in (p for p in (Path(output) / "tables").glob("*.tsv*") if p.name.endswith((".tsv", ".tsv.gz"))):
        if not path.name.startswith(("c3_", "c4_", "perturbation_noop")):
            continue
        try:
            frame = pd.read_csv(path, sep="\t")
        except pd.errors.EmptyDataError:
            continue
        if "query_index" in frame:
            frame["supported_view_query_index"] = frame.query_index
            frame["query_index"] = indices[frame.query_index.to_numpy(int)]
            frame["query_cell_id"] = data["obs"].iloc[frame.query_index.to_numpy(int)].cell_id.to_numpy()
            frame["query_region"] = data["obs"].iloc[frame.query_index.to_numpy(int)].context.to_numpy()
            _save_table(frame, path)
    result.update({"evaluation_protocol": PROTOCOL, "source_cells_retained_in_encoder": len(data["obs"]),
                   "query_cell_types": supported_types(data), "query_contexts": ["ACC", "PFC"],
                   "query_sampling": "pooled_all_regions_eligible_donor_by_type_stable_seed_query_cap_two",
                   "query_eligibility": "all_registered_types;only_donor_type_groups_with_at_least20_pooled_cells;missing_groups_explicit_in_eligibility_tables;all_source_cells_remain_in_encoder",
                   "legacy_perturbation_source_sha256": sha256_file(Path(perturbation.__file__)),
                   "durable_forward_cache": {"path": str(cache_path), **counters,
                                              "forced_noop_uses_real_forward": True},
                   "index_mapping": "table query_index is full prepared source row; supported_view_query_index retained"})
    result["full_wrapper_complete"] = True
    result["source_embedding_sha256"] = embedding_digest
    result["remapped_table_sha256"] = {p.name: sha256_file(p) for p in (Path(output) / "tables").glob("*.tsv*")
                                       if p.name.endswith((".tsv", ".tsv.gz"))
                                       if p.name.startswith(("c3_", "c4_", "perturbation_noop"))}
    write_json(Path(output) / "metrics/perturbation.json", _finite_json(result))
    return result

def evaluate_extras(z, data, output, splits, seed):
    """The two requested diagnostics, with unchanged encoders and train-only probes."""
    from .extra_cell_type import (fixed_sample_panel, split_panel, knn_query_metrics,
                                  cell_type_predictions, summarize_classifier, summarize_knn)
    from . import extra_covariates
    root = Path(output)
    for name in ["01_cell_type_preservation", "02_covariate_increment"]:
        (root / name / "tables").mkdir(parents=True, exist_ok=True)
    # All17 registered pooled types; only >=20-cell donor/type strata enter
    # diagnosis-related views. Every original cell remains in source outputs.
    indices = diagnosis_indices(data)
    obs = data["obs"].iloc[indices].reset_index(drop=True)
    local_z = np.asarray(z[indices])
    panel = fixed_sample_panel(obs, "velmeshev_all_regions")
    tables, classifier, fitting, fold_knn, fold_classifier, confusions = [], [], [], [], [], []
    for split in splits:
        reference, query = split_panel(panel, split)
        knn = knn_query_metrics(local_z, reference, query)
        predictions, fit = cell_type_predictions(local_z, reference, query)
        _, _, kfold = summarize_knn(knn)
        cfold, _, _, confusion = summarize_classifier(predictions, supported_types(data))
        for frame in [knn, predictions, fit, kfold, cfold, confusion]:
            frame["split"] = split["id"]
        tables.append(knn); classifier.append(predictions); fitting.append(fit)
        fold_knn.append(kfold); fold_classifier.append(cfold); confusions.append(confusion)
    for name, frames in [("knn_queries", tables), ("cell_type_predictions", classifier),
                         ("fitting", fitting), ("knn_fold_metrics", fold_knn),
                         ("classifier_fold_metrics", fold_classifier), ("confusion", confusions)]:
        _save_table(pd.concat(frames, ignore_index=True), root / "01_cell_type_preservation/tables" / (name + (".tsv.gz" if name in {"knn_queries", "cell_type_predictions"} else ".tsv")))
    _save_table(panel.assign(source_cell_index=indices[panel.cell_index.to_numpy(int)]),
                root / "01_cell_type_preservation/tables/panel.tsv.gz")
    # Reuse the original covariate design in a private module, adding the
    # predeclared region-composition field because ACC/PFC are pooled.
    name = "asd_ndd.gnn_benchmark._velmeshev_full_covariates_private"
    import types as python_types
    import ast
    source = Path(extra_covariates.__file__).read_text()
    # RIN is a tissue/sample property and legitimately differs between regions
    # for nine people. Age/sex/PMI remain strict personal metadata. Numeric RIN
    # is pooled with exactly the same cell weights as donor/type embeddings.
    original = 'for field in ["age", "pmi_hours", "rin", "sex"]:'
    if source.count(original) != 1: raise ValueError("Covariate source contract changed.")
    source = source.replace(original, 'for field in ["age", "pmi_hours", "sex"]:')
    module = python_types.ModuleType(name); module.__package__ = "asd_ndd.gnn_benchmark"
    module.__file__ = str(Path(extra_covariates.__file__))
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    sample_rin = obs.groupby("sample_id", observed=True).rin.nunique(dropna=True)
    if sample_rin.gt(1).any(): raise ValueError("Contradictory within-sample RIN metadata.")
    _save_table(obs[["donor_id", "sample_id", "context", "rin"]].drop_duplicates(),
                root / "02_covariate_increment/tables/RIN_sample_scope.tsv")
    module.BATCH_FIELDS = tuple(extra_covariates.BATCH_FIELDS) + ("context",)
    profiles, schema, diagnostics = module.metadata_profiles({"dataset": "velmeshev", "obs": obs})
    groups, vectors = donor_centroids(local_z, obs)
    scores, predictions, designs, reference_checks = [], [], [], []
    main_reference = pd.read_csv(root.parent / "evaluation/tables/donor_predictions.tsv", sep="\t", dtype={"donor_id": str})
    for split in splits:
        for typ in supported_types(data):
            select = groups.cell_type.eq(typ).to_numpy()
            meta, x = groups.loc[select].reset_index(drop=True), vectors[select]
            train = meta.donor_id.isin(split["train"]).to_numpy(); test = meta.donor_id.isin(split["test"]).to_numpy()
            parts = [profiles[str(d), typ] for d in meta.donor_id]
            design = module.CovariateDesign(schema).fit([p for p, use in zip(parts, train) if use])
            cov, audit = design.transform(parts)
            for predictor, value in [("covariates_only", cov), ("embedding_only", x),
                                      ("covariates_plus_embedding", np.c_[cov, x])]:
                probability, fit, _ = module.fit_lr(value[train], value[test], meta.y.to_numpy(int)[train], seed)
                if predictor == "embedding_only":
                    saved = main_reference.loc[main_reference.split.eq(split["id"]) &
                                               main_reference.cell_type.eq(typ) &
                                               main_reference.predictor.eq("embedding")].set_index("donor_id")
                    expected = saved.loc[meta.loc[test].donor_id, "probability"].to_numpy()
                    error = float(np.max(np.abs(expected - probability)))
                    if error > 1e-12:
                        raise ValueError("Extra2 embedding-only probe differs from the primary frozen probe.")
                    reference_checks.append({"split": split["id"], "cell_type": typ,
                                             "max_probability_error": error, "passed": True})
                scores.append({"split": split["id"], "cell_type": typ, "predictor": predictor,
                               "auroc": roc_auc_score(meta.y.to_numpy()[test], probability),
                               "balanced_accuracy": balanced_accuracy_score(meta.y.to_numpy()[test], probability >= .5)})
                predictions.extend({"split": split["id"], "cell_type": typ, "predictor": predictor,
                                    "donor_id": donor, "y": int(y), "probability": float(p)}
                                   for donor, y, p in zip(meta.loc[test].donor_id, meta.loc[test].y, probability))
                designs.append({"split": split["id"], "cell_type": typ, "predictor": predictor,
                                **fit, "feature_names": json.dumps(design.feature_names),
                                "test_unknown_diagnostics": json.dumps([a for a in audit if bool(test[a["row"]])])})
    extra2 = root / "02_covariate_increment/tables"
    for name, frame in [("within_split_metrics", pd.DataFrame(scores)),
                        ("donor_predictions", pd.DataFrame(predictions)), ("fitting", pd.DataFrame(designs))]:
        _save_table(frame, extra2 / (name + (".tsv.gz" if name in {"knn_queries", "cell_type_predictions"} else ".tsv")))
    for name, records in diagnostics.items():
        _save_table(pd.DataFrame(records), extra2 / (name + (".tsv.gz" if name in {"knn_queries", "cell_type_predictions"} else ".tsv")))
    _save_table(pd.DataFrame(reference_checks), extra2 / "reference_validation.tsv")
    status = {"status": "complete", "source_cells": len(data["obs"]), "fixed_types": supported_types(data),
              "scope": "pooled_all_regions_fixed_primary_types_ragged_eligible_donor_groups", "splits": [s["id"] for s in splits],
              "extra_1": "condition-specific neighbor pools and downstream cell-type LR; known condition",
              "extra_2": "train-only numeric imputation/category vocabulary/scaling;age+sex+PMI+sample_RIN_mean+QC+batch+region_fractions",
              "CI": None, "CI_status": "aggregate_frozen_prediction_donor_CI_deferred;no_cell_or_seed_pseudoreplication",
              "RIN_scope": "constant_per_original_source_sample;cell_weighted_donor_type_mean_plus_region_fractions",
              "embedding_only_primary_probability_max_error": max((v["max_probability_error"] for v in reference_checks), default=0.),
              "legacy_math_reused": [sha256_file(Path(extra_covariates.__file__))]}
    write_json(root / "validation.json", status)
    return status

class PCAFullPredictor:
    def __init__(self, prepared, output):
        from .velmeshev_full_data import load_full_velmeshev
        self.data = load_full_velmeshev(prepared, counts=True)
        self.output = Path(output)
        with np.load(self.output / "pca_projection.npz") as archive:
            self.mean = archive["mean"]; self.components = archive["components"]
        self.baseline = np.load(self.output / "embedding.npy", mmap_mode="r")

    def reencode(self, query_index, count_row, normalization="library_fixed", force=False):
        from .data import transform_common_count_row
        x = transform_common_count_row(self.data, int(query_index), count_row, normalization, hvg=False)
        value = x[self.data["execution_gene_indices"]]
        return ((value.astype(np.float64) - self.mean) @ self.components.T).astype(np.float32)

def prepare_pca_reference(prepared, output, seed=20261111):
    from .velmeshev_full_data import load_full_velmeshev
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    data = load_full_velmeshev(prepared, counts=False)
    artifact_names = ["embedding.npy", "pca_projection.npz"]
    manifest_path = out / "manifest.json"
    prior = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    ready = prior.get("pca_artifacts_complete") is True and all((out / name).exists() for name in artifact_names)
    if ready:
        if prior.get("source_manifest_sha256") != sha256_file(Path(prepared) / "manifest.json"):
            raise ValueError("PCA reference was prepared on a different source cohort.")
        for name in artifact_names:
            if prior.get("artifact_sha256", {}).get(name) != sha256_file(out / name):
                raise ValueError("PCA reference artifact changed after completion.")
    if not ready:
        # On this host the SciPy/OpenBLAS LU in randomized_range_finder can
        # SIGSEGV with the bounded multi-thread setting.  One BLAS thread keeps
        # the same randomized-PCA algorithm/seed and passed the full-size fit.
        with threadpool_limits(limits=1):
            pca = PCA(n_components=50, svd_solver="randomized", random_state=seed)
            pca.fit(np.asarray(data["x"], np.float64))
            z = pca.transform(np.asarray(data["x"], np.float64)).astype(np.float32)
        temporary = out / "embedding.npy.tmp"
        with temporary.open("wb") as stream: np.save(stream, z)
        temporary.replace(out / "embedding.npy")
        temporary = out / "pca_projection.npz.tmp"
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, mean=pca.mean_, components=pca.components_)
        temporary.replace(out / "pca_projection.npz")
        write_json(out / "manifest.json", {"status": "completed", "pipeline": "P2", "dataset": "velmeshev",
                   "model": "pca50", "seed": seed, "split_id": None, "cells": len(z),
                   "prepared": str(Path(prepared).resolve()), "reference_kind": "fixed_full_cohort_label_free_PCA50",
                   "cpu_canonical_embedding": True, "completed_updates": 0,
                   "pca_artifacts_complete": True,
                   "pca_solver": "randomized", "pca_blas_threads": 1,
                   "numerical_backend_note": "single-thread LU avoids observed multi-thread SciPy/OpenBLAS SIGSEGV; same randomized PCA formula/seed",
                   "runtime": {"python": sys.executable, **{name: importlib.metadata.version(name) for name in ["numpy", "scipy", "scikit-learn"]}},
                   "artifact_sha256": {name: sha256_file(out / name) for name in artifact_names},
                   "source_manifest_sha256": sha256_file(Path(prepared) / "manifest.json")})
    return PCAFullPredictor(prepared, out)

def evaluate_run(run_dir, prepared=None, query_cap=2, controls=20, extras=True, pca_reference=False):
    out = Path(run_dir)
    manifest = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
    prepared = Path(prepared or manifest["prepared"])
    if pca_reference:
        adapter = prepare_pca_reference(prepared, out)
        manifest = json.loads((out / "manifest.json").read_text())
    else:
        if manifest.get("status") not in {"completed", "complete"} or int(manifest.get("completed_updates", 0)) != 3000:
            raise ValueError("Main evaluation requires all 3,000 optimizer updates.")
        if not manifest.get("cpu_canonical_embedding"):
            raise ValueError("Full-Velmeshev CPU canonical embedding is required.")
        adapter = None
    seed, split_id = int(manifest.get("seed", 20261111)), manifest.get("split_id")
    eval_dir = out / "evaluation"
    metrics_path, perturb_path = eval_dir / "metrics/evaluation.json", eval_dir / "metrics/perturbation.json"
    if metrics_path.exists():
        previous = json.loads(metrics_path.read_text())
        if (previous.get("evaluation_protocol") != PROTOCOL or previous.get("cells") != EXPECTED_CELLS
                or previous.get("source_embedding_sha256") != sha256_file(out / "embedding.npy")
                or previous.get("prepared_manifest_sha256") != sha256_file(prepared / "manifest.json")):
            raise ValueError("Existing main metrics refer to different inputs/protocol; preserve and use a new output.")
    else:
        evaluate_main(out / "embedding.npy", prepared, eval_dir, split_id, manifest["model"], seed)
    prior_perturbation = json.loads(perturb_path.read_text()) if perturb_path.exists() else {}
    perturb_ready = prior_perturbation.get("full_wrapper_complete") is True
    if perturb_ready:
        if prior_perturbation.get("source_embedding_sha256") != sha256_file(out / "embedding.npy"):
            raise ValueError("Completed perturbations refer to a different frozen embedding.")
        for name, digest in prior_perturbation.get("remapped_table_sha256", {}).items():
            if sha256_file(eval_dir / "tables" / name) != digest:
                raise ValueError("Remapped perturbation source-index table changed.")
    if not perturb_ready:
        if adapter is None:
            from gnn_p2.velmeshev_full_training import load_predictor
            adapter = load_predictor(out, prepared, device="cpu")
        evaluate_input_changes(adapter, out / "embedding.npy", prepared, eval_dir, split_id, seed, query_cap, controls)
    data = load_full(prepared)
    splits = [s for s in data["splits"] if split_id is None or s["id"] == split_id]
    extra_path = out / "extra_exp/validation.json"
    extra_ready = False
    if extras and extra_path.exists():
        prior_extra = json.loads(extra_path.read_text())
        extra_ready = (prior_extra.get("status") == "complete"
                       and prior_extra.get("source_embedding_sha256") == sha256_file(out / "embedding.npy")
                       and prior_extra.get("source_manifest_sha256") == sha256_file(prepared / "manifest.json"))
    if extras and not extra_ready:
        extra_result = evaluate_extras(np.load(out / "embedding.npy", mmap_mode="r"), data, out / "extra_exp", splits, seed)
        extra_result["source_embedding_sha256"] = sha256_file(out / "embedding.npy")
        extra_result["source_manifest_sha256"] = sha256_file(prepared / "manifest.json")
        write_json(extra_path, extra_result)
    evaluation, perturbation = json.loads(metrics_path.read_text()), json.loads(perturb_path.read_text())
    if evaluation["evaluation_protocol"] != PROTOCOL or perturbation["evaluation_protocol"] != PROTOCOL:
        raise ValueError("Full-Velmeshev evaluation protocol mismatch.")
    if perturbation.get("status") != "completed":
        raise ValueError("C3/C4 incomplete.")
    result = {"status": "complete", "pipeline": "P2", "dataset": "velmeshev", "model": manifest["model"],
              "seed": seed, "split_id": split_id, "evaluation_protocol": PROTOCOL,
              "evaluation": evaluation, "perturbation": perturbation,
              "extras_complete": extra_path.exists() if extras else False,
              "embedding_sha256": sha256_file(out / "embedding.npy"),
              "evaluator_sha256": sha256_file(Path(__file__)), "finished_at_unix": time.time()}
    write_json(out / "completion.json", result)
    return result
