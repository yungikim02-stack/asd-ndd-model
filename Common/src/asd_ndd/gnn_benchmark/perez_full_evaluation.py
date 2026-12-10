"""Full-Perez P2 evaluation without modifying the frozen 150-DIV benchmark.

Every embedding retains the original 97,412 cells.  Diagnosis comparisons use
the predeclared, complete six-line cell-type strata, while neighborhood/QC
diagnostics retain all eleven annotations.  The original C3/C4 implementation
is run in a private module with an explicit supported-type observation view;
all encoder calls are mapped back to their original frozen graph contexts.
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

PROTOCOL = "perez_all_div_supported128_v1"
EXPECTED_CELLS = 97412
EXPECTED_CONTEXTS = {"50", "100", "150"}


def load_full(prepared, matrices=False):
    prepared = Path(prepared)
    if matrices:
        data = load_dataset(prepared)
    else:
        data = {"root": prepared, "manifest": json.loads((prepared / "manifest.json").read_text()),
                "obs": pd.read_csv(prepared / "obs.tsv", sep="\t", low_memory=False, dtype={"cell_id": str, "donor_id": str, "group_id": str, "context": str}),
                "splits": json.loads((prepared / "splits.json").read_text())["splits"]}
    obs = data["obs"]
    obs["context"] = obs.context.astype(str)
    if (len(obs) != EXPECTED_CELLS or obs.donor_id.nunique() != 6
            or obs.cell_type.nunique() != 11 or set(obs.context) != EXPECTED_CONTEXTS):
        raise ValueError("Full-Perez evaluation requires all original cells, lines, types and DIVs.")
    data["dataset"] = "perez"
    return data


def supported_types(data, context="all"):
    """Freeze the same complete six-line support before looking at embeddings."""
    obs = data["obs"]
    selected = obs if str(context) == "all" else obs.loc[obs.context.eq(str(context))]
    counts = selected.groupby(["donor_id", "cell_type"], observed=True).size()
    donors = sorted(set(obs.donor_id.astype(str)))
    return [str(t) for t in sorted(set(obs.cell_type.astype(str)))
            if all(int(counts.get((d, t), 0)) >= 20 for d in donors)]


def eligibility_table(data):
    records = []
    for context in ["all", "50", "100", "150"]:
        keep = set(supported_types(data, context))
        part = data["obs"] if context == "all" else data["obs"].loc[data["obs"].context.eq(context)]
        counts = part.groupby(["donor_id", "cell_type"], observed=True).size()
        for typ in sorted(set(data["obs"].cell_type.astype(str))):
            for donor in sorted(set(data["obs"].donor_id.astype(str))):
                records.append({"context": context, "cell_type": typ, "donor_id": donor,
                                "cells": int(counts.get((donor, typ), 0)),
                                "type_eligible_for_diagnosis": typ in keep,
                                "status": "eligible" if typ in keep else "not_estimable",
                                "reason": "" if typ in keep else "fewer_than_20_cells_in_at_least_one_of_six_lines"})
    return pd.DataFrame(records)


def _subset(data, indices):
    indices = np.asarray(indices, np.int64)
    view = dict(data)
    view["obs"] = data["obs"].iloc[indices].reset_index(drop=True).copy()
    # The perturbation recipe only reads individual/count row blocks.  A lazy
    # row mapping avoids copying the multi-gigabyte sparse count/expression
    # matrices for a supported-type observation view.
    view["counts"] = _SparseRowView(data["counts"], indices)
    for name in ["library_sizes", "source_rows"]:
        if name in data:
            view[name] = data[name][indices]
    view["manifest"] = dict(data["manifest"])
    view["manifest"]["cells"] = len(indices)
    view["manifest"]["cell_types"] = sorted(set(view["obs"].cell_type.astype(str)))
    return view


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


def _save_table(frame, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary, sep="\t", index=False)
    temporary.replace(path)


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
    for context in ["all", "50", "100", "150"]:
        types = supported_types(data, context)
        select = data["obs"].cell_type.astype(str).isin(types)
        if context != "all":
            select &= data["obs"].context.eq(context)
        indices = np.flatnonzero(select)
        scores, predictions, axes, directions = evaluate_primary(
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
    for context in ["all", "50", "100", "150"]:
        mask = np.ones(len(obs), bool) if context == "all" else obs.context.eq(context).to_numpy()
        part = obs.loc[mask].reset_index(drop=True)
        support = part.groupby("cell_type", observed=True).condition.nunique()
        valid = part.cell_type.isin(support.index[support.eq(2)]).to_numpy()
        frame = descriptive_distributions(z[mask][valid], part.loc[valid].reset_index(drop=True), seed=seed)
        unavailable = [{"cell_type": str(typ), "metric": metric, "value": np.nan,
                        "status": "not_estimable", "reason": "one_condition_only_in_this_DIV",
                        "p": np.nan, "p_status": "not_computed"}
                       for typ in support.index[support.lt(2)]
                       for metric in ["energy", "mmd", "sliced_wasserstein"]]
        if unavailable:
            frame = pd.concat([frame, pd.DataFrame(unavailable)], ignore_index=True)
        frame["context"] = context
        distributions.append(frame)
    distributions = pd.concat(distributions, ignore_index=True)
    for name, frame in [
            ("within_split_metrics", scores.loc[scores.context.eq("all")]),
            ("donor_predictions", predictions.loc[predictions.context.eq("all")]),
            ("per_div_metrics", scores.loc[~scores.context.eq("all")]),
            ("per_div_predictions", predictions.loc[~predictions.context.eq("all")]),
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
    for context in ["all", "50", "100", "150"]:
        part = scores.loc[scores.context.eq(context) & scores.predictor.eq("embedding")]
        by_context[context] = {"cell_types": supported_types(data, context),
                               "macro_auroc": float(part.groupby("cell_type").auroc.mean().mean()),
                               "cases": len(part)}
    result = {"status": "embedding_evaluated_perturbation_pending", "pipeline": "P2", "dataset": "perez",
              "model": model, "seed": seed, "split_id": split_id, "evaluation_protocol": PROTOCOL,
              "cells": len(obs), "cell_types_retained": sorted(set(obs.cell_type)),
              "diagnosis_cell_types": supported_types(data), "excluded_diagnosis_types": sorted(set(obs.cell_type)-set(supported_types(data))),
              "contexts": ["50", "100", "150"], "splits": len(splits), "embedding_dimension": z.shape[1],
              "macro_auroc": float(main.groupby("cell_type").auroc.mean().mean()),
              "macro_balanced_accuracy": float(main.groupby("cell_type").balanced_accuracy.mean().mean()),
              "knn_purity_k30": float(purity.loc[purity.k.eq(30)].groupby(["context", "cell_type"]).purity.mean().mean()),
              "by_context": by_context,
              "primary_aggregation": "pooled_all_DIV_line_type_cell_mean; within_split_mean_then_equal_fixed_ten_types",
              "fitting_scope": "full_cohort_expression_transductive_diagnosis_label_holdout",
              "diagnosis_CI": None, "diagnosis_CI_status": "not_reported_six_overlapping_lines",
              "permutation_p": None, "permutation_status": "not_computed_requires_full_encoder_retraining",
              "source_embedding_sha256": sha256_file(embedding) if isinstance(embedding, (str, Path)) else None,
              "prepared_manifest_sha256": sha256_file(Path(prepared) / "manifest.json"),
              "evaluator_sha256": sha256_file(Path(__file__))}
    result["evaluation_runtime"] = {"python": sys.executable,
                                    **{name: importlib.metadata.version(name) for name in ["numpy", "scipy", "scikit-learn", "pandas"]}}
    _draw_figures(z, obs, main.assign(predictor="embedding"), purity, out / "figures")
    write_json(out / "metrics/evaluation.json", _finite_json(result))
    return result


class _FullIndexAdapter:
    def __init__(self, adapter, source_rows):
        self.adapter, self.source_rows = adapter, np.asarray(source_rows, np.int64)

    def reencode(self, query_index, count_row, normalization="library_fixed", force=False):
        return self.adapter.reencode(int(self.source_rows[int(query_index)]), count_row, normalization, force=force)


def evaluate_input_changes(adapter, embedding, prepared, output, split_id=None, seed=20261111,
                           query_cap=2, controls=20):
    """Keep the legacy scientific recipe; adapt only its complete-type row view."""
    from . import perturbation
    data = getattr(adapter, "data", None)
    if data is None:
        data = load_full(prepared, matrices=True)
    if len(data["obs"]) != EXPECTED_CELLS or data["obs"].cell_type.nunique() != 11:
        raise ValueError("Input adapter does not own the full Perez cohort.")
    data["obs"]["context"] = data["obs"].context.astype(str)
    indices = np.flatnonzero(data["obs"].cell_type.isin(supported_types(data)))
    view = _subset(data, indices)
    z = np.load(embedding) if isinstance(embedding, (str, Path)) else np.asarray(embedding)
    name = "asd_ndd.gnn_benchmark._perez_full_perturbation_private"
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
            return np.frombuffer(stored[0], np.float64).copy()
        value = np.asarray(original_call(local_adapter, query, row, normalization), np.float64)
        cache.execute("INSERT OR REPLACE INTO predictions VALUES (?,?)", (digest, value.tobytes()))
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
    for path in (Path(output) / "tables").glob("*.tsv"):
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
            frame["query_DIV"] = data["obs"].iloc[frame.query_index.to_numpy(int)].context.to_numpy()
            _save_table(frame, path)
    result.update({"evaluation_protocol": PROTOCOL, "source_cells_retained_in_encoder": len(data["obs"]),
                   "query_cell_types": supported_types(data), "query_contexts": ["50", "100", "150"],
                   "query_sampling": "pooled_all_DIV_line_by_type_stable_seed_query_cap_two",
                   "excluded_query_type": "AST lacks complete six-line support; remains in full encoder/context",
                   "legacy_perturbation_source_sha256": sha256_file(Path(perturbation.__file__)),
                   "durable_forward_cache": {"path": str(cache_path), **counters,
                                              "forced_noop_uses_real_forward": True},
                   "index_mapping": "table query_index is full prepared source row; supported_view_query_index retained"})
    result["full_wrapper_complete"] = True
    result["source_embedding_sha256"] = embedding_digest
    result["remapped_table_sha256"] = {p.name: sha256_file(p) for p in (Path(output) / "tables").glob("*.tsv")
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
    # Main fixed ten-type comparison; AST remains in the source embedding, but is
    # not a complete condition-specific classification class in every split.
    indices = np.flatnonzero(data["obs"].cell_type.isin(supported_types(data)))
    obs = data["obs"].iloc[indices].reset_index(drop=True)
    local_z = np.asarray(z[indices])
    panel = fixed_sample_panel(obs, "perez_all_div")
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
        _save_table(pd.concat(frames, ignore_index=True), root / "01_cell_type_preservation/tables" / (name + ".tsv"))
    _save_table(panel.assign(source_cell_index=indices[panel.cell_index.to_numpy(int)]),
                root / "01_cell_type_preservation/tables/panel.tsv")
    # Reuse the original covariate design in a private module, adding the
    # predeclared DIV-composition field because DIV is no longer constant.
    name = "asd_ndd.gnn_benchmark._perez_full_covariates_private"
    spec = importlib.util.spec_from_file_location(name, Path(extra_covariates.__file__))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.BATCH_FIELDS = tuple(extra_covariates.BATCH_FIELDS) + ("context",)
    profiles, schema, diagnostics = module.metadata_profiles({"dataset": "perez", "obs": obs})
    groups, vectors = donor_centroids(local_z, obs)
    scores, predictions, designs = [], [], []
    for split in splits:
        for typ in supported_types(data):
            select = groups.cell_type.eq(typ).to_numpy()
            meta, x = groups.loc[select].reset_index(drop=True), vectors[select]
            train = meta.donor_id.isin(split["train"]).to_numpy(); test = ~train
            parts = [profiles[str(d), typ] for d in meta.donor_id]
            design = module.CovariateDesign(schema).fit([p for p, use in zip(parts, train) if use])
            cov, audit = design.transform(parts)
            for predictor, value in [("covariates_only", cov), ("embedding_only", x),
                                      ("covariates_plus_embedding", np.c_[cov, x])]:
                probability, fit, _ = module.fit_lr(value[train], value[test], meta.y.to_numpy(int)[train], seed)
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
        _save_table(frame, extra2 / (name + ".tsv"))
    for name, records in diagnostics.items():
        _save_table(pd.DataFrame(records), extra2 / (name + ".tsv"))
    status = {"status": "complete", "source_cells": len(data["obs"]), "fixed_types": supported_types(data),
              "scope": "pooled_all_DIV_ten_complete_types", "splits": [s["id"] for s in splits],
              "extra_1": "condition-specific neighbor pools and downstream cell-type LR; known condition",
              "extra_2": "train-only numeric imputation/category vocabulary/scaling; QC+sex+batch+DIV fractions",
              "CI": None, "CI_status": "six overlapping lines; no confirmatory interval",
              "legacy_math_reused": [sha256_file(Path(extra_covariates.__file__))]}
    write_json(root / "validation.json", status)
    return status


class PCAFullPredictor:
    def __init__(self, prepared, output):
        from .execution import load_execution_data
        self.data = load_execution_data(prepared)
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
    from .execution import load_execution_data
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    data = load_execution_data(prepared)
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
        write_json(out / "manifest.json", {"status": "completed", "pipeline": "P2", "dataset": "perez",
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
            raise ValueError("Full-Perez CPU canonical embedding is required.")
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
            from gnn_p2.perez_full_training import load_predictor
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
        raise ValueError("Full-Perez evaluation protocol mismatch.")
    if perturbation.get("status") != "completed":
        raise ValueError("C3/C4 incomplete.")
    result = {"status": "complete", "pipeline": "P2", "dataset": "perez", "model": manifest["model"],
              "seed": seed, "split_id": split_id, "evaluation_protocol": PROTOCOL,
              "evaluation": evaluation, "perturbation": perturbation,
              "extras_complete": extra_path.exists() if extras else False,
              "embedding_sha256": sha256_file(out / "embedding.npy"),
              "evaluator_sha256": sha256_file(Path(__file__)), "finished_at_unix": time.time()}
    write_json(out / "completion.json", result)
    return result
