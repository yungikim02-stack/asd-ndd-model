"""Disease-marker and single-gene input sensitivity on frozen full-cohort P2.

Marker directions, axes, and matching profiles use training groups only.
Queries are heldout controls. The output is numerical input sensitivity, not a
measured or causal gene-perturbation response, and percentiles are not p-values.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
import pandas as pd
from scipy import sparse

from .data import PROJECT, sha256_file, transform_common_count_row
from .encoders import cgc_bin_values
from .p2_full_decomposition import context_mask, fixed_supported_types
from .p2_full_extra_io import (DEFAULT_PROTOCOL, atomic_json, atomic_table, completion_valid,
                               exclusive_output, initialize_output, load_protocol, load_source, read_json,
                               seed_for)
from .perturbation import ALL_TARGETS, _call, _change

VERSION = "p2_full_disease_marker_signed_perturbation_v1"
TARGETS = {"velmeshev": (["CHD8", "SHANK3", "SYNGAP1", "ARID1B"], [.5, .25]),
           "perez": (["UBE3A", "GABRB3", "GABRA5", "GABRG3"], [1.5, 2.0])}


class ProjectionPredictor:
    """Raw-count callback for a complete-cohort PCA50 fixed reference."""
    def __init__(self, source):
        root, run = source["root"], source["run"]
        self.data = {"obs": source["obs"], "genes": pd.read_csv(root/"genes.tsv", sep="\t").gene_symbol.astype(str).to_numpy(),
                     "counts": sparse.load_npz(root/"counts.npz"),
                     "library_sizes": np.load(root/"library_sizes.npy", mmap_mode="r"),
                     "execution_gene_indices": np.load(root/"execution_gene_indices.npy"),
                     "x": np.load(root/"x512.npy", mmap_mode="r")}
        with np.load(run/"pca_projection.npz") as archive:
            self.mean, self.components = archive["mean"], archive["components"]
        self.baseline = source["z"]

    def reencode(self, query_index, count_row, normalization="library_fixed", force=False):
        full = transform_common_count_row(self.data, int(query_index), count_row, normalization, hvg=False)
        x = full[self.data["execution_gene_indices"]]
        return ((np.asarray(x, np.float64)-self.mean) @ self.components.T).astype(np.float32)


def load_adapter(source):
    if source["manifest"]["model"] == "pca50":
        return ProjectionPredictor(source)
    path = PROJECT/"GNN_pilot/P2/src"
    import sys
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    module = importlib.import_module("gnn_p2.perez_full_training" if source["dataset"] == "perez"
                                     else "gnn_p2.velmeshev_full_training")
    adapter = module.load_predictor(source["run"], source["root"], device="cpu")
    # Only raw counts, source libraries, compact inputs and frozen graph/weights
    # participate in the count callback. Discard unused duplicate expression CSR.
    adapter.data.pop("expression", None)
    adapter.data.pop("x_hvg", None)
    return adapter


def shared_genes(root, data):
    execution = np.load(Path(root)/"execution_gene_indices.npy")
    with np.load(Path(root)/"cgc_priors.npz") as archive:
        local = np.asarray(archive["execution_indices"], np.int64)
        edges = np.asarray(archive["edge_index"], np.int64)
    if len(local) != 128 or len(set(local)) != 128 or (local < 0).any() or local.max() >= len(execution):
        raise ValueError("All compared encoders must share the exact 128-node supported input universe.")
    gene_edges = edges[:, (edges[0] > 0) & (edges[1] > 0)]
    cgc_degree = np.bincount(gene_edges.ravel(), minlength=len(local)+1)[1:len(local)+1].astype(float)
    ppi = np.load(Path(root)/"ppi_edges.npy")
    ppi_degree = np.bincount(ppi.ravel(), minlength=len(execution))[local].astype(float)
    columns = execution[local]
    genes = np.asarray(data["genes"])[columns].astype(str)
    return {"columns": columns, "execution_positions": local, "genes": genes,
            "cgc_degree": cgc_degree, "ppi_degree": ppi_degree,
            "all_execution_columns": execution}


def training_control_profile(data, train_ids, typ, context, columns, min_cells=20):
    obs, means, detection, used = data["obs"], [], [], []
    mask = context_mask(obs, context) & obs.donor_id.isin(train_ids).to_numpy() & obs.cell_type.eq(typ).to_numpy() & obs.y.eq(0).to_numpy()
    rows = np.flatnonzero(mask)
    for donor, local in obs.iloc[rows].groupby("donor_id", observed=True, sort=True).indices.items():
        selected = rows[np.asarray(local)]
        if len(selected) < min_cells:
            continue
        counts = data["counts"][selected][:, columns]
        cp10k = sparse.diags(10000/np.asarray(data["library_sizes"])[selected]) @ counts
        means.append(np.asarray(cp10k.mean(0)).ravel())
        detection.append(np.asarray((counts > 0).mean(0)).ravel()); used.append(str(donor))
    if len(used) < 1:
        raise ValueError("Control matching requires an eligible training control.")
    return np.mean(means, 0), np.mean(detection, 0), used


def training_axis(z, obs, train_ids, typ, context, min_cells=20):
    rows = np.flatnonzero(context_mask(obs, context) & obs.donor_id.isin(train_ids).to_numpy() & obs.cell_type.eq(typ).to_numpy())
    values, labels, used = [], [], []
    for donor, local in obs.iloc[rows].groupby("donor_id", observed=True, sort=True).indices.items():
        selected = rows[np.asarray(local)]
        if len(selected) < min_cells:
            continue
        values.append(np.asarray(z[selected], np.float64).mean(0))
        labels.append(int(obs.iloc[selected[0]].y)); used.append(str(donor))
    values, labels = np.asarray(values), np.asarray(labels)
    if min(np.sum(labels == 0), np.sum(labels == 1)) < 1:
        return None, None, np.nan, used
    delta = values[labels == 1].mean(0)-values[labels == 0].mean(0)
    norm = float(np.linalg.norm(delta))
    if not np.isfinite(norm) or norm <= 1e-12:
        return None, None, norm, used
    unit = delta/norm
    controls = values[labels == 0] @ unit
    sd = float(np.std(controls, ddof=1)) if len(controls) >= 2 else np.nan
    return unit, sd if sd > 1e-12 else None, norm, used


def marker_profiles(pb_root, train_ids, context, typ, genes, pseudocount=.01):
    from .p2_full_stats import train_pseudobulk_profiles
    frame = train_pseudobulk_profiles(pb_root, list(train_ids), str(context), str(typ),
                                     symbols=list(genes), pseudocount_cp10k=pseudocount).copy()
    needed = {"gene_symbol", "training_log2FC", "eligible", "n_control", "n_disease"}
    if not needed.issubset(frame):
        raise ValueError(f"Training pseudobulk profile lacks columns {needed-set(frame)}")
    if frame.gene_symbol.duplicated().any():
        raise ValueError("Training marker profiles must aggregate duplicate symbols before returning them.")
    return frame


def select_markers(profile, genes, n_up=10, n_down=10, min_detection=0.0):
    frame = profile.loc[profile.gene_symbol.isin(genes) & ~profile.gene_symbol.isin(ALL_TARGETS)
                        & profile.eligible.astype(bool)].copy()
    if {"control_detection", "disease_detection"}.issubset(frame):
        frame = frame.loc[frame[["control_detection", "disease_detection"]].max(1) > min_detection]
    frame = frame.loc[np.isfinite(frame.training_log2FC)]
    up = frame.loc[frame.training_log2FC.gt(0)].sort_values(["training_log2FC", "gene_symbol"], ascending=[False, True]).head(n_up)
    down = frame.loc[frame.training_log2FC.lt(0)].sort_values(["training_log2FC", "gene_symbol"]).head(n_down)
    marker = pd.concat([up.assign(marker_direction="up"), down.assign(marker_direction="down")], ignore_index=True)
    marker["marker_selection"] = "training_pseudobulk_log2FC_within_shared128_no_p_or_FDR_selection"
    return marker, len(up) == n_up and len(down) == n_down


def choose_queries(obs, test_ids, typ, context, dataset, cap, seed, min_cells=20):
    rows = np.flatnonzero(context_mask(obs, context) & obs.donor_id.isin(test_ids).to_numpy()
                         & obs.cell_type.eq(typ).to_numpy() & obs.y.eq(0).to_numpy())
    selected = []
    for donor, local in obs.iloc[rows].groupby("donor_id", observed=True, sort=True).indices.items():
        if len(local) < min_cells:
            continue
        rng = np.random.default_rng(seed_for(seed, dataset, str(context), str(typ), str(donor), "disease_query"))
        selected.extend(rows[rng.choice(np.asarray(local), min(cap, len(local)), replace=False)])
    return np.sort(np.asarray(selected, np.int64))


def matched_bundles(original, amounts, marker_local, shared, matching, candidates,
                    seed, n_controls=20, pool_size=30):
    """Exact signed RNA changes; unique controls within each multi-gene bundle."""
    amounts = np.asarray(amounts, float)
    nonzero = np.flatnonzero(amounts != 0)
    if not len(nonzero):
        return [], "zero_input_change"
    scales = np.maximum(np.std(matching[candidates], 0), 1e-3)
    pools = []
    for k in nonzero:
        target, amount = int(marker_local[k]), float(amounts[k])
        distance = np.square((matching[candidates]-matching[target])/scales).sum(1)
        rank = candidates[np.argsort(distance, kind="stable")]
        feasible = [int(g) for g in rank if amount >= 0 or float(original[0, shared["columns"][g]]) >= -amount]
        pools.append(feasible[:pool_size])
    if any(not pool for pool in pools):
        return [], "insufficient_mass_matched_controls"
    rng = np.random.default_rng(seed)
    if len(nonzero) == 1:
        if len(pools[0]) < n_controls:
            return [], "insufficient_distinct_mass_matched_controls"
        genes = rng.choice(np.asarray(pools[0], int), n_controls, replace=False)
        return [(np.asarray([g], np.int64), nonzero) for g in genes], "computed"
    bundles = []
    seen = set()
    for _ in range(n_controls):
        bundle = None
        # Randomize assignment order for each attempt to avoid deterministic
        # depletion of a rare feasible pool by a less constrained marker.
        for _attempt in range(100):
            ordering = rng.permutation(len(nonzero))
            used, chosen = set(), {}
            for position in ordering:
                available = [g for g in pools[int(position)] if g not in used]
                if not available:
                    break
                g = int(rng.choice(available)); used.add(g); chosen[int(position)] = g
            if len(chosen) == len(nonzero):
                candidate = np.asarray([chosen[i] for i in range(len(nonzero))], np.int64)
                key = tuple(map(int, candidate))
                if key not in seen:
                    bundle = candidate; seen.add(key)
                    break
        if bundle is None:
            return [], "insufficient_unique_mass_matched_control_bundle"
        bundles.append((bundle, nonzero))
    return bundles, "computed"


class DurableForward:
    def __init__(self, adapter, path, identity):
        self.adapter = adapter; self.path = Path(path)
        self.cache = sqlite3.connect(self.path)
        self.cache.execute("CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)")
        self.cache.execute("CREATE TABLE IF NOT EXISTS forward(key TEXT PRIMARY KEY,value BLOB NOT NULL)")
        signature = json.dumps(identity, sort_keys=True)
        previous = self.cache.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if previous is not None and previous[0] != signature:
            raise ValueError("Follow-up forward cache belongs to a different frozen source/protocol.")
        self.cache.execute("INSERT OR IGNORE INTO metadata VALUES('identity',?)", (signature,)); self.cache.commit()
        self.new, self.hits = 0, 0
        self.started = time.monotonic()

    def __call__(self, query, row, normalization, force=False):
        if force:
            return _call(self.adapter, query, row, normalization, force=True)
        row = row.tocsr(); row.sort_indices()
        key = hashlib.sha256(str((int(query), normalization)).encode()+row.indices.tobytes()+row.data.tobytes()).hexdigest()
        stored = self.cache.execute("SELECT value FROM forward WHERE key=?", (key,)).fetchone()
        if stored is not None:
            self.hits += 1
            return np.frombuffer(stored[0], np.float64).copy()
        value = _call(self.adapter, query, row, normalization)
        self.cache.execute("INSERT OR REPLACE INTO forward VALUES(?,?)", (key, value.tobytes()))
        self.new += 1
        if self.new % 50 == 0:
            self.cache.commit()
        if self.new % 100 == 0:
            atomic_json(self.path.with_name("forward_progress.json"), {
                "status": "running", "new_encoder_calls": self.new, "resumed_cache_hits": self.hits,
                "elapsed_seconds": time.monotonic()-self.started, "updated_at_unix": time.time()})
            print("P2-FOLLOWUP", self.path.parent.name, self.new, "new calls", self.hits, "cache hits", flush=True)
        return value

    def close(self):
        self.cache.commit(); self.cache.close()
        atomic_json(self.path.with_name("forward_progress.json"), {
            "status": "closed", "new_encoder_calls": self.new, "resumed_cache_hits": self.hits,
            "elapsed_seconds": time.monotonic()-self.started, "updated_at_unix": time.time()})


def input_audit(data, shared, query, row, normalization, model):
    raw = data["counts"].getrow(query)
    delta = (row-raw).tocsr(); delta.eliminate_zeros()
    before = np.asarray(data["x"][query])
    common = transform_common_count_row(data, query, row, normalization, hvg=False)
    after = common[shared["all_execution_columns"]]
    cgc_before = cgc_bin_values(before[shared["execution_positions"]])
    cgc_after = cgc_bin_values(after[shared["execution_positions"]])
    bin_changed = int(np.count_nonzero(cgc_before != cgc_after))
    return {"actual_added_count": float(delta.data[delta.data > 0].sum()),
            "actual_removed_count": float(-delta.data[delta.data < 0].sum()),
            "actual_absolute_count_change": float(np.abs(delta.data).sum()),
            "actual_net_count_change": float(delta.data.sum()), "changed_raw_genes": int(delta.nnz),
            "changed_execution_features": int(np.count_nonzero(before != after)),
            "changed_CGC_bins": bin_changed,
            "model_effective_input_changed": bool(bin_changed if model == "cgc" else np.any(before != after))}


def signed_effect(forward, data, shared, source, query, row, unit, sd, normalization,
                  bundles, amounts, noise_floor, metadata):
    baseline = np.asarray(source["z"][query], np.float64)
    changed = forward(query, row, normalization)
    difference = changed-baseline
    target = float(difference @ unit)
    controls, control_rows = [], []
    for control_id, (bundle, nonzero) in enumerate(bundles):
        changes = np.asarray(amounts)[nonzero]
        changed_row = _change(data["counts"].getrow(query).astype(np.float64), shared["columns"][bundle], changes)
        control_z = forward(query, changed_row, normalization)
        projected = float((control_z-baseline) @ unit)
        controls.append(projected)
        audit = input_audit(data, shared, query, changed_row, normalization, source["manifest"]["model"])
        control_rows.append({**metadata, "control_id": control_id, "normalization": normalization,
                             "control_genes": "|".join(shared["genes"][bundle]),
                             "control_common_gene_indices": json.dumps(shared["columns"][bundle].tolist()),
                             "control_execution_feature_indices": json.dumps(shared["execution_positions"][bundle].tolist()),
                             "per_gene_signed_count_changes": json.dumps(changes.tolist()),
                             "signed_projection_delta": projected, **audit})
    controls = np.asarray(controls, float)
    tolerance = max(1e-12, float(np.linalg.norm(difference))*1e-8)
    percentile = float((np.count_nonzero(controls < target-tolerance)
                        + .5*np.count_nonzero(np.abs(controls-target) <= tolerance))/len(controls))
    audit = input_audit(data, shared, query, row, normalization, source["manifest"]["model"])
    if not all(abs(v["actual_added_count"]-audit["actual_added_count"]) < 1e-6
               and abs(v["actual_removed_count"]-audit["actual_removed_count"]) < 1e-6 for v in control_rows):
        raise ValueError("Target and control interventions do not match positive and negative RNA mass separately.")
    result = {**metadata, "normalization": normalization, "status": "computed", **audit,
              "signed_projection_delta": target, "matched_control_mean_projection": float(controls.mean()),
              "projection_minus_matched_control": float(target-controls.mean()),
              "matched_control_percentile": percentile, "matched_controls": len(controls),
              "direction_positive": target > 0, "embedding_delta_norm": float(np.linalg.norm(difference)),
              "change_at_noise_floor": bool(np.max(np.abs(difference)) <= 10*noise_floor),
              "noise_floor": noise_floor, "training_control_axis_SD": sd,
              "SD_standardized_signed_delta": target/sd if sd is not None else np.nan,
              "SD_standardized_control_adjusted_delta": (target-controls.mean())/sd if sd is not None else np.nan,
              "percentile_is_p_value": False}
    return result, control_rows


def _table_artifacts(directory):
    return {str(p.relative_to(directory)): sha256_file(p) for p in directory.rglob("*")
            if p.is_file() and p.name not in {"completion.json", "forward.sqlite3", "forward.sqlite3-journal"}
            and not p.name.endswith((".tmp", ".log"))}


def _run_perturbations(run_dir, prepared=None, output_dir=None, protocol_path=DEFAULT_PROTOCOL):
    protocol, protocol_record = load_protocol(protocol_path, "perturbation")
    source = load_source(run_dir, prepared)
    config = protocol["perturbation"]
    dataset_settings = protocol["datasets"][source["dataset"]]
    pb_root = Path(dataset_settings.get("pseudobulk_directory", dataset_settings.get("pseudobulk", "")))
    if not pb_root.is_absolute():
        pb_root = PROJECT/pb_root
    if not (pb_root/"completion.json").exists() and not (pb_root/"manifest.json").exists():
        raise FileNotFoundError("Training-only marker pseudobulk preparation has not completed.")
    pb_identity_path = pb_root/("completion.json" if (pb_root/"completion.json").exists() else "manifest.json")
    pb_identity = read_json(pb_identity_path)
    if pb_identity.get("status") not in {"prepared", "complete", "completed", "passed"}:
        raise ValueError("Training-only marker pseudobulk preparation is not finalized.")
    from . import p2_full_stats, p2_full_extra_io, p2_full_decomposition
    identity = {**source["identity"], "analysis": VERSION, "protocol": protocol_record,
                "module_sha256": sha256_file(Path(__file__)), "settings": config,
                "pseudobulk_directory": str(pb_root.resolve()),
                "pseudobulk_preparation_sha256": sha256_file(pb_identity_path),
                "training_profile_source_sha256": sha256_file(Path(p2_full_stats.__file__))}
    identity["io_module_sha256"] = sha256_file(Path(p2_full_extra_io.__file__))
    identity["eligibility_module_sha256"] = sha256_file(Path(p2_full_decomposition.__file__))
    output = initialize_output(output_dir or source["run"] / "followup/disease_perturbation", identity)
    if completion_valid(output, identity, Path(__file__)):
        return read_json(output/"completion.json")
    adapter = load_adapter(source); data = adapter.data
    if len(data["obs"]) != len(source["obs"]):
        raise ValueError("Frozen callback does not retain the exact full source cell set.")
    # String context metadata matches the source even when an upstream TSV reader
    # inferred some numeric DIV entries as integers.
    data["obs"] = source["obs"]
    shared = shared_genes(source["root"], data)
    cap, controls = int(config.get("query_cap", 2)), int(config.get("matched_controls", 20))
    min_cells, sampling_seed = int(config.get("min_cells_per_group_type", 20)), int(config.get("sampling_seed", 20261112))
    n_up, n_down = int(config.get("up_markers", 10)), int(config.get("down_markers", 10))
    doses = config.get("signature_doses", [{"name": "primary", "up": 1.5, "down": .5},
                                           {"name": "secondary", "up": 2., "down": .25}])
    normalizations = list(config.get("normalizations", ["library_fixed", "recompute"]))
    contexts = config.get("contexts", {}).get(source["dataset"], ["all", *sorted(source["obs"].context.unique())])
    default_targets, default_factors = TARGETS[source["dataset"]]
    targets = list(config.get("single_gene_targets", {}).get(source["dataset"], default_targets))
    factors = list(config.get("single_gene_factors", {}).get(source["dataset"], default_factors))
    eligibility, strata = [], []
    for context in contexts:
        types, support = fixed_supported_types(source["obs"], source["all_splits"], str(context), min_cells)
        eligibility.append(support)
        for split in source["splits"]:
            for typ in sorted(source["obs"].cell_type.unique()):
                key = hashlib.sha256(json.dumps([split["id"], str(context), str(typ)]).encode()).hexdigest()[:20]
                directory = output/"strata"/key
                done_path = directory/"completion.json"
                if done_path.exists():
                    done = read_json(done_path)
                    if done.get("identity") != identity:
                        raise ValueError("Perturbation stratum belongs to another frozen source/protocol.")
                    for name, digest in done.get("artifact_sha256", {}).items():
                        if sha256_file(directory/name) != digest:
                            raise ValueError("A completed perturbation stratum output changed.")
                    # A crash after the atomic completion marker but before
                    # cleanup must not retain a redundant cache indefinitely.
                    (directory/"forward.sqlite3").unlink(missing_ok=True)
                    (directory/"forward.sqlite3-journal").unlink(missing_ok=True)
                    strata.append(done); continue
                directory.mkdir(parents=True, exist_ok=True)
                atomic_json(output/"progress.json", {"status": "running", "split": split["id"], "context": str(context),
                                                     "cell_type": str(typ), "completed_strata": len(strata),
                                                     "updated_at_unix": time.time()})
                base = {"split": split["id"], "context": str(context), "cell_type": str(typ)}
                if typ not in types:
                    done = {"status": "not_estimable", "reason": "incomplete_fixed_train_test_type_support",
                            **base, "identity": identity, "artifact_sha256": {}}
                    atomic_json(done_path, done); strata.append(done); continue
                queries = choose_queries(source["obs"], split["test"], typ, str(context), source["dataset"], cap, sampling_seed, min_cells)
                unit, axis_sd, axis_norm, axis_donors = training_axis(source["z"], source["obs"], split["train"], typ, str(context), min_cells)
                if unit is None or not len(queries):
                    done = {"status": "not_estimable", "reason": "training_axis_undefined_or_no_heldout_control_queries",
                            **base, "identity": identity, "artifact_sha256": {}}
                    atomic_json(done_path, done); strata.append(done); continue
                profile = marker_profiles(pb_root, split["train"], str(context), typ, shared["genes"],
                                          float(config.get("pseudocount_cp10k", .01)))
                markers, marker_supported = select_markers(profile, shared["genes"], n_up, n_down,
                                                          float(config.get("min_detection", 0)))
                atomic_table(directory/"training_profiles.tsv.gz", profile)
                atomic_table(directory/"disease_markers.tsv", markers)
                lookup = {gene: i for i, gene in enumerate(shared["genes"])}
                marker_local = np.asarray([lookup[g] for g in markers.gene_symbol], int)
                mean, detection, matching_donors = training_control_profile(data, split["train"], typ, str(context), shared["columns"], min_cells)
                matching = np.c_[np.log1p(mean), detection, np.log1p(shared["cgc_degree"]), np.log1p(shared["ppi_degree"])]
                atomic_table(directory/"control_matching_profiles.tsv", pd.DataFrame({
                    "gene_symbol": shared["genes"], "control_mean_cp10k": mean,
                    "control_cell_detection": detection, "fixed_CGC_gene_degree": shared["cgc_degree"],
                    "fixed_PPI_gene_degree": shared["ppi_degree"],
                    "training_control_donors": "|".join(matching_donors)}))
                excluded = set(ALL_TARGETS) | set(markers.gene_symbol)
                candidates = np.asarray([i for i, g in enumerate(shared["genes"]) if g not in excluded], int)
                if not len(candidates):
                    raise ValueError("No shared supported control genes remain after the fixed exclusions.")
                np.savez_compressed(directory/"training_axis.npz", unit=unit, norm=axis_norm,
                                    training_control_axis_SD=np.asarray(axis_sd if axis_sd is not None else np.nan))
                cache_identity = {"source": identity, "stratum": base,
                                  "adapter_source_sha256": sha256_file(inspect.getsourcefile(type(adapter)))}
                forward = DurableForward(adapter, directory/"forward.sqlite3", cache_identity)
                c3, c4, controls_log, noops = [], [], [], []
                try:
                    for q in sorted(set([int(queries[0]), int(queries[-1])])):
                        original = data["counts"].getrow(q).astype(np.float64)
                        actual = forward(q, original, "library_fixed", force=True)
                        repeat = forward(q, original, "library_fixed", force=True)
                        error = float(np.max(np.abs(actual-source["z"][q])))
                        noise = float(np.max(np.abs(actual-repeat)))
                        noops.append({**base, "query_index": q, "query_cell_id": source["obs"].iloc[q].cell_id,
                                      "baseline_max_abs_error": error, "repeat_max_abs_error": noise})
                        if not np.allclose(actual, source["z"][q], atol=2e-5, rtol=2e-4) or not np.array_equal(actual, repeat):
                            raise ValueError("Actual unchanged-count callback is not deterministic or mismatches canonical Z.")
                    noise_floor = max([r[k] for r in noops for k in ["baseline_max_abs_error", "repeat_max_abs_error"]]+[1e-12])
                    profiles_by_gene = profile.set_index("gene_symbol")
                    for query in queries:
                        query = int(query)
                        obs = source["obs"].iloc[query]
                        original = data["counts"].getrow(query).astype(np.float64)
                        meta = {**base, "query_index": query, "query_cell_id": str(obs.cell_id),
                                "query_actual_context": str(obs.context), "donor_id": str(obs.donor_id),
                                "condition": str(obs.condition), "training_seed": source["identity"]["training_seed"],
                                "model": source["manifest"]["model"], "training_axis_norm": axis_norm}
                        for dose in doses:
                            for orientation in ["forward", "reverse"]:
                                current = {**meta, "experiment": "disease_marker_C3prime", "dose": str(dose["name"]),
                                           "orientation": orientation, "up_factor": float(dose["up"]), "down_factor": float(dose["down"])}
                                if not marker_supported:
                                    c3.extend({**current, "normalization": n, "status": "insufficient_training_up_or_down_markers",
                                               "up_markers_available": int(markers.marker_direction.eq("up").sum()),
                                               "down_markers_available": int(markers.marker_direction.eq("down").sum())} for n in normalizations)
                                    continue
                                up = markers.marker_direction.eq("up").to_numpy()
                                factors_here = np.where(up, dose["up"], dose["down"]) if orientation == "forward" else np.where(up, dose["down"], dose["up"])
                                original_values = np.asarray(original[:, shared["columns"][marker_local]].toarray()).ravel()
                                amounts = original_values*(factors_here-1)
                                bundles, status = matched_bundles(original, amounts, marker_local, shared, matching, candidates,
                                    seed_for(sampling_seed, source["dataset"], split["id"], str(context), str(typ), query,
                                             "C3prime", str(dose["name"]), orientation), controls,
                                    int(config.get("control_pool_size", 30)))
                                current.update(markers="|".join(markers.gene_symbol),
                                               marker_common_gene_indices=json.dumps(shared["columns"][marker_local].tolist()),
                                               marker_count=len(markers), changed_marker_genes=int(np.count_nonzero(amounts)),
                                               raw_zero_markers=int(np.count_nonzero(original_values == 0)))
                                if status != "computed":
                                    c3.extend({**current, "normalization": n, "status": status} for n in normalizations); continue
                                row = _change(original, shared["columns"][marker_local], amounts)
                                for normalization in normalizations:
                                    value, controls_here = signed_effect(forward, data, shared, source, query, row, unit, axis_sd,
                                                                        normalization, bundles, amounts, noise_floor, current)
                                    c3.append(value); controls_log.extend(controls_here)
                        for target in targets:
                            local = lookup.get(target)
                            direction = float(profiles_by_gene.loc[target, "training_log2FC"]) if target in profiles_by_gene.index else np.nan
                            direction_eligible = bool(profiles_by_gene.loc[target, "eligible"]) if target in profiles_by_gene.index else False
                            for factor in factors:
                                current = {**meta, "experiment": "single_gene_C4", "target": target, "factor": factor,
                                           "training_pb_log2FC": direction,
                                           "training_pb_direction_eligible": direction_eligible,
                                           "factor_aligned_with_training_observed_direction": bool(np.sign(factor-1) == np.sign(direction)) if direction_eligible and np.isfinite(direction) and direction != 0 else None}
                                if local is None:
                                    c4.extend({**current, "normalization": n, "status": "unsupported_shared_gene"} for n in normalizations); continue
                                original_count = float(original[0, shared["columns"][local]])
                                amounts = np.asarray([original_count*(factor-1)])
                                current.update(original_gene_count=original_count, actual_delta_count=float(amounts[0]))
                                current["target_common_gene_index"] = int(shared["columns"][local])
                                bundles, status = matched_bundles(original, amounts, [local], shared, matching, candidates,
                                    seed_for(sampling_seed, source["dataset"], split["id"], str(context), str(typ), query,
                                             "C4", target, factor), controls, int(config.get("control_pool_size", 30)))
                                if status != "computed":
                                    c4.extend({**current, "normalization": n, "status": status} for n in normalizations); continue
                                row = _change(original, [shared["columns"][local]], amounts)
                                for normalization in normalizations:
                                    value, controls_here = signed_effect(forward, data, shared, source, query, row, unit, axis_sd,
                                                                        normalization, bundles, amounts, noise_floor, current)
                                    c4.append(value); controls_log.extend(controls_here)
                    cache_stats = {"new_encoder_calls": forward.new, "resumed_cache_hits": forward.hits}
                finally:
                    forward.close()
                atomic_table(directory/"C3prime_query_effects.tsv.gz", pd.DataFrame(c3))
                atomic_table(directory/"C4_query_effects.tsv.gz", pd.DataFrame(c4))
                atomic_table(directory/"matched_control_effects.tsv.gz", pd.DataFrame(controls_log))
                atomic_table(directory/"forced_noops.tsv", pd.DataFrame(noops))
                for name, rows in [("C3prime", c3), ("C4", c4)]:
                    frame = pd.DataFrame(rows)
                    if not frame.empty and "signed_projection_delta" in frame:
                        computed = frame.loc[frame.status.eq("computed")]
                        keys = ["split", "context", "cell_type", "donor_id", "condition", "model", "training_seed", "normalization"]
                        keys += ["dose", "orientation"] if name == "C3prime" else ["target", "factor"]
                        numeric = ["signed_projection_delta", "matched_control_mean_projection", "projection_minus_matched_control",
                                   "matched_control_percentile", "embedding_delta_norm", "SD_standardized_signed_delta",
                                   "SD_standardized_control_adjusted_delta"]
                        donor = computed.groupby(keys, observed=True, dropna=False)[numeric].mean().reset_index()
                        donor["query_cells"] = computed.groupby(keys, observed=True, dropna=False).size().to_numpy()
                        atomic_table(directory/f"{name}_donor_effects.tsv.gz", donor)
                done = {"status": "computed", **base, "identity": identity, "queries": len(queries),
                        "training_axis_donors": axis_donors, "matching_training_controls": matching_donors,
                        "control_matching_features": ["log1p_control_mean_CP10K", "control_cell_detection",
                                                      "log1p_fixed_CGC_degree", "log1p_fixed_PPI_degree"],
                        "matching_feature_scale": "candidate_gene_standard_deviation_with_floor_0.001",
                        "axis_and_markers_exclude_test_donors": True, "marker_signature_supported": marker_supported,
                        "up_marker_count": int(markers.marker_direction.eq("up").sum()),
                        "down_marker_count": int(markers.marker_direction.eq("down").sum()),
                        "C3prime_status_counts": pd.DataFrame(c3).status.value_counts().to_dict(),
                        "C4_status_counts": pd.DataFrame(c4).status.value_counts().to_dict(),
                        "signed_projection_units": "native encoder cell-embedding units along a unit training disease axis",
                        "raw_effects_comparable_across_models": False,
                        "percentiles_are_descriptive_not_p_values": True, **cache_stats,
                        "artifact_sha256": _table_artifacts(directory)}
                atomic_json(done_path, done)
                # Forward vectors are temporary restart acceleration, not final
                # scientific outputs. Final effects/control identities are saved
                # and hashed before removing the per-stratum cache.
                (directory/"forward.sqlite3").unlink(missing_ok=True)
                (directory/"forward.sqlite3-journal").unlink(missing_ok=True)
                strata.append(done)
    atomic_table(output/"eligibility.tsv.gz", pd.concat(eligibility, ignore_index=True))
    done = {"status": "complete", "analysis": VERSION, "identity": identity,
            "module_sha256": sha256_file(Path(__file__)), "strata": strata,
            "computed_strata": sum(s["status"] == "computed" for s in strata),
            "not_estimable_strata": sum(s["status"] != "computed" for s in strata),
            "source_cells_retained": len(source["obs"]), "source_original_cell_types": source["obs"].cell_type.nunique(),
            "sampling_is_model_and_training_seed_independent": True,
            "matched_positive_and_negative_RNA_mass_separately": True,
            "p_values": "not_computed_here; formal tests belong to the frozen statistical families",
            "causal_or_measured_perturbation_validation": False,
            "artifact_sha256": {str(p.relative_to(output)): sha256_file(p)
                                for p in output.rglob("*") if p.is_file()
                                and (p.relative_to(output).parts[0] == "strata" or p.name == "eligibility.tsv.gz")
                                and p.name not in {"progress.json", "identity.json", "completion.json", ".analysis.lock"}
                                and not p.name.startswith("forward.sqlite3") and not p.name.endswith((".tmp", ".log"))},
            "finished_at_unix": time.time()}
    # Include every stratum completion record, despite the root-level filename.
    done["artifact_sha256"].update({str(p.relative_to(output)): sha256_file(p)
                                    for p in (output/"strata").glob("*/completion.json")})
    atomic_json(output/"completion.json", done)
    atomic_json(output/"progress.json", {"status": "complete", "completed_strata": len(strata),
                                         "finished_at_unix": time.time()})
    return done


def run_perturbations(run_dir, prepared=None, output_dir=None, protocol_path=DEFAULT_PROTOCOL):
    output = Path(output_dir) if output_dir is not None else Path(run_dir)/"followup/disease_perturbation"
    with exclusive_output(output):
        return _run_perturbations(run_dir, prepared, output, protocol_path)
