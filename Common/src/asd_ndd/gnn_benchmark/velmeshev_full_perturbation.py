"""Paired C3/C4 input tests against exact RNA-mass-matched controls.

Adapters must re-encode one changed row in the ORIGINAL frozen context.  The
callback receives the complete common-gene raw count row, not a latent vector.
No gene intervention is used to train the encoders in this module.
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse

from .data import load_dataset, write_json
from .evaluation import donor_centroids, _finite_json, EVALUATION_PROTOCOL

TARGETS = {
    "velmeshev": (["CHD8", "SHANK3", "SYNGAP1", "ARID1B"], [.25, .5]),
    "perez": (["UBE3A", "GABRB3", "GABRA5", "GABRG3"], [1.5, 2.0]),
}
ALL_TARGETS = set(sum((v[0] for v in TARGETS.values()), []))


def _seed(seed, text):
    return (seed + int(hashlib.sha256(str(text).encode()).hexdigest()[:8], 16)) % (2**32)


def _profile(data, rows, gene_indices):
    """Equal-donor means/detection, with the full original library denominator."""
    obs, counts = data["obs"], data["counts"]
    means, detection = [], []
    for donor in sorted(set(obs.iloc[rows].donor_id)):
        local = rows[obs.iloc[rows].donor_id.eq(donor).to_numpy()]
        part = counts[local][:, gene_indices]
        cp = sparse.diags(10000 / data["library_sizes"][local]) @ part
        means.append(np.asarray(cp.mean(axis=0)).ravel())
        detection.append(np.asarray((part > 0).mean(axis=0)).ravel())
    if not means:
        raise ValueError("No training donor for marker/matched-control definition.")
    return np.mean(means, axis=0), np.mean(detection, axis=0)


def _cosine_distance(vector, center):
    denom = np.linalg.norm(vector) * np.linalg.norm(center)
    return float(1 - vector @ center / denom) if denom > 1e-20 else np.nan


def _change(row, columns, changes):
    result = row.astype(np.float64).tolil(copy=True)
    for gene, delta in zip(columns, changes):
        value = float(result[0, int(gene)]) + float(delta)
        if value < -1e-8:
            raise ValueError("Mass-matched control would have negative counts.")
        result[0, int(gene)] = max(value, 0)
    result = result.tocsr(); result.eliminate_zeros(); result.sort_indices()
    return result


def _call(adapter, query_index, row, normalization,force=False):
    function = adapter.reencode if hasattr(adapter, "reencode") else (adapter.predict if hasattr(adapter, "predict") else adapter)
    try:supports_force='force' in inspect.signature(function).parameters
    except (TypeError,ValueError):supports_force=False
    value = function(int(query_index), row, normalization,force=True) if force and supports_force else function(int(query_index), row, normalization)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float64).reshape(-1)
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite re-encoded query.")
    return value


def evaluate_perturbations(adapter, embedding, prepared_path, output_dir, split_id=None,
                           query_cap=2, matched_controls=20, seed=20261111,
                           normalizations=("library_fixed", "recompute"), progress_every=50):
    """Evaluate complete P1 splits or one P2 fold, with bounded per-query work.

    Returns real counts/coverage even when a target cannot be changed.  Adapter
    baseline mismatch prevents perturbation analysis instead of fabricating a
    successful no-response result.
    """
    data = load_dataset(prepared_path)
    prepared = Path(prepared_path)
    z = np.asarray(np.load(embedding) if isinstance(embedding, (str, Path)) else embedding, np.float64)
    if len(z) != len(data["obs"]) or not np.isfinite(z).all():
        raise ValueError("Invalid frozen embedding/order.")
    output = Path(output_dir)
    for sub in ["tables", "metrics", "figures"]:
        (output / sub).mkdir(parents=True, exist_ok=True)
    obs, counts, symbols = data["obs"], data["counts"], data["genes"]
    dataset = data["manifest"]["dataset"]
    feature_indices = np.load(prepared / "execution_gene_indices.npy")
    feature_symbols = symbols[feature_indices]
    with np.load(prepared / "cgc_priors.npz") as priors:
        joint_supported = set(map(int, priors["execution_indices"]))
    if not joint_supported or max(joint_supported) >= len(feature_indices):
        raise ValueError("Invalid shared CGCompass-supported feature panel.")
    features_lookup = {gene: i for i, gene in enumerate(feature_symbols)}
    lookup = {gene: i for i, gene in enumerate(symbols)}
    target_genes, factors = TARGETS[dataset]
    splits = [s for s in data["splits"] if split_id is None or s["id"] == split_id]
    if not splits:
        raise ValueError("Unknown perturbation split id.")
    group_meta, group_z = donor_centroids(z, obs)
    profiles, profile_means = {}, {}
    queries = {}
    for (donor, typ), rows in obs.groupby(["donor_id", "cell_type"], observed=True, sort=True).indices.items():
        rng = np.random.default_rng(_seed(seed, (dataset, donor, typ)))
        queries[(str(donor), str(typ))] = np.sort(rng.choice(rows, min(query_cap, len(rows)), replace=False))
    cache, noops, c3, c4, controls_log, markers_log = {}, [], [], [], [], []
    calls, started = 0, time.monotonic()

    def predict(query, row, normalization):
        nonlocal calls
        digest = hashlib.sha256(row.indices.tobytes() + row.data.tobytes()).hexdigest()
        key = (int(query), digest, normalization)
        if key not in cache:
            cache[key] = _call(adapter, query, row, normalization)
            calls += 1
            if progress_every and calls % progress_every == 0:
                write_json(output / "metrics/perturbation_progress.json", {
                    "status": "running", "calls": calls, "elapsed_seconds": time.monotonic() - started,
                    "c3_rows": len(c3), "c4_rows": len(c4), "split_id": split_id})
                print("PERTURB", dataset, split_id, calls, "calls", round(time.monotonic()-started, 1), "seconds", flush=True)
        return cache[key]

    def profile(typ, train, control=False):
        key = (typ, tuple(sorted(train)), bool(control))
        if key not in profiles:
            select = obs.donor_id.isin(train) & obs.cell_type.eq(typ)
            if control:
                select &= obs.y.eq(0)
            profiles[key] = _profile(data, np.flatnonzero(select), feature_indices)
        return profiles[key]

    # Probe one fixed input multiple times; do not silently recenter perturbations
    # around a representation that differs from the evaluated checkpoint.
    for query in sorted({int(v[0]) for v in queries.values()})[:6]:
        row = counts.getrow(query).astype(np.float64)
        first = _call(adapter, query, row, "library_fixed",force=True)
        second = _call(adapter, query, row, "library_fixed",force=True)
        error = float(np.max(np.abs(first - z[query])))
        noise = float(np.max(np.abs(first - second)))
        noops.append({"query_index": query, "baseline_max_abs_error": error, "repeat_max_abs_error": noise})
        if first.shape != z[query].shape or not np.allclose(first, z[query], atol=2e-5, rtol=1e-3):
            pd.DataFrame(noops).to_csv(output / "tables/perturbation_noop.tsv", sep="\t", index=False)
            result = {"status": "unsupported_adapter_baseline_mismatch", "dataset": dataset, "split_id": split_id,
                      "evaluation_protocol": EVALUATION_PROTOCOL,
                      "checks": noops, "c3_completed": False, "c4_completed": False}
            write_json(output / "metrics/perturbation.json", result)
            return result
    noise_floor = max([n[key] for n in noops for key in ['repeat_max_abs_error','baseline_max_abs_error']] + [1e-12])
    types = sorted(set(obs.cell_type))
    for split in splits:
        train, test = split["train"], split["test"]
        if set(train) & set(test):
            raise ValueError("Perturbation reference includes test donors.")
        marker_sets = {}
        for typ in types:
            mean, detection = profile(typ, train)
            other_means = [profile(other, train)[0] for other in types if other != typ]
            specificity = np.log1p(mean) - np.mean(np.log1p(other_means), axis=0)
            candidates = [i for i in np.argsort(-specificity, kind="stable")
                          if int(i) in joint_supported and feature_symbols[i] not in ALL_TARGETS and mean[i] > 0]
            selected = np.asarray(candidates[:10], int)
            marker_sets[typ] = selected
            markers_log.extend({"split": split["id"], "cell_type": typ, "gene_symbol": str(feature_symbols[i]),
                                "specificity": float(specificity[i]), "training_mean_cp10k": float(mean[i]),
                                "training_detection": float(detection[i]), "origin": "training_donor_type_specificity_within_joint_supported128"}
                               for i in selected)
        excluded = set(ALL_TARGETS) | {str(feature_symbols[i]) for s in marker_sets.values() for i in s}
        common_candidates = np.array([i for i, gene in enumerate(feature_symbols) if i in joint_supported and gene not in excluded], int)

        for source_type in types:
            source_mean, source_det = profile(source_type, train)
            source_features = np.c_[np.log1p(source_mean), source_det]
            scales = (np.maximum(source_features[common_candidates].std(axis=0), [1e-3, 1e-3])
                      if len(common_candidates) else np.array([1e-3, 1e-3]))
            for target_type in types:
                if source_type == target_type:
                    continue
                marker = marker_sets[target_type]
                unavailable = ("fewer_than_ten_supported_positive_training_markers" if len(marker) != 10
                               else "fewer_than_ten_distinct_nonmarker_matched_control_genes" if len(common_candidates) < len(marker) else None)
                if unavailable:
                    for donor in sorted(test):
                        for query in queries.get((donor, source_type), []):
                            c3.extend({"split": split["id"], "donor_id": donor,
                                       "source_type": source_type, "target_type": target_type,
                                       "query_index": int(query), "normalization": normalization,
                                       "marker_gain": np.nan, "control_gain": np.nan,
                                       "marker_minus_control_gain": np.nan,
                                       "matched_controls": matched_controls,
                                       "markers": ";".join(feature_symbols[marker]),
                                       "status": "not_estimable", "reason": unavailable}
                                      for normalization in normalizations)
                    continue
                target_mean = profile(target_type, train)[0][marker]
                weights = target_mean / target_mean.sum()
                pools = []
                for gene in marker:
                    distances = np.square((source_features[common_candidates] - source_features[gene]) / scales).sum(axis=1)
                    pools.append(common_candidates[np.argsort(distances, kind="stable")[:100]])
                rng = np.random.default_rng(_seed(seed, (dataset, split["id"], source_type, target_type, "C3")))
                bundles = []
                for _ in range(matched_controls):
                    bundle = []
                    for pool in pools:
                        candidate = [int(i) for i in pool if int(i) not in bundle]
                        bundle.append(int(rng.choice(candidate)))
                    bundles.append(np.asarray(bundle))
                use_group = group_meta.cell_type.eq(target_type) & group_meta.donor_id.isin(train)
                target_groups, target_values = group_meta.loc[use_group], group_z[use_group]
                center = .5 * (target_values[target_groups.y.to_numpy() == 0].mean(0)
                               + target_values[target_groups.y.to_numpy() == 1].mean(0))
                for donor in sorted(test):
                    for query in queries.get((donor, source_type), []):
                        original = counts.getrow(query).astype(np.float64)
                        changes = .01 * float(data["library_sizes"][query]) * weights
                        perturbed = _change(original, feature_indices[marker], changes)
                        for normalization in normalizations:
                            before = _cosine_distance(z[query], center)
                            target_z = predict(query, perturbed, normalization)
                            gain = before - _cosine_distance(target_z, center)
                            null = []
                            for index, bundle in enumerate(bundles):
                                changed = _change(original, feature_indices[bundle], changes)
                                null.append(before - _cosine_distance(predict(query, changed, normalization), center))
                            c3.append({"split": split["id"], "donor_id": donor, "source_type": source_type,
                                       "target_type": target_type, "query_index": int(query), "normalization": normalization,
                                       "marker_gain": gain, "control_gain": float(np.mean(null)),
                                       "marker_minus_control_gain": float(gain - np.mean(null)),
                                       "added_rna": float(changes.sum()), "matched_controls": len(null),
                                       "markers": ";".join(feature_symbols[marker]), "status": "computed"})

        for typ in types:
            local_meta = group_meta.loc[group_meta.cell_type.eq(typ)].reset_index(drop=True)
            local_z = group_z[group_meta.cell_type.eq(typ).to_numpy()]
            train_mask = local_meta.donor_id.isin(train).to_numpy()
            axis = (local_z[train_mask & local_meta.y.eq(1).to_numpy()].mean(0)
                    - local_z[train_mask & local_meta.y.eq(0).to_numpy()].mean(0))
            norm = np.linalg.norm(axis)
            unit = axis / norm if norm > 1e-20 else None
            mean, det = profile(typ, train, control=True)
            matching = np.c_[np.log1p(mean), det]
            candidates = np.array([i for i, gene in enumerate(feature_symbols) if i in joint_supported and gene not in excluded], int)
            scales = (np.maximum(matching[candidates].std(axis=0), [1e-3, 1e-3])
                      if len(candidates) else np.array([1e-3, 1e-3]))
            for gene in target_genes:
                for donor in sorted(test):
                    if int(obs.loc[obs.donor_id.eq(donor), "y"].iloc[0]) != 0:
                        continue
                    for query in queries.get((donor, typ), []):
                        original = counts.getrow(query).astype(np.float64)
                        for factor in factors:
                            base = {"split": split["id"], "donor_id": donor, "cell_type": typ,
                                    "query_index": int(query), "gene": gene, "factor": factor}
                            if gene not in lookup or gene not in features_lookup:
                                c4.extend({**base, "normalization": n, "status": "unsupported_gene"} for n in normalizations); continue
                            global_gene, local_gene = lookup[gene], features_lookup[gene]
                            amount = float(original[0, global_gene]) * (factor - 1)
                            if amount == 0:
                                c4.extend({**base, "normalization": n, "status": "zero_input_change", "actual_delta_count": 0} for n in normalizations); continue
                            if unit is None:
                                c4.extend({**base, "normalization": n, "status": "axis_undefined", "actual_delta_count": amount} for n in normalizations); continue
                            distance = np.square((matching[candidates] - matching[local_gene]) / scales).sum(1)
                            ranked = candidates[np.argsort(distance, kind="stable")]
                            valid = [int(i) for i in ranked if amount >= 0 or float(original[0, feature_indices[i]]) >= -amount]
                            control_genes = valid[:matched_controls]
                            if len(control_genes) < matched_controls:
                                c4.extend({**base, "normalization": n, "status": "insufficient_controls", "actual_delta_count": amount,
                                           "valid_controls": len(control_genes)} for n in normalizations); continue
                            perturbed = _change(original, [global_gene], [amount])
                            for normalization in normalizations:
                                changed_z = predict(query, perturbed, normalization)
                                delta = changed_z - z[query]
                                projection = float(delta @ unit)
                                null = []
                                for control in control_genes:
                                    control_row = _change(original, [feature_indices[control]], [amount])
                                    control_delta = predict(query, control_row, normalization) - z[query]
                                    null.append(float(control_delta @ unit))
                                null = np.asarray(null)
                                tolerance = max(1e-12, np.linalg.norm(delta) * 1e-8)
                                rank = float((np.count_nonzero(null < projection - tolerance)
                                              + .5*np.count_nonzero(np.abs(null-projection) <= tolerance)) / len(null))
                                c4.append({**base, "normalization": normalization, "status": "computed",
                                           "actual_delta_count": amount, "valid_controls": len(null),
                                           "axis_projection": projection, "control_projection": float(np.mean(null)),
                                           "projection_minus_control": float(projection - np.mean(null)),
                                           "matched_control_percentile": rank, "direction_positive": bool(projection > 0),
                                           "embedding_delta_norm": float(np.linalg.norm(delta)),
                                           "change_at_noise_floor": bool(np.max(np.abs(delta)) <= 10*noise_floor)})
                                controls_log.extend({"split": split["id"], "cell_type": typ, "query_index": int(query),
                                                     "target": gene, "control": str(feature_symbols[i]),
                                                     "factor": factor, "actual_delta_count": amount,
                                                     "normalization": normalization} for i in control_genes)
        # Durable split-level tables support monitoring and partial recovery.
        pd.DataFrame(c3).to_csv(output / "tables/c3_marker_effects.tsv.gz", sep="\t", index=False)
        pd.DataFrame(c4).to_csv(output / "tables/c4_target_effects.tsv", sep="\t", index=False)

    c3 = pd.DataFrame(c3); c4 = pd.DataFrame(c4)
    pd.DataFrame(noops).to_csv(output / "tables/perturbation_noop.tsv", sep="\t", index=False)
    pd.DataFrame(markers_log).to_csv(output / "tables/c3_markers.tsv", sep="\t", index=False)
    pd.DataFrame(controls_log).to_csv(output / "tables/c4_matched_controls.tsv.gz", sep="\t", index=False)
    c3_donor = (c3.groupby(["donor_id", "source_type", "target_type", "normalization"], observed=True)
                .marker_minus_control_gain.mean().reset_index())
    c3_donor.to_csv(output / "tables/c3_donor_effects.tsv", sep="\t", index=False)
    computed = c4.loc[c4.status.eq("computed")].copy()
    if not computed.empty:
        columns = ["axis_projection", "projection_minus_control", "matched_control_percentile", "embedding_delta_norm"]
        c4_donor = computed.groupby(["donor_id", "cell_type", "gene", "factor", "normalization"], observed=True)[columns].mean().reset_index()
        c4_donor.to_csv(output / "tables/c4_donor_effects.tsv", sep="\t", index=False)
    else:
        c4_donor = pd.DataFrame()
    primary_c3 = c3_donor.loc[c3_donor.normalization.eq("library_fixed")].groupby("donor_id").marker_minus_control_gain.mean().dropna()
    summary = {
        "status": "completed", "dataset": dataset, "split_id": split_id, "splits": len(splits),
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "marker_and_control_gene_universe": "joint_supported128_CGCompass_selected_nodes_shared_by_all_models",
        "joint_supported_gene_count": len(joint_supported),
        "query_cap_per_group_type": query_cap, "matched_controls": matched_controls,
        "c3_recipe": "1_percent_original_library_added_to_10_training_type_markers_and_exact_mass_controls",
        "c3_mean_donor_effect": float(primary_c3.mean()) if len(primary_c3) else None, "c3_positive_donors": int((primary_c3 > 0).sum()),
        "c3_donors": len(primary_c3), "c3_rows": len(c3), "c4_rows": len(c4),
        "c3_status_counts": c3.status.value_counts().to_dict(),
        "c3_registered_source_target_pairs": len(types) * (len(types) - 1),
        "c3_computed_source_target_pairs": int(c3.loc[c3.status.eq("computed"), ["source_type", "target_type"]].drop_duplicates().shape[0]),
        "c4_status_counts": c4.status.value_counts().to_dict(), "encoder_calls": calls+2*len(noops),
        "no_op_max_error": max(n["repeat_max_abs_error"] for n in noops),
        "baseline_max_abs_error":max(n['baseline_max_abs_error'] for n in noops),
        "noise_floor":noise_floor,
        "noise_floor_definition":"max(actual_repeat_max_abs_error,canonical_baseline_max_abs_error,1e-12)",
        "numerical_audit_version":"cpu_noop_force_v1",
        "no_op_force_if_adapter_supports":True,
        "elapsed_seconds": time.monotonic() - started,
        "graph_scope": "original_frozen_transductive_context; training_donor_rows_only_for_axes_centroids_and_matches",
        "causal_or_measured_response_validation": False,
        "normalizations": list(normalizations),
    }
    write_json(output / "metrics/perturbation.json", _finite_json(summary))
    _plot(c3_donor, c4_donor, output / "figures")
    return summary


def _plot(c3, c4, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    primary = c3.loc[c3.normalization.eq("library_fixed")]
    donor = primary.groupby("donor_id").marker_minus_control_gain.mean()
    ax.scatter(np.arange(len(donor)), donor.to_numpy(), s=18)
    ax.axhline(0, color="gray"); ax.set_xlabel("Independent donor/line"); ax.set_ylabel("Marker minus mass-matched control gain")
    fig.tight_layout(); fig.savefig(output / "c3_marker_mass_matched.png", dpi=160); plt.close(fig)
    if not c4.empty:
        part = c4.loc[c4.normalization.eq("library_fixed")]
        fig, ax = plt.subplots(figsize=(7, 4))
        genes = sorted(set(part.gene))
        for factor, local in part.groupby("factor"):
            means = local.groupby("gene").matched_control_percentile.mean().reindex(genes)
            ax.plot(genes, means, marker="o", label=f"factor={factor}")
        ax.axhline(.5, color="gray", linestyle="--"); ax.set_ylim(-.03, 1.03)
        ax.set_ylabel("Mass-matched-control percentile"); ax.legend()
        fig.tight_layout(); fig.savefig(output / "c4_target_specificity.png", dpi=160); plt.close(fig)
