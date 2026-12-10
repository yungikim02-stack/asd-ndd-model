"""Training-only raw-RNA gene coexpression assets, separate from completed v4.

This command constructs a graph and provenance report. It never trains E1/E2,
uses a diagnosis target, refits SysVI, or changes any completed experiment.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .workflow import atomic_npy, bind, digest, identity, now, read, resolve, save, sha

NAME = "coexpression_20261202"
UNIT_KEYS = ["donor_id", "dataset", "broad_cell_type", "coarse_region"]
META_COLUMNS = ["cell_id", "source_row", "donor_id", "dataset", "broad_cell_type",
                "coarse_region", "model_split"]


def output_paths(root, settings):
    result = {key: resolve(root, settings[key]) for key in ("assets", "output", "report", "logs")}
    for path in result.values():
        if not path.resolve().is_relative_to(Path(root).resolve()):
            raise ValueError("All new graph outputs must stay within v4")
        path.mkdir(parents=True, exist_ok=True)
    return result


class Progress:
    def __init__(self, path):
        self.path, self.started = Path(path), time.monotonic()

    def __call__(self, stage, **details):
        value = dict(complete=False, stage=stage, updated_KST=now(), pid=os.getpid(),
                     elapsed_seconds=round(time.monotonic() - self.started, 2),
                     model_training=False, computation_device="CPU")
        value.update(details)
        save(self.path, value)
        print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def selected_count_chunks(filename, selected_rows, chunk_size=1024):
    """Read RNA payload only for selected rows of a backed CSR H5AD.

    The complete pointer vector is structural metadata. Data/indices payload is
    fetched for contiguous runs of selected training rows only, never for a
    bounding interval containing held-out rows.
    """
    import h5py
    import numpy as np
    from scipy import sparse

    supplied = np.asarray(selected_rows)
    if not np.issubdtype(supplied.dtype, np.integer) or supplied.dtype == np.bool_:
        raise ValueError("Selected source rows must contain integer indices")
    rows = supplied.astype(np.int64, copy=False)
    if rows.ndim != 1 or len(rows) == 0 or (np.diff(rows) <= 0).any():
        raise ValueError("Selected training source rows must be unique and increasing")
    if chunk_size < 1:
        raise ValueError("Positive row chunk size required")
    with h5py.File(filename, "r") as handle:
        node = handle["X"]
        if node.attrs.get("encoding-type") != "csr_matrix":
            raise ValueError("Raw RNA X must use backed CSR storage")
        shape = tuple(map(int, node.attrs["shape"]))
        if rows[0] < 0 or rows[-1] >= shape[0]:
            raise ValueError("Selected source row outside RNA matrix")
        pointers = node["indptr"][:]
        for offset in range(0, len(rows), chunk_size):
            current = rows[offset:offset + chunk_size]
            cuts = np.r_[0, np.flatnonzero(np.diff(current) != 1) + 1, len(current)]
            values, columns = [], []
            for first, stop in zip(cuts[:-1], cuts[1:]):
                left, right = int(pointers[current[first]]), int(pointers[current[stop-1] + 1])
                values.append(node["data"][left:right])
                columns.append(node["indices"][left:right])
            sizes = pointers[current + 1] - pointers[current]
            local_pointers = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
            matrix = sparse.csr_matrix((np.concatenate(values), np.concatenate(columns),
                                        local_pointers), shape=(len(current), shape[1]))
            yield offset, current, matrix


def build_training_pseudobulk(root, settings, folders, binding, progress):
    import anndata as ad
    import numpy as np
    import pandas as pd
    from scipy import sparse

    marker = folders["output"] / "pseudobulk_manifest.json"
    if marker.exists() and read(marker).get("complete"):
        previous = read(marker)
        if previous["execution_binding"] != binding:
            raise ValueError("Pseudobulk cache protocol changed")
        for filename, h in previous["outputs_sha256"].items():
            if sha(folders["output"] / filename) != h:
                raise ValueError("Completed pseudobulk cache changed")
        return (np.load(folders["output"] / "pseudobulk_counts.npy", mmap_mode="r"),
                pd.read_csv(folders["output"] / "all_training_units.tsv", sep="\t", keep_default_na=False),
                pd.read_csv(folders["assets"] / "nodes.tsv", sep="\t", keep_default_na=False))

    metadata = pd.read_csv(resolve(root, settings["source_metadata"]), sep="\t",
                           usecols=META_COLUMNS, keep_default_na=False)
    if metadata.groupby("donor_id").model_split.nunique().max() != 1:
        raise ValueError("Donors cross source train/validation/test partitions")
    training = metadata.loc[metadata.model_split.eq("train")].copy().sort_values("source_row")
    if len(training) != settings["expected_train_cells"] or training.donor_id.nunique() != settings["expected_train_donors"]:
        raise ValueError("Expected original retained training cohort: 55 donors, 41,638 cells")
    if training.donor_id.isin(settings["excluded_donors"]).any() or not training.cell_id.is_unique:
        raise ValueError("Excluded or duplicate training cell")
    source = ad.read_h5ad(settings["source_data"], backed="r")
    try:
        if tuple(source.shape) != tuple(settings["expected_source_shape"]):
            raise ValueError("Source RNA shape changed")
        genes = pd.read_csv(resolve(root, settings["source_genes"]), sep="\t").gene_id.astype(str)
        if not np.array_equal(genes, source.var_names.astype(str)):
            raise ValueError("All 30,031 input genes and exact order must remain")
        source_rows = training.source_row.to_numpy(dtype=np.int64)
        if not np.array_equal(source.obs_names[source_rows].astype(str), training.cell_id):
            raise ValueError("Training RNA/metadata cell order changed")
        observed = source.obs.iloc[source_rows]
        for column in ("age", "sex"):
            training[column] = observed[column].to_numpy()
        training["age"] = pd.to_numeric(training.age, errors="raise")
        if not np.isfinite(training.age).all() or training.sex.astype(str).str.strip().eq("").any():
            raise ValueError("Unexpected missing age/sex")
        for column in ("age", "sex"):
            if training.groupby("donor_id")[column].nunique().max() != 1:
                raise ValueError("Conflicting donor covariates across source studies")
        nodes = source.var.reset_index().rename(columns={source.var.index.name or "index": "gene_id"})
        nodes["gene_id"] = genes.to_numpy()
        nodes = nodes[["gene_id", "symbol", "biotype", "chr"]]
        nodes.to_csv(folders["assets"] / "nodes.tsv", sep="\t", index=False)
    finally:
        source.file.close()
    training["unit_index"] = training.groupby(UNIT_KEYS, sort=True).ngroup()
    units = training.groupby("unit_index", sort=True).agg(
        donor_id=("donor_id", "first"), dataset=("dataset", "first"),
        broad_cell_type=("broad_cell_type", "first"), coarse_region=("coarse_region", "first"),
        age=("age", "first"), sex=("sex", "first"), cells=("cell_id", "size")).reset_index()
    if not np.array_equal(units.unit_index, np.arange(len(units))):
        raise ValueError("Unit aggregation order changed")
    counts = np.zeros((len(units), len(nodes)), dtype=np.float64)
    training.reset_index(drop=True, inplace=True)
    payload_sha = hashlib.sha256()
    for offset, rows, chunk in selected_count_chunks(settings["source_data"],
            training.source_row.to_numpy(), settings["raw_count_chunk_cells"]):
        values = chunk.data
        if not np.isfinite(values).all() or (values < 0).any() or not np.array_equal(values, np.rint(values)):
            raise ValueError("Graph requires exact finite nonnegative raw RNA counts")
        payload_sha.update(rows.tobytes()); payload_sha.update(chunk.indptr.tobytes())
        payload_sha.update(chunk.indices.tobytes()); payload_sha.update(values.tobytes())
        selected = training.unit_index.to_numpy()[offset:offset + len(rows)]
        local_units, inverse = np.unique(selected, return_inverse=True)
        operator = sparse.csr_matrix((np.ones(len(rows)), (inverse, np.arange(len(rows)))),
                                     shape=(len(local_units), len(rows)))
        counts[local_units] += (operator @ chunk).toarray()
        if offset == 0 or (offset // settings["raw_count_chunk_cells"]) % 8 == 0 or offset+len(rows) == len(training):
            progress("aggregating_training_RNA", processed_cells=offset+len(rows),
                     total_cells=len(training), donors=training.donor_id.nunique())
    if (counts.sum(1) <= 0).any() or not np.array_equal(counts, np.rint(counts)):
        raise ValueError("Invalid training pseudobulk raw counts")
    atomic_npy(folders["output"] / "pseudobulk_counts.npy", counts)
    units.to_csv(folders["output"] / "all_training_units.tsv", sep="\t", index=False)
    training[META_COLUMNS + ["unit_index", "age", "sex"]].to_csv(
        folders["output"] / "training_cells.tsv", sep="\t", index=False)
    files = ["pseudobulk_counts.npy", "all_training_units.tsv", "training_cells.tsv"]
    save(marker, dict(complete=True, execution_binding=binding, cells=len(training),
        donors=training.donor_id.nunique(), units=len(units), genes=len(nodes),
        counts_payload_sha256=payload_sha.hexdigest(), only_training_RNA_payload_read=True,
        diagnosis_used_for_graph=False, sysvi_embedding_used=False,
        outputs_sha256={name: sha(folders["output"] / name) for name in files}))
    return counts, units, nodes


def donor_means(values, units):
    import numpy as np
    donors = sorted(units.donor_id.unique())
    inverse = __import__("pandas").Categorical(units.donor_id, categories=donors).codes
    result = np.zeros((len(donors), values.shape[1]), dtype=np.float64)
    np.add.at(result, inverse, values)
    result /= np.bincount(inverse, minlength=len(donors))[:, None]
    return result, donors


def candidate_correlations(profiles, edges, block_size=8192):
    import numpy as np
    centered = np.asarray(profiles, dtype=np.float64) - np.mean(profiles, axis=0)
    norms = np.linalg.norm(centered, axis=0)
    normalized = np.zeros_like(centered)
    valid = norms > 1e-12
    normalized[:, valid] = centered[:, valid] / norms[valid]
    result = np.full(edges.shape[1], np.nan)
    for start in range(0, len(result), block_size):
        stop = min(start + block_size, len(result))
        first, second = edges[:, start:stop]
        values = np.einsum("ij,ij->j", normalized[:, first], normalized[:, second])
        values[~(valid[first] & valid[second])] = np.nan
        result[start:stop] = np.clip(values, -1, 1)
    return result


def network_for_type(root, settings, folders, binding, counts, units, nodes,
                     cell_type, slug, position, map_keys, progress):
    import numpy as np
    import pandas as pd
    from .coexpression_core import (donor_balanced_residuals, positive_mutual_knn,
                                   bootstrap_edge_stability)
    folder = folders["output"] / slug
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "manifest.json"
    if marker.exists() and read(marker).get("complete"):
        previous = read(marker)
        if previous["execution_binding"] != binding:
            raise ValueError("Cell-type graph cache binding changed")
        for name, h in previous["outputs_sha256"].items():
            if sha(folder / name) != h:
                raise ValueError("Completed cell-type graph changed")
        return previous["statistics"], pd.read_csv(folder / "edges.tsv", sep="\t")
    selected = units.loc[units.broad_cell_type.eq(cell_type)].copy()
    selected["exclusion"] = ""
    small = selected.cells.lt(settings["minimum_cells_per_unit"])
    selected.loc[small, "exclusion"] = "fewer_than_minimum_cells"
    eligible = selected.loc[~small]
    n = eligible.groupby(["dataset", "coarse_region"]).donor_id.transform("nunique")
    insufficient = eligible.index[n.lt(settings["minimum_donors_per_study_region"])]
    selected.loc[insufficient, "exclusion"] = "insufficient_study_region_donors"
    selected.to_csv(folder / "unit_inclusion.tsv", sep="\t", index=False)
    kept = selected.loc[selected.exclusion.eq("")].copy().reset_index(drop=True)
    raw = np.asarray(counts[kept.unit_index.to_numpy()], dtype=np.float64)
    CPM = raw * (1e6 / raw.sum(1))[:, None]
    average_CPM, donor_ids = donor_means(CPM, kept)
    needed = int(np.ceil(settings["minimum_donor_expression_fraction"] * len(donor_ids)))
    expressed_donors = (average_CPM >= settings["minimum_CPM"]).sum(0)
    gene_keep = expressed_donors >= needed
    indices = np.flatnonzero(gene_keep)
    if len(indices) < 2:
        raise ValueError("Insufficient expressed genes for a coexpression graph")
    progress("fitting_training_covariates", cell_type=cell_type, donors=len(donor_ids),
             units=len(kept), eligible_genes=len(indices))
    adjusted = donor_balanced_residuals(np.log2(CPM[:, indices] + 1), kept,
                                      nonlinear_age=True)
    if donor_ids != adjusted["donor_ids"]:
        raise ValueError("Donor profile order changed")
    # Do not magnify numerical residuals or almost constant expression into
    # large Pearson correlations after removing study/age/sex effects.
    residual_std = np.std(adjusted["profiles"], axis=0, ddof=1)
    variable = residual_std >= settings["minimum_residual_donor_std"]
    expression_indices = indices.copy()
    indices = indices[variable]
    adjusted["profiles"] = adjusted["profiles"][:, variable]
    adjusted["unit_residuals"] = adjusted["unit_residuals"][:, variable]
    if len(indices) < 2:
        raise ValueError("Insufficient variable genes after nuisance adjustment")
    atomic_npy(folder / "donor_residual_profiles.npy", adjusted["profiles"])
    atomic_npy(folder / "eligible_gene_indices.npy", indices)
    pd.DataFrame({"donor_id": donor_ids}).to_csv(folder / "donors.tsv", sep="\t", index=False)
    save(folder / "covariate_design.json", adjusted["design_summary"])
    gene_audit = nodes[["gene_id", "symbol"]].copy()
    gene_audit["expressed_donors"] = expressed_donors
    gene_audit["minimum_required_donors"] = needed
    gene_audit["eligible_expression"] = gene_keep
    gene_audit["residual_donor_std"] = np.nan
    gene_audit.loc[expression_indices, "residual_donor_std"] = residual_std
    gene_audit["eligible_residual_variance"] = False
    gene_audit.loc[indices, "eligible_residual_variance"] = True
    callback = lambda event: progress(event.pop("stage"), cell_type=cell_type, **event)
    candidate = positive_mutual_knn(adjusted["profiles"], k=settings["top_k"],
        min_r=settings["minimum_correlation"], block_size=settings["correlation_block_genes"],
        progress=callback)
    gene_audit["nonconstant_after_adjustment"] = False
    gene_audit.loc[indices, "nonconstant_after_adjustment"] = candidate["nonconstant_genes"]
    gene_audit.to_csv(folder / "gene_inclusion.tsv", sep="\t", index=False)
    local_edges = candidate["edge_index"]
    support = np.zeros(local_edges.shape[1], dtype=np.int64)
    study_values, study_sizes = {}, {}
    for study in sorted(kept.dataset.unique()):
        pick = kept.dataset.eq(study).to_numpy()
        profiles, study_donors = donor_means(adjusted["unit_residuals"][pick], kept.loc[pick])
        study_sizes[study] = len(study_donors)
        if len(study_donors) >= settings["minimum_study_donors"]:
            correlations = candidate_correlations(profiles, local_edges)
            support += np.isfinite(correlations) & (correlations >= settings["minimum_study_correlation"])
            study_values[study] = correlations
    study_ok = support >= settings["minimum_supporting_studies"]
    surviving = local_edges[:, study_ok]
    progress("checking_training_study_consistency", cell_type=cell_type,
             mutual_candidates=local_edges.shape[1], study_consistent_candidates=surviving.shape[1])
    bootstrap = bootstrap_edge_stability(adjusted["profiles"], surviving,
        replicates=settings["bootstrap_replicates"], seed=settings["seed"]+position,
        correlation_threshold=settings["bootstrap_correlation_threshold"],
        min_fraction=settings["bootstrap_minimum_support"],
        min_lower=settings["bootstrap_minimum_q05"],
        min_valid_fraction=settings["bootstrap_minimum_valid_fraction"],
        batch_edges=settings["bootstrap_block_edges"], progress=callback)
    atomic_npy(folder / "bootstrap_donor_counts.npy", bootstrap["donor_counts"])
    evidence = pd.DataFrame({"source_index": indices[local_edges[0]],
        "target_index": indices[local_edges[1]], "correlation": candidate["correlation"],
        "study_support": support, "study_consistent": study_ok})
    for study, correlations in study_values.items():
        evidence[f"r_{study}"] = correlations
    for field in ("support_fraction", "valid_fraction", "q05", "q50", "q95"):
        evidence[field] = np.nan
        evidence.loc[study_ok, field] = bootstrap[field]
    evidence["retained"] = False
    evidence.loc[study_ok, "retained"] = bootstrap["keep"]
    evidence.to_csv(folder / "candidate_evidence.tsv", sep="\t", index=False)
    edges = evidence.loc[evidence.retained].copy().reset_index(drop=True)
    edges["source_gene"] = nodes.gene_id.to_numpy()[edges.source_index.to_numpy()]
    edges["target_gene"] = nodes.gene_id.to_numpy()[edges.target_index.to_numpy()]
    edges["cell_type"] = cell_type
    edges.to_csv(folder / "edges.tsv", sep="\t", index=False)
    global_pairs = edges[["source_index", "target_index"]].to_numpy(dtype=np.int64).T
    connected = len(np.unique(global_pairs))
    keys = global_pairs[0] * len(nodes) + global_pairs[1]
    stats = dict(cell_type=cell_type, donors=len(donor_ids), units=len(kept),
        cells=int(kept.cells.sum()), eligible_genes=len(indices),
        expression_eligible_genes=len(expression_indices),
        nonconstant_genes=int(candidate["nonconstant_genes"].sum()),
        mutual_candidates=local_edges.shape[1], study_consistent_candidates=surviving.shape[1],
        edges=len(edges), connected_genes=connected, isolates=len(nodes)-connected,
        mapkg_overlap_edges=int(np.isin(keys, map_keys).sum()),
        study_donors=study_sizes, nuisance_rank=adjusted["design_summary"]["nuisance_rank"],
        excluded_units=selected.loc[selected.exclusion.ne(""), "exclusion"].value_counts().to_dict())
    tracked = ["unit_inclusion.tsv", "donor_residual_profiles.npy", "eligible_gene_indices.npy",
        "donors.tsv", "covariate_design.json", "gene_inclusion.tsv", "bootstrap_donor_counts.npy",
        "candidate_evidence.tsv", "edges.tsv"]
    save(marker, dict(complete=True, execution_binding=binding, statistics=stats,
        donor_ids=donor_ids, diagnosis_used=False,
        outputs_sha256={name: sha(folder / name) for name in tracked}))
    progress("cell_type_graph_complete", **stats)
    return stats, edges


def package_graph(root, settings, folders, nodes, per_type, statistics, binding, sources, progress):
    import numpy as np
    import pandas as pd
    all_edges = pd.concat(per_type, ignore_index=True)
    group = all_edges.groupby(["source_index", "target_index"], sort=True)
    edges = group.agg(weight=("correlation", "max"), cell_type_count=("cell_type", "nunique"),
                      cell_types=("cell_type", lambda x: "|".join(sorted(set(x))))).reset_index()
    pairs = edges[["source_index", "target_index"]].to_numpy(dtype=np.int64).T
    if pairs.size and ((pairs[0] >= pairs[1]).any() or (pairs < 0).any() or pairs.max() >= len(nodes)):
        raise ValueError("Graph endpoints must be unique canonical u<v RNA indices")
    edges["source_gene"] = nodes.gene_id.to_numpy()[pairs[0]]
    edges["target_gene"] = nodes.gene_id.to_numpy()[pairs[1]]
    edges["relation"] = "coexpressed_with"
    edges.to_csv(folders["assets"] / "edges.tsv", sep="\t", index=False)
    atomic_npy(folders["assets"] / "gg_index.npy", pairs)
    atomic_npy(folders["assets"] / "gg_weight.npy", edges.weight.to_numpy(dtype=np.float32))
    degree = np.bincount(pairs.ravel(), minlength=len(nodes))
    node_table = nodes.copy(); node_table["coexpression_degree"] = degree
    node_table.to_csv(folders["assets"] / "nodes.tsv", sep="\t", index=False)
    old = np.load(resolve(root, settings["source_gg_index"]))
    old_keys = np.sort(old, axis=0)[0] * len(nodes) + np.sort(old, axis=0)[1]
    old_keys = np.unique(old_keys)
    keys = pairs[0] * len(nodes) + pairs[1]
    union = dict(edges=len(edges), connected_genes=int((degree > 0).sum()),
        isolates=int((degree == 0).sum()), mapkg_edges=len(old_keys),
        overlap_edges=int(np.isin(keys, old_keys).sum()), maximum_degree=int(degree.max()),
        median_degree=float(np.median(degree)))
    # Keep existing node/disease knowledge as references, with byte hashes.
    references = {key: identity(resolve(root, settings[key]), True) for key in (
        "source_features", "source_dg_index", "source_dg_weight", "source_relation_features")}
    save(folders["assets"] / "unchanged_knowledge_references.json", references)
    relations = pd.DataFrame({"relation_index": [0, 1],
        "relation": ["coexpressed_with", "existing_disease_gene_association"],
        "text": [settings["coexpression_relation_text"], "Unchanged: original disease-gene relation feature row 1"]})
    relations.to_csv(folders["assets"] / "relation_texts.tsv", sep="\t", index=False)
    progress("encoding_coexpression_relation", genes=len(nodes), edges=len(edges))
    project = Path(root).parents[1]
    sys.path.insert(0, str(project / "Model_development/v0/src"))
    sys.path.insert(0, str(project / "Model_development/v0/scripts"))
    from prepare_prior import verify_biobert_assets
    from biobert_graph_contrastive.priors import encode_descriptions
    # A single frozen text vector, no optimizer or patient target; CPU only.
    import torch
    torch.set_num_threads(settings["cpu_threads"])
    encoder_assets = verify_biobert_assets(settings["biobert_path"])
    relation_feature, encoder_metadata = encode_descriptions(["gene_coexpression"],
        [settings["coexpression_relation_text"]], settings["biobert_path"],
        batch_size=1, max_length=256, device="cpu", local_files_only=True,
        do_lower_case=False)
    relation_feature /= np.linalg.norm(relation_feature, axis=1, keepdims=True)
    encoder_metadata["verified_official_assets"] = encoder_assets
    old_relations = np.load(resolve(root, settings["source_relation_features"]))
    relation_features = np.array(old_relations, copy=True)
    relation_features[0] = relation_feature[0]
    if not np.array_equal(relation_features[1], old_relations[1]):
        raise ValueError("Existing disease-gene relation vector must remain exact")
    atomic_npy(folders["assets"] / "relation_text_features.npy", relation_features)
    summary = dict(complete=True, completed_KST=now(), nodes=len(nodes), train_donors=55,
        train_cells=41638, cell_type_stats=statistics, union=union, protocol_hash=binding,
        settings=settings, diagnosis_used_for_graph=False, heldout_expression_used=False,
        sysvi_used_for_graph=False, model_training_performed=False,
        patient_RNA_used_for_graph=True, external_knowledge_only_E1_if_used_later=False,
        node_features_changed=False, disease_gene_edges_changed=False,
        source_identity=sources, unchanged_knowledge_references=references,
        relation_encoder=encoder_metadata, union_degree_limit="At most 10 per gene per cell type; union may have degree up to 30",
        other_output_paths={"nodes": str(folders["assets"] / "nodes.tsv"),
                            "edges": str(folders["assets"] / "edges.tsv")})
    save(folders["report"] / "graph_summary.json", summary)
    tracked = ["nodes.tsv", "edges.tsv", "gg_index.npy", "gg_weight.npy",
               "unchanged_knowledge_references.json", "relation_texts.tsv", "relation_text_features.npy"]
    save(folders["assets"] / "graph_manifest.json", dict(**summary,
        outputs_sha256={name: sha(folders["assets"] / name) for name in tracked}))
    return summary


def execute(root, settings):
    root = Path(root).resolve(); folders = output_paths(root, settings)
    lock = (folders["report"] / "worker.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    progress = Progress(folders["report"] / "status.json")
    import numpy as np
    from threadpoolctl import threadpool_limits
    sources = {key: identity(resolve(root, settings[key]), True) for key in (
        "source_metadata", "source_genes", "source_features", "source_gg_index",
        "source_dg_index", "source_dg_weight", "source_relation_features")}
    sources["source_data"] = identity(settings["source_data"])
    sources["implementation"] = {name: identity(Path(root) / "src/disease_text_views" / name, True)
                                  for name in ("coexpression.py", "coexpression_core.py")}
    binding = bind(folders["output"] / "protocol_identity.json",
                   dict(settings=settings, source_identity=sources))
    progress("preparing_training_pseudobulk", protocol_hash=binding)
    with threadpool_limits(limits=settings["cpu_threads"]):
        counts, units, nodes = build_training_pseudobulk(root, settings, folders, binding, progress)
        source_pairs = np.sort(np.load(resolve(root, settings["source_gg_index"])), axis=0)
        map_keys = np.unique(source_pairs[0] * len(nodes) + source_pairs[1])
        statistics, frames = [], []
        for position, (cell_type, slug) in enumerate(zip(settings["cell_types"], settings["cell_type_slugs"])):
            stats, frame = network_for_type(root, settings, folders, binding, counts,
                units, nodes, cell_type, slug, position, map_keys, progress)
            statistics.append(stats); frames.append(frame)
        summary = package_graph(root, settings, folders, nodes, frames, statistics,
                                binding, sources, progress)
    progress("writing_graph_report", **summary["union"])
    from .coexpression_report import write_report
    rendered = write_report(root, settings, summary)
    # Existing input statistics/bytes must stay unchanged after graph construction.
    for key, before in sources.items():
        if key == "implementation":
            continue
        after = identity(resolve(root, settings[key]), "sha256" in before)
        if before != after:
            raise ValueError(f"Read-only source changed during graph construction: {key}")
    final = dict(complete=True, completed_KST=now(), genes=len(nodes), **summary["union"],
        report=rendered["report"], source_data_modified=False,
        diagnosis_used_for_graph=False, validation_or_test_expression_used=False,
        model_training_performed=False, protocol_hash=binding)
    save(folders["report"] / "final_verification.json", final)
    progress("complete", **final)
    return 0


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--config", type=Path, default=root / f"configs/{NAME}.json")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv); settings = read(args.config)
    folders = output_paths(args.root, settings)
    if args.status:
        status = folders["report"] / "status.json"
        print(json.dumps(read(status) if status.exists() else {"stage": "not_started"},
                         ensure_ascii=False, indent=2)); return 0
    if args.detach and not args.worker:
        launch = folders["report"] / "launch.json"
        if launch.exists():
            previous = read(launch)
            try:
                process = Path("/proc") / str(previous["pid"])
                if str(Path(args.root).resolve()) in (process/"cmdline").read_bytes().decode().replace("\0", " "):
                    print(json.dumps(previous, ensure_ascii=False, indent=2)); return 0
            except OSError:
                pass
        logfile = folders["logs"] / "workflow.log"
        command = [sys.executable, "-u", str(Path(args.root) / "scripts/01_02_prepare_coexpression.py"),
                   "--worker", "--root", str(args.root), "--config", str(args.config)]
        threads = str(settings["cpu_threads"])
        environment = dict(os.environ, OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
                           MKL_NUM_THREADS=threads, PYTHONUNBUFFERED="1")
        with logfile.open("a") as stream:
            child = subprocess.Popen(command, cwd=args.root, env=environment,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        save(launch, dict(pid=child.pid, started_KST=now(), command=command,
                          log=str(logfile), survives_disconnect=True, model_training=False))
        print(json.dumps(read(launch), ensure_ascii=False, indent=2)); return 0
    try:
        return execute(args.root, settings)
    except BaseException as error:
        save(folders["report"] / "failure.json", dict(complete=False, stage="failed",
            failed_KST=now(), pid=os.getpid(), error=repr(error)))
        raise
