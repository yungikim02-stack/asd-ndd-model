"""Deterministic, equal-budget graph assets for the R0--R4 edge screen.

This module reads completed external/coexpression assets only.  It never opens
patient RNA, fits a graph, initializes CUDA or trains a model.  All three model
seeds reuse one fixed graph selection.  Original confidence/correlation scores
are not used as loss weights in this initial screen.
"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ARMS = ("R0", "R1", "R2", "R3", "R4")
_MAX_NODES = 3_037_000_499  # n*n must fit in a signed int64 without collisions.


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def canonical_pair_keys(index, num_nodes):
    """Canonicalize undirected pairs with exact, overflow-checked integer keys.

    Input order and duplicate/reverse records have no effect on selection.
    Self links are rejected rather than silently changed into prediction edges.
    """
    num_nodes = _positive_integer(num_nodes, "num_nodes")
    if num_nodes > _MAX_NODES:
        raise ValueError("num_nodes is too large for collision-free int64 pair keys")
    value = np.asarray(index)
    if value.ndim != 2 or value.shape[0] != 2:
        raise ValueError("Edge index must have shape [2, edges]")
    if not np.issubdtype(value.dtype, np.integer) or value.dtype == np.bool_:
        raise ValueError("Edge indices must be integers")
    if value.size and ((value < 0).any() or (value >= num_nodes).any()):
        raise ValueError("Edge endpoint outside the unchanged gene universe")
    value = np.sort(value.astype(np.int64, copy=False), axis=0)
    if value.shape[1] and (value[0] == value[1]).any():
        raise ValueError("GG prediction edges must not contain self links")
    return np.unique(value[0] * np.int64(num_nodes) + value[1])


def _from_keys(keys, num_nodes):
    keys = np.sort(np.asarray(keys, dtype=np.int64))
    return np.stack((keys // num_nodes, keys % num_nodes))


def select_graphs(map_index, coexpr_index, num_nodes, seed=20261202, budget=50000):
    """Return ``(graphs, stats)`` for the five predeclared screen arms.

    R2/R3 use ``budget`` distinct pairs; R4 uses half allocated to each source.
    The R4 allocation rule is explicit: take the first half of the MAP-KG
    permutation, then take the first half of the independently permuted
    coexpression pool that is not already selected.  This deterministic priority
    prevents overlap from shrinking the budget; it is not a preference inferred
    from any outcome.  Source membership is later preserved independently of
    allocation, so a pair can retain both forms of evidence but is sampled once.
    """
    num_nodes = _positive_integer(num_nodes, "num_nodes")
    budget = _positive_integer(budget, "budget")
    if budget % 2:
        raise ValueError("Equal-source R4 requires an even GG budget")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("graph seed must be a nonnegative integer")
    map_keys = canonical_pair_keys(map_index, num_nodes)
    coexpr_keys = canonical_pair_keys(coexpr_index, num_nodes)
    if len(map_keys) < budget or len(coexpr_keys) < budget:
        raise ValueError("Both graph sources must contain at least the requested budget")
    map_stream, coexpr_stream = np.random.SeedSequence(int(seed)).spawn(2)
    map_order = np.random.default_rng(map_stream).permutation(map_keys)
    coexpr_order = np.random.default_rng(coexpr_stream).permutation(coexpr_keys)
    half = budget // 2
    allocated_map = map_order[:half]
    allocated_coexpr = coexpr_order[~np.isin(coexpr_order, allocated_map)][:half]
    if len(allocated_coexpr) != half:
        raise ValueError("Insufficient distinct source pairs for equal-source R4")
    selected = {
        "R0": np.empty(0, dtype=np.int64),
        "R1": np.empty(0, dtype=np.int64),
        "R2": map_order[:budget],
        "R3": coexpr_order[:budget],
        "R4": np.r_[allocated_map, allocated_coexpr],
    }
    graphs, arms = {}, {}
    for arm, keys in selected.items():
        index = _from_keys(keys, num_nodes)
        recovered = canonical_pair_keys(index, num_nodes)
        if len(recovered) != len(keys):
            raise RuntimeError("Graph sampling introduced duplicate prediction pairs")
        graphs[arm] = index
        connected = len(np.unique(index))
        map_support = np.isin(recovered, map_keys)
        coexpr_support = np.isin(recovered, coexpr_keys)
        arms[arm] = {
            "gg_edges": int(index.shape[1]),
            "connected_genes": int(connected),
            "isolated_genes": int(num_nodes - connected),
            "allocated_mapkg_pairs": budget if arm == "R2" else half if arm == "R4" else 0,
            "allocated_coexpression_pairs": budget if arm == "R3" else half if arm == "R4" else 0,
            "pairs_supported_by_mapkg": int(map_support.sum()),
            "pairs_supported_by_coexpression": int(coexpr_support.sum()),
            "pairs_supported_by_both_sources": int((map_support & coexpr_support).sum()),
        }
    stats = {
        "graph_seed": int(seed), "gg_budget": budget, "nodes": num_nodes,
        "mapkg_unique_pairs": len(map_keys), "coexpression_unique_pairs": len(coexpr_keys),
        "full_source_overlap_pairs": int(np.intersect1d(map_keys, coexpr_keys).size),
        "R4_overlap_policy": "MAP half first; coexpression skips selected MAP pairs and replenishes to its half budget",
        "R4_coexpression_candidates_skipped": int(np.isin(coexpr_order[:
            int(np.flatnonzero(np.isin(coexpr_order, allocated_coexpr))[-1]) + 1], allocated_map).sum()),
        "same_graphs_for_all_model_seeds": True,
        "weights": "unit weights; source scores not treated as calibrated common probabilities",
        "arms": arms,
    }
    return graphs, stats


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    os.replace(temporary, path)


def _save_array(path, values):
    path = Path(path)
    with path.with_name(path.name + ".partial").open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    os.replace(path.with_name(path.name + ".partial"), path)


def _resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def _genes(path):
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if "gene_id" not in (reader.fieldnames or []):
            raise ValueError("Gene table must have a gene_id column")
        genes = [row["gene_id"] for row in reader]
    if not genes or len(set(genes)) != len(genes) or any(not g for g in genes):
        raise ValueError("Gene order must contain unique nonempty identifiers")
    return genes


def _validate_dg(index, num_genes, num_diseases):
    value = np.asarray(index)
    if value.ndim != 2 or value.shape[0] != 2:
        raise ValueError("DG edge index must have shape [2, edges]")
    if not np.issubdtype(value.dtype, np.integer) or value.dtype == np.bool_:
        raise ValueError("DG indices must be integers")
    if value.size and ((value < 0).any() or (value[0] >= num_diseases).any()
                       or (value[1] >= num_genes).any()):
        raise ValueError("DG endpoint outside unchanged disease/gene universe")
    value = value.astype(np.int64, copy=False)
    keys = value[0] * np.int64(num_genes) + value[1]
    if len(np.unique(keys)) != len(keys):
        raise ValueError("Original DG graph contains duplicate typed pairs")
    return value


def prepare_assets(root, settings, progress=None):
    """Write and verify graph-only assets; return the complete manifest dict.

    Only explicitly generated files are hashed.  The parent workflow may add
    shared relation features under ``shared/`` without changing this manifest.
    """
    root = Path(root).resolve()
    encoded = _resolve(root, settings.get("source_encoded_assets", "assets/encoded_text_20261202"))
    coexpr = _resolve(root, settings.get("source_coexpression_assets", "assets/coexpression_20261202"))
    genes_path = _resolve(root, settings.get("source_genes", "results/disease_text_views_20261202/genes.tsv"))
    output = _resolve(root, settings.get("edge_assets", "assets/edge_screen_20261202")).resolve()
    if (not output.is_relative_to(root / "assets")
            or output == (root / "assets") or output in (encoded.resolve(), coexpr.resolve())
            or encoded.resolve().is_relative_to(output) or coexpr.resolve().is_relative_to(output)
            or output.is_relative_to(encoded.resolve()) or output.is_relative_to(coexpr.resolve())):
        raise ValueError("New screen assets must use a separate directory inside v4/assets")
    old_encoded = _read(encoded / "encoded_manifest.json")
    old_coexpr = _read(coexpr / "graph_manifest.json")
    if not old_encoded.get("complete") or not old_coexpr.get("complete"):
        raise ValueError("Both original graph assets must be complete")
    if (old_coexpr.get("diagnosis_used_for_graph") is not False
            or old_coexpr.get("heldout_expression_used") is not False
            or old_coexpr.get("sysvi_used_for_graph") is not False):
        raise ValueError("Coexpression source must be diagnosis-free and training-RNA only")
    paths = {
        "genes": genes_path, "mapkg_index": encoded / "gg_index.npy",
        "dg_index": encoded / "dg_index.npy", "coexpression_edges": coexpr / "edges.tsv",
        "coexpression_index": coexpr / "gg_index.npy", "coexpression_nodes": coexpr / "nodes.tsv",
        "encoded_manifest": encoded / "encoded_manifest.json", "coexpression_manifest": coexpr / "graph_manifest.json",
    }
    source_sha = {name: _sha(path) for name, path in paths.items()}
    for name, original, key in (
            ("mapkg_index", old_encoded, "gg_index.npy"),
            ("dg_index", old_encoded, "dg_index.npy"),
            ("coexpression_edges", old_coexpr, "edges.tsv"),
            ("coexpression_index", old_coexpr, "gg_index.npy"),
            ("coexpression_nodes", old_coexpr, "nodes.tsv")):
        if source_sha[name] != original["outputs_sha256"][key]:
            raise ValueError(f"Completed source graph hash changed: {name}")
    genes = _genes(genes_path)
    if genes != _genes(coexpr / "nodes.tsv"):
        raise ValueError("Coexpression node order differs from the frozen feature gene order")
    expected_nodes = settings.get("expected_nodes", 30031)
    if len(genes) != expected_nodes:
        raise ValueError("Unexpected retained gene universe size")
    ref = old_coexpr.get("source_identity", {}).get("source_genes")
    if ref is not None and ref.get("sha256") != source_sha["genes"]:
        raise ValueError("Gene identifiers differ from coexpression graph provenance")
    map_index = np.load(paths["mapkg_index"], allow_pickle=False)
    csv_index = []
    with paths["coexpression_edges"].open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"source_index", "target_index", "source_gene", "target_gene"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Coexpression evidence lacks exact endpoint mapping")
        for row in reader:
            try:
                source, target = int(row["source_index"]), int(row["target_index"])
                if min(source, target) < 0:
                    raise ValueError("Negative coexpression endpoint")
                if genes[source] != row["source_gene"] or genes[target] != row["target_gene"]:
                    raise ValueError("Coexpression edge index/gene identity mismatch")
            except IndexError as error:
                raise ValueError("Coexpression endpoint outside node table") from error
            csv_index.append((source, target))
    coexpr_index = np.asarray(csv_index, dtype=np.int64).reshape(-1, 2).T.copy()
    if not np.array_equal(coexpr_index, np.load(paths["coexpression_index"], allow_pickle=False)):
        raise ValueError("Coexpression CSV endpoints differ from graph index bytes/order")
    dg_index = _validate_dg(np.load(paths["dg_index"], allow_pickle=False), len(genes),
                            settings.get("num_diseases", 2))
    expectations = ((map_index.shape[1], settings.get("expected_map_edges", 151194)),
                    (coexpr_index.shape[1], settings.get("expected_coexpression_edges", 99567)),
                    (dg_index.shape[1], settings.get("expected_dg_edges", 918)))
    if any(actual != expected for actual, expected in expectations):
        raise ValueError("Completed source graph edge counts changed")
    graph_seed = settings.get("graph_seed", 20261202)
    budget = settings.get("gg_budget", 50000)
    graphs, stats = select_graphs(map_index, coexpr_index, len(genes), graph_seed, budget)
    protocol = {
        "source_paths": {k: str(v.resolve()) for k, v in paths.items()}, "source_sha256": source_sha,
        "implementation_sha256": _sha(__file__), "nodes": len(genes),
        "graph_seed": graph_seed, "gg_budget": budget,
        "R4_overlap_policy": stats["R4_overlap_policy"], "all_edge_weights": 1.,
        "allowed_arms": list(ARMS), "same_graph_for_all_training_seeds": True,
    }
    binding = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    marker = output / "manifest.json"
    if marker.exists():
        old = _read(marker)
        if old.get("binding") != binding:
            raise ValueError("Existing screen graph assets belong to another source/protocol")
        if old.get("complete"):
            for filename, expected in old["outputs_sha256"].items():
                if _sha(output / filename) != expected:
                    raise ValueError(f"Completed screen graph output changed: {filename}")
            return old
    output.mkdir(parents=True, exist_ok=True)
    if progress:
        progress("preparing_equal_budget_graphs", nodes=len(genes), gg_budget=budget)
    tracked = []
    with (output / "nodes.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["gene_id"])
        writer.writerows((gene,) for gene in genes)
    tracked.append("nodes.tsv")
    map_keys = canonical_pair_keys(map_index, len(genes))
    coexpr_keys = canonical_pair_keys(coexpr_index, len(genes))
    # R4 MAP allocation is the MAP permutation prefix, not every pair with MAP support.
    map_order = np.random.default_rng(np.random.SeedSequence(graph_seed).spawn(2)[0]).permutation(map_keys)
    r4_map = map_order[:budget // 2]
    arms = {}
    for arm in ARMS:
        folder = output / arm
        folder.mkdir(exist_ok=True)
        gg = graphs[arm]
        dg = np.empty((2, 0), dtype=np.int64) if arm == "R0" else dg_index
        values = {"gg_index.npy": gg, "gg_weight.npy": np.ones(gg.shape[1], dtype=np.float32),
                  "dg_index.npy": dg, "dg_weight.npy": np.ones(dg.shape[1], dtype=np.float32)}
        for filename, value in values.items():
            _save_array(folder / filename, value)
            tracked.append(f"{arm}/{filename}")
        keys = canonical_pair_keys(gg, len(genes))
        map_support = np.isin(keys, map_keys)
        coexpr_support = np.isin(keys, coexpr_keys)
        allocated_to_map = np.ones(len(keys), dtype=bool) if arm == "R2" else (
            np.isin(keys, r4_map) if arm == "R4" else np.zeros(len(keys), dtype=bool))
        with (folder / "gg_edges.tsv").open("w", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(["source_index", "target_index", "source_gene", "target_gene",
                             "loss_weight", "allocated_source", "mapkg_evidence", "coexpression_evidence"])
            for i, (source, target) in enumerate(gg.T):
                allocated = "mapkg" if allocated_to_map[i] else "coexpression"
                writer.writerow([int(source), int(target), genes[source], genes[target], 1.,
                                 allocated, bool(map_support[i]), bool(coexpr_support[i])])
        tracked.append(f"{arm}/gg_edges.tsv")
        arms[arm] = {
            **stats["arms"][arm], "dg_edges": int(dg.shape[1]), "path": str(folder),
            **{key.removesuffix(".npy"): str(folder / key) for key in values},
            "edge_provenance": str(folder / "gg_edges.tsv"), "unit_edge_weights": True,
        }
    result = {
        "complete": True, "completed_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "assets": str(output), "manifest_path": str(marker), "binding": binding,
        "protocol": protocol, "stats": stats, "arms": arms,
        "all_gene_nodes_retained": True, "node_features_modified": False,
        "original_assets_modified": False, "patient_RNA_read": False,
        "coexpression_source_derived_from_training_RNA": True,
        "validation_or_test_expression_used": False, "diagnosis_used_for_GG": False,
        "outputs_sha256": {name: _sha(output / name) for name in tracked},
    }
    _save(marker, result)
    return result


__all__ = ["ARMS", "canonical_pair_keys", "select_graphs", "prepare_assets"]
