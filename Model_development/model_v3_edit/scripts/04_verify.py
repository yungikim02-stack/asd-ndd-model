#!/usr/bin/env python3
"""CPU-only delivery audit of the completed, twelve-run v3/scVI loss study.

This command never trains, fits SCVI, or rehashes the full corrected-expression
matrix. It checks immutable-source file stats and directly probes the first,
middle, and last retained expression rows. All output is confined to the new
experiment's report directory. An incomplete grid/report is an explicit error.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
ARMS = ("full", "no_attribute", "no_feature", "relation_only")
WEIGHTS = {"full": (1., .1), "no_attribute": (1., 0.),
           "no_feature": (0., .1), "relation_only": (0., 0.)}
METRICS = ("auroc_ovr_macro", "balanced_accuracy", "macro_f1")
SMALL_FILE_LIMIT = 64 << 20


class IncompleteExperiment(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode()).hexdigest()


def inside(root, value):
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else root / path).resolve()
    require(path.is_relative_to(root), f"Audit output/input artifact escapes experiment: {path}")
    return path


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def file_stat(path):
    stat = Path(path).stat()
    return dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino)


def close(np, actual, expected, message, atol=1e-8, rtol=1e-8):
    require(np.allclose(actual, expected, atol=atol, rtol=rtol), message)


def standalone_metrics(np, sklearn_metrics, truth, probabilities):
    """Independent sklearn metrics; do not reuse the report's rank-AUC code."""
    truth = np.asarray(truth, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    require(probabilities.shape == (len(truth), 3), "Expected three-class donor probabilities")
    require(np.isfinite(probabilities).all() and (probabilities >= 0).all(),
            "Invalid donor probabilities")
    close(np, probabilities.sum(1), 1., "Donor probabilities do not sum to one", atol=1e-5)
    prediction = probabilities.argmax(1)
    auc = [sklearn_metrics.roc_auc_score(truth == label, probabilities[:, label])
           for label in range(3) if (truth == label).any() and (truth != label).any()]
    require(bool(auc), "At least two donor classes are required")
    nll = -np.log(np.clip(probabilities[np.arange(len(truth)), truth], 1e-12, 1.))
    return dict(
        auroc_ovr_macro=float(np.mean(auc)),
        balanced_accuracy=float(sklearn_metrics.balanced_accuracy_score(truth, prediction)),
        macro_f1=float(sklearn_metrics.f1_score(truth, prediction,
            labels=[0, 1, 2], average="macro", zero_division=0)),
        accuracy=float((truth == prediction).mean()),
        macro_donor_class_ce=float(np.mean([nll[truth == label].mean()
                                            for label in np.unique(truth)])),
    )


def audit(root, settings, output, report, index, report_manifest):
    # Hide GPUs before importing torch or experiment libraries. No CUDA context
    # is needed for this integrity/statistical audit, including checkpoint probes.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(root / "src"))
    import numpy as np
    import pandas as pd
    from sklearn import metrics as sklearn_metrics
    from v3_edit import reporting
    from v3_edit.workflow import dependencies, parameter_sha, sampling_trajectory
    deps = dependencies(root)
    torch = deps["torch"]
    torch.set_num_threads(2)
    details = {}
    hashes = {}

    def hashed(path):
        path = Path(path).resolve()
        if path not in hashes:
            hashes[path] = sha(path)
        return hashes[path]

    def file_hashes(folder, records):
        for name, expected in records.items():
            path = inside(folder.resolve(), name)
            require(path.is_file() and hashed(path) == expected,
                    f"Changed or missing committed artifact: {path}")

    # 1. Original source and its private snapshot are both unchanged.
    snapshot = read(root / "vendor/SNAPSHOT.json")
    snapshot_checks = []
    for record in snapshot["files"]:
        original = Path(record["source"])
        copied = inside(root, record["snapshot"])
        require(hashed(original) == record["sha256"], f"Original model source changed: {original}")
        require(hashed(copied) == record["sha256"], f"Vendored model source changed: {copied}")
        snapshot_checks.append(dict(source=str(original), snapshot=str(copied),
            sha256=record["sha256"], original_unchanged=True, snapshot_unchanged=True))
    details["original_and_vendor_source_files"] = snapshot_checks

    # 2. Bind the current scientific code and settings to the completed run.
    protocol_record = read(output / "protocol_identity.json")
    protocol = digest(protocol_record)
    require(protocol_record["settings"] == settings, "Current config differs from bound protocol")
    require(index["protocol"] == protocol, "Grid index protocol hash differs")
    require(index.get("paired_initializations_verified") is True
            and index.get("paired_sampling_verified") is True,
            "Grid has no completed paired-initialization/sampling audit")
    for relative, expected in protocol_record["code_sha256"].items():
        require(hashed(inside(root, relative)) == expected, f"Bound scientific code changed: {relative}")
    require(report_manifest["reporting_code_sha256"] == hashed(root / "src/v3_edit/reporting.py"),
            "Report code changed after report generation")
    preflight = read(report / "preflight.json")
    require(preflight.get("complete") is True and preflight["protocol"] == protocol,
            "Preflight and run use different protocols")
    require(settings.get("input_mode") == "scvi_corrected_expression_only"
            and settings.get("second_log_transform") is False
            and settings.get("scVI_latent_used") is False,
            "Audit only supports the declared corrected-expression-only experiment")
    details["protocol"] = dict(sha256=protocol, current_code_matches=True,
        current_settings_match=True, report_code_matches=True, source_imports_private=True,
        audit_runs_on_CPU=True, full_corrected_expression_rehashed=False)

    # 3. Compare source stat identities and prepared row/gene axes. Large source
    # contents are deliberately not hashed again; original hashes remain recorded.
    prepared = root / "assets/prepared"
    data_manifest = read(prepared / "data_manifest.json")
    require(data_manifest.get("complete") is True, "Prepared-data cache is incomplete")
    source_record = data_manifest["source_record"]
    require(protocol_record["data"] == source_record, "Prepared data and protocol provenance differ")
    source_stats = {}
    source_evidence = dict(source_record["source_files"])
    source_evidence.update({"knowledge/" + name: evidence for name, evidence in
                            protocol_record["knowledge"]["source_files"].items()})
    for name, evidence in source_evidence.items():
        path = Path(evidence["path"])
        observed = file_stat(path)
        require(observed == {key: evidence[key] for key in observed},
                f"Immutable input file stat changed: {name}: {path}")
        rehashed = "sha256" in evidence and observed["bytes"] <= SMALL_FILE_LIMIT
        if rehashed:
            require(hashed(path) == evidence["sha256"], f"Small source content changed: {name}")
        source_stats[name] = dict(path=str(path), **observed, contents_rehashed=rehashed)
    for name, evidence in data_manifest["outputs"].items():
        path = prepared / name
        observed = file_stat(path)
        require(observed == {key: evidence[key] for key in observed}, f"Prepared artifact stat changed: {name}")
        if observed["bytes"] <= SMALL_FILE_LIMIT:
            require(hashed(path) == evidence["sha256"], f"Prepared artifact content changed: {name}")
    metadata = pd.read_csv(prepared / "metadata.tsv", sep="\t", keep_default_na=False,
                           dtype={"donor_id": str})
    delivered_metadata = pd.read_csv(output / "metadata.tsv", sep="\t", keep_default_na=False,
                                    dtype={"donor_id": str})
    pd.testing.assert_frame_equal(metadata, delivered_metadata)
    require(np.array_equal(metadata.master_row.to_numpy(), np.arange(len(metadata))),
            "Retained master_row must be contiguous cache row positions")
    require(metadata.source_row.is_unique and metadata.cell_id.is_unique,
            "Retained source rows/cell IDs must be unique")
    require(len(metadata) == source_record["retained_rows"]
            and metadata.donor_id.nunique() == source_record["retained_donors"],
            "Retained cohort dimensions differ from audited sources")
    require(not set(settings["excluded_donors"]) & set(metadata.donor_id),
            "A predeclared mixed-diagnosis donor reappeared")
    require(metadata.groupby("donor_id").model_split.nunique().max() == 1
            and metadata.groupby("donor_id").class_index.nunique().max() == 1,
            "Donor identity crosses diagnosis or split")
    genes = tuple(line.strip() for line in Path(settings["scvi_genes"]).read_text().splitlines() if line.strip())
    table = pd.read_csv(prepared / "genes.tsv", sep="\t", keep_default_na=False)
    require(len(genes) == len(set(genes)) == 3000, "Expected exactly3000 unique SCVI genes")
    require(tuple(table.gene_id.astype(str)) == genes and
            np.array_equal(table.scvi_column.to_numpy(), np.arange(3000)), "Prepared gene column order differs")
    gene_hash = hashlib.sha256(("\n".join(genes) + "\n").encode()).hexdigest()
    require(gene_hash == source_record["ordered_scvi_genes_sha256"], "Ordered gene hash differs")
    corrected = np.load(settings["corrected_expr"], mmap_mode="r", allow_pickle=False)
    weights = np.load(prepared / "expression_weights.npy", mmap_mode="r", allow_pickle=False)
    require(weights.shape == (len(metadata), 3000), "Cached weights shape differs")
    probe_indices = sorted({0, len(metadata) // 2, len(metadata) - 1})
    probes = []
    for retained_row in probe_indices:
        source_row = int(metadata.source_row.iloc[retained_row])
        raw = np.asarray(corrected[source_row])
        require(np.isfinite(raw).all() and (raw >= 0).all() and raw.sum(dtype=np.float64) > 0,
                f"Invalid source corrected-expression probe at row{source_row}")
        # Keep division in float64 explicitly. NumPy 1.x may otherwise downcast
        # a float64 scalar denominator when dividing a float32 vector.
        expected = np.asarray(raw.astype(np.float64) / raw.sum(dtype=np.float64), dtype=np.float32)
        observed = np.asarray(weights[retained_row])
        require(np.array_equal(observed, expected), f"Saved weights differ from direct normalization at row{retained_row}")
        probes.append(dict(retained_row=retained_row, source_row=source_row,
            cell_id=str(metadata.cell_id.iloc[retained_row]),
            max_absolute_difference=float(np.max(np.abs(observed - expected))),
            normalized_weight_sum=float(observed.sum(dtype=np.float64))))
    details["input_audit"] = dict(cells=len(metadata), genes=3000, ordered_gene_sha256=gene_hash,
        source_file_stats=source_stats, corrected_expression_row_probes=probes,
        source_matrix_full_hash_recomputed=False, cached_weight_matrix_full_hash_recomputed=False,
        limitation="Large source/cache matrices are stat-checked and the three specified rows are probed; the audit does not reread every expression value.")

    # 4. Verify every frozen text row and the reduced relation source artifacts.
    knowledge = read(root / "assets/knowledge/knowledge_manifest.json")
    require(knowledge == protocol_record["knowledge"], "Knowledge manifest changed after protocol binding")
    kdir = root / "assets/knowledge"
    for name, expected in knowledge["inputs_sha256"].items():
        require(hashed(kdir / (name + ".npy")) == expected, f"Prepared knowledge changed: {name}")
    inputs = {name: np.load(kdir / (name + ".npy"), allow_pickle=False)
              for name in knowledge["inputs_sha256"]}
    original_features = np.load(settings["gene_features"], mmap_mode="r", allow_pickle=False)
    require(np.array_equal(inputs["gene_features"], original_features[table.canonical_gene_row.to_numpy()]),
            "3000 frozen BioBERT feature rows are not in the audited SCVI order")
    require(inputs["legacy_features"].shape == (2, 768), "ASD/Dup15q disease text shape differs")
    disease_table = pd.read_csv(settings["disease_nodes"], sep="\t")
    disease_positions = [int(disease_table.loc[disease_table.class_label.eq(label), "class_index"].iloc[0]) - 1
                         for label in settings["class_labels"][1:]]
    require(np.array_equal(inputs["legacy_features"], np.load(settings["disease_features"])[disease_positions]),
            "Disease description order changed")
    for prefix, source_bound in (("gg", 3000), ("dg", 2)):
        edges, edge_weights = inputs[prefix + "_index"], inputs[prefix + "_weight"]
        require(edges.ndim == 2 and edges.shape[0] == 2 and edges.dtype.kind in "iu",
                f"Invalid{prefix.upper()}edge shape/type")
        require(edges.min() >= 0 and edges[0].max() < source_bound and edges[1].max() < 3000,
                f"Invalid{prefix.upper()}gene remapping")
        require(len(edge_weights) == edges.shape[1] and np.isfinite(edge_weights).all()
                and (edge_weights > 0).all(), f"Invalid{prefix.upper()}edge weights")
    details["knowledge_audit"] = dict(all3000_feature_rows_match=True,
        gene_feature_shape=list(inputs["gene_features"].shape),
        disease_feature_shape=list(inputs["legacy_features"].shape),
        GG_edges=int(inputs["gg_index"].shape[1]), DG_edges=int(inputs["dg_index"].shape[1]),
        DG_edges_by_class=knowledge["DG_edges_by_class"], message_passing_layers=0)

    # 5. Recompute deterministic sampler trajectories and paired initializations.
    expected_pairs = {(arm, int(seed)) for arm in ARMS for seed in settings["seeds"]}
    records = {(str(record["arm"]), int(record["seed"])): record for record in index["runs"]}
    require(len(index["runs"]) == len(records) == 12 and set(records) == expected_pairs,
            "Expected all12 unique prespecified arm/seed combinations")
    paired = read(output / "paired_sampling_protocol.json")
    expected_initial_e1, expected_initial_e2 = {}, {}
    for seed in settings["seeds"]:
        actual_trajectory = sampling_trajectory(deps["training"], metadata, seed, settings["E2_updates"])
        require(digest(actual_trajectory) == digest(paired[str(seed)]), f"Sampler trajectory changed for seed{seed}")
        torch.manual_seed(seed)
        initial = deps["Prior"](inputs["gene_features"], inputs["legacy_features"],
            inputs["gg_index"], inputs["gg_weight"], inputs["dg_index"], inputs["dg_weight"],
            inputs["relation_features"], hidden_dim=128, layers=2, dropout=.1)
        require(initial.message_passing_layers == 0, "Unexpected GNN layer in ablation prior")
        expected_initial_e1[seed] = parameter_sha(initial)
        del initial
        full = output / "full" / f"seed_{seed}"
        torch.manual_seed(seed)
        initial = deps["Classifier"](np.load(full / "prior/gene_embeddings.npy"),
            np.load(full / "prior/disease_embeddings.npy"), np.load(full / "train_mean.npy"),
            np.load(full / "train_std.npy"), num_classes=3, disease_dim=128,
            projection_dim=64, dropout=.1, initial_temperature=.1)
        expected_initial_e2[seed] = parameter_sha(initial)
        del initial
    details["paired_sampling"] = {str(seed): dict(trajectory_sha256=paired[str(seed)]["trajectory_sha256"],
        recomputed=True, E1_initial_sha256=expected_initial_e1[seed], E2_initial_sha256=expected_initial_e2[seed])
        for seed in settings["seeds"]}

    # 6. Validate every run and independently recompute donor/group metrics.
    predictions, recomputed_rows, run_audits = {}, [], []
    donor_table = metadata[["donor_id", "model_split", "class_index"]].drop_duplicates()
    for arm in ARMS:
        for seed in settings["seeds"]:
            folder = inside(root, records[(arm, seed)]["path"])
            require(folder.is_relative_to(output), "Run folder escapes completed grid")
            run = read(folder / "run_manifest.json")
            require(run.get("complete") is True and run["updates_completed"] == settings["E2_updates"],
                    f"Incomplete E2 run: {arm}/{seed}")
            require(run.get("test_used_for_selection") is False and run.get("scVI_latent_used") is False,
                    f"Input/selection policy changed: {arm}/{seed}")
            file_hashes(folder, run["files"])
            run_identity = read(folder / "run_identity.json")
            require(run_identity["protocol"] == protocol and digest(run_identity) == run["binding"],
                    f"Run binding changed: {arm}/{seed}")
            require(run_identity["sampling_trajectory"] == paired[str(seed)]["trajectory_sha256"],
                    f"Run sampler binding changed: {arm}/{seed}")
            prior = read(folder / "prior/prior_manifest.json")
            require(prior.get("complete") is True and prior["updates"] == settings["E1_updates"],
                    f"Incomplete E1 prior: {arm}/{seed}")
            file_hashes(folder / "prior", prior["files"])
            prior_identity = read(folder / "prior/identity.json")
            require(prior_identity["protocol"] == protocol and digest(prior_identity) == prior["binding"],
                    f"Prior binding changed: {arm}/{seed}")
            require(prior["initial_trainable_sha256"] == expected_initial_e1[seed]
                    and run["E2_initial_trainable_sha256"] == expected_initial_e2[seed],
                    f"Unpaired initialization: {arm}/{seed}")
            feature_weight, attribute_weight = WEIGHTS[arm]
            require((prior["feature_weight"], prior["attribute_weight"], prior["relation_weight"])
                    == (feature_weight, attribute_weight, 1.), f"Loss arm weights changed: {arm}/{seed}")
            e1_log = pd.read_csv(folder / "prior/training.tsv", sep="\t")
            e2_log = pd.read_csv(folder / "training.tsv", sep="\t")
            for log, updates, stage in ((e1_log, settings["E1_updates"], "E1"),
                                        (e2_log, settings["E2_updates"], "E2")):
                require(np.array_equal(log["update"], np.arange(1, updates + 1)),
                        f"Incomplete update history: {arm}/{seed}/{stage}")
                require(np.isfinite(log.select_dtypes(include=[np.number]).to_numpy()).all(),
                        f"Nonfinite training log: {arm}/{seed}/{stage}")
            if feature_weight == 0:
                require((e1_log.feature_loss == 0).all(), "Disabled feature loss was not zero")
            if attribute_weight == 0:
                require((e1_log.attribute_loss == 0).all()
                        and (e1_log.attribute_valid_anchors == 0).all(), "Disabled attribute loss was not zero")
            close(np, e1_log.relation_loss, e1_log.gg_relation_loss + e1_log.dg_relation_loss,
                  "GG+DG loss sum differs", atol=2e-6, rtol=2e-6)
            close(np, e1_log.loss, feature_weight * e1_log.feature_loss
                  + attribute_weight * e1_log.attribute_loss + e1_log.relation_loss,
                  "E1 total loss differs", atol=2e-5, rtol=2e-6)
            require((e1_log.gg_valid_anchors > 0).all() and (e1_log.dg_valid_anchors > 0).any(),
                    f"Missing GG/DG supervision: {arm}/{seed}")
            close(np, e2_log.loss, e2_log.classification_loss + .1 * e2_log.contrastive_loss,
                  "E2 total loss differs", atol=2e-6, rtol=2e-6)
            last = torch.load(folder / "last_state.pt", map_location="cpu", weights_only=False)
            require(last["update"] == settings["E2_updates"]
                    and digest(last["sampler"]) == digest(paired[str(seed)]["final_state"]),
                    f"Final sampling state differs: {arm}/{seed}")
            require(last["settings"] == run_identity["settings"], "Checkpoint training settings changed")
            checkpoint = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=False)
            require(checkpoint["binding"] == run["binding"] and checkpoint["update"] == run["best_update"],
                    f"Selected checkpoint identity differs: {arm}/{seed}")
            require(tuple(checkpoint["gene_ids"]) == genes, "Checkpoint gene IDs differ from SCVI order")
            cache = np.load(folder / "readouts.npy", mmap_mode="r", allow_pickle=False)
            gene = np.load(folder / "prior/gene_embeddings.npy", allow_pickle=False)
            disease = np.load(folder / "prior/disease_embeddings.npy", allow_pickle=False)
            readout_manifest = read(folder / "readout_manifest.json")
            require(readout_manifest.get("complete") is True
                    and readout_manifest.get("second_log_transform") is False
                    and readout_manifest.get("scVI_latent_used") is False,
                    "Readout cache input policy changed")
            require(readout_manifest["binding"] == digest(dict(protocol=protocol,
                gene_sha256=hashlib.sha256(gene.tobytes()).hexdigest())),
                "Readout cache is bound to another frozen gene prior")
            file_hashes(folder, readout_manifest["files"])
            recorded_readout = run_identity["readouts"]
            require(file_stat(folder / "readouts.npy") == {key: recorded_readout[key]
                    for key in ("bytes", "mtime_ns", "inode")}
                    and hashed(folder / "readouts.npy") == recorded_readout["sha256"],
                    "Run readout identity differs from its committed cache")
            require(cache.shape == (len(metadata), 128) and gene.shape == (3000, 128)
                    and disease.shape == (2, 128), "Prior/readout output shapes differ")
            model = deps["Classifier"].from_checkpoint(checkpoint).eval()
            require(np.array_equal(model.prior.gene_embeddings.numpy(), gene)
                    and np.array_equal(model.prior.disease_embeddings.numpy(), disease),
                    "Checkpoint frozen prior differs from E1 export")
            require(not list(model.prior.parameters()), "Frozen prior unexpectedly has parameters")
            with torch.no_grad():
                probe = torch.from_numpy(np.array(cache[probe_indices], copy=True))
                probe_h = model.forward_readout_cells(probe)["cell_embedding"].numpy()
            if seed == settings["primary_seed"]:
                exported = np.load(folder / "cell_embeddings.npy", mmap_mode="r", allow_pickle=False)
                require(exported.shape == (len(metadata), 128), "Primary cell export shape differs")
                close(np, exported[probe_indices], probe_h, "Checkpoint / exported cell embeddings differ",
                      atol=2e-5, rtol=1e-4)
            evaluation = read(folder / "evaluation.json")
            require(evaluation == run, "Evaluation and committed run manifest differ")
            for split in ("val", "test"):
                frame = pd.read_csv(folder / f"{split}_donor_predictions.tsv", sep="\t",
                                    dtype={"donor_id": str}, keep_default_na=False).set_index("donor_id")
                expected_donors = donor_table.loc[donor_table.model_split.eq(split)].set_index("donor_id").class_index
                require(frame.index.is_unique and set(frame.index) == set(expected_donors.index),
                        f"Held-out donors differ: {arm}/{seed}/{split}")
                frame = frame.loc[sorted(frame.index)]
                truth = frame.class_index.to_numpy(dtype=int)
                require(np.array_equal(truth, expected_donors.loc[frame.index].to_numpy()), "Donor truth differs")
                probabilities = frame[[f"probability_{i}" for i in range(3)]].to_numpy(dtype=float)
                metrics = standalone_metrics(np, sklearn_metrics, truth, probabilities)
                for name in (*METRICS, "macro_donor_class_ce"):
                    close(np, metrics[name], evaluation["splits"][split][name],
                          f"Independent sklearn {name} differs: {arm}/{seed}/{split}")
                recomputed_rows.append(dict(arm=arm, seed=seed, split=split, **metrics))
                predictions[(split, arm, seed)] = (truth, probabilities)
                groups = pd.read_csv(folder / f"{split}_group_predictions.tsv", sep="\t",
                                     dtype={"donor_id": str}, keep_default_na=False)
                key = ["donor_id", "broad_cell_type", "coarse_region"]
                expected_groups = metadata.loc[metadata.model_split.eq(split)].groupby(key, observed=True).size()
                expected_groups = expected_groups.loc[expected_groups >= 3]
                actual_groups = groups.set_index(key)
                require(actual_groups.index.is_unique and set(actual_groups.index) == set(expected_groups.index),
                        "Full held-out cell groups differ")
                require(np.array_equal(actual_groups.loc[expected_groups.index, "cells"], expected_groups),
                        "Evaluation unexpectedly caps or drops eligible held-out cells")
                group_means = groups.groupby("donor_id")[[f"probability_{i}" for i in range(3)]].mean()
                close(np, group_means.loc[frame.index].to_numpy(), probabilities,
                      "Donor probabilities are not equal means over full cell groups")
                if split == "test":
                    first = groups.iloc[0]
                    chosen = metadata.loc[(metadata.donor_id == first.donor_id)
                        & (metadata.broad_cell_type == first.broad_cell_type)
                        & (metadata.coarse_region == first.coarse_region)].master_row.to_numpy()
                    with torch.no_grad():
                        total = torch.zeros(128)
                        for start in range(0, len(chosen), 4096):
                            chunk = torch.from_numpy(np.array(cache[chosen[start:start + 4096]], copy=True))
                            total += model.forward_readout_cells(chunk)["cell_embedding"].sum(0)
                        p = torch.softmax(model.diagnosis_decoder((total / len(chosen))[None]), -1)[0].numpy()
                    close(np, p, first[[f"probability_{i}" for i in range(3)]].to_numpy(dtype=float),
                          "Selected checkpoint clinical probe differs from saved test-group prediction",
                          atol=2e-5, rtol=1e-4)
            run_audits.append(dict(arm=arm, seed=seed, complete=True,
                E1_updates=len(e1_log), E2_updates=len(e2_log), best_update=run["best_update"],
                dg_supported_updates=int((e1_log.dg_valid_anchors > 0).sum()),
                paired_initialization=True, sampler_state_matches=True,
                frozen_prior_matches=True, clinical_checkpoint_probe_matches=True))
            del model, checkpoint, last
    details["runs"] = run_audits

    # 7. Reproduce seed summaries and paired donor-bootstrap contrasts. Validate
    # selected bootstrap draws independently using expanded sklearn donor rows.
    recomputed = pd.DataFrame(recomputed_rows)
    recorded_seeds = pd.read_csv(report / "seed_metrics.tsv", sep="\t")
    recorded_summary = pd.read_csv(report / "metrics.tsv", sep="\t")
    for row in recomputed.itertuples():
        match = recorded_seeds.loc[(recorded_seeds.arm == row.arm)
            & (recorded_seeds.seed == row.seed) & (recorded_seeds.split == row.split)]
        require(len(match) == 1, "Duplicate/missing seed metric row")
        for name in (*METRICS, "accuracy", "macro_donor_class_ce"):
            close(np, getattr(row, name), match.iloc[0][name], f"Report seed {name} differs")
    for split in ("val", "test"):
        for arm in ARMS:
            values = recomputed.loc[(recomputed.arm == arm) & (recomputed.split == split)]
            match = recorded_summary.loc[(recorded_summary.arm == arm) & (recorded_summary.split == split)]
            require(len(match) == 1, "Duplicate/missing summary row")
            for name in (*METRICS, "accuracy", "macro_donor_class_ce"):
                close(np, values[name].mean(), match.iloc[0][name + "_mean"], "Seed mean differs")
                close(np, values[name].std(ddof=1), match.iloc[0][name + "_sd"], "Seed SD differs")
    comparisons = pd.read_csv(report / "paired_differences.tsv", sep="\t")
    repeats = int(settings.get("bootstrap_replicates", settings.get("report_bootstraps", 1999)))
    bootstrap_seed = int(settings.get("bootstrap_seed", settings.get("report_bootstrap_seed", 20261203)))
    bootstrap_checks = []
    for split_number, split in enumerate(("val", "test")):
        truth = predictions[(split, "full", settings["seeds"][0])][0]
        rng = np.random.default_rng(bootstrap_seed + split_number)
        counts = np.zeros((repeats, len(truth)), dtype=np.int64)
        for label in np.unique(truth):
            positions = np.flatnonzero(truth == label)
            counts[:, positions] = rng.multinomial(len(positions), np.full(len(positions), 1 / len(positions)), size=repeats)
        draw_indices = sorted({0, repeats // 2, repeats - 1})
        boot, point = {}, {}
        for arm in ARMS:
            boot[arm], point[arm] = [], []
            for seed in settings["seeds"]:
                y, p = predictions[(split, arm, seed)]
                require(np.array_equal(y, truth), "Paired donor order differs between arms/seeds")
                values = reporting.bootstrap_metric_values(y, p, counts)
                for draw in draw_indices:
                    rows = np.repeat(np.arange(len(y)), counts[draw])
                    independent = standalone_metrics(np, sklearn_metrics, y[rows], p[rows])
                    close(np, values[draw], [independent[m] for m in METRICS],
                          "Weighted bootstrap differs from independently expanded donor rows")
                boot[arm].append(values)
                actual = standalone_metrics(np, sklearn_metrics, y, p)
                point[arm].append([actual[m] for m in METRICS])
            boot[arm], point[arm] = np.stack(boot[arm]), np.asarray(point[arm])
        contrasts = [(a, "vs_full", {a: 1, "full": -1}) for a in ARMS if a != "full"]
        contrasts.append(("interaction", "factorial_interaction",
            {"full": 1, "no_attribute": -1, "no_feature": -1, "relation_only": 1}))
        for arm, kind, coefficients in contrasts:
            seed_delta = sum(coefficient * point[a] for a, coefficient in coefficients.items())
            boot_delta = sum(coefficient * boot[a] for a, coefficient in coefficients.items()).mean(0)
            for column, metric in enumerate(METRICS):
                row = comparisons.loc[(comparisons.split == split) & (comparisons.arm == arm)
                    & (comparisons.contrast_type == kind) & (comparisons.metric == metric)]
                require(len(row) == 1, "Duplicate/missing bootstrap contrast")
                row = row.iloc[0]
                low, high = np.quantile(boot_delta[:, column], [.025, .975])
                close(np, [seed_delta[:, column].mean(), seed_delta[:, column].std(ddof=1), low, high],
                    [row.estimate, row.seed_difference_sd, row.ci95_low, row.ci95_high],
                    "Paired contrast estimate/seed SD/bootstrap CI differs")
                require(int(row.bootstrap_replicates) == repeats
                        and int(row.bootstrap_seed) == bootstrap_seed + split_number,
                        "Bootstrap count/seed differs")
        bootstrap_checks.append(dict(split=split, donors=len(truth), repetitions=repeats,
            seed=bootstrap_seed + split_number, shared_draws_across_all_arms_and_seeds=True,
            independently_expanded_draws=draw_indices, all_contrasts_and_intervals_match=True))
    details["metric_verification"] = dict(independent_backend="sklearn",
        per_seed_val_and_test_metrics=recomputed_rows, seed_means_and_sample_SD_match=True,
        full_group_to_donor_probability_aggregation_matches=True,
        bootstrap=bootstrap_checks,
        bootstrap_interpretation="Diagnosis-stratified paired donor resampling; average metric differences after calculating each fixed seed; seeds are not additional biological donors.")

    # 8. Committed report artifacts and original-source stats remain intact.
    file_hashes(report, report_manifest["outputs_sha256"])
    for name, expected in report_manifest["source_sha256"].items():
        path = Path(name)
        require(path.resolve().is_relative_to(root), "Unexpected report source outside the experiment")
        require(hashed(path) == expected, f"Report numerical source changed: {path}")
    for name, observed in source_stats.items():
        require(file_stat(observed["path"]) == {key: observed[key] for key in
                ("bytes", "mtime_ns", "inode")}, f"Input changed during final audit: {name}")
    details["report_artifacts"] = dict(report_manifest_complete=True,
        output_hashes_match=True, numerical_source_hashes_match=True,
        original_source_stats_unchanged_during_audit=True)
    return details


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    root = args.root.resolve()
    config = args.config or root / "configs/loss_ablation_20261203.json"
    settings = read(config)
    report = inside(root, settings["report"])
    output = inside(root, settings["output"])
    destination = report / "final_verification.json"
    result = dict(complete=False, status="running", started_KST=datetime.now(
        ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"), root=str(root),
        config=str(Path(config).resolve()), verification_script_sha256=sha(__file__))
    try:
        require(tuple(settings["arms"]) == ARMS and len(set(settings["seeds"])) == 3,
                "Delivery audit expects the prespecified four arms and three seeds")
        index_path, report_path = output / "training_runs.json", report / "report_manifest.json"
        if not index_path.is_file() or read(index_path).get("complete") is not True:
            raise IncompleteExperiment("아직 12개 실행이 모두 완료되지 않았습니다. training_runs.json complete=true 이후 실행하세요.")
        if not report_path.is_file() or read(report_path).get("complete") is not True:
            raise IncompleteExperiment("학습은 완료됐지만 최종 비교 보고서는 아직 완료되지 않았습니다. report_manifest.json complete=true 이후 실행하세요.")
        result["checks"] = audit(root, settings, output, report, read(index_path), read(report_path))
        result.update(complete=True, status="passed")
        code = 0
    except IncompleteExperiment as error:
        result.update(status="incomplete", error=str(error), error_type=type(error).__name__)
        code = 2
    except Exception as error:
        result.update(status="failed", error=str(error), error_type=type(error).__name__)
        code = 1
    result.update(finished_KST=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                  elapsed_seconds=round(time.monotonic() - started, 3))
    save(destination, result)
    print(json.dumps(dict(complete=result["complete"], status=result["status"],
        report=str(destination), **({"error": result["error"]} if "error" in result else {})),
        ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
