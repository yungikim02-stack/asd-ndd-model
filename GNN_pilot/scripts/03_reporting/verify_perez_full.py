#!/usr/bin/env python3
"""Independently verify completed full-Perez P2 and preserve historical artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.gnn_benchmark.data import sha256_file, write_json
from asd_ndd.gnn_benchmark.evaluation import donor_centroids, _predict


def read(path):
    def invalid(value):
        raise ValueError(f"Invalid JSON token {value}: {path}")
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def verify(run_id="run_20261112_perez_all_div", replay=True):
    provenance = ROOT / "Common/provenance/p2_perez_full_20261112"
    prepared = ROOT / "Common/data/metadata/gnn_benchmark_perez_full_v1/perez"
    run = ROOT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1" / run_id
    failures, checks = [], 0

    def check(value, context):
        nonlocal checks
        checks += 1
        if not bool(value):
            failures.append(context)

    obs = pd.read_csv(prepared / "obs.tsv", sep="\t", dtype={"cell_id": str, "donor_id": str}, low_memory=False)
    obs["context"] = obs.context.astype(str)
    meta = read(prepared / "manifest.json")
    for record_name in ("manifest.json", "execution_manifest.json", "prior_manifest.json"):
        record = read(prepared / record_name)
        for name, digest in record["artifact_sha256"].items():
            check(sha256_file(prepared / name) == digest, "Final prepared artifact hash: " + record_name + "/" + name)
    check(sha256_file(meta["source_input"]) == meta["source_sha256"], "Read-only source H5AD hash still unchanged")
    splits = {s["id"]: s for s in read(prepared / "splits.json")["splits"]}
    types = list(meta["diagnosis_cell_types"])
    check(len(obs) == 97412 and obs.cell_id.nunique() == 97412, "Full source cell set/order")
    check(obs.cell_type.nunique() == 11 and len(types) == 10 and "AST" not in types, "All types retained; diagnosis support")
    check(obs.context.value_counts().to_dict() == {"100": 45275, "150": 31100, "50": 21037}, "Exact DIV counts")
    check(len(splits) == 9 and obs.donor_id.nunique() == 6, "Six lines and nine LPO splits")
    support = obs.groupby(["cell_type", "donor_id"], observed=True).size()
    check(all(support.loc[t].min() >= 20 and len(support.loc[t]) == 6 for t in types), "All diagnosis bags supported")
    check(read(prepared / "source_count_audit.json")["passed"], "Original count audit")
    check(read(prepared / "independent_preparation_validation.json")["all_passed"], "Independent preparation audit")
    max_replay_error = 0.0
    runs = 0
    for seed in (20261111, 20261112, 20261113):
        for split_id, split in splits.items():
            for model in ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp"):
                out = run / "perez" / model / split_id / f"seed_{seed}"
                prefix = f"{model}/{split_id}/{seed}"
                m, done = read(out / "manifest.json"), read(out / "completion.json")
                check(m.get("status") == "completed" and m.get("completed_updates") == 3000, prefix + " 3000 updates")
                check(m.get("cells") == 97412 and m.get("cpu_canonical_embedding") is True, prefix + " full canonical output")
                check(set(m["train_donors"]) == set(split["train"]) and set(m["test_donors"]) == set(split["test"]), prefix + " line label mask")
                check(m["diagnosis_cell_types"] == types and m["diagnosis_training_type_denominator"] == 10, prefix + " fixed loss denominator")
                check(done.get("status") == "complete" and done.get("evaluation_protocol") == "perez_all_div_supported128_v1", prefix + " full evaluation")
                check(done.get("extras_complete") is True, prefix + " extra experiments 1 and 2")
                check(read(out / "frozen_reencoding_validation.json").get("passed") is True, prefix + " actual forced callback")
                perturbation = read(out / "evaluation/metrics/perturbation.json")
                check(perturbation.get("full_wrapper_complete") is True
                      and perturbation.get("source_cells_retained_in_encoder") == 97412
                      and "full prepared source row" in perturbation.get("index_mapping", ""),
                      prefix + " completed full-row perturbation remapping")
                for name, digest in perturbation.get("remapped_table_sha256", {}).items():
                    check(sha256_file(out / "evaluation/tables" / name) == digest, prefix + " remapped table " + name)
                for name, digest in m["source_sha256"].items():
                    check(sha256_file(ROOT / name) == digest, prefix + " source " + name)
                for name, digest in m["final_artifact_sha256"].items():
                    check(sha256_file(out / name) == digest, prefix + " artifact " + name)
                check(sha256_file(out / "embedding.npy") == done["embedding_sha256"], prefix + " evaluated final embedding")
                z = np.load(out / "embedding.npy", mmap_mode="r", allow_pickle=False)
                check(z.shape == (97412, 64 if model == "cgc" else 32) and np.isfinite(z).all(), prefix + " exact Z shape")
                metric = read(out / "evaluation/metrics/evaluation.json")
                check(set(metric["diagnosis_cell_types"]) == set(types), prefix + " metric denominator")
                check({c: len(metric["by_context"][c]["cell_types"]) for c in ("all", "50", "100", "150")} == {"all": 10, "50": 4, "100": 8, "150": 8}, prefix + " per DIV eligibility")
                predictions = pd.read_csv(out / "evaluation/tables/donor_predictions.tsv", sep="\t")
                scores = pd.read_csv(out / "evaluation/tables/within_split_metrics.tsv", sep="\t")
                primary = scores.loc[scores.predictor.eq("embedding")]
                check(len(primary) == 10 and np.isfinite(primary.auroc).all(), prefix + " ten primary scores")
                check(abs(float(primary.auroc.mean())-metric["macro_auroc"]) < 1e-12, prefix + " AUROC aggregation")
                if replay:
                    use = obs.cell_type.isin(types).to_numpy()
                    groups, vectors = donor_centroids(np.asarray(z[use]), obs.loc[use].reset_index(drop=True))
                    for typ in types:
                        local = groups.cell_type.eq(typ).to_numpy()
                        info, values = groups.loc[local].reset_index(drop=True), vectors[local]
                        train, test = info.donor_id.isin(split["train"]).to_numpy(), info.donor_id.isin(split["test"]).to_numpy()
                        probability = _predict(values, info.y.to_numpy(int), train, test, seed)
                        saved = predictions.loc[predictions.predictor.eq("embedding") & predictions.cell_type.eq(typ)].set_index("donor_id")
                        expected = saved.loc[info.loc[test].donor_id, "probability"].to_numpy()
                        error = float(np.max(np.abs(expected-probability)))
                        max_replay_error = max(error, max_replay_error)
                        check(error < 1e-12, prefix + " frozen probe replay " + typ)
                        auc = roc_auc_score(info.y.to_numpy()[test], probability)
                        check(abs(auc-float(primary.loc[primary.cell_type.eq(typ)].auroc.iloc[0])) < 1e-12, prefix + " heldout AUC " + typ)
                runs += 1
    check(runs == 162, "Exactly 162 full-Perez neural runs")
    reference = run / "perez/pca50/all_splits/seed_20261111"
    pca = read(reference / "completion.json")
    check(pca.get("status") == "complete" and pca.get("extras_complete") is True, "PCA full reference and extras completed")
    check(np.load(reference / "embedding.npy", mmap_mode="r").shape == (97412, 50), "PCA exact full shape")
    frozen = read(provenance / "frozen_before.json")
    preserved = 0
    for name, entry in frozen["files"].items():
        path = ROOT / name
        ok = path.is_file() and path.stat().st_size == entry["size"] and sha256_file(path) == entry["sha256"]
        check(ok, "Historical artifact unchanged: " + name)
        preserved += int(ok)
    result = {"status": "passed" if not failures else "failed", "passed": not failures,
              "run_id": run_id, "pipeline": "P2", "dataset": "perez", "checks": checks,
              "failures": failures, "neural_runs": runs, "original_source_rows": 97412,
              "heldout_probe_replayed": replay, "max_saved_probability_replay_error": max_replay_error,
              "historical_artifacts_verified": preserved, "historical_artifacts_expected": len(frozen["files"]),
              "P1_retrained": False, "Velmeshev_retrained": False, "finished_at_unix": time.time()}
    write_json(provenance / "final_validation.json", result)
    write_json(run / "summary/independent_validation.json", result)
    if failures:
        raise ValueError(f"Final validation failed ({len(failures)}): {failures[:5]}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run_20261112_perez_all_div")
    parser.add_argument("--no-replay", action="store_true")
    args = parser.parse_args()
    result = verify(args.run_id, not args.no_replay)
    print(json.dumps({key: result[key] for key in ("status", "checks", "neural_runs", "max_saved_probability_replay_error", "historical_artifacts_verified")}))


if __name__ == "__main__":
    main()
