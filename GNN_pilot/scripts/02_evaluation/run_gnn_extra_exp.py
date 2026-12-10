#!/usr/bin/env python3
"""Run only the two supplementary frozen-embedding analyses in results/extra_exp."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))

from asd_ndd.gnn_benchmark.extra_io import (CELL_CAP, MODELS, SAMPLING_SEED, SEEDS,
    load_cohort, read_json, safe_write_json, sha256, source_record, source_specs)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def initialise(pipeline, datasets, run_id):
    output = ROOT / "GNN_pilot" / pipeline / "results/extra_exp"
    output.mkdir(parents=True, exist_ok=True)
    parameters = {
        "analysis_id": "gnn_extra_exp_v1_20261112", "pipeline": pipeline,
        "source_run_id": run_id, "datasets": list(datasets), "models": list(MODELS),
        "neural_training_seeds": list(SEEDS), "PCA": "one fixed reference; no training-seed SD",
        "scope": "frozen full-cohort-expression transductive embeddings; original donor diagnosis-label holdout",
        "encoder_retrained": False, "experiments_authorized": [1, 2],
        "exp1": {
            "name": "condition-stratified cell-type preservation",
            "sampling_seed": SAMPLING_SEED, "max_cells_per_donor_type_role": CELL_CAP,
            "references": "training donor cells only", "queries": "heldout donor cells only",
            "sampling_fixed_across_models_training_seeds_and_pipelines": True,
            "neighbor_scopes": ["all_conditions", "within_condition"],
            "neighbor_metric": "cosine", "k": [10, 30, 50], "primary_k": 30,
            "cell_type_probe": "C=1 L2 logistic; lbfgs; max_iter=2000; weighted train-only scaler",
            "weights": "equal total per donor x cell type; LR mean training weight 1",
            "true_condition_use": "diagnostic stratification, not prospective condition prediction",
            "aggregation": "donor/type equal weighting within condition; type/fold equal; seed mean and sample SD"
        },
        "exp2": {
            "name": "covariate-adjusted incremental diagnosis prediction",
            "unit": "donor/line x cell type mean embedding",
            "predictors": ["covariates_only", "embedding_only", "covariates_plus_embedding"],
            "numeric_velmeshev": ["age", "pmi_hours", "rin", "log1p_total_counts", "log1p_n_genes"],
            "numeric_perez": ["log1p_total_counts", "log1p_n_genes"],
            "categorical": ["sex", "batch_capture", "batch_sequencing"],
            "forbidden_features": ["diagnosis", "condition", "donor_id", "sample_id", "line_id"],
            "preprocessing": "train-only imputation, category vocabulary and scaling in each fold/type",
            "probe": "C=1 balanced L2 logistic; liblinear; max_iter=2000; original source seed",
            "primary_effect": "paired AUROC(covariates+embedding) minus AUROC(covariates_only)",
            "aggregation": "fold mean within type, three types equally weighted, then training seed mean",
            "conditional_bootstrap": {"velmeshev": 1000, "unit": "fold x condition donor blocks shared across predictors/models/seeds", "perez": "not reported; six reused lines"},
            "inference": "predictive incremental value, not proof of confounder-free or causal biology"
        },
        "no_new_encoder_training_architecture_ablation_or_inductive_experiment": True,
        "metadata_limit": "Perez repeated LPOs reuse six lines; complete batch/diagnosis confounding cannot be statistically resolved"
    }
    signature = hashlib.sha256(json.dumps(parameters, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    path = output / "protocol.json"
    if path.exists():
        previous = read_json(path)
        if previous.get("protocol_sha256") != signature:
            raise ValueError(f"Existing extra_exp uses a different protocol: {path}")
    else:
        safe_write_json(path, {"status": "initialised", "created_at_utc": now(),
                               "protocol_sha256": signature, "parameters": parameters})
    inputs_path = output / "inputs.json"
    if not inputs_path.exists():
        sources, cohorts = [], {}
        for dataset in datasets:
            data = load_cohort(dataset)
            cohorts[dataset] = {"cells": len(data["obs"]), "groups": data["obs"].donor_id.nunique(),
                                "ordered_cell_id_sha256": data["cell_id_sha256"],
                                "prepared_sha256": data["input_sha256"]}
            sources.extend(source_record(s) for s in source_specs(pipeline, dataset, run_id, data))
        core = []
        for part in ("P1", "P2"):
            core.extend((ROOT / "GNN_pilot" / part / "src" / ("gnn_" + part.lower())).glob("*.py"))
        core.extend(ROOT / "Common/src/asd_ndd/gnn_benchmark" / name for name in
                    ("data.py", "evaluation.py", "encoders.py", "loaders.py", "summary.py", "scgae_scaling.py", "scgae_torch.py"))
        safe_write_json(inputs_path, {"created_at_utc": now(), "pipeline": pipeline,
            "protocol_sha256": signature, "cohorts": cohorts, "sources": sources,
            "original_model_code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in core if p.is_file()}})
    elif read_json(inputs_path).get("protocol_sha256") != signature:
        raise ValueError("Input snapshot uses a different protocol.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["1", "2", "all"], default="all")
    parser.add_argument("--pipeline", nargs="+", choices=["P1", "P2"], default=["P1", "P2"])
    parser.add_argument("--dataset", nargs="+", choices=["velmeshev", "perez"], default=["velmeshev", "perez"])
    parser.add_argument("--run-id", default="run_20261111")
    parser.add_argument("--initialise-only", action="store_true")
    args = parser.parse_args()
    outputs = {pipeline: initialise(pipeline, args.dataset, args.run_id) for pipeline in args.pipeline}
    if args.initialise_only:
        print(json.dumps({"status": "initialised", "outputs": {k: str(v) for k, v in outputs.items()}}), flush=True)
        return
    for number, name in (("1", "extra_cell_type"), ("2", "extra_covariates")):
        if args.experiment not in (number, "all"):
            continue
        module = importlib.import_module("asd_ndd.gnn_benchmark." + name)
        for pipeline, output in outputs.items():
            progress = output / f"experiment_{number}_progress.json"
            safe_write_json(progress, {"status": "running", "experiment": number, "started_at_utc": now()})
            try:
                result = module.run(pipeline, run_id=args.run_id, datasets=tuple(args.dataset))
            except Exception as error:
                safe_write_json(progress, {"status": "failed", "experiment": number,
                                           "error": f"{type(error).__name__}: {error}", "updated_at_utc": now()})
                raise
            safe_write_json(progress, {"status": "complete", "experiment": number, "finished_at_utc": now()})
            print(json.dumps({"status": "complete", "pipeline": pipeline, "experiment": number}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
