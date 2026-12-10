#!/usr/bin/env python3
"""Render both LLM singlet and full-cohort GNN P2 kNN/AUROC comparison panels."""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"Common/src"))
from asd_ndd.metric_panels import draw_metric_panel


def publish_gnn_summary_panel(dataset,record):
    """Give the physical Markdown summary its own physical figure copies."""
    summary=ROOT/"GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261111/summary"
    destination=summary/"figures/full_cohort"/dataset
    destination.mkdir(parents=True,exist_ok=True)
    for path in record["outputs"]:
        path=Path(path)
        shutil.copy2(path,destination/path.name)
    audit=Path(next(iter(record["outputs"]))).with_suffix(".json")
    shutil.copy2(audit,destination/audit.name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",choices=["llm","gnn_p2","all"],default="all")
    parser.add_argument("--dataset",choices=["velmeshev","perez","all"],default="all")
    args=parser.parse_args()
    pilots=["llm","gnn_p2"] if args.pilot=="all" else [args.pilot]
    datasets=["velmeshev","perez"] if args.dataset=="all" else [args.dataset]
    for pilot in pilots:
        for dataset in datasets:
            if pilot=="llm":
                benchmark=ROOT/f"LLM_pilot/results/benchmarks/{dataset}_singlets_metrics_v1"
                source=benchmark/"comparison_with_uncertainty.tsv"
                destination=benchmark/"figures"
                if benchmark.is_symlink():
                    raise ValueError("Materialize report figures inside the workspace before publishing LLM panels.")
            else:
                source=ROOT/f"GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112/report/{dataset}/tables/core_model_comparison.tsv"
                destination=ROOT/f"GNN_pilot/P2/results/extra_exp/full_cohort_metric_panels_20261126/{dataset}"
            record=draw_metric_panel(source,destination,pilot=pilot,dataset=dataset)
            if pilot=="gnn_p2":publish_gnn_summary_panel(dataset,record)
            print(json.dumps({"pilot":pilot,"dataset":dataset,"outputs":list(record["outputs"]),
                              "source_sha256":record["source_sha256"]},ensure_ascii=False),flush=True)


if __name__=="__main__":main()
