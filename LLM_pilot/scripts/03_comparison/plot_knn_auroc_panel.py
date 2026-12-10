#!/usr/bin/env python3
"""Draw LLM kNN/native AUROC panels using the shared pilot figure renderer."""
from pathlib import Path
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"Common/src"))
from asd_ndd.metric_panels import draw_metric_panel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark",type=Path,
                        default=ROOT/"LLM_pilot/results/benchmarks/velmeshev_singlets_metrics_v1")
    parser.add_argument("--dataset",choices=["velmeshev","perez"])
    args=parser.parse_args()
    dataset=args.dataset or ("perez" if "perez" in args.benchmark.name.lower() else "velmeshev")
    record=draw_metric_panel(args.benchmark/"comparison_with_uncertainty.tsv",
                             args.benchmark/"figures",pilot="llm",dataset=dataset)
    print(json.dumps({"pilot":"llm","dataset":dataset,"figures":list(record["outputs"]),
                      "values":len(record["values"]),"source_unchanged":True},ensure_ascii=False))


if __name__=="__main__":main()
