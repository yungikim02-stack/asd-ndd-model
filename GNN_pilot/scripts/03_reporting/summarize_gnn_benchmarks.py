#!/usr/bin/env python3
"""Aggregate completed production runs without changing missing work to success."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / "Common/src"))
from asd_ndd.gnn_benchmark.summary import summarize_runs, MODELS, SEEDS

if __name__ == "__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--run-id",default="run_20261111")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--models",nargs="+",default=MODELS)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    parser.add_argument("--bootstrap",type=int,default=1000)
    args=parser.parse_args()
    summary=summarize_runs(args.run_id,args.output,models=args.models,seeds=args.seeds,bootstrap=args.bootstrap)
    if (summary["status"] == "complete" and set(args.models) == set(MODELS)
            and set(args.seeds) == set(SEEDS)):
        references = Path(__file__).resolve().parents[3] / "Common/reports/gnn_benchmark/pca50" / args.run_id
        if all((references / dataset / "completion.json").is_file() for dataset in ("velmeshev", "perez")):
            from asd_ndd.gnn_benchmark.main_reports import refresh_main_reports
            refresh_main_reports(run_id=args.run_id)
    print({"status":summary["status"],"complete_jobs":summary["complete_jobs"],"expected_jobs":summary["expected_jobs"]})
