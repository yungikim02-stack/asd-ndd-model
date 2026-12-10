#!/usr/bin/env python3
"""Refresh readable GNN main reports from existing finalized statistics only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from asd_ndd.gnn_benchmark.main_reports import refresh_main_reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run_20261111")
    parser.add_argument("--pipeline", nargs="+", choices=["P1", "P2"], default=["P1", "P2"])
    parser.add_argument("--no-figures", action="store_true", help="Use already-rendered overview figures.")
    args = parser.parse_args()
    result = refresh_main_reports(args.run_id, tuple(args.pipeline), figures=not args.no_figures)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
