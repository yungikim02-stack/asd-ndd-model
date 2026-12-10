#!/usr/bin/env python3
"""Audit original C4 input transformations without neural model inference."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / "Common/src"))
from asd_ndd.gnn_benchmark.input_audit import audit_c4_input_transform

if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--run-dir",required=True,type=Path)
    p.add_argument("--prepared",required=True,type=Path)
    a=p.parse_args()
    print(audit_c4_input_transform(a.run_dir,a.prepared))
