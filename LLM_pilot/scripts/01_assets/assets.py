#!/usr/bin/env python3
"""Official model assets: download, verify, inspect sources or run the model smoke check."""
import argparse
import json
from pathlib import Path
import runpy
import sys

def main():
    if "--list" in sys.argv[1:]:
        print("\n".join(['download', 'verify', 'sources', 'smoke'])); return
    if "--dry-run" in sys.argv[1:]:
        print(json.dumps({"dry_run": True, "entrypoint": str(Path(__file__).resolve().relative_to(Path(__file__).resolve().parents[3])), "arguments": [x for x in sys.argv[1:] if x != "--dry-run"], "note": "Routing preview only; no input validation, download, training or result writes."})); return
    stages = {"download":"download_model_assets.py", "verify":"verify_model_assets.py", "sources":"fetch_model_sources.py", "smoke":"smoke_models.py"}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        parser.print_help(); return
    stage = parser.parse_args(sys.argv[1:2]).stage
    if stage == "sources" and any(x in sys.argv[2:] for x in ("-h", "--help")):
        print("Usage: assets.py sources\nVerify existing official source revisions; clone only missing checkouts."); return
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    runpy.run_path(str(Path(__file__).parent/stages[stage]), run_name="__main__")

if __name__ == "__main__": main()
