#!/usr/bin/env python
"""Fetch official source snapshots. Never update existing checkouts silently."""
import argparse
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.parse_args()

root = Path(__file__).resolve().parents[3]
sources = json.loads((root / "LLM_pilot/configs/model_sources.json").read_text())
for name, spec in sources.items():
    path = root / "LLM_pilot/models" / name
    if not path.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", "--depth", "1", spec["url"], str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1", "origin", spec["commit"]], check=True)
        subprocess.run(["git", "-C", str(path), "sparse-checkout", "set", "--cone", *spec["sparse_paths"]], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", spec["commit"]], check=True)
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != spec["commit"]:
        raise RuntimeError(f"{name}: expected {spec['commit']}, found {actual}. Existing source was not modified.")
    print(name, actual)
