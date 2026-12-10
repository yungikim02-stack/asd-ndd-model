#!/usr/bin/env python3
"""Render completed v4 text-view experiments; never starts or resumes training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/disease_text_views_20261202.json")
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--no-geometry", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    if args.no_geometry:
        settings["make_geometry"] = False
    from disease_text_views.reporting import evaluate
    def progress(stage, **detail):
        print(json.dumps({"stage": stage, **detail}, ensure_ascii=False), flush=True)
    result = evaluate(args.root, settings, args.runs, progress)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
