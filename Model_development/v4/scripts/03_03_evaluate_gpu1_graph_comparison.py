#!/usr/bin/env python3
"""Report the completed physical GPU1 graph comparison; do not train."""
from pathlib import Path
import argparse
import json
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/graph_comparison_gpu1_20261202.json")
    args = parser.parse_args()
    from disease_text_views.gpu1_graph_report import evaluate
    print(json.dumps(evaluate(args.root, json.loads(args.config.read_text())),
                     ensure_ascii=False, indent=2))
