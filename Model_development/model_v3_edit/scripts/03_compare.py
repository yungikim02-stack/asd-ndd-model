#!/usr/bin/env python3
"""Recompute donor metrics and report the completed independent v3 loss study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEFAULT_ROOT / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    sys.path.insert(0, str(root / "src"))
    from v3_edit.reporting import build_report
    config = args.config or root / "configs/loss_ablation_20261203.json"
    settings = json.loads(config.read_text())
    print(json.dumps(build_report(root, settings), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
