#!/usr/bin/env python3
"""Run or detach the HJL v1 projection-only graph contrastive experiment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hjl_v1.workflow import main

if __name__ == "__main__":
    main()
