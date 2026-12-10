#!/usr/bin/env python3
"""Run or inspect the v4 disease text-view experiment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from disease_text_views.workflow import main

if __name__ == "__main__":
    raise SystemExit(main())
