#!/usr/bin/env python3
"""Queue and run only the authorized fifteen R0–R4 edge-screen pipelines."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from disease_text_views.edge_screen import main

if __name__ == "__main__":
    raise SystemExit(main())
