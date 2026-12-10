#!/usr/bin/env python3
"""Prepare, train, evaluate, and report merged v0; --status is read-only."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from merged_v0.workflow import main

if __name__ == "__main__":
    main()
