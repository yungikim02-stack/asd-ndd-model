#!/usr/bin/env python3
"""Prepare all 100-line RNA cells on the input host without copying its H5AD."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duan_v3.preparation import main

if __name__ == "__main__":
    main()
