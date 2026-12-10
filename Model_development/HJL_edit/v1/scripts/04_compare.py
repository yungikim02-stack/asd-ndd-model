#!/usr/bin/env python3
"""Build the completed frozen-v0/v1 comparison and scientific figures."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.compare import main


if __name__ == "__main__":
    main()
