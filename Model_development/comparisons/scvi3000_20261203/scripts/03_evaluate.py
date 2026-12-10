#!/usr/bin/env python3
"""Evaluate completed v0--v4 corrected-expression runs without new training."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from scvi3000_comparison.evaluation import main
if __name__=="__main__":raise SystemExit(main())
