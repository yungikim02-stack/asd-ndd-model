#!/usr/bin/env python3
"""Run fresh v3/v5 models on the v4 reduced cohort, physical GPU0."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from v4_subset.workflow import main
if __name__=='__main__':raise SystemExit(main())
