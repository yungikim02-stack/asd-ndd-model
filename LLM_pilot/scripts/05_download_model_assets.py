#!/usr/bin/env python3
"""Compatibility path named by unchanged scientific-package asset error messages."""
from pathlib import Path
import runpy
_ROOT = Path(__file__).resolve().parents[2]
globals().update(runpy.run_path(str(_ROOT / 'LLM_pilot/scripts/01_assets/download_model_assets.py'), run_name=__name__))
