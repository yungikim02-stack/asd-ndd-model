#!/usr/bin/env python3
"""Compatibility path for immutable core callers, historical reports or installed units."""
from pathlib import Path
import runpy
_ROOT = Path(__file__).resolve().parents[2]
globals().update(runpy.run_path(str(_ROOT / 'Common/scripts/02_data/prepare_pilot_protocol.py'), run_name=__name__))
