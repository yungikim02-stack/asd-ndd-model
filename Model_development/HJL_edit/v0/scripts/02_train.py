#!/usr/bin/env python3
"""Run or detach the HJL v0 disease–gene graph experiment."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hjl_edit.workflow import main

if __name__ == "__main__":
    main()
