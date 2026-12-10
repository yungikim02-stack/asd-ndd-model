#!/usr/bin/env python3
"""Run or resume the private v3/scVI four-arm loss comparison."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from v3_edit.workflow import main

if __name__ == '__main__':
    main()
