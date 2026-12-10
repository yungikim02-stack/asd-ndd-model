#!/usr/bin/env python3
"""Launch the iPSC-only scratch fit; configure CPU/CUDA before scientific imports."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
configuration = json.loads((ROOT / "config.json").read_text())
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = str(configuration["cpu_threads"])
os.environ.update(CUDA_VISIBLE_DEVICES=configuration["gpu_uuid"], OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", PYTHONUNBUFFERED="1")
if os.nice(0) < 19:
    os.nice(19 - os.nice(0))
sys.path.insert(0, str(ROOT / "src"))
from ipsc_training import main

if __name__ == "__main__":
    main()
