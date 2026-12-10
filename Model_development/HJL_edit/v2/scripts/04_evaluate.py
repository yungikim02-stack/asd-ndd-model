#!/usr/bin/env python3
"""GPU1 FP32 diagnosis evaluation after the completed v2 training run."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '4'
os.environ.update(CUDA_VISIBLE_DEVICES='GPU-00000000-0000-4000-8000-000000000002',
    OMP_DYNAMIC='FALSE', MKL_DYNAMIC='FALSE', PYTHONUNBUFFERED='1')
if os.nice(0) < 19:
    os.nice(19 - os.nice(0))
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    from analysis.evaluation import main
    main()
