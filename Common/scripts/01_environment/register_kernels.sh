#!/usr/bin/env bash
set -euo pipefail
asd_project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
export JUPYTER_PATH="$asd_project_dir/.envs/analysis/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
for asd_environment in analysis models; do
  if [[ -x "$asd_project_dir/.envs/$asd_environment/bin/python" ]]; then
    "$asd_project_dir/.envs/$asd_environment/bin/python" -m ipykernel install \
      --prefix "$asd_project_dir/.envs/analysis" \
      --name "asd-ndd-$asd_environment" \
      --display-name "ASD+NDD ($asd_environment, Python 3.10)"
  fi
done
"$asd_project_dir/.envs/analysis/bin/python" - "$asd_project_dir" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for name in ["analysis", "models"]:
    path = root / ".envs/analysis/share/jupyter/kernels" / f"asd-ndd-{name}" / "kernel.json"
    if not path.exists():
        continue
    spec = json.loads(path.read_text())
    spec["env"] = {
        "ASD_NDD_ROOT": str(root),
        "PYTHONPATH": str(root / "Common/src"),
        "JAX_PLATFORMS": "cpu",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "NUMBA_NUM_THREADS": "4",
        "HF_HOME": str(root / "Common/.cache/huggingface"),
        "NUMBA_CACHE_DIR": str(root / "Common/.cache/numba"),
        "MPLBACKEND": "module://matplotlib_inline.backend_inline",
    }
    path.write_text(json.dumps(spec, indent=2) + "\n")
PY
