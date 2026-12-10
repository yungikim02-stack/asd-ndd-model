#!/usr/bin/env python3
"""GPU1 FP32 launcher. Set visibility and thread policy before any scientific import."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
THREADS = "4"
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = THREADS
os.environ.update(CUDA_VISIBLE_DEVICES="GPU-00000000-0000-4000-8000-000000000002", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", PYTHONUNBUFFERED="1")
if os.nice(0) < 19:
    os.nice(19 - os.nice(0))
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    if "--detach" in sys.argv:
        args = [value for value in sys.argv[1:] if value != "--detach"]
        run_name = "diagnostic_checkpoint_reevaluation_gpu1_20261204"
        report = ROOT / "reports" / run_name
        if "--report-dir" in args:
            report = Path(args[args.index("--report-dir") + 1]).resolve()
        report.mkdir(parents=True, exist_ok=True)
        log_path = report / "worker.log"
        with log_path.open("ab") as log:
            process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), *args], cwd=ROOT,
                                       env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        launch = {"pid": process.pid, "command": [sys.executable, str(Path(__file__).resolve()), *args],
                  "log_path": str(log_path), "status_path": str(report / "status.json")}
        (report / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
        print(json.dumps(launch, indent=2))
    else:
        from analysis.diagnostic_reevaluation_gpu import main
        main()
