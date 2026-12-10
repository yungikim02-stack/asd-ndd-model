#!/usr/bin/env python
"""Capture reproducible environment and hardware evidence; never start GPU jobs."""
import argparse
import importlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3]


def command(args):
    proc = subprocess.run(args, text=True, capture_output=True, timeout=30)
    return {"returncode": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "Common/reports/environment/environment_check.json")
    args = parser.parse_args()
    imports = {}
    for module in ["numpy", "scipy", "pandas", "anndata", "scanpy", "sklearn", "h5py", "umap", "igraph", "leidenalg", "statsmodels", "yaml", "openpyxl"]:
        try:
            loaded = importlib.import_module(module)
            imports[module] = {"ok": True, "version": getattr(loaded, "__version__", "see pip lock")}
        except Exception as error:
            imports[module] = {"ok": False, "error": repr(error)}
    report = {
        "checked_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "imports": imports,
        "disk": dict(shutil.disk_usage(ROOT)._asdict()),
        "pip_check": command([sys.executable, "-m", "pip", "check"]),
        "gpu": command(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version", "--format=csv"]) if shutil.which("nvidia-smi") else None,
        "memory": command(["free", "-h"]),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if all(value["ok"] for value in imports.values()) and report["pip_check"]["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
