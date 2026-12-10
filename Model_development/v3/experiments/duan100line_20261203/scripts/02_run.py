#!/usr/bin/env python3
"""Start or inspect the detached v3 100-line SCZ training workflow."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--detach", action="store_true")
    choice.add_argument("--worker", action="store_true")
    choice.add_argument("--status", action="store_true")
    args = parser.parse_args()
    config_path = ROOT / "config.json"
    config = json.loads(config_path.read_text())
    status_path = ROOT / "status.json"
    if args.status:
        state = json.loads(status_path.read_text()) if status_path.exists() else {"stage": "not_started"}
        pid = state.get("pid")
        state["worker_alive"] = bool(pid and Path(f"/proc/{pid}").exists())
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return
    if args.detach:
        if status_path.exists():
            state = json.loads(status_path.read_text())
            pid = state.get("pid")
            if pid and Path(f"/proc/{pid}/cmdline").exists():
                cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
                if str(Path(__file__).resolve()).encode() in cmdline:
                    raise SystemExit(f"Workflow already running: PID {pid}")
        (ROOT / "logs").mkdir(exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=config["physical_gpu_uuid"],
                   OMP_NUM_THREADS=str(config["torch_threads"]), MPLBACKEND="Agg")
        with (ROOT / "logs/workflow.log").open("a") as log:
            process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=env, start_new_session=True)
        launch = {"pid": process.pid, "launched_KST": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                  "detached": True, "log": str(ROOT / "logs/workflow.log")}
        (ROOT / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
        print(json.dumps(launch, ensure_ascii=False, indent=2))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = config["physical_gpu_uuid"]
    from duan_v3.workflow import run
    run(config_path)


if __name__ == "__main__":
    main()
