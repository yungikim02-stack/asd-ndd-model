#!/usr/bin/env python3
"""Freeze and run iPSC-only fresh HJL v2 training and native classification."""
from datetime import datetime
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config.json"
REPORT = ROOT / "reports"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "4"
os.environ.update(CUDA_VISIBLE_DEVICES="GPU-00000000-0000-4000-8000-000000000002",
                  OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", PYTHONUNBUFFERED="1")
sys.path.insert(0, str(ROOT / "src"))
from ipsc_protocol import freeze_plan, verify_plan, read, write, now


def alive(pid):
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().split(") ", 1)[1].split()[0] != "Z"
    except (OSError, ValueError, IndexError, TypeError):
        return False


def progress(stage, **facts):
    write(REPORT / "pipeline_status.json", {"stage": stage, "pid": os.getpid(),
        "updated_KST": now(), "complete": False, **facts})


def run():
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "pipeline.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_plan()
        if os.nice(0) < 19:
            os.nice(19 - os.nice(0))
        configuration = read(CONFIG)
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": configuration["gpu_uuid"]}
        stages = [("training", ROOT / "scripts/03_train.py"),
                  ("test_classification_and_report", ROOT / "scripts/04_evaluate.py")]
        try:
            for stage, script in stages:
                verify_plan()
                progress(stage)
                with (ROOT / "logs" / f"{stage}.log").open("ab") as log:
                    worker = subprocess.Popen([sys.executable, "-u", str(script), "--config", str(CONFIG)],
                        cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT)
                    progress(stage, worker_pid=worker.pid)
                    code = worker.wait()
                if code:
                    raise RuntimeError(f"{stage} worker {worker.pid} exited {code}")
            verify_plan()
            metrics = read(ROOT / configuration["output"] / "evaluation_metrics.json")
            if not metrics.get("complete") or not (REPORT / "report.md").is_file():
                raise RuntimeError("Native test evaluation or the final report is incomplete")
            progress("complete", complete=True, report=str(REPORT / "report.md"))
        except BaseException as error:
            progress("failed", error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--detach", action="store_true")
    action.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        plan = freeze_plan()
        print(json.dumps({"frozen_KST": plan["frozen_KST"], "identity_sha256": plan["identity_sha256"]}))
        return
    if args.status:
        value = read(REPORT / "pipeline_status.json") if (REPORT / "pipeline_status.json").exists() else {"stage": "preparing_data_and_external_knowledge"}
        value["process_running"] = alive(value.get("pid"))
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    verify_plan()
    if args.detach:
        launch = REPORT / "pipeline_launch.json"
        if launch.exists() and alive(read(launch).get("pid")):
            raise RuntimeError("This iPSC pipeline is already running")
        (ROOT / "logs").mkdir(exist_ok=True)
        with (ROOT / "logs/pipeline.log").open("ab") as log:
            worker = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())],
                cwd=ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        value = {"pid": worker.pid, "started_KST": now(),
            "script": str(Path(__file__).resolve()), "survives_disconnect": True,
            "scientific_plan_identity_sha256": verify_plan()["identity_sha256"]}
        write(launch, value)
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    run()


if __name__ == "__main__":
    main()
