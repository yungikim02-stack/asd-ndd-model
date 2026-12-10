#!/usr/bin/env python3
"""Read-only, bounded progress watch for the P1/P2 benchmark supervisor."""
from pathlib import Path
import argparse
import datetime as dt
import json
import shutil
import time

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run_20261111")
    parser.add_argument("--interval", type=float, default=45)
    parser.add_argument("--window", type=float, default=900)
    parser.add_argument("--stop-after-cgc-correction", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.interval <= 60 or args.window < 0:
        parser.error("Use an interval between 1 and 60 seconds and a nonnegative window.")
    state_path = ROOT / "Common/reports/gnn_execution_20261111" / args.run_id / "supervisor.json"
    started = time.monotonic()
    while True:
        state = read(state_path)
        counts, jobs = state.get("counts", {}), state.get("jobs", [])
        now = dt.datetime.now(dt.timezone.utc)
        gpu = []
        for job in jobs:
            if job.get("state") == "training" and job.get("resource", "").startswith("gpu:"):
                progress = read(Path(job["out"]) / "status.json")
                gpu.append("{}:{}:{}:{}/3000".format(job["resource"], job["dataset"], job["model"], progress.get("completed_updates", "starting")))
        free = shutil.disk_usage(ROOT).free / 1024**3
        print("{} complete={}/{} training={} evaluating={} trained={} failed={} free={:.2f}GiB {}".format(
            now.strftime("%H:%M:%S UTC"), counts.get("complete", 0), len(jobs),
            counts.get("training", 0), counts.get("evaluating", 0), counts.get("trained", 0),
            counts.get("failed", 0), free, " ".join(gpu)), flush=True)
        if counts.get("failed", 0):
            for job in jobs:
                if job.get("state") == "failed":
                    print("FAILED", job["id"], job.get("last_error"), job["out"], flush=True)
            return 2
        if free < 1.2:
            print("WATCH_ALERT low_disk", flush=True)
            return 3
        updated = state.get("updated")
        if updated and (now - dt.datetime.fromisoformat(updated)).total_seconds() > 180:
            print("WATCH_ALERT stale_supervisor", state.get("pid"), updated, flush=True)
            return 4
        if jobs and counts.get("complete") == len(jobs):
            print("WATCH_EVENT all_supervisor_jobs_complete; final qualification and report still required", flush=True)
            return 0
        if args.stop_after_cgc_correction:
            pilots = [j for j in jobs if j["pipeline"] == "P1" and j["model"] == "cgc" and j["seed"] == 20261111]
            if len(pilots) == 2 and all(j["state"] == "complete" and read(Path(j["out"]) / "manifest.json").get("optimizer_backend") == "cgc_official_optimizer_v1" for j in pilots):
                print("WATCH_EVENT corrected_cgc_pilots_complete", flush=True)
                return 0
        if time.monotonic() - started >= args.window:
            print("WATCH_EVENT window_complete", flush=True)
            return 0
        time.sleep(min(args.interval, max(0.01, args.window - (time.monotonic() - started))))


if __name__ == "__main__":
    raise SystemExit(main())
