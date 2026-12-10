#!/usr/bin/env python3
"""Persistent, resumable CPU queue for both GNN pipelines and both singlets.

Every child belongs to this supervisor; no unrelated GPU/CPU process is touched.
Training failures remain failures until inspected and explicitly retried.
"""
from pathlib import Path
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.gnn_benchmark.data import write_json


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def build_jobs(run_id, models, datasets, seeds, updates, threads):
    jobs = []
    python = str(ROOT / ".envs/gnn/bin/python")
    for seed in seeds:
        for model in models:
            for dataset in datasets:
                prepared = ROOT / "Common/data/metadata/gnn_benchmark_v1" / dataset
                splits = json.loads((prepared / "splits.json").read_text())
                if isinstance(splits, dict):
                    splits = splits["splits"]
                for pipeline in ["P1", "P2"]:
                    version = "p1_native_loss_v1" if pipeline == "P1" else "p2_diagnosis_loss_v1"
                    definitions = [None] if pipeline == "P1" else [s["id"] for s in splits]
                    for split in definitions:
                        label = split or "all_splits"
                        out = ROOT / "GNN_pilot" / pipeline / "results/benchmarks" / version / run_id / dataset / model / label / f"seed_{seed}"
                        script = "train_native.py" if pipeline == "P1" else "train_diagnosis.py"
                        command = [python, str(ROOT / "GNN_pilot" / pipeline / "scripts" / script),
                                   "--prepared", str(prepared), "--model", model, "--seed", str(seed),
                                   "--updates", str(updates), "--out", str(out), "--device", "cpu", "--threads", str(threads)]
                        evaluate = [python, str(ROOT / "GNN_pilot/scripts/02_evaluation/evaluate_gnn_run.py"),
                                    "--prepared", str(prepared), "--run-dir", str(out), "--pipeline", pipeline,
                                    "--model", model, "--seed", str(seed), "--threads", str(threads)]
                        if split:
                            command += ["--split-id", split]
                            evaluate += ["--split-id", split]
                        jobs.append({"id": ":".join([pipeline, dataset, model, label, str(seed)]),
                                     "pipeline": pipeline, "dataset": dataset, "model": model, "seed": seed,
                                     "split_id": split, "out": str(out), "train_command": command,
                                     "eval_command": evaluate, "state": "planned", "attempts": 0})
    # The first split of every condition is reached before the remaining LPO jobs.
    jobs.sort(key=lambda j: (seeds.index(j["seed"]),
                            0 if j["split_id"] in [None, "seed_20261105_fold_0", "pair_0"] else 1,
                            models.index(j["model"]), datasets.index(j["dataset"]), j["pipeline"], j["split_id"] or ""))
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="run_20261111")
    parser.add_argument("--models", nargs="+", default=["scnet", "scgnn", "scgae", "cgc", "gcn", "mlp"])
    parser.add_argument("--datasets", nargs="+", default=["velmeshev", "perez"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[20261111, 20261112, 20261113])
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--job-limit", type=int)
    args = parser.parse_args()
    folder = ROOT / "Common/reports/gnn_execution_20261111" / args.run_id
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / "supervisor.json"
    jobs = build_jobs(args.run_id, args.models, args.datasets, args.seeds, args.updates, args.threads)
    if args.job_limit:
        jobs = jobs[:args.job_limit]
    if state_path.exists():
        previous = {j["id"]: j for j in json.loads(state_path.read_text())["jobs"]}
        for job in jobs:
            old = previous.get(job["id"])
            if old:
                job.update({key: old[key] for key in ["state", "attempts", "started", "ended", "last_error"] if key in old})
            if job["state"] in ["training", "evaluating"]:
                job["state"] = "planned"
            if args.retry_failed and job["state"] == "failed":
                job["state"] = "planned"
    for job in jobs:
        if (Path(job["out"]) / "completion.json").exists():
            completion = json.loads((Path(job["out"]) / "completion.json").read_text())
            if completion.get("status") == "complete":
                job["state"] = "complete"

    active = {}
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": str(args.threads), "OPENBLAS_NUM_THREADS": str(args.threads),
                        "MKL_NUM_THREADS": str(args.threads), "NUMEXPR_NUM_THREADS": str(args.threads),
                        "TF_NUM_INTRAOP_THREADS": str(args.threads), "TF_NUM_INTEROP_THREADS": "1",
                        "TF_CPP_MIN_LOG_LEVEL": "2", "MPLBACKEND": "Agg", "DGLBACKEND": "pytorch",
                        "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1",
                        "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in ["Common/src", "GNN_pilot/P1/src", "GNN_pilot/P2/src"])})

    def save(status="running"):
        counts = {key: sum(j["state"] == key for j in jobs) for key in ["planned", "training", "evaluating", "complete", "failed"]}
        write_json(state_path, {"status": status, "pid": os.getpid(), "updated": now(), "run_id": args.run_id,
                              "updates_per_training": args.updates, "workers": args.workers,
                              "threads_per_worker": args.threads, "counts": counts, "jobs": jobs})
        return counts

    def start(job, phase):
        out = Path(job["out"])
        (out / "logs").mkdir(parents=True, exist_ok=True)
        handle = (out / "logs" / f"{phase}.log").open("a")
        command = job["train_command"] if phase == "training" else job["eval_command"]
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        job["state"] = phase
        job["started"] = job.get("started") or now()
        active[job["id"]] = (process, handle, job)
        print(f"{now()} {phase} {job['id']} pid={process.pid}", flush=True)

    if args.plan_only:
        save("planned")
        print(json.dumps({"jobs": len(jobs), "state_path": str(state_path)}), flush=True)
        return
    save()
    try:
        while True:
            for ident, (process, handle, job) in list(active.items()):
                result = process.poll()
                if result is None:
                    continue
                handle.close()
                del active[ident]
                if result:
                    job["state"] = "failed"
                    job["last_error"] = f"child exit {result}; see {job['out']}/logs/"
                    job["ended"] = now()
                    print(f"{now()} FAILED {ident} exit={result}", flush=True)
                elif job["state"] == "training":
                    if not (Path(job["out"]) / "embedding.npy").exists():
                        job["state"] = "failed"
                        job["last_error"] = "Trainer returned without embedding.npy"
                    else:
                        start(job, "evaluating")
                else:
                    marker = Path(job["out"]) / "completion.json"
                    valid = marker.exists() and json.loads(marker.read_text()).get("status") == "complete"
                    job["state"] = "complete" if valid else "failed"
                    job["ended"] = now()
                    print(f"{now()} {job['state']} {ident}", flush=True)
            room = args.workers - len(active)
            if room > 0 and shutil.disk_usage(ROOT).free > 1024**3:
                for job in [j for j in jobs if j["state"] == "planned"][:room]:
                    job["attempts"] += 1
                    if (Path(job["out"]) / "embedding.npy").exists():
                        start(job, "evaluating")
                    else:
                        start(job, "training")
            counts = save()
            if not active and counts["planned"] == 0:
                status = "complete" if counts["failed"] == 0 else "incomplete"
                save(status)
                print(json.dumps({"status": status, **counts}), flush=True)
                return 0 if status == "complete" else 1
            time.sleep(5)
    except KeyboardInterrupt:
        save("supervisor_interrupted_children_checkpoint_status_preserved")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
