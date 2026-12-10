#!/usr/bin/env python3
"""Resume/adopt our GNN jobs with bounded GPU slots and independent CPU slots."""
from pathlib import Path
import argparse
import datetime as dt
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.gnn_benchmark.data import write_json

spec = importlib.util.spec_from_file_location("_gnn_job_plan", ROOT / "GNN_pilot/scripts/04_orchestration/run_gnn_benchmarks.py")
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)
PROTOCOL = "shared_supported128_v2"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def trained(job, updates):
    root = Path(job["out"])
    path = root / "manifest.json"
    if not path.exists() or not (root / "embedding.npy").exists():
        return False
    m = json.loads(path.read_text())
    actual = m.get("completed_updates", m.get("optimizer_updates", m.get("updates", 0)))
    return int(actual) == updates and m.get("status") in {"complete", "completed"}


def complete(job):
    root = Path(job["out"])
    paths = [root / "completion.json", root / "evaluation/metrics/evaluation.json", root / "evaluation/metrics/perturbation.json"]
    if not all(p.exists() for p in paths):
        return False
    m = [json.loads(p.read_text()) for p in paths]
    return m[0].get("status") == "complete" and all(v.get("evaluation_protocol") == PROTOCOL for v in m[1:])


class Adopted:
    def __init__(self, process, job, phase, updates):
        self.pid = process.pid
        self.created = process.create_time()
        self.job, self.phase, self.updates = job, phase, updates

    def poll(self):
        try:
            p = psutil.Process(self.pid)
            alive = p.create_time() == self.created and p.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            alive = False
        if alive:
            return None
        ok = trained(self.job, self.updates) if self.phase == "training" else complete(self.job)
        return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="run_20261111")
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    root = ROOT / "Common/reports/gnn_execution_20261111" / args.run_id
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "resource_supervisor.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = root / "supervisor.json"
    resource_path = root / "resources.json"
    defaults = {"cpu_workers": args.cpu_workers, "cpu_threads": args.threads, "eval_threads": 2, "cpu_training_slots": 2,
                "gpu_ids": [], "gpu_threads": 2, "gpu_fraction": .05,
                "gpu_max_own_mib": 2048, "gpu_min_free_mib": 2300,
                "gpu_models": {"P1": ["scnet", "cgc", "gcn", "mlp"],
                               "P2": ["scnet", "scgnn", "cgc", "gcn", "mlp"]},
                "tf_compiled": True}
    if not resource_path.exists():
        write_json(resource_path, defaults)
    jobs = plan.build_jobs(args.run_id, ["scnet", "scgnn", "scgae", "cgc", "gcn", "mlp"],
                           ["velmeshev", "perez"], [20261111, 20261112, 20261113], args.updates, args.threads)
    previous = {j["id"]: j for j in json.loads(state_path.read_text()).get("jobs", [])} if state_path.exists() else {}
    for job in jobs:
        old = previous.get(job["id"], {})
        for key in ["attempts", "started", "last_error", "ended"]:
            if key in old:
                job[key] = old[key]
        if complete(job):
            job["state"] = "complete"
        elif trained(job, args.updates):
            job["state"] = "trained"
        elif old.get("state") == "failed" and not args.retry_failed:
            job["state"] = "failed"
    active = {}
    by_out = {str(Path(j["out"]).resolve()): j for j in jobs}
    # Only adopt exact known benchmark commands/outputs owned by this uid.
    for process in psutil.process_iter(["pid", "uids", "cmdline"]):
        try:
            if process.info["uids"] is None or process.info["uids"].real != os.getuid():
                continue
            command = process.info["cmdline"] or []
            flag = "--run-dir" if "--run-dir" in command else "--out" if "--out" in command else None
            if flag is None:
                continue
            target = str(Path(command[command.index(flag) + 1]).resolve())
            job = by_out.get(target)
            valid = any(Path(v).name in {"train_native.py", "train_scgae_scaled.py", "train_cgc_native_optimizer.py", "train_diagnosis.py", "train_diagnosis_tf_compiled.py", "train_scgae_torch.py", "91_evaluate_gnn_run.py"} for v in command)
            if not job or not valid:
                continue
            if job["id"] in active:
                raise RuntimeError(f"Duplicate live job: {job['id']}")
            phase = "evaluating" if flag == "--run-dir" else "training"
            job["state"] = phase
            job["pid"] = process.pid
            resource = "cpu"
            device_file = Path(job["out"]) / "training_device.json"
            if phase == "training" and device_file.exists():
                device = json.loads(device_file.read_text())
                if device.get("device", "").startswith("cuda") and device.get("pid") == process.pid:
                    resource = "gpu:" + str(device["physical_gpu"])
            job["resource"] = resource
            job["adopted"] = True
            active[job["id"]] = (Adopted(process, job, phase, args.updates), None, job)
            print(now(), "adopted", job["id"], process.pid, flush=True)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def save(status="running", resources=None):
        counts = {key: sum(j["state"] == key for j in jobs) for key in ["planned", "trained", "training", "evaluating", "complete", "failed"]}
        write_json(state_path, {"status": status, "controller": "resource_supervisor_v2", "pid": os.getpid(),
            "updated": now(), "run_id": args.run_id, "updates_per_training": args.updates,
            "evaluation_protocol": PROTOCOL, "resources": resources, "counts": counts, "jobs": jobs})
        return counts

    def start(job, phase, resource, resources):
        out = Path(job["out"])
        (out / "logs").mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        gpu = resource.startswith("gpu:")
        threads = int(resources["gpu_threads"] if gpu else resources["eval_threads"] if phase == "evaluating" else resources["cpu_threads"])
        env.update({"OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
                    "MKL_NUM_THREADS": str(threads), "NUMEXPR_NUM_THREADS": str(threads),
                    "TF_NUM_INTRAOP_THREADS": str(threads), "TF_NUM_INTEROP_THREADS": "1",
                    "TF_CPP_MIN_LOG_LEVEL": "2", "MPLBACKEND": "Agg", "DGLBACKEND": "pytorch",
                    "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1",
                    "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in ["Common/src", "GNN_pilot/P1/src", "GNN_pilot/P2/src"])})
        command = list(job["train_command"] if phase == "training" else job["eval_command"])
        command[command.index("--threads") + 1] = str(threads)
        if phase == "training" and gpu:
            physical = resource.split(":")[1]
            command[command.index("--device") + 1] = "cuda:0"
            wrapper = [command[0], str(ROOT / "GNN_pilot/scripts/04_orchestration/run_gnn_gpu.py"), "--physical-gpu", physical,
                       "--fraction", str(resources["gpu_fraction"]), "--max-own-mib", str(resources["gpu_max_own_mib"])]
            if job["pipeline"] == "P2" and job["model"] == "cgc":
                wrapper.append("--cgc-checkpoint")
            command = wrapper + command[1:]
        elif phase == "training":
            write_json(out / "training_device.json", {"device": "cpu", "recorded_by": "resource_supervisor_v2"})
            if resources.get("scgae_native_scaled_backend") and job["pipeline"] == "P1" and job["model"] == "scgae":
                command[1] = str(ROOT / "GNN_pilot/P1/scripts/train_scgae_scaled.py")
            elif resources.get("scgae_torch_backend") and job["pipeline"] == "P2" and job["model"] == "scgae":
                command[1] = str(ROOT / "GNN_pilot/P2/scripts/train_scgae_torch.py")
            elif resources.get("tf_compiled") and job["pipeline"] == "P2" and job["model"] == "scgae":
                command[1] = str(ROOT / "GNN_pilot/P2/scripts/train_diagnosis_tf_compiled.py")
        handle = (out / "logs" / f"{phase}_resource_v2.log").open("a")
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        job.update(state=phase, resource=resource, pid=process.pid, actual_command=command,
                   started=job.get("started") or now(), adopted=False)
        active[job["id"]] = (process, handle, job)
        print(now(), phase, resource, job["id"], process.pid, flush=True)

    save()
    try:
        while True:
            resources = {**defaults, **json.loads(resource_path.read_text())}
            for ident, (process, handle, job) in list(active.items()):
                result = process.poll()
                if result is None:
                    continue
                if handle:
                    handle.close()
                del active[ident]
                if result:
                    job.update(state="failed", last_error=f"child exit {result}; inspect per-run logs", ended=now())
                    print(now(), "FAILED", ident, result, flush=True)
                elif job["state"] == "training":
                    job["state"] = "trained" if trained(job, args.updates) else "failed"
                else:
                    job["state"] = "complete" if complete(job) else "failed"
                    job["ended"] = now()
                    print(now(), job["state"], ident, flush=True)
            cpu_used = sum(j[2].get("resource", "cpu") == "cpu" for j in active.values())
            gpu_used = {j[2]["resource"].split(":")[1] for j in active.values() if j[2].get("resource", "cpu").startswith("gpu:")}
            disk_ok = shutil.disk_usage(ROOT).free > 1024**3
            if disk_ok:
                for gpu_id in map(str, resources["gpu_ids"]):
                    if gpu_id in gpu_used:
                        continue
                    try:
                        free = subprocess.check_output(["nvidia-smi", "-i", gpu_id, "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True, timeout=4)
                        if int(free.strip()) < resources["gpu_min_free_mib"]:
                            continue
                    except Exception:
                        continue
                    candidate = next((j for j in jobs if j["state"] == "planned" and j["model"] in resources["gpu_models"].get(j["pipeline"], []) and j["model"] not in resources.get("excluded_models", {}).get(j["pipeline"], [])), None)
                    if candidate:
                        candidate["attempts"] += 1
                        start(candidate, "training", f"gpu:{gpu_id}", resources)
                room = int(resources["cpu_workers"]) - cpu_used
                # Preserve at least one CPU slot for CPU-only training when available.
                trained_jobs = [j for j in jobs if j["state"] == "trained"]
                cpu_jobs = [j for j in jobs if j["state"] == "planned" and j["model"] not in resources.get("excluded_models", {}).get(j["pipeline"], []) and (
                    not resources["gpu_ids"] or
                    j["model"] not in resources["gpu_models"].get(j["pipeline"], []) or
                    j["model"] in resources.get("cpu_fallback_models", {}).get(j["pipeline"], []))]
                cpu_training = sum(j[2]["state"] == "training" and j[2].get("resource") == "cpu" for j in active.values())
                cpu_training_room = max(0, int(resources["cpu_training_slots"]) - cpu_training)
                if room > 0 and cpu_jobs and cpu_training_room > 0:
                    start(cpu_jobs[0], "training", "cpu", resources)
                    cpu_jobs[0]["attempts"] += 1
                    room -= 1
                    cpu_training_room -= 1
                    cpu_jobs = cpu_jobs[1:]
                for job in trained_jobs[:max(room, 0)]:
                    start(job, "evaluating", "cpu", resources)
                    room -= 1
                for job in cpu_jobs[:min(max(room, 0), cpu_training_room)]:
                    start(job, "training", "cpu", resources)
                    job["attempts"] += 1
            counts = save(resources=resources)
            if not active and not counts["planned"] and not counts["trained"]:
                status = "complete" if counts["failed"] == 0 else "incomplete"
                save(status, resources)
                return 0 if status == "complete" else 1
            time.sleep(5)
    except KeyboardInterrupt:
        save("controller_interrupted_live_children_preserved")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
