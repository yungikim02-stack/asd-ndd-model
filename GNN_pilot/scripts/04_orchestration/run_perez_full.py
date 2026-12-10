#!/usr/bin/env python3
"""Durable, restartable P2-only full-Perez training/evaluation supervisor.

The systemd user service owns this process, not the SSH or IDE session. Only
commands with an exact output directory in this run are adopted after restart.
All model and evaluation children write separate atomic completion records.
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import psutil
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.gnn_benchmark.data import write_json

RUN_ID = "run_20261112_perez_all_div"
PROTOCOL = "perez_all_div_supported128_v1"
MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {} if default is None else default


def alive(pid, created=None):
    try:
        p = psutil.Process(int(pid))
        return p.status() != psutil.STATUS_ZOMBIE and (created is None or abs(p.create_time()-created) < .01)
    except (psutil.NoSuchProcess, ValueError, TypeError):
        return False


def is_trained(job, updates):
    out = Path(job["out"])
    m = read(out / "manifest.json")
    return (m.get("status") == "completed" and m.get("completed_updates") == updates
            and m.get("cells") == 97412 and m.get("cpu_canonical_embedding") is True
            and (out / "embedding.npy").is_file() and (out / "checkpoint.pt").is_file())


def is_complete(job):
    m = read(Path(job["out"]) / "completion.json")
    return (m.get("status") == "complete" and m.get("evaluation_protocol") == PROTOCOL
            and m.get("extras_complete") is True and m.get("evaluation", {}).get("cells") == 97412
            and m.get("perturbation", {}).get("full_wrapper_complete") is True)


def cuda_initialization_failure(path):
    """Recognize CUDA runtime-start failures before model/loss initialization.

    An already initialized GPU child may remain healthy after a different GPU
    develops a driver fault. Never reset a device or terminate such children.
    Failed runtime launches do not consume the scientific-training retry budget.
    """
    if not path or not Path(path).is_file():
        return False
    with Path(path).open("rb") as handle:
        handle.seek(max(0, Path(path).stat().st_size - 16384))
        tail = handle.read().decode("utf-8", errors="replace")
    return ("set_per_process_memory_fraction" in tail and "_cuda_init" in tail
            and ("CUDA unknown error" in tail or "No CUDA GPUs are available" in tail
                 or "CUDA driver initialization failed" in tail))


def initialization_failure_logs(job):
    logs = Path(job["out"]) / "logs"
    return sorted(str(p) for p in logs.glob("training_attempt_*.log")
                  if cuda_initialization_failure(p))


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.control = ROOT / "Common/reports/p2_perez_full_20261112"
        self.control.mkdir(parents=True, exist_ok=True)
        self.lock = (self.control / "supervisor.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.config_path = ROOT / "GNN_pilot/P2/configs/p2_perez_full_all_div_v1.yaml"
        self.config = yaml.safe_load(self.config_path.read_text())
        self.prepared = ROOT / self.config["prepared"]
        self.run = ROOT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1" / RUN_ID
        self.resources_path = self.control / "resources.json"
        self.defaults = {"gpu_ids": ["1"], "gpu_slots_per_device": 1,
            "gpu_fraction": .55, "gpu_min_free_mib": 14000, "gpu_max_own_mib": 16000,
            "threads": 2, "eval_workers": 2, "cpu_training_slots": 0,
            "cpu_training_models": ["mlp"], "context_batch_size": 8,
            "min_free_disk_mib": 400, "max_attempts": 3, "poll_seconds": 10,
            "memory_min_available_gib": 8}
        if not self.resources_path.exists():
            write_json(self.resources_path, self.defaults)
        self.jobs = []
        # Run all model structures for the first seed before repeating seeds.
        for seed in self.config["seeds"]:
            for split in self.config["split_ids"]:
                for model in MODELS:
                    out = self.run / "perez" / model / split / f"seed_{seed}"
                    self.jobs.append({"id": f"{model}/{split}/seed_{seed}", "model": model,
                        "split_id": split, "seed": seed, "out": str(out),
                        "state": "planned", "train_attempts": 0, "eval_attempts": 0})
        self.pca = {"id": "pca50", "model": "pca50", "out": str(self.run / "perez/pca50/all_splits/seed_20261111"),
                    "state": "planned", "eval_attempts": 0}
        self.jobs.append(self.pca)
        self.active = {}
        self.stage = "waiting_for_preparation"
        self.stop_requested = False
        self.failure = None
        self.updated_initial = False
        old = read(self.control / "status.json")
        by_id = {j["id"]: j for j in old.get("jobs", [])}
        for job in self.jobs:
            previous = by_id.get(job["id"], {})
            for field in ("train_attempts", "eval_attempts", "last_error", "started", "finished",
                          "cuda_initialization_failure_logs", "cuda_initialization_recovered_at"):
                if field in previous:
                    job[field] = previous[field]
            if is_complete(job):
                job["state"] = "complete"
            elif job is not self.pca and is_trained(job, self.config["updates"]):
                job["state"] = "trained"
            elif previous.get("state") == "failed":
                last = previous.get("last_error") or {}
                if last.get("phase") == "training" and cuda_initialization_failure(last.get("log")):
                    job["cuda_initialization_failure_logs"] = initialization_failure_logs(job)
                    job["cuda_initialization_recovered_at"] = now()
                    job["state"] = "planned"
                    print(now(), "REQUEUE_CUDA_INITIALIZATION", job["id"],
                          "logs preserved", len(job["cuda_initialization_failure_logs"]), flush=True)
                else:
                    job["state"] = "failed"
        self.adopt()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop_requested", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop_requested", True))

    def env(self, gpu=None):
        env = os.environ.copy()
        threads = str(self.resources["threads"])
        env.update({key: threads for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS")})
        env.update({"TF_NUM_INTEROP_THREADS": "1", "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu),
                    "TF_CPP_MIN_LOG_LEVEL": "2", "MPLBACKEND": "Agg", "DGLBACKEND": "pytorch", "PYTHONUNBUFFERED": "1",
                    "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in ("Common/src", "GNN_pilot/P2/src"))})
        return env

    def adopt(self):
        targets = {str(Path(j["out"]).resolve()): j for j in self.jobs}
        for p in psutil.process_iter(["pid", "uids", "cmdline", "create_time"]):
            try:
                if p.info["uids"].real != os.getuid():
                    continue
                cmd = p.info["cmdline"] or []
                names = {Path(v).name for v in cmd}
                if not names.intersection({"train_perez_full.py", "102_evaluate_perez_full.py"}):
                    continue
                flag = "--out" if "--out" in cmd else "--run-dir"
                if flag not in cmd:
                    continue
                job = targets.get(str(Path(cmd[cmd.index(flag)+1]).resolve()))
                if job is None:
                    continue
                if job["id"] in self.active:
                    raise RuntimeError(f"Duplicate live jobs: {job['id']}")
                phase = "training" if flag == "--out" else "evaluating"
                device = read(Path(job["out"]) / "training_device.json") if phase == "training" else {}
                gpu = device.get("physical_gpu") if str(device.get("device", "")).startswith("cuda") else None
                self.active[job["id"]] = {"pid": p.pid, "created": p.create_time(), "phase": phase,
                                           "gpu": gpu, "job": job, "adopted": True}
                job.update(state=phase, pid=p.pid, adopted=True)
                print(now(), "ADOPT", job["id"], p.pid, flush=True)
            except (psutil.NoSuchProcess, psutil.AccessDenied, IndexError):
                continue

    def save(self, status="running"):
        counts = {state: sum(j["state"] == state for j in self.jobs) for state in
                  ("planned", "training", "trained", "evaluating", "complete", "failed")}
        progress = {"status": status, "stage": self.stage, "updated_at_utc": now(), "run_id": RUN_ID,
            "pid": os.getpid(), "pipeline": "P2", "dataset": "perez", "cells": 97412,
            "contexts": [50, 100, 150], "original_cell_types": 11, "diagnosis_cell_types": 10,
            "neural_jobs": 162, "PCA_references": 1, "counts": counts,
            "resources": self.resources, "active_pids": [v["pid"] for v in self.active.values()],
            "failure": self.failure, "jobs": self.jobs}
        write_json(self.control / "status.json", progress)
        return counts

    def start(self, job, phase, gpu=None):
        out = Path(job["out"])
        (out / "logs").mkdir(parents=True, exist_ok=True)
        common = ["--prepared", str(self.prepared), "--threads", str(self.resources["threads"])]
        if phase == "training":
            command = [str(ROOT / ".envs/gnn/bin/python"), str(ROOT / "GNN_pilot/P2/scripts/train_perez_full.py"),
                       *common, "--model", job["model"], "--split-id", job["split_id"], "--seed", str(job["seed"]),
                       "--updates", str(self.config["updates"]), "--out", str(out),
                       "--device", "cpu" if gpu is None else "cuda:0", "--config", str(self.config_path),
                       "--context-batch-size", str(self.resources["context_batch_size"]),
                       "--gpu-memory-fraction", str(self.resources["gpu_fraction"])]
            field = "train_attempts"
        else:
            python = ".envs/analysis/bin/python" if job is self.pca else ".envs/gnn/bin/python"
            command = [str(ROOT / python), str(ROOT / "GNN_pilot/scripts/02_evaluation/evaluate_full.py"), "--dataset", "perez",
                       *common, "--run-dir", str(out), "--query-cap", "2", "--controls", "20"]
            if job is self.pca:
                command.append("--pca-reference")
            field = "eval_attempts"
        attempt = job.get(field, 0) + 1
        log = out / "logs" / f"{phase}_attempt_{attempt}.log"
        with log.open("a") as handle:
            p = subprocess.Popen(command, cwd=ROOT, env=self.env(gpu), stdin=subprocess.DEVNULL,
                                 stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        created = psutil.Process(p.pid).create_time()
        self.active[job["id"]] = {"pid": p.pid, "created": created, "phase": phase,
                                   "gpu": gpu, "job": job, "process": p}
        job.update(state=phase, pid=p.pid, command=command, current_log=str(log),
                   started=job.get("started") or now(), adopted=False)
        job[field] = attempt
        print(now(), "START", phase, job["id"], "GPU", gpu, "PID", p.pid, flush=True)

    def poll(self):
        for ident, active in list(self.active.items()):
            if "process" in active:
                rc = active["process"].poll()
                if rc is None:
                    continue
            else:
                if alive(active["pid"], active["created"]):
                    continue
                rc = 0
            job, phase = active["job"], active["phase"]
            del self.active[ident]
            ok = is_trained(job, self.config["updates"]) if phase == "training" else is_complete(job)
            if ok:
                job["state"] = "trained" if phase == "training" else "complete"
                if phase == "evaluating":
                    job["finished"] = now()
            else:
                field = "train_attempts" if phase == "training" else "eval_attempts"
                initialization_failure = (phase == "training" and active.get("gpu") is not None
                                          and cuda_initialization_failure(job.get("current_log")))
                if initialization_failure:
                    job["cuda_initialization_failure_logs"] = initialization_failure_logs(job)
                    job["cuda_initialization_recovered_at"] = now()
                    resources = {**self.defaults, **read(self.resources_path)}
                    resources.update(gpu_ids=[],
                                     resource_reason="Fresh CUDA initialization failed; new GPU launches disabled. Existing healthy GPU children preserved; CPU fallback continues.",
                                     cuda_new_dispatch_disabled_at_utc=now())
                    write_json(self.resources_path, resources)
                    self.resources = resources
                ignored = len(job.get("cuda_initialization_failure_logs", [])) if phase == "training" else 0
                retry = initialization_failure or job.get(field, 0) - ignored < int(self.resources["max_attempts"])
                job["state"] = ("planned" if phase == "training" else "trained") if retry else "failed"
                job["last_error"] = {"phase": phase, "exit_code": rc, "at_utc": now(), "retry": retry,
                                     "log": job.get("current_log")}
                if job is self.pca and retry:
                    job["state"] = "planned"
            print(now(), "END", phase, ident, "exit", rc, "state", job["state"], flush=True)

    def monitor_gpu_memory(self):
        owned = {a["pid"]: a for a in self.active.values() if a.get("gpu") is not None}
        if not owned:
            return
        try:
            devices = ",".join(sorted({str(a["gpu"]) for a in owned.values()}))
            output = subprocess.check_output(["nvidia-smi", "-i", devices,
                                              "--query-compute-apps=pid,used_memory",
                                              "--format=csv,noheader,nounits"], text=True, timeout=5,
                                             stderr=subprocess.STDOUT)
            for line in output.splitlines():
                fields = [v.strip() for v in line.split(",")]
                if len(fields) != 2 or not fields[0].isdigit() or not fields[1].isdigit():
                    continue
                pid, used = map(int, fields)
                if pid not in owned:
                    continue
                active = owned[pid]
                job = active["job"]
                job["peak_own_gpu_mib"] = max(job.get("peak_own_gpu_mib", 0), used)
                if used > self.resources["gpu_max_own_mib"] and not active.get("memory_guard_sent"):
                    active["memory_guard_sent"] = True
                    job["last_memory_guard"] = {"used_mib": used, "limit_mib": self.resources["gpu_max_own_mib"], "at_utc": now()}
                    os.kill(pid, signal.SIGTERM)
                    print(now(), "OWN_GPU_MEMORY_GUARD", job["id"], pid, used, flush=True)
        except (subprocess.SubprocessError, OSError):
            pass

    def disk_memory_ready(self):
        free_mib = shutil.disk_usage(self.run.resolve()).free / 1024**2
        memory = psutil.virtual_memory().available / 1024**3
        self.resources["observed_free_disk_mib"] = round(free_mib)
        self.resources["observed_available_memory_gib"] = round(memory, 2)
        return free_mib >= self.resources["min_free_disk_mib"] and memory >= self.resources["memory_min_available_gib"]

    def gpu_free(self, gpu):
        try:
            result = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                             text=True, timeout=5)
            return int(result.strip())
        except (subprocess.SubprocessError, ValueError, OSError):
            return 0

    def maybe_restore_gpu_dispatch(self):
        """Recheck fresh CUDA only when explicitly enabled after a driver fault.

        This allocates one scalar on the configured visible GPU. It neither
        resets devices nor signals any process. CPU jobs continue throughout.
        """
        if self.resources["gpu_ids"] or not self.resources.get("cuda_auto_recover", False):
            return
        path = self.control / "cuda_health_probe.json"
        last = read(path).get("checked_at_unix", 0)
        if time.time() - last < float(self.resources.get("cuda_probe_interval_seconds", 300)):
            return
        records, healthy = [], []
        code = ("import torch; torch.cuda.init(); "
                "v=torch.ones(1,device='cuda:0'); torch.cuda.synchronize(); "
                "assert v.item()==1; print('fresh_CUDA_allocation_passed')")
        for gpu in map(str, self.resources.get("cuda_auto_recover_gpu_ids", ["1"])):
            try:
                result = subprocess.run([str(ROOT / ".envs/gnn/bin/python"), "-c", code],
                                        cwd=ROOT, env=self.env(gpu), stdin=subprocess.DEVNULL,
                                        capture_output=True, text=True, timeout=20)
                passed = result.returncode == 0 and "fresh_CUDA_allocation_passed" in result.stdout
                records.append({"gpu": gpu, "passed": passed, "exit_code": result.returncode,
                                "output_tail": (result.stdout + result.stderr)[-4000:]})
                if passed:
                    healthy.append(gpu)
            except (subprocess.SubprocessError, OSError) as error:
                records.append({"gpu": gpu, "passed": False, "error": repr(error)})
        write_json(path, {"checked_at_unix": time.time(), "devices": records,
                          "healthy_for_fresh_CUDA": healthy, "device_reset_attempted": False})
        if healthy:
            resources = {**self.defaults, **read(self.resources_path)}
            resources.update(gpu_ids=healthy, cuda_dispatch_restored_at_utc=now(),
                             resource_reason="Fresh CUDA scalar allocation succeeded after external driver recovery; GPU dispatch restored alongside unchanged CPU jobs.")
            write_json(self.resources_path, resources)
            self.resources = resources
            print(now(), "FRESH_CUDA_RECOVERED", healthy, flush=True)

    def dispatch(self):
        if not self.disk_memory_ready():
            self.stage = "waiting_for_disk_or_RAM"
            return
        self.stage = "training_and_evaluation"
        eval_count = sum(a["phase"] == "evaluating" for a in self.active.values())
        candidates = [j for j in self.jobs if j["state"] == "trained" or (j is self.pca and j["state"] == "planned")]
        for job in candidates[:max(0, self.resources["eval_workers"]-eval_count)]:
            if not self.disk_memory_ready():
                break
            self.start(job, "evaluating")
        for gpu in map(str, self.resources["gpu_ids"]):
            occupied = sum(a["phase"] == "training" and a["gpu"] == gpu for a in self.active.values())
            for _ in range(max(0, int(self.resources["gpu_slots_per_device"])-occupied)):
                if self.gpu_free(gpu) < self.resources["gpu_min_free_mib"]:
                    break
                job = next((j for j in self.jobs if j is not self.pca and j["state"] == "planned"), None)
                if job is None or not self.disk_memory_ready():
                    break
                self.start(job, "training", gpu)
        cpu_count = sum(a["phase"] == "training" and a["gpu"] is None for a in self.active.values())
        for _ in range(max(0, self.resources["cpu_training_slots"]-cpu_count)):
            job = next((j for j in self.jobs if j is not self.pca and j["state"] == "planned"
                        and j["model"] in self.resources["cpu_training_models"]), None)
            if job is None or not self.disk_memory_ready():
                break
            self.start(job, "training")

    def wait_until_ready(self):
        ready = read(self.prepared / "preparation_complete.json").get("status") == "complete"
        qualification = read(self.control / "preflight.json")
        passed = qualification.get("status") == "passed"
        if qualification.get("status") == "failed":
            self.failure = qualification
            self.stage = "preflight_failed"
            self.save("needs_attention")
            return False
        if not ready:
            self.stage = "waiting_for_preparation"
            return False
        if not passed:
            self.stage = "waiting_for_numerical_and_resume_preflight"
            return False
        return True

    def finalise(self):
        report = [str(ROOT / ".envs/analysis/bin/python"), str(ROOT / "GNN_pilot/scripts/03_reporting/report_perez_full.py"),
                  "--run-id", RUN_ID, "--prepared", str(self.prepared)]
        audit = [str(ROOT / ".envs/analysis/bin/python"), str(ROOT / "GNN_pilot/scripts/03_reporting/verify_perez_full.py"),
                 "--run-id", RUN_ID]
        navigation = [str(ROOT / ".envs/analysis/bin/python"), str(ROOT / "GNN_pilot/scripts/05_maintenance/publish_perez_navigation.py"),
                      "--run-id", RUN_ID]
        # The later user request expanded Velmeshev too. A Perez-only publisher
        # must not restore the old Velmeshev subset in the shared entrypoints.
        owner = read(ROOT / "Common/reports/p2_full_followup_20261112/publication_owner.json")
        combined_owner = owner.get("status") in {"active", "complete"} and "velmeshev" in owner.get("datasets", [])
        stages = [("generate_reports_and_UMAP", report + ["--no-publish"]),
                  ("independent_validation", audit)]
        if not combined_owner:
            stages.extend([("publish_validated_reports", report),
                           ("update_current_navigation", navigation)])
        # Publish the replacement report only after numerical/source audits.
        for stage, command in stages:
            self.stage = stage
            self.save()
            with (self.control / "postprocessing.log").open("a") as handle:
                p = subprocess.Popen(command, cwd=ROOT, env=self.env(), stdin=subprocess.DEVNULL,
                                     stdout=handle, stderr=subprocess.STDOUT)
            while p.poll() is None:
                self.save()
                if self.stop_requested:
                    p.terminate()
                    p.wait(timeout=120)
                    return False
                time.sleep(min(10, self.resources["poll_seconds"]))
            if p.returncode:
                self.failure = {"stage": stage, "exit_code": p.returncode,
                                "log": str(self.control / "postprocessing.log")}
                self.save("needs_attention")
                return False
        if combined_owner:
            self.stage = "analysis_complete_waiting_combined_full_P2_publication"
            self.save("analysis_complete_publication_deferred")
            write_json(self.control / "numerical_completion.json", {
                "status": "complete", "run_id": RUN_ID, "neural_jobs": 162,
                "PCA_references": 1, "publication_owner": owner,
                "finished_at_utc": now()})
        else:
            self.stage = "complete"
            self.save("complete")
        return True

    def main(self):
        print(now(), "SUPERVISOR", os.getpid(), RUN_ID, flush=True)
        while not self.stop_requested:
            self.resources = {**self.defaults, **read(self.resources_path)}
            self.maybe_restore_gpu_dispatch()
            self.monitor_gpu_memory()
            self.poll()
            if self.wait_until_ready():
                self.dispatch()
            counts = self.save("needs_attention" if self.failure else "running")
            if counts["complete"] == len(self.jobs):
                return 0 if self.finalise() else 1
            if counts["failed"] and not self.active and not counts["planned"] and not counts["trained"]:
                self.stage = "incomplete_failed_jobs"
                self.save("needs_attention")
                return 1
            time.sleep(self.resources["poll_seconds"])
        # A systemd restart preserves checkpoints and any adopted children.
        self.stage = "supervisor_stopping_checkpoint_children"
        self.save("interrupted_resumable")
        for active in self.active.values():
            try:
                os.kill(active["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=RUN_ID, choices=[RUN_ID])
    args = parser.parse_args()
    try:
        return Supervisor(args).main()
    except BlockingIOError:
        print("An existing supervisor holds this run's lock.", file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
