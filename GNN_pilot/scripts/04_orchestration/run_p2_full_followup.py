#!/usr/bin/env python3
"""Disconnect-safe P2 full-Velmeshev and two-dataset followup supervisor.

The existing Perez supervisor continues its own training. This service owns
only new Velmeshev fits and the four prespecified followup analyses. It adopts
only this UID's exact registered commands/output paths after restart.
"""
from __future__ import annotations
import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.gnn_benchmark.data import write_json

MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50")
SEEDS = (20261111, 20261112, 20261113)
CONTROL = ROOT / "Common/reports/p2_full_followup_20261112"
PROTOCOL = ROOT / "GNN_pilot/P2/configs/p2_full_followup_20261112.json"
EXTRA = ROOT / "GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112"


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {} if default is None else default


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def process_alive(pid, created):
    try:
        process = psutil.Process(pid)
        return process.status() != psutil.STATUS_ZOMBIE and abs(process.create_time()-created) < .01
    except psutil.NoSuchProcess:
        return False


class Supervisor:
    def __init__(self):
        CONTROL.mkdir(parents=True, exist_ok=True)
        self.lock = (CONTROL / "supervisor.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.protocol = read(PROTOCOL)
        if (self.protocol.get("status") != "frozen" or
                hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() != "b8be3a1d37d6d6c0301dbe517a391c4d9715c6f243fc6e06986448b4f7629e4a"):
            raise ValueError("A frozen followup protocol is required.")
        self.gate_cache = {}
        self.settings = self.protocol["datasets"]
        self.defaults = {"threads": 2, "training_threads": 4, "max_active_jobs": 3, "training_workers": 1,
            "base_evaluation_workers": 1, "pseudobulk_workers": 1, "followup_workers": 1,
            "formal_workers": 1, "memory_min_available_gib": 10,
            "min_output_disk_mib": 350, "max_attempts": 3, "poll_seconds": 10,
            "use_healthy_gpu1": True, "gpu_fraction": .35, "gpu_min_free_mib": 10000,
            "context_batch_size": 32, "cache_archive_interval_seconds": 300,
            "cuda_probe_interval_seconds": 300}
        self.resources_path = CONTROL / "resources.json"
        if not self.resources_path.exists():
            write_json(self.resources_path, self.defaults)
        self.jobs = []
        self.source_jobs = {}
        for dataset, setting in self.settings.items():
            prepared = ROOT / setting["prepared"]
            nfolds = 3 if dataset == "velmeshev" else 9
            split_ids = ([f"seed_20261105_fold_{i}" for i in range(nfolds)] if dataset == "velmeshev"
                         else [f"pair_{i}" for i in range(nfolds)])
            sources = []
            for model in MODELS:
                combinations = [(20261111, "all_splits")] if model == "pca50" else [
                    (seed, split_id) for seed in SEEDS for split_id in split_ids]
                for seed, split_id in combinations:
                    out = ROOT / setting["run_root"] / dataset / model / split_id / f"seed_{seed}"
                    source = {"dataset": dataset, "model": model, "seed": seed, "split_id": split_id,
                              "out": str(out), "prepared": str(prepared)}
                    sources.append(source)
                    if dataset == "velmeshev":
                        self.add("base", source, out, f"base/{dataset}/{model}/{split_id}/{seed}")
                    for kind, folder in (("perturbation", "02_perturbation"), ("decomposition", "03_decomposition")):
                        destination = EXTRA / dataset / folder / model / split_id / f"seed_{seed}"
                        self.add(kind, source, destination, f"{kind}/{dataset}/{model}/{split_id}/{seed}")
            self.source_jobs[dataset] = sources
            for kind, folder in (("pseudobulk", "01_pseudobulk"), ("formal", "04_formal_tests")):
                self.add(kind, {"dataset": dataset, "prepared": str(prepared)}, EXTRA / dataset / folder,
                         f"{kind}/{dataset}")
        self.add("report", {}, EXTRA / "report", "report/combined_full_P2")
        old = {j["id"]: j for j in read(CONTROL / "status.json").get("jobs", [])}
        for job in self.jobs:
            previous = old.get(job["id"], {})
            for key in ("train_attempts", "eval_attempts", "attempts", "last_error", "started", "finished", "infrastructure_failures", "retry_budget_offset", "current_log", "command"):
                if key in previous:
                    job[key] = previous[key]
            if self.complete(job):
                job["state"] = "complete"
            elif previous.get("state") == "failed":
                job["state"] = "failed"
        self.active = {}
        self.stop = False
        self.archive_at = 0
        self.gpu_disabled_until = 0
        self.adopt()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "stop", True))

    def add(self, kind, source, out, ident):
        self.jobs.append({"id": ident, "kind": kind, **source, "out": str(out),
                          "source_out": source.get("out"), "state": "planned", "attempts": 0,
                          "train_attempts": 0, "eval_attempts": 0})

    def base_complete(self, source):
        done = read(Path(source["out"]) / "completion.json")
        cells = self.settings[source["dataset"]]["source_shape"][0]
        return (done.get("status") == "complete" and done.get("evaluation", {}).get("cells") == cells
                and done.get("perturbation", {}).get("full_wrapper_complete") is True
                and done.get("extras_complete") is True)

    def trained(self, job):
        out = Path(job["out"])
        value = read(out / "manifest.json")
        return (value.get("status") == "completed" and value.get("completed_updates") == 3000
                and value.get("cells") == 99634 and value.get("cpu_canonical_embedding") is True
                and (out / "embedding.npy").exists())

    def complete(self, job):
        if job["kind"] == "base":
            return self.base_complete(job)
        record = read(Path(job["out"]) / "completion.json")
        return record.get("status") in {"complete", "completed", "passed"}

    def gate(self, name):
        if name in self.gate_cache:
            return self.gate_cache[name]
        value = read(CONTROL / f"preflight_{name}.json")
        okay = value.get("status") == "passed"
        if okay:
            try:
                for relative, digest in value["guarded_files_sha256"].items():
                    if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != digest:
                        raise ValueError("Changed qualified source/evidence: "+relative)
            except (KeyError, OSError, ValueError) as error:
                write_json(CONTROL / f"gate_error_{name}.json", {"status": "failed", "error": str(error), "at_utc": now()})
                okay = False
        self.gate_cache[name] = okay
        return okay

    def ready(self, job):
        kind = job["kind"]
        if kind == "report":
            return all(j is job or j["state"] == "complete" for j in self.jobs)
        dataset, setting = job["dataset"], self.settings[job["dataset"]]
        if kind == "base":
            return self.gate("velmeshev") and read(Path(job["prepared"]) / "preparation_complete.json").get("status") == "complete"
        if kind == "pseudobulk":
            return self.gate("stats") and read(ROOT / setting["pseudobulk_directory"] / "manifest.json").get("status") == "complete"
        if kind in {"perturbation", "decomposition"}:
            if not self.gate(kind) or not self.base_complete({**job, "out": job["source_out"]}):
                return False
            return (kind == "decomposition" or
                    read(ROOT / setting["pseudobulk_directory"] / "manifest.json").get("status") == "complete")
        if kind == "formal":
            return (self.gate("stats") and all(self.base_complete(source) for source in self.source_jobs[dataset])
                    and self.complete(next(j for j in self.jobs if j["kind"] == "pseudobulk" and j["dataset"] == dataset)))
        return False

    def phase(self, job):
        if job["kind"] != "base":
            return job["kind"]
        return "base_evaluation" if job["model"] == "pca50" or self.trained(job) else "training"

    def env(self, gpu=False, training=False):
        result = os.environ.copy()
        threads = self.resources["training_threads"] if training else self.resources["threads"]
        result.update({k: str(threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "NUMBA_NUM_THREADS")})
        result.update({"TF_NUM_INTEROP_THREADS": "1", "TF_CPP_MIN_LOG_LEVEL": "2", "CUDA_VISIBLE_DEVICES": "1" if gpu else "",
                       "DGLBACKEND": "pytorch", "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1", "PYTHONFAULTHANDLER": "1",
                       "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in ("Common/src", "GNN_pilot/P2/src"))})
        return result

    def command(self, job, phase, gpu=False):
        threads, out = str(self.resources["threads"]), job["out"]
        gnn = str(ROOT / ".envs/gnn/bin/python"); analysis = str(ROOT / ".envs/analysis/bin/python")
        stats = str(ROOT / ".envs/stats/bin/python")
        script_paths = {
                    "112_evaluate_velmeshev_full.py": "GNN_pilot/scripts/02_evaluation/evaluate_full.py",
                    "115_p2_full_perturbations.py": "GNN_pilot/scripts/02_evaluation/followup.py",
                    "117_p2_full_decomposition.py": "GNN_pilot/scripts/02_evaluation/followup.py",
                    "114_p2_full_pseudobulk.py": "GNN_pilot/scripts/02_evaluation/followup.py",
                    "116_p2_full_formal_tests.py": "GNN_pilot/scripts/02_evaluation/followup.py",
                    "120_render_p2_full_followup.py": "GNN_pilot/scripts/03_reporting/render_p2_full_followup.py"
        }
        script = lambda name: str(ROOT / script_paths[name])
        if phase == "training":
            threads = str(self.resources["training_threads"])
            return [gnn, str(ROOT / "GNN_pilot/P2/scripts/train_velmeshev_full.py"),
                    "--prepared", job["prepared"], "--model", job["model"], "--split-id", job["split_id"],
                    "--seed", str(job["seed"]), "--updates", "3000", "--out", out,
                    "--device", "cuda:0" if gpu else "cpu", "--threads", threads,
                    "--config", str(ROOT / "GNN_pilot/P2/configs/p2_velmeshev_full_all_regions_v1.yaml"),
                    "--context-batch-size", str(self.resources["context_batch_size"]),
                    "--gpu-memory-fraction", str(self.resources["gpu_fraction"])]
        if phase == "base_evaluation":
            command = [analysis if job["model"] == "pca50" else gnn, script("112_evaluate_velmeshev_full.py"), "--dataset", "velmeshev",
                       "--run-dir", out, "--prepared", job["prepared"], "--threads", threads,
                       "--query-cap", "2", "--controls", "20"]
            return command + (["--pca-reference"] if job["model"] == "pca50" else [])
        if phase in {"perturbation", "decomposition"}:
            return [gnn, script("115_p2_full_perturbations.py" if phase == "perturbation" else "117_p2_full_decomposition.py"), "perturbation" if phase == "perturbation" else "decomposition",
                    "--run-dir", job["source_out"], "--prepared", job["prepared"], "--output", out,
                    "--protocol", str(PROTOCOL), "--threads", threads]
        setting = self.settings.get(job.get("dataset"), {})
        if phase == "pseudobulk":
            return [stats, script("114_p2_full_pseudobulk.py"), "pseudobulk", "fit", "--dataset", job["dataset"],
                    "--pb-root", str(ROOT / setting["pseudobulk_directory"]), "--output", out,
                    "--protocol", str(PROTOCOL), "--threads", threads]
        if phase == "formal":
            return [stats, script("116_p2_full_formal_tests.py"), "formal-tests", "--dataset", job["dataset"],
                    "--prepared", job["prepared"], "--run-root", str(ROOT / setting["run_root"]),
                    "--pseudobulk-results", str(EXTRA / job["dataset"] / "01_pseudobulk"),
                    "--output", out, "--protocol", str(PROTOCOL), "--threads", threads]
        if phase == "report":
            return [analysis, script("120_render_p2_full_followup.py"), "--protocol", str(PROTOCOL),
                    "--output", out, "--threads", threads]
        raise ValueError(phase)

    def gpu_ready(self):
        if not self.resources["use_healthy_gpu1"] or time.time() < self.gpu_disabled_until:
            return False
        paths = [ROOT / "Common/reports/p2_perez_full_20261112/cuda_health_probe.json",
                 CONTROL / "cuda_health_probe.json"]
        proof = max((read(path) for path in paths), key=lambda x: x.get("checked_at_unix", 0))
        if time.time()-proof.get("checked_at_unix", 0) > 600 or "1" not in proof.get("healthy_for_fresh_CUDA", []):
            return False
        if any(a.get("gpu") for a in self.active.values()):
            return False
        try:
            free = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True, timeout=5)
            return int(free.strip()) >= self.resources["gpu_min_free_mib"]
        except (ValueError, OSError, subprocess.SubprocessError):
            return False

    def probe_gpu_when_shared_controller_stops(self):
        """Keep fresh-allocation checks alive after the Perez service finishes."""
        if not self.resources["use_healthy_gpu1"]:
            return
        shared = read(ROOT / "Common/reports/p2_perez_full_20261112/cuda_health_probe.json")
        own = read(CONTROL / "cuda_health_probe.json")
        interval = self.resources["cuda_probe_interval_seconds"]
        if time.time()-max(shared.get("checked_at_unix", 0), own.get("checked_at_unix", 0)) < interval:
            return
        code = ("import torch; torch.cuda.init(); v=torch.ones(1,device='cuda:0'); "
                "torch.cuda.synchronize(); assert v.item()==1; print('fresh_CUDA_allocation_passed')")
        try:
            result = subprocess.run([str(ROOT / ".envs/gnn/bin/python"), "-c", code],
                cwd=ROOT, env=self.env(gpu=True), stdin=subprocess.DEVNULL,
                capture_output=True, text=True, timeout=20)
            okay = result.returncode == 0 and "fresh_CUDA_allocation_passed" in result.stdout
            record = {"gpu": "1", "passed": okay, "exit_code": result.returncode,
                      "output_tail": (result.stdout+result.stderr)[-4000:]}
        except (subprocess.SubprocessError, OSError) as error:
            okay = False; record = {"gpu": "1", "passed": False, "error": repr(error)}
        write_json(CONTROL / "cuda_health_probe.json", {"checked_at_unix": time.time(),
            "devices": [record], "healthy_for_fresh_CUDA": ["1"] if okay else [],
            "device_reset_attempted": False})
    def start(self, job, phase):
        gpu = phase == "training" and self.gpu_ready()
        command = self.command(job, phase, gpu)
        out = Path(job["out"]); out.mkdir(parents=True, exist_ok=True)
        # Logs never enter scientific artifact inventories.
        logs = CONTROL / "logs" / job["id"]; logs.mkdir(parents=True, exist_ok=True)
        field = "train_attempts" if phase == "training" else "eval_attempts" if phase == "base_evaluation" else "attempts"
        job[field] += 1
        log_path = logs / f"{phase}_attempt_{job[field]}.log"
        with log_path.open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=self.env(gpu, phase == "training"), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self.active[job["id"]] = {"job": job, "phase": phase, "pid": process.pid,
                                   "created": psutil.Process(process.pid).create_time(), "process": process, "gpu": gpu}
        job.update(state="training" if phase == "training" else "evaluating" if phase == "base_evaluation" else "running",
                   pid=process.pid, current_log=str(log_path), command=command, started=job.get("started") or now())
        print(now(), "START", phase, job["id"], process.pid, "GPU1" if gpu else "CPU", flush=True)

    def adopt(self):
        outputs = {str(Path(j["out"]).resolve()): j for j in self.jobs}
        scripts = {"train_velmeshev_full.py": ("training", "--out"), "112_evaluate_velmeshev_full.py": ("base_evaluation", "--run-dir"),
                   "114_p2_full_pseudobulk.py": ("pseudobulk", "--output"), "115_p2_full_perturbations.py": ("perturbation", "--output"),
                   "116_p2_full_formal_tests.py": ("formal", "--output"), "117_p2_full_decomposition.py": ("decomposition", "--output"),
                   "120_render_p2_full_followup.py": ("report", "--output")}
        for process in psutil.process_iter(["pid", "uids", "cmdline"]):
            try:
                if process.info["uids"].real != os.getuid():
                    continue
                command = process.info["cmdline"] or []
                match = next((value for name, value in scripts.items() if any(Path(v).name == name for v in command)), None)
                if match is None or match[1] not in command:
                    continue
                phase, flag = match
                target = str(Path(command[command.index(flag)+1]).resolve())
                job = outputs.get(target)
                if job is None or (phase == "pseudobulk" and "fit" not in command):
                    continue
                if job["id"] in self.active:
                    raise RuntimeError("Duplicate live task: " + job["id"])
                self.active[job["id"]] = {"job": job, "phase": phase, "pid": process.pid,
                    "created": process.create_time(), "gpu": phase == "training" and "cuda:0" in command}
                field = "train_attempts" if phase == "training" else "eval_attempts" if phase == "base_evaluation" else "attempts"
                log = CONTROL / "logs" / job["id"] / f"{phase}_attempt_{job[field]}.log"
                job.update(state="running", pid=process.pid, adopted=True, command=command,
                           current_log=job.get("current_log") or str(log))
                print(now(), "ADOPT", phase, job["id"], process.pid, flush=True)
            except (psutil.NoSuchProcess, psutil.AccessDenied, IndexError):
                pass

    def poll(self):
        for ident, active in list(self.active.items()):
            if "process" in active:
                rc = active["process"].poll()
                if rc is None:
                    continue
            else:
                if process_alive(active["pid"], active["created"]):
                    continue
                rc = 0
            job, phase = active["job"], active["phase"]
            del self.active[ident]
            okay = self.trained(job) if phase == "training" else self.complete(job)
            if okay:
                job["state"] = "trained" if phase == "training" else "complete"
                job["finished"] = now()
            else:
                log = Path(job.get("current_log", "/nonexistent"))
                text = log.read_text(errors="replace")[-12000:] if log.is_file() else ""
                cuda_failure = phase == "training" and active.get("gpu") and ("CUDA unknown error" in text or "No CUDA GPUs" in text)
                field = "train_attempts" if phase == "training" else "eval_attempts" if phase == "base_evaluation" else "attempts"
                if cuda_failure:
                    self.gpu_disabled_until = time.time()+600
                    job["infrastructure_failures"] = job.get("infrastructure_failures", 0)+1
                    job[field] = max(0, job[field]-1)
                retry = job[field]-job.get("retry_budget_offset", 0) < self.resources["max_attempts"]
                job["state"] = "planned" if retry else "failed"
                job["last_error"] = {"phase": phase, "exit_code": rc, "log": job.get("current_log"), "at_utc": now(), "retry": retry}
            print(now(), "END", phase, ident, rc, job["state"], flush=True)

    def save(self, status="running"):
        by_kind = {}
        for kind in ("base", "pseudobulk", "perturbation", "decomposition", "formal", "report"):
            subset = [j for j in self.jobs if j["kind"] == kind]
            by_kind[kind] = {"total": len(subset), **{state: sum(j["state"] == state for j in subset) for state in
                            ("planned", "training", "trained", "evaluating", "running", "complete", "failed")}}
        value = {"status": status, "updated_at_utc": now(), "pid": os.getpid(), "protocol": str(PROTOCOL),
                 "protocol_sha256": self.protocol["protocol_sha256"], "counts_by_kind": by_kind,
                 "resources": self.resources, "active_pids": [v["pid"] for v in self.active.values()], "jobs": self.jobs,
                 "Perez_training_controller": str(ROOT / "Common/reports/p2_perez_full_20261112/status.json")}
        write_json(CONTROL / "status.json", value)

    def dispatch(self):
        if psutil.virtual_memory().available < self.resources["memory_min_available_gib"]*1024**3:
            return
        limits = {"training": self.resources["training_workers"], "base_evaluation": self.resources["base_evaluation_workers"],
                  "pseudobulk": self.resources["pseudobulk_workers"], "perturbation": self.resources["followup_workers"],
                  "decomposition": self.resources["followup_workers"], "formal": self.resources["formal_workers"], "report": 1}
        priority = {"pseudobulk": 0, "training": 1, "base_evaluation": 2, "decomposition": 3, "perturbation": 4, "formal": 5, "report": 6}
        candidates = [j for j in self.jobs if j["state"] in {"planned", "trained"} and self.ready(j)]
        # Cost-only scheduling: obtain an end-to-end baseline first, then the
        # first fold/seed of every architecture. All planned fits remain queued.
        model_order = {m: i for i, m in enumerate(("mlp", "gcn", "scgnn", "scgae", "cgc", "scnet", "pca50"))}
        def order(job):
            if job["kind"] == "base":
                first = job.get("seed") == SEEDS[0] and job.get("split_id") == "seed_20261105_fold_0"
                return (priority[self.phase(job)], 0 if first else 1, model_order[job["model"]], job["id"])
            return (priority[self.phase(job)], 0, 0, job["id"])
        candidates.sort(key=order)
        for job in candidates:
            if len(self.active) >= self.resources["max_active_jobs"]:
                break
            phase = self.phase(job)
            if sum(a["phase"] == phase for a in self.active.values()) >= limits[phase]:
                continue
            if phase in {"decomposition", "perturbation"} and sum(a["phase"] in {"decomposition", "perturbation"} for a in self.active.values()) >= self.resources["followup_workers"]:
                continue
            folder = Path(job["out"])
            parent = folder
            while not parent.exists():
                parent = parent.parent
            if psutil.disk_usage(parent.resolve()).free < self.resources["min_output_disk_mib"]*1024**2:
                continue
            if psutil.virtual_memory().available < self.resources["memory_min_available_gib"]*1024**3:
                break
            self.start(job, phase)

    def archive_caches(self):
        if time.time()-self.archive_at < self.resources["cache_archive_interval_seconds"]:
            return
        self.archive_at = time.time()
        try:
            spec = importlib.util.spec_from_file_location("_completed_p2_cache_archive", ROOT / "GNN_pilot/scripts/05_maintenance/archive_completed_forward_caches.py")
            module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            result = module.archive_completed(4)
            if result["archived_files"]:
                print(now(), "CACHE_ARCHIVE", json.dumps(result), flush=True)
        except Exception as error:
            write_json(CONTROL / "cache_archive_error.json", {"error": repr(error), "at_utc": now()})

    def main(self):
        print(now(), "FULL_P2_SUPERVISOR", os.getpid(), len(self.jobs), flush=True)
        while not self.stop:
            self.resources = {**self.defaults, **read(self.resources_path)}
            self.gate_cache = {}
            self.poll(); self.archive_caches(); self.probe_gpu_when_shared_controller_stops(); self.dispatch()
            failures = [j for j in self.jobs if j["state"] == "failed"]
            self.save("needs_attention" if failures else "running")
            if all(j["state"] == "complete" for j in self.jobs):
                self.save("complete")
                return 0
            time.sleep(self.resources["poll_seconds"])
        # Keep running children alive; the next service instance adopts them.
        self.save("controller_stopped_live_children_preserved")
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        return Supervisor().main()
    except BlockingIOError:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
