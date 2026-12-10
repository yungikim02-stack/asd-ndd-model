"""Detached t2 RNA preparation -> training host GPU0 native v3 training -> evaluation."""
from __future__ import annotations

from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   default=str, allow_nan=False) + "\n")
    temporary.replace(path)


class Progress:
    def __init__(self, config_path):
        self.config_path = Path(config_path).resolve()
        self.config_sha = sha(self.config_path)
        self.state = {"experiment": "duan100line_v3_20261203", "pid": os.getpid(),
                      "started_KST": now(), "complete": False,
                      "config": str(self.config_path), "config_sha256": self.config_sha}

    def __call__(self, detail=None, **extra):
        if sha(self.config_path) != self.config_sha:
            raise RuntimeError("Configuration changed during execution")
        detail = dict(detail or {}, **extra)
        # A child stage's completion never completes the whole workflow.
        child_complete = detail.pop("complete", None)
        if child_complete is not None:
            detail["child_complete"] = child_complete
        self.state.update(detail, updated_KST=now())
        save(ROOT / "status.json", self.state)
        print(json.dumps(self.state, ensure_ascii=False, default=str), flush=True)

    def finish(self, **detail):
        self.state.update(detail, stage="complete", complete=True, updated_KST=now())
        save(ROOT / "status.json", self.state)
        print(json.dumps(self.state, ensure_ascii=False, default=str), flush=True)


def command(args, log, progress, stage):
    """Keep child output on disk; parent has no dependence on the client PTY."""
    progress(stage=stage, command=args, child_pid=None)
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    started = last_update = time.monotonic()
    with log.open("a") as handle:
        child = subprocess.Popen(args, stdin=subprocess.DEVNULL,
                                 stdout=handle, stderr=subprocess.STDOUT)
        progress(stage=stage, child_pid=child.pid, child_log=str(log))
        while child.poll() is None:
            time.sleep(2)
            current = time.monotonic()
            elapsed = current - started
            if current - last_update >= 15:
                progress(stage=stage, child_pid=child.pid,
                         child_log=str(log), elapsed_child_seconds=round(elapsed, 1))
                last_update = current
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, args)
    progress(stage=stage + "_complete", child_pid=None)


def remote_prepare(config, progress):
    from .preparation import stage_prior_assets
    symbols = json.loads((ROOT / "assets/source_feature_symbols.json").read_text())
    progress(stage="stage_existing_v3_prior")
    stage_prior_assets(ROOT / "assets", symbols)
    remote = config["remote_root"]
    host = config["source_host"]
    directories = [remote + suffix for suffix in ["/scripts", "/src/duan_v3", "/assets", "/prepared"]]
    subprocess.run(["ssh", "-o", "BatchMode=yes", host,
                    shlex.join(["mkdir", "-p", *directories])], check=True)
    transfers = [
        (ROOT / "src/duan_v3/preparation.py", remote + "/src/duan_v3/preparation.py"),
        (ROOT / "scripts/01_prepare_remote.py", remote + "/scripts/01_prepare_remote.py"),
        (ROOT / "assets/source_aligned_prior.npz", remote + "/assets/source_aligned_prior.npz"),
        (ROOT / "config.json", remote + "/config.json"),
    ]
    for source, destination in transfers:
        subprocess.run(["scp", "-q", str(source), host + ":" + destination], check=True)
    remote_command = [config["remote_python"], "-u", remote + "/scripts/01_prepare_remote.py",
                      "--input", config["source_h5ad"],
                      "--prior", remote + "/assets/source_aligned_prior.npz",
                      "--output-dir", remote + "/prepared",
                      "--split-seed", str(config["split_seed"])]
    command(["ssh", "-T", "-o", "BatchMode=yes", host, shlex.join(remote_command)],
            ROOT / "logs/preparation_t2.log", progress, "prepare_RNA_on_t2")
    progress(stage="copy_prepared_readouts_to_d6")
    subprocess.run(["scp", "-q", "-r", host + ":" + remote + "/prepared/.",
                    str(ROOT / "prepared") + "/"], check=True)
    path = ROOT / "prepared/preparation_manifest.json"
    prepared = json.loads(path.read_text())
    save(ROOT / "prepared/remote_preparation_manifest.json", prepared)
    prepared["remote_output_dir"] = remote + "/prepared"
    prepared["readouts_path"] = str(ROOT / "prepared/readouts.npy")
    prepared["metadata_path"] = str(ROOT / "prepared/metadata.tsv.gz")
    prepared["local_mirror_time_KST"] = now()
    if not prepared.get("complete"):
        raise RuntimeError("Remote preparation did not commit a complete manifest")
    for key in ("readouts_path", "metadata_path"):
        if not Path(prepared[key]).is_file():
            raise RuntimeError("Missing copied preparation: " + key)
    save(path, prepared)
    return prepared


def wait_for_gpu(config, progress):
    allowed = set(map(int, config.get("allowed_existing_gpu_processes", [])))
    while True:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
        other = []
        for line in result.stdout.splitlines():
            columns = [value.strip() for value in line.split(",")]
            if columns and columns[0] == config["physical_gpu_uuid"]:
                if int(columns[1]) not in allowed and int(columns[1]) != os.getpid():
                    other.append({"pid": int(columns[1]), "used_memory_MiB": columns[2]})
        if not other:
            return
        progress(stage="waiting_for_GPU0", other_processes=other)
        time.sleep(30)


def run(config_path):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    (ROOT / "logs").mkdir(exist_ok=True)
    with (ROOT / "workflow.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = Progress(config_path)
        try:
            progress(stage="starting")
            prepared = remote_prepare(config, progress)
            wait_for_gpu(config, progress)
            import torch
            torch.set_num_threads(int(config.get("torch_threads", 4)))
            torch.cuda.set_per_process_memory_fraction(float(config["gpu_memory_fraction"]), 0)
            from .training import train_one
            assets = {"gene_ids_path": str(ROOT / "assets/original_gene_ids.npy"),
                      "gene_embeddings_path": str(ROOT / "assets/original_gene_embeddings.npy"),
                      "disease_embeddings_path": str(ROOT / "assets/scz_disease_embeddings.npy"),
                      "disease_label": "SCZ"}
            outputs = []
            for index, seed in enumerate(config["seeds"]):
                progress(stage="training_v3", seed=seed, completed_seeds=index,
                         total_seeds=len(config["seeds"]))
                result = train_one(config, prepared, assets, ROOT / f"results/seed_{seed}",
                                   int(seed), device="cuda:0", progress=progress)
                outputs.append({"seed": seed, "complete": result["complete"],
                                "path": str(ROOT / f"results/seed_{seed}/run_manifest.json")})
                torch.cuda.empty_cache()
            progress(stage="evaluation_and_report", completed_seeds=len(outputs))
            from .evaluation import render
            report = render(config, prepared, ROOT / "results", ROOT / "reports", progress=progress)
            save(ROOT / "results/training_runs.json", {"complete": True, "runs": outputs})
            progress.finish(completed_seeds=len(outputs), report=report)
            return report
        except Exception as error:
            failure = {"stage": "failed", "complete": False, "error": repr(error),
                       "traceback": traceback.format_exc(), "failed_KST": now()}
            save(ROOT / "failure.json", failure)
            progress(failure)
            raise
