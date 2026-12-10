#!/usr/bin/env python
"""Run two singlet datasets and five protocol models with bounded CPU workers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "Common/configs/pilot_protocol_singlets_v01.yaml")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Choose a new/empty batch output directory.")
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    config = args.config.resolve()
    (output / "config.yaml").write_text(config.read_text())
    order = [("velmeshev", "pca"), ("velmeshev", "biolord"), ("dup15q", "pca"), ("dup15q", "biolord"),
             ("velmeshev", "genept"), ("dup15q", "genept"), ("velmeshev", "scelmo"), ("dup15q", "scelmo"),
             ("velmeshev", "langcell"), ("dup15q", "langcell")]
    jobs = []
    for dataset, model in order:
        command = [str(ROOT / ".envs/analysis/bin/python"), str(ROOT / "LLM_pilot/scripts/02_embedding/run_analysis.py"),
                   "--protocol", str(config), "--dataset", dataset, "--model", model,
                   "--output", str(output / dataset / model)]
        if model in {"genept", "scelmo"}:
            command.extend(["--preprocessing-condition", "PP1"])
        if model == "langcell":
            prefix = "velmeshev" if dataset == "velmeshev" else "perez"
            command.extend(["--reuse-embedding", str(ROOT / f"LLM_pilot/results/analyses/{prefix}_singlets_langcell/embeddings/langcell.h5ad")])
        jobs.append({"dataset": dataset, "model": model, "command": command, "status": "queued"})
    manifest = {"status": "running", "created_epoch": time.time(), "workers": args.workers,
                "scope": "PP1_common_projection_and_three_reference_models; primary_metrics_only", "jobs": jobs}
    save(output / "batch_manifest.json", manifest)
    environment = os.environ.copy()
    environment.update(PYTHONPATH=str(ROOT / "Common/src"), OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                       MKL_NUM_THREADS="4", NUMBA_NUM_THREADS="4", MPLBACKEND="Agg", JAX_PLATFORMS="cpu",
                       XLA_PYTHON_CLIENT_PREALLOCATE="false")
    pending = list(jobs)
    running = []
    while pending or running:
        while pending and len(running) < args.workers:
            job = pending.pop(0)
            logfile = output / 'logs' / f"{job['dataset']}_{job['model']}.log"
            log = logfile.open("w")
            process = subprocess.Popen(job["command"], cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
            job.update(status="running", pid=process.pid, started_epoch=time.time(), log=str(logfile))
            running.append((job, process, log))
            print("START", job["dataset"], job["model"], process.pid, flush=True)
        for item in list(running):
            job, process, log = item
            code = process.poll()
            if code is None:
                continue
            log.close()
            job.update(status="completed" if code == 0 else "failed", exit_code=code, ended_epoch=time.time())
            running.remove(item)
            print("END", job["dataset"], job["model"], job["status"], flush=True)
        save(output / "batch_manifest.json", manifest)
        if pending or running:
            time.sleep(2)
    manifest.update(status="completed" if all(j["status"] == "completed" for j in jobs) else "failed",
                    completed_epoch=time.time())
    save(output / "batch_manifest.json", manifest)
    if manifest["status"] == "failed":
        raise RuntimeError([(j['dataset'], j['model']) for j in jobs if j['status'] == 'failed'])


if __name__ == "__main__":
    main()
