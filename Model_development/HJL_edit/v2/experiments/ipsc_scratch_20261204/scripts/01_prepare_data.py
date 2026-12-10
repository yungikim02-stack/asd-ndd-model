#!/usr/bin/env python3
"""Prepare iPSC-only train-selected RNA on the input host, then mirror a verified cache."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SOURCE = "/inputs/ipsc/LiangDuan_100line_RNA_integrated_labeled.h5ad"
REFERENCE = Path("/workspace/asd-ndd-model/Model_development/v3/experiments/duan100line_20261203/prepared")
HOST = os.environ.get("ASD_NDD_IPSC_INPUT_HOST", "input-server")
REMOTE_PYTHON = os.environ.get("ASD_NDD_IPSC_PYTHON", "python3")
REMOTE_ROOT = os.environ.get("ASD_NDD_IPSC_REMOTE_WORKDIR", "/workspace/ipsc-scratch")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(ROOT / "src"))
from ipsc_data import REFERENCE_NAMES, binding, now, prepare_metadata, read, sha, write


def running(pid):
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().split(") ", 1)[1].split()[0] != "Z"
    except (OSError, ValueError, IndexError):
        return False


def remote_python(code):
    result = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST,
        shlex.join([REMOTE_PYTHON, "-c", code])], check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def scp_to(source, destination):
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(source), f"{HOST}:{destination}"], check=True)


def scp_from(source, destination, expected=None):
    destination = Path(destination)
    if expected and destination.exists() and sha(destination) == expected:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{HOST}:{source}", str(temporary)], check=True)
    if expected and sha(temporary) != expected:
        raise ValueError(f"Transferred artifact hash mismatch: {destination.name}")
    temporary.replace(destination)


def execute():
    DATA.mkdir(parents=True, exist_ok=True)
    with (DATA / "orchestration.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (DATA / "preparation_manifest.json").exists():
            completed = read(DATA / "preparation_manifest.json")
            if completed.get("complete"):
                for name, item in completed["files"].items():
                    if sha(DATA / name) != item["sha256"]:
                        raise ValueError(f"Completed cache changed: {name}")
                return completed

        def progress(stage, **facts):
            state = {"pid": os.getpid(), "stage": stage, "complete": False, "updated_KST": now(), **facts}
            write(DATA / "preparation_status.json", state)
            print(json.dumps(state, ensure_ascii=False, allow_nan=False), flush=True)

        try:
            progress("verifying_iPSC_metadata")
            references = DATA / "references"
            references.mkdir(exist_ok=True)
            for name in REFERENCE_NAMES:
                target = references / name
                if not target.exists() or sha(target) != sha(REFERENCE / name):
                    shutil.copy2(REFERENCE / name, target)
            if not (DATA / "metadata_manifest.json").exists():
                prepare_metadata(references, DATA)
            remote = remote_python("\n".join([
                "from pathlib import Path", "import json,shutil",
                f"root=Path({REMOTE_ROOT!r})", "root.mkdir(parents=True,exist_ok=True,mode=0o700)",
                "(root/'references').mkdir(exist_ok=True)", "(root/'data').mkdir(exist_ok=True)",
                "print(json.dumps({'free_bytes':shutil.disk_usage(root).free}))"]))
            if remote["free_bytes"] < 30 * 1024 ** 3:
                raise RuntimeError("Remote staging filesystem needs 30 GiB of free space")
            progress("staging_remote_inputs", remote_free_bytes=remote["free_bytes"])
            scp_to(ROOT / "src/ipsc_data.py", REMOTE_ROOT + "/ipsc_data.py")
            for name in REFERENCE_NAMES:
                scp_to(references / name, REMOTE_ROOT + "/references/" + name)
            command = [REMOTE_PYTHON, "-u", REMOTE_ROOT + "/ipsc_data.py", "--remote-worker", "--source", SOURCE,
                "--references", REMOTE_ROOT + "/references", "--output", REMOTE_ROOT + "/data", "--n-genes", "3000"]
            launched = remote_python("\n".join([
                "from pathlib import Path", "import json,os,subprocess",
                f"root=Path({REMOTE_ROOT!r})", "status=root/'data/preparation_status.json'", "active=False; pid=None",
                "if status.exists():",
                " state=json.loads(status.read_text()); pid=state.get('pid'); proc=Path('/proc')/str(pid)",
                " active=proc.exists() and (root/'ipsc_data.py').as_posix().encode() in (proc/'cmdline').read_bytes()",
                "if not active and not (root/'data/remote_manifest.json').exists():",
                " env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONUNBUFFERED':'1'}",
                " with (root/'worker.log').open('ab') as log:",
                f"  child=subprocess.Popen({command!r},cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)",
                " pid=child.pid",
                "print(json.dumps({'pid':pid,'already_active':active}))"]))
            write(DATA / "remote_launch.json", {"host": HOST, "remote_root": REMOTE_ROOT, "at_KST": now(),
                "code_sha256": sha(ROOT / "src/ipsc_data.py"), **launched})
            genes_ready = False
            remote_dir = REMOTE_ROOT + "/data"
            while True:
                state = remote_python("\n".join([
                    "from pathlib import Path", "import json",
                    f"root=Path({REMOTE_ROOT!r})", "path=root/'data/preparation_status.json'",
                    "state=json.loads(path.read_text()) if path.exists() else {'stage':'starting'}",
                    "done=(root/'data/remote_manifest.json').exists()",
                    f"pid=state.get('pid') or {launched['pid']!r}; proc=Path('/proc')/str(pid)",
                    "active=proc.exists() and (root/'ipsc_data.py').as_posix().encode() in (proc/'cmdline').read_bytes()",
                    "state.update(remote_complete=done,remote_active=active,genes_ready=(root/'data/selected_genes.tsv').exists())",
                    "if not active and not done: state['log_tail']=(root/'worker.log').read_text()[-6000:]",
                    "print(json.dumps(state))"]))
                progress("remote_" + state["stage"], remote_status=state, genes_ready=genes_ready)
                if state.get("genes_ready") and not genes_ready:
                    scp_from(remote_dir + "/selected_genes.tsv", DATA / "selected_genes.tsv")
                    scp_from(remote_dir + "/genes.json", DATA / "genes.json")
                    genes_ready = True
                    progress("selected_genes_ready", remote_status=state, genes_ready=True,
                             selected_genes_path=str(DATA / "selected_genes.tsv"))
                if state.get("remote_complete"):
                    break
                if not state.get("remote_active"):
                    raise RuntimeError("Remote raw RNA preparation stopped: " + state.get("log_tail", ""))
                time.sleep(15)
            scp_from(remote_dir + "/remote_manifest.json", DATA / "remote_preparation_manifest.json")
            remote_manifest = read(DATA / "remote_preparation_manifest.json")
            for name, item in remote_manifest["files"].items():
                local_name = "remote_preparation_protocol.json" if name == "preparation_protocol.json" else name
                progress("transferring_cache", artifact=local_name, bytes=item["bytes"], genes_ready=True)
                scp_from(remote_dir + "/" + name, DATA / local_name, item["sha256"])
            names = ["expression.npz", "metadata.npz", "metadata.tsv.gz", "names.json", "donor_splits.tsv",
                     "selected_genes.tsv", "genes.json", "train_gene_statistics.npz", "counts_validation.json",
                     "metadata_manifest.json", "remote_preparation_manifest.json", "remote_preparation_protocol.json"]
            files = {name: {"sha256": sha(DATA / name), "bytes": (DATA / name).stat().st_size} for name in names}
            metadata = read(DATA / "metadata_manifest.json")
            identity = {"schema_version": 1, "remote_identity_sha256": remote_manifest["identity_sha256"],
                "source": remote_manifest["source"], "shape": remote_manifest["shape"],
                "files": files, "code_sha256": {"worker": sha(ROOT / "src/ipsc_data.py"), "orchestrator": sha(Path(__file__))},
                "selection": remote_manifest["selection"], "age": metadata["age"], "dataset": metadata["dataset"],
                "donors_per_split": metadata["donors_per_split"], "cell_order_sha256": metadata["original_cell_order_sha256"],
                "normalization": "raw counts log1p CP10k, denominator uses all36601 source genes",
                "no_brain_RNA_or_learned_model_used": True}
            completed = {"complete": True, "completed_KST": now(), "identity_sha256": binding(identity), **identity,
                "genes": 3000, "cells": 651012, "nnz": remote_manifest["nnz"],
                "all_source_cells_preserved": True, "classification_supervised_types": ["GABA", "NEFM+ glut", "NEFM- glut"],
                "train_only_feature_selection": True, "source_files_read_only": True}
            write(DATA / "preparation_manifest.json", completed)
            write(DATA / "manifest.json", completed)
            progress("complete", complete=True, genes_ready=True, manifest=str(DATA / "preparation_manifest.json"))
            return completed
        except BaseException as error:
            progress("failed", error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if args.status:
        state = read(DATA / "preparation_status.json") if (DATA / "preparation_status.json").exists() else {"stage": "not_started"}
        state["process_running"] = running(state.get("pid", 0))
        print(json.dumps(state, ensure_ascii=False, indent=2)); return
    if args.detach:
        launch_path = DATA / "preparation_launch.json"
        if launch_path.exists() and running(read(launch_path)["pid"]):
            print(json.dumps({"already_running": True, **read(launch_path)})); return
        log_path = ROOT / "logs/data_preparation.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as log:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve())], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        launched = {"pid": child.pid, "at_KST": now(), "script": str(Path(__file__).resolve()), "log": str(log_path)}
        write(launch_path, launched); print(json.dumps(launched, ensure_ascii=False)); return
    execute()


if __name__ == "__main__":
    main()
