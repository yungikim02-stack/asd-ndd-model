#!/usr/bin/env python3
"""Losslessly archive optional forward caches of finished new P2 runs.

Weights, embeddings, tables and scientific metrics stay byte-identical. A
cache is touched only after full completion and verification of remapped table
hashes. Gzip is round-trip SHA-verified before the redundant SQLite is removed.
"""
from __future__ import annotations
import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
from asd_ndd.gnn_benchmark.data import sha256_file, write_json


def archive_completed(max_files=4):
    control = ROOT / "Common/provenance/p2_full_followup_20261112"
    control.mkdir(parents=True, exist_ok=True)
    path = control / "forward_cache_archives.json"
    with (control / "forward_cache_archives.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(path.read_text()) if path.exists() else {"entries": []}
        new, saved = [], 0
        parent = ROOT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1"
        for run_id in ("run_20261112_perez_all_div", "run_20261112_velmeshev_all_regions"):
            folder = parent / run_id
            for cache in folder.glob("*/**/evaluation/metrics/perturbation_forward_cache.sqlite3"):
                if len(new) >= max_files:
                    break
                job = cache.parents[2]
                complete = job / "completion.json"
                if not complete.exists():
                    continue
                done = json.loads(complete.read_text())
                if done.get("status") != "complete" or not done.get("extras_complete"):
                    continue
                perturbation = json.loads((cache.parent / "perturbation.json").read_text())
                if not perturbation.get("full_wrapper_complete"):
                    continue
                tables = job / "evaluation/tables"
                if any(sha256_file(tables / name) != digest for name, digest in perturbation.get("remapped_table_sha256", {}).items()):
                    raise ValueError(f"Scientific table changed; cache preserved: {job}")
                if sha256_file(job / "embedding.npy") != done["embedding_sha256"]:
                    raise ValueError(f"Embedding changed; cache preserved: {job}")
                raw_sha = sha256_file(cache)
                compressed = cache.with_name(cache.name + "." + raw_sha[:16] + ".gz")
                temporary = compressed.with_name(compressed.name + f".{os.getpid()}.tmp")
                if not compressed.exists():
                    with cache.open("rb") as source, temporary.open("wb") as target:
                        with gzip.GzipFile(filename="", mode="wb", fileobj=target, compresslevel=1, mtime=0) as stream:
                            for block in iter(lambda: source.read(1024**2), b""):
                                stream.write(block)
                        target.flush(); os.fsync(target.fileno())
                    temporary.replace(compressed)
                restored = hashlib.sha256()
                with gzip.open(compressed, "rb") as stream:
                    for block in iter(lambda: stream.read(1024**2), b""):
                        restored.update(block)
                if restored.hexdigest() != raw_sha:
                    raise ValueError(f"Lossless cache archive verification failed: {cache}")
                if sha256_file(cache) != raw_sha:
                    raise ValueError(f"Cache changed during archival; original preserved: {cache}")
                row = {"original": str(cache), "archive": str(compressed), "original_sha256": raw_sha,
                       "archive_sha256": sha256_file(compressed), "original_bytes": cache.stat().st_size,
                       "archive_bytes": compressed.stat().st_size, "roundtrip_SHA_verified": True,
                       "completion": str(complete), "time_unix": time.time(),
                       "scientific_weights_embeddings_metrics_tables_unchanged": True}
                ledger["entries"].append(row)
                write_json(path, ledger)
                cache.unlink()
                new.append(row)
                saved += row["original_bytes"]-row["archive_bytes"]
        return {"archived_files": len(new), "bytes_released": saved, "ledger": str(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-files", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(archive_completed(args.max_files)))


if __name__ == "__main__":
    main()
