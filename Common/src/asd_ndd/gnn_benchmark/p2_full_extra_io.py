"""Read-only contracts for the full-cohort P2 follow-up analyses.

These analyses never change a trained encoder, its graph, or its primary
evaluation. Scientific parameters come from an explicitly frozen protocol.
"""
from __future__ import annotations

import gzip
import fcntl
import hashlib
import inspect
import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PROJECT, sha256_file, write_json

PROTOCOL_ID = "p2_full_followup_v1"
EXPECTED_CELLS = {"perez": 97412, "velmeshev": 99634}
EXPECTED_TYPES = {"perez": 11, "velmeshev": 17}
DEFAULT_PROTOCOL = PROJECT / "GNN_pilot/P2/configs/p2_full_followup_20261112.json"


def read_json(path):
    def invalid(token):
        raise ValueError(f"Nonfinite JSON token {token}: {path}")
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def finite(value):
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, np.ndarray):
        return finite(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def atomic_json(path, value):
    write_json(path, finite(value))


def atomic_table(path, frame):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        if path.name.endswith(".gz"):
            with gzip.open(temporary, "wt") as stream:
                frame.to_csv(stream, sep="\t", index=False)
        else:
            frame.to_csv(temporary, sep="\t", index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def seed_for(seed, *items):
    digest = hashlib.sha256(json.dumps([int(seed), *items], sort_keys=True).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def load_protocol(path=DEFAULT_PROTOCOL, section=None):
    path = Path(path)
    value = read_json(path)
    if (value.get("status") != "frozen" or value.get("protocol_id") != PROTOCOL_ID
            or not value.get("frozen_at_utc")):
        raise ValueError("Full-cohort follow-up requires the dated, explicitly frozen protocol.")
    required = {"perturbation", "decomposition", "statistical_families", "datasets"}
    if not required.issubset(value):
        raise ValueError("The frozen protocol lacks required follow-up sections.")
    payload = dict(value)
    expected = payload.pop("protocol_sha256", None)
    actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False).encode()).hexdigest()
    if expected != actual:
        raise ValueError("The frozen follow-up protocol checksum does not match its scientific settings.")
    if section is not None and section not in value:
        raise ValueError(f"Missing protocol section: {section}")
    return value, {"path": str(path.resolve()), "sha256": sha256_file(path),
                   "protocol_id": value["protocol_id"], "frozen_at_utc": value["frozen_at_utc"]}


def load_source(run_dir, prepared=None):
    """Load metadata and the exact finalized embedding, without multi-GB CSR."""
    run = Path(run_dir)
    manifest = read_json(run / "manifest.json")
    dataset = manifest.get("dataset")
    if dataset not in EXPECTED_CELLS:
        raise ValueError("Only the full Perez and Velmeshev P2 cohorts are supported.")
    if manifest.get("status") not in {"complete", "completed"}:
        raise ValueError("A finalized encoder/PCA reference is required.")
    if manifest.get("pipeline") != "P2":
        raise ValueError("Follow-up may only consume pipeline P2.")
    if manifest.get("model") != "pca50" and manifest.get("completed_updates") != 3000:
        raise ValueError("A primary neural source requires all 3,000 updates.")
    if manifest.get("cpu_canonical_embedding") is not True:
        raise ValueError("CPU canonical expression and callback must be the source.")
    for name, digest in manifest.get("final_artifact_sha256", manifest.get("artifact_sha256", {})).items():
        if not (run/name).is_file() or sha256_file(run/name) != digest:
            raise ValueError(f"Frozen source artifact changed: {name}")
    root = Path(prepared or manifest["prepared"])
    meta = read_json(root / "manifest.json")
    obs = pd.read_csv(root / "obs.tsv", sep="\t", dtype={"cell_id": str, "donor_id": str,
                                                           "group_id": str, "context": str},
                      low_memory=False)
    if "context" not in obs:
        obs["context"] = obs["days_in_vitro" if dataset == "perez" else "brain_region"].astype(str)
    obs["context"] = obs.context.astype(str)
    if (len(obs) != EXPECTED_CELLS[dataset] or obs.cell_type.nunique() != EXPECTED_TYPES[dataset]
            or obs.cell_id.duplicated().any()):
        raise ValueError("The complete original cohort and annotation must be retained.")
    if obs.groupby("donor_id", observed=True).y.nunique().max() != 1:
        raise ValueError("An independent group has contradictory diagnoses.")
    if meta.get("dataset") != dataset:
        raise ValueError("Prepared data and encoder dataset disagree.")
    for name in ["obs.tsv", "splits.json", "source_rows.npy", "library_sizes.npy"]:
        digest = meta.get("artifact_sha256", {}).get(name)
        if digest and sha256_file(root / name) != digest:
            raise ValueError(f"Frozen prepared artifact changed: {name}")
    splits = read_json(root / "splits.json")["splits"]
    selected_splits = [s for s in splits if manifest.get("split_id") in {None, s["id"]}]
    if not selected_splits:
        raise ValueError("Source split does not exist in the frozen cohort.")
    if manifest.get("model") != "pca50":
        if len(selected_splits) != 1:
            raise ValueError("Each P2 neural encoder belongs to one heldout split.")
        for side in ["train", "test"]:
            if set(manifest[side + "_donors"]) != set(selected_splits[0][side]):
                raise ValueError("Source label mask differs from its declared line/donor split.")
    z = np.load(run / "embedding.npy", mmap_mode="r", allow_pickle=False)
    if z.ndim != 2 or len(z) != len(obs) or not np.isfinite(z).all():
        raise ValueError("Embedding must be finite and match the complete prepared row order.")
    identity = {"run_dir": str(run.resolve()), "dataset": dataset, "model": manifest["model"],
                "training_seed": int(manifest.get("seed", 20261111)),
                "manifest_sha256": sha256_file(run / "manifest.json"),
                "embedding_sha256": sha256_file(run / "embedding.npy"),
                "checkpoint_sha256": sha256_file(run/"checkpoint.pt") if (run/"checkpoint.pt").exists() else None,
                "pca_projection_sha256": sha256_file(run/"pca_projection.npz") if (run/"pca_projection.npz").exists() else None,
                "prepared": str(root.resolve()), "prepared_manifest_sha256": sha256_file(root / "manifest.json"),
                "ordered_cell_id_sha256": hashlib.sha256(("\n".join(obs.cell_id)+"\n").encode()).hexdigest(),
                "cells": len(obs), "original_cell_types": obs.cell_type.nunique(),
                "split_ids": [s["id"] for s in selected_splits]}
    return {"run": run, "root": root, "manifest": manifest, "metadata": meta,
            "dataset": dataset, "obs": obs, "z": z, "splits": selected_splits,
            "all_splits": splits, "identity": identity}


def initialize_output(output, identity):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "identity.json"
    if path.exists():
        if read_json(path) != finite(identity):
            raise ValueError("Output belongs to a different frozen source/protocol; choose a new directory.")
    else:
        atomic_json(path, identity)
    return output


@contextmanager
def exclusive_output(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/".analysis.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another live process owns this follow-up output: {output}")
        yield output


def completion_valid(output, identity, source_file):
    output = Path(output)
    path = output / "completion.json"
    if not path.exists():
        return False
    value = read_json(path)
    if (value.get("status") != "complete" or value.get("identity") != finite(identity)
            or value.get("module_sha256") != sha256_file(source_file)):
        raise ValueError("Completed follow-up source/protocol changed; preserve and choose another output.")
    for name, digest in value.get("artifact_sha256", {}).items():
        if sha256_file(output / name) != digest:
            raise ValueError(f"Completed follow-up artifact changed: {name}")
    return True


def module_source_sha(function):
    return sha256_file(inspect.getsourcefile(function))
