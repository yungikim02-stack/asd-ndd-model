"""A separate, frozen CPU reevaluation of saved diagnosis checkpoints.

Training sources, RNA-selected weights, and the earlier KD analysis are read only.
All long encodings use an identity-bound, flush-before-cursor NumPy memmap.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

V1 = Path(__file__).resolve().parents[1]
HJL = V1.parent
RUN = "diagnostic_checkpoint_reevaluation_20261204"
DEFAULT_REPORT = V1 / "reports" / RUN
DEFAULT_RESULTS = V1 / "results" / RUN
BATCH_SIZE = 8
THREADS = 16
CELL_TYPES = ["L2/3 IT", "L4-5 IT", "Pvalb"]


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def configure_cpu():
    """The launcher sets these variables before importing any numeric library."""
    expected = {key: str(THREADS) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    expected.update(CUDA_VISIBLE_DEVICES="", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    if any(os.environ.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Use scripts/07_reevaluate_diagnosis.py; CPU environment must precede numeric imports")
    if os.nice(0) < 19:
        os.nice(19 - os.nice(0))
    import numpy as np
    import torch
    torch.set_num_threads(THREADS)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("highest")
    return {"device": "cpu", "dtype": "float32", "autocast": False, "TF32": False,
            "cpu_threads": torch.get_num_threads(), "cpu_interop_threads": torch.get_num_interop_threads(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(), "mha_fastpath": False,
            "inference_batch_size": BATCH_SIZE, "process_nice": os.nice(0),
            "torch_version": str(torch.__version__), "numpy_version": np.__version__,
            "padding": "repeat last row to batch8 and discard padded output", "CUDA_VISIBLE_DEVICES": "",
            "OMP_DYNAMIC": False, "MKL_DYNAMIC": False}


class Progress:
    def __init__(self, report):
        self.report = Path(report)
        previous = read(self.report / "status.json") if (self.report / "status.json").exists() else {}
        self.value = {"complete": False, "pid": os.getpid(),
                      "started_KST": previous.get("started_KST", now())}

    def __call__(self, stage, **facts):
        self.value.update(stage=stage, updated_KST=now(), **facts)
        write(self.report / "status.json", self.value)
        print(json.dumps(self.value, ensure_ascii=False, allow_nan=False), flush=True)


@contextmanager
def run_lock(report):
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    with (report / "worker.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("A diagnosis reevaluation worker already holds this run lock") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def arm_paths(arm):
    directory = HJL / arm
    config = read(directory / "configs" / f"{arm}_transformer_raw.json")
    output = directory / config["output"]
    return directory, output


def verify_training(arm):
    directory, output = arm_paths(arm)
    protocol = read(output / "protocol.json")
    for relative, expected in protocol["source_code_sha256"].items():
        if sha(directory / relative) != expected:
            raise ValueError(f"Frozen {arm} training source changed: {relative}")
    if sha(directory / protocol["configuration"]["knowledge"]) != protocol["knowledge_sha256"]:
        raise ValueError(f"Frozen {arm} knowledge changed")
    if sha(protocol["configuration"]["source_split"]) != protocol["source_split_sha256"]:
        raise ValueError(f"Frozen {arm} donor split changed")
    return protocol


def checkpoint_record(arm, epoch, *, load_metadata=True):
    directory, output = arm_paths(arm)
    protocol = verify_training(arm)
    if arm == "v1":
        path = output / f"epoch_{epoch:02d}.pt"
    elif arm == "v0" and epoch == 8:
        path = output / "best.pt"
    else:
        raise ValueError("v0 only retains the available epoch8 checkpoint; no full epoch search is possible")
    record = {"arm": arm, "epoch": epoch, "path": str(path.resolve()), "sha256": sha(path),
              "training_protocol_sha256": sha(output / "protocol.json"),
              "training_identity_sha256": protocol["identity_sha256"]}
    if load_metadata:
        import torch
        selected = torch.load(path, map_location="cpu", weights_only=False)
        epochs = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines() if line]
        expected = [row for row in epochs if row["epoch"] == epoch]
        if len(expected) != 1 or selected["identity_sha256"] != protocol["identity_sha256"]:
            raise ValueError(f"{arm} epoch{epoch} checkpoint provenance mismatch")
        if (selected["epoch"], selected["step"]) != (epoch, expected[0]["step"]):
            raise ValueError(f"{arm} epoch{epoch} checkpoint epoch/step differs from training log")
        if selected.get("batch_offset", 0) != 0:
            raise ValueError("A partial training epoch cannot enter checkpoint selection")
        record["step"] = selected["step"]
        record["validation_reconstruction_MSE"] = expected[0]["validation"]["reconstruction_MSE"]
    return record


def _cache_settings():
    protocol = verify_training("v1")
    config = dict(protocol["configuration"])
    config["knowledge"] = str(V1 / config["knowledge"])
    return config, protocol


def load_inputs(*, allow_test=False):
    import numpy as np
    from scipy import sparse
    sys.path.insert(0, str(V1 / "src"))
    from hjl_v1.cache import validate_cache
    config, training = _cache_settings()
    manifest = validate_cache(config, Path(config["knowledge"]))
    if sha(Path(config["data_cache"]) / "manifest.json") != training["data_cache_manifest_sha256"]:
        raise ValueError("Training and reevaluation cache manifests differ")
    cache = Path(config["data_cache"])
    names, genes = read(cache / "names.json"), read(cache / "genes.json")
    if names["cell_type"] != CELL_TYPES or names["diagnosis"][:2] != ["Control", "ASD"]:
        raise ValueError("Original diagnosis/cell-type vocabulary differs")
    with np.load(cache / "metadata.npz", allow_pickle=False) as archive:
        metadata = {key: archive[key] for key in archive.files if key != "diagnosis"}
        # The NPZ stores one compressed global array. Fold0 labels are never
        # consulted, counted, or forwarded to selection/scoring before selection.
        diagnosis = archive["diagnosis"]
        if allow_test:
            metadata["diagnosis"] = diagnosis
        else:
            labels = np.full(diagnosis.shape, -1, dtype=diagnosis.dtype)
            selection_rows = np.flatnonzero(np.isin(metadata["fold"], [1, 2]))
            labels[selection_rows] = diagnosis[selection_rows]
            metadata["diagnosis"] = labels
            del diagnosis
    X = sparse.load_npz(cache / "expression.npz").tocsr()
    if X.shape != (73340, 3000) or X.shape != tuple(manifest["shape"]):
        raise ValueError("Original RNA cache shape differs")
    if genes != [line.strip() for line in Path(config["genes"]).read_text().splitlines() if line.strip()]:
        raise ValueError("Original gene order differs")
    if any(values.shape != (X.shape[0],) for values in metadata.values()):
        raise ValueError("Metadata row counts differ")
    if not np.isfinite(X.data).all() or (X.data < 0).any():
        raise ValueError("RNA cache is not finite nonnegative logCP10k")
    return X, metadata, names, manifest


def subset(metadata, rows):
    return {key: value[rows] for key, value in metadata.items()}


def code_manifest():
    paths = [Path(__file__), V1 / "analysis/diagnostic_metrics.py", V1 / "scripts/07_reevaluate_diagnosis.py"]
    return {str(path.relative_to(V1)): sha(path) for path in paths}


def prepare(report=DEFAULT_REPORT, results=DEFAULT_RESULTS):
    """Freeze all candidates and rules before any full diagnosis inference."""
    from .diagnostic_metrics import build_selection_cohort
    backend = configure_cpu()
    report, results = Path(report), Path(results)
    progress = Progress(report)
    progress("preparing", arm="v1", epoch=None, split=None)
    X, metadata, names, cache = load_inputs()
    cohort = build_selection_cohort(metadata, names)
    if (cohort["n_train_cells"], cohort["n_val_cells"], cohort["n_train_donors"], cohort["n_val_donors"]) != (37328, 13057, 51, 17):
        raise ValueError("Pure train/validation cohort differs from fixed HJL cohort")
    checkpoints = {"v1": [checkpoint_record("v1", epoch) for epoch in range(1, 9)],
                   "v0": [checkpoint_record("v0", 8)]}
    identity = {"schema_version": 1, "run": RUN, "backend": backend, "source_sha256": code_manifest(),
                "cache_manifest_sha256": sha(Path(_cache_settings()[0]["data_cache"]) / "manifest.json"),
                "shared_cache_identity": cache["identity"], "checkpoints": checkpoints,
                "result_directory": str(results.resolve()), "cell_types": CELL_TYPES,
                "cohort": {key: cohort[key] for key in ("n_train_cells", "n_val_cells", "n_train_donors", "n_val_donors")},
                "selection": {"criterion": "maximum_validation_ASD_vs_Control_donor_macro_AUROC",
                    "epochs": list(range(1, 9)), "tie_break": "earliest epoch within AUROC tolerance1e-12; AP is reporting only",
                    "test_used_for_checkpoint_selection": False,
                    "axis": "train-only equal-donor ASD-minus-Control per cell type, unit norm; fixed direction",
                    "aggregation": "cell projection mean within donor and cell type; equal mean over three fixed cell types"},
                "test_policy": "No test embeddings or test label lookup until all8 validation metrics and immutable selection.json exist",
                "v0_limit": "Only available epoch8 is a reference; v0 epochs1..7 are unavailable, so no v0 best-diagnosis claim",
                "legacy_precision": "This CPU FP32 run is distinct from prior clinical metrics exported with training AMP",
                "trained_model_modified": False}
    protocol_path = report / "protocol.json"
    if protocol_path.exists():
        previous = read(protocol_path)
        if previous["identity_sha256"] != binding(identity):
            raise ValueError("Frozen diagnosis protocol differs; use a fresh run directory")
        return previous
    results.mkdir(parents=True, exist_ok=True)
    import numpy as np
    for key in ("train_rows", "validation_rows"):
        np.save(results / f"{key}.npy", cohort[key])
    protocol = {"frozen_KST": now(), "identity_sha256": binding(identity), **identity}
    write(protocol_path, protocol)
    write(report / "source_manifest.json", {"frozen_KST": protocol["frozen_KST"],
          "source_sha256": identity["source_sha256"], "training_sources": {
              arm: verify_training(arm)["source_code_sha256"] for arm in ("v0", "v1")}})
    progress("prepared", protocol_path=str(protocol_path), results_path=str(results), complete=False)
    return protocol


def verify_plan(report, results):
    protocol = read(Path(report) / "protocol.json")
    content = {key: value for key, value in protocol.items() if key not in ("frozen_KST", "identity_sha256")}
    if binding(content) != protocol["identity_sha256"]:
        raise ValueError("Frozen diagnosis protocol content changed")
    if code_manifest() != protocol["source_sha256"]:
        raise ValueError("Diagnosis source changed after protocol freeze")
    if str(Path(results).resolve()) != protocol["result_directory"]:
        raise ValueError("Result directory differs from protocol")
    backend = configure_cpu()
    if backend != protocol["backend"]:
        raise ValueError("Runtime backend differs from frozen protocol")
    for arm in ("v0", "v1"):
        for expected in protocol["checkpoints"][arm]:
            current = checkpoint_record(arm, expected["epoch"], load_metadata=False)
            if any(current[key] != expected[key] for key in current):
                raise ValueError(f"Frozen checkpoint changed: {arm}/{expected['epoch']}")
    return protocol


def load_model(arm, record, metadata, names):
    import numpy as np
    import torch
    directory, _ = arm_paths(arm)
    protocol = verify_training(arm)
    sys.path.insert(0, str(directory / "src"))
    package = "hjl_edit" if arm == "v0" else "hjl_v1"
    importlib.import_module(package + ".bootstrap").activate_vendor()
    workflow = importlib.import_module(package + ".workflow")
    with np.load(directory / protocol["configuration"]["knowledge"], allow_pickle=False) as archive:
        knowledge = {key: archive[key] for key in archive.files}
    # Only original non-diagnosis condition vocabulary sizes are used here.
    # They must match training even if a category appears only in held-out rows.
    # The retained diagnosis array has fold0 masked during selection.
    data = SimpleNamespace(names=names, **{key: value for key, value in metadata.items() if key != "fold"})
    model = workflow.build_model(protocol["configuration"], knowledge, data, "cpu").float()
    selected = torch.load(record["path"], map_location="cpu", weights_only=False)
    if selected["identity_sha256"] != record["training_identity_sha256"] or selected["epoch"] != record["epoch"] or selected["step"] != record["step"]:
        raise ValueError("Loaded checkpoint metadata differs from frozen candidate")
    model.load_state_dict(selected["model"], strict=True)
    model.eval()
    with torch.inference_mode():
        prior = model.prior().detach()
    return model, prior


def encode_resumable(encode, rows, directory, split, identity, progress, *, arm, epoch, width=64,
                     batch_size=BATCH_SIZE, snapshot_batches=100, max_batches=None):
    """Encode fixed padded batches, committing durable data before each cursor.

    An interrupted uncommitted tail is overwritten on resume. A different row
    order/checkpoint/backend/protocol cannot reuse any completed prefix.
    """
    import numpy as np
    rows = np.asarray(rows, dtype=np.int64)
    if rows.ndim != 1 or not len(rows) or batch_size < 1 or snapshot_batches < 1:
        raise ValueError("A nonempty row vector and positive batch sizes are required")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows_path = directory / f"{split}_rows.npy"
    output_path = directory / f"{split}_embeddings_FP32.npy"
    cursor_path = directory / f"{split}_embedding_cursor.json"
    row_digest = hashlib.sha256(rows.tobytes()).hexdigest()
    current_identity = {**identity, "split": split, "rows_sha256": row_digest, "shape": [len(rows), width],
                        "dtype": "float32", "batch_size": batch_size}
    identity_sha = binding(current_identity)
    if cursor_path.exists():
        cursor = read(cursor_path)
        if cursor["identity_sha256"] != identity_sha or cursor["identity"] != current_identity:
            raise ValueError("Embedding resume identity mismatch")
        if not rows_path.exists() or not np.array_equal(np.load(rows_path, allow_pickle=False), rows):
            raise ValueError("Embedding resume rows changed")
        array = np.lib.format.open_memmap(output_path, mode="r+")
        if array.shape != (len(rows), width) or array.dtype != np.float32:
            raise ValueError("Embedding resume shape/dtype mismatch")
        done = int(cursor["cells_completed"])
        if done < 0 or done > len(rows) or (done != len(rows) and done % batch_size):
            raise ValueError("Embedding cursor is not a full committed batch boundary")
        if cursor.get("complete"):
            if done != len(rows) or sha(output_path) != cursor["embeddings_sha256"]:
                raise ValueError("Completed embedding content changed")
            return np.load(output_path, mmap_mode="r", allow_pickle=False), cursor
        if done and hashlib.sha256(np.asarray(array[:done]).tobytes()).hexdigest() != cursor["committed_prefix_sha256"]:
            raise ValueError("Committed embedding prefix changed")
    else:
        # An output without a cursor contains no committed work and can safely
        # be recreated; an existing committed cursor is never discarded.
        np.save(rows_path, rows)
        array = np.lib.format.open_memmap(output_path, mode="w+", dtype=np.float32, shape=(len(rows), width))
        done = 0
        cursor = {"identity_sha256": identity_sha, "identity": current_identity, "started_KST": now(),
                  "complete": False, "cells_completed": 0, "elapsed_seconds": 0.0}
        array.flush()
        write(cursor_path, cursor)
    initial_done = done
    previous_elapsed = float(cursor.get("elapsed_seconds", 0))
    started = time.monotonic()
    total_batches = math.ceil(len(rows) / batch_size)
    remaining_batches = total_batches - done // batch_size
    run_batches = remaining_batches if max_batches is None else min(max_batches, remaining_batches)

    def commit(complete=False):
        array.flush()
        with output_path.open("rb") as handle:
            os.fsync(handle.fileno())
        elapsed = previous_elapsed + time.monotonic() - started
        cursor.update(cells_completed=done, complete=complete, updated_KST=now(), pid=os.getpid(), elapsed_seconds=elapsed)
        cursor["committed_prefix_sha256"] = hashlib.sha256(np.asarray(array[:done]).tobytes()).hexdigest()
        if complete:
            cursor["embeddings_sha256"] = sha(output_path)
            cursor["rows_file_sha256"] = sha(rows_path)
        write(cursor_path, cursor)
        elapsed_this_run = time.monotonic() - started
        seconds_per_cell = elapsed_this_run / max(1, done - initial_done)
        progress("encoding_" + split, arm=arm, epoch=epoch, split=split,
                 batch=math.ceil(done / batch_size), total_batches=total_batches,
                 cells_completed=done, total_cells=len(rows), elapsed_seconds=elapsed,
                 seconds_per_cell=seconds_per_cell, ETA_seconds=seconds_per_cell * (len(rows) - done))

    progress("encoding_" + split, arm=arm, epoch=epoch, split=split, batch=done // batch_size,
             total_batches=total_batches, cells_completed=done, total_cells=len(rows),
             elapsed_seconds=previous_elapsed, ETA_seconds=None)
    for offset in range(run_batches):
        actual = rows[done:done + batch_size]
        padded = np.r_[actual, np.repeat(actual[-1], batch_size - len(actual))]
        z = np.asarray(encode(padded))
        if z.shape != (batch_size, width) or z.dtype != np.float32 or not np.isfinite(z).all():
            raise ValueError("Encoder must return finite batch-by-width raw float32 embeddings")
        array[done:done + len(actual)] = z[:len(actual)]
        done += len(actual)
        if (offset + 1) % snapshot_batches == 0 or offset + 1 == run_batches:
            commit(complete=done == len(rows))
    return np.load(output_path, mmap_mode="r", allow_pickle=False), cursor


def legacy_axes(arm, epoch, checkpoint, protocol, cohort, metadata, names, destination):
    """Reuse only the exact, hash-verified CPU FP32 epoch8 train-axis artifact."""
    import numpy as np
    if epoch != 8:
        return None
    directory = V1 / "reports/v0_vs_v1/kd" / arm
    complete = read(directory / "complete.json")
    old_protocol = read(V1 / "reports/v0_vs_v1/protocol.json")
    original_best = arm_paths(arm)[1] / "best.pt"
    # Torch serialization archive prefixes can make epoch08.pt and best.pt
    # byte hashes differ even when every model state tensor is exactly equal.
    # Bind both original files and prove tensor equality before reusing axes.
    import torch
    source_checkpoint = torch.load(original_best, map_location="cpu", weights_only=False)
    candidate_checkpoint = torch.load(checkpoint["path"], map_location="cpu", weights_only=False)
    if source_checkpoint["identity_sha256"] != checkpoint["training_identity_sha256"] or (
            source_checkpoint["epoch"], source_checkpoint["step"]) != (epoch, checkpoint["step"]):
        raise ValueError("Cached axis source checkpoint provenance differs")
    source_state, candidate_state = source_checkpoint["model"], candidate_checkpoint["model"]
    if source_state.keys() != candidate_state.keys() or any(not torch.equal(source_state[key], candidate_state[key]) for key in source_state):
        raise ValueError("Cached axis source and candidate model states differ")
    checks = {"complete": True, "arm": arm, "checkpoint_sha256": sha(original_best),
              "training_protocol_sha256": checkpoint["training_protocol_sha256"],
              "selected_epoch": epoch, "selected_step": checkpoint["step"],
              "device": "cpu", "dtype": "float32", "autocast": False, "TF32": False,
              "cpu_threads": THREADS, "cpu_interop_threads": 1, "mha_fastpath": False,
              "inference_batch_size": BATCH_SIZE, "torch_version": protocol["backend"]["torch_version"],
              "numpy_version": protocol["backend"]["numpy_version"],
              "cpu_capability": protocol["backend"]["cpu_capability"],
              "knowledge_sha256": protocol["shared_cache_identity"]["knowledge_sha256"],
              "source_h5ad": protocol["shared_cache_identity"]["sources"]["source_h5ad"]}
    if any(complete.get(key) != value for key, value in checks.items()):
        raise ValueError(f"{arm} epoch8 cached train axes fail exact checkpoint/backend identity")
    if complete["source_sha256"]["cache_manifest"] != protocol["cache_manifest_sha256"] or old_protocol["shared_cache_identity"] != protocol["shared_cache_identity"]:
        raise ValueError("Cached train axes and diagnosis run use different cache/source identities")
    if complete["source_split_sha256"] != sha(protocol["shared_cache_identity"]["sources"]["source_split"]["path"]):
        raise ValueError("Cached train axes use a different donor split")
    panel_path = V1 / "reports/v0_vs_v1/kd/panel.npz"
    if sha(panel_path) != old_protocol["source_sha256"]["kd/panel.npz"]:
        raise ValueError("Cached axis train-row panel changed")
    with np.load(panel_path, allow_pickle=False) as panel:
        if not np.array_equal(panel["train_rows"], cohort["train_rows"]):
            raise ValueError("Cached train-axis cohort differs")
    source = directory / "train_axes_FP32.npy"
    if sha(source) != complete["axes_sha256"]:
        raise ValueError("Cached train-axis hash changed")
    axes = np.load(source, allow_pickle=False)
    if axes.shape != (3, 64) or axes.dtype != np.float32 or not np.isfinite(axes).all():
        raise ValueError("Cached train-axis shape/dtype differs")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "train_axes_FP32.npy", axes)
    np.save(destination / "train_rows.npy", cohort["train_rows"])
    write(destination / "train_axes_provenance.json", {"reused_exact_checkpoint8_axes": True,
          "raw_train_embeddings_available": False, "reason": "Verified prior CPU train embeddings were reduced to donor-balanced axes",
          "source": str(source), "source_complete_json": str(directory / "complete.json"),
          "source_complete_sha256": sha(directory / "complete.json"), "axes_sha256": complete["axes_sha256"],
          "candidate_checkpoint_sha256": checkpoint["sha256"], "source_best_checkpoint_sha256": sha(original_best),
          "model_state_exactly_equal": True, "model_state_entries_compared": len(source_state),
          "checks": checks, "train_cells": len(cohort["train_rows"]), "verified_KST": now()})
    return axes


def epoch_records(report):
    path = Path(report) / "epoch_records.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def append_epoch(report, record):
    previous = epoch_records(report)
    matches = [row for row in previous if (row["arm"], row["epoch"]) == (record["arm"], record["epoch"])]
    if matches:
        if any(row != record for row in matches):
            raise ValueError("A different epoch record already exists")
        return
    # The journal has at most nine rows. Replace it atomically so a host reboot
    # cannot leave a truncated appended line that prevents the next resume.
    path = Path(report) / "epoch_records.jsonl"
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as handle:
        for row in [*previous, record]:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def evaluate_epoch(arm, epoch, report, results, protocol, inputs, progress, *, smoke_batches=None):
    import numpy as np
    import torch
    from .diagnostic_metrics import build_selection_cohort, fit_train_axes, score_validation
    X, metadata, names, cache = inputs
    if cache["identity"] != protocol["shared_cache_identity"]:
        raise ValueError("Loaded shared cache identity differs from frozen plan")
    cohort = build_selection_cohort(metadata, names)
    candidate = next(row for row in protocol["checkpoints"][arm] if row["epoch"] == epoch)
    directory = Path(results) / arm / f"epoch_{epoch:02d}"
    if smoke_batches:
        directory = Path(results) / "smoke" / arm / f"epoch_{epoch:02d}"
    metrics_path = directory / "validation_metrics.json"
    if metrics_path.exists() and not smoke_batches:
        completed = read(metrics_path)
        if completed["protocol_identity_sha256"] != protocol["identity_sha256"] or completed["checkpoint_sha256"] != candidate["sha256"]:
            raise ValueError("Completed epoch result identity differs")
        for relative, expected in completed["artifact_sha256"].items():
            if sha(directory / relative) != expected:
                raise ValueError(f"Completed epoch artifact changed: {relative}")
        append_epoch(report, completed["epoch_record"])
        return completed
    progress("loading_checkpoint", arm=arm, epoch=epoch, split=None, cells_completed=0, total_cells=None, ETA_seconds=None)
    model, prior = load_model(arm, candidate, metadata, names)
    identity = {"protocol_identity_sha256": protocol["identity_sha256"], "checkpoint_sha256": candidate["sha256"],
                "backend": protocol["backend"], "cache_manifest_sha256": protocol["cache_manifest_sha256"]}

    def encode(rows):
        x = torch.from_numpy(X[rows].toarray()).float()
        conditions = {key: torch.as_tensor(metadata[key][rows]) for key in ("age", "sex", "region", "species", "dataset")}
        with torch.inference_mode():
            return model.embed(x, conditions, prior).numpy().copy()

    if smoke_batches:
        _, cursor = encode_resumable(encode, cohort["train_rows"], directory, "train", identity, progress,
                                     arm=arm, epoch=epoch, max_batches=smoke_batches)
        progress("smoke_complete", arm=arm, epoch=epoch, complete=False, smoke_only=True,
                 smoke_cells=cursor["cells_completed"], ETA_seconds=None)
        return cursor
    axes = legacy_axes(arm, epoch, candidate, protocol, cohort, metadata, names, directory)
    if axes is None:
        ztrain, _ = encode_resumable(encode, cohort["train_rows"], directory, "train", identity, progress, arm=arm, epoch=epoch)
        fitted = fit_train_axes(ztrain, subset(metadata, cohort["train_rows"]), names)
        axes = fitted["axes"]
        np.save(directory / "train_axes_FP32.npy", axes)
        write(directory / "train_axes_provenance.json", {"reused_exact_checkpoint8_axes": False,
              "raw_train_embeddings_available": True, "axes_sha256": sha(directory / "train_axes_FP32.npy"),
              "train_axis_support": fitted["train_axis_support"], "created_KST": now()})
    zval, _ = encode_resumable(encode, cohort["validation_rows"], directory, "validation", identity, progress, arm=arm, epoch=epoch)
    progress("scoring_validation", arm=arm, epoch=epoch, split="validation", ETA_seconds=0)
    scored = score_validation(zval, subset(metadata, cohort["validation_rows"]), axes, names)
    scored["donor_scores"].to_csv(directory / "validation_donor_scores.tsv", sep="\t", index=False)
    metrics = scored["metrics"]
    record = {"arm": arm, "epoch": epoch, "validation_macro_AUROC": metrics["macro_AUROC"],
              "validation_macro_AP": metrics["macro_AP"], "validation_all_cell_types_valid": metrics["all_cell_types_valid"],
              "checkpoint_path": candidate["path"], "checkpoint_sha256": candidate["sha256"],
              "metrics_path": str(metrics_path), "completed_KST": now()}
    artifacts = ["train_axes_FP32.npy", "train_axes_provenance.json", "train_rows.npy", "validation_rows.npy",
                 "validation_embeddings_FP32.npy", "validation_embedding_cursor.json", "validation_donor_scores.tsv"]
    if (directory / "train_embeddings_FP32.npy").exists():
        artifacts += ["train_embeddings_FP32.npy", "train_embedding_cursor.json"]
    completed = {"complete": True, "arm": arm, "epoch": epoch, "checkpoint_sha256": candidate["sha256"],
                 "protocol_identity_sha256": protocol["identity_sha256"], "validation": metrics,
                 "epoch_record": record, "test_used_for_checkpoint_selection": False,
                 "artifact_sha256": {name: sha(directory / name) for name in artifacts}}
    write(metrics_path, completed)
    append_epoch(report, record)
    progress("epoch_complete", **record, split="validation", cells_completed=len(cohort["validation_rows"]),
             total_cells=len(cohort["validation_rows"]), ETA_seconds=0)
    return completed


def freeze_selection(report, results, protocol, progress):
    from .diagnostic_metrics import select_epoch
    rows = [row for row in epoch_records(report) if row["arm"] == "v1"]
    if sorted(row["epoch"] for row in rows) != list(range(1, 9)):
        raise ValueError("Selection requires exactly one completed validation result for each of v1 epochs1..8")
    # Each JSONL row must agree with its hash-bound complete epoch artifact.
    for row in rows:
        complete = read(row["metrics_path"])
        if complete["epoch_record"] != row or complete["protocol_identity_sha256"] != protocol["identity_sha256"]:
            raise ValueError("Selection row does not match the frozen epoch evaluation")
        if complete["validation"].get("split") != "validation":
            raise ValueError("A non-validation score cannot select a checkpoint")
        directory = Path(row["metrics_path"]).parent
        for relative, expected in complete["artifact_sha256"].items():
            if sha(directory / relative) != expected:
                raise ValueError(f"Selection epoch artifact changed: {relative}")
    selected = select_epoch(rows)
    candidate = next(row for row in protocol["checkpoints"]["v1"] if row["epoch"] == selected["selected_epoch"])
    path = Path(report) / "selection.json"
    best = Path(results) / "best_diagnosis.pt"
    selection = {**selected, "protocol_identity_sha256": protocol["identity_sha256"],
                 "checkpoint_path": candidate["path"], "checkpoint_sha256": candidate["sha256"],
                 "best_diagnosis_path": str(best), "validation_epoch_records_sha256": binding(rows),
                 "RNA_selected_checkpoint_path": str(arm_paths("v1")[1] / "best.pt"),
                 "RNA_selected_checkpoint_overwritten": False}
    if path.exists():
        previous = read(path)
        if {key: value for key, value in previous.items() if key != "frozen_KST"} != selection:
            raise ValueError("A different frozen diagnosis selection already exists")
        if sha(best) != candidate["sha256"]:
            raise ValueError("Separate diagnosis best checkpoint content changed")
        return previous
    if best.exists() and sha(best) != candidate["sha256"]:
        raise ValueError("A different best_diagnosis.pt already exists")
    if not best.exists():
        # A copy avoids any alias through which later training writes could
        # mutate the diagnosis-selected checkpoint.
        temporary = best.with_suffix(".pt.partial")
        shutil.copyfile(candidate["path"], temporary)
        if sha(temporary) != candidate["sha256"]:
            raise ValueError("Diagnosis checkpoint copy failed integrity verification")
        os.replace(temporary, best)
    selection["frozen_KST"] = now()
    write(path, selection)
    progress("selection_complete", selected_epoch=selection["selected_epoch"],
             best_validation_macro_AUROC=selection["best_validation_macro_AUROC"], ETA_seconds=0)
    return selection


def write_report(report=DEFAULT_REPORT, results=DEFAULT_RESULTS):
    """Render partial or final results without fabricating unscored epochs."""
    import numpy as np
    report, results = Path(report), Path(results)
    protocol = read(report / "protocol.json")
    records = sorted([row for row in epoch_records(report) if row["arm"] == "v1"], key=lambda row: row["epoch"])
    selection = read(report / "selection.json") if (report / "selection.json").exists() else None
    lines = ["# 저장 체크포인트의 ASD–Control 진단 성능 재평가", "",
             "진단 지표로 체크포인트를 다시 고르는 별도 임상 분석이다. 기존 RNA 재구성 MSE로 고른 가중치와 이전 KD 비교 결과는 보존한다.", "",
             "선택 규칙: v1 epoch1–8의 validation ASD–Control donor macro AUROC 최댓값을 고른다. 차이가1e-12 이내인 동률은 가장 이른 epoch를 택하며, AP는 보고만 하고 동률 해소에 사용하지 않는다. Test 임베딩과 진단 라벨은 선택에 사용하지 않는다.", "",
             "이는 기존 RNA 선택 epoch8의 test 결과를 이미 확인한 뒤 수행하는 사후 선택 분석이다. 새 체크포인트 선택에 test를 사용하지 않더라도, 같은 test 집단을 독립적인 확증 코호트로 해석할 수는 없다.", "",
             "순수 ASD/Control train은 51명·37,328개 세포, validation은 17명·13,057개 세포다. 고정 세포 유형은 L2/3 IT, L4-5 IT, Pvalb다. 각 유형에서 train donor 평균에 동일 가중치를 주어 ASD−Control 축을 만들고, donor별 세포 평균을 이 축에 투영한다. 평가에서 donor×유형당 10개 이상 세포, 진단별 2명 이상 donor를 요구하며 세 유형이 모두 유효할 때만 동일 가중 macro를 계산한다.", "",
             "기존 입력과 조건 토큰을 그대로 사용한다. Age 정규화는 원래 전처리처럼 보존된 전체 입력 세포를 기준으로 한 값이다. Train만 사용한다는 설명은 질환 축 적합에 해당하며, 입력 전처리 전체가 train에만 적합되었다는 뜻은 아니다.", "",
             "실행 환경: CPU FP32, intra-op16·inter-op1 threads, batch8, 마지막 배치는 끝 행 반복 후 패딩 출력 제거, MHA fastpath off, autocast off, nice19. 기존 AMP 임상 export와 수치를 섞지 않는다. Epoch8은 동일 모델 가중치·입력·CPU 환경·해시를 검증한 기존 train 축을 재사용할 수 있다. 그 원래 축 파일에는 raw train 임베딩이 남아 있지 않으며 재사용 근거를 별도로 보존한다.", "",
             f"프로토콜 고정 시각: {protocol['frozen_KST']}. 실행 식별자: `{protocol['identity_sha256']}`.", "",
             "| Epoch | Validation donor macro AUROC | Validation donor macro AP | 세 유형 모두 유효 |", "|---:|---:|---:|:---:|"]
    for epoch in range(1, 9):
        found = [row for row in records if row["epoch"] == epoch]
        if found:
            row = found[0]
            fmt = lambda value: f"{value:.6f}" if value is not None else "산출 불가"
            validity = "예" if row["validation_all_cell_types_valid"] else "아니오"
            lines.append(f"| {epoch} | {fmt(row['validation_macro_AUROC'])} | {fmt(row['validation_macro_AP'])} | {validity} |")
        else:
            lines.append(f"| {epoch} | 평가 대기 | 평가 대기 | 평가 대기 |")
    lines += ["", f"Validation 평가 완료: {len(records)}/8개 체크포인트.", ""]
    if selection:
        relative_best = Path(selection["best_diagnosis_path"]).relative_to(V1) if Path(selection["best_diagnosis_path"]).is_relative_to(V1) else Path(selection["best_diagnosis_path"])
        lines += [f"진단 지표로 선택한 epoch: **{selection['selected_epoch']}**, validation macro AUROC **{selection['selected_validation_macro_AUROC']:.6f}**.", "",
                  f"별도 진단 체크포인트: [{relative_best}]({selection['best_diagnosis_path']}).", "",
                  f"원본 체크포인트: [epoch_{selection['selected_epoch']:02d}.pt]({selection['checkpoint_path']}) (SHA256 `{selection['checkpoint_sha256']}`).", "",
                  f"선택 고정 시각: {selection['frozen_KST']}. 선택에 test 사용: 아니오.", ""]
    else:
        lines += ["8개 validation 결과가 모두 준비될 때까지 진단 체크포인트 선택을 확정하지 않는다.", ""]
    lines += ["v0의 범위: 남아 있는 epoch8 체크포인트만 참고 비교할 수 있다. Epoch1–7이 없으므로 v0의 최고 진단 epoch를 찾았다고 주장할 수 없다.", "",
              "보존 산출물: epoch별 validation raw FP32 임베딩·원래 행 번호·donor 점수·train 축·해시 목록을 남긴다. Epoch1–7은 raw train 임베딩도 보존한다. 매100배치마다 임베딩을 먼저 디스크에 반영한 뒤 커서를 기록하며, 재시작 때 프로토콜·가중치·실행 환경·행 순서와 완료 구간 해시를 검증한다.", "",
              f"근거 파일: [프로토콜]({report / 'protocol.json'}), [소스 해시]({report / 'source_manifest.json'}), [epoch별 기록]({report / 'epoch_records.jsonl'}).", ""]
    test_path = report / "test_comparison.json"
    if test_path.exists():
        test = read(test_path)
        lines += ["선택 고정 후 test 비교: 순수 ASD/Control 17명·13,710개 세포.", "",
                  "| 모델 | Epoch | Test donor macro AUROC | Test donor macro AP |", "|---|---:|---:|---:|"]
        labels = {"v1_diagnosis_selected": "v1 진단 지표 선택", "v1_RNA_selected": "v1 RNA 지표 선택", "v0_available_epoch8_reference": "v0 사용 가능한 epoch8 참고값"}
        for label, result in test["models"].items():
            metrics = result["test"]
            fmt = lambda value: f"{value:.6f}" if value is not None else "산출 불가"
            lines.append(f"| {labels.get(label, label)} | {result['epoch']} | {fmt(metrics['macro_AUROC'])} | {fmt(metrics['macro_AP'])} |")
        lines += ["", "Test 결과는 진단 체크포인트 선택을 고정한 뒤에만 계산하며, 선택 epoch를 변경하는 데 사용하지 않는다.", ""]
    (report / "report.md").write_text("\n".join(lines))
    if records:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for key, label, marker in (("validation_macro_AUROC", "Validation donor macro AUROC", "o"),
                                    ("validation_macro_AP", "Validation donor macro AP", "s")):
            ax.plot([row["epoch"] for row in records], [np.nan if row[key] is None else row[key] for row in records], marker=marker, label=label)
        if selection:
            ax.axvline(selection["selected_epoch"], color="0.4", linestyle="--", label=f"Selected epoch {selection['selected_epoch']}")
        ax.set(xlabel="Saved training epoch", ylabel="Validation metric", xticks=range(1, 9), ylim=(0, 1), title="ASD versus Control: diagnosis checkpoint reevaluation")
        ax.grid(alpha=.2)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(report / "validation_metrics.png", dpi=180)
        fig.savefig(report / "validation_metrics.pdf")
        plt.close(fig)
    return {"completed_epochs": len(records), "selected_epoch": selection["selected_epoch"] if selection else None,
            "report": str(report / "report.md")}


def evaluate_test(report, results, protocol, progress):
    """Only a pre-existing, verified selection unlocks held-out label scoring."""
    import numpy as np
    import torch
    from .diagnostic_metrics import build_selection_cohort, score_test
    if not (Path(report) / "selection.json").exists():
        raise ValueError("Test evaluation requires previously frozen diagnosis selection")
    selection = freeze_selection(report, results, protocol, progress)
    selection_sha = sha(Path(report) / "selection.json")
    X, metadata, names, cache = load_inputs(allow_test=True)
    if cache["identity"] != protocol["shared_cache_identity"]:
        raise ValueError("Test shared cache identity differs")
    cohort = build_selection_cohort(metadata, names)
    # Only now are test labels consulted. Mixed diagnosis donors are excluded.
    donor, diagnosis, fold = metadata["donor"], metadata["diagnosis"], metadata["fold"]
    mixed = [d for d in np.unique(donor[fold == 0]) if len(np.unique(diagnosis[(fold == 0) & (donor == d)])) > 1]
    rows = np.flatnonzero((fold == 0) & np.isin(diagnosis, [0, 1]) & ~np.isin(donor, mixed))
    if len(rows) != 13710 or len(np.unique(donor[rows])) != 17:
        raise ValueError("Pure held-out test cohort differs")
    pairs = [("v1_diagnosis_selected", "v1", selection["selected_epoch"]), ("v1_RNA_selected", "v1", 8), ("v0_available_epoch8_reference", "v0", 8)]
    output = {"complete": False, "selection_sha256": selection_sha, "selection_frozen_KST": selection["frozen_KST"],
              "test_used_for_checkpoint_selection": False, "test_cells": len(rows), "test_donors": 17, "models": {}}
    for label, arm, epoch in pairs:
        directory = Path(results) / arm / f"epoch_{epoch:02d}"
        candidate = next(record for record in protocol["checkpoints"][arm] if record["epoch"] == epoch)
        metrics_path = directory / "test_metrics.json"
        if metrics_path.exists():
            scored = read(metrics_path)
            if scored["selection_sha256"] != selection_sha or scored["checkpoint_sha256"] != candidate["sha256"]:
                raise ValueError("Existing test metric provenance differs")
            for name, expected in scored["artifact_sha256"].items():
                if sha(directory / name) != expected:
                    raise ValueError("Existing test artifact changed")
        else:
            progress("loading_checkpoint", arm=arm, epoch=epoch, split="test", selected_epoch=selection["selected_epoch"], ETA_seconds=None)
            model, prior = load_model(arm, candidate, metadata, names)
            axes_path = directory / "train_axes_FP32.npy"
            if arm == "v0" and axes_path.exists() and sha(axes_path) != read(V1 / "reports/v0_vs_v1/kd/v0/complete.json")["axes_sha256"]:
                raise ValueError("Existing v0 reference train axes changed")
            if not axes_path.exists():
                axes = legacy_axes(arm, epoch, candidate, protocol, cohort, metadata, names, directory)
                if axes is None:
                    raise ValueError("Test model lacks the frozen train axis")
            axes = np.load(axes_path, allow_pickle=False)

            def encode(selected):
                x = torch.from_numpy(X[selected].toarray()).float()
                conditions = {key: torch.as_tensor(metadata[key][selected]) for key in ("age", "sex", "region", "species", "dataset")}
                with torch.inference_mode():
                    return model.embed(x, conditions, prior).numpy().copy()

            identity = {"protocol_identity_sha256": protocol["identity_sha256"], "checkpoint_sha256": candidate["sha256"],
                        "backend": protocol["backend"], "cache_manifest_sha256": protocol["cache_manifest_sha256"], "selection_sha256": selection_sha}
            ztest, _ = encode_resumable(encode, rows, directory, "test", identity, progress, arm=arm, epoch=epoch)
            evaluated = score_test(ztest, subset(metadata, rows), axes, names)
            evaluated["donor_scores"].to_csv(directory / "test_donor_scores.tsv", sep="\t", index=False)
            scored = {"complete": True, "arm": arm, "epoch": epoch, "checkpoint_sha256": candidate["sha256"],
                      "selection_sha256": selection_sha, "test": evaluated["metrics"],
                      "test_used_for_checkpoint_selection": False,
                      "artifact_sha256": {name: sha(directory / name) for name in ("train_axes_FP32.npy", "test_rows.npy",
                          "test_embeddings_FP32.npy", "test_embedding_cursor.json", "test_donor_scores.tsv")}}
            write(metrics_path, scored)
        output["models"][label] = scored
        write(Path(report) / "test_comparison.json", output)
    if sha(Path(report) / "selection.json") != selection_sha:
        raise ValueError("Selection changed during test evaluation")
    output.update(complete=True, completed_KST=now())
    write(Path(report) / "test_comparison.json", output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--all", action="store_true", help="Evaluate all8 v1 candidates, freeze selection, write report")
    action.add_argument("--epoch", type=int, choices=range(1, 9))
    action.add_argument("--test", action="store_true", help="Score selected v1, RNA epoch8 and available v0 reference only after selection")
    action.add_argument("--report", action="store_true")
    action.add_argument("--status", action="store_true")
    parser.add_argument("--arm", choices=("v0", "v1"), default="v1")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--smoke-batches", type=int, help="Isolated partial train encoding; never produces selection metrics")
    args = parser.parse_args(argv)
    if args.status:
        status = read(args.report_dir / "status.json") if (args.report_dir / "status.json").exists() else {"stage": "not_prepared"}
        status["epoch_records"] = epoch_records(args.report_dir)
        if (args.report_dir / "selection.json").exists():
            status["selection"] = read(args.report_dir / "selection.json")
        print(json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.smoke_batches is not None and (args.smoke_batches < 1 or args.epoch is None):
        parser.error("--smoke-batches requires --epoch and a positive count")
    if args.arm == "v0" and args.epoch != 8:
        parser.error("v0 reference is available only with --epoch8")
    with run_lock(args.report_dir):
        if args.prepare:
            print(json.dumps(prepare(args.report_dir, args.results_dir), ensure_ascii=False, indent=2))
            return
        progress = Progress(args.report_dir)
        try:
            protocol = verify_plan(args.report_dir, args.results_dir)
            if args.report:
                print(json.dumps(write_report(args.report_dir, args.results_dir)))
                return
            if args.test:
                evaluate_test(args.report_dir, args.results_dir, protocol, progress)
                write_report(args.report_dir, args.results_dir)
                progress("complete", complete=True, selected_epoch=read(args.report_dir / "selection.json")["selected_epoch"], ETA_seconds=0)
                return
            inputs = load_inputs()
            if args.all:
                for epoch in range(1, 9):
                    evaluate_epoch("v1", epoch, args.report_dir, args.results_dir, protocol, inputs, progress)
                    write_report(args.report_dir, args.results_dir)
                selected = freeze_selection(args.report_dir, args.results_dir, protocol, progress)
                write_report(args.report_dir, args.results_dir)
                progress("complete", complete=True, selected_epoch=selected["selected_epoch"], ETA_seconds=0)
            else:
                evaluate_epoch(args.arm, args.epoch, args.report_dir, args.results_dir, protocol, inputs, progress, smoke_batches=args.smoke_batches)
                if not args.smoke_batches:
                    write_report(args.report_dir, args.results_dir)
        except BaseException as error:
            progress("failed", complete=False, error=repr(error), ETA_seconds=None)
            raise


if __name__ == "__main__":
    main()
