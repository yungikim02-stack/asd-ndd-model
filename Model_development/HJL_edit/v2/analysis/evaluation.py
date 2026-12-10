"""A separate, frozen GPU1 FP32 reevaluation of saved diagnosis checkpoints.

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
import subprocess
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

V2 = Path(__file__).resolve().parents[1]
HJL = V2.parent
RUN = "v2_transformer_dg_multipositive_raw_s0"
DEFAULT_REPORT = V2 / "reports" / RUN / "evaluation"
DEFAULT_RESULTS = V2 / "results" / RUN / "evaluation"
BATCH_SIZE = 8
THREADS = 4
GPU_UUID = "GPU-00000000-0000-4000-8000-000000000002"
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


def configure_gpu():
    """The launcher fixes GPU visibility and CPU thread policy before imports."""
    expected = {key: str(THREADS) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    expected.update(CUDA_VISIBLE_DEVICES=GPU_UUID, OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    if any(os.environ.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Use scripts/04_evaluate.py; GPU environment must precede numeric imports")
    if os.nice(0) < 19:
        os.nice(19 - os.nice(0))
    import numpy as np
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The dedicated physical GPU1 must be available as the sole visible CUDA device")
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.set_num_threads(THREADS)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    properties = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(["nvidia-smi", "--id=" + GPU_UUID,
        "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True).strip().split(", ")
    if len(driver) != 2 or driver[0] != GPU_UUID:
        raise RuntimeError("Physical GPU identity differs from the requested GPU1")
    return {"device": "cuda:0", "physical_gpu_uuid": GPU_UUID, "gpu_uuid": GPU_UUID, "physical_gpu_index": 1,
            "gpu_name": properties.name, "gpu_capability": list(torch.cuda.get_device_capability(0)),
            "gpu_total_memory_bytes": properties.total_memory, "driver_version": driver[1],
            "dtype": "float32", "autocast": False, "TF32": False,
            "cpu_threads": torch.get_num_threads(), "cpu_interop_threads": torch.get_num_interop_threads(),
            "cpu_capability": torch.backends.cpu.get_cpu_capability(), "mha_fastpath": False,
            "inference_batch_size": BATCH_SIZE, "process_nice": os.nice(0),
            "torch_version": str(torch.__version__), "numpy_version": np.__version__,
            "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
            "cuda_matmul_allow_tf32": False, "cudnn_allow_tf32": False, "cudnn_benchmark": False,
            "random_seed": 0, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "sdp_flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "sdp_memory_efficient_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "sdp_math_enabled": torch.backends.cuda.math_sdp_enabled(),
            "padding": "repeat last row to batch8 and discard padded output", "CUDA_VISIBLE_DEVICES": GPU_UUID,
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
    if arm != "v2":
        raise ValueError("Only v2 checkpoints are evaluated; v1 baseline metrics are frozen references")
    path = output / f"epoch_{epoch:02d}.pt"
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


def rna_selected_record(candidates):
    import torch
    path = arm_paths("v2")[1] / "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    matches = [record for record in candidates if record["epoch"] == checkpoint["epoch"]]
    if len(matches) != 1:
        raise ValueError("RNA selected epoch is not a completed candidate")
    record = matches[0]
    if checkpoint["identity_sha256"] != record["training_identity_sha256"] or checkpoint["step"] != record["step"]:
        raise ValueError("RNA best checkpoint provenance differs")
    candidate = torch.load(record["path"], map_location="cpu", weights_only=False)
    if checkpoint["model"].keys() != candidate["model"].keys() or any(not torch.equal(checkpoint["model"][key], candidate["model"][key]) for key in checkpoint["model"]):
        raise ValueError("RNA best model differs from its completed epoch")
    expected = min(candidates, key=lambda row: (row["validation_reconstruction_MSE"], row["epoch"]))
    if expected["epoch"] != record["epoch"]:
        raise ValueError("RNA checkpoint is not the minimum validation MSE candidate")
    return {"epoch": record["epoch"], "step": record["step"], "path": str(path), "sha256": sha(path), "candidate_checkpoint_sha256": record["sha256"]}


def _cache_settings():
    protocol = verify_training("v2")
    config = dict(protocol["configuration"])
    config["knowledge"] = str(V2 / config["knowledge"])
    return config, protocol


def load_inputs(*, allow_test=False):
    import numpy as np
    from scipy import sparse
    sys.path.insert(0, str(V2 / "src"))
    from hjl_v2.cache import validate_cache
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
    paths = [Path(__file__), V2 / "analysis/diagnostic_metrics.py", V2 / "analysis/scientific_plan.py", V2 / "scripts/04_evaluate.py", V2 / "scripts/05_run_pipeline.py"]
    return {str(path.relative_to(V2)): sha(path) for path in paths}


def prepare(report=DEFAULT_REPORT, results=DEFAULT_RESULTS):
    """Freeze all candidates and rules before any full diagnosis inference."""
    from .diagnostic_metrics import build_selection_cohort
    from .scientific_plan import verify_scientific_plan
    scientific_plan = verify_scientific_plan()
    backend = configure_gpu()
    if backend != scientific_plan["baseline_backend"]:
        raise ValueError("GPU evaluation backend differs from the frozen v1 baseline")
    report, results = Path(report), Path(results)
    progress = Progress(report)
    progress("preparing", arm="v2", epoch=None, split=None)
    X, metadata, names, cache = load_inputs()
    cohort = build_selection_cohort(metadata, names)
    if (cohort["n_train_cells"], cohort["n_val_cells"], cohort["n_train_donors"], cohort["n_val_donors"]) != (37328, 13057, 51, 17):
        raise ValueError("Pure train/validation cohort differs from fixed HJL cohort")
    checkpoints = {"v2": [checkpoint_record("v2", epoch) for epoch in range(1, 9)]}
    rna = rna_selected_record(checkpoints["v2"])
    identity = {"schema_version": 1, "run": RUN, "backend": backend,
                "scientific_plan_identity_sha256": scientific_plan["identity_sha256"],
                "baseline_manifest_sha256": scientific_plan["baseline_manifest_sha256"], "source_sha256": code_manifest(),
                "cache_manifest_sha256": sha(Path(_cache_settings()[0]["data_cache"]) / "manifest.json"),
                "shared_cache_identity": cache["identity"], "checkpoints": checkpoints, "RNA_selection": rna,
                "result_directory": str(results.resolve()), "cell_types": CELL_TYPES,
                "cohort": {key: cohort[key] for key in ("n_train_cells", "n_val_cells", "n_train_donors", "n_val_donors")},
                "selection": {"criterion": "maximum_validation_ASD_vs_Control_donor_macro_AUROC",
                    "epochs": list(range(1, 9)), "tie_break": "earliest epoch within AUROC tolerance1e-12; AP is reporting only",
                    "test_used_for_checkpoint_selection": False,
                    "axis": "train-only equal-donor ASD-minus-Control per cell type, unit norm; fixed direction",
                    "aggregation": "cell projection mean within donor and cell type; equal mean over three fixed cell types"},
                "test_policy": "No test embeddings or test label lookup until all8 validation metrics and immutable selection.json exist",
                "reference_policy": "Reuse only hash-bound completed v1 GPU clinical metrics with exact input/backend/protocol provenance",
                "legacy_precision": "This GPU1 FP32 run is distinct from prior CPU FP32 and training AMP clinical exports; no CPU embeddings or axes are reused",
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
              arm: verify_training(arm)["source_code_sha256"] for arm in ("v2",)}})
    progress("prepared", protocol_path=str(protocol_path), results_path=str(results), complete=False)
    return protocol


def verify_plan(report, results):
    from .scientific_plan import verify_scientific_plan
    scientific_plan = verify_scientific_plan()
    protocol = read(Path(report) / "protocol.json")
    content = {key: value for key, value in protocol.items() if key not in ("frozen_KST", "identity_sha256")}
    if binding(content) != protocol["identity_sha256"]:
        raise ValueError("Frozen diagnosis protocol content changed")
    if code_manifest() != protocol["source_sha256"]:
        raise ValueError("Diagnosis source changed after protocol freeze")
    if str(Path(results).resolve()) != protocol["result_directory"]:
        raise ValueError("Result directory differs from protocol")
    if scientific_plan["identity_sha256"] != protocol["scientific_plan_identity_sha256"]:
        raise ValueError("Pre-training scientific plan changed")
    backend = configure_gpu()
    if backend != protocol["backend"]:
        raise ValueError("Runtime backend differs from frozen protocol")
    for arm in ("v2",):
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
    package = "hjl_v2"
    importlib.import_module(package + ".bootstrap").activate_vendor()
    workflow = importlib.import_module(package + ".workflow")
    with np.load(directory / protocol["configuration"]["knowledge"], allow_pickle=False) as archive:
        knowledge = {key: archive[key] for key in archive.files}
    # Only original non-diagnosis condition vocabulary sizes are used here.
    # They must match training even if a category appears only in held-out rows.
    # The retained diagnosis array has fold0 masked during selection.
    data = SimpleNamespace(names=names, **{key: value for key, value in metadata.items() if key != "fold"})
    model = workflow.build_model(protocol["configuration"], knowledge, data, "cuda:0").float()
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
    """GPU comparisons recompute every train axis; CPU artifacts never enter."""
    return None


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
        x = torch.from_numpy(X[rows].toarray()).to(device="cuda:0", dtype=torch.float32)
        conditions = {key: torch.as_tensor(metadata[key][rows], device="cuda:0") for key in ("age", "sex", "region", "species", "dataset")}
        with torch.inference_mode():
            return model.embed(x, conditions, prior).detach().cpu().numpy().copy()

    if smoke_batches:
        # Warm up the real train path before the two timed FP32 batches.
        warmup = encode(cohort["train_rows"][:BATCH_SIZE])
        if warmup.shape != (BATCH_SIZE, 64) or warmup.dtype != np.float32 or not np.isfinite(warmup).all():
            raise ValueError("GPU warm-up did not return finite raw float32 embeddings")
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        smoke_started = time.monotonic()
        _, cursor = encode_resumable(encode, cohort["train_rows"], directory, "train", identity, progress,
                                     arm=arm, epoch=epoch, max_batches=smoke_batches)
        torch.cuda.synchronize()
        seconds = time.monotonic() - smoke_started
        measured = {"smoke_only": True, "physical_gpu_uuid": GPU_UUID,
            "epoch": epoch, "arm": arm, "completed_KST": now(),
            "cells": cursor["cells_completed"], "elapsed_seconds": seconds,
            "seconds_per_cell": seconds / max(1, cursor["cells_completed"]),
            "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(),
            "finite_float32_output_required": True, "warmup_batches": 1,
            "protocol_identity_sha256": protocol["identity_sha256"]}
        write(directory / "smoke_measurement.json", measured)
        progress("smoke_complete", arm=arm, epoch=epoch, complete=False, smoke_only=True,
                 smoke_cells=cursor["cells_completed"], ETA_seconds=None,
                 smoke_measurement=measured)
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
    rows = [row for row in epoch_records(report) if row["arm"] == "v2"]
    if sorted(row["epoch"] for row in rows) != list(range(1, 9)):
        raise ValueError("Selection requires exactly one completed validation result for each of v2 epochs1..8")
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
    candidate = next(row for row in protocol["checkpoints"]["v2"] if row["epoch"] == selected["selected_epoch"])
    path = Path(report) / "selection.json"
    best = Path(results) / "best_diagnosis.pt"
    selection = {**selected, "protocol_identity_sha256": protocol["identity_sha256"],
                 "checkpoint_path": candidate["path"], "checkpoint_sha256": candidate["sha256"],
                 "best_diagnosis_path": str(best), "validation_epoch_records_sha256": binding(rows),
                 "RNA_selected_checkpoint_path": str(arm_paths("v2")[1] / "best.pt"),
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
    from .scientific_plan import baseline_metrics
    import numpy as np
    report, results = Path(report), Path(results)
    protocol = read(report / "protocol.json")
    records = sorted([row for row in epoch_records(report) if row["arm"] == "v2"], key=lambda row: row["epoch"])
    selection = read(report / "selection.json") if (report / "selection.json").exists() else None
    lines = ["# HJL v2: D–G multi-positive 학습과 v1 비교", "",
        "v2는 v1의 projection-only prior·세포 인코더·데이터·8 epoch 예산을 유지하고 D–G 목적함수를 바꾼 실험이다. D→G query 하나당 3,000개 유전자 후보를 사용하며 실제 연결 유전자 전체에 합이 1인 균등 target을 준다. 질환별 CE를 동일 가중 평균한다. GG MAP 목적함수는 유지한다.", "",
        "DG_CL은 최적화에 사용하는 raw CE다. DG_KL은 CE에서 고정 target entropy를 뺀 값이며 두 값의 gradient는 같다. v1과 v2의 raw D–G 손실 숫자는 직접 비교하지 않는다.", "",
        "설명문이 없는 유전자의 초기 0 벡터에서 gradient가 과도하게 커지는 것을 막기 위해 D–G 정규화 분모에만 0.1 하한을 둔다. GG 정규화와 학습 파라미터 초기화는 유지한다. DG_KL이 정확히 0에 도달한다고 보장하지 않는다.", "",
        "체크포인트 선택은 validation ASD–Control donor macro AUROC 최대, 1e-12 이내 동률은 가장 이른 epoch다. AP는 보고만 하며 test는 선택 후 계산한다. RNA 복원 MSE 선택 best.pt는 별도 보관한다.", "",
        "이 test 집단의 v1 결과를 이전에 이미 확인했다. 따라서 이번 비교는 같은 test를 재사용한 후속 실험이며 독립적인 확증 평가가 아니다. Test 결과를 보고 선택 epoch를 바꾸지 않는다.", "",
        "순수 ASD/Control train 51명·37,328개 세포, validation 17명·13,057개 세포, test 17명·13,710개 세포를 사용한다. L2/3 IT·L4-5 IT·Pvalb 각각에서 train donor를 동일 가중한 ASD−Control 축을 적합하고, donor×유형당 최소 10개 세포를 요구한다. 세 유형 AUROC/AP를 동일 가중 평균한다.", "",
        "원래 age 정규화와 metadata 조건 토큰은 보존한다. Train-only 설명은 질환 축 적합에 해당하며 전체 입력 전처리가 train-only라는 뜻은 아니다.", "",
        "평가 환경은 GPU 1 RTX3090, GPU FP32, TF32·autocast off, batch8, CPU intra-op4/inter-op1, MHA fastpath off다. 모든 v2 train/validation/test 임베딩을 새로 계산한다. v1 기준값은 동일 GPU 환경의 완료 산출물·가중치·원본 행 번호·해시를 검증하여 참조한다.", "",
        f"과학적 계획 식별자: `{protocol['scientific_plan_identity_sha256']}`. 평가 식별자: `{protocol['identity_sha256']}`.", "",
        "| v2 Epoch | Validation donor macro AUROC | Validation donor macro AP |", "|---:|---:|---:|"]
    for epoch in range(1, 9):
        found = [row for row in records if row["epoch"] == epoch]
        if found:
            row = found[0]
            fmt = lambda x: f"{x:.6f}" if x is not None else "산출 불가"
            lines.append(f"| {epoch} | {fmt(row['validation_macro_AUROC'])} | {fmt(row['validation_macro_AP'])} |")
        else:
            lines.append(f"| {epoch} | 평가 대기 | 평가 대기 |")
    lines += ["", f"Validation 평가 완료: {len(records)}/8.", ""]
    if selection:
        lines += [f"진단 선택 epoch: **{selection['selected_epoch']}** (Validation AUROC **{selection['selected_validation_macro_AUROC']:.6f}**).", "",
            f"[진단 선택 체크포인트]({selection['best_diagnosis_path']}) · [원본 체크포인트]({selection['checkpoint_path']}). 선택 고정: {selection['frozen_KST']}.", ""]
    else:
        lines += ["8개 validation 평가가 모두 완료될 때까지 진단 선택을 확정하지 않는다.", ""]
    test_path = report / "test_comparison.json"
    if test_path.exists():
        tests = read(test_path)
        baselines = baseline_metrics()
        labels = {"v2_diagnosis_selected": "v2 진단 선택", "v2_RNA_selected": "v2 RNA 선택"}
        lines += ["| 모델 | Epoch | Validation AUROC | Validation AP | Test AUROC | Test AP |", "|---|---:|---:|---:|---:|---:|"]
        comparison = []
        for label, item in tests["models"].items():
            val = next(row for row in records if row["epoch"] == item["epoch"])
            row = {"model": label, "epoch": item["epoch"], "validation_AUROC": val["validation_macro_AUROC"],
                "validation_AP": val["validation_macro_AP"], "test_AUROC": item["test"]["macro_AUROC"], "test_AP": item["test"]["macro_AP"]}
            comparison.append(row)
            lines.append(f"| {labels[label]} | {row['epoch']} | {row['validation_AUROC']:.6f} | {row['validation_AP']:.6f} | {row['test_AUROC']:.6f} | {row['test_AP']:.6f} |")
        for row in baselines:
            comparison.append(row)
            lines.append(f"| {row['model']} | {row['epoch']} | {row['validation_AUROC']:.6f} | {row['validation_AP']:.6f} | {row['test_AUROC']:.6f} | {row['test_AP']:.6f} |")
        write(report / "comparison.json", {"complete": tests["complete"], "models": comparison,
            "scientific_plan_identity_sha256": protocol["scientific_plan_identity_sha256"], "test_used_for_checkpoint_selection": False})
        lines += ["", "단일 seed·단일 donor split의 결과다. 이 표만으로 성능 차이의 통계적 유의성이나 선택 기준의 일반적 우열을 주장하지 않는다.", ""]
    lines += [f"[학습 로그]({arm_paths('v2')[1] / 'steps.jsonl'}) · [과학적 계획]({report.parent / 'scientific_plan.json'}) · [평가 프로토콜]({report / 'protocol.json'}) · [선택 기록]({report / 'selection.json'}).", ""]
    (report / "report.md").write_text("\n".join(lines))
    if records:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for key, label, marker in (("validation_macro_AUROC", "Validation donor macro AUROC", "o"), ("validation_macro_AP", "Validation donor macro AP", "s")):
            ax.plot([row["epoch"] for row in records], [np.nan if row[key] is None else row[key] for row in records], marker=marker, label=label)
        if selection:
            ax.axvline(selection["selected_epoch"], color=".4", linestyle="--", label=f"Selected epoch {selection['selected_epoch']}")
        ax.set(xlabel="Saved training epoch", ylabel="Validation metric", xticks=range(1,9), ylim=(0,1), title="HJL v2: diagnosis checkpoint selection")
        ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(report / "validation_metrics.png", dpi=180); fig.savefig(report / "validation_metrics.pdf"); plt.close(fig)
    return {"completed_epochs": len(records), "selected_epoch": selection["selected_epoch"] if selection else None, "report": str(report / "report.md")}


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
    pairs = [("v2_diagnosis_selected", "v2", selection["selected_epoch"]), ("v2_RNA_selected", "v2", protocol["RNA_selection"]["epoch"])]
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
            validation_path = directory / "validation_metrics.json"
            if not axes_path.exists() or not validation_path.exists():
                raise ValueError("Test model lacks its independently completed GPU validation/train axis")
            validation = read(validation_path)
            if (validation["protocol_identity_sha256"] != protocol["identity_sha256"] or
                    validation["checkpoint_sha256"] != candidate["sha256"]):
                raise ValueError("GPU train axis belongs to a different protocol/checkpoint")
            for artifact, expected in validation["artifact_sha256"].items():
                if sha(directory / artifact) != expected:
                    raise ValueError("Completed GPU validation/train artifact changed")
            axes = np.load(axes_path, allow_pickle=False)

            def encode(selected):
                x = torch.from_numpy(X[selected].toarray()).to(device="cuda:0", dtype=torch.float32)
                conditions = {key: torch.as_tensor(metadata[key][selected], device="cuda:0") for key in ("age", "sex", "region", "species", "dataset")}
                with torch.inference_mode():
                    return model.embed(x, conditions, prior).detach().cpu().numpy().copy()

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
    actions = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "all", "test", "report", "status", "run-all"):
        actions.add_argument("--" + name, action="store_true")
    actions.add_argument("--epoch", type=int, choices=range(1,9))
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--smoke-batches", type=int)
    args = parser.parse_args(argv)
    if args.status:
        print(json.dumps(read(args.report_dir / "status.json") if (args.report_dir / "status.json").exists() else {"stage": "not_started"}, ensure_ascii=False, indent=2))
        return
    if args.smoke_batches is not None and (args.smoke_batches < 1 or args.epoch is None):
        parser.error("--smoke-batches requires --epoch and a positive count")
    with run_lock(args.report_dir):
        progress = Progress(args.report_dir)
        try:
            if args.prepare or args.run_all:
                prepare(args.report_dir, args.results_dir)
                if args.prepare:
                    return
            protocol = verify_plan(args.report_dir, args.results_dir)
            if args.report:
                print(json.dumps(write_report(args.report_dir, args.results_dir)))
                return
            if args.all or args.run_all:
                inputs = load_inputs()
                for epoch in range(1,9):
                    evaluate_epoch("v2", epoch, args.report_dir, args.results_dir, protocol, inputs, progress)
                    write_report(args.report_dir, args.results_dir)
                freeze_selection(args.report_dir, args.results_dir, protocol, progress)
                write_report(args.report_dir, args.results_dir)
                if not args.run_all:
                    progress("validation_complete", complete=False, validation_complete=True, selected_epoch=read(args.report_dir / "selection.json")["selected_epoch"])
            elif args.epoch:
                evaluate_epoch("v2", args.epoch, args.report_dir, args.results_dir, protocol, load_inputs(), progress, smoke_batches=args.smoke_batches)
                if not args.smoke_batches:
                    write_report(args.report_dir, args.results_dir)
            if args.test or args.run_all:
                evaluate_test(args.report_dir, args.results_dir, protocol, progress)
                rendered = write_report(args.report_dir, args.results_dir)
                progress("complete", complete=True, evaluation_complete=True, selected_epoch=read(args.report_dir / "selection.json")["selected_epoch"], report=rendered["report"], ETA_seconds=0)
        except BaseException as error:
            progress("failed", complete=False, error=repr(error), ETA_seconds=None)
            raise


if __name__ == "__main__":
    main()
