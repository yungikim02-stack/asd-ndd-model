#!/usr/bin/env python3
"""Train/export official SysVI on the full master with bounded-memory input.

Only a small representative AnnData is registered to initialise/save SysVI.
Training uses every non-validation row of the disk-backed input in every epoch;
that reference AnnData is never substituted for the complete training pool.
The official SysVAE.forward/loss is used unchanged. Raw counts are not decoded
or overwritten: the supported integrated result is a latent posterior mean.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from zoneinfo import ZoneInfo


NAME = "sysvi_full_master_20261202"


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False, default=str)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "inode": stat.st_ino}


def training_settings(config):
    default = {"seed": 0, "max_epochs": 20, "batch_size": 512,
        "n_latent": 30, "n_hidden": 256, "n_layers": 2,
        "dropout_rate": .1, "prior": "vamp", "n_prior_components": 75,
        "learning_rate": 1e-3, "weight_decay": 1e-6, "adam_eps": .01,
        "cycle_weight": 5., "kl_weight": 1., "reconstruction_weight": 1.,
        "block_rows": 8192, "blocks_per_buffer": 8,
        "checkpoint_every_steps": 1000, "validation_every_steps": 5000,
        "log_every_steps": 100, "export_batch_size": 1024,
        "export_checkpoint_batches": 128, "torch_threads": 4,
        "gradient_clip_norm": 10.}
    default.update(config.get("training", {}))
    for key in ["max_epochs", "batch_size", "n_latent", "n_hidden", "n_layers",
                "n_prior_components", "block_rows", "blocks_per_buffer",
                "checkpoint_every_steps", "validation_every_steps", "export_batch_size"]:
        require(isinstance(default[key], int) and default[key] > 0, f"Invalid {key}")
    require(default["batch_size"] >= 2, "Cycle consistency needs at least two rows per batch")
    require(default["prior"] == "vamp", "This full-master protocol uses VampPrior")
    return default


def input_paths(config, out):
    values = config.get("prepared_inputs", {})
    return {key: Path(values.get(key, Path(out) / filename)) for key, filename in {
        "expression": "model_input.npy", "batches": "batch_codes.npy",
        "categories": "batch_categories.json", "genes": "genes.tsv",
        "initialization_rows": "init_rows.npy", "validation_rows": "validation_rows.npy"}.items()}


def batch_slices(length, batch_size):
    """Do not drop the tail; merge a singleton into the preceding batch."""
    require(length >= 2 and batch_size >= 2, "At least two rows required")
    start = 0
    while start < length:
        stop = min(length, start + batch_size)
        if length - stop == 1:
            stop = length
        yield start, stop
        start = stop


def epoch_groups(n_rows, settings, epoch):
    """Deterministic permutation of contiguous blocks, independent of resume."""
    import numpy as np
    blocks = math.ceil(n_rows / settings["block_rows"])
    rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], epoch, 541]))
    order = rng.permutation(blocks)
    count = settings["blocks_per_buffer"]
    for group, start in enumerate(range(0, len(order), count)):
        yield group, [(int(b) * settings["block_rows"], min(n_rows, (int(b) + 1) * settings["block_rows"]))
                       for b in order[start:start + count]]


def buffer_rows(blocks, train_mask, settings, epoch, group):
    import numpy as np
    rows = np.concatenate([np.arange(start, stop, dtype=np.int64) for start, stop in blocks])
    keep = train_mask[rows]
    positions = np.flatnonzero(keep)
    rng = np.random.default_rng(np.random.SeedSequence([settings["seed"], epoch, group, 1147]))
    return rows, positions[rng.permutation(len(positions))]


def load_inputs(config, out):
    import numpy as np
    import pandas as pd
    paths = input_paths(config, out)
    if config.get("name") == NAME:
        preparation = Path(out) / "preparation_manifest.json"
        require(preparation.is_file() and read(preparation).get("complete") is True,
                "The full input cache must be completely prepared before training/export")
    expression = np.load(paths["expression"], mmap_mode="r", allow_pickle=False)
    batches = np.load(paths["batches"], mmap_mode="r", allow_pickle=False)
    categories = read(paths["categories"])
    if isinstance(categories, dict):
        categories = categories.get("categories", categories.get("batch_categories"))
    require(isinstance(categories, list) and len(categories) >= 2 and len(set(categories)) == len(categories),
            "Need at least two unique registered batch categories")
    genes_frame = pd.read_csv(paths["genes"], sep="\t", keep_default_na=False)
    require("gene_id" in genes_frame, "genes.tsv needs a gene_id column")
    genes = genes_frame.gene_id.astype(str).tolist()
    init = np.load(paths["initialization_rows"], allow_pickle=False).astype(np.int64)
    validation = np.load(paths["validation_rows"], allow_pickle=False).astype(np.int64)
    require(expression.ndim == 2 and expression.dtype == np.float32, "Input cache must be float32 [cells, genes]")
    n, g = expression.shape
    if config.get("name") == NAME:
        require((n, g) == (20_610_023, 3000) and len(categories) == 75,
                "The production worker must retain all master cells and 75 batches")
    require(batches.shape == (n,) and np.issubdtype(batches.dtype, np.integer), "One integer batch code per cell")
    require(len(genes) == g and len(set(genes)) == g, "Gene order must be unique and match input")
    require(np.all((batches >= 0) & (batches < len(categories))), "Unknown batch code")
    for label, rows in [("initialization", init), ("validation", validation)]:
        require(rows.ndim == 1 and len(rows) >= 2 and len(np.unique(rows)) == len(rows), f"Invalid {label} rows")
        require(rows.min() >= 0 and rows.max() < n, f"Out-of-range {label} rows")
    require(np.all(validation[:-1] < validation[1:]), "Validation row IDs must be sorted")
    require(not np.intersect1d(init, validation).size,
            "VampPrior initialization must use training rows, not validation rows")
    require(set(np.unique(batches[init]).tolist()) == set(range(len(categories))),
            "Initialisation reference must cover every batch")
    train_mask = np.ones(n, dtype=bool)
    train_mask[validation] = False
    require(int(train_mask.sum()) >= 2, "Empty training pool")
    source = {key: identity(path) for key, path in paths.items()}
    for key in ["categories", "genes", "initialization_rows", "validation_rows"]:
        source[key]["sha256"] = sha(paths[key])
    return expression, batches, categories, genes, init, validation, train_mask, source


def initialize(config, out, inputs, settings):
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scvi
    from scvi.external import SysVI
    expression, batches, categories, genes, init, validation, train_mask, source = inputs
    require(len(init) >= settings["n_prior_components"], "Too few VampPrior initialisation rows")
    scvi.settings.seed = settings["seed"]
    reference = ad.AnnData(X=np.array(expression[init], dtype=np.float32, copy=True),
        obs=pd.DataFrame({"dataset": pd.Categorical.from_codes(np.asarray(batches[init], dtype=np.int64),
                            categories=categories)}, index=[f"master_row_{i}" for i in init]),
        var=pd.DataFrame(index=genes))
    require(np.isfinite(reference.X).all() and (reference.X >= 0).all(), "Invalid normalized initialisation input")
    SysVI.setup_anndata(reference, batch_key="dataset")
    # Explicit indices prevent randomly selecting a small set that misses batches.
    prior_indices = np.linspace(0, len(reference) - 1, settings["n_prior_components"], dtype=np.int64)
    model = SysVI(reference, prior="vamp", n_prior_components=settings["n_prior_components"],
        pseudoinputs_data_indices=prior_indices, n_latent=settings["n_latent"],
        n_hidden=settings["n_hidden"], n_layers=settings["n_layers"], dropout_rate=settings["dropout_rate"])
    ref_path = Path(out) / "initialization_reference.h5ad"
    if not ref_path.exists():
        reference.write_h5ad(ref_path, compression="lzf")
    return model


def tensor_batch(expression, batches, rows, device):
    import numpy as np
    import torch
    from scvi import REGISTRY_KEYS
    return {REGISTRY_KEYS.X_KEY: torch.as_tensor(np.array(expression[rows], dtype=np.float32, copy=True), device=device),
            REGISTRY_KEYS.BATCH_KEY: torch.as_tensor(np.array(batches[rows], dtype=np.int64, copy=True).reshape(-1, 1), device=device)}


def loss_kwargs(settings):
    return {"kl_weight": settings["kl_weight"], "reconstruction_weight": settings["reconstruction_weight"],
            "z_distance_cycle_weight": settings["cycle_weight"]}


def save_torch(path, value):
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def validate(model, expression, batches, rows, settings, device):
    """Fixed validation rows and common random numbers; never diagnosis labels."""
    import torch
    was_training = model.module.training
    model.module.eval()
    devices = [torch.device(device).index or 0] if torch.device(device).type == "cuda" else []
    total, cells = 0., 0
    try:
        with torch.random.fork_rng(devices=devices), torch.inference_mode():
            torch.manual_seed(settings["seed"] + 99173)
            if devices:
                torch.cuda.manual_seed_all(settings["seed"] + 99173)
            for a, b in batch_slices(len(rows), settings["batch_size"]):
                _, _, losses = model.module(tensor_batch(expression, batches, rows[a:b], device),
                                            loss_kwargs=loss_kwargs(settings))
                require(bool(torch.isfinite(losses.loss)), "Nonfinite validation loss")
                total += float(losses.loss) * (b - a)
                cells += b - a
    finally:
        model.module.train(was_training)
    return total / cells


def train(config, out, *, device="cuda:0", progress=None):
    import importlib.metadata
    import warnings
    import numpy as np
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    settings = training_settings(config)
    torch.set_num_threads(settings["torch_threads"])
    torch.set_float32_matmul_precision("high")
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if torch.device(device).type == "cuda":
        require(torch.cuda.is_available(), "CUDA is required for the full master")
        torch.cuda.manual_seed_all(settings["seed"])
    warnings.filterwarnings("error", message="Predicted mean contains nan or infinity values.*")
    inputs = load_inputs(config, out)
    expression, batches, categories, genes, init, validation, train_mask, source = inputs
    protocol = {"config": config, "training": settings, "inputs": source, "code_sha256": sha(__file__),
        "scvi_tools": importlib.metadata.version("scvi-tools"), "torch": torch.__version__,
        "official_module": "scvi.external.sysvi.SysVAE; unchanged forward/loss",
        "training_scope": "all master cells except frozen internal validation rows; complete per-epoch coverage",
        "model_reference_scope": "small initialization/registry reference only; not the training population",
        "labels_used": False, "kl_warmup": False, "batch_weighting": "natural full-cell frequencies"}
    binding = digest(protocol)
    identity_path = out / "training_protocol.json"
    if identity_path.exists():
        require(read(identity_path) == protocol, "Training inputs, code or configuration changed")
    else:
        save(identity_path, protocol)
    status_path = out / "training_status.json"
    def emit(stage, **detail):
        state = {"stage": stage, "complete": stage == "complete", "pid": os.getpid(),
                 "updated_KST": now(), "execution_binding": binding, **detail}
        save(status_path, state)
        print(json.dumps(state, ensure_ascii=False, default=str), flush=True)
        if progress is not None:
            progress(stage, **detail)
    marker = out / "training_manifest.json"
    if marker.exists() and read(marker).get("complete"):
        result = read(marker)
        require(result["execution_binding"] == binding, "Completed training belongs to another protocol")
        return result
    emit("initializing", cells=expression.shape[0], genes=expression.shape[1], batches=len(categories))
    model = initialize(config, out, inputs, settings)
    model.module.to(device)
    optimizer = torch.optim.Adam(model.module.parameters(), lr=settings["learning_rate"],
        eps=settings["adam_eps"], weight_decay=settings["weight_decay"])
    checkpoint = out / "last_training_state.pt"
    best_path = out / "best_training_state.pt"
    state = {"epoch": 0, "group_index": 0, "batch_index": 0, "step": 0,
             "cells_seen": 0, "cells_seen_this_epoch": 0, "best_validation_loss": None,
             "best_step": 0, "completed_epochs": 0}
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        require(saved["execution_binding"] == binding, "Checkpoint protocol mismatch")
        model.module.load_state_dict(saved["model_state"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state"])
        state.update(saved["state"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if torch.device(device).type == "cuda":
            torch.cuda.set_rng_state_all([x.cpu() for x in saved["cuda_rng"]])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
    started, initial_step = time.monotonic(), state["step"]
    initial_cells_seen = state["cells_seen"]
    n_train = int(train_mask.sum())
    def checkpoint_save():
        save_torch(checkpoint, {"execution_binding": binding, "state": dict(state),
            "model_state": model.module.state_dict(), "optimizer_state": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else [],
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state()})
    def validation_save():
        value = validate(model, expression, batches, validation, settings, device)
        improved = state["best_validation_loss"] is None or value < state["best_validation_loss"]
        if improved:
            state.update(best_validation_loss=value, best_step=state["step"])
            save_torch(best_path, {"execution_binding": binding, "state": dict(state),
                                  "model_state": model.module.state_dict()})
        with (out / "validation_history.jsonl").open("a") as handle:
            handle.write(json.dumps({"step": state["step"], "epoch": state["epoch"],
                "validation_loss": value, "selected": improved, "updated_KST": now()}) + "\n")
        emit("validation", validation_loss=value, selected=improved, **state)
    for epoch in range(state["epoch"], settings["max_epochs"]):
        state["epoch"] = epoch
        for group, blocks in epoch_groups(len(expression), settings, epoch):
            if group < state["group_index"]:
                continue
            emit("loading_training_buffer", buffer_group=group, epoch=epoch + 1, **{k:v for k,v in state.items() if k != "epoch"})
            row_ids, order = buffer_rows(blocks, train_mask, settings, epoch, group)
            # Read each on-disk block sequentially before mixing it with others.
            buffer_x = np.concatenate([np.asarray(expression[a:b]) for a, b in blocks], axis=0)
            buffer_b = np.asarray(batches[row_ids])
            require(len(order) >= 2, "Training buffer has fewer than two non-validation cells")
            skip_batches = state["batch_index"] if group == state["group_index"] else 0
            for batch_index, (a, b) in enumerate(batch_slices(len(order), settings["batch_size"])):
                if batch_index < skip_batches:
                    continue
                positions = order[a:b]
                from scvi import REGISTRY_KEYS
                tensors = {REGISTRY_KEYS.X_KEY: torch.as_tensor(buffer_x[positions], device=device),
                    REGISTRY_KEYS.BATCH_KEY: torch.as_tensor(np.array(buffer_b[positions], dtype=np.int64).reshape(-1, 1), device=device)}
                require(bool(torch.isfinite(tensors[REGISTRY_KEYS.X_KEY]).all()) and
                        bool((tensors[REGISTRY_KEYS.X_KEY] >= 0).all()), "Invalid training input")
                optimizer.zero_grad(set_to_none=True)
                model.module.train()
                _, _, losses = model.module(tensors, loss_kwargs=loss_kwargs(settings))
                require(bool(torch.isfinite(losses.loss)), "Nonfinite training loss")
                losses.loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.module.parameters(), settings["gradient_clip_norm"], error_if_nonfinite=True)
                optimizer.step()
                state.update(step=state["step"] + 1, cells_seen=state["cells_seen"] + b - a,
                    cells_seen_this_epoch=state["cells_seen_this_epoch"] + b - a,
                    group_index=group, batch_index=batch_index + 1)
                if state["step"] % settings["log_every_steps"] == 0:
                    record = {"step": state["step"], "epoch": epoch + 1,
                        "loss": float(losses.loss.detach()), "reconstruction_loss": float(losses.reconstruction_loss_sum.detach()) / (b - a),
                        "kl_loss": float(losses.kl_local_sum.detach()) / (b - a),
                        "cycle_loss": float(losses.extra_metrics["cycle_loss"].detach()),
                        "gradient_norm_before_clipping": float(norm), "cells_seen": state["cells_seen"], "updated_KST": now()}
                    with (out / "training_history.jsonl").open("a") as handle:
                        handle.write(json.dumps(record, allow_nan=False) + "\n")
                if state["step"] % settings["validation_every_steps"] == 0:
                    validation_save()
                if state["step"] % settings["checkpoint_every_steps"] == 0:
                    checkpoint_save()
                    elapsed = time.monotonic() - started
                    speed = (state["step"] - initial_step) / max(elapsed, 1e-6)
                    cell_rate = (state["cells_seen"] - initial_cells_seen) / max(elapsed, 1e-6)
                    remaining = max(0, n_train * settings["max_epochs"] - state["cells_seen"]) / max(cell_rate, 1e-6)
                    emit("training", elapsed_seconds_this_attempt=elapsed,
                         steps_per_second_this_attempt=speed,
                         cells_per_second_this_attempt=cell_rate,
                         remaining_seconds=remaining,
                         estimated_finish_KST=(datetime.now(ZoneInfo("Asia/Seoul")) + timedelta(seconds=remaining)).isoformat(timespec="seconds"),
                         ETA_basis="observed current-attempt full training-cell throughput, including buffer I/O and validation; export/evaluation not included",
                         **state)
            del buffer_x, buffer_b
            state.update(group_index=group + 1, batch_index=0)
        require(state["cells_seen_this_epoch"] == n_train, "An epoch omitted or duplicated training rows")
        validation_save()
        state.update(epoch=epoch + 1, group_index=0, batch_index=0,
                     completed_epochs=epoch + 1, cells_seen_this_epoch=0)
        checkpoint_save()
        emit("epoch_complete", **state)
    require(state["completed_epochs"] == settings["max_epochs"], "Incomplete epoch budget")
    best = torch.load(best_path, map_location=device, weights_only=False)
    require(best["execution_binding"] == binding, "Best checkpoint protocol mismatch")
    model.module.load_state_dict(best["model_state"], strict=True)
    model.module.eval()
    model.is_trained_ = True
    official_dir = out / "model"
    if official_dir.exists():
        require((official_dir / "model.pt").exists(), "Incomplete official model directory")
        # A completed official export may remain after interruption before the marker.
        from scvi.external import SysVI
        restored = SysVI.load(str(official_dir), adata=model.adata.copy(), accelerator="cpu")
        require(all(torch.equal(a.cpu(), restored.module.state_dict()[k].cpu())
                    for k, a in model.module.state_dict().items()), "Existing official model differs from selected checkpoint")
    else:
        model.save(str(official_dir), save_anndata=False)
    result = {"complete": True, "execution_binding": binding, "cells": len(expression),
        "model_genes": len(genes), "batches": len(categories), "training_cells": n_train,
        "validation_cells": len(validation), "complete_epochs": state["completed_epochs"],
        "training_cell_presentations": state["cells_seen"], "steps": state["step"],
        "selected_step": state["best_step"], "best_validation_loss": state["best_validation_loss"],
        "all_training_cells_seen_once_per_epoch": True, "diagnosis_labels_used": False,
        "official_model_path": str(official_dir), "official_model_sha256": sha(official_dir / "model.pt"),
        "initialization_reference_cells": len(init), "completed_KST": now()}
    require(state["cells_seen"] == n_train * settings["max_epochs"], "Full training coverage mismatch")
    save(marker, result)
    emit("complete", **{k:v for k,v in result.items() if k not in ["complete", "execution_binding"]})
    return result


def export(config, out, *, device="cuda:0", progress=None):
    import anndata as ad
    import numpy as np
    import torch
    from scvi.external import SysVI
    out = Path(out)
    settings = training_settings(config)
    torch.set_num_threads(settings["torch_threads"])
    torch.set_float32_matmul_precision("high")
    inputs = load_inputs(config, out)
    expression, batches, categories, genes, init, validation, train_mask, source = inputs
    manifest = read(out / "training_manifest.json")
    require(manifest.get("complete") is True, "Train before exporting")
    require(sha(out / "model/model.pt") == manifest["official_model_sha256"],
            "The saved official model changed after training")
    binding = manifest["execution_binding"]
    protocol = read(out / "training_protocol.json")
    require(protocol["inputs"] == source and protocol["config"] == config and protocol["code_sha256"] == sha(__file__),
            "Training inputs/config/code changed before export")
    marker = out / "latent_manifest.json"
    final = out / "embeddings.npy"
    if marker.exists() and read(marker).get("complete"):
        result = read(marker)
        require(result["execution_binding"] == binding and sha(final) == result["embeddings_sha256"], "Completed latent changed")
        return result
    reference = ad.read_h5ad(out / "initialization_reference.h5ad")
    model = SysVI.load(str(out / "model"), adata=reference, accelerator="cpu")
    model.module.to(device).eval()
    checkpoint = out / "latent_checkpoint.json"
    previous = read(checkpoint) if checkpoint.exists() else {}
    require(not previous or previous["execution_binding"] == binding, "Latent resume identity mismatch")
    start = previous.get("processed_cells", 0)
    temporary = out / "embeddings.npy.partial"
    already_exported = final.exists()
    require(not already_exported or start == len(expression),
            "An unbound or incomplete final latent file already exists")
    require(not start or temporary.exists() or already_exported, "Latent resume array missing")
    array = (None if already_exported else
        np.lib.format.open_memmap(temporary, mode="r+" if temporary.exists() else "w+", dtype=np.float32,
                                shape=(len(expression), settings["n_latent"])))
    batch_size = settings["export_batch_size"]
    probes = [(a, min(len(expression), a + batch_size)) for a in sorted({0,
              (len(expression) // 2 // batch_size) * batch_size,
              ((len(expression) - 1) // batch_size) * batch_size})]
    with torch.inference_mode():
        for a in range(start, len(expression), batch_size):
            b = min(len(expression), a + batch_size)
            tensors = tensor_batch(expression, batches, slice(a, b), device)
            result = model.module.inference(**model.module._get_inference_input(tensors))
            latent = result["qz"].loc.detach().cpu().numpy().astype(np.float32, copy=False)
            require(latent.shape == (b - a, settings["n_latent"]) and np.isfinite(latent).all(), "Invalid latent export")
            array[a:b] = latent
            if (b // batch_size) % settings["export_checkpoint_batches"] == 0 or b == len(expression):
                array.flush()
                save(checkpoint, {"execution_binding": binding, "processed_cells": b,
                                  "total_cells": len(expression), "updated_KST": now()})
                state = {"stage": "exporting", "processed_cells": b, "total_cells": len(expression), "updated_KST": now()}
                print(json.dumps(state), flush=True)
                if progress is not None:
                    progress("exporting", processed_cells=b, total_cells=len(expression))
    if not already_exported:
        array.flush()
        del array
        temporary.replace(final)
    # Repeat the identical full-sized batches with a fresh official model load.
    restored = SysVI.load(str(out / "model"), adata=ad.read_h5ad(out / "initialization_reference.h5ad"), accelerator="cpu")
    restored.module.to(device).eval()
    saved = np.load(final, mmap_mode="r", allow_pickle=False)
    require(saved.shape == (len(expression), settings["n_latent"]) and saved.dtype == np.float32,
            "Saved full-cell latent shape/dtype changed")
    checks = []
    with torch.inference_mode():
        for a, b in probes:
            tensors = tensor_batch(expression, batches, slice(a, b), device)
            actual = restored.module.inference(**restored.module._get_inference_input(tensors))["qz"].loc.cpu().numpy()
            error = float(np.max(np.abs(actual - saved[a:b])))
            require(np.array_equal(actual, saved[a:b]), "Official saved model did not exactly reproduce exported posterior means")
            checks.append({"start": a, "stop": b, "max_abs_error": error, "exact_equal": True})
    for a in range(0, len(saved), 65536):
        require(np.isfinite(saved[a:a + 65536]).all(), "Nonfinite saved full-cell latent")
    result = {"complete": True, "execution_binding": binding, "cells": len(expression),
        "shape": list(saved.shape), "dtype": str(saved.dtype), "embeddings": str(final),
        "embeddings_sha256": sha(final), "posterior": "mean", "batch_size": batch_size,
        "every_master_row_exported_in_original_order": True, "row_identity_source": protocol["inputs"],
        "official_model_reload_checks": checks, "source_counts_modified": False,
        "corrected_expression_exported": False, "completed_KST": now()}
    save(marker, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stage", choices=["train", "export", "all"], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lease-fd", type=int)
    args = parser.parse_args()
    config = read(args.config)
    if args.device.startswith("cuda"):
        lock = Path(config.get("gpu_lock", Path(__file__).resolve().parents[2] /
                         "Model_development/v0/reports/physical_gpu0_execution.lock"))
        require(args.lease_fd is not None and os.fstat(args.lease_fd).st_ino == lock.stat().st_ino,
                "Full-master GPU worker requires the inherited shared GPU0 lease")
    if args.stage in ["train", "all"]:
        train(config, args.out, device=args.device)
    if args.stage in ["export", "all"]:
        export(config, args.out, device=args.device)


if __name__ == "__main__":
    main()
