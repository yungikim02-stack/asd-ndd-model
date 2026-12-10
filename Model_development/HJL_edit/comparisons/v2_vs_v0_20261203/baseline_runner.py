#!/usr/bin/env python3
"""Matched retraining of the original collaborator v2 Transformer/both/ASD arm.

This file never edits the completed HJL v0 run. Original gene prior, cell
encoder, risk-gene split and AnchorLoss are imported from its frozen vendor.
Only the common training/evaluation policy is aligned with the HJL v0 run.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

COMPARISON = Path(__file__).resolve().parent
DEFAULT_ORIGINAL = COMPARISON.parents[1] / "v0"


def read_json(path):
    return json.loads(Path(path).read_text())


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def activate(settings):
    original = Path(settings.get("original_root", DEFAULT_ORIGINAL)).resolve()
    if str(original / "src") not in sys.path:
        sys.path.insert(0, str(original / "src"))
    from hjl_edit.bootstrap import activate_vendor
    activate_vendor()
    return original


def build_baseline_model(settings, knowledge, data, device="cpu"):
    """Construct the original v2 in its original order, without disease nodes."""
    activate(settings)
    import numpy as np
    import pandas as pd
    import torch
    from prior import GenePriorEncoder
    from cell_encoder import CellModel
    from anchor import AnchorLoss, gene_split

    genes = knowledge["genes"].astype(str).tolist()
    n_rel = 7
    original_types = knowledge["rel_names"][:n_rel].astype(str).tolist()
    if original_types != ["ppi", "tf_act", "tf_act_rev", "tf_rep", "tf_rep_rev", "tf_unk", "tf_unk_rev"]:
        raise ValueError("Original seven GG relation types changed")
    selected = knowledge["etype"] < n_rel
    graph = {name: torch.from_numpy(np.array(knowledge[name][selected], copy=True))
             for name in ("src", "dst", "etype", "weight")}
    graph["n_rel"] = n_rel
    if graph["src"].numel() and (graph["src"].max() >= len(genes) or graph["dst"].max() >= len(genes)):
        raise ValueError("A disease node leaked into the original v2 GG graph")
    prior = GenePriorEncoder(len(genes), settings["d"], "both",
        torch.from_numpy(np.array(knowledge["gene_text"], copy=True)),
        torch.from_numpy(np.array(knowledge["gene_has_text"], copy=True)), graph,
        torch.from_numpy(np.array(knowledge["rel_text"][:n_rel], copy=True)),
        n_layers=settings["gnn_layers"], dropout=settings["dropout"], seed=settings["seed"])
    model = CellModel(prior, settings["backbone"], settings["d_z"],
        n_cell_types=int(data.cell_type.max()) + 1,
        n_region=int(data.region.max()) + 1,
        n_species=int(data.species.max()) + 1,
        n_dataset=int(data.dataset.max()) + 1,
        dropout=settings["dropout"]).to(device)
    table = pd.read_csv(settings["genes_table"], sep="\t")
    positives, held_risk, negatives, held_pool = gene_split(genes, table, "risk")
    positives, held_risk, negatives, held_pool = (
        [int(index) for index in values] for values in (positives, held_risk, negatives, held_pool))
    with np.load(settings["anchor_emb"], allow_pickle=False) as archive:
        fixed_anchor = np.array(archive["emb"], dtype=np.float32, copy=True)
    if fixed_anchor.shape != (knowledge["gene_text"].shape[1],):
        raise ValueError("ASD anchor and gene text dimensions differ")
    model.anchor = AnchorLoss(fixed_anchor, settings["d"], positives, negatives,
        settings.get("anchor_temperature", .1)).to(device)
    details = {"gene_nodes": len(genes), "disease_nodes": [], "GG_edges": int(selected.sum()),
        "GG_relation_types": original_types, "DG_edges": 0,
        "anchor_positive_count": len(positives), "anchor_negative_count": len(negatives),
        "held_risk_count": len(held_risk), "held_negative_pool_count": len(held_pool),
        "anchor_positive_indices": positives, "anchor_negative_indices": negatives,
        "constructor_order": "original GenePriorEncoder -> CellModel -> AnchorLoss",
        "initialization_policy": "original seed initialization; no tensor copying from HJL v0"}
    return model, details


def assert_common_settings(settings, original):
    fields = ["source_h5ad", "source_split", "genes", "expr_npy", "expression_mode", "backbone", "prior",
        "seed", "epochs", "batch_size", "d", "d_z", "gnn_layers", "dropout", "learning_rate",
        "weight_decay", "mask_ratio", "celltype_weight", "metadata_condition_tokens", "checkpoint_selection"]
    for name in fields:
        if settings.get(name) != original.get(name):
            raise ValueError(f"Baseline setting differs from HJL v0: {name}")
    if settings["prior"] != "both" or settings["backbone"] != "transformer":
        raise ValueError("This comparison is the original v2 Transformer/both arm")
    if settings.get("anchor_weight", 1.) != 1. or settings.get("anchor_temperature", .1) != .1:
        raise ValueError("Original ASD anchor weight and temperature must be retained")


def load_matching_cache(original_root, original_config, settings, knowledge, progress, once=False):
    path = original_root / "monitor/metrics_worker.py"
    spec = importlib.util.spec_from_file_location("hjl_comparison_cache_reader", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_settings = read_json(original_config)
    assert_common_settings(settings, original_settings)
    return module.load_cached_data(original_root, original_settings, knowledge,
        lambda phase, **facts: progress("loading_original_v2_data", cache_phase=phase, **facts),
        config_path=original_config, once=once)


def execute(root, settings, config_path, smoke_steps=0):
    original_root = activate(settings)
    import numpy as np
    import pandas as pd
    import torch
    from data import batches
    import losses as losses
    from hjl_edit.workflow import Progress, save_json, sha, now, evaluate, autocast_context
    from hjl_edit.workflow import atomic_checkpoint, rng_state, restore_rng

    original_config = Path(settings.get("original_config", original_root / "configs/v0_transformer_raw.json")).resolve()
    original_settings = read_json(original_config)
    assert_common_settings(settings, original_settings)
    suffix = "_smoke" if smoke_steps else ""
    output = resolve(root, settings["output"] + suffix)
    report = resolve(root, settings["report"] + suffix)
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    with (report / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = Progress(report)
        try:
            torch.set_num_threads(settings["cpu_threads"])
            if not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES") != settings["gpu_uuid"]:
                raise RuntimeError("Baseline must run on the configured physical GPU0")
            gpu = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits"], text=True).strip().split(",")
            if gpu[0].strip() != settings["gpu_uuid"] or float(gpu[1]) < 9000:
                raise RuntimeError(f"GPU0 UUID or free memory mismatch: {gpu}")
            torch.cuda.set_per_process_memory_fraction(settings["gpu_memory_fraction"], 0)
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            save_json(report / "gpu_runtime.json", {"physical_gpu": 0, "gpu_uuid": settings["gpu_uuid"],
                "amp_dtype": str(dtype), "memory_fraction": settings["gpu_memory_fraction"],
                "torch_version": str(torch.__version__), "numpy_version": str(np.__version__), "python_version": sys.version,
                "other_processes_modified": False})
            knowledge_path = resolve(original_root, original_settings["knowledge"])
            with np.load(knowledge_path, allow_pickle=False) as source:
                knowledge = {name: source[name] for name in source.files}
            progress("loading_original_v2_data", gene_nodes=len(knowledge["genes"]), disease_nodes=0)
            data, fold = load_matching_cache(original_root, original_config, settings, knowledge, progress)
            selected_rows = {name: np.flatnonzero(fold == code) for name, code in (("train", 2), ("val", 1), ("test", 0))}
            if smoke_steps:
                selected_rows["train"] = selected_rows["train"][:settings["batch_size"] * smoke_steps]
                selected_rows["val"] = selected_rows["val"][:settings["batch_size"] * 2]
            partition = {name: {"cells": len(indices), "donors": len(np.unique(data.donor[indices]))}
                         for name, indices in selected_rows.items()}
            cache_manifest = original_root / "monitor/cache_eval/manifest.json"
            sources = [Path(__file__).resolve(), original_root / "src/hjl_edit/workflow.py",
                       original_root / "src/hjl_edit/bootstrap.py", original_root / "monitor/metrics_worker.py"]
            sources += sorted((original_root / "vendor/collaborator_v2/scripts/model").glob("*.py"))
            identity = {"configuration": settings, "original_configuration_sha256": sha(original_config),
                "knowledge_sha256": sha(knowledge_path), "cache_manifest_sha256": sha(cache_manifest),
                "source_h5ad": {"path": str(Path(settings["source_h5ad"])),
                    "bytes": Path(settings["source_h5ad"]).stat().st_size,
                    "mtime_ns": Path(settings["source_h5ad"]).stat().st_mtime_ns},
                "source_split_sha256": sha(settings["source_split"]),
                "anchor_sha256": sha(settings["anchor_emb"]), "genes_table_sha256": sha(settings["genes_table"]),
                "scientific_code_sha256": {str(path): sha(path) for path in sources}, "smoke_steps": smoke_steps}
            binding = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            protocol = {"identity_sha256": binding, **identity}
            if (output / "protocol.json").exists() and read_json(output / "protocol.json")["identity_sha256"] != binding:
                raise ValueError("Baseline code/data/config changed; select a new output directory")
            save_json(output / "protocol.json", protocol)
            save_json(report / "data_manifest.json", {"cells": data.n, "genes": len(data.genes),
                "donors": len(data.names["donor"]), "partitions": partition, "names": data.names,
                "original_row_order_preserved": True, "original_donor_split_preserved": True,
                "expression_mode": settings["expression_mode"], "data_cache": str(cache_manifest),
                "diagnosis_used_as_model_input_or_training_target": False,
                "metadata_condition_tokens": settings["metadata_condition_tokens"]})
            save_json(output / "genes.json", list(data.genes))
            random.seed(settings["seed"])
            np.random.seed(settings["seed"])
            torch.manual_seed(settings["seed"])
            torch.cuda.manual_seed_all(settings["seed"])
            model, architecture = build_baseline_model(settings, knowledge, data, "cuda:0")
            if architecture["anchor_positive_count"] != 113 or architecture["anchor_negative_count"] != 267:
                raise ValueError("Original v2 risk/control gene sets changed")
            architecture.update(parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                base="collaborator v2 original", backbone="transformer", prior="both",
                loss="masked_reconstruction_MSE + celltype_CE + original_ASD_risk_anchor_CL")
            save_json(report / "architecture.json", architecture)
            optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
            steps_per_epoch = math.ceil(len(selected_rows["train"]) / settings["batch_size"])
            epochs = 1 if smoke_steps else settings["epochs"]
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, settings["learning_rate"],
                total_steps=max(steps_per_epoch * epochs, 20), pct_start=.1)
            scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
            epoch = batch_offset = step = 0
            best = float("inf")
            last_path, best_path = output / "last.pt", output / "best.pt"
            if last_path.exists():
                # Only this experiment's self-authored checkpoint is loaded.
                checkpoint = torch.load(last_path, map_location="cuda:0", weights_only=False)
                if checkpoint["identity_sha256"] != binding:
                    raise ValueError("Baseline checkpoint protocol mismatch")
                model.load_state_dict(checkpoint["model"], strict=True)
                optimizer.load_state_dict(checkpoint["optimizer"])
                scheduler.load_state_dict(checkpoint["scheduler"])
                scaler.load_state_dict(checkpoint["scaler"])
                epoch, batch_offset, step = checkpoint["epoch"], checkpoint["batch_offset"], checkpoint["step"]
                best = checkpoint["best_validation_recon"]
                restore_rng(torch, np, checkpoint["rng"])

            def save_checkpoint(next_epoch, next_batch):
                atomic_checkpoint(torch, last_path, {"identity_sha256": binding, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": next_epoch, "batch_offset": next_batch, "step": step,
                    "best_validation_recon": best, "rng": rng_state(torch, np), "updated_KST": now()})

            start = time.monotonic()
            progress("training", epoch=epoch + 1, epochs=epochs, step=step,
                total_steps=steps_per_epoch * epochs, partitions=partition, resumed=step > 0,
                parameters=architecture["parameters"], amp_dtype=str(dtype))
            validation = None
            for current_epoch in range(epoch, epochs):
                model.train()
                for batch_number, (x, cond, labels) in enumerate(batches(data, selected_rows["train"],
                        settings["batch_size"], "cuda:0", shuffle=True, seed=settings["seed"] * 1000 + current_epoch)):
                    if current_epoch == epoch and batch_number < batch_offset:
                        continue
                    optimizer.zero_grad(set_to_none=True)
                    mask = losses.make_mask(x, settings["mask_ratio"])
                    with autocast_context(torch, "cuda:0", dtype):
                        out = model(x, cond, mask)
                    # Original v2 applies autocast only to the cell forward.
                    # Keep the fixed-anchor projection and InfoNCE in FP32,
                    # matching both the original script and HJL v0's FP32 DG loss.
                    reconstruction = losses.masked_recon_loss(out["recon"], x, mask)
                    celltype = losses.cell_type_loss(out["logits"], labels["cell_type"])
                    anchor = model.anchor(out["p"].float())
                    objective = reconstruction + settings["celltype_weight"] * celltype + settings.get("anchor_weight", 1.) * anchor
                    if not bool(torch.isfinite(objective)):
                        raise FloatingPointError("Nonfinite baseline objective")
                    scaler.scale(objective).backward()
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    if dtype == torch.bfloat16 and not bool(torch.isfinite(norm)):
                        raise FloatingPointError("Nonfinite baseline gradient")
                    old_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= old_scale:
                        if not bool(torch.isfinite(norm)):
                            raise FloatingPointError("Nonfinite baseline gradient")
                        scheduler.step()
                    step += 1
                    if step == 1 or step % settings["log_every_steps"] == 0:
                        with torch.no_grad():
                            similarities = model.anchor.sims(out["p"])
                            pidx = architecture["anchor_positive_indices"]
                            nidx = architecture["anchor_negative_indices"]
                        record = {"time_KST": now(), "epoch": current_epoch + 1, "batch": batch_number + 1,
                            "step": step, "loss": float(objective.detach()), "reconstruction": float(reconstruction.detach()),
                            "celltype_CE": float(celltype.detach()), "anchor_CL": float(anchor.detach()),
                            "anchor_positive_cosine": float(similarities[pidx].mean()),
                            "anchor_negative_cosine": float(similarities[nidx].mean()),
                            "gradient_norm_before_clip": float(norm) if bool(torch.isfinite(norm)) else None,
                            "learning_rate": optimizer.param_groups[0]["lr"],
                            "peak_gpu_MiB": torch.cuda.max_memory_allocated() / 1024 ** 2,
                            "elapsed_seconds": time.monotonic() - start}
                        with (output / "steps.jsonl").open("a") as handle:
                            handle.write(json.dumps(record, allow_nan=False) + "\n")
                        progress("training", **record)
                    if step == 1 or step % settings["checkpoint_every_steps"] == 0:
                        save_checkpoint(current_epoch, batch_number + 1)
                progress("validation", epoch=current_epoch + 1, step=step)
                validation = evaluate(torch, model, data, selected_rows["val"], settings["batch_size"],
                    "cuda:0", dtype, settings["mask_ratio"])
                if validation["reconstruction_MSE"] < best:
                    best = validation["reconstruction_MSE"]
                    atomic_checkpoint(torch, best_path, {"identity_sha256": binding, "model": model.state_dict(),
                        "epoch": current_epoch + 1, "step": step, "validation": validation, "updated_KST": now()})
                with (output / "epochs.jsonl").open("a") as handle:
                    handle.write(json.dumps({"epoch": current_epoch + 1, "step": step, "validation": validation,
                        "best_validation_recon": best, "time_KST": now()}) + "\n")
                save_checkpoint(current_epoch + 1, 0)
                progress("epoch_complete", epoch=current_epoch + 1, step=step,
                    validation=validation, best_validation_recon=best)
            if smoke_steps:
                if validation is None:
                    validation = torch.load(best_path, map_location="cpu", weights_only=False)["validation"]
                save_json(report / "smoke_verification.json", {"complete": True, "steps": step,
                    "validation": validation, "finite_losses_and_gradients": True,
                    "real_data": True, "peak_gpu_MiB": torch.cuda.max_memory_allocated() / 1024 ** 2})
                progress("smoke_complete", complete=True, step=step)
                return
            progress("exporting_best_model", step=step)
            selected = torch.load(best_path, map_location="cuda:0", weights_only=False)
            model.load_state_dict(selected["model"], strict=True)
            model.eval()
            with torch.no_grad(), autocast_context(torch, "cuda:0", dtype):
                gene_embeddings = model.prior()
                np.save(output / "gene_embeddings.npy", gene_embeddings.float().cpu().numpy())
                embedding = np.lib.format.open_memmap(output / "embeddings.npy", mode="w+", dtype="float32",
                    shape=(data.n, settings["d_z"]))
                for x, cond, labels in batches(data, np.arange(data.n), settings["batch_size"], "cuda:0"):
                    embedding[labels["index"]] = model.embed(x, cond, gene_embeddings).float().cpu().numpy()
                embedding.flush()
            pd.DataFrame({"cell_type": data.cell_type, "donor": data.donor, "diagnosis": data.diagnosis,
                "fold": fold, "dataset": data.dataset}).to_csv(output / "obs.tsv", sep="\t", index=False)
            test = evaluate(torch, model, data, selected_rows["test"], settings["batch_size"], "cuda:0", dtype, settings["mask_ratio"])
            metrics = {"complete": True, "selected_epoch": selected["epoch"], "selected_step": selected["step"],
                "validation": selected["validation"], "test": test, "total_training_steps": step,
                "cells": data.n, "genes": len(data.genes), "updated_KST": now()}
            save_json(output / "metrics.json", metrics)
            progress("complete", **metrics)
        except BaseException as error:
            progress("failed", complete=False, error=repr(error))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=COMPARISON)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args(argv)
    root, config = args.root.resolve(), args.config.resolve()
    settings = read_json(config)
    original = activate(settings)
    from hjl_edit.workflow import process_running, save_json, now
    suffix = "_smoke" if args.smoke_steps else ""
    report = resolve(root, settings["report"] + suffix)
    if args.status:
        value = read_json(report / "status.json") if (report / "status.json").exists() else {"stage": "not_started"}
        value["process_running"] = process_running(value["pid"]) if "pid" in value else False
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    if args.detach:
        report.mkdir(parents=True, exist_ok=True)
        launch = report / "launch.json"
        if launch.exists() and process_running(read_json(launch)["pid"]):
            raise RuntimeError("The baseline worker is already running")
        logs = resolve(root, settings["logs"] + suffix)
        logs.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root), "--config", str(config)]
        if args.smoke_steps:
            command += ["--smoke-steps", str(args.smoke_steps)]
        with (logs / "train.log").open("a") as handle:
            child = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=handle,
                stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": settings["gpu_uuid"],
                     "OMP_NUM_THREADS": str(settings["cpu_threads"]), "MKL_NUM_THREADS": str(settings["cpu_threads"]),
                     "OPENBLAS_NUM_THREADS": str(settings["cpu_threads"]), "PYTHONUNBUFFERED": "1"})
        save_json(launch, {"pid": child.pid, "started_KST": now(), "command": command,
            "log": str(logs / "train.log"), "survives_disconnect": True})
        print(json.dumps(read_json(launch), ensure_ascii=False, indent=2))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = settings["gpu_uuid"]
    execute(root, settings, config, args.smoke_steps)


if __name__ == "__main__":
    main()
