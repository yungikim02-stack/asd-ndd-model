"""iPSC-only HJL v2 training with a native supervised diagnosis head."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from scipy import sparse

from ipsc_model import build_model
from ipsc_evaluation import (ROOT, now, sha, read, write, binding, eligibility,
    diagnosis_weights, encode, donor_predictions, save_scored)


class Progress:
    def __init__(self, path):
        self.path = Path(path)
        previous = read(path) if self.path.exists() else {}
        self.value = {"complete": False, "pid": os.getpid(),
            "started_KST": previous.get("started_KST", now())}

    def __call__(self, stage, **facts):
        self.value.update(stage=stage, updated_KST=now(), **facts)
        write(self.path, self.value)
        print(json.dumps({"stage": stage, "time_KST": now(), **facts}, ensure_ascii=False, allow_nan=False), flush=True)


def configure(settings):
    uuid = settings["gpu_uuid"]
    if os.environ.get("CUDA_VISIBLE_DEVICES") != uuid or not torch.cuda.is_available():
        raise RuntimeError("Use the launcher with physical GPU1 selected by UUID")
    observed = subprocess.check_output(["nvidia-smi", "--id=" + uuid,
        "--query-gpu=uuid,memory.free,driver_version", "--format=csv,noheader,nounits"], text=True).strip().split(",")
    if observed[0].strip() != uuid or float(observed[1]) < 3000:
        raise RuntimeError("Configured GPU identity/free memory mismatch")
    torch.set_num_threads(int(settings.get("cpu_threads", 4)))
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(float(settings.get("gpu_memory_fraction", .3)), 0)
    seed = int(settings["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if os.nice(0) < 19:
        os.nice(19 - os.nice(0))
    return {"device": "cuda:0", "physical_gpu_index": int(settings["physical_gpu_index"]),
        "physical_gpu_uuid": uuid, "gpu_name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)), "driver": observed[2].strip(),
        "torch_version": str(torch.__version__), "numpy_version": np.__version__,
        "cuda_version": torch.version.cuda, "TF32": False, "mha_fastpath": False,
        "cpu_threads": torch.get_num_threads(), "cpu_interop_threads": 1,
        "training_autocast": "bfloat16" if torch.cuda.is_bf16_supported() else "float16",
        "evaluation_dtype": "float32", "evaluation_autocast": False,
        "fresh_initialization_seed": seed, "memory_fraction": settings.get("gpu_memory_fraction", .3)}


def paths(settings, smoke_steps=0):
    suffix = "_smoke" if smoke_steps else ""
    result = tuple((ROOT / (settings[key] + suffix)).resolve() for key in ("output", "report"))
    if any(not path.is_relative_to(ROOT) for path in result):
        raise ValueError("iPSC experiment outputs must remain inside the new experiment")
    return result


def load_inputs(settings, *, allow_test=False):
    if settings.get("reuse_brain_RNA") or settings.get("reuse_trained_HJL_weights"):
        raise ValueError("This run cannot consume brain RNA or fitted HJL weights")
    directory = ROOT / settings.get("data_dir", "data")
    if directory.resolve() != (ROOT / "data").resolve():
        raise ValueError("Training RNA must be the newly prepared iPSC-only cache")
    knowledge_path = ROOT / settings["knowledge"]
    if not knowledge_path.resolve().is_relative_to(ROOT / "assets"):
        raise ValueError("Knowledge must be the new experiment's external SCZ inputs")
    X = sparse.load_npz(directory / "expression.npz").tocsr()
    with np.load(directory / "metadata.npz", allow_pickle=False) as archive:
        metadata = {key: archive[key] for key in archive.files}
    names = read(directory / "names.json")
    with np.load(knowledge_path, allow_pickle=False) as archive:
        knowledge = {key: archive[key] for key in archive.files}
    if X.shape != (settings["source_expected_cells"], settings["n_genes"]):
        raise ValueError("Not all original iPSC cells and selected genes are present")
    if any(np.asarray(value).shape != (len(metadata["fold"]),) for value in metadata.values()):
        raise ValueError("iPSC metadata arrays must align one-to-one with source cells")
    if X.dtype != np.float32 or not np.isfinite(X.data).all() or (X.data < 0).any():
        raise ValueError("Prepared expression must be finite nonnegative float32 logCP10k")
    if read(directory / "genes.json") != knowledge["genes"].astype(str).tolist():
        raise ValueError("Knowledge gene order differs from iPSC RNA")
    if not allow_test:
        metadata["diagnosis"] = np.where(metadata["fold"] == 0, -1, metadata["diagnosis"])
    for key in ("donor", "split_group"):
        for value in np.unique(metadata[key]):
            if len(np.unique(metadata["fold"][metadata[key] == value])) != 1:
                raise ValueError(f"{key} leaks across splits")
    if [len(np.unique(metadata["donor"][metadata["fold"] == f])) for f in (2, 1, 0)] != [69, 21, 10]:
        raise ValueError("Existing iPSC69/21/10 donor split changed")
    return X, metadata, names, knowledge


def atomic_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    torch.save(value, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_copy(source, target):
    target = Path(target); temporary = target.with_name(target.name + ".partial")
    shutil.copyfile(source, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(target)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def journal(path, row):
    previous = [json.loads(line) for line in Path(path).read_text().splitlines() if line] if Path(path).exists() else []
    previous = [value for value in previous if value["epoch"] != row["epoch"]] + [row]
    previous.sort(key=lambda value: value["epoch"])
    temporary = Path(path).with_name(Path(path).name + ".partial")
    with temporary.open("w") as handle:
        for value in previous:
            handle.write(json.dumps(value, allow_nan=False) + "\n")
        handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def select_validation(rows, expected_epochs=8):
    if sorted(row["epoch"] for row in rows) != list(range(1, expected_epochs + 1)):
        raise ValueError("Every scheduled validation epoch is required before final selection")
    if any(row["validation"]["AUROC"] is None or not np.isfinite(row["validation"]["AUROC"]) for row in rows):
        raise ValueError("Undefined validation AUROC cannot select a checkpoint")
    best = max(row["validation"]["AUROC"] for row in rows)
    tied = [row for row in rows if best - row["validation"]["AUROC"] <= 1e-12]
    chosen = min(tied, key=lambda row: row["epoch"])
    return chosen, [row["epoch"] for row in tied]


def freeze_selection(output, report, protocol, expected_epochs=8):
    rows = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines() if line]
    chosen, ties = select_validation(rows, expected_epochs)
    for row in rows:
        if sha(row["checkpoint_path"]) != row["checkpoint_sha256"]:
            raise ValueError("A completed epoch checkpoint changed")
        validation = read(Path(row["validation_directory"]) / "completed.json")
        if validation["checkpoint_sha256"] != row["checkpoint_sha256"] or validation["validation"] != row["validation"]:
            raise ValueError("Validation completion differs from its epoch journal")
        for name, expected in validation["artifact_sha256"].items():
            if sha(Path(row["validation_directory"]) / name) != expected:
                raise ValueError("Completed validation artifacts changed")
    target = output / "best_diagnosis.pt"
    selection = {"selected_epoch": chosen["epoch"], "selected_step": chosen["step"],
        "validation_AUROC": chosen["validation"]["AUROC"], "validation_AP": chosen["validation"]["AP"],
        "tied_epochs": ties, "tie_tolerance": 1e-12, "AP_used_for_tie": False,
        "criterion": "maximum_validation_native_donor_SCZ_AUROC_earliest_epoch",
        "checkpoint_path": chosen["checkpoint_path"], "checkpoint_sha256": chosen["checkpoint_sha256"],
        "best_diagnosis_path": str(target), "protocol_identity_sha256": protocol["identity_sha256"],
        "scientific_plan_identity_sha256": protocol["scientific_plan_identity_sha256"],
        "validation_journal_sha256": sha(output / "epochs.jsonl"), "test_used_for_selection": False}
    path = report / "selection.json"
    if path.exists():
        previous = read(path)
        if any(previous.get(key) != value for key, value in selection.items()):
            raise ValueError("The immutable validation selection changed")
        if sha(target) != chosen["checkpoint_sha256"]:
            raise ValueError("The selected native classifier checkpoint changed")
        return previous
    if target.exists() and sha(target) != chosen["checkpoint_sha256"]:
        raise ValueError("A different selected checkpoint already exists")
    if not target.exists():
        atomic_copy(chosen["checkpoint_path"], target)
    selection["frozen_KST"] = now()
    write(path, selection)
    return selection


def _fit(settings, *, smoke_steps=0):
    output, report = paths(settings, smoke_steps)
    output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    progress = Progress(report / "status.json")
    backend = configure(settings)
    if smoke_steps:
        plan = {"identity_sha256": "isolated_smoke", "source_sha256": {}}
    else:
        from ipsc_protocol import verify_plan
        plan = verify_plan()
    source_files = list((ROOT / "src").glob("*.py")) + list((ROOT / "scripts").glob("*.py")) + [ROOT / "config.json"]
    from ipsc_model import source_dependencies
    source_files += source_dependencies()
    identity = {"configuration": settings, "scientific_plan_identity_sha256": plan["identity_sha256"],
        "source_sha256": {str(path): sha(path) for path in sorted(set(source_files)) if "monitor" not in path.name},
        "data_manifest_sha256": sha(ROOT / settings["data_manifest"]),
        "knowledge_sha256": sha(ROOT / settings["knowledge"]), "backend": backend,
        "smoke_steps": smoke_steps, "reuse_brain_RNA": False, "reuse_trained_HJL_weights": False}
    protocol = {"identity_sha256": binding(identity), **identity}
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and read(protocol_path) != protocol:
        raise ValueError("Resume protocol/code/input/backend changed")
    write(protocol_path, protocol); write(report / "gpu_runtime.json", backend)
    progress("loading_iPSC_only_data", scientific_plan_identity_sha256=plan["identity_sha256"])
    X, metadata, names, knowledge = load_inputs(settings)
    train_rows = np.flatnonzero(metadata["fold"] == 2)
    val_rows = np.flatnonzero(metadata["fold"] == 1)
    if smoke_steps:
        # A deterministic sample across the whole TRAIN cohort exercises the
        # native head, rather than a source-order prefix containing one bag.
        train_rows = np.sort(np.random.default_rng(settings["seed"]).permutation(train_rows)[
            :int(settings["batch_size"]) * smoke_steps])
        val_rows = val_rows[:int(settings["validation_batch_size"]) * 2]
    weights, weight_details = diagnosis_weights(metadata, settings.get("classification_min_cells", 3))
    np.save(output / "diagnosis_train_weights.npy", weights)
    write(report / "diagnosis_weighting.json", weight_details)
    model = build_model(settings, knowledge, metadata, "cuda:0")
    initial_diagnosis_head = model.diagnosis_head.weight.detach().cpu().clone()
    initial_no_text = model.prior.no_text.detach().clone()
    if not torch.isfinite(initial_no_text).all() or not bool(initial_no_text.norm() > 0):
        raise AssertionError("Fresh no-text vector must avoid zero-norm GG inputs")
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    batch_size = int(settings["batch_size"]); epochs = 1 if smoke_steps else int(settings["epochs"])
    per_epoch = math.ceil(len(train_rows) / batch_size); total_steps = per_epoch * epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, settings["learning_rate"],
        total_steps=max(20, total_steps), pct_start=.1)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    epoch_index = offset = step = 0
    last = output / "last.pt"
    if last.exists():
        resumed = torch.load(last, map_location="cuda:0", weights_only=False)
        if resumed["identity_sha256"] != protocol["identity_sha256"]:
            raise ValueError("Training checkpoint differs from the frozen protocol")
        model.load_state_dict(resumed["model"], strict=True)
        optimizer.load_state_dict(resumed["optimizer"]); scheduler.load_state_dict(resumed["scheduler"])
        scaler.load_state_dict(resumed["scaler"])
        epoch_index, offset, step = resumed["epoch_index"], resumed["batch_offset"], resumed["step"]
        restore_rng(resumed["rng"])
    write(report / "architecture.json", {"parameters": sum(p.numel() for p in model.parameters()),
        "genes": len(knowledge["genes"]), "disease_nodes": ["SCZ"],
        "gene_text_present": int(knowledge["gene_has_text"].sum()),
        "gene_text_missing": int((~knowledge["gene_has_text"].astype(bool)).sum()),
        "external_GG_pairs": len(model.graph_objective.gg_edge_records),
        "SCZ_DG_positive_genes": int(model.graph_objective.dg_positive_counts.sum()),
        "native_diagnosis_head": "trainable Linear64->2", "GNN_layers": 0,
        "metadata_tokens": ["age", "sex", "region", "species", "dataset"],
        "trainable_initialization": "fresh seeded parameters, no fitted HJL checkpoint",
        "fresh_no_text_std": settings.get("fresh_no_text_std", .02),
        "initial_no_text_norm": float(initial_no_text.norm()),
        "external_text_features": "frozen universal LangCell descriptions only",
        "training_cells": len(train_rows), "validation_cells": len(val_rows), "epochs": epochs,
        "total_updates": total_steps, "ambiguous_types": "RNA training only; diagnosis/CT supervised heads ignore them"})

    def checkpoint(next_epoch, next_offset):
        atomic_torch(last, {"identity_sha256": protocol["identity_sha256"],
            "scientific_plan_identity_sha256": plan["identity_sha256"], "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "epoch_index": next_epoch, "batch_offset": next_offset,
            "step": step, "rng": rng_state(), "updated_KST": now()})

    started = time.monotonic(); starting_step = step
    native_head_gradient_seen = False
    for current in range(epoch_index, epochs):
        model.train()
        order = np.random.default_rng(int(settings["seed"]) * 1000 + current).permutation(train_rows)
        progress("training", epoch=current + 1, epochs=epochs, step=step, total_steps=total_steps,
            batch=offset if current == epoch_index else 0, total_batches=per_epoch,
            train_cells=len(train_rows), all_source_cells=X.shape[0], smoke_only=bool(smoke_steps))
        for batch_number, start in enumerate(range(0, len(order), batch_size)):
            if current == epoch_index and batch_number < offset:
                continue
            selected_rows = np.sort(order[start:start + batch_size])
            x = torch.from_numpy(X[selected_rows].toarray()).to("cuda:0")
            cond = {key: torch.as_tensor(metadata[key][selected_rows], device="cuda:0")
                    for key in ("age", "sex", "region", "species", "dataset")}
            ct = torch.as_tensor(metadata["cell_type"][selected_rows], device="cuda:0")
            diagnosis = torch.as_tensor(metadata["diagnosis"][selected_rows], device="cuda:0")
            w = torch.as_tensor(weights[selected_rows], device="cuda:0")
            optimizer.zero_grad(set_to_none=True)
            mask = torch.rand(x.shape, device="cuda:0") < settings["mask_ratio"]
            if not mask.any():
                mask[0, 0] = True
            with torch.autocast("cuda", dtype=dtype):
                joint = model.prior.forward_joint()
                result = model(x, cond, mask, joint[:model.prior.n_genes])
                reconstruction = F.mse_loss(result["recon"][mask].float(), x[mask].float())
                known = ct >= 0
                cell_type = F.cross_entropy(result["logits"][known].float(), ct[known]) if known.any() else result["logits"].sum() * 0.
                selected = w > 0
                diagnosis_loss = (F.cross_entropy(result["diagnosis_logits"][selected].float(), diagnosis[selected], reduction="none") * w[selected]).sum() / len(x) if selected.any() else result["diagnosis_logits"].sum() * 0.
            with torch.autocast("cuda", enabled=False):
                graph = model.graph_objective(joint.float())
                objective = (reconstruction.float() + settings["celltype_weight"] * cell_type.float()
                    + settings["gg_weight"] * graph["gg_loss"] + settings["dg_weight"] * graph["dg_loss"]
                    + settings["diagnosis_weight"] * diagnosis_loss.float())
            if not torch.isfinite(objective):
                raise FloatingPointError("Nonfinite scratch training objective")
            scaler.scale(objective).backward(); scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite model gradient")
            head_gradients = [parameter.grad for parameter in model.diagnosis_head.parameters()
                              if parameter.grad is not None]
            head_gradient = float(torch.stack([value.norm() for value in head_gradients]).norm()) if head_gradients else 0.
            native_head_gradient_seen |= head_gradient > 0
            old_scale = scaler.get_scale(); scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            step += 1
            if step == 1 or step % settings["log_every_steps"] == 0:
                elapsed = time.monotonic() - started
                rate = elapsed / max(1, step - starting_step)
                row = {"epoch": current + 1, "step": step, "batch": batch_number + 1,
                    "total_steps": total_steps, "loss": float(objective.detach()),
                    "RNA_MSE": float(reconstruction.detach()), "celltype_CE": float(cell_type.detach()),
                    "diagnosis_CE": float(diagnosis_loss.detach()), "GG_CL": float(graph["gg_loss"].detach()),
                    "DG_CE": float(graph["dg_loss"].detach()), "DG_KL": float(graph["dg_kl"].detach()),
                    "DG_entropy": float(graph["dg_entropy"].detach()),
                    "MAP_direct_scale": float(model.graph_objective.logit_scale.detach()),
                    "gradient_norm_before_clip": float(norm), "learning_rate": optimizer.param_groups[0]["lr"],
                    "native_diagnosis_head_gradient_norm_after_clip": head_gradient,
                    "elapsed_seconds": elapsed, "seconds_per_step": rate,
                    "ETA_training_seconds": rate * (total_steps - step),
                    "peak_gpu_MiB": torch.cuda.max_memory_allocated() / 1024**2, "time_KST": now()}
                with (output / "steps.jsonl").open("a") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                progress("training", **row)
            if step == 1 or step % settings["checkpoint_every_steps"] == 0:
                checkpoint(current, batch_number + 1)
        # Commit training at the epoch boundary before validation so a reboot
        # resumes the immutable validation candidate without replaying updates.
        checkpoint(current, per_epoch)
        candidate = output / f"epoch_{current + 1:02d}.pt"
        if candidate.exists():
            previous = torch.load(candidate, map_location="cpu", weights_only=False)
            if previous["identity_sha256"] != protocol["identity_sha256"] or previous["step"] != step or previous["epoch"] != current + 1:
                raise ValueError("An existing epoch candidate has different identity")
            if any(not torch.equal(value.detach().cpu(), previous["model"][key]) for key, value in model.state_dict().items()):
                raise ValueError("A committed validation candidate differs from resumed weights")
        else:
            atomic_torch(candidate, {"identity_sha256": protocol["identity_sha256"],
                "scientific_plan_identity_sha256": plan["identity_sha256"], "epoch": current + 1,
                "step": step, "model": model.state_dict(), "updated_KST": now()})
        candidate_sha = sha(candidate)
        directory = output / "validation" / f"epoch_{current + 1:02d}"
        complete_path = directory / "completed.json"
        if complete_path.exists():
            completed = read(complete_path)
            if completed["checkpoint_sha256"] != candidate_sha:
                raise ValueError("Completed validation used different weights")
            for name, expected in completed["artifact_sha256"].items():
                if sha(directory / name) != expected:
                    raise ValueError("Completed validation artifact changed")
        else:
            progress("validation", epoch=current + 1, step=step, total_steps=total_steps)
            values, cursor = encode(model, X, metadata, val_rows, directory,
                {"protocol_identity_sha256": protocol["identity_sha256"], "checkpoint_sha256": candidate_sha,
                 "split": "val", "backend": backend},
                lambda stage, **facts: progress("validation_" + stage, epoch=current + 1, step=step, **facts),
                batch_size=settings["validation_batch_size"], masked_reconstruction=True,
                mask_ratio=settings["mask_ratio"])
            if smoke_steps:
                validation = {"AUROC": None, "AP": None, "smoke_only": True,
                    "RNA_MSE": cursor["reconstruction_sum_squared_error"] / cursor["reconstruction_masked_values"]}
            else:
                scored = donor_predictions(values, val_rows, metadata, names, model.diagnosis_head,
                    split=1, minimum_cells=settings["classification_min_cells"])
                save_scored(directory, scored)
                validation = {**scored["metrics"], "RNA_MSE": cursor["reconstruction_sum_squared_error"] / cursor["reconstruction_masked_values"]}
            artifacts = ["embeddings_FP32.npy", "rows.npy", "cursor.json"]
            if not smoke_steps:
                artifacts += ["donors.tsv", "groups.tsv", "times.tsv", "native_metrics.json"]
            completed = {"complete": True, "checkpoint_sha256": candidate_sha,
                "protocol_identity_sha256": protocol["identity_sha256"], "validation": validation,
                "artifact_sha256": {name: sha(directory / name) for name in artifacts}, "completed_KST": now()}
            write(complete_path, completed)
        record = {"epoch": current + 1, "step": step, "checkpoint_path": str(candidate),
            "checkpoint_sha256": candidate_sha, "validation_directory": str(directory),
            "validation": completed["validation"], "completed_KST": now()}
        journal(output / "epochs.jsonl", record)
        rows = [json.loads(line) for line in (output / "epochs.jsonl").read_text().splitlines() if line]
        best_rna = min(rows, key=lambda row: (row["validation"]["RNA_MSE"], row["epoch"]))
        rna_path = output / "best_RNA.pt"
        if not rna_path.exists() or sha(rna_path) != best_rna["checkpoint_sha256"]:
            atomic_copy(best_rna["checkpoint_path"], rna_path)
        checkpoint(current + 1, 0)
        progress("epoch_complete", epoch=current + 1, step=step, total_steps=total_steps,
            validation=completed["validation"], RNA_selected_epoch=best_rna["epoch"])
    if smoke_steps:
        head_delta = float((model.diagnosis_head.weight.detach().cpu() - initial_diagnosis_head).norm())
        if not native_head_gradient_seen and (output / "steps.jsonl").exists():
            native_head_gradient_seen = any(json.loads(line).get("native_diagnosis_head_gradient_norm_after_clip", 0) > 0
                for line in (output / "steps.jsonl").read_text().splitlines() if line)
        if not np.isfinite(head_delta) or head_delta <= 0 or not native_head_gradient_seen:
            raise AssertionError("The real-data smoke did not update the native diagnosis head")
        write(report / "smoke_verification.json", {"complete": True, "steps": step,
            "finite_losses_and_gradients": True, "native_head_trained": True,
            "native_head_weight_delta_L2": head_delta,
            "native_head_nonzero_diagnosis_gradient_seen": native_head_gradient_seen,
            "test_cells_embedded_or_scored": 0, "peak_gpu_MiB": torch.cuda.max_memory_allocated() / 1024**2})
        progress("smoke_complete", complete=True, step=step)
        return
    selection = freeze_selection(output, report, protocol, int(settings["epochs"]))
    write(output / "training_complete.json", {"complete": True, "epochs": epochs,
        "steps": step, "scientific_plan_identity_sha256": plan["identity_sha256"],
        "protocol_identity_sha256": protocol["identity_sha256"], "selected_epoch": selection["selected_epoch"],
        "selected_validation_AUROC": selection["validation_AUROC"], "test_scored": False,
        "completed_KST": now()})
    progress("training_complete_pending_test", complete=False, training_complete=True,
        step=step, total_steps=total_steps, selected_epoch=selection["selected_epoch"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    settings = read(args.config)
    output, report = paths(settings, args.smoke_steps)
    if args.status:
        print(json.dumps(read(report / "status.json") if (report / "status.json").exists() else {"stage": "not_started"}, indent=2)); return
    if args.smoke_steps < 0:
        parser.error("Smoke steps must be nonnegative")
    report.mkdir(parents=True, exist_ok=True)
    with (report / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            _fit(settings, smoke_steps=args.smoke_steps)
        except BaseException as error:
            progress = Progress(report / "status.json")
            progress("failed", complete=False, error=repr(error))
            raise


if __name__ == "__main__":
    main()
