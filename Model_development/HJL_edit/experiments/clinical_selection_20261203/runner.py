"""Controlled rerun: unchanged HJL v0 training; compare two validation selection policies."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

EXPERIMENT_ROOT = Path(__file__).resolve().parent
ROOT = EXPERIMENT_ROOT.parents[1] / "v0"
sys.path.insert(0, str(ROOT / "src"))
from hjl_edit.bootstrap import activate_vendor
from runtime_helpers import load_shared_data, clinical_selection, export_comparison


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def process_running(pid):
    try:
        state = Path(f"/proc/{int(pid)}/stat").read_text().split(") ", 1)[1].split()[0]
        return state != "Z"
    except (OSError, ValueError, IndexError):
        return False


class Progress:
    def __init__(self, report):
        self.report = report
        self.value = {"complete": False, "pid": os.getpid(), "started_KST": now()}

    def __call__(self, stage, **facts):
        self.value.update({"stage": stage, "updated_KST": now(), **facts})
        save_json(self.report / "status.json", self.value)
        print(json.dumps({"stage": stage, "time_KST": now(), **facts}, ensure_ascii=False), flush=True)


def load_data(settings, knowledge):
    import numpy as np
    import pandas as pd
    import data as original_data

    genes = [line.strip() for line in Path(settings["genes"]).read_text().splitlines() if line.strip()]
    if genes != knowledge["genes"].astype(str).tolist() or len(set(genes)) != len(genes):
        raise ValueError("Expression and knowledge gene orders differ")
    data = original_data.load_h5ad(settings["source_h5ad"], genes,
        case_label="ASD", control_label="Control", extra_labels=["Dup15q"],
        expr_npy=settings.get("expr_npy"))
    split = pd.read_csv(settings["source_split"], sep="\t", dtype=str)
    if split.donor.duplicated().any() or not set(split.split) <= {"train", "val", "test"}:
        raise ValueError("Invalid original donor split")
    by_donor = split.set_index("donor")["split"].to_dict()
    codes = {"test": 0, "val": 1, "train": 2}
    donor_fold = np.asarray([codes[by_donor[d]] for d in data.names["donor"]], dtype=np.int64)
    fold = donor_fold[data.donor]
    if not all((fold == i).any() for i in (0, 1, 2)):
        raise ValueError("All original donor partitions must be present")
    if not np.isfinite(data.X.data).all() or (data.X.data < 0).any():
        raise ValueError("Nonfinite or negative expression")
    return data, fold


def build_model(settings, knowledge, data, device):
    import numpy as np
    import torch
    from cell_encoder import CellModel
    from hjl_edit.model import JointDiseaseGenePrior, DiseaseGeneContrastiveLoss

    tensor = lambda name: torch.from_numpy(np.array(knowledge[name], copy=True))
    graph = {key: tensor(key) for key in ("src", "dst", "etype", "weight")}
    graph["n_rel"] = len(knowledge["rel_names"])
    prior = JointDiseaseGenePrior(tensor("gene_text"), tensor("gene_has_text"),
        tensor("disease_text"), graph, tensor("rel_text"), d=settings["d"],
        n_layers=settings["gnn_layers"], dropout=settings["dropout"])
    model = CellModel(prior, settings["backbone"], settings["d_z"],
        n_cell_types=int(data.cell_type.max()) + 1,
        n_region=int(data.region.max()) + 1, n_species=int(data.species.max()) + 1,
        n_dataset=int(data.dataset.max()) + 1, dropout=settings["dropout"])
    model.dg_objective = DiseaseGeneContrastiveLoss(
        tensor("dg_disease"), tensor("dg_gene"), tensor("dg_weight"),
        len(knowledge["genes"]), len(knowledge["disease_labels"]),
        tensor("rel_text")[-2], d=settings["d"], temperature=settings["dg_temperature"])
    return model.to(device)


def autocast_context(torch, device, dtype):
    return torch.autocast("cuda", dtype=dtype) if device.startswith("cuda") else nullcontext()


def atomic_checkpoint(torch, path, value):
    temporary = Path(path).with_name(Path(path).name + ".partial")
    torch.save(value, temporary)
    os.replace(temporary, path)


def rng_state(torch, np):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(torch, np, state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def evaluate(torch, model, data, rows, batch_size, device, dtype, mask_ratio):
    import losses as losses
    from data import batches

    model.eval()
    generator = torch.Generator(device=device).manual_seed(0)
    total_mse = correct = count = 0
    with torch.no_grad(), autocast_context(torch, device, dtype):
        prior = model.prior()
        for x, cond, labels in batches(data, rows, batch_size, device):
            mask = losses.make_mask(x, mask_ratio, generator)
            out = model(x, cond, mask, p=prior)
            total_mse += float(losses.masked_recon_loss(out["recon"], x, mask)) * len(x)
            correct += int((out["logits"].argmax(1) == labels["cell_type"]).sum())
            count += len(x)
    return {"reconstruction_MSE": total_mse / count, "celltype_accuracy": correct / count,
            "cells": count}


def train(root, settings, output, report, progress, *, smoke_steps=0):
    import numpy as np
    import torch
    activate_vendor()
    import losses as losses
    from data import batches

    device = "cuda:0"
    observed = subprocess.check_output(["nvidia-smi", "--id=0",
        "--query-gpu=uuid,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip().split(",")
    if observed[0].strip() != settings["gpu_uuid"] or float(observed[1]) < 9000:
        raise RuntimeError(f"GPU0 UUID or available memory mismatch: {observed}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != settings["gpu_uuid"] or not torch.cuda.is_available():
        raise RuntimeError("GPU UUID mask must select physical GPU0")
    torch.set_num_threads(settings["cpu_threads"])
    torch.cuda.set_per_process_memory_fraction(settings["gpu_memory_fraction"], 0)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    torch.cuda.manual_seed_all(settings["seed"])
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    save_json(report / "gpu_runtime.json", {"physical_gpu": 0, "uuid": observed[0].strip(),
        "initial_free_MiB": float(observed[1]), "initial_utilization": float(observed[2]),
        "memory_fraction_limit": settings["gpu_memory_fraction"], "amp_dtype": str(dtype),
        "existing_processes_modified": False, "torch_version": str(torch.__version__),
        "numpy_version": str(np.__version__), "python_version": sys.version})
    knowledge_path = resolve(root, settings["knowledge"])
    if not knowledge_path.is_file():
        raise FileNotFoundError(f"Run scripts/01_prepare.py first: {knowledge_path}")
    with np.load(knowledge_path, allow_pickle=False) as archive:
        knowledge = {name: archive[name] for name in archive.files}
    if knowledge["disease_labels"].astype(str).tolist() != settings["disease_nodes"]:
        raise ValueError("Disease vocabulary differs from configuration")
    source = Path(settings["source_h5ad"])
    scientific = list((root / "src/hjl_edit").glob("*.py"))
    scientific += list((root / "vendor").rglob("*.py"))
    identity = {"configuration": settings, "knowledge_sha256": sha(knowledge_path),
        "source_h5ad": {"path": str(source), "bytes": source.stat().st_size,
                         "mtime_ns": source.stat().st_mtime_ns},
        "source_split_sha256": sha(settings["source_split"]),
        "source_code_sha256": {str(p.relative_to(root)): sha(p) for p in sorted(scientific)},
        "smoke_steps": smoke_steps}
    identity["experiment_code_sha256"] = {p.name: sha(p) for p in sorted(EXPERIMENT_ROOT.glob("*.py"))}
    identity["original_config_sha256"] = sha(ROOT / "configs/v0_transformer_raw.json")
    binding = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    protocol = {"identity_sha256": binding, **identity}
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path)["identity_sha256"] != binding:
        raise ValueError("Code, data, or settings changed; choose a fresh output directory")
    save_json(protocol_path, protocol)
    progress("loading_original_v2_data", genes=len(knowledge["genes"]),
             disease_nodes=len(knowledge["disease_labels"]), DG_edges=len(knowledge["dg_gene"]))
    data, fold = load_shared_data(ROOT, settings, knowledge, progress)
    rows = {name: np.where(fold == code)[0] for name, code in (("train", 2), ("val", 1), ("test", 0))}
    if smoke_steps:
        rows["train"] = rows["train"][:settings["batch_size"] * smoke_steps]
        rows["val"] = rows["val"][:settings["batch_size"] * 2]
    partition = {name: {"cells": len(indices), "donors": len(np.unique(data.donor[indices]))}
                 for name, indices in rows.items()}
    mixed = []
    for donor in np.unique(data.donor):
        labels = np.unique(data.diagnosis[data.donor == donor])
        if len(labels) > 1:
            mixed.append({"donor": data.names["donor"][int(donor)], "diagnosis_codes": labels.tolist()})
    save_json(report / "data_manifest.json", {"cells": data.n, "genes": len(data.genes),
        "donors": len(data.names["donor"]), "partitions": partition, "names": data.names,
        "expression_mode": settings["expression_mode"], "original_donor_split_preserved": True,
        "original_cells_preserved": True, "mixed_diagnosis_donors": mixed,
        "diagnosis_used_as_input_or_loss": False,
        "validation_diagnosis_used_for_checkpoint_selection": True,
        "metadata_condition_tokens": settings["metadata_condition_tokens"],
        "age_scaling": "original HJL preprocessing; all retained input cells",
        "test_used_for_checkpoint_selection": False})
    model = build_model(settings, knowledge, data, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"])
    steps_per_epoch = math.ceil(len(rows["train"]) / settings["batch_size"])
    epochs = 1 if smoke_steps else settings["epochs"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, settings["learning_rate"],
        total_steps=max(steps_per_epoch * epochs, 20), pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    last_path, best_path = output / "last.pt", output / "best_recon.pt"
    clinical_path = output / "best_clinical.pt"
    best_clinical = -float("inf")
    (output / "checkpoints").mkdir(exist_ok=True)
    epoch = batch_offset = step = 0
    best = float("inf")
    if last_path.exists():
        # This is an experiment-local checkpoint written by this workflow.
        restored = torch.load(last_path, map_location=device, weights_only=False)
        if restored["identity_sha256"] != binding:
            raise ValueError("Checkpoint provenance mismatch")
        model.load_state_dict(restored["model"], strict=True)
        optimizer.load_state_dict(restored["optimizer"])
        scheduler.load_state_dict(restored["scheduler"])
        scaler.load_state_dict(restored["scaler"])
        epoch, batch_offset, step = restored["epoch"], restored["batch_offset"], restored["step"]
        best = restored["best_validation_recon"]
        best_clinical = restored["best_validation_clinical"]
        restore_rng(torch, np, restored["rng"])
    n_parameters = sum(value.numel() for value in model.parameters() if value.requires_grad)
    save_json(report / "architecture.json", {"base": "collaborator v2", "backbone": settings["backbone"],
        "prior": "joint LangCell text + typed RGCN", "parameters": n_parameters,
        "gene_nodes": len(data.genes), "disease_nodes": settings["disease_nodes"],
        "message_passing_relations": knowledge["rel_names"].astype(str).tolist(),
        "total_directed_message_edges": len(knowledge["src"]),
        "disease_gene_pairs": len(knowledge["dg_gene"]),
        "loss": "masked_reconstruction_MSE + celltype_CE + disease_gene_multi_positive_CL",
        "legacy_ASD_risk_anchor_replaced": True, "independent_gene_holdout_claimed": False})

    def checkpoint(next_epoch, next_batch):
        atomic_checkpoint(torch, last_path, {"identity_sha256": binding,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "epoch": next_epoch, "batch_offset": next_batch, "step": step,
            "best_validation_recon": best, "best_validation_clinical": best_clinical,
            "rng": rng_state(torch, np), "updated_KST": now()})

    progress("training", epoch=epoch + 1, epochs=epochs, step=step,
        total_steps=steps_per_epoch * epochs, partitions=partition, parameters=n_parameters,
        resumed=step > 0, amp_dtype=str(dtype))
    history = output / "steps.jsonl"
    epoch_log = output / "epochs.jsonl"
    started = time.monotonic()
    validation = None
    for current_epoch in range(epoch, epochs):
        model.train()
        for batch_number, (x, cond, labels) in enumerate(batches(data, rows["train"],
                settings["batch_size"], device, shuffle=True, seed=settings["seed"] * 1000 + current_epoch)):
            if current_epoch == epoch and batch_number < batch_offset:
                continue
            optimizer.zero_grad(set_to_none=True)
            mask = losses.make_mask(x, settings["mask_ratio"])
            with autocast_context(torch, device, dtype):
                joint = model.prior.forward_joint()
                out = model(x, cond, mask, p=joint[:len(data.genes)])
                reconstruction = losses.masked_recon_loss(out["recon"], x, mask)
                celltype = losses.cell_type_loss(out["logits"], labels["cell_type"])
                dg = model.dg_objective(joint)
                objective = reconstruction + settings["celltype_weight"] * celltype + settings["dg_weight"] * dg["loss"]
            if not bool(torch.isfinite(objective)):
                raise FloatingPointError("Nonfinite training objective")
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if dtype == torch.bfloat16 and not bool(torch.isfinite(norm)):
                raise FloatingPointError("Nonfinite model gradient")
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError("Nonfinite model gradient")
                scheduler.step()
            step += 1
            if step == 1 or step % settings["log_every_steps"] == 0:
                record = {"time_KST": now(), "epoch": current_epoch + 1,
                    "batch": batch_number + 1, "step": step, "loss": float(objective.detach()),
                    "reconstruction": float(reconstruction.detach()), "celltype_CE": float(celltype.detach()),
                    "DG_CL": float(dg["loss"].detach()), "valid_diseases": int(dg["valid_diseases"]),
                    "positive_cosine": float(dg["positive_mean_cosine"].detach()),
                    "negative_cosine": float(dg["negative_mean_cosine"].detach()),
                    "gradient_norm_before_clip": float(norm) if bool(torch.isfinite(norm)) else None,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "peak_gpu_MiB": torch.cuda.max_memory_allocated() / 1024 ** 2,
                    "elapsed_seconds": time.monotonic() - started}
                with history.open("a") as handle:
                    handle.write(json.dumps(record, allow_nan=False) + "\n")
                progress("training", **record)
            if step == 1 or step % settings["checkpoint_every_steps"] == 0:
                checkpoint(current_epoch, batch_number + 1)
        progress("validation", epoch=current_epoch + 1, step=step)
        validation = evaluate(torch, model, data, rows["val"], settings["batch_size"],
            device, dtype, settings["mask_ratio"])
        progress("clinical_validation", epoch=current_epoch + 1, step=step)
        clinical = clinical_selection(torch, np, model, data, fold, settings, device, dtype, progress)
        if not clinical["all_cell_types_valid"]:
            raise ValueError("Every prespecified cell type must have an evaluable validation AUROC")
        record = {"identity_sha256": binding, "model": model.state_dict(),
                  "epoch": current_epoch + 1, "step": step, "validation": validation,
                  "clinical": clinical, "updated_KST": now()}
        atomic_checkpoint(torch, output / "checkpoints" / f"epoch_{current_epoch + 1:03d}.pt", record)
        if validation["reconstruction_MSE"] < best:
            best = validation["reconstruction_MSE"]
            atomic_checkpoint(torch, best_path, record)
        if clinical["clinical_macro"] > best_clinical:
            best_clinical = clinical["clinical_macro"]
            atomic_checkpoint(torch, clinical_path, record)
        with epoch_log.open("a") as handle:
            handle.write(json.dumps({"epoch": current_epoch + 1, "step": step,
                "validation": validation, "clinical": clinical, "best_validation_recon": best,
                "best_validation_clinical": best_clinical, "time_KST": now()}) + "\n")
        checkpoint(current_epoch + 1, 0)
        progress("epoch_complete", epoch=current_epoch + 1, step=step, validation=validation,
                 clinical=clinical, best_validation_recon=best, best_validation_clinical=best_clinical)
    if smoke_steps:
        if validation is None:
            validation = torch.load(best_path, map_location="cpu", weights_only=False)["validation"]
        save_json(report / "smoke_verification.json", {"complete": True, "steps": step,
            "validation": validation, "finite_losses_and_gradients": True,
            "real_data": True, "peak_gpu_MiB": torch.cuda.max_memory_allocated() / 1024 ** 2})
        progress("smoke_complete", complete=True, step=step)
        return
    progress("selection_frozen", step=step, best_validation_recon=best,
             best_validation_clinical=best_clinical, test_used_for_checkpoint_selection=False)
    metrics = export_comparison(torch, np, model, data, fold, settings, output, report,
                                progress, device, dtype, binding, step)
    progress("complete", **metrics)



def execute(root, settings, *, smoke_steps=0):
    suffix = "_smoke" if smoke_steps else ""
    output = resolve(root, settings["output"] + suffix)
    report = resolve(root, settings["report"] + suffix)
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    with (report / "worker.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        progress = Progress(report)
        try:
            train(root, settings, output, report, progress, smoke_steps=smoke_steps)
        except BaseException as error:
            progress("failed", complete=False, error=repr(error))
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=EXPERIMENT_ROOT / "settings.json")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=0)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    settings = read_json(args.config)
    suffix = "_smoke" if args.smoke_steps else ""
    report = resolve(root, settings["report"] + suffix)
    if args.status:
        status = report / "status.json"
        value = read_json(status) if status.exists() else {"stage": "not_started"}
        value["process_running"] = process_running(value["pid"]) if "pid" in value else False
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return
    if args.detach:
        report.mkdir(parents=True, exist_ok=True)
        launch = report / "launch.json"
        if launch.exists() and process_running(read_json(launch)["pid"]):
            raise RuntimeError("This experiment already has a running worker")
        logs = resolve(root, settings["logs"] + suffix)
        logs.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(Path(__file__).resolve()),
            "--root", str(root), "--config", str(args.config.resolve())]
        if args.smoke_steps:
            command += ["--smoke-steps", str(args.smoke_steps)]
        with (logs / "train.log").open("a") as handle:
            child = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": settings["gpu_uuid"],
                     "OMP_NUM_THREADS": str(settings["cpu_threads"]),
                     "MKL_NUM_THREADS": str(settings["cpu_threads"]),
                     "OPENBLAS_NUM_THREADS": str(settings["cpu_threads"]), "PYTHONUNBUFFERED": "1"})
        save_json(launch, {"pid": child.pid, "started_KST": now(), "command": command,
            "log": str(logs / "train.log"), "survives_disconnect": True})
        print(json.dumps(read_json(launch), ensure_ascii=False, indent=2))
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = settings["gpu_uuid"]
    execute(root, settings, smoke_steps=args.smoke_steps)


if __name__ == "__main__":
    main()
