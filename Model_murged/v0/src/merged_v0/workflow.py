"""Reproducible, resumable first experiment for the merged model.

Only this experiment's directories are writable. Frozen E1 assets and source
counts are read-only. Validation, never test, selects model checkpoints.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("knowledge", "structure", "fusion", "fusion_aux")
PROBABILITIES = ("p_control", "p_asd", "p_dup15q")


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def paths(root, config):
    root = Path(root).resolve()
    result = {}
    for key in ("prepared", "output", "report", "logs"):
        p = Path(config[key])
        p = p.resolve() if p.is_absolute() else (root / p).resolve()
        if not p.is_relative_to(root) or p == root:
            raise ValueError(f"{key} must stay under the new v0 folder")
        p.mkdir(parents=True, exist_ok=True)
        result[key] = p
    return result


class Progress:
    def __init__(self, report, config):
        self.report, self.config = Path(report), config
        self.start = time.monotonic()
        self.completed, self.durations = 0, []

    def __call__(self, stage=None, **detail):
        if isinstance(stage, dict):
            detail = {**stage, **detail}
            stage = detail.pop("stage", "preparing")
        value = {"complete": stage == "complete", "stage": stage,
                 "updated_KST": now(), "pid": os.getpid(),
                 "completed_runs": self.completed,
                 "total_runs": len(self.config["arms"]) * len(self.config["seeds"]),
                 "elapsed_seconds": round(time.monotonic() - self.start, 2), **detail}
        if self.durations:
            remaining = (sum(self.durations) / len(self.durations) *
                         max(0, value["total_runs"] - self.completed))
            value.update(estimated_remaining_seconds=round(remaining),
                         ETA_basis="mean completed run duration; remaining structural preparation/report additional")
        save_json(self.report / "status.json", value)
        print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def process_record(pid):
    p = Path("/proc") / str(pid)
    try:
        stat = (p / "stat").read_text()
        return {"pid": int(pid), "starttime_ticks": stat[stat.rfind(")") + 2:].split()[19],
                "cmdline_sha256": hashlib.sha256((p / "cmdline").read_bytes()).hexdigest()}
    except FileNotFoundError:
        return None


def gpu_probe(config, own_pid=None, runner=None):
    """Coexist only with the explicitly identified existing low-memory job."""
    own_pid = os.getpid() if own_pid is None else own_pid
    run = (lambda args: subprocess.check_output(args, text=True, timeout=10)) if runner is None else runner
    try:
        rows = list(csv.reader(run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu",
                                    "--format=csv,noheader,nounits"]).splitlines()))
        row = next(r for r in rows if int(r[0].strip()) == config["physical_gpu"])
        if row[1].strip() != config["physical_gpu_uuid"]:
            raise ValueError("Physical GPU UUID differs")
        memory, free, utilization = map(float, row[2:])
        processes = list(csv.reader(run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                         "--format=csv,noheader"]).splitlines()))
        pids = sorted({int(r[0].strip()) for r in processes if len(r) == 2 and
                       r[1].strip() == config["physical_gpu_uuid"] and int(r[0]) != own_pid})
        allowed = config.get("allowed_external_process")
        unexpected = [p for p in pids if process_record(p) != allowed]
        ok = (not unexpected and memory <= config["gpu_max_external_memory_mib"] and
              free >= config["gpu_min_free_memory_mib"] and
              utilization <= config["gpu_max_initial_utilization"])
        return {"available": ok, "physical_gpu": config["physical_gpu"],
                "uuid": row[1].strip(), "external_pids": pids, "unexpected_pids": unexpected,
                "used_mib": memory, "free_mib": free, "utilization_percent": utilization}
    except Exception as error:
        return {"available": False, "reason": type(error).__name__, "detail": str(error)}


@contextmanager
def gpu_lease(config, progress):
    """Never stop another process or overwrite the existing shared lease."""
    p = Path(config["shared_gpu_lock"])
    p.parent.mkdir(parents=True, exist_ok=True)
    while True:
        observation = gpu_probe(config)
        if not observation["available"]:
            progress("waiting_gpu", observation=observation)
            time.sleep(min(30, config["gpu_poll_seconds"]))
            continue
        stream = p.open("a+")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            progress("waiting_gpu_lease")
            time.sleep(min(30, config["gpu_poll_seconds"]))
            continue
        time.sleep(min(30, config["gpu_confirm_seconds"]))
        confirmed = gpu_probe(config)
        if confirmed["available"]:
            break
        stream.close()
    try:
        progress("gpu_acquired", observation=confirmed,
                 memory_fraction=config["gpu_memory_fraction"])
        yield confirmed
    finally:
        stream.close()


def bind_experiment(root, config, prepared_manifest, folder):
    code = {str(p.relative_to(root)): sha(p) for p in sorted((root / "src").rglob("*.py"))}
    value = {"config": config, "scientific_code": code,
             "prepared_manifest_digest": digest(prepared_manifest)}
    binding = digest(value)
    p = folder / "experiment_identity.json"
    if p.exists() and read_json(p) != value:
        raise ValueError("Existing experiment config/source/data changed; use a new output name")
    if not p.exists():
        save_json(p, value)
    return binding


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def save_torch(path, value):
    import torch
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    torch.save(value, temporary)
    temporary.replace(path)


def tensor_rows(array, indices, device):
    import numpy as np
    import torch
    return torch.as_tensor(np.asarray(array[indices], dtype=np.float32).copy(), device=device)


def make_model(data, arm, device):
    import torch
    from .model import MergedModel
    return MergedModel(torch.as_tensor(data["gene_prior"]), torch.as_tensor(data["disease_prior"]),
                       int(data["metadata"].cell_type.max()) + 1, arm=arm).to(device)


def autocast(config, device):
    import torch
    return torch.autocast(device_type="cuda" if device.startswith("cuda") else "cpu",
                          dtype=torch.float16 if device.startswith("cuda") else torch.bfloat16,
                          enabled=bool(config.get("amp")) and device.startswith("cuda"))


def structural_pretrain(data, folder, config, seed, device, binding, progress):
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from .losses import masked_reconstruction_loss
    folder.mkdir(parents=True, exist_ok=True)
    state_path, final = folder / "last_state.pt", folder / "structure.pt"
    if final.exists():
        result = torch.load(final, map_location="cpu", weights_only=False)
        if result["binding"] != binding or result["seed"] != seed:
            raise ValueError("Structural checkpoint protocol differs")
        return result["state_dict"]
    set_seed(seed)
    model = make_model(data, "fusion", device)
    model.train()
    opt = torch.optim.AdamW(model.structure.parameters(), lr=config["structure_pretrain_lr"],
                            weight_decay=config["weight_decay"])
    scaler = torch.cuda.amp.GradScaler(enabled=device.startswith("cuda") and config.get("amp", False))
    tr = np.flatnonzero(data["metadata"].split.to_numpy() == "train")
    labels = data["metadata"].cell_type.to_numpy()
    generator = np.random.default_rng(seed + 101)
    history, start = [], 1
    if state_path.exists():
        saved = torch.load(state_path, map_location=device, weights_only=False)
        if saved["binding"] != binding:
            raise ValueError("Structural resume binding changed")
        model.structure.load_state_dict(saved["state_dict"])
        opt.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        generator.bit_generator.state = saved["sampler_rng"]
        restore_rng(saved["rng"])
        history, start = saved["history"], saved["step"] + 1
    for step in range(start, config["structure_pretrain_steps"] + 1):
        ids = generator.choice(tr, min(len(tr), config["structure_pretrain_batch_size"]), replace=False)
        x = tensor_rows(data["x"], ids, device)
        y = torch.as_tensor(labels[ids], device=device)
        mask = torch.rand(x.shape, device=device) < config["mask_ratio"]
        opt.zero_grad(set_to_none=True)
        with autocast(config, device):
            out = model.structure(x, mask)
        rec = masked_reconstruction_loss(out["recon"], x, mask)
        ct = F.cross_entropy(out["celltype_logits"].float(), y)
        loss = rec + config["celltype_weight"] * ct
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite structural pretraining loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.structure.parameters(), config["gradient_clip"])
        scaler.step(opt)
        scaler.update()
        history.append({"step": step, "loss": float(loss.detach()),
                        "reconstruction": float(rec.detach()), "celltype_ce": float(ct.detach())})
        if step == 1 or step % config["checkpoint_interval"] == 0 or step == config["structure_pretrain_steps"]:
            save_torch(state_path, {"binding": binding, "seed": seed, "step": step,
                       "state_dict": model.structure.state_dict(), "optimizer": opt.state_dict(),
                       "scaler": scaler.state_dict(), "sampler_rng": generator.bit_generator.state,
                       "rng": rng_state(), "history": history})
            pd.DataFrame(history).to_csv(folder / "training.tsv", sep="\t", index=False)
            progress("structure_pretraining", seed=seed, step=step,
                     target=config["structure_pretrain_steps"], loss=history[-1])
    state = {k: v.detach().cpu().clone() for k, v in model.structure.state_dict().items()}
    save_torch(final, {"binding": binding, "seed": seed, "state_dict": state,
                     "steps": config["structure_pretrain_steps"], "train_only": True})
    del opt, model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return state


def structure_cache(data, state, path, config, device, binding, seed, progress):
    import numpy as np
    import torch
    marker = path.with_suffix(".json")
    if path.exists() and marker.exists():
        m = read_json(marker)
        a = np.load(path, mmap_mode="r", allow_pickle=False)
        if m["binding"] == binding and a.shape == (len(data["metadata"]), 64) and sha(path) == m["sha256"]:
            return a
        raise ValueError("Structural cache changed")
    model = make_model(data, "fusion", device)
    model.structure.load_state_dict(state)
    model.eval()
    tmp = path.with_name(path.name + ".partial")
    result = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=(len(data["metadata"]), 64))
    with torch.no_grad():
        for start in range(0, len(result), config["inference_batch_size"]):
            ids = np.arange(start, min(len(result), start + config["inference_batch_size"]))
            with autocast(config, device):
                z = model.structure.encode(tensor_rows(data["x"], ids, device))
            result[ids] = z.float().cpu().numpy()
            if start % (config["inference_batch_size"] * 100) == 0:
                progress("caching_structure", seed=seed, cells=int(start), total=len(result))
    result.flush()
    del result, model
    tmp.replace(path)
    save_json(marker, {"binding": binding, "seed": seed, "sha256": sha(path), "shape": [len(data["metadata"]), 64]})
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.load(path, mmap_mode="r", allow_pickle=False)


class BagSampler:
    """CE covers all train donors; a separate paired batch supports SupCon."""
    def __init__(self, metadata, cells_per_bag, donors_per_class):
        import numpy as np
        self.meta = metadata
        self.cells, self.per_class = cells_per_bag, donors_per_class
        self.by_class, self.by_context = {}, {}
        train = metadata[metadata.split.eq("train")]
        for (dx, dn, ct, rg), group in train.groupby(["diagnosis", "donor", "cell_type", "region"], sort=True):
            indices = group.index.to_numpy(dtype=np.int64)
            self.by_class.setdefault(int(dx), {}).setdefault(int(dn), []).append(indices)
            self.by_context.setdefault((int(ct), int(rg)), {}).setdefault(int(dx), {})[int(dn)] = indices
        if set(self.by_class) != {0, 1, 2}:
            raise ValueError("All three diagnosis classes need training donors")
        self.contexts = [k for k, d in self.by_context.items() if sum(len(x) >= 2 for x in d.values()) >= 2]

    def _pack(self, groups, rng):
        import numpy as np
        chosen = [rng.choice(g, min(len(g), self.cells), replace=False) for g in groups]
        ids = np.concatenate(chosen)
        bag_index = np.concatenate([np.full(len(v), i, dtype=np.int64) for i, v in enumerate(chosen)])
        first = np.array([v[0] for v in chosen])
        labels = {key: self.meta.iloc[first][key].to_numpy(dtype=np.int64)
                  for key in ("diagnosis", "donor", "cell_type", "region")}
        return ids, bag_index, labels

    def classification(self, rng):
        groups = []
        for dx in sorted(self.by_class):
            values = self.by_class[dx]
            donors = rng.choice(sorted(values), self.per_class, replace=len(values) < self.per_class)
            for donor in donors:
                options = values[int(donor)]
                groups.append(options[int(rng.integers(len(options)))])
        return self._pack(groups, rng)

    def contrastive(self, rng):
        if not self.contexts:
            return None
        values = self.by_context[self.contexts[int(rng.integers(len(self.contexts)))]]
        groups = []
        for dx in sorted(values):
            donors = values[dx]
            if len(donors) < 2:
                continue
            for donor in rng.choice(sorted(donors), 2, replace=False):
                groups.append(donors[int(donor)])
        return self._pack(groups, rng)


def cell_features(model, data, ids, config, device, cache=None):
    import torch
    readout = tensor_rows(data["readout"], ids, device)
    with autocast(config, device):
        if cache is not None:
            z = tensor_rows(cache, ids, device)
        elif model.arm == "knowledge":
            z = torch.zeros((len(ids), 64), device=device)
        else:
            z = model.structure.encode(tensor_rows(data["x"], ids, device))
        return model.forward_features(readout, z)["cell_embedding"]


def classify_batch(model, data, sample, config, device, cache=None):
    import torch
    ids, bag_index, labels = sample
    cells = cell_features(model, data, ids, config, device, cache)
    with autocast(config, device):
        out = model.classify_bags(cells, torch.as_tensor(bag_index, device=device), len(labels["diagnosis"]))
    return out, {k: torch.as_tensor(v, device=device) for k, v in labels.items()}


def grouped_probabilities(model, embeddings, metadata, device, with_dataset=False):
    """Mean cell embeddings -> prototype logits -> group probabilities."""
    import numpy as np
    import torch
    columns = ["split", "donor_id", "diagnosis", "cell_type", "region"]
    if with_dataset:
        columns.append("dataset")
    keys = metadata[columns].copy()
    gids = keys.groupby(columns, sort=True, dropna=False).ngroup().to_numpy()
    n = int(gids.max()) + 1
    sums = np.zeros((n, embeddings.shape[1]), dtype=np.float64)
    np.add.at(sums, gids, embeddings)
    means = (sums / np.bincount(gids)[:, None]).astype(np.float32)
    representatives = keys.assign(_group=gids).drop_duplicates("_group").sort_values("_group").drop(columns="_group")
    probs = []
    with torch.no_grad():
        for start in range(0, n, 2048):
            logits = model.prototype_head(torch.as_tensor(means[start:start + 2048], device=device))
            probs.append(logits.float().softmax(-1).cpu().numpy())
    representatives = representatives.reset_index(drop=True)
    representatives[list(PROBABILITIES)] = np.concatenate(probs)
    return representatives


def macro_donor_class_ce(group_predictions):
    import numpy as np
    a = group_predictions.copy()
    probabilities = a[list(PROBABILITIES)].to_numpy()
    y = a.diagnosis.to_numpy(dtype=int)
    a["ce"] = -np.log(np.maximum(probabilities[np.arange(len(a)), y], 1e-12))
    donor = a.groupby(["diagnosis", "donor_id"]).ce.mean().reset_index()
    return float(donor.groupby("diagnosis").ce.mean().mean())


def donor_predictions(group_predictions, with_dataset=False):
    keys = ["split", "donor_id", "diagnosis"] + (["dataset"] if with_dataset else [])
    return group_predictions.groupby(keys, as_index=False, sort=True)[list(PROBABILITIES)].mean()


def validate(model, data, config, device, cache):
    import numpy as np
    import torch
    ids = np.flatnonzero(data["metadata"].split.to_numpy() == "val")
    model.eval()
    pieces = []
    batch = 4096 if cache is not None or model.arm == "knowledge" else config["inference_batch_size"]
    with torch.no_grad():
        for start in range(0, len(ids), batch):
            pieces.append(cell_features(model, data, ids[start:start + batch], config, device, cache).float().cpu().numpy())
    meta = data["metadata"].iloc[ids].reset_index(drop=True)
    group = grouped_probabilities(model, np.concatenate(pieces), meta, device)
    return macro_donor_class_ce(group)


def train_run(data, structural_state, cache, folder, config, arm, seed, device, binding, progress):
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from .losses import balanced_cross_entropy, donor_supervised_contrastive, masked_reconstruction_loss
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "training_complete.json"
    if marker.exists():
        m = read_json(marker)
        if m["binding"] != binding or m["arm"] != arm or m["seed"] != seed:
            raise ValueError("Completed run protocol differs")
        if sha(folder / "model.pt") != m["model_sha256"]:
            raise ValueError("Completed checkpoint changed")
        return m
    set_seed(seed + 17)
    model = make_model(data, arm, device)
    model.structure.load_state_dict(structural_state)
    sampler = BagSampler(data["metadata"], config["cells_per_bag"], config["donors_per_class"])
    best, history = float("inf"), []
    resume = None
    last = folder / "last_state.pt"
    if last.exists():
        resume = torch.load(last, map_location=device, weights_only=False)
        if resume["binding"] != binding or resume["arm"] != arm or resume["seed"] != seed:
            raise ValueError("Run resume binding differs")
        model.load_state_dict(resume["state_dict"])
        best, history = resume["best_val_ce"], resume["history"]
    for phase in ("head", "joint"):
        if resume is not None and resume["phase"] == "joint" and phase == "head":
            continue
        joint = phase == "joint" and arm != "knowledge"
        model.set_structure_trainable(joint)
        structure_ids = {id(v) for v in model.structure.parameters()}
        head = [v for v in model.parameters() if v.requires_grad and id(v) not in structure_ids]
        groups = [{"params": head, "lr": config["joint_head_lr"] if phase == "joint" else config["head_lr"]}]
        if joint:
            groups.append({"params": list(model.structure.parameters()), "lr": config["joint_structure_lr"]})
        opt = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
        scaler = torch.cuda.amp.GradScaler(enabled=device.startswith("cuda") and config.get("amp", False))
        ce_rng = np.random.default_rng(seed + (201 if phase == "head" else 301))
        cl_rng = np.random.default_rng(seed + (202 if phase == "head" else 302))
        start = 1
        if resume is not None and resume["phase"] == phase:
            opt.load_state_dict(resume["optimizer"])
            scaler.load_state_dict(resume["scaler"])
            ce_rng.bit_generator.state = resume["ce_rng"]
            cl_rng.bit_generator.state = resume["cl_rng"]
            restore_rng(resume["rng"])
            start = resume["step"] + 1
        target = config["head_steps"] if phase == "head" else config["joint_steps"]
        frozen_cache = None if joint else cache
        for step in range(start, target + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            ce_sample = sampler.classification(ce_rng)
            out, lab = classify_batch(model, data, ce_sample, config, device, frozen_cache)
            ce = balanced_cross_entropy(out["logits"], lab["diagnosis"])
            if not torch.isfinite(ce):
                raise ValueError("Nonfinite diagnosis CE")
            scaler.scale(ce).backward()
            cl_sample = sampler.contrastive(cl_rng)
            cl_value = 0.
            if cl_sample is not None and config["supcon_weight"]:
                out_cl, lab_cl = classify_batch(model, data, cl_sample, config, device, frozen_cache)
                cl = donor_supervised_contrastive(out_cl["contrastive_embedding"], lab_cl["diagnosis"],
                                                lab_cl["donor"], lab_cl["cell_type"], lab_cl["region"])
                if not torch.isfinite(cl):
                    raise ValueError("Nonfinite donor contrastive loss")
                scaler.scale(config["supcon_weight"] * cl).backward()
                cl_value = float(cl.detach())
            rec_value = ct_value = 0.
            if joint and arm == "fusion_aux":
                candidates = ce_sample[0]
                aux_rng = np.random.default_rng(seed + 800000 + step)
                ids = aux_rng.choice(candidates, min(len(candidates), config["structure_pretrain_batch_size"]), replace=False)
                x = tensor_rows(data["x"], ids, device)
                target_ct = torch.as_tensor(data["metadata"].cell_type.to_numpy()[ids], device=device)
                # Auxiliary dropout/masks cannot shift the paired diagnosis RNG.
                with torch.random.fork_rng(devices=[0] if device.startswith("cuda") else []):
                    torch.manual_seed(seed + 900000 + step)
                    mask = torch.rand(x.shape, device=device) < config["mask_ratio"]
                    with autocast(config, device):
                        aux = model.structure(x, mask)
                    rec = masked_reconstruction_loss(aux["recon"], x, mask)
                    ct = F.cross_entropy(aux["celltype_logits"].float(), target_ct)
                    auxiliary = config["joint_reconstruction_weight"] * rec + config["joint_celltype_weight"] * ct
                    if not torch.isfinite(auxiliary):
                        raise ValueError("Nonfinite structural auxiliary loss")
                    scaler.scale(auxiliary).backward()
                    rec_value, ct_value = float(rec.detach()), float(ct.detach())
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], config["gradient_clip"])
            if not torch.isfinite(norm):
                raise ValueError("Nonfinite gradient norm")
            scaler.step(opt)
            scaler.update()
            row = {"phase": phase, "step": step, "diagnosis_ce": float(ce.detach()),
                   "supcon": cl_value, "reconstruction": rec_value, "celltype_ce": ct_value}
            checkpoint = step == 1 or step % config["validation_interval"] == 0 or step == target
            if checkpoint:
                value = validate(model, data, config, device, frozen_cache)
                row["val_macro_donor_class_ce"] = value
                if value < best:
                    best = value
                    save_torch(folder / "model.pt", {"binding": binding, "arm": arm, "seed": seed,
                               "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                               "architecture": model.architecture, "selected_phase": phase,
                               "selected_step": step, "val_macro_donor_class_ce": best})
                progress("diagnosis_training", arm=arm, seed=seed, phase=phase, step=step,
                         target=target, losses=row, best_val_macro_ce=best)
            history.append(row)
            if checkpoint or step % config["checkpoint_interval"] == 0:
                pd.DataFrame(history).to_csv(folder / "training.tsv", sep="\t", index=False)
                save_torch(last, {"binding": binding, "arm": arm, "seed": seed, "phase": phase,
                           "step": step, "state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                           "scaler": scaler.state_dict(), "ce_rng": ce_rng.bit_generator.state,
                           "cl_rng": cl_rng.bit_generator.state, "rng": rng_state(),
                           "best_val_ce": best, "history": history})
        resume = None
    selected = torch.load(folder / "model.pt", map_location="cpu", weights_only=False)
    result = {"complete": True, "binding": binding, "arm": arm, "seed": seed,
              "completed_KST": now(), "selected_phase": selected["selected_phase"],
              "selected_step": selected["selected_step"], "val_macro_donor_class_ce": best,
              "head_updates": config["head_steps"], "joint_updates": config["joint_steps"],
              "model_sha256": sha(folder / "model.pt"), "test_used_for_selection": False,
              "contrastive_contexts": len(sampler.contexts)}
    save_json(marker, result)
    del model, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def export_run(data, folder, config, arm, seed, device, binding, progress, cache=None):
    import numpy as np
    import torch
    marker = folder / "export_complete.json"
    if marker.exists():
        record = read_json(marker)
        if record["binding"] != binding:
            raise ValueError("Export binding differs")
        if any(sha(folder / n) != h for n, h in record["sha256"].items()):
            raise ValueError("Completed exported predictions changed")
        return
    model = make_model(data, arm, device)
    saved = torch.load(folder / "model.pt", map_location=device, weights_only=False)
    model.load_state_dict(saved["state_dict"])
    model.set_structure_trainable(False)
    model.eval()
    cached_structure = cache if arm == "knowledge" or saved["selected_phase"] == "head" else None
    arrays = {"cell_embeddings.npy": (len(data["metadata"]), 128),
              "z_struct.npy": (len(data["metadata"]), 64),
              "cell_probabilities.npy": (len(data["metadata"]), 3)}
    outputs = {n: np.lib.format.open_memmap(folder / (n + ".partial"), mode="w+", dtype="float32", shape=shape)
               for n, shape in arrays.items()}
    with torch.no_grad():
        batch_size = 4096 if cached_structure is not None else config["inference_batch_size"]
        for start in range(0, len(data["metadata"]), batch_size):
            ids = np.arange(start, min(len(data["metadata"]), start + batch_size))
            with autocast(config, device):
                z = (tensor_rows(cached_structure, ids, device) if cached_structure is not None else
                     model.structure.encode(tensor_rows(data["x"], ids, device)))
                cell = model.forward_features(tensor_rows(data["readout"], ids, device), z)["cell_embedding"]
                probs = model.prototype_head(cell).float().softmax(-1)
            outputs["cell_embeddings.npy"][ids] = cell.float().cpu().numpy()
            outputs["z_struct.npy"][ids] = z.float().cpu().numpy()
            outputs["cell_probabilities.npy"][ids] = probs.cpu().numpy()
            if start % (100 * batch_size) == 0:
                progress("exporting_embeddings", arm=arm, seed=seed, cells=int(start), total=len(data["metadata"]))
    for a in outputs.values():
        a.flush()
    outputs.clear()
    for n in arrays:
        (folder / (n + ".partial")).replace(folder / n)
    embedding = np.load(folder / "cell_embeddings.npy", mmap_mode="r", allow_pickle=False)
    group = grouped_probabilities(model, embedding, data["metadata"], device)
    group.to_csv(folder / "group_predictions.tsv", sep="\t", index=False)
    donors = donor_predictions(group)
    donors[donors.split.eq("test")].to_csv(folder / "donor_predictions.tsv", sep="\t", index=False)
    donors[donors.split.eq("val")].to_csv(folder / "donor_predictions_val.tsv", sep="\t", index=False)
    donor_predictions(grouped_probabilities(model, embedding, data["metadata"], device, with_dataset=True),
                      with_dataset=True).to_csv(folder / "donor_dataset_predictions.tsv", sep="\t", index=False)
    metadata_path = data["manifest"].get("metadata_path")
    if metadata_path and not (folder / "metadata.tsv").exists():
        (folder / "metadata.tsv").symlink_to(Path(metadata_path).resolve())
    tracked = list(arrays) + ["group_predictions.tsv", "donor_predictions.tsv",
                              "donor_predictions_val.tsv", "donor_dataset_predictions.tsv"]
    save_json(marker, {"complete": True, "binding": binding,
                       "aggregation": "group mean cell embedding -> prototype softmax -> donor macro group probabilities",
                       "sha256": {n: sha(folder / n) for n in tracked}})
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def synthetic_data(folder):
    """Small complete CPU fixture; all synthetic outputs are explicitly labelled."""
    import numpy as np
    import pandas as pd
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    rows = []
    for split, donors_per_class in (("train", 3), ("val", 1), ("test", 1)):
        for dx in range(3):
            for _ in range(donors_per_class):
                donor = len({r["donor_id"] for r in rows})
                for ct in range(2):
                    for cell in range(3):
                        rows.append({"cell_id": f"synthetic_{len(rows)}", "donor_id": f"S{donor}",
                                     "donor": donor, "diagnosis": dx, "diagnosis_label": ("Control", "ASD", "Dup15q")[dx],
                                     "cell_type": ct, "region": 0, "dataset": "A" if donor % 2 else "B", "split": split})
    meta = pd.DataFrame(rows)
    x = rng.gamma(1., 1., (len(meta), 16)).astype(np.float32)
    x[:, :3] += meta.diagnosis.to_numpy()[:, None]
    readout = rng.normal(size=(len(meta), 128)).astype(np.float32)
    readout[:, :3] += meta.diagnosis.to_numpy()[:, None]
    meta.to_csv(folder / "metadata.tsv", sep="\t", index=False)
    return {"x": x, "readout": readout, "metadata": meta,
            "gene_prior": rng.normal(size=(16, 128)).astype(np.float32),
            "disease_prior": rng.normal(size=(2, 128)).astype(np.float32),
            "manifest": {"synthetic": True, "metadata_path": str(folder / "metadata.tsv"),
                         "n_cells": len(meta), "n_genes": 16, "use_sysvi": False}}


def execute(root, config, progress, synthetic=False, device="cuda:0"):
    import torch
    from .evaluate import evaluate_run, summarize_runs
    from .data import load_prepared
    d = paths(root, config)
    data = synthetic_data(d["prepared"]) if synthetic else load_prepared(d["prepared"])
    data["metadata"] = data["metadata"].reset_index(drop=True)
    if "metadata_path" not in data["manifest"]:
        data["manifest"]["metadata_path"] = str(d["prepared"] / "metadata.tsv")
    binding = bind_experiment(root, config, data["manifest"], d["output"])
    torch.set_num_threads(config["torch_threads"])
    records = []
    for seed in config["seeds"]:
        shared = d["output"] / "shared_structure" / f"seed_{seed}"
        state = structural_pretrain(data, shared, config, seed, device, binding, progress)
        cache = structure_cache(data, state, shared / "structure_embeddings.npy", config, device, binding, seed, progress)
        for arm in config["arms"]:
            start = time.monotonic()
            folder = d["output"] / arm / f"seed_{seed}"
            train_run(data, state, cache, folder, config, arm, seed, device, binding, progress)
            export_run(data, folder, config, arm, seed, device, binding, progress, cache=cache)
            record = evaluate_run(folder, data["metadata"], arm=arm, seed=seed, k=config["knn_k"],
                                  query_cap=config["knn_query_cap"], reference_cap=config["knn_reference_cap"])
            records.append(record)
            progress.completed += 1
            progress.durations.append(time.monotonic() - start)
            progress("run_complete", arm=arm, seed=seed, metrics=record["metrics"])
    summarize_runs(records, d["report"], data["manifest"], config)
    save_json(d["report"] / "final_verification.json", {
        "complete": True, "completed_KST": now(), "binding": binding,
        "completed_runs": len(records), "expected_runs": len(config["arms"]) * len(config["seeds"]),
        "synthetic": synthetic, "test_used_for_checkpoint_selection": False,
        "sysvi_used": False, "frozen_prior": True,
        "original_source_data_modified": False, "other_gpu_jobs_modified": False,
        "prepared_manifest": data["manifest"],
        "model_hashes": {str(Path(r["run_dir"]) / "model.pt"): sha(Path(r["run_dir"]) / "model.pt") for r in records}})
    progress("complete", report=str(d["report"] / "report.md"), synthetic=synthetic)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/v0_scvi_20261203.json"))
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    if args.synthetic:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = Path(args.root).resolve()
    config = read_json(args.config)
    if args.synthetic:
        name = "smoke_" + datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")
        config.update(name=name, prepared=f"results/{name}/prepared", output=f"results/{name}/runs",
                      report=f"reports/{name}", logs=f"logs/{name}", seeds=[7], primary_seed=7,
                      structure_pretrain_steps=4, head_steps=4, joint_steps=2, validation_interval=2,
                      checkpoint_interval=2, structure_pretrain_batch_size=8,
                      inference_batch_size=16, cells_per_bag=3, bootstrap_replicates=20,
                      knn_k=5, knn_query_cap=50, knn_reference_cap=100, amp=False)
    d = paths(root, config)
    if args.status:
        p = d["report"] / "status.json"
        print(p.read_text() if p.exists() else json.dumps({"complete": False, "stage": "not_started"}))
        return
    if args.detach:
        if args.synthetic:
            raise ValueError("Synthetic smoke is a foreground CPU check")
        command = [sys.executable, str(root / "scripts/02_run.py"), "--root", str(root), "--config", str(Path(args.config).resolve())]
        if args.prepare_only:
            command.append("--prepare-only")
        if args.evaluate_only:
            command.append("--evaluate-only")
        with (d["logs"] / "workflow.log").open("a") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True, close_fds=True)
        save_json(d["report"] / "launch.json", {"pid": process.pid, "launched_KST": now(), "command": command})
        print(json.dumps({"pid": process.pid, "log": str(d["logs"] / "workflow.log"), "report": str(d["report"] / "report.md")}))
        return
    progress = Progress(d["report"], config)
    with (d["report"] / "worker.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("This merged-v0 experiment already has a running worker")
        try:
            from .data import prepare_data
            if not args.synthetic:
                progress("preparing_data")
                prepare_data(config, d["prepared"], progress=progress)
            if args.prepare_only:
                progress("prepared")
                return
            if args.evaluate_only:
                from .data import load_prepared
                from .evaluate import evaluate_run, summarize_runs
                progress("evaluating_existing_results", evaluation_only=True)
                data = load_prepared(d["prepared"])
                records = []
                for seed in config["seeds"]:
                    for arm in config["arms"]:
                        folder = d["output"] / arm / f"seed_{seed}"
                        if not (folder / "export_complete.json").exists():
                            raise ValueError(f"Incomplete export: {folder}")
                        records.append(evaluate_run(folder, data["metadata"], arm=arm, seed=seed,
                                       k=config["knn_k"], query_cap=config["knn_query_cap"],
                                       reference_cap=config["knn_reference_cap"]))
                        progress.completed = len(records)
                summarize_runs(records, d["report"], data["manifest"], config)
                progress("complete", report=str(d["report"] / "report.md"), evaluation_only=True)
                return
            if args.synthetic:
                execute(root, config, progress, synthetic=True, device="cpu")
            else:
                # Set identity before importing torch or constructing a CUDA tensor.
                os.environ["CUDA_VISIBLE_DEVICES"] = config["physical_gpu_uuid"]
                with gpu_lease(config, progress) as observation:
                    import torch
                    if torch.cuda.device_count() != 1 or not torch.cuda.is_available():
                        raise RuntimeError("Expected exactly the selected CUDA GPU")
                    torch.cuda.set_per_process_memory_fraction(config["gpu_memory_fraction"], 0)
                    save_json(d["report"] / "gpu_runtime.json", {"observation": observation,
                        "policy": "bounded sharing with one pinned pre-existing job",
                        "memory_fraction": config["gpu_memory_fraction"], "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"]})
                    execute(root, config, progress)
        except BaseException as error:
            progress("failed", error_type=type(error).__name__, error=str(error))
            raise


if __name__ == "__main__":
    main()
