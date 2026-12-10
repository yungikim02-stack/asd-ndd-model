"""Native v3 SCZ classifier with the existing donor/time training loop.

Only a private instance of the legacy Jubao module is adapted. Existing source,
priors and runs are untouched. RNA readouts are prepared separately; this
module never constructs expression-dependent graphs or uses diagnosis inputs.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import uuid
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch


PROJECT = Path(__file__).resolve().parents[6]
CLASS_TO_INDEX = {"Control": 0, "SCZ": 1}
SEEDS = (20261203, 20261204, 20261205)


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n")
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True,
        separators=(",", ":"), default=str).encode()).hexdigest()


def _private_legacy(project=PROJECT):
    for path in (project / "Model_development/v0/scripts",
                 project / "Model_development/v0/src",
                 project / "Model_development/v1/src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    path = project / "Model_development/v0/scripts/02_03_jubao_diagnosis.py"
    name = "duan_v3_private_jubao_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _native_class():
    source = PROJECT / "Model_development/v1/src"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from disease_prior.model import DiseasePriorClassifier
    return DiseasePriorClassifier


def _first(mapping, keys):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    raise ValueError("Missing one of: " + ", ".join(keys))


def _array(value):
    return np.load(value, allow_pickle=False) if isinstance(value, (str, Path)) else np.asarray(value)


def load_assets(versionassets):
    """Load the unchanged full E1 H and exactly one SCZ prototype P.

    The model buffer keeps the original nonzero full E1 gene universe. The
    preparation's source-aligned H may contain zero rows for unmatched RNA
    features; that separate readout mapping must not replace this E1 buffer.
    """
    h = np.asarray(_array(_first(versionassets,
        ["H", "gene_embeddings", "gene_embeddings_path", "H_path"])), dtype=np.float32)
    p = np.asarray(_array(_first(versionassets,
        ["P", "disease_embeddings", "disease_embeddings_path", "P_path"])), dtype=np.float32)
    genes_value = _first(versionassets, ["genes", "gene_ids", "gene_ids_path", "genes_path"])
    if isinstance(genes_value, (str, Path)):
        path = Path(genes_value)
        if path.suffix == ".npy":
            genes = np.load(path, allow_pickle=False).astype(str)
        else:
            table = pd.read_csv(path, sep="\t", keep_default_na=False, dtype=str)
            key = "gene_id" if "gene_id" in table else table.columns[0]
            genes = table[key].to_numpy(str)
    else:
        genes = np.asarray(genes_value, dtype=str)
    if p.ndim == 1:
        p = p[None, :]
    if h.ndim != 2 or h.shape[1] != 128 or p.shape != (1, 128):
        raise ValueError("v3 needs H=[original genes,128] and P=[SCZ only,128]")
    if len(genes) != len(h) or len(set(genes)) != len(genes):
        raise ValueError("Original E1 H and gene identifiers must match uniquely")
    if (not np.isfinite(h).all() or not np.isfinite(p).all()
            or (np.linalg.norm(h, axis=1) == 0).any() or (np.linalg.norm(p, axis=1) == 0).any()):
        raise ValueError("Native v3 prior buffers require finite nonzero gene/disease rows")
    if versionassets.get("disease_label", "SCZ") != "SCZ":
        raise ValueError("The single frozen disease prototype must be SCZ")
    return genes, h, p


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("model_name") != "v3" or checkpoint.get("class_to_index") != CLASS_TO_INDEX:
        raise ValueError("Expected a native v3 SCZ/Control checkpoint")
    model = _native_class().from_checkpoint(checkpoint).to(device)
    model.eval()
    return model


def evaluate(model, readouts, metadata, split, *, device="cpu"):
    """Return native donor, donor/time and donor/time/type predictions."""
    legacy = _private_legacy()
    return legacy.evaluate_diagnosis(model, readouts, metadata, split, device=device)


def _read_prepared(config, prepared, *, allow_cpu_for_tests):
    if not allow_cpu_for_tests and prepared.get("synthetic") is True:
        raise ValueError("Synthetic preparation cannot enter real-data training")
    values = np.load(prepared["readouts_path"], mmap_mode="r", allow_pickle=False)
    metadata = pd.read_csv(prepared["metadata_path"], sep="\t", keep_default_na=False,
                           low_memory=False, dtype={"donor_id": str, "pool_id": str,
                           "split_group_id": str, "sequencing_batch": str, "seq_batch": str})
    if values.dtype != np.float32 or values.shape != (len(metadata), 128):
        raise ValueError("Expected exact-order N×128 float32 cell readouts")
    legacy = _private_legacy()
    legacy.validate_readouts_once(values)
    metadata, support = legacy.validate_metadata(metadata,
        minimum_cells=int(config.get("classification_min_cells", 3)),
        minimum_split_groups=(int(config.get("minimum_train_groups", 3)),
                              int(config.get("minimum_validation_groups", 1)),
                              int(config.get("minimum_test_groups", 1))),
        minimum_donors_per_class=int(config.get("minimum_donors_per_class_per_split", 2)))
    return values, metadata, support, legacy


def train_one(config, prepared, versionassets, output, seed, device="cuda:0",
              progress=None, *, allow_cpu_for_tests=False):
    """Train one prescribed seed and export selected native v3 embeddings.

    Real runs require physical GPU0. ``allow_cpu_for_tests`` permits only
    explicit synthetic tests with a reduced optimizer budget.
    """
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text())
    if isinstance(prepared, (str, Path)):
        prepared = json.loads(Path(prepared).read_text())
    config, prepared = dict(config), dict(prepared)
    updates = int(config.get("max_updates", config.get("E2_updates", 2580)))
    if allow_cpu_for_tests:
        if not prepared.get("synthetic") or torch.device(device).type != "cpu":
            raise ValueError("CPU test override requires an explicit synthetic preparation")
    elif updates != 2580 or seed not in SEEDS:
        raise ValueError("Real v3 training uses the three prescribed seeds and 2580 updates")
    if config.get("mode", "same_time") != "same_time":
        raise ValueError("This v3 experiment uses same-time author-type donor SupCon")
    if config.get("contrastive_weight", .1) != .1 or config.get("temperature", .1) != .1:
        raise ValueError("Preserve the native CE + 0.1 donor SupCon objective")
    values, metadata, support, legacy = _read_prepared(config, prepared,
        allow_cpu_for_tests=allow_cpu_for_tests)
    genes, h, p = load_assets(versionassets)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if allow_cpu_for_tests:
        gpu = {"device": "cpu", "synthetic_test_only": True}
    else:
        gpu = legacy.require_gpu0(device)
    identity = {"schema_version": 1, "model_name": "v3", "task": "SCZ_vs_control_all_times",
        "config_digest": digest(config), "seed": int(seed), "mode": "same_time",
        "input_readouts_sha256": sha(prepared["readouts_path"]),
        "input_metadata_sha256": sha(prepared["metadata_path"]),
        "full_H_sha256": hashlib.sha256(h.tobytes()).hexdigest(),
        "SCZ_P_sha256": hashlib.sha256(p.tobytes()).hexdigest(),
        "gene_order_sha256": hashlib.sha256("\n".join(genes).encode()).hexdigest(),
        "adapter_sha256": sha(__file__),
        "legacy_trainer_sha256": sha(PROJECT / "Model_development/v0/scripts/02_03_jubao_diagnosis.py"),
        "native_model_sha256": sha(PROJECT / "Model_development/v1/src/disease_prior/model.py")}
    identity_path = output / "run_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Existing run identity differs; refusing mixed data/model/configuration")
    save(identity_path, identity)
    completed_path = output / "run_manifest.json"
    if completed_path.exists():
        completed = json.loads(completed_path.read_text())
        if completed.get("complete"):
            if completed.get("identity") != identity:
                raise ValueError("Completed run identity changed")
            for name, entry in completed.get("artifacts", {}).items():
                if sha(output / name) != entry["sha256"]:
                    raise ValueError("Completed artifact changed: " + name)
            return completed
    legacy.set_seed(seed)
    mean, std, scaling = legacy.fit_standardizer(values, metadata,
        floor=float(config.get("standardizer_minimum_std", 1e-3)))
    np.save(output / "train_mean.npy", mean)
    np.save(output / "train_std.npy", std)
    save(output / "standardization.json", scaling)
    model = _native_class()(h, p, mean, std, num_classes=2, disease_dim=128,
        projection_dim=64, dropout=float(config.get("dropout", .1)), initial_temperature=.1).to(device)
    model.gene_ids = tuple(genes)
    original_save = legacy._save_checkpoint

    def checkpoint_save(path, checkpoint):
        checkpoint = dict(checkpoint)
        checkpoint.update(model_name="v3", task="SCZ_vs_control_all_times",
            class_to_index=CLASS_TO_INDEX, input_mode="Duan100line_raw_RNA_logCP10K_readout",
            gene_ids=tuple(genes), architecture=dict(model.architecture),
            prior_retrained=False, E1_frozen=True, use_sysvi=False,
            input_readout_policy=prepared.get("normalization", prepared.get("readout_policy")),
            adapter_run_identity=identity)
        original_save(path, checkpoint)

    legacy._save_checkpoint = checkpoint_save
    sampler = legacy.DiagnosisBagSampler(values, metadata, seed=seed, mode="same_time",
        cells_per_bag=int(config.get("cells_per_bag", 32)),
        contrastive_min_cells=int(config.get("contrastive_min_cells", 20)),
        donors_per_class=int(config.get("donors_per_class", 2)))
    settings = legacy.DiagnosisSettings(max_updates=updates,
        validation_every=int(config.get("validation_every", 258)),
        learning_rate=float(config.get("learning_rate", 1e-4)),
        contrastive_weight=.1, temperature=.1,
        bootstrap_replicates=int(config.get("bootstrap_replicates", 500)))
    prior_h = model.prior.gene_embeddings.detach().cpu().clone()
    prior_p = model.prior.disease_embeddings.detach().cpu().clone()
    report, groups = legacy.optimize_diagnosis(model, values, metadata, output,
        seed=seed, mode="same_time", device=device, settings=settings,
        sampler=sampler, progress=progress)
    if not torch.equal(prior_h, model.prior.gene_embeddings.detach().cpu()):
        raise RuntimeError("Frozen E1 gene vectors changed")
    if (not torch.equal(prior_p, model.prior.disease_embeddings.detach().cpu())
            or not torch.equal(prior_p, model.diagnosis_decoder.disease_embeddings.detach().cpu())):
        raise RuntimeError("Frozen SCZ prototype changed")
    reloaded = load_checkpoint(output / "best_model.pt", device=device)
    n_check = min(64, len(values))
    with torch.no_grad():
        check = torch.from_numpy(np.array(values[:n_check], copy=True)).to(device)
        a = model.forward_readout_cells(check)["cell_embedding"]
        b = reloaded.forward_readout_cells(check)["cell_embedding"]
        if not torch.equal(a, b):
            raise RuntimeError("Native checkpoint reload does not reproduce selected embeddings")
    del reloaded
    baseline = legacy.source_pool_baseline(metadata, seed=seed)
    save(output / "source_pool_baseline.json", baseline)
    embedding_path = output / "cell_embeddings.npy"
    if embedding_path.exists():
        embedding_path.unlink()  # deterministic recovery of an interrupted export only
    exported = legacy.export_cell_embeddings(model, values, embedding_path,
        device=device, chunk_rows=int(config.get("export_chunk_rows", 16384)), progress=progress)
    for split in ["train", "val", "test"]:
        matrix = np.asarray(report["splits"][split]["confusion_matrix"])
        for label, row in [("control_recall", 0), ("SCZ_recall", 1)]:
            report["splits"][split][label] = float(matrix[row, row] / matrix[row].sum()) if matrix[row].sum() else None
    report.update(model_name="v3", schema_version=1, complete=True,
        completed_KST=now(), unit_type="donor", class_to_index=CLASS_TO_INDEX,
        identity=identity, support=support, standardization=scaling, gpu=gpu,
        all_cell_embeddings=exported, checkpoint_native_reload_verified=True,
        E1_frozen=True, E1_retrained=False, use_sysvi=False,
        native_prototype_classifier=True, disease_candidate="SCZ",
        all_times_used_for_diagnosis=["0h", "1h", "6h"],
        readout_gene_mapping=prepared.get("gene_mapping"),
        ambiguous_author_types="retained in export; excluded from supervision by preparation",
        singlet_status="upstream_doublet_removal_not_verified",
        source_pool_baseline=baseline)
    save(output / "evaluation.json", report)
    report["artifacts"] = {str(path.relative_to(output)): {"sha256": sha(path), "bytes": path.stat().st_size}
        for path in sorted(output.rglob("*")) if path.is_file()
        and path.name not in {"run_manifest.json", "status.json"} and not path.name.endswith(".partial")}
    save(completed_path, report)
    save(output / "status.json", {"stage": "complete", "complete": True,
        "model_name": "v3", "seed": seed, "updated_KST": now(), "updates_completed": updates})
    return report
