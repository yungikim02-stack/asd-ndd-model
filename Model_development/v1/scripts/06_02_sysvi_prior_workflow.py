"""Fixed E1 GNN-on/off comparison on the original 73,340-cell SysVI cohort.

No entry point starts training: the queue supervisor owns predecessor/GPU gates.
All writes are confined to this experiment's three named output directories.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

NAME = "sysvi_prior_gnn_ablation_20261201"
ARMS = ("gnn_on", "gnn_off")
CLASSES = ("Control", "ASD", "Dup15q")


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def names_sha(names):
    return hashlib.sha256(("\n".join(map(str, names)) + "\n").encode()).hexdigest()


def array_sha(array):
    import numpy as np
    array = np.ascontiguousarray(array)
    result = hashlib.sha256()
    result.update(str(array.dtype).encode())
    result.update(json.dumps(list(array.shape)).encode())
    result.update(memoryview(array).cast("B"))
    return result.hexdigest()


def identity(path, *, contents=False):
    path = Path(path).resolve()
    stat = path.stat()
    value = {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
             "inode": stat.st_ino}
    if contents:
        value["sha256"] = sha(path)
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_npy(path, value):
    import numpy as np
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def bind(path, value):
    path = Path(path)
    if path.exists():
        require(read(path) == value, f"Existing cache belongs to another protocol: {path}")
    else:
        atomic_json(path, value)
    return digest(value)


def destinations(root, settings):
    root = Path(root).resolve()
    require(settings.get("name") == NAME, "Unexpected experiment name")
    result = {}
    for key in ("output", "report", "logs"):
        path = Path(settings[key])
        path = (path if path.is_absolute() else root / path).resolve()
        require(path.is_relative_to(root) and NAME in path.parts,
                f"{key} must stay inside the named NEW v1 experiment")
        result[key] = path
    return result


def dependencies(root, settings):
    root, v0 = Path(root), Path(settings["v0_root"])
    for path in (v0 / "scripts", v0 / "src", root / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import numpy as np
    import pandas as pd
    import torch
    import train_model as training
    import run_full_master_ablations as base
    from data_preparation import sparse_expression_readout
    from sysvi_prior import SysVIPriorClassifier
    return np, pd, torch, training, base, sparse_expression_readout, SysVIPriorClassifier


def adapt_metadata(obs, split_table, *, diagnosis_policy="original_donor_split_priority"):
    """Preserve source cell diagnoses, supervise using the frozen donor split table."""
    import numpy as np
    import pandas as pd
    require(diagnosis_policy == "original_donor_split_priority", "Explicit donor diagnosis policy required")
    obs = obs.copy()
    require(obs.index.is_unique, "Source cell identifiers must be unique")
    required = ["donor", "dataset", "cell_type", "region", "diagnosis", "split"]
    for col in required:
        require(col in obs and not obs[col].isna().any(), f"Missing source labels: {col}")
        obs[col] = obs[col].astype(str)
        require(not obs[col].str.strip().isin(["", "nan", "None", "<NA>"]).any(),
                f"Empty source labels: {col}")
    split = split_table.copy()
    require({"donor", "diagnosis", "split"} <= set(split), "Incomplete donor split table")
    require(not split[["donor", "diagnosis", "split"]].isna().any().any(), "Missing donor split labels")
    split["donor"] = split.donor.astype(str)
    require(not split.donor.duplicated().any(), "Duplicate donor split rows")
    require(set(obs.donor) == set(split.donor), "Source and split table donor sets differ")
    require(set(split.diagnosis) <= set(CLASSES), "Unknown donor diagnosis")
    require(set(split["split"]) <= {"train", "val", "test"}, "Unknown model split")
    donor_table = split.set_index("donor")
    mapped_split = obs.donor.map(donor_table["split"])
    require((mapped_split.to_numpy() == obs["split"].to_numpy()).all(),
            "Source cell split differs from original donor split")
    require(obs.groupby("donor")["split"].nunique().max() == 1, "Donor split leakage")
    diagnosis = obs.donor.map(donor_table.diagnosis)
    labels = diagnosis.map({name: i for i, name in enumerate(CLASSES)})
    metadata = pd.DataFrame({
        "master_row": np.arange(len(obs)), "cell_id": obs.index.astype(str),
        "donor_id": obs.donor.to_numpy(), "dataset": obs.dataset.to_numpy(),
        "broad_cell_type": obs.cell_type.to_numpy(), "coarse_region": obs.region.to_numpy(),
        "model_split": mapped_split.to_numpy(), "class_index": labels.to_numpy(dtype=np.int64),
        "diagnosis": diagnosis.to_numpy(), "cell_diagnosis_original": obs.diagnosis.to_numpy(),
        "supervised_eligible": True,
    })
    known = ~metadata.broad_cell_type.eq("Unknown") & ~metadata.coarse_region.eq("Unknown")
    sizes = metadata.groupby(["donor_id", "broad_cell_type", "coarse_region"])["cell_id"].transform("size")
    metadata["supcon_eligible"] = known & sizes.ge(20)
    audit = []
    for donor, group in metadata.groupby("donor_id", sort=True):
        original = sorted(group.cell_diagnosis_original.unique())
        if len(original) > 1 or original != [group.diagnosis.iloc[0]]:
            audit.append({"donor_id": donor, "source_cell_diagnoses": ",".join(original),
                          "original_split_diagnosis": group.diagnosis.iloc[0],
                          "cells": len(group), "cells_differing_from_donor_diagnosis":
                          int(group.cell_diagnosis_original.ne(group.diagnosis).sum()),
                          "action": "retain every cell; use unchanged original donor-split diagnosis"})
    return metadata, pd.DataFrame(audit, columns=["donor_id", "source_cell_diagnoses",
        "original_split_diagnosis", "cells", "cells_differing_from_donor_diagnosis", "action"])


def map_gene_positions(source_genes, canonical_genes):
    import numpy as np
    source_genes, canonical_genes = list(map(str, source_genes)), list(map(str, canonical_genes))
    require(len(set(source_genes)) == len(source_genes), "Duplicate RNA gene identifiers")
    require(len(set(canonical_genes)) == len(canonical_genes), "Duplicate canonical E1 gene identifiers")
    lookup = {gene: i for i, gene in enumerate(canonical_genes)}
    missing = [gene for gene in source_genes if gene not in lookup]
    require(not missing, f"RNA genes absent from E1 (never zero-filled/dropped): {missing[:30]}")
    return np.asarray([lookup[gene] for gene in source_genes], dtype=np.int64)


def verify_latent_alignment(cell_ids, latent, reference_cell_ids, reference_latent):
    import numpy as np
    require(np.array_equal(np.asarray(cell_ids).astype(str), np.asarray(reference_cell_ids).astype(str)),
            "SysVI cell IDs/order differ from the completed integration sidecar")
    require(np.asarray(latent).shape == np.asarray(reference_latent).shape
            and np.array_equal(latent, reference_latent),
            "H5AD SysVI rows differ from the completed ordered embedding array")


def validate_raw_count_values(values):
    import numpy as np
    values = np.asarray(values)
    require(np.isfinite(values).all() and (values >= 0).all()
            and np.array_equal(values, np.rint(values)),
            "Source X must contain exact finite nonnegative integer RNA counts")


def scaler_from_moments(state):
    import numpy as np
    mass, mean, m2 = state
    require(np.isclose(mass, 1, atol=1e-8), "Scaler training weight mass mismatch")
    std = np.maximum(np.sqrt(np.maximum(m2 / mass, 0)), 1e-3)
    require(np.isfinite(mean).all() and np.isfinite(std).all(), "Nonfinite training scaler")
    return np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)


def fit_train_scaler(values, metadata, base):
    """Small-array helper sharing exactly the production online moment functions."""
    weights = base.train_weights(metadata, len(values))
    return scaler_from_moments(base.weighted_moments_update(None, values, weights))


def verify_prior_binding(folder, manifest, canonical_genes, disease_nodes_path):
    """Verify original E1 row order using the original runner's hash conventions."""
    protocol_path = Path(folder).parent / "protocol_identity.json"
    protocol = read(protocol_path)
    # The completed original runners use JSON ensure_ascii=True and NO final
    # newline in their canonical-gene hash.  Do not substitute names_sha here.
    legacy_binding = hashlib.sha256(json.dumps(protocol, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    require(manifest.get("execution_binding") == legacy_binding,
            "E1 manifest is not bound to its original completed protocol")
    legacy_gene_hash = hashlib.sha256("\n".join(map(str, canonical_genes)).encode()).hexdigest()
    require(protocol.get("canonical_gene_count") == len(canonical_genes)
            and protocol.get("canonical_gene_order_sha256") == legacy_gene_hash,
            "Canonical gene order differs from the completed E1 protocol")
    assets = protocol.get("disease_prior_assets") or protocol.get("external_assets") or {}
    require(assets.get("disease_nodes.tsv", {}).get("sha256") == sha(disease_nodes_path),
            "Disease node order/content differs from the completed E1 protocol")
    return identity(protocol_path, contents=True)


def preflight(root, settings):
    """Read metadata/array headers only; never materialize raw RNA or initialize CUDA."""
    import anndata as ad
    import numpy as np
    import pandas as pd
    destinations(root, settings)
    require(settings.get("input_mode") == "expression_plus_projected_sysvi"
            and settings.get("sysvi_projector_dim") == 128
            and settings.get("projection_fusion") == "sum_sqrt2",
            "Shared trainable SysVI30->128 projector and sum/sqrt2 fusion are required")
    require(settings.get("class_labels") == list(CLASSES), "Fixed 3-class vocabulary required")
    source = Path(settings["source_data"])
    data = ad.read_h5ad(source, backed="r")
    try:
        require(list(data.shape) == settings["expected_shape"], "SysVI source shape changed")
        require(data.var_names.is_unique and data.obs_names.is_unique, "Source IDs not unique")
        require("X_sysvi" in data.obsm, "Source lacks SysVI latent")
        latent = np.asarray(data.obsm["X_sysvi"])
        require(latent.shape == (len(data), settings["sysvi_dim"]) and np.isfinite(latent).all(),
                "Invalid or misaligned SysVI embedding")
        sidecar = Path(settings["sysvi_run_dir"])
        reference_obs = pd.read_csv(sidecar / "obs.tsv", sep="\t", index_col=0, keep_default_na=False)
        reference_latent = np.load(sidecar / "embeddings.npy", mmap_mode="r")
        verify_latent_alignment(data.obs_names, latent, reference_obs.index, reference_latent)
        split = pd.read_csv(settings["source_split"], sep="\t", keep_default_na=False)
        metadata, audit = adapt_metadata(data.obs, split, diagnosis_policy=settings["diagnosis_policy"])
        require(metadata.donor_id.nunique() == settings["expected_donors"], "Donor count changed")
        require(metadata.drop_duplicates("donor_id").model_split.value_counts().to_dict()
                == {"train": 57, "val": 19, "test": 20}, "Original 57/19/20 donor split required")
        nodes = pd.read_csv(settings["canonical_gene_ids"], sep="\t", usecols=["gene_id"], keep_default_na=False)
        positions = map_gene_positions(data.var_names, nodes.gene_id)
        disease_nodes = pd.read_csv(settings["disease_nodes"], sep="\t", keep_default_na=False)
        require(disease_nodes.class_index.tolist() == list(range(1, len(disease_nodes) + 1)),
                "Disease array order must match class_index minus one")
        disease_positions = []
        for label in CLASSES[1:]:
            row = disease_nodes.loc[disease_nodes.class_label.eq(label)]
            require(len(row) == 1, f"Missing/ambiguous external disease: {label}")
            disease_positions.append(int(row.class_index.iloc[0]) - 1)
        prior_sources = {}
        for arm in ARMS:
            folder = Path(settings["source_priors"][arm])
            prior = read(folder / "prior_manifest.json")
            require(prior.get("complete") is True and prior.get("updates") == 1000,
                    f"{arm}: incomplete external E1")
            require(prior.get("patient_diagnoses_used") is False and prior.get("patient_expression_used") is False,
                    f"{arm}: external-knowledge-only E1 provenance is required")
            original_protocol = verify_prior_binding(folder, prior, nodes.gene_id.tolist(), settings["disease_nodes"])
            gene = np.load(folder / "gene_embeddings.npy", mmap_mode="r")
            disease = np.load(folder / "disease_embeddings.npy", mmap_mode="r")
            require(gene.shape == (len(nodes), 128) and disease.shape == (len(disease_nodes), 128),
                    f"{arm}: prior array dimensions/order do not match source tables")
            for filename in ("gene_embeddings.npy", "disease_embeddings.npy"):
                require(sha(folder / filename) == prior["outputs_sha256"][filename],
                        f"{arm}: actual E1 vector SHA differs from its completed manifest")
            prior_sources[arm] = {"manifest": identity(folder / "prior_manifest.json", contents=True),
                "original_protocol_identity": original_protocol,
                "gene_embeddings": identity(folder / "gene_embeddings.npy"),
                "disease_embeddings": identity(folder / "disease_embeddings.npy"),
                "declared_gene_sha256": prior["outputs_sha256"]["gene_embeddings.npy"],
                "declared_disease_sha256": prior["outputs_sha256"]["disease_embeddings.npy"]}
        source_record = {"source_data": identity(source), "source_split": identity(settings["source_split"], contents=True),
            "canonical_gene_ids": identity(settings["canonical_gene_ids"], contents=True),
            "disease_nodes": identity(settings["disease_nodes"], contents=True),
            "cell_order_sha256": names_sha(data.obs_names), "gene_order_sha256": names_sha(data.var_names),
            "sysvi_array_sha256": array_sha(latent), "source_priors": prior_sources}
        source_record["sysvi_obs_sidecar"] = identity(sidecar / "obs.tsv", contents=True)
        source_record["sysvi_embedding_sidecar"] = identity(sidecar / "embeddings.npy", contents=True)
        source_record["completed_sysvi_validation_files"] = {
            name: identity(sidecar / name, contents=True) for name in
            ("validation_raw_counts.json", "validation_model_reload.json", "validation_final.json")
            if (sidecar / name).is_file()}
        return {"complete": True, "source_identity": source_record, "shape": list(data.shape),
                "donors": metadata.donor_id.nunique(), "mapped_genes": len(positions),
                "disease_positions": disease_positions, "diagnosis_audit": audit.to_dict(orient="records"),
                "donors_by_split_class": metadata.drop_duplicates("donor_id").groupby(
                    ["model_split", "diagnosis"]).size().unstack(fill_value=0).to_dict()}
    finally:
        data.file.close()


def sampler_trajectory(training, metadata, seed, settings):
    """Trace all sampled cell IDs using exact integer-valued sentinel readouts."""
    import numpy as np
    sentinel = np.arange(len(metadata), dtype=np.float32)[:, None]
    sampler = training.DonorBagSampler(sentinel, metadata, num_classes=3, seed=seed,
        cells_per_bag=settings["cells_per_bag"], classification_min_cells=settings["classification_min_cells"],
        contrastive_min_cells=settings["contrastive_min_cells"], donors_per_class=settings["donors_per_class"])
    trace = hashlib.sha256()
    initial = sampler.state_dict()
    for _ in range(settings["max_updates"]):
        for batch in (sampler.classification_batch(), sampler.contrastive_batch()):
            if batch is None:
                trace.update(b"no_contrastive_batch")
                continue
            trace.update(json.dumps([batch["donor_ids"], batch["cell_types"], batch["contexts"]]).encode())
            for key in ("readouts", "cell_mask", "labels"):
                trace.update(batch[key].numpy().tobytes())
    return {"complete": True, "seed": seed, "updates": settings["max_updates"],
            "trajectory_sha256": trace.hexdigest(), "initial_state": initial,
            "final_state": sampler.state_dict(), "sampling_manifest": sampler.manifest}


def prepare(root, settings, device, progress, evidence, deps):
    np, pd, torch, training, base, expression_readout, _ = deps
    import anndata as ad
    from scipy import sparse
    folders = destinations(root, settings)
    output = folders["output"]
    output.mkdir(parents=True, exist_ok=True)
    model_path = Path(root) / "src/sysvi_prior/model.py"
    protocol = {"schema_version": 1, "settings": settings, "sources": evidence["source_identity"],
        "workflow_sha256": sha(__file__), "model_sha256": sha(model_path),
        "inherited_v1_model_sha256": sha(Path(root) / "src/disease_prior/model.py"),
        "inherited_objectives_sha256": sha(Path(settings["v0_root"]) / "src/biobert_graph_contrastive/objectives.py"),
        "training_sha256": sha(Path(settings["v0_root"]) / "scripts/train_model.py"),
        "readout_sha256": sha(Path(settings["v0_root"]) / "scripts/data_preparation.py"),
        "weights_sha256": sha(Path(settings["v0_root"]) / "scripts/run_full_master_ablations.py")}
    binding = bind(output / "protocol_identity.json", protocol)
    data = ad.read_h5ad(settings["source_data"], backed="r")
    try:
        latent = np.asarray(data.obsm["X_sysvi"], dtype=np.float32)
        metadata, audit = adapt_metadata(data.obs, pd.read_csv(settings["source_split"], sep="\t", keep_default_na=False),
                                         diagnosis_policy=settings["diagnosis_policy"])
        view = training.training_view(metadata, 3)
        require(np.array_equal(view.master_row, np.arange(len(metadata))), "No source cells may be silently excluded")
        for col in ("diagnosis", "cell_diagnosis_original"):
            view[col] = metadata[col].to_numpy()
        genes = tuple(map(str, data.var_names))
        canonical = pd.read_csv(settings["canonical_gene_ids"], sep="\t", usecols=["gene_id"], keep_default_na=False).gene_id
        positions = map_gene_positions(genes, canonical)
        priors = {}
        for arm in ARMS:
            source = Path(settings["source_priors"][arm])
            manifest = read(source / "prior_manifest.json")
            for filename in ("gene_embeddings.npy", "disease_embeddings.npy"):
                require(sha(source / filename) == manifest["outputs_sha256"][filename],
                        f"Source E1 content changed: {arm}/{filename}")
            gene = np.asarray(np.load(source / "gene_embeddings.npy")[positions], dtype=np.float32)
            disease = np.asarray(np.load(source / "disease_embeddings.npy")[evidence["disease_positions"]], dtype=np.float32)
            require(np.isfinite(gene).all() and np.isfinite(disease).all(), f"Nonfinite {arm} E1")
            priors[arm] = (gene, disease)
        metadata.to_csv(output / "metadata.tsv", sep="\t", index=False)
        audit.to_csv(output / "diagnosis_audit.tsv", sep="\t", index=False)
        atomic_json(output / "diagnosis_audit.json", {"policy": settings["diagnosis_policy"],
            "all_cells_retained": True, "all_donors_retained": True, "audit": audit.to_dict(orient="records"),
            "caution": "Original inferred cross-study donor linking and donor-level diagnosis priority are inherited, not independently validated."})
        weights = base.train_weights(view, len(metadata))
        marker = output / "preparation_manifest.json"
        if marker.exists() and read(marker).get("complete"):
            ready = read(marker)
            require(ready["execution_binding"] == binding, "Prepared readouts belong to another protocol")
            for arm in ARMS:
                for name, record in ready["files"][arm].items():
                    require(identity(output / arm / name, contents=True) == record, "Prepared cache changed")
            return output, view, genes, priors, binding
        checkpoint = output / "readout_checkpoint.json"
        previous = read(checkpoint) if checkpoint.exists() else {}
        require(not previous or previous.get("execution_binding") == binding, "Readout resume identity mismatch")
        start = int(previous.get("processed_cells", 0))
        states = {arm: None for arm in ARMS}
        for arm, state in previous.get("moments", {}).items():
            states[arm] = (state["mass"], np.asarray(state["mean"]), np.asarray(state["m2"]))
        arrays = {}
        for arm in ARMS:
            folder = output / arm
            folder.mkdir(parents=True, exist_ok=True)
            final, temporary = folder / "readouts.npy", folder / "readouts.npy.partial"
            path = final if final.exists() else temporary
            require(not start or path.exists(), "Readout resume has lost its array")
            arrays[arm] = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+",
                dtype=np.float32, shape=(len(data), 158))
            require(arrays[arm].shape == (len(data), 158), "Readout cache shape changed")
        embeddings = torch.as_tensor(np.concatenate([priors[arm][0] for arm in ARMS], axis=1), device=device)
        while start < len(data):
            stop = min(len(data), start + settings["readout_chunk_rows"])
            counts = sparse.csr_matrix(data.X[start:stop])
            validate_raw_count_values(counts.data)
            values, _ = expression_readout(counts, embeddings, device=device)
            for i, arm in enumerate(ARMS):
                combined = np.concatenate((values[:, i * 128:(i + 1) * 128], latent[start:stop]), axis=1)
                require(np.isfinite(combined).all(), "Nonfinite combined RNA/SysVI input")
                arrays[arm][start:stop] = combined
                states[arm] = base.weighted_moments_update(states[arm], combined, weights[start:stop])
            start = stop
            for array in arrays.values():
                array.flush()
            atomic_json(checkpoint, {"execution_binding": binding, "processed_cells": start,
                "moments": {arm: {"mass": state[0], "mean": state[1].tolist(), "m2": state[2].tolist()}
                            for arm, state in states.items() if state is not None}})
            progress("preparing_sysvi_prior_readouts", processed_cells=start, total_cells=len(data))
        del embeddings
        prepared = {"complete": True, "execution_binding": binding, "cells": len(data), "genes": len(genes),
            "input_dim": 158, "files": {}, "standardization": "Train-only equal donor, equal type/region group, equal cell weighting"}
        for arm in ARMS:
            arrays[arm].flush()
            del arrays[arm]
            folder = output / arm
            temporary = folder / "readouts.npy.partial"
            if temporary.exists():
                os.replace(temporary, folder / "readouts.npy")
            mean, std = scaler_from_moments(states[arm])
            atomic_npy(folder / "train_mean.npy", mean)
            atomic_npy(folder / "train_std.npy", std)
            atomic_json(folder / "standardization.json", {"train_only": True, "weight_sum": states[arm][0],
                "balanced_unit": "donor x cell type x region", "std_floor": 1e-3,
                "expression_dims": 128, "shared_sysvi_dims": 30, "heldout_weight": 0})
            prepared["files"][arm] = {name: identity(folder / name, contents=True)
                for name in ("readouts.npy", "train_mean.npy", "train_std.npy")}
        atomic_json(marker, prepared)
        return output, view, genes, priors, binding
    finally:
        data.file.close()


def train_grid(root, settings, device, progress, prepared, deps):
    np, pd, torch, training, base, _, Classifier = deps
    output, view, genes, priors, binding = prepared
    train_settings = training.TrainingSettings(max_updates=settings["max_updates"],
        validation_every=settings["validation_every"], patience=settings["patience"],
        learning_rate=settings["learning_rate"], contrastive_weight=settings["contrastive_weight"],
        temperature=settings["temperature"])
    trajectories = {seed: sampler_trajectory(training, view, seed, settings) for seed in settings["seeds"]}
    atomic_json(output / "paired_sampling_protocol.json", {str(k): v for k, v in trajectories.items()})
    completed = []
    for arm in ARMS:
        folder = output / arm
        gene, disease = priors[arm]
        readouts = np.load(folder / "readouts.npy", mmap_mode="r", allow_pickle=False)
        training.validate_readouts_once(readouts)
        for seed in settings["seeds"]:
            destination = folder / f"seed_{seed}"
            destination.mkdir(parents=True, exist_ok=True)
            run_identity = {"schema_version": 1, "protocol_execution_identity_sha256": binding,
                "variant": arm, "seed": seed, "training_settings": vars(train_settings),
                "prior_array_sha256": base.array_sha(gene), "disease_prior_array_sha256": base.array_sha(disease),
                "readout_identity": identity(folder / "readouts.npy", contents=True),
                "scaler_files": {key: identity(folder / key, contents=True) for key in ("train_mean.npy", "train_std.npy")},
                "canonical_gene_order_sha256": names_sha(genes),
                "sampling_trajectory_sha256": trajectories[seed]["trajectory_sha256"],
                "cells": len(view), "genes": len(genes), "sysvi_dim": 30}
            bind(destination / "run_identity.json", run_identity)
            export = seed == settings["primary_seed"]
            cached = base.cached_run_valid(destination / "run_manifest.json", run_identity, genes,
                embedding_shape=(len(view), 128) if export else None)
            if cached:
                completed.append(cached)
                continue
            training.set_seed(seed)
            torch.set_num_threads(settings["torch_threads"])
            model = Classifier(gene, disease, np.load(folder / "train_mean.npy"), np.load(folder / "train_std.npy"),
                num_classes=3, sysvi_dim=30, disease_dim=settings["disease_dim"],
                projection_dim=settings["projection_dim"], dropout=settings["dropout"],
                initial_temperature=settings["initial_temperature"], input_mode=settings["input_mode"],
                sysvi_projector_dim=settings["sysvi_projector_dim"],
                projection_fusion=settings["projection_fusion"]).to(device)
            base.assign_gene_ids(model, genes)
            sampler = training.DonorBagSampler(readouts, view, num_classes=3, seed=seed,
                cells_per_bag=settings["cells_per_bag"], classification_min_cells=settings["classification_min_cells"],
                contrastive_min_cells=settings["contrastive_min_cells"], donors_per_class=settings["donors_per_class"])
            require(digest(sampler.state_dict()) == digest(trajectories[seed]["initial_state"]), "Paired initial RNG mismatch")
            result = training.optimize_model(model, readouts, view, destination, device=device, seed=seed,
                settings=train_settings, sampler=sampler,
                progress=lambda value: progress("sysvi_prior_E2_training", arm=arm, seed=seed,
                    source_stage=value.get("stage"), **{k: v for k, v in value.items() if k not in ("stage", "seed")}))
            require(result["updates_completed"] == settings["max_updates"], "Incomplete fixed E2 budget")
            require(digest(sampler.state_dict()) == digest(trajectories[seed]["final_state"]),
                    "Actual sampling state differs from the paired full-budget trajectory")
            atomic_json(destination / "sampling_match_audit.json", {"complete": True,
                "same_seed_pair_trajectory": True, "trajectory_sha256": trajectories[seed]["trajectory_sha256"],
                "final_rng_state_matches": True, "budget": settings["max_updates"]})
            for filename in ("best_model.pt", "last_state.pt"):
                path = destination / filename
                checkpoint = torch.load(path, map_location="cpu", weights_only=False)
                checkpoint.update(model_name="v1_sysvi_prior", model_class="sysvi_prior.model.SysVIPriorClassifier",
                    execution_binding=binding, architecture=model.architecture, gene_ids=genes,
                    input_preprocessing="Full 30,031-gene raw RNA logCP10K prior-weighted mean128 + shared SysVI30; train-only balanced mean/std158; z_projector30->128; (gene128+projected_z128)/sqrt2; unchanged v1 E2 input128")
                if filename == "best_model.pt":
                    restored = Classifier.from_checkpoint(checkpoint).to(device).eval()
                    model.eval()
                    with torch.no_grad():
                        probe = torch.from_numpy(np.array(readouts[:32], dtype=np.float32, copy=True)).to(device)
                        first = model.forward_readout_cells(probe)["cell_embedding"]
                        second = restored.forward_readout_cells(probe)["cell_embedding"]
                        require(torch.equal(first, second) and torch.equal(model.diagnosis_decoder(first),
                                restored.diagnosis_decoder(second)), "Selected checkpoint exact prediction reload failed")
                    del restored
                training._save_checkpoint(path, checkpoint)
            result.update(complete=True, model_name="v1_sysvi_prior", variant=arm, execution_binding=binding,
                execution_identity_sha256=base.digest_json(run_identity), same_original_donor_split=True,
                all_master_cells_in_readout=len(view), E1_reused_without_new_training=True,
                E1_source=str(settings["source_priors"][arm]), true_diagnosis_is_not_forward_input=True,
                source_data_modified=False, sysvi_is_transductive=True, new_confirmatory_test_cohort=False)
            tracked = ["best_model.pt", "last_state.pt", "training.tsv", "validation_history.json",
                "test_donor_predictions.tsv", "test_group_predictions.tsv", "val_donor_predictions.tsv",
                "val_group_predictions.tsv", "sampling_match_audit.json"]
            if export:
                path = destination / "cell_embeddings.npy"
                if path.exists():
                    base.check_npy(path, (len(view), 128))
                else:
                    training.export_cell_embeddings(model, readouts, path, device=device,
                        progress=lambda value: progress("sysvi_prior_embedding_export", arm=arm,
                            source_stage=value.get("stage"), **{k: v for k, v in value.items() if k != "stage"}))
                result["all_cell_embeddings"] = str(path)
                tracked.append("cell_embeddings.npy")
            result["output_files"] = {name: base.file_identity(destination / name, hash_contents=True) for name in tracked}
            atomic_json(destination / "evaluation.json", result)
            atomic_json(destination / "run_manifest.json", result)
            completed.append(result)
            progress("sysvi_prior_run_complete", arm=arm, seed=seed, runs_completed=len(completed), target_runs=6)
            del model, sampler
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    require(len(completed) == 6, "The complete two-arm, three-seed grid is required")
    atomic_json(output / "training_manifest.json", {"complete": True, "runs_completed": 6,
        "arms": list(ARMS), "seeds": settings["seeds"], "updates_per_run": settings["max_updates"],
        "execution_binding": binding, "cells": len(view), "genes": len(genes), "completed_KST": now()})
    return completed


def paired_auc_interval(probabilities, labels, replicates=1999, seed=20261201):
    import numpy as np
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels, dtype=int)
    require(set(labels) == {0, 1, 2}, "All three test classes are required for macro AUROC")
    probabilities = {key: np.asarray(value) for key, value in probabilities.items()}
    rng = np.random.default_rng(seed)
    draws = []
    def score(p, idx):
        return float(np.mean([np.mean([roc_auc_score(labels[idx] == c, values[idx, c])
                                      for c in range(3)]) for values in p]))
    all_rows = np.arange(len(labels))
    point = score(probabilities["gnn_on"], all_rows) - score(probabilities["gnn_off"], all_rows)
    classes = [np.flatnonzero(labels == c) for c in range(3)]
    for _ in range(replicates):
        idx = np.concatenate([rng.choice(rows, size=len(rows), replace=True) for rows in classes])
        draws.append(score(probabilities["gnn_on"], idx) - score(probabilities["gnn_off"], idx))
    lo, hi = np.quantile(draws, [.025, .975])
    return {"difference_gnn_on_minus_off": point, "ci_lower": float(lo), "ci_upper": float(hi),
            "replicates": replicates, "unit": "same test donors, stratified by frozen donor diagnosis; same bootstrap rows in both arms and all seeds",
            "inference": "exploratory on inherited test cohort, not independent external validation"}


def report_results(root, settings, prepared, completed, progress):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import normalize
    import anndata as ad
    import scanpy as sc
    from threadpoolctl import threadpool_limits
    output, metadata, genes, _, binding = prepared
    report = destinations(root, settings)["report"]
    figures = report / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    rows = []
    for result in completed:
        for split, metric in result["splits"].items():
            cm = np.asarray(metric["confusion_matrix"])
            rows.append({"arm": result["variant"], "seed": result["seed"], "split": split,
                "auroc_ovr_macro": metric["auroc_ovr_macro"], "balanced_accuracy": metric["balanced_accuracy"],
                "macro_f1": metric["macro_f1"], "control_recall": float(cm[0, 0] / cm[0].sum()),
                "donors": metric["donors"]})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(report / "metrics.tsv", sep="\t", index=False)
    tests = metrics.loc[metrics.split.eq("test")]
    summary = tests.groupby("arm")[["auroc_ovr_macro", "balanced_accuracy", "macro_f1", "control_recall"]].agg(["mean", "std"])
    summary.to_csv(report / "seed_summary.tsv", sep="\t")
    predictions, labels, donor_ids = {}, None, None
    for arm in ARMS:
        arrays = []
        for seed in settings["seeds"]:
            frame = pd.read_csv(output / arm / f"seed_{seed}/test_donor_predictions.tsv", sep="\t").sort_values("donor_id")
            if labels is None:
                labels = frame.class_index.to_numpy()
                donor_ids = frame.donor_id.tolist()
            require(frame.donor_id.tolist() == donor_ids and np.array_equal(frame.class_index, labels),
                    "Paired predictions require identical test donors and labels")
            arrays.append(frame[[f"probability_{i}" for i in range(3)]].to_numpy())
        predictions[arm] = np.stack(arrays)
    progress("sysvi_prior_paired_donor_interval", donors=len(labels))
    interval = paired_auc_interval(predictions, labels, settings["bootstrap_replicates"])
    atomic_json(report / "paired_donor_interval.json", interval)
    pd.DataFrame([interval]).to_csv(report / "paired_donor_interval.tsv", sep="\t", index=False)
    def save(fig, stem):
        fig.savefig(figures / f"{stem}.png", dpi=180, bbox_inches="tight")
        fig.savefig(figures / f"{stem}.svg", bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, arm in zip(axes, ARMS):
        selected = next(r for r in completed if r["variant"] == arm and r["seed"] == settings["primary_seed"])
        matrix = np.asarray(selected["splits"]["test"]["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        for i in range(3):
            for j in range(3): ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
        ax.set(title=arm, xticks=range(3), yticks=range(3), xticklabels=CLASSES,
               yticklabels=CLASSES, xlabel="Predicted", ylabel="Frozen donor label")
    save(fig, "confusion_matrices")
    fig, ax = plt.subplots(figsize=(6, 4))
    means = [float(tests.loc[tests.arm.eq(arm), "auroc_ovr_macro"].mean()) for arm in ARMS]
    stds = [float(tests.loc[tests.arm.eq(arm), "auroc_ovr_macro"].std()) for arm in ARMS]
    ax.bar(ARMS, means, yerr=stds, capsize=5)
    ax.set(ylabel="Test donor macro OVR AUROC", ylim=(0, 1), title="Three fixed E2 seeds: mean +/- SD")
    save(fig, "seed_mean_auroc")
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.axvline(0, color="gray", linestyle="--")
    ax.plot([interval["ci_lower"], interval["ci_upper"]], [0, 0], linewidth=3)
    ax.scatter([interval["difference_gnn_on_minus_off"]], [0], s=55)
    ax.set(yticks=[], xlabel="GNN on - off: seed-mean macro AUROC", title="Paired test-donor bootstrap 95% interval")
    save(fig, "paired_donor_auroc_interval")
    geometry, umaps = [], {}
    test_rows = np.flatnonzero(metadata.model_split.eq("test").to_numpy())
    test_meta = metadata.iloc[test_rows]
    for arm in ARMS:
        progress("sysvi_prior_geometry", arm=arm)
        emb = np.array(np.load(output / arm / f"seed_{settings['primary_seed']}/cell_embeddings.npy"), dtype=np.float32, order="C", copy=True)
        require(emb.shape == (len(metadata), 128) and np.isfinite(emb).all(), "Invalid complete E2 embedding")
        normalized = normalize(emb[test_rows])
        donors = test_meta.donor_id.to_numpy()
        labels_ct = test_meta.broad_cell_type.to_numpy()
        max_donor = int(test_meta.groupby("donor_id").size().max())
        k = settings["knn_k"]
        with threadpool_limits(limits=settings["torch_threads"]):
            nn = NearestNeighbors(n_neighbors=min(len(test_meta), k + max_donor), metric="euclidean", algorithm="brute",
                                  n_jobs=settings["torch_threads"]).fit(normalized)
            neighbor_rows = nn.kneighbors(normalized, return_distance=False)
        purity = []
        for i, candidates in enumerate(neighbor_rows):
            candidates = candidates[donors[candidates] != donors[i]][:k]
            require(len(candidates) == k, "Insufficient other-donor neighbors")
            purity.append(float(np.mean(labels_ct[candidates] == labels_ct[i])))
        table = pd.DataFrame({"arm": arm, "cell_id": test_meta.cell_id, "donor_id": donors,
                              "cell_type": labels_ct, "purity": purity})
        table.to_csv(report / f"knn_purity_{arm}.tsv.gz", sep="\t", index=False)
        mean_purity = float(table.groupby("donor_id").purity.mean().mean())
        geometry.append({"arm": arm, "test_cells": len(test_rows), "test_donors": len(set(donors)),
                         "k": k, "same_donor_excluded": True, "donor_mean_cell_type_purity": mean_purity})
        graph = ad.AnnData(X=emb)
        sc.pp.neighbors(graph, n_neighbors=30, use_rep="X", metric="cosine", random_state=0)
        sc.tl.umap(graph, random_state=0, min_dist=.3)
        coordinates = np.asarray(graph.obsm["X_umap"])
        require(np.isfinite(coordinates).all(), "Invalid UMAP")
        umaps[arm] = coordinates
        frame = metadata.copy()
        frame["UMAP1"], frame["UMAP2"] = coordinates.T
        frame.to_csv(report / f"umap_{arm}.tsv.gz", sep="\t", index=False)
    pd.DataFrame(geometry).to_csv(report / "knn_purity_summary.tsv", sep="\t", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar([g["arm"] for g in geometry], [g["donor_mean_cell_type_purity"] for g in geometry])
    ax.set(ylim=(0, 1), ylabel="Donor-balanced cell-type purity", title=f"Other-donor kNN{settings['knn_k']}, original test cells")
    save(fig, "knn_cell_type_purity")
    fig, axes = plt.subplots(2, 4, figsize=(24, 11), constrained_layout=True)
    order = np.random.default_rng(0).permutation(len(metadata))
    for row, arm in enumerate(ARMS):
        xy = umaps[arm]
        for ax, key in zip(axes[row], ("dataset", "broad_cell_type", "diagnosis", "coarse_region")):
            categories = sorted(metadata[key].unique())
            for i, category in enumerate(categories):
                pick = order[metadata[key].to_numpy()[order] == category]
                ax.scatter(xy[pick, 0], xy[pick, 1], s=.6, alpha=.55, linewidths=0,
                           rasterized=True, color=plt.get_cmap("tab10")(i), label=category)
            ax.set(title=f"{arm}: {key}", xticks=[], yticks=[])
            ax.legend(markerscale=5, fontsize=7, frameon=False)
    save(fig, "umap_gnn_on_off")
    limitations = [
        "SysVI was fitted transductively on all 96 donors: E2 test-donor evaluation is not a fully held-out integration test.",
        "Original donor linking is inherited; three donors have mixed original ASD/Dup15q cell labels. Frozen donor_split.tsv diagnosis is used explicitly without excluding donors.",
        "The original 20 test donors, including only three Dup15q donors, are reused; no new confirmatory cohort or causal perturbation validation is claimed.",
        "Both E1 priors were previously trained on external knowledge only; no new E1 optimization or patient-label input to the forward pass is performed.",
        "Both arms share the same trainable SysVI30-to128 projector architecture; (standardized gene128 + projected standardized SysVI30)/sqrt2 keeps the original v1 E2 input128 unchanged.",
        "Differences reflect removal of the E1 message-passing block, including its associated parameter count; all shared SysVI channels and E2 settings are held fixed."]
    report_value = {"complete": True, "execution_binding": binding, "classes": list(CLASSES),
        "runs_completed": 6, "seed_metrics": tests.to_dict(orient="records"),
        "paired_auc_interval": interval, "knn_geometry": geometry, "limitations": limitations,
        "completed_KST": now()}
    atomic_json(report / "summary.json", report_value)
    lines = ["# SysVI ASD core: fixed-prior GNN on/off", "", "73,340 cells; 30,031 raw RNA genes; fixed original 96-donor split.",
             "", "Cache/scaler158 = frozen expression-prior128 + shared SysVI30. A trainable Linear30->128 + LayerNorm projector and sum/sqrt2 fusion preserve the original v1 E2 input128.", "",
             tests.to_markdown(index=False) if __import__("importlib.util").util.find_spec("tabulate") else tests.to_csv(index=False),
             "", "## Limitations", "", *[f"- {value}" for value in limitations], "", "## Figures", ""]
    lines.extend(f"![{path.stem}](figures/{path.name})" for path in sorted(figures.glob("*.png")))
    (report / "report.md").write_text("\n".join(lines) + "\n")
    artifacts = {str(path.relative_to(report)): sha(path) for path in report.rglob("*")
                 if path.is_file() and path.suffix in (".tsv", ".json", ".png", ".svg", ".md")
                 and path.name != "final_verification.json"}
    verification = {"complete": True, "runs_completed": 6, "execution_binding": binding,
        "paired_sampling_verified": True, "source_data_modified": False,
        "E1_new_updates": 0, "report": str(report / "report.md"), "artifacts_sha256": artifacts,
        "completed_KST": now()}
    atomic_json(report / "final_verification.json", verification)
    return verification


def run(root, settings, device, progress):
    """Called only after the supervisor's predecessor and physical GPU0 gates."""
    dirs = destinations(root, settings)
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    progress("sysvi_prior_preflight")
    evidence = preflight(root, settings)
    atomic_json(dirs["report"] / "input_verification.json", evidence)
    deps = dependencies(root, settings)
    prepared = prepare(root, settings, device, progress, evidence, deps)
    completed = train_grid(root, settings, device, progress, prepared, deps)
    progress("sysvi_prior_reporting")
    verification = report_results(root, settings, prepared, completed, progress)
    require(identity(settings["source_data"]) == evidence["source_identity"]["source_data"],
            "Original SysVI source changed during the new experiment")
    return verification
