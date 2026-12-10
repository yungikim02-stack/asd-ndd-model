"""Provenance-bound disease text-view experiment on the fixed SysVI core.

Existing integration, source counts, old models and old reports are read-only.
Only the three explicitly excluded donors are removed from downstream rows;
SysVI is never refitted. Every new arm/seed trains both E1 and E2.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

NAME = "disease_text_views_20261202"
CLASSES = ("Control", "ASD", "Dup15q")
VIEWS = ("definition", "molecular", "cellular", "phenotype")
ARMS = ("legacy_v3", "name_only", *VIEWS, "all", "all_shuffled")
EXCLUDED = ("D_EXAMPLE001", "D_EXAMPLE002", "D_EXAMPLE003")


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                   allow_nan=False) + "\n")
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def identity(path, contents=False):
    path = Path(path).resolve()
    stat = path.stat()
    result = dict(path=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                  inode=stat.st_ino)
    if contents:
        result["sha256"] = sha(path)
    return result


def bind(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Immutable experiment binding changed: {path}")
    else:
        save(path, value)
    return digest(value)


def atomic_npy(path, value):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    os.replace(temporary, path)


def export_or_verify_embeddings(model, cache, path, deps, device, progress):
    """Recover an export completed before its final run manifest was written."""
    np, torch = deps["np"], deps["torch"]
    path = Path(path)
    if not path.exists():
        return deps["training"].export_cell_embeddings(model, cache, path,
            device=device, progress=progress)
    saved = np.load(path, mmap_mode="r", allow_pickle=False)
    if saved.shape != (len(cache), model.disease_dim) or saved.dtype != np.float32:
        raise ValueError("Uncommitted embedding export has an invalid shape/dtype")
    previous = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(cache), 16384):
                stop = min(start + 16384, len(cache))
                batch = torch.from_numpy(np.array(cache[start:stop], dtype=np.float32,
                                                 copy=True)).to(device)
                expected = model.forward_readout_cells(batch)["cell_embedding"].cpu().numpy()
                if not np.array_equal(saved[start:stop], expected):
                    raise ValueError("Uncommitted embedding export differs from the selected checkpoint")
        progress(dict(stage="cell_embedding_export_verified", processed_cells=len(cache),
                      total_cells=len(cache), reused_complete_export=True))
    finally:
        model.train(previous)


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def paths(root, settings):
    result = {key: resolve(root, settings[key]) for key in ("output", "report", "logs")}
    if any(not p.resolve().is_relative_to(Path(root).resolve()) for p in result.values()):
        raise ValueError("All new experiment outputs must remain inside v4")
    for p in result.values():
        p.mkdir(parents=True, exist_ok=True)
    return result


def dependencies(root, settings):
    project = Path(root).parents[1]
    for p in (project / "Common/src", project / "Model_development/v0/scripts",
              project / "Model_development/v0/src", project / "Model_development/v1/src",
              project / "Model_development/v3/src", Path(root) / "src"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import numpy as np
    import pandas as pd
    import torch
    import anndata as ad
    from scipy import sparse
    import train_model as training
    import run_full_master_ablations as base
    import data_preparation as preparation
    import gpu0_lease
    from sysvi_prior.model import SysVIPriorClassifier
    from disease_text_views.model import MultiViewNoGNNPrior
    file = project / "Model_development/v1/scripts/06_02_sysvi_prior_workflow.py"
    spec = importlib.util.spec_from_file_location("v4_readonly_sysvi_helpers", file)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    return dict(np=np, pd=pd, torch=torch, ad=ad, sparse=sparse, training=training,
                base=base, preparation=preparation, lease=gpu0_lease, core=core,
                Prior=MultiViewNoGNNPrior, Classifier=SysVIPriorClassifier)


def filtered_metadata(obs, split, core):
    """Retain original cell diagnoses, drop named donors, preserve original folds."""
    metadata, audit = core.adapt_metadata(obs, split)
    actual = set(metadata.loc[metadata.cell_diagnosis_original.ne(metadata.diagnosis), "donor_id"])
    mixed = set(metadata.groupby("donor_id").cell_diagnosis_original.nunique().loc[lambda x: x > 1].index)
    if not mixed <= set(EXCLUDED) or not set(EXCLUDED) <= set(metadata.donor_id):
        raise ValueError(f"Mixed diagnosis donor audit changed: {sorted(mixed | actual)}")
    keep = ~metadata.donor_id.isin(EXCLUDED)
    selected = metadata.loc[keep].copy().reset_index(drop=True)
    selected["source_row"] = selected.master_row
    selected["master_row"] = range(len(selected))
    if selected.donor_id.nunique() != 93 or len(selected) != 69740:
        raise ValueError("Expected user-approved 93 donors and 69,740 cells")
    if selected.drop_duplicates("donor_id").model_split.value_counts().to_dict() != {
            "train": 55, "val": 19, "test": 19}:
        raise ValueError("Original donor folds must be retained after exclusion")
    if selected.groupby("donor_id").diagnosis.nunique().max() != 1:
        raise ValueError("Unresolved retained donor diagnosis")
    return selected, audit


class Progress:
    def __init__(self, folder, settings):
        self.folder, self.settings = Path(folder), settings
        self.started = time.monotonic()
        self.completed_runs = 0
        self.run_times = []

    def __call__(self, stage, **detail):
        value = dict(complete=False, stage=stage, updated_KST=now(), pid=os.getpid(),
                     physical_gpu=0, model="v4", completed_runs=self.completed_runs,
                     total_runs=len(ARMS) * len(self.settings["seeds"]),
                     elapsed_seconds=round(time.monotonic() - self.started, 2))
        if "elapsed_seconds" in detail:
            detail["training_elapsed_seconds"] = detail.pop("elapsed_seconds")
        value.update(detail)
        if self.run_times:
            remaining = max(0, value["total_runs"] - self.completed_runs)
            seconds = float(sum(self.run_times) / len(self.run_times) * remaining)
            value["estimated_remaining_seconds"] = round(seconds)
            value["ETA_KST"] = datetime.fromtimestamp(time.time() + seconds,
                tz=ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
            value["ETA_basis"] = "mean completed E1+readout+E2 runs; report time additional"
        else:
            value["ETA_basis"] = "calibrating on the first complete run"
        save(self.folder / "status.json", value)
        print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def prepare(root, settings, deps, progress, device):
    np, pd, torch, ad, sparse = (deps[k] for k in ("np", "pd", "torch", "ad", "sparse"))
    folders = paths(root, settings)
    output, assets = folders["output"], resolve(root, settings["encoded_assets"])
    assets.mkdir(parents=True, exist_ok=True)
    curated = resolve(root, settings["text_assets"])
    manifest = read(curated / "manifest.json")
    if not manifest.get("complete"):
        raise ValueError("Curated source-backed text assets are not complete")
    source = Path(settings["source_data"])
    data = ad.read_h5ad(source, backed="r")
    try:
        if data.shape != (73340, 30031):
            raise ValueError("Unexpected source SysVI cohort shape")
        metadata, audit = filtered_metadata(data.obs,
            pd.read_csv(settings["source_split"], sep="\t", keep_default_na=False), deps["core"])
        genes = tuple(map(str, data.var_names))
        if len(set(genes)) != 30031:
            raise ValueError("All 30,031 unique RNA genes must remain")
        canonical = pd.read_csv(settings["canonical_gene_ids"], sep="\t", usecols=["gene_id"],
                                keep_default_na=False).gene_id.tolist()
        positions = deps["core"].map_gene_positions(genes, canonical)
        views = pd.read_csv(curated / "views.tsv", sep="\t", keep_default_na=False)
        if len(views) != 32 or set(views["view"]) != set(VIEWS):
            raise ValueError("Expected four balanced text snippets in every disease/view")
        counts = views.groupby(["class_label", "view"]).size()
        if len(counts) != 8 or not counts.eq(4).all():
            raise ValueError("Disease text view counts must be balanced")
        disease_nodes = pd.read_csv(Path(settings["external_assets"]) / "disease_nodes.tsv",
                                   sep="\t", keep_default_na=False)
        disease_positions = [int(disease_nodes.loc[disease_nodes.class_label.eq(c), "class_index"].iloc[0]) - 1
                             for c in CLASSES[1:]]
        source_priors = Path(settings["v0_root"]) / "assets/full_master_prior_20261126"
        source_record = dict(source_data=identity(source),
            source_split=identity(settings["source_split"], True),
            gene_order_sha256=deps["core"].names_sha(genes),
            selected_cell_order_sha256=deps["core"].names_sha(metadata.cell_id),
            curated_manifest=identity(curated / "manifest.json", True),
            curated_views=identity(curated / "views.tsv", True),
            gene_features=identity(settings["gene_features_source"], True),
            disease_features=identity(Path(settings["external_assets"]) / "disease_text_features.npy", True),
            disease_name_features=identity(Path(settings["external_assets"]) / "disease_name_features.npy", True),
            inherited_training=identity(Path(settings["v0_root"]) / "scripts/train_model.py", True),
            inherited_v3=identity(Path(settings["v3_root"]) / "src/no_gnn_prior/model.py", True),
            inherited_sources={name: identity(project_path, True) for name, project_path in (
                ("disease_prior_model", Path(settings["v1_root"]) / "src/disease_prior/model.py"),
                ("disease_prior_objectives", Path(settings["v1_root"]) / "src/disease_prior/objectives.py"),
                ("sysvi_classifier", Path(settings["v1_root"]) / "src/sysvi_prior/model.py"),
                ("sysvi_workflow", Path(settings["v1_root"]) / "scripts/06_02_sysvi_prior_workflow.py"),
                ("base_helpers", Path(settings["v0_root"]) / "scripts/run_full_master_ablations.py"),
                ("expression_preparation", Path(settings["v0_root"]) / "scripts/data_preparation.py"),
                ("text_encoding", Path(settings["v0_root"]) / "src/biobert_graph_contrastive/priors.py"))},
            new_E1=identity(Path(root) / "src/disease_text_views/model.py", True),
            workflow=identity(__file__, True))
        binding = bind(output / "protocol_identity.json",
            dict(settings=settings, sources=source_record, approved_excluded_donors=list(EXCLUDED),
                 patient_expression_used_by_E1=False, patient_labels_used_by_E1=False))
        metadata.to_csv(output / "metadata.tsv", sep="\t", index=False)
        audit.to_csv(output / "source_diagnosis_audit.tsv", sep="\t", index=False)
        pd.DataFrame({"gene_id": genes}).to_csv(output / "genes.tsv", sep="\t", index=False)
        save(output / "data_validation.json", dict(complete=True, source_cells=73340,
             retained_cells=len(metadata), source_donors=96, retained_donors=93,
             removed_cells=3600, excluded_donors=list(EXCLUDED),
             donor_split_counts=metadata.drop_duplicates("donor_id").model_split.value_counts().to_dict(),
             donor_class_counts=metadata.drop_duplicates("donor_id").diagnosis.value_counts().to_dict(),
             original_count_data_modified=False, original_sysvi_modified=False,
             source_diagnoses_preserved=True, sysvi_fit_scope="all original 96 donors; transductive",
             execution_binding=binding))
        marker = assets / "encoded_manifest.json"
        required = ("gene_features.npy", "name_features.npy", "legacy_features.npy",
                    "view_features.npy", "gg_index.npy", "gg_weight.npy",
                    "dg_index.npy", "dg_weight.npy", "relation_features.npy")
        if marker.exists() and read(marker).get("complete"):
            ready = read(marker)
            if ready["execution_binding"] != binding:
                raise ValueError("Prepared features belong to another protocol")
            for name in required:
                if sha(assets / name) != ready["outputs_sha256"][name]:
                    raise ValueError("Frozen encoded input changed")
        else:
            progress("preparing_external_knowledge")
            full = np.load(settings["gene_features_source"], mmap_mode="r", allow_pickle=False)
            atomic_npy(assets / "gene_features.npy", np.asarray(full[positions], dtype=np.float32))
            old = Path(settings["external_assets"])
            for target, filename in (("name_features.npy", "disease_name_features.npy"),
                                     ("legacy_features.npy", "disease_text_features.npy")):
                atomic_npy(assets / target, np.load(old / filename)[disease_positions])
            sys.path.insert(0, str(Path(settings["v0_root"]) / "scripts"))
            from prepare_prior import verify_biobert_assets
            from biobert_graph_contrastive.priors import encode_descriptions
            encoder_path = Path(settings["biobert_path"])
            encoder_identity = verify_biobert_assets(encoder_path)
            vectors, encoder_metadata = encode_descriptions(views.snippet_id.tolist(),
                views.text.tolist(), model_name_or_path=encoder_path, batch_size=16,
                max_length=256, device=device, local_files_only=True, do_lower_case=False)
            vectors = np.asarray(vectors / np.linalg.norm(vectors, axis=1, keepdims=True),
                                 dtype=np.float32)
            atomic_npy(assets / "view_features.npy", vectors)
            original = torch.load(source_priors / "first_encoder/first_encoder.pt",
                                  map_location="cpu", weights_only=True)
            if tuple(original["gene_ids"]) != tuple(canonical):
                raise ValueError("Original GG row order changed")
            full_gg = original["state_dict"]["edge_index"].numpy()
            full_weights = original["state_dict"]["edge_weight"].numpy()
            inverse = np.full(len(canonical), -1, dtype=np.int64)
            inverse[positions] = np.arange(len(genes))
            selected = (inverse[full_gg] >= 0).all(0)
            atomic_npy(assets / "gg_index.npy", inverse[full_gg[:, selected]])
            atomic_npy(assets / "gg_weight.npy", full_weights[selected])
            edges = pd.read_csv(old / "disease_gene_edges.tsv", sep="\t", keep_default_na=False)
            lookup = {g: i for i, g in enumerate(genes)}
            edges = edges.loc[edges.class_label.isin(CLASSES[1:]) & edges.gene_id.isin(lookup)].copy()
            dg = np.stack((edges.class_label.map({"ASD": 0, "Dup15q": 1}).to_numpy(dtype=np.int64),
                           edges.gene_id.map(lookup).to_numpy(dtype=np.int64)))
            atomic_npy(assets / "dg_index.npy", dg)
            atomic_npy(assets / "dg_weight.npy", edges.weight.to_numpy(dtype=np.float32))
            atomic_npy(assets / "relation_features.npy", np.load(old / "relation_text_features.npy"))
            save(marker, dict(complete=True, execution_binding=binding,
                 genes=len(genes), diseases=2, views=len(views), gg_edges=int(selected.sum()),
                 dg_edges=len(edges), dg_edges_by_disease=edges.class_label.value_counts().to_dict(),
                 encoder_assets=encoder_identity, encoder_metadata=encoder_metadata,
                 BioBERT_frozen=True, patient_expression_read_for_knowledge=False,
                 outputs_sha256={name: sha(assets / name) for name in required}))
        latent = np.asarray(data.obsm["X_sysvi"], dtype=np.float32)[metadata.source_row.to_numpy()]
        if latent.shape != (69740, 30) or not np.isfinite(latent).all():
            raise ValueError("Source SysVI shape/alignment changed")
        sidecar = Path(settings["sysvi_run_dir"])
        oldobs = pd.read_csv(sidecar / "obs.tsv", sep="\t", index_col=0, keep_default_na=False)
        side = np.load(sidecar / "embeddings.npy", mmap_mode="r")
        deps["core"].verify_latent_alignment(data.obs_names, np.asarray(data.obsm["X_sysvi"]), oldobs.index, side)
        atomic_npy(output / "shared_sysvi.npy", latent)
        # One bounded raw-count materialization reused across all new conditions.
        weight_file, weight_meta = output / "expression_weights.npz", output / "weights_manifest.json"
        if weight_meta.exists() and read(weight_meta).get("complete"):
            wm = read(weight_meta)
            if wm["execution_binding"] != binding or identity(weight_file) != wm["weights_identity"]:
                raise ValueError("Expression weight cache binding changed")
            weights = sparse.load_npz(weight_file)
        else:
            progress("preparing_shared_expression_weights")
            counts_matrix = sparse.csr_matrix(data.X[:])[metadata.source_row.to_numpy()].tocsr()
            counts_matrix.sum_duplicates()
            counts_matrix.eliminate_zeros()
            deps["core"].validate_raw_count_values(counts_matrix.data)
            totals = np.asarray(counts_matrix.sum(axis=1, dtype=np.float64)).ravel()
            if (totals <= 0).any():
                raise ValueError("Empty retained cell")
            weights = counts_matrix.astype(np.float32, copy=True)
            factors = np.repeat((10000. / totals).astype(np.float32), np.diff(weights.indptr))
            weights.data = np.log1p(weights.data * factors)
            del factors
            sums = np.asarray(weights.sum(1)).ravel()
            weights.data *= np.repeat(1. / sums, np.diff(weights.indptr))
            # Validate the new reusable operator against the inherited canonical GPU calculation.
            probe_gene = np.load(assets / "gene_features.npy")[:, :128]
            reference, _ = deps["preparation"].sparse_expression_readout(
                counts_matrix[:64], probe_gene, device=device)
            error = float(np.max(np.abs(weights[:64] @ probe_gene - reference)))
            if error > 2e-5:
                raise ValueError(f"Shared expression operator differs from canonical: {error}")
            sparse.save_npz(weight_file, weights, compressed=False)
            save(weight_meta, dict(complete=True, execution_binding=binding,
                 shape=list(weights.shape), nnz=int(weights.nnz), row_sum_max_error=float(
                 np.max(np.abs(np.asarray(weights.sum(1)).ravel() - 1))),
                 canonical_probe_max_abs_error=error, all_30031_genes_used=True,
                 weights_identity=identity(weight_file)))
            del counts_matrix
        view = deps["training"].training_view(metadata, 3)
        for col in ("diagnosis", "cell_diagnosis_original", "source_row"):
            view[col] = metadata[col].to_numpy()
        return dict(binding=binding, genes=genes, metadata=view, views=views, latent=latent,
                    weights=weights, assets=assets, output=output)
    finally:
        data.file.close()


def arm_attributes(arm, prepared, deps):
    np = deps["np"]
    names = np.load(prepared["assets"] / "name_features.npy")
    if arm == "legacy_v3":
        return np.load(prepared["assets"] / "legacy_features.npy"), None, None, None
    if arm == "name_only":
        return names, names, np.arange(2), np.zeros(2, dtype=np.int64)
    frame = prepared["views"]
    keep = frame["view"].eq(arm).to_numpy() if arm in VIEWS else np.ones(len(frame), dtype=bool)
    values = np.load(prepared["assets"] / "view_features.npy")[keep]
    ids = frame.loc[keep, "class_label"].map({"ASD": 0, "Dup15q": 1}).to_numpy(dtype=np.int64)
    view_ids = frame.loc[keep, "view"].map({key: i for i, key in enumerate(VIEWS)}).to_numpy(dtype=np.int64)
    if arm == "all_shuffled":
        ids = 1 - ids
    return names, values, ids, view_ids


def train_prior(root, settings, prepared, arm, seed, deps, progress, device):
    np, torch, training = (deps[k] for k in ("np", "torch", "training"))
    folder = prepared["output"] / arm / f"seed_{seed}" / "prior"
    folder.mkdir(parents=True, exist_ok=True)
    disease, attrs, ids, view_ids = arm_attributes(arm, prepared, deps)
    run_identity = dict(execution_binding=prepared["binding"], arm=arm, seed=seed,
        disease_inputs="legacy_name_plus_description" if arm == "legacy_v3" else "canonical_name_only",
        attribute_features_sha256=None if attrs is None else deps["base"].array_sha(attrs),
        attribute_disease_ids=None if ids is None else ids.tolist(),
        attribute_view_ids=None if view_ids is None else view_ids.tolist(),
        fixed_updates=settings["first_encoder_updates"], no_message_passing=True)
    binding = bind(folder / "prior_identity.json", run_identity)
    marker = folder / "prior_manifest.json"
    if marker.exists() and read(marker).get("complete"):
        finished = read(marker)
        if finished["binding"] != binding:
            raise ValueError("E1 complete cache belongs to another model")
        for name, h in finished["outputs_sha256"].items():
            if sha(folder / name) != h:
                raise ValueError("Completed E1 cache changed")
        return np.load(folder / "gene_embeddings.npy"), np.load(folder / "disease_embeddings.npy")
    training.set_seed(seed)
    asset = prepared["assets"]
    model = deps["Prior"](np.load(asset / "gene_features.npy"), disease,
        torch.as_tensor(np.load(asset / "gg_index.npy")), np.load(asset / "gg_weight.npy"),
        torch.as_tensor(np.load(asset / "dg_index.npy")), np.load(asset / "dg_weight.npy"),
        relation_features=np.load(asset / "relation_features.npy"), hidden_dim=128, layers=2,
        dropout=.1, disease_attribute_features=attrs, attribute_disease_indices=ids,
        attribute_view_indices=view_ids).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["first_encoder_learning_rate"],
                                  weight_decay=.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    last = folder / "last_state.pt"
    history, first = [], 1
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state["binding"] != binding:
            raise ValueError("E1 resume binding changed")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"].cpu())
        torch.set_rng_state(state["torch_rng"].cpu())
        if torch.device(device).type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda_rng"]])
        history, first = state["history"], state["update"] + 1
    started = time.monotonic()
    for update in range(first, settings["first_encoder_updates"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = model.pretraining_loss(generator=generator, attribute_sample_size=256,
            relation_sample_size=128, temperature=.1, feature_weight=1.,
            attribute_weight=.1, relation_weight=1.,
            disease_attribute_weight=settings["disease_attribute_weight"],
            disease_attribute_samples_per_disease=8)
        if not torch.isfinite(losses["loss"]):
            raise ValueError("Nonfinite E1 loss")
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        row = dict(update=update, **{k: float(v.detach()) if torch.is_tensor(v) else v
                                    for k, v in losses.items()})
        history.append(row)
        if update % 25 == 0:
            progress("E1_training", arm=arm, seed=seed, update=update,
                     target_updates=settings["first_encoder_updates"], loss=row["loss"],
                     E1_elapsed_seconds=round(time.monotonic() - started, 2))
        if update % 100 == 0 or update == settings["first_encoder_updates"]:
            training._save_checkpoint(last, dict(binding=binding, update=update,
                state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                generator=generator.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else [],
                history=history))
            deps["pd"].DataFrame(history).to_csv(folder / "training.tsv", sep="\t", index=False)
    frozen = model.export_frozen_prior()
    gene = frozen.gene_embeddings.cpu().numpy()
    disease = frozen.disease_embeddings.cpu().numpy()
    atomic_npy(folder / "gene_embeddings.npy", gene)
    atomic_npy(folder / "disease_embeddings.npy", disease)
    training._save_checkpoint(folder / "first_encoder.pt", dict(model_name="v4",
        state_dict=model.cpu().state_dict(), architecture=model.architecture, arm=arm, seed=seed,
        execution_binding=binding, gene_ids=prepared["genes"], disease_labels=CLASSES[1:],
        updates=settings["first_encoder_updates"]))
    tracked = ("gene_embeddings.npy", "disease_embeddings.npy", "first_encoder.pt", "training.tsv")
    save(marker, dict(complete=True, binding=binding, arm=arm, seed=seed,
        updates=settings["first_encoder_updates"], genes=len(gene), diseases=len(disease),
        no_GNN=True, BioBERT_frozen=True, patient_diagnoses_used=False,
        patient_expression_used=False, extra_loss_enabled=attrs is not None,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        outputs_sha256={name: sha(folder / name) for name in tracked}))
    del frozen, model, optimizer
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return gene, disease


def readouts(folder, prepared, gene, deps, progress, arm, seed, device):
    np, torch = deps["np"], deps["torch"]
    marker = folder / "readout_manifest.json"
    binding = digest(dict(protocol=prepared["binding"], gene_sha256=deps["base"].array_sha(gene)))
    names = ("readouts.npy", "train_mean.npy", "train_std.npy")
    if marker.exists() and read(marker).get("complete"):
        previous = read(marker)
        if previous["binding"] != binding or any(sha(folder / n) != previous["outputs_sha256"][n] for n in names):
            raise ValueError("Completed readout cache changed")
    else:
        weights, latent = prepared["weights"], prepared["latent"]
        values = np.empty((len(latent), 158), dtype=np.float32)
        embedding = torch.as_tensor(gene, dtype=torch.float32, device=device)
        with torch.no_grad():
            for start in range(0, len(latent), 4096):
                stop = min(start + 4096, len(latent))
                chunk = weights[start:stop]
                matrix = torch.sparse_csr_tensor(
                    torch.as_tensor(chunk.indptr.astype(np.int64), device=device),
                    torch.as_tensor(chunk.indices.astype(np.int64), device=device),
                    torch.as_tensor(chunk.data, device=device), size=chunk.shape, device=device)
                values[start:stop, :128] = torch.sparse.mm(matrix, embedding).cpu().numpy()
                values[start:stop, 128:] = latent[start:stop]
        mean, std = deps["core"].fit_train_scaler(values, prepared["metadata"], deps["base"])
        for name, value in zip(names, (values, mean, std)):
            atomic_npy(folder / name, value)
        save(marker, dict(complete=True, binding=binding, shape=list(values.shape),
            train_only_scaler=True, excluded_donors=list(EXCLUDED), sysvi_frozen=True,
            outputs_sha256={name: sha(folder / name) for name in names}))
        progress("readouts_complete", arm=arm, seed=seed, cells=len(values), genes=len(gene))
    return np.load(folder / "readouts.npy", mmap_mode="r")


def run_grid(root, settings, prepared, deps, progress, device):
    np, torch, training, base = (deps[k] for k in ("np", "torch", "training", "base"))
    output = prepared["output"]
    train_settings = training.TrainingSettings(max_updates=2580, validation_every=258,
        patience=11, learning_rate=1e-4, contrastive_weight=.1, temperature=.1)
    trajectories = {}
    for seed in settings["seeds"]:
        trajectories[str(seed)] = deps["core"].sampler_trajectory(training, prepared["metadata"], seed,
            dict(max_updates=2580, cells_per_bag=32, classification_min_cells=3,
                 contrastive_min_cells=20, donors_per_class=2))
    save(output / "paired_sampling_protocol.json", trajectories)
    runs = []
    for arm in settings["arms"]:
        for seed in settings["seeds"]:
            started = time.monotonic()
            folder = output / arm / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            gene, disease = train_prior(root, settings, prepared, arm, seed, deps, progress, device)
            cache = readouts(folder, prepared, gene, deps, progress, arm, seed, device)
            run_identity = dict(protocol=prepared["binding"], arm=arm, seed=seed,
                E1_gene_sha256=base.array_sha(gene), E1_disease_sha256=base.array_sha(disease),
                sampling_trajectory_sha256=trajectories[str(seed)]["trajectory_sha256"],
                settings=vars(train_settings), readouts=identity(folder / "readouts.npy", True))
            run_binding = bind(folder / "run_identity.json", run_identity)
            manifest = folder / "run_manifest.json"
            if manifest.exists() and read(manifest).get("complete"):
                result = read(manifest)
                if result["execution_binding"] != run_binding:
                    raise ValueError("Finished E2 belongs to another prior/protocol")
                for name, record in result["output_files"].items():
                    if sha(folder / name) != record["sha256"]:
                        raise ValueError("Completed E2 output bytes changed")
            else:
                training.set_seed(seed)
                model = deps["Classifier"](gene, disease, np.load(folder / "train_mean.npy"),
                    np.load(folder / "train_std.npy"), num_classes=3, sysvi_dim=30,
                    disease_dim=128, projection_dim=64, dropout=.1, initial_temperature=.1,
                    input_mode="expression_plus_projected_sysvi", sysvi_projector_dim=128,
                    projection_fusion="sum_sqrt2").to(device)
                base.assign_gene_ids(model, prepared["genes"])
                sampler = training.DonorBagSampler(cache, prepared["metadata"], num_classes=3,
                    seed=seed, cells_per_bag=32, classification_min_cells=3,
                    contrastive_min_cells=20, donors_per_class=2)
                result = training.optimize_model(model, cache, prepared["metadata"], folder,
                    device=device, seed=seed, settings=train_settings, sampler=sampler,
                    progress=lambda row: progress("E2_training", arm=arm, seed=seed,
                        **{k: v for k, v in row.items() if k not in ("stage", "seed", "model_name")}))
                if result["updates_completed"] != 2580:
                    raise ValueError("Fixed E2 budget was not completed")
                if digest(sampler.state_dict()) != digest(trajectories[str(seed)]["final_state"]):
                    raise ValueError("Actual E2 sample sequence differs from paired protocol")
                for name in ("best_model.pt", "last_state.pt"):
                    checkpoint = torch.load(folder / name, map_location="cpu", weights_only=False)
                    checkpoint.update(model_name="v4", model_class="sysvi_prior.model.SysVIPriorClassifier",
                        architecture=model.architecture, execution_binding=run_binding,
                        gene_ids=prepared["genes"], arm=arm, seed=seed)
                    if name == "best_model.pt":
                        restored = deps["Classifier"].from_checkpoint(checkpoint).to(device).eval()
                        model.eval()
                        with torch.no_grad():
                            probe = torch.as_tensor(np.array(cache[:32], copy=True), device=device)
                            first = model.forward_readout_cells(probe)["cell_embedding"]
                            second = restored.forward_readout_cells(probe)["cell_embedding"]
                            if not torch.equal(first, second):
                                raise ValueError("Checkpoint exact reload changed embeddings")
                        del restored
                    training._save_checkpoint(folder / name, checkpoint)
                tracked = ["best_model.pt", "last_state.pt", "training.tsv",
                    "validation_history.json", "test_donor_predictions.tsv", "test_group_predictions.tsv",
                    "val_donor_predictions.tsv", "val_group_predictions.tsv"]
                if seed == settings["primary_seed"]:
                    export_or_verify_embeddings(model, cache, folder / "cell_embeddings.npy", deps,
                        device=device, progress=lambda row: progress("embedding_export", arm=arm, seed=seed,
                            **{k: v for k, v in row.items() if k not in ("stage", "seed", "model_name")}))
                    tracked.append("cell_embeddings.npy")
                result.update(complete=True, model_name="v4", arm=arm, variant=arm,
                    execution_binding=run_binding, cells=len(prepared["metadata"]), genes=len(gene),
                    donor_policy="exclude_three_predeclared_mixed_donors",
                    same_retained_donor_split=True, E1_newly_trained=True, E1_seed=seed,
                    sysvi_is_transductive=True, test_used_for_selection=False,
                    source_data_modified=False, new_confirmatory_test_cohort=False,
                    output_files={name: identity(folder / name, True) for name in tracked})
                save(folder / "evaluation.json", result)
                save(manifest, result)
                del model, sampler
                if torch.device(device).type == "cuda":
                    torch.cuda.empty_cache()
            runs.append(dict(arm=arm, seed=seed, path=str(folder.resolve())))
            progress.completed_runs = len(runs)
            progress.run_times.append(time.monotonic() - started)
            save(output / "training_runs.json", dict(complete=False, runs=runs,
                 expected_runs=len(ARMS) * len(settings["seeds"]), execution_binding=prepared["binding"]))
            progress("run_complete", arm=arm, seed=seed)
    save(output / "training_runs.json", dict(complete=True, runs=runs,
        expected_runs=len(runs), E1_updates_per_run=1000, E2_updates_per_run=2580,
        completed_KST=now(), execution_binding=prepared["binding"]))
    return runs


def execute(root, settings, config_path):
    import fcntl
    root = Path(root).resolve()
    folders = paths(root, settings)
    lock = (folders["report"] / "worker.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    progress = Progress(folders["report"], settings)
    deps = dependencies(root, settings)
    deps["torch"].set_num_threads(settings["torch_threads"])
    curated = resolve(root, settings["text_assets"]) / "manifest.json"
    while not curated.exists() or not read(curated).get("complete"):
        progress("waiting_curated_text_assets", manifest=str(curated))
        time.sleep(15)
    lease = None
    while lease is None:
        lease = deps["lease"].try_acquire("v4_disease_text_views_20261202")
        if lease is None:
            progress("waiting_physical_gpu0_lease")
            time.sleep(15)
    try:
        deps["training"].require_gpu0("cuda:0")
        with lease:
            prepared = prepare(root, settings, deps, progress, "cuda:0")
            run_grid(root, settings, prepared, deps, progress, "cuda:0")
    finally:
        lease.release()
    progress("evaluating_and_writing_report")
    from disease_text_views.reporting import evaluate
    evaluate(root, settings, progress=progress)
    save(folders["report"] / "status.json", dict(complete=True, stage="complete",
        updated_KST=now(), pid=os.getpid(), total_runs=len(ARMS) * len(settings["seeds"]),
        completed_runs=len(ARMS) * len(settings["seeds"]),
        report=str(folders["report"] / "report.md")))
    return 0


def main(argv=None):
    import argparse
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--config", type=Path, default=root / f"configs/{NAME}.json")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)
    settings = read(args.config)
    folders = paths(args.root, settings)
    if args.status:
        status = folders["report"] / "status.json"
        print(json.dumps(read(status) if status.exists() else dict(stage="not_started"),
                         ensure_ascii=False, indent=2))
        return 0
    if args.detach and not args.worker:
        launch = folders["report"] / "launch.json"
        if launch.exists():
            pid = read(launch).get("pid")
            try:
                cmdline = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().replace("\0", " ")
                if str(Path(args.root).resolve()) in cmdline:
                    print(f"Existing worker {pid} is active")
                    return 0
            except OSError:
                pass
        logfile = folders["logs"] / "workflow.log"
        command = [sys.executable, "-u", str(Path(args.root) / "scripts/02_01_run_disease_views.py"),
                   "--worker", "--root", str(args.root), "--config", str(args.config)]
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="4",
                           OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
        with logfile.open("a") as stream:
            child = subprocess.Popen(command, cwd=args.root, env=environment,
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True)
        save(launch, dict(pid=child.pid, started_KST=now(), command=command,
                          log=str(logfile), survives_disconnect=True))
        print(json.dumps(read(launch), ensure_ascii=False, indent=2))
        return 0
    try:
        return execute(args.root, settings, args.config)
    except BaseException as error:
        save(folders["report"] / "failure.json", dict(stage="failed",
            error=repr(error), failed_KST=now(), pid=os.getpid()))
        raise
