"""Five graph compositions, three paired seeds, gated on physical GPU0 being free.

Reuse completed expression/SysVI preprocessing read-only. Every permitted run
trains fresh E1 and E2; never start density, text, weight or rewiring follow-ups.
"""
from __future__ import annotations

from datetime import datetime
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from . import workflow as shared

NAME = "edge_screen_20261202"
ARMS = ("R0", "R1", "R2", "R3", "R4")
SEEDS = (20261126, 20261127, 20261128)


def validate_settings(settings):
    if tuple(settings["arms"]) != ARMS or tuple(settings["seeds"]) != SEEDS:
        raise ValueError("Authorization is exactly R0–R4 x the three declared seeds")
    if (settings["first_encoder_updates"], settings["E2_updates"], settings["gg_budget"]) != (1000, 2580, 50000):
        raise ValueError("Fixed budgets are E1=1000, E2=2580, GG=50000")
    if settings["expected_runs"] != 15 or settings.get("automatic_followup_experiments") is not False:
        raise ValueError("No follow-up experiments are authorized")
    if settings["node_text_condition"] != "name_only" or settings["physical_gpu"] != 0:
        raise ValueError("Fixed disease-name input and physical GPU0 required")
    fixed = {"GG_relation_sample_size": 128, "DG_relation_sample_size": 128,
             "first_encoder_learning_rate": .001, "disease_attribute_weight": 1.,
             "primary_seed": SEEDS[0]}
    if any(settings.get(key) != expected for key, expected in fixed.items()):
        raise ValueError("Declared sampling/loss/learning-rate settings must match the fixed implementation")


class Progress:
    def __init__(self, folder, settings):
        self.folder = Path(folder)
        self.settings = settings
        self.started = time.monotonic()
        self.completed_runs = 0
        self.run_times = []

    def __call__(self, stage, **detail):
        value = dict(complete=False, stage=stage, updated_KST=shared.now(),
                     pid=os.getpid(), physical_gpu=0, model="v4", workflow=NAME,
                     completed_runs=self.completed_runs, total_runs=15,
                     elapsed_seconds=round(time.monotonic() - self.started, 2),
                     automatic_followup_experiments=False)
        if "elapsed_seconds" in detail:
            detail["training_elapsed_seconds"] = detail.pop("elapsed_seconds")
        value.update(detail)
        if self.run_times and not stage.startswith("waiting"):
            remaining = (15 - self.completed_runs) * sum(self.run_times) / len(self.run_times)
            value.update(estimated_remaining_seconds=round(remaining),
                ETA_KST=datetime.fromtimestamp(time.time() + remaining,
                    ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                ETA_basis="mean finished E1/readout/E2 duration; report time additional")
        else:
            value["ETA_basis"] = "GPU0 availability unknown; calibrate after first run" if stage.startswith("waiting") else "calibrating first complete run"
        shared.save(self.folder / "status.json", value)
        print(__import__("json").dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def copy_identical(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if shared.sha(source) != shared.sha(destination):
            raise ValueError(f"Read-only source snapshot changed: {destination}")
    else:
        temporary = destination.with_name(destination.name + ".partial")
        shutil.copy2(source, temporary)
        temporary.replace(destination)


def source_records(root, settings):
    """Pin reused mathematical implementations, counts-derived caches and row IDs."""
    root = Path(root)
    encoded = shared.resolve(root, settings["source_encoded_assets"])
    source = shared.resolve(root, settings["source_results"])
    files = {
        "metadata": shared.resolve(root, settings["source_metadata"]),
        "genes": shared.resolve(root, settings["source_genes"]),
        "expression_weights": source / "expression_weights.npz",
        "weights_manifest": source / "weights_manifest.json",
        "shared_sysvi": source / "shared_sysvi.npy",
        "source_protocol": source / "protocol_identity.json",
        "gene_features": encoded / "gene_features.npy",
        "disease_names": encoded / "name_features.npy",
        "original_relation_features": encoded / "relation_features.npy",
        "edge_screen_workflow": Path(__file__),
        "graph_preparation": root / "src/disease_text_views/edge_screen_assets.py",
        "gpu_gate": root / "src/disease_text_views/gpu0_queue.py",
        "shared_workflow": root / "src/disease_text_views/workflow.py",
        "E1_model": root / "src/disease_text_views/model.py",
        "v3_no_GNN": Path(settings["v3_root"]) / "src/no_gnn_prior/model.py",
        "v1_model": Path(settings["v1_root"]) / "src/disease_prior/model.py",
        "v1_objectives": Path(settings["v1_root"]) / "src/disease_prior/objectives.py",
        "sysvi_classifier": Path(settings["v1_root"]) / "src/sysvi_prior/model.py",
        "sysvi_helpers": Path(settings["v1_root"]) / "scripts/06_02_sysvi_prior_workflow.py",
        "training": Path(settings["v0_root"]) / "scripts/train_model.py",
        "base_helpers": Path(settings["v0_root"]) / "scripts/run_full_master_ablations.py",
        "expression_preparation": Path(settings["v0_root"]) / "scripts/data_preparation.py",
        "text_encoder": Path(settings["v0_root"]) / "src/biobert_graph_contrastive/priors.py",
    }
    return {key: shared.identity(path, True) for key, path in files.items()}


def prepare_cpu(root, settings, deps, progress):
    """Validate sources, graph composition and generic relation text without CUDA."""
    np, pd = deps["np"], deps["pd"]
    folders = shared.paths(root, settings)
    output = folders["output"]
    progress("preparing_graph_assets_CPU")
    from .edge_screen_assets import prepare_assets
    graph_manifest = prepare_assets(root, settings, progress=progress)
    if set(graph_manifest["arms"]) != set(ARMS) or not graph_manifest["complete"]:
        raise ValueError("Exactly five verified graph assets required")
    source = shared.resolve(root, settings["source_results"])
    meta_path = shared.resolve(root, settings["source_metadata"])
    gene_path = shared.resolve(root, settings["source_genes"])
    metadata = pd.read_csv(meta_path, sep="\t", keep_default_na=False)
    genes = tuple(pd.read_csv(gene_path, sep="\t", keep_default_na=False).gene_id.astype(str))
    if len(metadata) != 69740 or metadata.donor_id.nunique() != 93 or len(genes) != 30031:
        raise ValueError("Expected retained 69,740 cells, 93 donors and 30,031 genes")
    donor_counts = metadata.drop_duplicates("donor_id").model_split.value_counts().to_dict()
    if donor_counts != {"train": 55, "val": 19, "test": 19}:
        raise ValueError("Original donor folds changed")
    if metadata.donor_id.isin(shared.EXCLUDED).any():
        raise ValueError("Excluded mixed-diagnosis donors reappeared")
    view = deps["training"].training_view(metadata, 3)
    if len(view) != len(metadata) or not np.array_equal(view.cell_id, metadata.cell_id):
        raise ValueError("Cached expression row order is not the full retained cohort")
    for column in ("diagnosis", "cell_diagnosis_original", "source_row"):
        view[column] = metadata[column].to_numpy()
    wm = shared.read(source / "weights_manifest.json")
    if (not wm.get("complete") or wm["shape"] != [69740, 30031]
            or shared.identity(source / "expression_weights.npz") != wm["weights_identity"]):
        raise ValueError("Completed raw-count expression operator changed")
    copy_identical(meta_path, output / "metadata.tsv")
    copy_identical(gene_path, output / "genes.tsv")
    assets = shared.resolve(root, settings["source_encoded_assets"])
    for name, expected in shared.read(assets / "encoded_manifest.json")["outputs_sha256"].items():
        if shared.sha(assets / name) != expected:
            raise ValueError(f"Frozen source features changed: {name}")
    relation_folder = shared.resolve(root, settings["edge_assets"]) / "shared"
    relation_folder.mkdir(parents=True, exist_ok=True)
    relation_manifest = relation_folder / "manifest.json"
    text_identity = dict(text=settings["common_gg_relation_text"],
        BioBERT_path=str(Path(settings["biobert_path"]).resolve()),
        pooling="attention_mask_mean_including_special_tokens", max_length=256,
        original_DG_feature_sha256=shared.sha(assets / "relation_features.npy"))
    if relation_manifest.exists():
        rm = shared.read(relation_manifest)
        if rm["identity"] != text_identity or shared.sha(relation_folder / "relation_features.npy") != rm["sha256"]:
            raise ValueError("Shared generic relation feature cache changed")
    else:
        from prepare_prior import verify_biobert_assets
        from biobert_graph_contrastive.priors import encode_descriptions
        encoder_path = Path(settings["biobert_path"])
        verified = verify_biobert_assets(encoder_path)
        progress("encoding_shared_generic_GG_relation_CPU")
        gg, provenance = encode_descriptions(["generic_gene_relation"],
            [settings["common_gg_relation_text"]], model_name_or_path=encoder_path,
            device="cpu", batch_size=1, max_length=256, local_files_only=True,
            do_lower_case=False)
        gg = np.asarray(gg / np.linalg.norm(gg, axis=1, keepdims=True), dtype=np.float32)
        relation = np.concatenate((gg, np.load(assets / "relation_features.npy")[1:2]))
        shared.atomic_npy(relation_folder / "relation_features.npy", relation)
        shared.save(relation_manifest, dict(complete=True, identity=text_identity,
            sha256=shared.sha(relation_folder / "relation_features.npy"),
            encoder_assets=verified, provenance=provenance, device="cpu"))
    progress("validating_immutable_source_caches_CPU")
    records = source_records(root, settings)
    records["graph_manifest"] = shared.identity(Path(graph_manifest["manifest_path"]), True)
    records["shared_relation_features"] = shared.identity(relation_folder / "relation_features.npy", True)
    binding = shared.bind(output / "protocol_identity.json",
        dict(settings=settings, sources=records, expected_runs=15,
             automatic_followup_experiments=False, all_old_sources_read_only=True))
    shared.save(output / "data_validation.json", dict(complete=True, cells=len(metadata),
        donors=93, genes=30031, donor_split_counts=donor_counts, execution_binding=binding,
        source_preprocessing_reused_read_only=True, SysVI_fit_scope="all original96 donors",
        coexpression_from_train55_only=True, graph_seed=settings["graph_seed"],
        original_source_sha256={key: value["sha256"] for key, value in records.items()}))
    return dict(binding=binding, genes=genes, metadata=view, graph_manifest=graph_manifest,
        assets=assets, output=output, source=source,
        relation_features=relation_folder / "relation_features.npy", source_records=records)


def recheck_queued_sources(prepared):
    """A long GPU wait must not silently change the queued scientific inputs."""
    for name, record in prepared["source_records"].items():
        if shared.identity(record["path"], True) != record:
            raise ValueError(f"Queued source changed while waiting for GPU0: {name}")
    manifest = prepared["graph_manifest"]
    for filename, expected in manifest["outputs_sha256"].items():
        if shared.sha(Path(manifest["assets"]) / filename) != expected:
            raise ValueError(f"Queued graph asset changed while waiting for GPU0: {filename}")


def traced_relation_draws(model, generator, count=128):
    """Mirror sampled edge indices using a shadow RNG without changing training."""
    import torch
    shadow = torch.Generator(device="cpu")
    shadow.set_state(generator.get_state())
    seeds = torch.randint(0, 2**63 - 1, (3,), generator=shadow, device="cpu")
    result = []
    for index, total in ((1, model.gg_edge_index.shape[1]), (2, model.dg_edge_index.shape[1])):
        g = torch.Generator(device="cpu").manual_seed(int(seeds[index]))
        result.append(torch.randperm(total, generator=g)[:min(total, count)].numpy())
    return result


def train_prior(root, settings, prepared, arm, seed, deps, progress, device):
    np, torch, training = (deps[k] for k in ("np", "torch", "training"))
    folder = prepared["output"] / arm / f"seed_{seed}" / "prior"
    folder.mkdir(parents=True, exist_ok=True)
    graph = prepared["graph_manifest"]["arms"][arm]
    inputs = {name: Path(graph[name]) for name in ("gg_index", "gg_weight", "dg_index", "dg_weight")}
    binding = shared.bind(folder / "prior_identity.json", dict(
        protocol=prepared["binding"], arm=arm, seed=seed, updates=1000,
        graph_sha256={name: shared.sha(path) for name, path in inputs.items()},
        disease_input="name_only", relation_features_sha256=shared.sha(prepared["relation_features"])))
    marker = folder / "prior_manifest.json"
    if marker.exists() and shared.read(marker).get("complete"):
        previous = shared.read(marker)
        if previous["binding"] != binding:
            raise ValueError("Completed prior belongs to another graph/protocol")
        for name, expected in previous["outputs_sha256"].items():
            if shared.sha(folder / name) != expected:
                raise ValueError("Completed prior output changed")
        return np.load(folder / "gene_embeddings.npy"), np.load(folder / "disease_embeddings.npy")
    training.set_seed(seed)
    names = np.load(prepared["assets"] / "name_features.npy")
    model = deps["Prior"](np.load(prepared["assets"] / "gene_features.npy"), names,
        torch.as_tensor(np.load(inputs["gg_index"])), np.load(inputs["gg_weight"]),
        torch.as_tensor(np.load(inputs["dg_index"])), np.load(inputs["dg_weight"]),
        relation_features=np.load(prepared["relation_features"]), hidden_dim=128, layers=2,
        dropout=.1, disease_attribute_features=names,
        attribute_disease_indices=np.arange(2), attribute_view_indices=np.zeros(2, dtype=np.int64)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    gg_exposure = np.zeros(model.gg_edge_index.shape[1], dtype=np.int64)
    dg_exposure = np.zeros(model.dg_edge_index.shape[1], dtype=np.int64)
    last = folder / "last_state.pt"
    history, first = [], 1
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state["binding"] != binding:
            raise ValueError("E1 resume graph/protocol mismatch")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["generator"].cpu())
        torch.set_rng_state(state["torch_rng"].cpu())
        if torch.device(device).type == "cuda":
            torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
        history, first = state["history"], state["update"] + 1
        gg_exposure = np.asarray(state["gg_exposure"], dtype=np.int64)
        dg_exposure = np.asarray(state["dg_exposure"], dtype=np.int64)
    started = time.monotonic()
    for update in range(first, 1001):
        gg_sampled, dg_sampled = traced_relation_draws(model, generator)
        np.add.at(gg_exposure, gg_sampled, 1)
        np.add.at(dg_exposure, dg_sampled, 1)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = model.pretraining_loss(generator=generator, attribute_sample_size=256,
            relation_sample_size=128, temperature=.1, feature_weight=1.,
            attribute_weight=.1, relation_weight=1., disease_attribute_weight=1.,
            disease_attribute_samples_per_disease=8)
        if not torch.isfinite(losses["loss"]):
            raise ValueError("Nonfinite E1 loss")
        if (arm in ("R0", "R1") and float(losses["gg_relation_loss"]) != 0
                or arm == "R0" and float(losses["dg_relation_loss"]) != 0):
            raise ValueError("Absent edge branch unexpectedly contributed to loss")
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        row = dict(update=update, **{k: float(v.detach()) if torch.is_tensor(v) else v for k,v in losses.items()})
        history.append(row)
        if update % 25 == 0:
            progress("E1_training", arm=arm, seed=seed, update=update, target_updates=1000,
                loss=row["loss"], E1_elapsed_seconds=round(time.monotonic()-started, 2))
        if update % 100 == 0:
            training._save_checkpoint(last, dict(binding=binding, update=update,
                state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                generator=generator.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.device(device).type=="cuda" else [],
                history=history, gg_exposure=gg_exposure, dg_exposure=dg_exposure))
            deps["pd"].DataFrame(history).to_csv(folder / "training.tsv", sep="\t", index=False)
    frozen = model.export_frozen_prior()
    gene, disease = frozen.gene_embeddings.cpu().numpy(), frozen.disease_embeddings.cpu().numpy()
    shared.atomic_npy(folder / "gene_embeddings.npy", gene)
    shared.atomic_npy(folder / "disease_embeddings.npy", disease)
    shared.atomic_npy(folder / "gg_exposure.npy", gg_exposure)
    shared.atomic_npy(folder / "dg_exposure.npy", dg_exposure)
    training._save_checkpoint(folder / "first_encoder.pt", dict(model_name="v4_edge_screen",
        state_dict=model.cpu().state_dict(), architecture=model.architecture, arm=arm,
        seed=seed, execution_binding=binding, gene_ids=prepared["genes"],
        disease_labels=shared.CLASSES[1:], updates=1000))
    exposure = {}
    for kind, counts in (("GG",gg_exposure),("DG",dg_exposure)):
        exposure[kind] = dict(edges=len(counts), sampled_edge_occurrences=int(counts.sum()),
            unique_sampled_edges=int(np.count_nonzero(counts)),
            fraction_sampled=float(np.count_nonzero(counts)/len(counts)) if len(counts) else None)
        if int(counts.sum()) != min(len(counts),128)*1000:
            raise ValueError("Relation sampling exposure does not match fixed update budget")
    tracked = ("gene_embeddings.npy","disease_embeddings.npy","first_encoder.pt","training.tsv","gg_exposure.npy","dg_exposure.npy")
    shared.save(marker, dict(complete=True, binding=binding, arm=arm, seed=seed, updates=1000,
        genes=30031, diseases=2, no_GNN=True, BioBERT_frozen=True,
        patient_diagnoses_used=False, patient_expression_used=arm in ("R3","R4"),
        patient_expression_scope="train-only RNA-derived topology" if arm in ("R3","R4") else "none in E1",
        edge_weights="all1", disease_text="name_only", exposure=exposure,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        outputs_sha256={name:shared.sha(folder/name) for name in tracked}))
    del frozen, model, optimizer
    if torch.device(device).type == "cuda":torch.cuda.empty_cache()
    return gene,disease


def run_grid(root, settings, prepared, deps, progress, device):
    np, torch, training, base = (deps[k] for k in ("np","torch","training","base"))
    output = prepared["output"]
    train_settings = training.TrainingSettings(max_updates=2580,validation_every=258,
        patience=11,learning_rate=1e-4,contrastive_weight=.1,temperature=.1)
    trajectories = {str(seed):deps["core"].sampler_trajectory(training,prepared["metadata"],seed,
        dict(max_updates=2580,cells_per_bag=32,classification_min_cells=3,
             contrastive_min_cells=20,donors_per_class=2)) for seed in SEEDS}
    shared.save(output/"paired_sampling_protocol.json",trajectories)
    runs=[]
    for arm in ARMS:
        for seed in SEEDS:
            started=time.monotonic()
            folder=output/arm/f"seed_{seed}";folder.mkdir(parents=True,exist_ok=True)
            gene,disease=train_prior(root,settings,prepared,arm,seed,deps,progress,device)
            cache=shared.readouts(folder,prepared,gene,deps,progress,arm,seed,device)
            binding=shared.bind(folder/"run_identity.json",dict(protocol=prepared["binding"],
                arm=arm,seed=seed,E1_gene_sha256=base.array_sha(gene),
                E1_disease_sha256=base.array_sha(disease),settings=vars(train_settings),
                sampling_trajectory_sha256=trajectories[str(seed)]["trajectory_sha256"],
                readouts=shared.identity(folder/"readouts.npy",True)))
            manifest=folder/"run_manifest.json"
            cached=manifest.exists() and shared.read(manifest).get("complete")
            if cached:
                result=shared.read(manifest)
                if result["execution_binding"]!=binding:raise ValueError("Completed E2 protocol changed")
                for name,record in result["output_files"].items():
                    if shared.sha(folder/name)!=record["sha256"]:raise ValueError("Completed E2 output changed")
            else:
                training.set_seed(seed)
                model=deps["Classifier"](gene,disease,np.load(folder/"train_mean.npy"),
                    np.load(folder/"train_std.npy"),num_classes=3,sysvi_dim=30,
                    disease_dim=128,projection_dim=64,dropout=.1,initial_temperature=.1,
                    input_mode="expression_plus_projected_sysvi",sysvi_projector_dim=128,
                    projection_fusion="sum_sqrt2").to(device)
                base.assign_gene_ids(model,prepared["genes"])
                sampler=training.DonorBagSampler(cache,prepared["metadata"],num_classes=3,
                    seed=seed,cells_per_bag=32,classification_min_cells=3,
                    contrastive_min_cells=20,donors_per_class=2)
                result=training.optimize_model(model,cache,prepared["metadata"],folder,
                    device=device,seed=seed,settings=train_settings,sampler=sampler,
                    progress=lambda row:progress("E2_training",arm=arm,seed=seed,
                        **{k:v for k,v in row.items() if k not in ("stage","seed","model_name")}))
                if result["updates_completed"]!=2580:raise ValueError("Incomplete E2 budget")
                if shared.digest(sampler.state_dict())!=shared.digest(trajectories[str(seed)]["final_state"]):
                    raise ValueError("E2 sampling differs from paired protocol")
                for filename in ("best_model.pt","last_state.pt"):
                    checkpoint=torch.load(folder/filename,map_location="cpu",weights_only=False)
                    checkpoint.update(model_name="v4_edge_screen",model_class="sysvi_prior.model.SysVIPriorClassifier",
                        architecture=model.architecture,execution_binding=binding,
                        gene_ids=prepared["genes"],arm=arm,seed=seed)
                    if filename=="best_model.pt":
                        restored=deps["Classifier"].from_checkpoint(checkpoint).to(device).eval()
                        model.eval()
                        with torch.no_grad():
                            probe=torch.as_tensor(np.array(cache[:32],copy=True),device=device)
                            if not torch.equal(model.forward_readout_cells(probe)["cell_embedding"],
                                restored.forward_readout_cells(probe)["cell_embedding"]):
                                raise ValueError("Checkpoint exact reload failed")
                        del restored
                    training._save_checkpoint(folder/filename,checkpoint)
                tracked=["best_model.pt","last_state.pt","training.tsv","validation_history.json",
                    "test_donor_predictions.tsv","test_group_predictions.tsv",
                    "val_donor_predictions.tsv","val_group_predictions.tsv"]
                if seed==settings["primary_seed"]:
                    shared.export_or_verify_embeddings(model,cache,folder/"cell_embeddings.npy",deps,
                        device=device,progress=lambda row:progress("embedding_export",arm=arm,seed=seed,
                            **{k:v for k,v in row.items() if k not in ("stage","seed","model_name")}))
                    tracked.append("cell_embeddings.npy")
                result.update(complete=True,model_name="v4_edge_screen",arm=arm,variant=arm,
                    execution_binding=binding,cells=69740,genes=30031,
                    same_retained_donor_split=True,E1_newly_trained=True,E1_seed=seed,
                    source_data_modified=False,sysvi_is_transductive=True,
                    node_text_condition="name_only",edge_weights="all1",
                    generic_GG_relation=True,test_used_for_selection=False,
                    new_confirmatory_test_cohort=False,
                    run_elapsed_seconds=round(time.monotonic()-started,3),
                    output_files={name:shared.identity(folder/name,True) for name in tracked})
                shared.save(folder/"evaluation.json",result)
                shared.save(manifest,result)
                del model,sampler
                if torch.device(device).type=="cuda":torch.cuda.empty_cache()
            runs.append(dict(arm=arm,seed=seed,path=str(folder.resolve())))
            progress.completed_runs=len(runs)
            progress.run_times.append(float(result["run_elapsed_seconds"]))
            shared.save(output/"training_runs.json",dict(complete=False,runs=runs,
                expected_runs=15,execution_binding=prepared["binding"]))
            progress("run_complete",arm=arm,seed=seed)
    if len(runs)!=15:raise ValueError("Authorized run count is15")
    shared.save(output/"training_runs.json",dict(complete=True,runs=runs,expected_runs=15,
        E1_updates_per_run=1000,E2_updates_per_run=2580,completed_KST=shared.now(),
        automatic_followup_experiments=False,execution_binding=prepared["binding"]))


def execute(root,settings,prepare_only=False):
    validate_settings(settings)
    folders=shared.paths(root,settings)
    lock=(folders["report"]/"worker.lock").open("a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print("An edge-screen worker already holds this experiment lock",flush=True)
        return 0
    progress=Progress(folders["report"],settings)
    deps=shared.dependencies(root,settings)
    deps["torch"].set_num_threads(settings["torch_threads"])
    prepared=prepare_cpu(root,settings,deps,progress)
    if deps["torch"].cuda.is_initialized():
        raise RuntimeError("CPU preparation unexpectedly initialized CUDA before GPU0 was free")
    if prepare_only:
        progress("CPU_preflight_complete",execution_binding=prepared["binding"],training_started=False)
        return 0
    from .gpu0_queue import wait_for_gpu0, snapshot
    while True:
        lease=wait_for_gpu0(deps["lease"],progress,poll_seconds=settings["gpu0_poll_seconds"],
            confirm_seconds=settings["gpu0_confirm_seconds"],
            max_memory_mib=settings["gpu0_max_idle_memory_mib"],
            max_utilization=settings["gpu0_max_idle_utilization"])
        try:
            progress("rechecking_sources_after_GPU_wait")
            recheck_queued_sources(prepared)
            after=snapshot(max_memory_mib=settings["gpu0_max_idle_memory_mib"],
                max_utilization=settings["gpu0_max_idle_utilization"])
            if after["available"]:
                break
            progress("waiting_GPU0_became_busy_during_source_check",**after)
        except BaseException:
            lease.release()
            raise
        lease.release()
    try:
        with lease:
            gpu=deps["training"].require_gpu0("cuda:0")
            progress("GPU0_acquired_starting_15_runs",gpu=gpu)
            prepared["weights"]=deps["sparse"].load_npz(prepared["source"]/"expression_weights.npz")
            prepared["latent"]=deps["np"].load(prepared["source"]/"shared_sysvi.npy",mmap_mode="r")
            if prepared["weights"].shape!=(69740,30031) or prepared["latent"].shape!=(69740,30):
                raise ValueError("Reused expression/SysVI cache shape mismatch")
            run_grid(root,settings,prepared,deps,progress,"cuda:0")
    finally:lease.release()
    progress("evaluating_completed_15_runs")
    from .edge_screen_report import evaluate
    final=evaluate(root,settings,progress=progress)
    if not final["complete"]:raise ValueError("Final report verification incomplete")
    progress("complete",complete=True,completed_KST=shared.now(),report=str(folders["report"]/"report.md"))
    return 0


def worker_active(launch,script,config):
    try:
        value=shared.read(launch);pid=int(value["pid"]);base=Path("/proc")/str(pid)
        args=base.joinpath("cmdline").read_bytes().split(b"\0")
        state=base.joinpath("stat").read_text().rsplit(")",1)[1].split()[0]
        return state not in ("Z","X") and str(script).encode() in args and str(config).encode() in args
    except (OSError,ValueError,KeyError,IndexError):return False


def main(argv=None):
    import argparse
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=root)
    parser.add_argument("--config",type=Path,default=root/f"configs/{NAME}.json")
    parser.add_argument("--detach",action="store_true")
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--status",action="store_true")
    args=parser.parse_args(argv)
    args.root,args.config=args.root.resolve(),args.config.resolve()
    settings=shared.read(args.config);validate_settings(settings)
    folders=shared.paths(args.root,settings)
    if args.status:
        status=folders["report"]/"status.json"
        print(__import__("json").dumps(shared.read(status) if status.exists() else dict(stage="not_started"),
            ensure_ascii=False,indent=2))
        return 0
    if args.detach and not args.worker:
        script=args.root/"scripts/02_02_run_edge_screen.py"
        launch=folders["report"]/"launch.json"
        if worker_active(launch,script,args.config):
            print("The requested fifteen-run worker is already active")
            return 0
        command=[sys.executable,"-u",str(script),"--worker","--root",str(args.root),"--config",str(args.config)]
        if args.prepare_only:command.append("--prepare-only")
        logfile=folders["logs"]/"workflow.log"
        environment=dict(os.environ,CUDA_VISIBLE_DEVICES="0",OMP_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4",PYTHONUNBUFFERED="1")
        with logfile.open("a") as stream:
            child=subprocess.Popen(command,cwd=args.root,env=environment,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        shared.save(launch,dict(pid=child.pid,started_KST=shared.now(),command=command,
            log=str(logfile),survives_disconnect=True,expected_runs=15,
            wait_for_physical_gpu0=True,automatic_followup_experiments=False))
        print(__import__("json").dumps(shared.read(launch),ensure_ascii=False,indent=2))
        return 0
    try:return execute(args.root,settings,args.prepare_only)
    except BaseException as error:
        detail=dict(complete=False,stage="failed",error=repr(error),failed_KST=shared.now(),
            pid=os.getpid(),expected_runs=15,automatic_followup_experiments=False)
        shared.save(folders["report"]/"failure.json",detail)
        shared.save(folders["report"]/"status.json",detail)
        raise
