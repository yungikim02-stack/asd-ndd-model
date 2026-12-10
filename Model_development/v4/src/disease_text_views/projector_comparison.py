"""Three projector architectures on one fixed external MAP-KG graph.

Only the E1 main projector changes. All original inputs, models and reports
remain read-only. Each arm/seed trains a fresh prior and E2 classifier.
"""
from __future__ import annotations

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from . import workflow as shared

NAME = "projector_comparison_20261202"
ARMS = ("simple", "mlp", "gated_residual")
SEEDS = (20261126, 20261127, 20261128)
GPU_UUID = "GPU-00000000-0000-4000-8000-000000000002"


def validate_settings(settings):
    if tuple(settings["arms"]) != ARMS or tuple(settings["seeds"]) != SEEDS:
        raise ValueError("Exactly simple/mlp/gated_residual and the three paired seeds are required")
    if settings["physical_gpu"] != 1 or settings["physical_gpu_uuid"] != GPU_UUID:
        raise ValueError("This experiment is explicitly assigned to physical GPU1")
    required = dict(expected_runs=9, first_encoder_updates=1000, E2_updates=2580,
                    gg_budget=50000, node_text_condition="name_only", primary_seed=SEEDS[0],
                    first_encoder_learning_rate=.001, disease_attribute_weight=1.,
                    GG_relation_sample_size=128, DG_relation_sample_size=128,
                    automatic_followup_experiments=False)
    if any(settings.get(key) != value for key, value in required.items()):
        raise ValueError("Graph, loss, sampling and training budgets must remain matched")
    if settings.get("graph_arm") != "R2" or settings.get("projector_output_dim") != 128:
        raise ValueError("Keep the fixed R2 graph and output dimension 128")
    if settings.get("BioBERT_frozen") is not True or settings.get("message_passing_layers") != 0:
        raise ValueError("The frozen BioBERT and no-GNN encoder must remain unchanged")
    if settings.get("projector_parameter_counts") != {"simple":98688,"mlp":887441,"gated_residual":887424}:
        raise ValueError("The declared parameter-matched comparison changed")
    if settings["common_gg_relation_text"] != "The two genes are biologically related.":
        raise ValueError("Use the already encoded shared relation text")
    for key, parent in (("output", "results"), ("report", "reports"), ("logs", "logs")):
        if settings[key] != f"{parent}/{NAME}":
            raise ValueError("New GPU1 results must use a separate experiment directory")


class Progress:
    def __init__(self, folder):
        self.folder, self.started = Path(folder), time.monotonic()
        self.completed_runs, self.run_times = 0, []

    def __call__(self, stage, **detail):
        value = dict(complete=False, stage=stage, updated_KST=shared.now(), pid=os.getpid(),
            physical_gpu=1, gpu_uuid=GPU_UUID, logical_device="cuda:0", workflow=NAME,
            completed_runs=self.completed_runs, total_runs=9,
            elapsed_seconds=round(time.monotonic()-self.started, 2))
        if "elapsed_seconds" in detail:
            detail["training_elapsed_seconds"] = detail.pop("elapsed_seconds")
        value.update(detail)
        if self.run_times:
            remaining = max(0, 9-self.completed_runs)*sum(self.run_times)/len(self.run_times)
            value.update(estimated_remaining_seconds=round(remaining),
                ETA_KST=datetime.fromtimestamp(time.time()+remaining, ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
                ETA_basis="mean completed fresh GPU1 E1/readout/E2 runs; report time additional")
        else:
            value["ETA_basis"] = "calibrating first fresh GPU1 run"
        shared.save(self.folder/"status.json", value)
        print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True)


def prepare(root, settings, deps, progress):
    from . import edge_screen
    np, pd = deps["np"], deps["pd"]
    folders = shared.paths(root, settings); output = folders["output"]
    assets = shared.resolve(root, settings["source_encoded_assets"])
    graph_assets = shared.resolve(root, settings["graph_assets"])
    graph_manifest = shared.read(graph_assets/"manifest.json")
    if not graph_manifest.get("complete"):
        raise ValueError("Existing matched graph assets must be complete")
    for name, expected in graph_manifest["outputs_sha256"].items():
        if shared.sha(graph_assets/name) != expected:
            raise ValueError("Existing graph assets changed")
    for arm in ("R2",):
        record = graph_manifest["arms"][arm]
        pairs = np.load(record["gg_index"], allow_pickle=False)
        if pairs.shape != (2,50000) or not np.all(np.load(record["gg_weight"]) == 1):
            raise ValueError("The fixed R2 graph requires 50,000 unit-weight GG pairs")
        if np.load(record["dg_index"]).shape != (2,918) or not np.all(np.load(record["dg_weight"]) == 1):
            raise ValueError("The fixed R2 graph requires 918 unit-weight DG pairs")
    source = shared.resolve(root, settings["source_results"])
    metadata = pd.read_csv(shared.resolve(root, settings["source_metadata"]), sep="\t", keep_default_na=False)
    genes = tuple(pd.read_csv(shared.resolve(root, settings["source_genes"]), sep="\t").gene_id.astype(str))
    if len(metadata)!=69740 or metadata.donor_id.nunique()!=93 or len(genes)!=30031:
        raise ValueError("Retained cohort/gene order changed")
    if metadata.drop_duplicates("donor_id").model_split.value_counts().to_dict()!={"train":55,"val":19,"test":19}:
        raise ValueError("Original donor split must remain 55/19/19")
    if metadata.donor_id.isin(shared.EXCLUDED).any():
        raise ValueError("Excluded mixed-diagnosis donors reappeared")
    view = deps["training"].training_view(metadata,3)
    if len(view)!=len(metadata) or not np.array_equal(view.cell_id,metadata.cell_id):
        raise ValueError("Frozen readout/metadata row order changed")
    for column in ("diagnosis","cell_diagnosis_original","source_row"):
        view[column] = metadata[column].to_numpy()
    for name in ("metadata.tsv","genes.tsv"):
        edge_screen.copy_identical(source/name,output/name)
    encoded = shared.read(assets/"encoded_manifest.json")
    for name,expected in encoded["outputs_sha256"].items():
        if shared.sha(assets/name)!=expected:
            raise ValueError("Frozen BioBERT/node assets changed")
    relation_features = graph_assets/"shared/relation_features.npy"
    relation = shared.read(graph_assets/"shared/manifest.json")
    if relation["identity"]["text"]!=settings["common_gg_relation_text"] or shared.sha(relation_features)!=relation["sha256"]:
        raise ValueError("Common graph relation embedding changed")
    progress("verifying_readonly_preprocessing_and_graphs_CPU")
    records = edge_screen.source_records(root,settings)
    records["gpu_gate"] = shared.identity(Path(root)/"src/disease_text_views/selected_gpu.py",True)
    records["projector_model"] = shared.identity(Path(root)/"src/disease_text_views/projector_model.py",True)
    records.update(execution_driver=shared.identity(__file__,True),
        graph_manifest=shared.identity(graph_assets/"manifest.json",True),
        generic_relation=shared.identity(relation_features,True),
        source_edge_config=shared.identity(shared.resolve(root,settings["source_edge_config"]),True))
    binding = shared.bind(output/"protocol_identity.json",dict(settings=settings,sources=records,
        physical_gpu=1,physical_gpu_uuid=GPU_UUID,expected_runs=9,old_models_reused=False,
        preprocessing_and_graph_assets_reused_read_only=True))
    wm = shared.read(source/"weights_manifest.json")
    if not wm.get("complete") or shared.identity(source/"expression_weights.npz")!=wm["weights_identity"]:
        raise ValueError("Frozen expression operator changed")
    from scipy import sparse
    weights = sparse.load_npz(source/"expression_weights.npz")
    latent = np.load(source/"shared_sysvi.npy",mmap_mode="r")
    if weights.shape!=(69740,30031) or latent.shape!=(69740,30) or not np.isfinite(latent).all():
        raise ValueError("Frozen RNA/SysVI cache shape changed")
    shared.save(output/"data_validation.json",dict(complete=True,cells=69740,donors=93,genes=30031,
        donor_split_counts={"train":55,"val":19,"test":19},physical_gpu=1,
        execution_binding=binding,SysVI_fit_scope="all original96 donors, frozen",
        graph_arm="R2",external_graph_only=True,all_sources_read_only=True))
    return dict(binding=binding,genes=genes,metadata=view,graph_manifest=graph_manifest,
        assets=assets,output=output,source=source,relation_features=relation_features,
        source_records=records,weights=weights,latent=latent)


def train_prior(root, settings, prepared, arm, seed, deps, progress, device):
    from . import edge_screen
    np, torch, training = (deps[k] for k in ("np", "torch", "training"))
    folder = prepared["output"] / arm / f"seed_{seed}" / "prior"
    folder.mkdir(parents=True, exist_ok=True)
    graph = prepared["graph_manifest"]["arms"]["R2"]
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
        dropout=.1, projector_variant=arm, disease_attribute_features=names,
        attribute_disease_indices=np.arange(2), attribute_view_indices=np.zeros(2, dtype=np.int64)).to(device)
    projector_parameters = sum(p.numel() for p in model.encoder.project.parameters() if p.requires_grad)
    if projector_parameters != settings["projector_parameter_counts"][arm]:
        raise ValueError("Unexpected main projector parameter count")
    retained = {key:deps["base"].array_sha(value.detach().cpu().numpy())
        for key,value in model.named_parameters() if not key.startswith("encoder.project.")}
    retained_sha = shared.digest(retained)
    progress("E1_initialized",arm=arm,seed=seed,projector_parameters=projector_parameters,
        retained_initialization_sha256=retained_sha)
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
        gg_sampled, dg_sampled = edge_screen.traced_relation_draws(model, generator)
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
    training._save_checkpoint(folder / "first_encoder.pt", dict(model_name="v4_projector_comparison",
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
        patient_diagnoses_used=False, patient_expression_used=False,
        patient_expression_scope="none in E1",
        edge_weights="all1", disease_text="name_only", exposure=exposure,
        projector_variant=arm, projector_parameters=projector_parameters,
        projector_architecture=model.architecture, retained_initialization_sha256=retained_sha,
        elapsed_seconds=round(time.monotonic()-started,3),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        outputs_sha256={name:shared.sha(folder/name) for name in tracked}))
    del frozen, model, optimizer
    if torch.device(device).type == "cuda":torch.cuda.empty_cache()
    return gene,disease


def fit_E2(root,settings,prepared,deps,progress,gpu,arm,seed,gene,disease,cache,trajectory):
    np,torch,training,base = (deps[k] for k in ("np","torch","training","base"))
    folder=prepared["output"]/arm/f"seed_{seed}";folder.mkdir(parents=True,exist_ok=True)
    train_settings=training.TrainingSettings(max_updates=2580,validation_every=258,
        patience=11,learning_rate=1e-4,contrastive_weight=.1,temperature=.1)
    binding=shared.bind(folder/"run_identity.json",dict(protocol=prepared["binding"],
        arm=arm,seed=seed,E1_gene_sha256=base.array_sha(gene),E1_disease_sha256=base.array_sha(disease),
        physical_gpu=1,physical_gpu_uuid=GPU_UUID,settings=vars(train_settings),
        sampling_trajectory_sha256=trajectory["trajectory_sha256"],
        readouts=shared.identity(folder/"readouts.npy",True)))
    marker=folder/"run_manifest.json"
    if marker.exists() and shared.read(marker).get("complete"):
        previous=shared.read(marker)
        if previous["execution_binding"]!=binding or previous["physical_gpu"]!=1:
            raise ValueError("Completed GPU1 model belongs to another protocol/device")
        for filename,record in previous["output_files"].items():
            if shared.sha(folder/filename)!=record["sha256"]:
                raise ValueError("Completed GPU1 model output changed")
        return previous
    training.set_seed(seed)
    model=deps["Classifier"](gene,disease,np.load(folder/"train_mean.npy"),np.load(folder/"train_std.npy"),
        num_classes=3,sysvi_dim=30,disease_dim=128,projection_dim=64,dropout=.1,
        initial_temperature=.1,input_mode="expression_plus_projected_sysvi",
        sysvi_projector_dim=128,projection_fusion="sum_sqrt2").to("cuda:0")
    base.assign_gene_ids(model,prepared["genes"])
    sampler=training.DonorBagSampler(cache,prepared["metadata"],num_classes=3,seed=seed,
        cells_per_bag=32,classification_min_cells=3,contrastive_min_cells=20,donors_per_class=2)
    E2_started=time.monotonic()
    result=training.optimize_model(model,cache,prepared["metadata"],folder,device="cuda:0",seed=seed,
        settings=train_settings,sampler=sampler,progress=lambda row:progress("E2_training",arm=arm,seed=seed,
            **{k:v for k,v in row.items() if k not in ("stage","seed","model_name")}))
    if result["updates_completed"]!=2580 or shared.digest(sampler.state_dict())!=shared.digest(trajectory["final_state"]):
        raise ValueError("Fixed E2 updates or paired donor sequence changed")
    for filename in ("best_model.pt","last_state.pt"):
        checkpoint=torch.load(folder/filename,map_location="cpu",weights_only=False)
        checkpoint.update(model_name="v4_projector_comparison",model_class="sysvi_prior.model.SysVIPriorClassifier",
            architecture=model.architecture,execution_binding=binding,gene_ids=prepared["genes"],
            arm=arm,seed=seed,physical_gpu=1,gpu_identity=gpu)
        if filename=="best_model.pt":
            restored=deps["Classifier"].from_checkpoint(checkpoint).to("cuda:0").eval();model.eval()
            with torch.no_grad():
                probe=torch.as_tensor(np.array(cache[:32],copy=True),device="cuda:0")
                if not torch.equal(model.forward_readout_cells(probe)["cell_embedding"],
                                   restored.forward_readout_cells(probe)["cell_embedding"]):
                    raise ValueError("Exact checkpoint reload changed selected embeddings")
            del restored
        training._save_checkpoint(folder/filename,checkpoint)
    tracked=["best_model.pt","last_state.pt","training.tsv","validation_history.json",
        "test_donor_predictions.tsv","test_group_predictions.tsv","val_donor_predictions.tsv","val_group_predictions.tsv"]
    if seed==settings["primary_seed"]:
        shared.export_or_verify_embeddings(model,cache,folder/"cell_embeddings.npy",deps,
            device="cuda:0",progress=lambda row:progress("embedding_export",arm=arm,seed=seed,
                **{k:v for k,v in row.items() if k not in ("stage","seed","model_name")}))
        tracked.append("cell_embeddings.npy")
    shared.save(folder/"gpu_identity.json",gpu);tracked.append("gpu_identity.json")
    prior_meta = shared.read(folder/"prior/prior_manifest.json")
    result.update(projector_variant=arm, projector_parameters=prior_meta["projector_parameters"],
        E1_trainable_parameters=prior_meta["trainable_parameters"],
        E2_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        E1_elapsed_seconds=prior_meta["elapsed_seconds"],
        E2_elapsed_seconds=round(time.monotonic()-E2_started,3))
    result.update(complete=True,model_name="v4_projector_comparison",arm=arm,variant=arm,
        execution_binding=binding,cells=69740,genes=30031,physical_gpu=1,gpu_identity=gpu,
        same_retained_donor_split=True,E1_newly_trained=True,E1_seed=seed,
        source_data_modified=False,sysvi_is_transductive=True,node_text_condition="name_only",
        edge_weights="all1",generic_GG_relation=True,test_used_for_selection=False,
        new_confirmatory_test_cohort=False,device_rerun_of_existing_protocol=False,
        output_files={name:shared.identity(folder/name,True) for name in tracked})
    del model,sampler
    torch.cuda.empty_cache()
    return result


def run_grid(root,settings,prepared,deps,progress,gpu):
    from . import edge_screen
    training=deps["training"];output=prepared["output"]
    trajectories={str(seed):deps["core"].sampler_trajectory(training,prepared["metadata"],seed,
        dict(max_updates=2580,cells_per_bag=32,classification_min_cells=3,
             contrastive_min_cells=20,donors_per_class=2)) for seed in SEEDS}
    shared.save(output/"paired_sampling_protocol.json",trajectories)
    runs=[]
    for arm in ARMS:
        for seed in SEEDS:
            deps["torch"].cuda.reset_peak_memory_stats()
            started=time.monotonic();folder=output/arm/f"seed_{seed}";folder.mkdir(parents=True,exist_ok=True)
            gene,disease=train_prior(root,settings,prepared,arm,seed,deps,progress,"cuda:0")
            pm=shared.read(folder/"prior/prior_manifest.json")
            pm.update(physical_gpu=1,gpu_identity=gpu,device_rerun_of_existing_protocol=False)
            shared.save(folder/"prior/prior_manifest.json",pm)
            cache=shared.readouts(folder,prepared,gene,deps,progress,arm,seed,"cuda:0")
            result=fit_E2(root,settings,prepared,deps,progress,gpu,arm,seed,gene,disease,cache,trajectories[str(seed)])
            result["peak_cuda_allocated_mib"]=round(deps["torch"].cuda.max_memory_allocated()/(1024**2),3)
            if "run_elapsed_seconds" not in result:
                result["run_elapsed_seconds"]=round(time.monotonic()-started,3)
            shared.save(folder/"evaluation.json",result);shared.save(folder/"run_manifest.json",result)
            runs.append(dict(arm=arm,seed=seed,path=str(folder.resolve())))
            progress.completed_runs=len(runs);progress.run_times.append(result["run_elapsed_seconds"])
            shared.save(output/"training_runs.json",dict(complete=False,runs=runs,expected_runs=9,
                physical_gpu=1,execution_binding=prepared["binding"]))
            progress("run_complete",arm=arm,seed=seed)
    # Both knowledge and donor draws are paired; retained initial weights match.
    import numpy as np
    for seed in SEEDS:
        records = [shared.read(output/arm/f"seed_{seed}"/"prior/prior_manifest.json") for arm in ARMS]
        if len({row["retained_initialization_sha256"] for row in records}) != 1:
            raise ValueError("Nonprojector E1 initialization differs between arms")
        for kind in ("gg_exposure.npy","dg_exposure.npy"):
            baseline = np.load(output/ARMS[0]/f"seed_{seed}"/"prior"/kind)
            for arm in ARMS[1:]:
                if not np.array_equal(baseline,np.load(output/arm/f"seed_{seed}"/"prior"/kind)):
                    raise ValueError("Paired E1 relation exposure differs")
    shared.save(output/"training_runs.json",dict(complete=True,runs=runs,expected_runs=9,
        physical_gpu=1,gpu_identity=gpu,E1_updates_per_run=1000,E2_updates_per_run=2580,
        completed_KST=shared.now(),paired_E1_index_exposure_verified=True,
        execution_binding=prepared["binding"],old_models_reused=False))


def execute(root,settings,prepare_only=False):
    validate_settings(settings);root=Path(root).resolve();folders=shared.paths(root,settings)
    lock=(folders["report"]/"worker.lock").open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    progress=Progress(folders["report"]);deps=shared.dependencies(root,settings)
    deps["torch"].set_num_threads(settings["torch_threads"])
    from .projector_model import ProjectorNoGNNPrior
    deps["Prior"] = ProjectorNoGNNPrior
    prepared=prepare(root,settings,deps,progress)
    if deps["torch"].cuda.is_initialized():raise RuntimeError("CPU preparation unexpectedly initialized CUDA")
    if prepare_only:
        progress("CPU_preflight_complete",training_started=False);return 0
    from .selected_gpu import acquire_selected_gpu,verify_selected_gpu
    with acquire_selected_gpu(root,1,GPU_UUID,progress,poll_seconds=settings["gpu_poll_seconds"],
                              confirm_seconds=settings["gpu_confirm_seconds"],owner=NAME):
        from .edge_screen import recheck_queued_sources
        recheck_queued_sources(prepared)
        gpu=verify_selected_gpu(1,GPU_UUID,torch_module=deps["torch"])
        shared.save(folders["report"]/"gpu_identity.json",gpu)
        progress("verified_physical_gpu1",gpu_identity=gpu)
        run_grid(root,settings,prepared,deps,progress,gpu)
    progress("evaluating_and_writing_report")
    from .projector_report import evaluate
    final=evaluate(root,settings,progress=progress)
    progress("complete",**final)
    return 0


def main(argv=None):
    import argparse
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=root)
    parser.add_argument("--config",type=Path,default=root/f"configs/{NAME}.json")
    parser.add_argument("--detach",action="store_true");parser.add_argument("--worker",action="store_true")
    parser.add_argument("--status",action="store_true");parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args(argv);settings=shared.read(args.config);validate_settings(settings)
    folders=shared.paths(args.root,settings)
    if args.status:
        path=folders["report"]/"status.json"
        print(json.dumps(shared.read(path) if path.exists() else {"stage":"not_started"},ensure_ascii=False,indent=2));return 0
    if args.detach and not args.worker:
        launch=folders["report"]/"launch.json"
        if launch.exists():
            prior=shared.read(launch)
            try:
                text=(Path("/proc")/str(prior["pid"])/"cmdline").read_bytes().decode().replace("\0"," ")
                if str(Path(args.root).resolve()) in text and "02_04_run_projector_comparison.py" in text:
                    print(json.dumps(prior,ensure_ascii=False,indent=2));return 0
            except OSError:pass
        command=[sys.executable,"-u",str(Path(args.root)/"scripts/02_04_run_projector_comparison.py"),
            "--worker","--root",str(args.root),"--config",str(args.config)]
        if args.prepare_only:command.append("--prepare-only")
        logfile=folders["logs"]/"workflow.log"
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU_UUID,CUDA_DEVICE_ORDER="PCI_BUS_ID",
            OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4",MKL_NUM_THREADS="4",PYTHONUNBUFFERED="1")
        with logfile.open("a") as stream:
            child=subprocess.Popen(command,cwd=args.root,env=env,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        shared.save(launch,dict(pid=child.pid,started_KST=shared.now(),command=command,
            physical_gpu=1,gpu_uuid=GPU_UUID,CUDA_VISIBLE_DEVICES=GPU_UUID,
            log=str(logfile),survives_disconnect=True,expected_runs=9))
        print(json.dumps(shared.read(launch),ensure_ascii=False,indent=2));return 0
    try:return execute(args.root,settings,args.prepare_only)
    except BaseException as error:
        shared.save(folders["report"]/"failure.json",dict(complete=False,stage="failed",
            error=repr(error),failed_KST=shared.now(),pid=os.getpid(),physical_gpu=1))
        raise
