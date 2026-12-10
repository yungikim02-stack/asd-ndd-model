"""Six fresh, paired graph fits on explicitly selected physical GPU1.

Reuse immutable graph/preprocessing assets and mathematical functions; preserve
all GPU0 runs, guards and active processes. This is a device rerun on the same
cohort, not a new independent validation cohort.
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

NAME = "graph_comparison_gpu1_20261202"
ARMS = ("R2", "R3")
SEEDS = (20261126, 20261127, 20261128)
GPU_UUID = "GPU-00000000-0000-4000-8000-000000000002"


def validate_settings(settings):
    if tuple(settings["arms"]) != ARMS or tuple(settings["seeds"]) != SEEDS:
        raise ValueError("Exactly R2/R3 and the three paired seeds are required")
    if settings["physical_gpu"] != 1 or settings["physical_gpu_uuid"] != GPU_UUID:
        raise ValueError("This experiment is explicitly assigned to physical GPU1")
    required = dict(expected_runs=6, first_encoder_updates=1000, E2_updates=2580,
                    gg_budget=50000, node_text_condition="name_only", primary_seed=SEEDS[0],
                    first_encoder_learning_rate=.001, disease_attribute_weight=1.,
                    GG_relation_sample_size=128, DG_relation_sample_size=128,
                    automatic_followup_experiments=False)
    if any(settings.get(key) != value for key, value in required.items()):
        raise ValueError("Graph, loss, sampling and training budgets must remain matched")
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
            completed_runs=self.completed_runs, total_runs=6,
            elapsed_seconds=round(time.monotonic()-self.started, 2))
        if "elapsed_seconds" in detail:
            detail["training_elapsed_seconds"] = detail.pop("elapsed_seconds")
        value.update(detail)
        if self.run_times:
            remaining = max(0, 6-self.completed_runs)*sum(self.run_times)/len(self.run_times)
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
    for arm in ARMS:
        record = graph_manifest["arms"][arm]
        pairs = np.load(record["gg_index"], allow_pickle=False)
        if pairs.shape != (2,50000) or not np.all(np.load(record["gg_weight"]) == 1):
            raise ValueError("Both graph arms need 50,000 unit-weight GG pairs")
        if np.load(record["dg_index"]).shape != (2,918) or not np.all(np.load(record["dg_weight"]) == 1):
            raise ValueError("Both graph arms need the same unit-weight DG prior")
    for kind in ("dg_index", "dg_weight"):
        if not np.array_equal(np.load(graph_manifest["arms"]["R2"][kind]),
                              np.load(graph_manifest["arms"]["R3"][kind])):
            raise ValueError("Disease-gene inputs differ across graph arms")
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
    records.update(execution_driver=shared.identity(__file__,True),
        graph_manifest=shared.identity(graph_assets/"manifest.json",True),
        generic_relation=shared.identity(relation_features,True),
        source_edge_config=shared.identity(shared.resolve(root,settings["source_edge_config"]),True))
    binding = shared.bind(output/"protocol_identity.json",dict(settings=settings,sources=records,
        physical_gpu=1,physical_gpu_uuid=GPU_UUID,expected_runs=6,old_models_reused=False,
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
        coexpression_from_train55_only=True,all_sources_read_only=True))
    return dict(binding=binding,genes=genes,metadata=view,graph_manifest=graph_manifest,
        assets=assets,output=output,source=source,relation_features=relation_features,
        source_records=records,weights=weights,latent=latent)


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
    result=training.optimize_model(model,cache,prepared["metadata"],folder,device="cuda:0",seed=seed,
        settings=train_settings,sampler=sampler,progress=lambda row:progress("E2_training",arm=arm,seed=seed,
            **{k:v for k,v in row.items() if k not in ("stage","seed","model_name")}))
    if result["updates_completed"]!=2580 or shared.digest(sampler.state_dict())!=shared.digest(trajectory["final_state"]):
        raise ValueError("Fixed E2 updates or paired donor sequence changed")
    for filename in ("best_model.pt","last_state.pt"):
        checkpoint=torch.load(folder/filename,map_location="cpu",weights_only=False)
        checkpoint.update(model_name="v4_graph_comparison_gpu1",model_class="sysvi_prior.model.SysVIPriorClassifier",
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
    result.update(complete=True,model_name="v4_graph_comparison_gpu1",arm=arm,variant=arm,
        execution_binding=binding,cells=69740,genes=30031,physical_gpu=1,gpu_identity=gpu,
        same_retained_donor_split=True,E1_newly_trained=True,E1_seed=seed,
        source_data_modified=False,sysvi_is_transductive=True,node_text_condition="name_only",
        edge_weights="all1",generic_GG_relation=True,test_used_for_selection=False,
        new_confirmatory_test_cohort=False,device_rerun_of_existing_protocol=True,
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
            started=time.monotonic();folder=output/arm/f"seed_{seed}";folder.mkdir(parents=True,exist_ok=True)
            gene,disease=edge_screen.train_prior(root,settings,prepared,arm,seed,deps,progress,"cuda:0")
            pm=shared.read(folder/"prior/prior_manifest.json")
            pm.update(physical_gpu=1,gpu_identity=gpu,device_rerun_of_existing_protocol=True)
            shared.save(folder/"prior/prior_manifest.json",pm)
            cache=shared.readouts(folder,prepared,gene,deps,progress,arm,seed,"cuda:0")
            result=fit_E2(root,settings,prepared,deps,progress,gpu,arm,seed,gene,disease,cache,trajectories[str(seed)])
            if "run_elapsed_seconds" not in result:
                result["run_elapsed_seconds"]=round(time.monotonic()-started,3)
            shared.save(folder/"evaluation.json",result);shared.save(folder/"run_manifest.json",result)
            runs.append(dict(arm=arm,seed=seed,path=str(folder.resolve())))
            progress.completed_runs=len(runs);progress.run_times.append(result["run_elapsed_seconds"])
            shared.save(output/"training_runs.json",dict(complete=False,runs=runs,expected_runs=6,
                physical_gpu=1,execution_binding=prepared["binding"]))
            progress("run_complete",arm=arm,seed=seed)
    # Equal-size graph branches must consume the same sampled index exposure.
    import numpy as np
    for seed in SEEDS:
        for kind in ("gg_exposure.npy","dg_exposure.npy"):
            first=np.load(output/"R2"/f"seed_{seed}"/"prior"/kind)
            second=np.load(output/"R3"/f"seed_{seed}"/"prior"/kind)
            if not np.array_equal(first,second):raise ValueError("Paired E1 edge-index exposure differs")
    shared.save(output/"training_runs.json",dict(complete=True,runs=runs,expected_runs=6,
        physical_gpu=1,gpu_identity=gpu,E1_updates_per_run=1000,E2_updates_per_run=2580,
        completed_KST=shared.now(),paired_E1_index_exposure_verified=True,
        execution_binding=prepared["binding"],old_models_reused=False))


def execute(root,settings,prepare_only=False):
    validate_settings(settings);root=Path(root).resolve();folders=shared.paths(root,settings)
    lock=(folders["report"]/"worker.lock").open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    progress=Progress(folders["report"]);deps=shared.dependencies(root,settings)
    deps["torch"].set_num_threads(settings["torch_threads"])
    prepared=prepare(root,settings,deps,progress)
    if deps["torch"].cuda.is_initialized():raise RuntimeError("CPU preparation unexpectedly initialized CUDA")
    if prepare_only:
        progress("CPU_preflight_complete",training_started=False);return 0
    from .selected_gpu import acquire_selected_gpu,verify_selected_gpu
    with acquire_selected_gpu(root,1,GPU_UUID,progress,poll_seconds=settings["gpu_poll_seconds"],
                              confirm_seconds=settings["gpu_confirm_seconds"]):
        from .edge_screen import recheck_queued_sources
        recheck_queued_sources(prepared)
        gpu=verify_selected_gpu(1,GPU_UUID,torch_module=deps["torch"])
        shared.save(folders["report"]/"gpu_identity.json",gpu)
        progress("verified_physical_gpu1",gpu_identity=gpu)
        run_grid(root,settings,prepared,deps,progress,gpu)
    progress("evaluating_and_writing_report")
    from .gpu1_graph_report import evaluate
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
                if str(Path(args.root).resolve()) in text and "02_03_run_gpu1_graph_comparison.py" in text:
                    print(json.dumps(prior,ensure_ascii=False,indent=2));return 0
            except OSError:pass
        command=[sys.executable,"-u",str(Path(args.root)/"scripts/02_03_run_gpu1_graph_comparison.py"),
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
            log=str(logfile),survives_disconnect=True,expected_runs=6))
        print(json.dumps(shared.read(launch),ensure_ascii=False,indent=2));return 0
    try:return execute(args.root,settings,args.prepare_only)
    except BaseException as error:
        shared.save(folders["report"]/"failure.json",dict(complete=False,stage="failed",
            error=repr(error),failed_KST=shared.now(),pid=os.getpid(),physical_gpu=1))
        raise
