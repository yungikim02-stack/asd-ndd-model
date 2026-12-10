"""Evidence-based aggregation of completed P1/P2 production jobs.

The score order is fold mean within type, equal type mean, then seed mean.
Absent folds or seeds never become successful, lower-denominator macro scores.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import PROJECT, load_dataset, write_json
from .evaluation import _finite_json,EVALUATION_PROTOCOL
from .loaders import (run_encoder_backend,SCGAE_TORCH_BACKENDS,run_preprocessing_backend,
                      SCGAE_TORCH_SCALED_BACKEND,SCGAE_SCALED_PREPROCESSING)

MODELS = ["scnet", "scgnn", "scgae", "cgc", "gcn", "mlp"]
LABELS = {"scnet": "scNET", "scgnn": "scGNN 2.0", "scgae": "scGAE", "cgc": "CGCompass encoder",
          "gcn": "GCN baseline", "mlp": "MLP baseline", "pca50": "PCA50 reference"}
SEEDS = [20261111, 20261112, 20261113]
VERSIONS = {"P1": "p1_native_loss_v1", "P2": "p2_diagnosis_loss_v1"}
CGC_OFFICIAL_OPTIMIZER='cgc_official_optimizer_v1'


def main_run_qualification(manifest,pipeline,model):
    """Select declared corrected contracts without relabeling historical runs."""
    required={}
    if model=='scgae':
        required['preprocessing_backend']=SCGAE_SCALED_PREPROCESSING
        if pipeline=='P2':required['encoder_backend']=SCGAE_TORCH_SCALED_BACKEND
        reason='excluded_scgae_preprocessing_contract'
    elif pipeline=='P1' and model=='cgc':
        required['optimizer_backend']=CGC_OFFICIAL_OPTIMIZER
        reason='excluded_cgc_native_optimizer_contract'
    else:reason='qualified_current_contract'
    observed={key:(run_encoder_backend(None,manifest) if key=='encoder_backend' else manifest.get(key)) for key in required}
    qualified=all(observed[key]==value for key,value in required.items())
    return {'qualified':qualified,'reason':'qualified_current_contract' if qualified else reason,
            'required':required,'observed':observed}


def _json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _read(path):
    try:
        return pd.read_csv(path, sep="\t",dtype={"donor_id":str,"group_id":str})
    except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def _tag(frame, **values):
    result = frame.copy()
    for key, value in values.items():
        result[key] = value
    return result


def _concat(frames):
    return pd.concat([x for x in frames if not x.empty], ignore_index=True) if any(not x.empty for x in frames) else pd.DataFrame()


def _resource_fields(out,manifest):
    """Read actual execution provenance without rewriting original manifests."""
    out=Path(out)
    sidecar=_json(out/'training_device.json',{})
    backend=_json(out/'execution_backend.json',{})
    canonical=_json(out/'cpu_canonicalization.json',{})
    if manifest.get('device') is not None:
        device=str(manifest['device']);source='manifest.json'
    elif sidecar.get('device') is not None:
        device=str(sidecar['device']);source='training_device.json'
    elif backend.get('device') is not None:
        device=str(backend['device']);source='execution_backend.json'
    else:
        device='not_recorded_legacy';source='not_recorded'
    name=backend.get('backend','not_recorded_legacy_backend')
    encoder_backend=run_encoder_backend(out,manifest) if manifest else 'not_recorded'
    declared_optimizer=manifest.get('optimizer_backend')
    optimizer_details=manifest.get('optimizer',{})
    optimizer_source='derived_from_common_training_source'
    if declared_optimizer:
        optimizer_backend=str(declared_optimizer);optimizer_source='manifest.json.optimizer_backend'
    elif encoder_backend in SCGAE_TORCH_BACKENDS:
        optimizer_backend='torch.optim.AdamW'
    elif manifest.get('pipeline')=='P2':
        optimizer_backend='tensorflow.keras.AdamW' if manifest.get('model')=='scgae' else 'torch.optim.AdamW'
    elif manifest.get('pipeline')=='P1' and manifest.get('model') in {'scnet','scgnn','scgae','cgc'}:
        native_names={'scnet':'torch.optim.Adam (native scNET)','scgnn':'native scGNN stage-wise Adam',
                      'scgae':'TensorFlow Adam (native scGAE)','cgc':'torch.optim.Adam (legacy CGC preset mismatch)'}
        optimizer_backend=native_names[manifest['model']]
        optimizer_source='Common/provenance/p1_native_contract_audit_20261111/audit.json; source-derived, not an original manifest declaration'
    else:
        optimizer_backend='native_method_optimizer_or_not_recorded'
        optimizer_source='not_recorded'
    gpu=('cuda' in device.lower() or 'gpu' in device.lower())
    return {'training_device':device,'training_device_source':source,
            'encoder_backend':encoder_backend,'optimizer_backend':optimizer_backend,
            'optimizer_provenance_source':optimizer_source,
            'optimizer_contract_details':json.dumps(optimizer_details,ensure_ascii=False),
            'preprocessing_backend':run_preprocessing_backend(out,manifest),
            'physical_gpu':sidecar.get('physical_gpu'),'execution_backend':name,
            'activation_checkpointing':backend.get('activation_checkpointing',sidecar.get('activation_checkpointing',False)),
            'peak_own_gpu_mib':sidecar.get('peak_own_memory_mib'),
            'allocator_fraction':sidecar.get('allocator_fraction',backend.get('allocator_fraction')),
            'cuda_rng_resume_note':sidecar.get('cuda_rng_resume','not_recorded'),
            'recorded_device_conflict':bool(manifest.get('device') is not None and sidecar.get('device') is not None
                                            and str(manifest['device'])!=str(sidecar['device'])),
            'evaluation_device':'cpu' if not gpu or canonical.get('status')=='complete' else 'cpu_canonicalization_not_confirmed',
            'cpu_canonicalization_status':canonical.get('status','not_required_or_not_recorded_cpu_run' if not gpu else 'missing_for_gpu_run'),
            'gpu_cpu_readout_max_abs':canonical.get('gpu_vs_cpu_max_abs_error'),
            'elapsed_scope':'manifest_reported_training_elapsed_including_prior_resume_segments_when_present',
            'execution_backend_details':json.dumps(backend,ensure_ascii=False)}


def _table(frame, columns):
    if frame.empty:
        return "아직 완료된 결과가 없다."
    def format_value(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.4f}" if np.isfinite(value) else "—"
        return str(value).replace("|", "\\|")
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    lines.extend("| " + " | ".join(format_value(row.get(c, "")) for c in columns) + " |" for _, row in frame.iterrows())
    return "\n".join(lines)


def _conditional_auc_ci(predictions, repeats=1000, seed=20261111):
    """Velmeshev only; fixed predictions, paired donor blocks across all seeds/types."""
    primary = predictions.loc[predictions.predictor.eq("embedding")]
    groups = primary[["donor_id", "y", "split"]].drop_duplicates()
    if groups.groupby("donor_id").split.nunique().max() != 1:
        return None
    rng = np.random.default_rng(seed)
    strata = [f.donor_id.to_numpy() for _, f in groups.groupby(["split", "y"], observed=True)]
    donors = sorted(set(groups.donor_id))
    lookup = {donor: i for i, donor in enumerate(donors)}
    weights = np.zeros((repeats, len(donors)))
    for repeat in range(repeats):
        for block in strata:
            for donor in rng.choice(block, len(block), replace=True):
                weights[repeat, lookup[donor]] += 1
    values = []
    for _, part in primary.groupby(["seed", "split", "cell_type"], observed=True):
        positive = part.loc[part.y.eq(1)]
        negative = part.loc[part.y.eq(0)]
        pos = positive.donor_id.map(lookup).to_numpy()
        neg = negative.donor_id.map(lookup).to_numpy()
        p, n = positive.probability.to_numpy(), negative.probability.to_numpy()
        order = (p[:,None] > n[None,:]).astype(float) + .5*(p[:,None] == n[None,:])
        denominator = weights[:,pos].sum(axis=1)*weights[:,neg].sum(axis=1)
        values.append(np.einsum("bi,ij,bj->b",weights[:,pos],order,weights[:,neg])/denominator)
    # Complete jobs have the same 3 folds × 3 types × requested seeds, so this
    # equal mean is exactly fold→type→seed averaging, without pooling logits.
    null = np.mean(values,axis=0)
    return {"low": float(np.quantile(null, .025)), "high": float(np.quantile(null, .975)), "repeats": repeats,
            "scope": "fixed_checkpoints_probes_predictions_splits; donor_blocks_shared_across_seeds_and_types"}


def collect_runs(run_id="run_20261111", models=MODELS, seeds=SEEDS, datasets=("velmeshev", "perez")):
    status, metrics, predictions, purity, distributions, c3, c4, runtime = [], [], [], [], [], [], [], []
    input_audits, audit_status, c3_audits = [], [], []
    for pipeline in ["P1", "P2"]:
        for dataset in datasets:
            prepared = PROJECT / "Common/data/metadata/gnn_benchmark_v1" / dataset
            data = load_dataset(prepared)
            split_ids = [s["id"] for s in data["splits"]]
            types = set(data["manifest"]["cell_types"])
            base = PROJECT / "GNN_pilot" / pipeline / "results/benchmarks" / VERSIONS[pipeline] / run_id / dataset
            for model in models:
                for seed in seeds:
                    for split in (["all_splits"] if pipeline == "P1" else split_ids):
                        out = base / model / split / f"seed_{seed}"
                        tag = {"pipeline": pipeline, "dataset": dataset, "model": model, "seed": seed}
                        completion = _json(out / "completion.json", {})
                        manifest = _json(out / "manifest.json", {})
                        progress = _json(out / "status.json", {})
                        ev = out / "evaluation"
                        scores = _read(ev / "tables/within_split_metrics.tsv")
                        perturb = _json(ev / "metrics/perturbation.json", {})
                        evaluation_meta = _json(ev / "metrics/evaluation.json", {})
                        expected_splits = set(split_ids) if split == "all_splits" else {split}
                        score_valid = (not scores.empty and {"split", "cell_type", "predictor"}.issubset(scores.columns)
                                       and set(scores.loc[scores.predictor.eq("embedding"), "split"]) == expected_splits
                                       and all(set(p.cell_type) == types for _, p in scores.loc[scores.predictor.eq("embedding")].groupby("split")))
                        updates = manifest.get("optimizer_updates", manifest.get("completed_updates", progress.get("completed_updates", 0)))
                        perturb_tables = all((ev/"tables"/name).exists() and (ev/"tables"/name).stat().st_size > 0
                                             for name in ["c3_marker_effects.tsv","c4_target_effects.tsv"])
                        version_valid = (evaluation_meta.get("evaluation_protocol")==EVALUATION_PROTOCOL
                                         and perturb.get("evaluation_protocol")==EVALUATION_PROTOCOL)
                        qualification=main_run_qualification(manifest,pipeline,model)
                        complete = (completion.get("status") == "complete" and score_valid and perturb_tables and version_valid
                                    and qualification['qualified'] and perturb.get("status") in {"complete", "completed"} and updates == 3000)
                        phase = progress.get("state", progress.get("status", "pending"))
                        finalized=bool(completion) or manifest.get('status') in {'complete','completed'} or phase in {'complete','completed'}
                        current = (qualification['reason'] if finalized and not qualification['qualified'] else "complete" if complete else "obsolete_evaluation_protocol" if completion and not version_valid else "incomplete" if completion
                                   else "trained_pending_evaluation" if phase in {"complete", "completed"} else phase)
                        status.append({**tag, "split": split, "status": current, "completed_updates": updates,
                                       'main_qualified':qualification['qualified'],'qualification_reason':qualification['reason'],
                                       'required_contract':json.dumps(qualification['required'],ensure_ascii=False),
                                       'observed_contract':json.dumps(qualification['observed'],ensure_ascii=False),
                                       **_resource_fields(out,manifest),
                                       "evaluation_protocol":evaluation_meta.get("evaluation_protocol","unversioned_v1"),
                                       "perturbation_protocol":perturb.get("evaluation_protocol","unversioned_v1"),
                                       "expected_score_cells": len(expected_splits)*len(types),
                                       "observed_score_cells": int(scores.predictor.eq("embedding").sum()) if not scores.empty else 0,
                                       "perturbation_status": perturb.get("status", "pending"), "run_dir": str(out)})
                        if not complete:
                            continue
                        if model == "cgc":
                            from .input_audit import audit_c4_input_transform,audit_c3_input_transform
                            try:
                                audit = audit_c4_input_transform(out,prepared,data=data)
                                audit_status.append({**tag,"split":split,"status":audit.get("status"),
                                                     "unchanged_input_embedding_movement_flags":audit.get("unchanged_input_embedding_movement_flags",0)})
                                input_audits.append(_tag(_read(ev/"tables/input_transform_audit.tsv"),**tag))
                                try:
                                    c3_audit=audit_c3_input_transform(out,prepared,data=data)
                                    audit_status[-1]["c3_status"]=c3_audit.get("status")
                                    c3_audits.append(_tag(_read(ev/"tables/c3_input_transform_audit.tsv"),**tag))
                                except Exception as error:
                                    audit_status[-1]["c3_status"]="audit_failed"
                                    audit_status[-1]["c3_error"]=str(error)
                            except Exception as error:
                                audit_status.append({**tag,"split":split,"status":"audit_failed","error":str(error)})
                        metrics.append(_tag(scores, **tag))
                        for frames, name in [(predictions, "donor_predictions"), (purity, "knn_purity"),
                                             (distributions, "distribution_distances"), (c3, "c3_marker_effects"),
                                             (c4, "c4_target_effects")]:
                            frames.append(_tag(_read(ev / "tables" / f"{name}.tsv"), **tag))
                        runtime.append({**tag, "split": split, "seconds": manifest.get("elapsed_seconds"),
                                        **_resource_fields(out,manifest),
                                        "updates": updates, "cells": data["manifest"]["cells"],
                                        "native_loss_details":manifest.get("native_loss_details","not_applicable"),
                                        "adaptations":json.dumps(manifest.get("adaptations",[]),ensure_ascii=False),
                                        "architecture": json.dumps(manifest.get("architecture", manifest.get("encoder_config", {})), ensure_ascii=False)})
    return {"status": pd.DataFrame(status), "scores": _concat(metrics), "predictions": _concat(predictions),
            "purity": _concat(purity), "distances": _concat(distributions), "c3": _concat(c3), "c4": _concat(c4),
            "runtime": pd.DataFrame(runtime), "input_audit":_concat(input_audits),"input_audit_jobs":pd.DataFrame(audit_status),
            "c3_input_audit":_concat(c3_audits)}


def aggregate_scores(collected, models=MODELS, seeds=SEEDS, datasets=("velmeshev", "perez"), bootstrap=1000):
    per_seed, rows = [], []
    scores, statuses = collected["scores"], collected["status"]
    if not scores.empty:
        keys = ["pipeline", "dataset", "model", "seed", "split", "cell_type", "predictor"]
        if scores.duplicated(keys).any():
            raise ValueError("Duplicate score records; refusing to pool repeated runs.")
    for pipeline in ["P1", "P2"]:
        for dataset in datasets:
            expected_folds = 3 if dataset == "velmeshev" else 9
            for model in models:
                job = statuses.loc[statuses.pipeline.eq(pipeline) & statuses.dataset.eq(dataset) & statuses.model.eq(model)]
                seed_metrics = []
                for seed in seeds:
                    subset = scores.loc[scores.pipeline.eq(pipeline) & scores.dataset.eq(dataset) & scores.model.eq(model) & scores.seed.eq(seed)] if not scores.empty else pd.DataFrame()
                    if subset.empty:
                        continue
                    for predictor, predictor_rows in subset.groupby("predictor", observed=True):
                        by_type = predictor_rows.groupby("cell_type", observed=True)
                        valid = len(by_type) == 3 and by_type.split.nunique().eq(expected_folds).all()
                        record = {"pipeline": pipeline, "dataset": dataset, "model": model, "seed": seed,
                                  "predictor": predictor, "status": "complete" if valid else "partial_folds",
                                  "macro_auroc": float(by_type.auroc.mean().mean()) if valid else np.nan,
                                  "macro_balanced_accuracy": float(by_type.balanced_accuracy.mean().mean()) if valid else np.nan}
                        per_seed.append(record)
                        if predictor == "embedding" and valid:
                            seed_metrics.append(record)
                valid_seeds = pd.DataFrame(seed_metrics)
                complete = len(valid_seeds) == len(seeds) and job.status.eq("complete").all()
                row = {"pipeline": pipeline, "dataset": dataset, "model": model, "model_label": LABELS.get(model, model),
                       "status": "complete" if complete else "incomplete", "complete_seeds": len(valid_seeds),
                       "expected_seeds": len(seeds), "complete_jobs": int(job.status.eq("complete").sum()),
                       "expected_jobs": len(job), "macro_auroc": float(valid_seeds.macro_auroc.mean()) if complete else np.nan,
                       "observed_seed_mean_auroc": float(valid_seeds.macro_auroc.mean()) if len(valid_seeds) else np.nan,
                       "seed_auroc_sd": float(valid_seeds.macro_auroc.std(ddof=1)) if len(valid_seeds)>1 else np.nan,
                       "macro_balanced_accuracy": float(valid_seeds.macro_balanced_accuracy.mean()) if complete else np.nan,
                       "conditional_ci_low": np.nan, "conditional_ci_high": np.nan}
                if complete and dataset == "velmeshev" and bootstrap:
                    prediction = collected["predictions"].loc[lambda p: p.pipeline.eq(pipeline) & p.dataset.eq(dataset) & p.model.eq(model)]
                    ci = _conditional_auc_ci(prediction, bootstrap)
                    if ci:
                        row.update(conditional_ci_low=ci["low"], conditional_ci_high=ci["high"])
                if not collected["purity"].empty:
                    p = collected["purity"].loc[lambda p: p.pipeline.eq(pipeline) & p.dataset.eq(dataset) & p.model.eq(model) & p.k.eq(30)]
                    row["knn_purity_k30"] = float(p.groupby(["seed", "cell_type"], observed=True).purity.mean().groupby("seed").mean().mean()) if not p.empty else np.nan
                rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(per_seed)


def aggregate_perturbations(collected):
    c3, c4 = collected["c3"], collected["c4"]
    if not c3.empty:
        group = ["pipeline", "dataset", "model", "seed", "donor_id", "source_type", "target_type", "normalization"]
        donor_c3 = c3.groupby(group, observed=True).marker_minus_control_gain.mean().reset_index()
        by_donor = donor_c3.groupby(["pipeline", "dataset", "model", "normalization", "donor_id"], observed=True).marker_minus_control_gain.mean().reset_index()
        summary_c3 = by_donor.groupby(["pipeline", "dataset", "model", "normalization"], observed=True).agg(
            c3_effect=("marker_minus_control_gain", "mean"), donors=("donor_id", "nunique"),
            positive_donors=("marker_minus_control_gain", lambda x: int((x>0).sum()))).reset_index()
        for i,row in summary_c3.iterrows():
            part=by_donor.loc[by_donor.pipeline.eq(row.pipeline)&by_donor.dataset.eq(row.dataset)&
                              by_donor.model.eq(row.model)&by_donor.normalization.eq(row.normalization)].sort_values("donor_id")
            meta=pd.read_csv(PROJECT/"Common/data/metadata/gnn_benchmark_v1"/row.dataset/"obs.tsv",sep="\t",usecols=["donor_id","y"],dtype={"donor_id":str})
            labels=meta.drop_duplicates("donor_id").set_index("donor_id").y
            rng=np.random.default_rng(20261111)
            draws=np.zeros(1000)
            for condition in [0,1]:
                values=part.loc[part.donor_id.map(labels).eq(condition),"marker_minus_control_gain"].to_numpy()
                if len(values):
                    draws+=rng.choice(values,size=(1000,len(values)),replace=True).sum(axis=1)/len(part)
            summary_c3.loc[i,"conditional_ci_low"]=float(np.quantile(draws,.025))
            summary_c3.loc[i,"conditional_ci_high"]=float(np.quantile(draws,.975))
    else:
        donor_c3, summary_c3 = pd.DataFrame(), pd.DataFrame()
    if not c4.empty:
        raw_counts = c4.groupby(["pipeline", "dataset", "model", "gene", "factor", "normalization", "status"], observed=True).size().rename("query_conditions").reset_index()
        valid = c4.loc[c4.status.eq("computed")]
        if valid.empty:
            donor_c4,summary_c4=pd.DataFrame(),pd.DataFrame()
        else:
            fields = ["axis_projection", "projection_minus_control", "matched_control_percentile", "embedding_delta_norm"]
            donor_c4 = valid.groupby(["pipeline", "dataset", "model", "seed", "donor_id", "cell_type", "gene", "factor", "normalization"], observed=True)[fields].mean().reset_index()
            summary_c4 = donor_c4.groupby(["pipeline", "dataset", "model", "gene", "factor", "normalization"], observed=True).agg(
                rank_conditional_on_valid=("matched_control_percentile", "mean"),
                projection_minus_control=("projection_minus_control", "mean"),
                positive_donor_type_seed=("axis_projection", lambda x: int((x>0).sum())),
                valid_donors=("donor_id", "nunique"), valid_types=("cell_type", "nunique"),
                valid_donor_type_seeds=("axis_projection", "size")).reset_index()
    else:
        raw_counts, donor_c4, summary_c4 = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    return {"c3_donor": donor_c3, "c3_summary": summary_c3,
            "c4_query_status": raw_counts, "c4_donor": donor_c4, "c4_summary": summary_c4}


def _figures(pipeline, dataset, comparison, perturb, folder, pca):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ["auroc", "c3", "c4"]:
        old = folder/f"{dataset}_{suffix}.png"
        if old.exists():
            old.unlink()
    frame = comparison.loc[comparison.pipeline.eq(pipeline) & comparison.dataset.eq(dataset)]
    complete = frame.loc[frame.status.eq("complete")]
    if not complete.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(complete)); ax.bar(x, complete.macro_auroc, color=["#3578a6" if m not in ["gcn", "mlp"] else "#999999" for m in complete.model])
        ax.set_xticks(x, complete.model_label, rotation=15, ha="right"); ax.set_ylim(0, 1.05); ax.set_ylabel("Macro within-split donor AUROC")
        for i, (_, row) in enumerate(complete.iterrows()):
            if np.isfinite(row.conditional_ci_low):
                ax.plot([i, i], [row.conditional_ci_low, row.conditional_ci_high], color="black", linewidth=1)
        if pca:
            ax.axhline(pca["evaluation"]["macro_auroc"], color="darkorange", linestyle="--", label="PCA50 reference")
        ax.axhline(.5, color="gray", linestyle=":"); ax.set_title(f"{pipeline} / {dataset} / complete models only")
        if pca:ax.legend()
        fig.tight_layout(); fig.savefig(folder/f"{dataset}_auroc.png", dpi=180); plt.close(fig)
    c3 = perturb["c3_summary"]
    if not c3.empty:
        part = c3.loc[c3.pipeline.eq(pipeline) & c3.dataset.eq(dataset) & c3.normalization.eq("library_fixed")]
        if not part.empty:
            fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(part.model.map(LABELS), part.c3_effect, color="#3578a6")
            for i,(_,row) in enumerate(part.iterrows()):
                ax.plot([i,i],[row.conditional_ci_low,row.conditional_ci_high],color="black",linewidth=1)
            ax.axhline(0, color="gray"); ax.set_ylabel("Marker minus mass-matched control gain"); ax.tick_params(axis="x", rotation=15)
            ax.set_title(f"C3 / {pipeline} / {dataset} (available complete runs)")
            fig.tight_layout(); fig.savefig(folder/f"{dataset}_c3.png", dpi=180); plt.close(fig)
    c4 = perturb["c4_summary"]
    if not c4.empty:
        part = c4.loc[c4.pipeline.eq(pipeline) & c4.dataset.eq(dataset) & c4.normalization.eq("library_fixed")]
        genes = sorted(set(part.gene))
        if genes:
            fig, axes = plt.subplots(1, len(genes), figsize=(4*len(genes), 4), squeeze=False)
            for ax, gene in zip(axes[0], genes):
                for factor, local in part.loc[part.gene.eq(gene)].groupby("factor"):
                    ax.plot(local.model.map(LABELS), local.rank_conditional_on_valid, marker="o", label=f"factor={factor}")
                ax.axhline(.5, color="gray", linestyle="--"); ax.set_ylim(-.03,1.03); ax.set_title(gene); ax.tick_params(axis="x", rotation=40)
            axes[0,0].set_ylabel("Matched-control percentile\n(valid raw-count changes)"); axes[0,-1].legend()
            fig.suptitle(f"C4 / {pipeline} / {dataset}; consult zero-change and valid-donor counts")
            fig.tight_layout(); fig.savefig(folder/f"{dataset}_c4.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def umap_report_lines(destination, run_id="run_20261111", pipelines=("P1", "P2")):
    """Reference completed descriptive plots without changing numerical metrics."""
    destination = Path(destination)
    panels = []
    details = []
    for pipeline in pipelines:
        folder = PROJECT / "GNN_pilot" / pipeline / "results/benchmarks" / VERSIONS[pipeline] / run_id / "summary"
        detail = folder / "umap.md"
        if detail.exists():
            details.append(f"[{pipeline} UMAP 설정·해석]({os.path.relpath(detail, destination)})")
        for dataset in ("velmeshev", "perez"):
            figure = folder / "figures/umap" / f"{dataset}_seven_model_umap.png"
            if figure.exists():
                panels.extend([f"### {pipeline} · {dataset}", "",
                               f"![{pipeline} {dataset} 모델별 UMAP]({os.path.relpath(figure, destination)})", ""])
    if not panels:
        return []
    return ["", "## 모델별 UMAP 비교", "",
            "같은 세포와 UMAP 설정으로 모델별 임베딩을 각각 2차원에 배치했다. 위 행은 cell type, 아래 행은 질환 조건이다. 모델 사이의 2차원 좌표·방향·군집 간 거리는 직접 비교하지 않는다.",
            "학습 seed20261111을 사전에 고정했으며 P1은 all_splits, P2는 Velmeshev fold0·Perez pair0를 사용한다. 여러 seed·fold의 임베딩을 이어 붙이지 않았다.",
            "주패널은 전체 주분석 cohort의 시각화다. P2에는 진단 학습 donor도 포함된다. 평가 donor만 표시한 보조 패널도 같은 UMAP 좌표를 사용하며, 새 donor 일반화의 증거로 해석하지 않는다.",
            "정량 비교는 원래 임베딩에서 계산한 AUROC·kNN·C3/C4를 기준으로 한다.", "",
            " · ".join(details), "", *panels]


def summarize_runs(run_id="run_20261111", output_dir=None, models=MODELS, seeds=SEEDS,
                   datasets=("velmeshev", "perez"), bootstrap=1000):
    combined = Path(output_dir or PROJECT / "Common/reports/gnn_execution_20261111" / run_id / "summary")
    (combined/"tables").mkdir(parents=True, exist_ok=True)
    collection = collect_runs(run_id, models=models, seeds=seeds, datasets=datasets)
    comparison, seed_scores = aggregate_scores(collection, models=models, seeds=seeds, datasets=datasets, bootstrap=bootstrap)
    perturb = aggregate_perturbations(collection)
    for name, frame in {**collection, **perturb, "model_comparison": comparison, "seed_metrics": seed_scores}.items():
        frame.to_csv(combined/"tables"/f"{name}.tsv", sep="\t", index=False)
    completed = int(collection["status"].status.eq("complete").sum())
    expected = len(collection["status"])
    state = "complete" if completed == expected else "incomplete"
    if state=="complete" and not collection["input_audit_jobs"].empty and not collection["input_audit_jobs"].status.eq("completed").all():
        state="incomplete_input_audit"
    summary = {"status": state, "run_id": run_id, "evaluation_protocol":EVALUATION_PROTOCOL,
               "complete_jobs": completed, "expected_jobs": expected,
               "models": models, "datasets": list(datasets), "seeds": seeds, "comparison": comparison.to_dict("records"),
               "permutation_p_q": "not_computed_without_complete_retraining_null",
               "scope": "compact_resource_adapted_transductive_comparison_not_original_full_paper_reproduction"}
    summary['runtime_interpretation']='observational_mixed_device_backend_cost_not_architecture_efficiency_ranking'
    summary['evaluation_device_contract']='CPU; GPU-trained embeddings separately canonicalized without retraining'
    summary["pipeline_status"] = {
        p: {"status": "complete" if f.status.eq("complete").all() else "incomplete",
            "complete_jobs": int(f.status.eq("complete").sum()), "expected_jobs": len(f)}
        for p, f in collection["status"].groupby("pipeline")}
    write_json(combined/"summary.json", _finite_json(summary))
    pca = {dataset: _json(PROJECT/"Common/reports/gnn_benchmark/pca50"/run_id/dataset/"completion.json") for dataset in datasets}
    pca = {dataset: record if record and record.get("status") == "complete"
           and record.get("evaluation",{}).get("evaluation_protocol")==EVALUATION_PROTOCOL
           and record.get("perturbation",{}).get("evaluation_protocol")==EVALUATION_PROTOCOL else None
           for dataset, record in pca.items()}
    for pipeline in ["P1", "P2"]:
        destination = PROJECT/"GNN_pilot"/pipeline/"results/benchmarks"/VERSIONS[pipeline]/run_id/"summary"
        (destination/"figures").mkdir(parents=True, exist_ok=True)
        (destination/"tables").mkdir(exist_ok=True)
        local = comparison.loc[comparison.pipeline.eq(pipeline)]
        local.to_csv(destination/"tables/model_comparison.tsv", sep="\t", index=False)
        collection["status"].loc[collection["status"].pipeline.eq(pipeline)].to_csv(destination/"tables/job_status.tsv", sep="\t", index=False)
        for name, frame in perturb.items():
            if not frame.empty:
                frame.loc[frame.pipeline.eq(pipeline)].to_csv(destination/"tables"/f"{name}.tsv",sep="\t",index=False)
        for name in ["input_audit","input_audit_jobs","c3_input_audit"]:
            frame=collection[name]
            if not frame.empty:
                frame.loc[frame.pipeline.eq(pipeline)].to_csv(destination/"tables"/f"{name}.tsv",sep="\t",index=False)
        runtime_local=collection['runtime'].loc[lambda f:f.pipeline.eq(pipeline)] if not collection['runtime'].empty else pd.DataFrame()
        cost=pd.DataFrame()
        if not runtime_local.empty:
            runtime_local.to_csv(destination/'tables/runtime.tsv',sep='\t',index=False)
            cost=runtime_local.groupby(['dataset','model','training_device','physical_gpu','execution_backend','encoder_backend','preprocessing_backend','optimizer_backend'],observed=True,dropna=False).agg(
                completed_jobs=('model','size'),mean_reported_training_seconds=('seconds','mean'),
                sum_reported_training_seconds=('seconds','sum'),peak_own_gpu_mib=('peak_own_gpu_mib','max')).reset_index()
            cost.to_csv(destination/'tables/runtime_by_backend.tsv',sep='\t',index=False)
        pipeline_state = summary["pipeline_status"][pipeline]
        lines = [f"# {pipeline} · 두 singlet 데이터셋의 GNN 비교", "",
                 f"실행: `{run_id}` · 이 pipeline 상태: **{pipeline_state['status']}** · 완료 {pipeline_state['complete_jobs']}/{pipeline_state['expected_jobs']} jobs", "",
                 "완료 marker·학습 3,000 update·표현 평가·C3/C4·수정된 전처리/optimizer 계약 tag를 확인한 job만 아래 집계에 포함했다.",
                 "누락 fold/seed가 있으면 최종 macro 점수와 순위를 확정하지 않는다.", "",
                 "## 분석 범위", "",
                 "Velmeshev: PFC 세 유형 12,608세포·21 donor, ASD/control, 3-fold.",
                 "Perez: 150 DIV 세 유형 10,148세포·6 line, Dup15q/control, 9개 leave-pair-out.",
                 "세포·fold·학습 seed를 독립 환자로 늘려 세지 않는다. Perez의 9개 pair는 반복되는 6개 line의 평가다.", "",
                 "## 실행에 사용한 자원 제한", "",
                 "공통 512-gene panel은 label-free HVG variance와 사전 지정 C4 표적 8개를 포함한다.",
                 "256-cell 고정 PCA context와 CGCompass의 128-node gene subgraph를 사용한 compact 구현이다.",
                 "Tail filler는 context에만 쓰고 loss·최종 cell 출력에서 제외한다.",
                 "전체 원논문 크기·전체 그래프·대규모 사전학습 재현이 아니며, 같은 총 update가 같은 계산량이나 수렴을 뜻하지 않는다.",
                 f"평가 버전은 `{EVALUATION_PROTOCOL}`이다. C3 marker·대조와 C4 대조는 네 모델이 함께 지원하는 CGCompass128 gene panel에서만 고른다.",
                 "전체 cohort 발현을 사용하는 transductive diagnosis-label holdout이며 새 donor 일반화가 아니다.", ""]
        lines.extend(['주집계는 P1 scGAE의 `preprocessing_backend=scgae_global_zscore_v1`, P2 scGAE의 같은 전처리와 `encoder_backend=spektral_equations_torch_scaled_v2`, P1 CGCompass의 `optimizer_backend=cgc_official_optimizer_v1`을 요구한다.',
                      '과거 완료 marker가 있어도 이 계약과 맞지 않으면 점수·시간·C3/C4 집계에서 제외한다. 원 run의 manifest나 점수를 수정해 새 조건으로 재기록하지 않는다.',''])
        excluded=collection['status'].loc[collection['status'].pipeline.eq(pipeline)&collection['status'].status.str.startswith('excluded_')]
        if not excluded.empty:
            reasons=excluded.groupby(['dataset','model','status'],observed=True).size().rename('excluded_jobs').reset_index()
            lines.extend(['현재 완료 집계에서 제외한 기존 조건:',_table(reasons,['dataset','model','status','excluded_jobs']),''])
        lines.extend(['## 실행 장치와 비용의 해석','',
                      '학습 장치는 원 manifest의 device를 우선하고, 누락되면 training_device.json·execution_backend.json의 실제 기록을 사용한다. 기록 없는 과거 작업은 장치를 추정해 채우지 않는다.',
                      'GPU 학습 작업의 최종 평가 표현은 같은 가중치를 CPU에서 다시 추출한 canonical embedding이다. GPU 원본과 원 학습 manifest는 보존하며 C3/C4 callback도 CPU로 통일한다.',
                      'CPU·공유 GPU·메모리 제한·activation checkpointing·TensorFlow compiled/eager backend가 섞여 있다. 아래 시간은 순수 architecture 효율 순위로 해석할 수 없다.',
                      '시간은 manifest의 training elapsed이며 CPU→GPU 재개 이전 구간을 포함할 수 있다. 표의 장치는 마지막으로 기록된 학습 실행 장치이며 모든 update가 그 장치에서 실행됐다는 주장은 아니다.',
                      '이 비용 표는 현재 본실험에서 평가까지 완료된 작업만 집계한다. 전처리·optimizer 계약 수정으로 archive한 이전 실행 시간까지 포함한 전체 연구 계산비용은 아니다.',
                      '같은 3,000 update·모델 수학·입력·표적·고정 prior/context를 유지한 실행 최적화이며, GPU/CPU 또는 compiled/eager 간 bitwise 동일한 dropout·재개 궤적은 주장하지 않는다.',''])
        backend_doc=PROJECT/'Common/docs/gnn_execution_backends_20261111.md'
        if backend_doc.exists():
            lines.extend([f"[현재 backend·CPU 평가 경로와 독립 사전 점검]({os.path.relpath(backend_doc,destination)})",''])
        if not cost.empty:
            lines.extend([_table(cost,['dataset','model','training_device','physical_gpu','execution_backend','completed_jobs','mean_reported_training_seconds','peak_own_gpu_mib']),
                          '', '[Run별 자원·backend 원기록](tables/runtime.tsv) · [Backend별 비용 요약](tables/runtime_by_backend.tsv)',''])
            backend_counts=runtime_local.groupby(['dataset','model','encoder_backend','preprocessing_backend','optimizer_backend'],observed=True,dropna=False).size().rename('completed_jobs').reset_index()
            lines.extend([_table(backend_counts,['dataset','model','encoder_backend','preprocessing_backend','optimizer_backend','completed_jobs']),''])
        else:
            lines.extend(['아직 평가까지 완료된 작업의 비용 집계가 없다. 현재 장치·backend는 실행 상태표에 기록했다.',''])
        lines.extend(['GPU guard·TF compiler 동등성 원증빙은 P1/P2 results의 probe 기록과 각 run의 execution_backend.json·source hash를 확인한다. 실행 backend는 재학습 통계 p값을 대신하지 않으며, 해당 p/q는 여전히 미계산이다.',''])
        if pipeline=='P2':
            lines.extend(['### scGAE의 검증된 encoder backend','',
                          '`spektral_equations_torch_v1` 및 전처리를 수정한 `spektral_equations_torch_scaled_v2`는 Spektral sparse attention 식·native parameter layout을 유지한 PyTorch 포트다. PyG GATConv 대체 모델이 아니다.',
                          '두 자료의 실제 전체 cohort에서 dropout-off 출력·진단 공통 loss·입력과 모든 parameter gradient를 대조한 수치 검증을 통과했다.',
                          '이 경로는 다른 PyTorch P2 조건과 같은 PyTorch AdamW를 사용한다. 이전 TensorFlow optimizer·dropout·학습 궤적을 재현했다고 주장하지 않는다. P1 scGAE는 native TensorFlow를 유지한다.',''])
            for dataset in datasets:
                proof=PROJECT/'GNN_pilot/P2/results/archive/checks'/f'scgae_torch_fullcohort_{dataset}.json'
                if proof.exists():
                    lines.append(f"- [{dataset} 전체 cohort 수치 검증]({os.path.relpath(proof,destination)})")
            lines.append('')
        lines.extend(['scGAE의 `scgae_global_zscore_v1` 전처리는 공식 기본 scale=True 경로를 반영해 full-cohort의 label-free 평균·표본 표준편차(ddof=1)를 고정한다. 교란 후에도 같은 통계로 변환한다.',
                      '처음 완료된 unscaled scGAE 네 작업은 전처리 누락 수정 전에 만든 결과로 archive에 보존하고 주집계에서 제외했다. 이 입력 계약 수정은 scGAE에 적용하며 원본 prepared 데이터·주평가 수식은 유지한다.',''])
        native_audit=PROJECT/'Common/provenance/p1_native_contract_audit_20261111/audit.json'
        if pipeline=='P1' and native_audit.exists():
            lines.extend(['### Native optimizer와 방법별 변형','',
                          'CGCompass의 `cgc_official_optimizer_v1`은 Uni-Core 0.0.1 FP32 Adam 수식·global clip 1·warmup 500·전체 update 기준 300회마다 0.95 계단 decay를 적용한다. 첫 optimizer step의 LR=0도 공식 순서대로 3,000회 예산에 포함하며 실제 step·nonzero-LR 횟수는 optimizer provenance에 남긴다.',
                          '이전 generic Adam lr=1e-3·고정 LR·clip 미적용은 공식 preset과 달라 archive 후 CGCompass만 다시 학습했다. Native loss·readout·입력·총 update는 유지했으며 성능에 맞춘 설정 선택이 아니다.',
                          'scNET은 native Adam lr=1e-4·weight decay=1e-5, scGNN은 native stage별 Adam, scGAE는 native TensorFlow Adam lr=2e-3을 사용한다. Run에 명시된 optimizer tag를 우선하고 나머지 native 이름은 원 소스 감사에서 도출한 정보임을 runtime.tsv에 구분했다.',
                          'scGNN의 sparse row-average 정규화와 compact clustering controller는 선언된 수학·controller 변형이다. CGCompass의 Bernoulli masking과 native exact-count masking의 차이 등 남은 recipe 차이도 원논문 수치 재현의 범위를 제한한다.',
                          f"[P1 native 전처리·loss·readout·optimizer 소스 감사]({os.path.relpath(native_audit,destination)})",''])
        native_runtime=collection['runtime']
        if pipeline=='P1' and not native_runtime.empty and native_runtime.loc[native_runtime.pipeline.eq('P1'),'native_loss_details'].astype(str).str.contains('TRS=0',regex=False).any():
            lines.extend(['scGNN 2.0의 이번 실행은 manifest에 기록된 기본 unfit TRS=0 조건이다. 실제 LTMG 신호 추정까지 수행한 원논문 전체 재현으로 해석하지 않는다.',''])
        for dataset in datasets:
            _figures(pipeline, dataset, comparison, perturb, destination/"figures", pca.get(dataset))
            part = local.loc[local.dataset.eq(dataset)]
            lines.extend([f"## {dataset} 모델 비교", "", _table(part, ["model_label", "status", "complete_seeds", "macro_auroc", "seed_auroc_sd", "macro_balanced_accuracy", "knn_purity_k30"]), "",
                          "주점수는 fold 평균 → 세 유형 동일 가중 평균 → 학습 seed 평균이다.",
                          "Velmeshev 구간은 고정 checkpoint·probe 예측에 조건부인 donor-block bootstrap이다.",
                          "Perez는 조건별 line이 3개라 독립 pair 신뢰구간을 제시하지 않는다.", ""])
            main=part.loc[part.model.isin(['scnet','scgnn','scgae','cgc'])]
            if len(main)==4 and main.status.eq('complete').all():
                best=main.loc[np.isclose(main.macro_auroc,main.macro_auroc.max(),rtol=0,atol=1e-12)]
                names=' · '.join(best.model_label)
                lines.extend([f"네 GNN 중 관찰된 평균 AUROC 상위 조건은 **{names}** ({best.macro_auroc.iloc[0]:.4f})이다.",
                              '이는 이 cohort·학습 예산의 순서이며 유의한 우승이나 구조만의 우월성을 확정한 결과는 아니다.',''])
                baseline=part.loc[part.model.isin(['gcn','mlp'])&part.status.eq('complete')]
                if not baseline.empty and baseline.macro_auroc.max()>main.macro_auroc.max():
                    strong=baseline.loc[baseline.macro_auroc.idxmax()]
                    lines.extend([f"보조 기준선 {strong.model_label}의 AUROC ({strong.macro_auroc:.4f})가 가장 높은 GNN보다 높다. 복잡한 GNN의 추가 이득이 입증됐다고 해석하지 않는다.",''])
            else:
                lines.extend(['네 GNN의 모든 fold·seed가 아직 완료되지 않아 상위 후보 결론을 보류한다.',''])
            for suffix, explanation in [("auroc", "완료된 모델의 donor AUROC. 작은 차이는 seed·donor 불확실성과 함께 본다."),
                                         ("c3", "C3: 목표 유형 marker 증가 효과에서 실제 RNA 증가량을 맞춘 대조 효과를 뺀 값이다."),
                                         ("c4", "C4: 원 count 변경과 대조가 유효한 경우의 상대 순위다. 0.5가 대조 중앙이며 생물학적 성공 확률이 아니다.")]:
                path = destination/"figures"/f"{dataset}_{suffix}.png"
                if path.exists():lines.extend([f"![{dataset} {suffix}](figures/{path.name})", "", explanation, ""])
            if not perturb["c3_summary"].empty:
                c3local = perturb["c3_summary"].loc[lambda p: p.pipeline.eq(pipeline) & p.dataset.eq(dataset) & p.normalization.eq("library_fixed")]
                lines.extend([_table(c3local, ["model", "c3_effect", "conditional_ci_low", "conditional_ci_high", "positive_donors", "donors"]), "",
                              "C3 구간은 seed·유형쌍을 먼저 묶은 고정 표현에서 진단별 donor 블록을 재표집한 조건부 구간이다. Perez 6개 line의 구간은 탐색적이다.", ""])
            c3audit=collection['c3_input_audit']
            if not c3audit.empty:
                part=c3audit.loc[c3audit.pipeline.eq(pipeline)&c3audit.dataset.eq(dataset)&c3audit.normalization.eq('library_fixed')]
                if not part.empty:
                    lines.extend([f"CGCompass C3 후처리 audit: 평균 지원 marker {part.markers_in_cgc_subgraph.mean():.2f}/10개, bin 입력이 실제 바뀐 query 조건 {int(part.input_transform_changed.sum())}/{len(part)}.",
                                  '[C3 입력 bin audit](tables/c3_input_audit.tsv)',''])
            if not perturb["c4_query_status"].empty:
                c4local = perturb["c4_query_status"].loc[lambda p: p.pipeline.eq(pipeline) & p.dataset.eq(dataset) & p.normalization.eq("library_fixed")]
                c4status = c4local.groupby(["model","status"],observed=True).query_conditions.sum().reset_index()
                lines.extend(["C4의 0-count·미지원·대조 부족 분모는 다음 표에 남겼다. 같은 line의 반복 LPO 행은 독립 donor 수가 아니다.", "",
                              _table(c4status, ["model", "status", "query_conditions"]), "",
                              "[유전자·배수별 전체 분모](tables/c4_query_status.tsv)", ""])
            if not perturb["c4_summary"].empty:
                target = perturb["c4_summary"].loc[lambda p: p.pipeline.eq(pipeline) & p.dataset.eq(dataset) & p.normalization.eq("library_fixed")]
                lines.extend([_table(target,["model","gene","factor","rank_conditional_on_valid","valid_donors","valid_types"]),""])
            audit=collection["input_audit"]
            if not audit.empty:
                part=audit.loc[audit.pipeline.eq(pipeline)&audit.dataset.eq(dataset)&audit.normalization.eq("library_fixed")]
                if not part.empty:
                    audit_counts=part.groupby(["gene","input_audit_status"],observed=True).size().rename("query_conditions").reset_index()
                    lines.extend(["### CGCompass 입력 bin 후처리 점검","",
                                  _table(audit_counts,["gene","input_audit_status","query_conditions"]),"",
                                  "Count가 바뀌어도 51-quantile bin이 그대로면 encoder에 실제 입력 변화가 없다. 이를 생물학적 무반응으로 해석하지 않는다.",
                                  "위 C4 주순위의 valid는 원 count 변경 기준이다. Bin 불변 사례도 이 주순위에 포함하며, 이는 현재 입력 변환을 포함한 모델의 민감도 한계다. 위 표에서 bin 변화/불변과 0-count 분모를 함께 확인한다. Bin 변화에 조건부인 별도 순위로 바꿔 제시한 값이 아니다.",
                                  "이 audit는 원 C4 표·checkpoint를 바꾸거나 모델 추론을 반복하지 않고 동일한 정규화·bin 함수를 재계산한 것이다.",
                                  "[전체 입력 변환 audit](tables/input_audit.tsv)",""])
            else:
                lines.extend(["CGCompass 입력 bin 후처리 audit: 완료된 해당 run이 없어 아직 점검하지 않았다.",""])
            if pca.get(dataset):
                ref = pca[dataset]
                lines.extend([f"공통 PCA50 참조 AUROC: **{ref['evaluation']['macro_auroc']:.4f}**; C3 평균 효과: **{ref['perturbation']['c3_mean_donor_effect']:.4f}**.", ""])
        lines.extend(["## 해석과 다음 검증", "",
                      "P1은 native 목적함수의 예산 제한 방법 비교이며, P2는 같은 진단 loss로 학습한 encoder 파생 버전 비교다.",
                      "두 파이프라인의 차이에는 진단 지도·loss·일부 stage·graph 차이가 포함된다. 구조만의 인과 효과가 아니다.",
                      "Energy·MMD·Wasserstein은 전체 주 cohort의 기술통계다. P2에서는 진단 학습 donor도 포함되므로 분포 거리 증가를 heldout 일반화의 증거로 쓰지 않는다.",
                      "AUROC의 seed SD는 고정 분할에서의 학습 변동이다. C3/C4의 seed는 query·대조 추출에도 사용하므로 교란 지표의 seed 변동에는 학습과 입력 추출의 변동이 함께 포함된다. 같은 seed·fold 안에서는 모델 간 입력 recipe를 맞췄다.",
                      "큰 질환 축 이동·높은 C4 rank만으로 모델을 선정하지 않고 질환 AUROC·cell type 보존·표적 특이성·coverage를 함께 본다.",
                      "C3/C4는 frozen encoder의 입력 민감도이며 실측 perturbation 후 전사체나 치료 반응 검증이 아니다.",
                      "후속 구조 차용은 공통 모델의 통제 실험과 평가 발현까지 제외한 새 donor·독립 cohort에서 확인한다.", "",
                      f"[전체 실행 상태]({os.path.relpath(combined/'tables/status.tsv', destination)}) · [상세 비교표](tables/model_comparison.tsv)"])
        lines.extend(umap_report_lines(destination, run_id, pipelines=(pipeline,)))
        (destination/"report.md").write_text("\n".join(lines)+"\n")
    links = []
    for pipeline in ["P1", "P2"]:
        report = PROJECT/"GNN_pilot"/pipeline/"results/benchmarks"/VERSIONS[pipeline]/run_id/"summary/report.md"
        links.append(f"- [{pipeline} 두 데이터셋 보고서]({os.path.relpath(report,combined)})")
    cross = ["# GNN 두 파이프라인·두 singlet 실행 종합", "", f"상태: **{state}** · 완료 **{completed}/{expected}** jobs", "",
             *links, "", "각 파이프라인 안의 네 GNN이 주비교이며 GCN·MLP·PCA는 보조 기준선이다.", "",
             _table(comparison,["pipeline","dataset","model_label","status","complete_seeds","macro_auroc","knn_purity_k30"]), "",
             "## 두 데이터셋을 해석하는 범위", "",
             "Velmeshev는 사후 뇌 ASD/control, Perez는 150 DIV 오가노이드 Dup15q/control이다.",
             "두 자료의 절대 AUROC나 질환 축 좌표를 같은 질환 효과로 합치지 않는다.",
             "각 자료 안의 방법 순위·기준선 대비 결과·C3 반응·C4 특이성·결측 원인을 비교한다.",
             "학습은 CPU·공유 GPU·compiled/eager backend가 섞여 있고 재개 이전 시간이 누적될 수 있어 runtime을 architecture 효율 순위로 해석하지 않는다.",
             "GPU 학습 readout은 원본을 보존하고 CPU canonical 표현으로 다시 추출해 C3/C4 callback과 장치를 통일했다. Run별 장치·backend는 [자원 기록](tables/runtime.tsv)에 남겼다.",
             "다른 seed·fold의 embedding 벡터를 이어 붙이지 않았고, p/q 유의성은 전체 재학습 null 없이 생성하지 않았다.", "",
             "미완료 조건은 [실행 상태표](tables/status.tsv)에 남겼다. 이 문서는 완료된 job만 반영해 반복 생성할 수 있다."]
    if state=='complete':
        cross.extend(['','## 자료 간 관찰된 모델 순위',''])
        for pipeline in ['P1','P2']:
            tops={}
            for dataset in datasets:
                local=comparison.loc[comparison.pipeline.eq(pipeline)&comparison.dataset.eq(dataset)&comparison.model.isin(['scnet','scgnn','scgae','cgc'])]
                tops[dataset]=set(local.loc[np.isclose(local.macro_auroc,local.macro_auroc.max(),rtol=0,atol=1e-12),'model'])
            if set.intersection(*tops.values()):
                common=' · '.join(LABELS[m] for m in sorted(set.intersection(*tops.values())))
                cross.append(f'{pipeline}: 두 자료에서 평균 AUROC 상위 GNN 후보가 겹친다: {common}. 독립 cohort·통제 구조 실험의 후보로 검토한다.')
            else:
                cross.append(f'{pipeline}: 평균 AUROC 상위 GNN 후보가 자료별로 다르다. 뇌·오가노이드 context, 질환, 6 line 표본 한계와 C3/C4·coverage 차이를 함께 검토한다.')
    cross.extend(umap_report_lines(combined, run_id))
    (combined/"report.md").write_text("\n".join(cross)+"\n")
    return summary
