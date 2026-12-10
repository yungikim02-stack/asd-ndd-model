"""Evaluate frozen-prior v0--v4 on one exact corrected-expression cohort.

This module reads completed E2 fits. It never trains a neural model, recomputes
scVI, changes an original prior, or averages cell probabilities as a substitute
for the runner's exact group-mean-embedding predictions.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

VERSIONS = ("v0", "v1", "v2", "v3", "v4")
SEEDS = (20261203, 20261204, 20261205)
CLASSES = ("Control", "ASD", "Dup15q")
PROBS = ("p_control", "p_asd", "p_dup15q")
PRIMARY = "within_dataset_asd_vs_control_auroc"
METRICS = (PRIMARY, "auroc_ovr_macro", "asd_vs_control_auroc", "balanced_accuracy",
           "macro_f1", "control_recall", "asd_recall", "accuracy")
DESCRIPTIONS = {
    "v0": "GG GNN prior + MLP 진단 head",
    "v1": "실제 DG 관계별 GNN + prototype",
    "v2": "실제 질환 memory Transformer",
    "v3": "GNN 제거 prior + prototype",
    "v4": "질환 네 text view 결합 prior + prototype",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def read_json(path):
    return json.loads(Path(path).read_text())


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    temp.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n")
    temp.replace(path)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return str(value) if isinstance(value, Path) else value


def resolve(root, value):
    value = Path(value)
    return value if value.is_absolute() else Path(root) / value


def _progress(callback, stage_name, **detail):
    if callback is not None:
        # The callback owns its operational stage/completion fields.  A final
        # scientific verification record also contains ``complete=True``; do
        # not pass it into Progress's dict constructor a second time.  Keeping
        # stage_name positional also lets us safely reject a stale stage key.
        detail = {key: value for key, value in detail.items()
                  if key not in ("complete", "stage")}
        callback(stage_name, **detail)


def project_root(study_root, config):
    if config.get("project_root"):
        return Path(config["project_root"]).resolve()
    return Path(study_root).resolve().parents[2]


def merged_helpers(study_root, config):
    path = project_root(study_root, config) / "Model_murged/v0/src/merged_v0/evaluate.py"
    spec = importlib.util.spec_from_file_location("scvi3000_readonly_merged_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def normalize_metadata(frame):
    frame = frame.copy().reset_index(drop=True)
    for source, target in (("model_split", "split"), ("class_index", "diagnosis"),
                           ("broad_cell_type", "cell_type"), ("coarse_region", "region")):
        if source in frame:
            frame[target] = frame[source]
    required = {"cell_id", "donor_id", "dataset", "split", "diagnosis", "cell_type", "region"}
    require(required <= set(frame), f"Incomplete evaluation metadata: {sorted(required-set(frame))}")
    require(not frame.cell_id.astype(str).duplicated().any(), "Repeated cell IDs")
    require(not frame[list(required)].isna().any().any(), "Missing metadata values")
    if not pd.api.types.is_numeric_dtype(frame.diagnosis):
        frame["diagnosis"] = frame.diagnosis.replace(dict(zip(CLASSES, range(3))))
    frame["diagnosis"] = pd.to_numeric(frame.diagnosis, errors="raise").astype(int)
    require(frame.diagnosis.isin(range(3)).all(), "Unexpected diagnostic class")
    for name in ("cell_id", "donor_id", "dataset", "split", "cell_type", "region"):
        frame[name] = frame[name].astype(str)
    require(frame.groupby("donor_id").split.nunique().max() == 1, "Donor leakage across splits")
    require(frame.groupby("donor_id").diagnosis.nunique().max() == 1, "Mixed donor diagnoses")
    return frame


def prediction_frame(path, *, source=False):
    frame = pd.read_csv(path, sep="\t", dtype={"donor_id": str})
    mapping = {f"probability_{i}": column for i, column in enumerate(PROBS)}
    mapping.update(class_index="diagnosis", model_split="split")
    for old, new in mapping.items():
        if old in frame and new not in frame:
            frame = frame.rename(columns={old: new})
    required = {"donor_id", "diagnosis", *PROBS} | ({"dataset"} if source else set())
    require(required <= set(frame), f"Missing donor prediction columns: {path}")
    frame["diagnosis"] = frame.diagnosis.replace(dict(zip(CLASSES, range(3)))).astype(int)
    keys = ["donor_id"] + (["dataset"] if source else [])
    require(not frame.duplicated(keys).any(), f"Duplicate donor prediction units: {path}")
    require(frame.diagnosis.isin(range(3)).all(), "Unexpected prediction diagnoses")
    p = frame[list(PROBS)].to_numpy(dtype=float)
    require(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        and np.allclose(p.sum(1), 1., atol=2e-5), f"Invalid probabilities: {path}")
    return frame.sort_values(keys).reset_index(drop=True)


def _outputs(folder, manifest, inputs):
    outputs = manifest.get("output_files", manifest.get("outputs_sha256", {}))
    require(bool(outputs), f"Missing committed artifact hashes: {folder}")
    for name, record in outputs.items():
        path = (folder / name).resolve()
        require(path.is_relative_to(folder.resolve()), "Artifact path escapes run folder")
        expected = record.get("sha256") if isinstance(record, dict) else record
        require(isinstance(expected, str) and len(expected) == 64, "Missing artifact SHA256")
        require(path.is_file() and sha(path) == expected, f"Committed model artifact changed: {path}")
        inputs[str(path)] = expected


def load_runs(root, config):
    root = Path(root).resolve()
    path = root / "results/training_runs.json"
    manifest = read_json(path)
    require(manifest.get("complete") is True, "All 15 E2 fits must finish before reporting")
    versions = tuple(config.get("versions", config.get("arms", VERSIONS)))
    seeds = tuple(map(int, config.get("seeds", SEEDS)))
    require(versions == VERSIONS and len(seeds) == len(set(seeds)) == 3,
            "The study requires five predeclared versions and three seeds")
    expected = {(v, seed) for v in versions for seed in seeds}
    paths, records, inputs = {}, {}, {str(path): sha(path)}
    for row in manifest["runs"]:
        key = (row.get("version", row.get("arm")), int(row["seed"]))
        folder = resolve(root, row.get("path", row.get("run_dir"))).resolve()
        require(key not in paths and folder.is_relative_to(root / "results"),
                "Duplicate or foreign model run")
        paths[key] = folder
    require(set(paths) == expected and len(paths) == 15, "Incomplete or unexpected version/seed fits")
    n = int(config.get("expected_cells", 69740))
    for (version, seed), folder in paths.items():
        epath, mpath = folder / "evaluation.json", folder / "run_manifest.json"
        evaluation, record = read_json(epath), read_json(mpath)
        for item in (record, evaluation):
            require(item.get("complete") is True and item.get("test_used_for_selection") is False,
                    "Incomplete fit or test-selected checkpoint")
            require(int(item["updates_completed"]) == int(config.get("E2_updates", 2580)),
                    "E2 update budget changed")
            require(item.get("use_sysvi") is False and item.get("prior_frozen") is True,
                    "This is corrected expression only with frozen E1, without SysVI30")
            require(int(item["readout_dim"]) == (384 if version == "v2" else 128),
                    "Incorrect version readout dimension or extra SysVI input")
        _outputs(folder, record, inputs)
        embeddings = np.load(folder / "cell_embeddings.npy", mmap_mode="r", allow_pickle=False)
        require(embeddings.shape == (n, 128) and embeddings.dtype == np.float32,
                "All cell embeddings must retain the common row order and dimension128")
        del embeddings
        for p in (epath, mpath):
            inputs[str(p)] = sha(p)
        records[(version, seed)] = evaluation
    return paths, records, inputs


def _check_units(frame, metadata, split, source=False):
    selected = metadata.loc[metadata.split.eq(split)]
    keys = ["donor_id"] + (["dataset"] if source else [])
    expected = selected[keys + ["diagnosis"]].drop_duplicates().set_index(keys).sort_index()
    actual = frame.set_index(keys).sort_index()
    require(expected.index.equals(actual.index)
        and np.array_equal(expected.diagnosis.to_numpy(), actual.diagnosis.to_numpy()),
        f"Different {split} donor IDs, source IDs or diagnoses")


def _check_group_means(folder, split, donors, inputs):
    path = folder / f"{split}_group_predictions.tsv"
    require(path.is_file(), "Exact group predictions are required; cell-probability fallback is not used")
    frame = pd.read_csv(path, sep="\t", dtype={"donor_id": str})
    group_keys = ["donor_id"]
    group_keys += ["broad_cell_type" if "broad_cell_type" in frame else "cell_type",
                   "coarse_region" if "coarse_region" in frame else "region"]
    require(set(group_keys) <= set(frame) and not frame.duplicated(group_keys).any(),
            "Duplicate or missing donor/type/region groups")
    for i, column in enumerate(PROBS):
        if column not in frame:
            frame[column] = frame[f"probability_{i}"]
    mean = frame.groupby("donor_id", sort=True)[list(PROBS)].mean()
    target = donors.set_index("donor_id").sort_index()
    require(mean.index.equals(target.index)
        and np.allclose(mean.to_numpy(), target[list(PROBS)].to_numpy(), atol=2e-6),
        "Donor probabilities differ from equal group-probability aggregation")
    inputs[str(path)] = sha(path)


def seed_summary(metrics):
    rows = []
    for (split, version), group in metrics.groupby(["split", "version"], sort=False):
        require(group.seed.nunique() == len(group) == 3, "Exactly three seeds per version/split")
        row = dict(split=split, version=version, n_seeds=3, donors=int(group.n_donors.iloc[0]))
        for metric in METRICS:
            numeric = pd.to_numeric(group[metric], errors="coerce")
            row[metric + "_mean"] = float(numeric.mean())
            row[metric + "_std"] = float(numeric.std(ddof=1))
        rows.append(row)
    summary = pd.DataFrame(rows)
    ranking = summary.loc[summary.split.eq("val")].sort_values(
        [PRIMARY + "_mean", "version"], ascending=[False, True], na_position="last").reset_index(drop=True)
    require(ranking[PRIMARY + "_mean"].notna().any(), "Primary validation metric undefined")
    ranking.insert(0, "validation_point_rank", np.arange(1, len(ranking) + 1))
    return summary, ranking


def geometry(root, config, metadata, paths, helper, report, progress):
    tables = report / "tables"
    panel_seed = int(config.get("panel_seed", 20261203))
    queries, references = helper.make_knn_panels(metadata,
        int(config.get("knn_query_cap", 3000)), int(config.get("knn_reference_cap", 12000)), panel_seed)
    query_ids = metadata.iloc[queries].cell_id.tolist()
    ref_ids = metadata.iloc[references].cell_id.tolist()
    require(not set(metadata.iloc[queries].donor_id) & set(metadata.iloc[references].donor_id),
            "kNN queries and references share a donor")
    pd.DataFrame({"master_row": queries, "cell_id": query_ids}).to_csv(tables / "knn_query_panel.tsv", sep="\t", index=False)
    pd.DataFrame({"master_row": references, "cell_id": ref_ids}).to_csv(tables / "knn_reference_panel.tsv", sep="\t", index=False)
    panel = helper._balanced_indices(metadata, np.arange(len(metadata)),
        int(config.get("umap_max_cells", 12000)), np.random.default_rng(panel_seed))
    metadata.iloc[panel].assign(master_row=panel).to_csv(tables / "umap_panel.tsv.gz", sep="\t", index=False)
    rows, coordinates = [], {}
    primary = int(config.get("primary_seed", SEEDS[0]))
    for (version, seed), folder in paths.items():
        _progress(progress, "scvi3000_knn", version=version, seed=seed)
        path = folder / "cell_embeddings.npy"
        embedding = np.load(path, mmap_mode="r", allow_pickle=False)
        binding = dict(embedding_sha256=sha(path), panel_seed=panel_seed,
            query_ids_sha256=hashlib.sha256("\n".join(query_ids).encode()).hexdigest(),
            reference_ids_sha256=hashlib.sha256("\n".join(ref_ids).encode()).hexdigest(),
            k=int(config.get("knn_k", 30)), helper_sha256=sha(Path(helper.__file__)))
        marker = tables / f"knn_{version}_{seed}.json"
        cached = read_json(marker) if marker.exists() else {}
        if cached.get("binding") == binding:
            result = cached["result"]
        else:
            result = helper.knn_purity(embedding, metadata, k=binding["k"],
                query_cap=int(config.get("knn_query_cap", 3000)),
                reference_cap=int(config.get("knn_reference_cap", 12000)), seed=panel_seed)
            save_json(marker, dict(complete=True, binding=binding, result=result))
        rows.append(dict(version=version, seed=seed, **result))
        if seed == primary and config.get("make_umap", True):
            umap_path = tables / f"umap_{version}.tsv.gz"
            umap_marker = tables / f"umap_{version}.json"
            ubinding = dict(embedding_sha256=binding["embedding_sha256"], panel=panel.tolist(),
                random_state=panel_seed, n_neighbors=30, min_dist=.3, metric="cosine")
            previous = read_json(umap_marker) if umap_marker.exists() else {}
            if previous.get("binding") == ubinding and umap_path.exists():
                xy = pd.read_csv(umap_path, sep="\t")[["UMAP1", "UMAP2"]].to_numpy()
            else:
                _progress(progress, "scvi3000_umap", version=version, cells=len(panel))
                # UMAP's optional TensorFlow import is not used by this regular,
                # nonparametric UMAP. Avoid loading a second GPU framework.
                block_tensorflow = "tensorflow" not in sys.modules
                if block_tensorflow:
                    sys.modules["tensorflow"] = None
                try:
                    import umap
                finally:
                    if block_tensorflow:
                        sys.modules.pop("tensorflow", None)
                from threadpoolctl import threadpool_limits
                with threadpool_limits(limits=int(config.get("torch_threads", 4))):
                    xy = umap.UMAP(n_neighbors=min(30, len(panel)-1), n_components=2,
                        min_dist=.3, metric="cosine", random_state=panel_seed, n_jobs=1,
                        low_memory=True).fit_transform(np.asarray(embedding[panel], dtype=np.float32))
                require(np.isfinite(xy).all(), "Nonfinite UMAP output")
                metadata.iloc[panel].assign(UMAP1=xy[:, 0], UMAP2=xy[:, 1]).to_csv(umap_path, sep="\t", index=False)
                save_json(umap_marker, dict(complete=True, binding=ubinding))
            coordinates[version] = xy
        del embedding
    knn = pd.DataFrame(rows)
    knn.to_csv(tables / "knn_metrics.tsv", sep="\t", index=False)
    return knn, coordinates, metadata.iloc[panel].reset_index(drop=True)


def _save_figure(fig, folder, name):
    import matplotlib.pyplot as plt
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(folder / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return f"figures/{name}.png"


def figures(report, config, metrics, summary, source_metrics, bootstrap, knn,
            predictions, coordinates, panel, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    from sklearn.metrics import confusion_matrix
    plt.rcParams.update({"pdf.fonttype": 42, "svg.fonttype": "none", "savefig.facecolor": "white"})
    folder, output = report / "figures", {}
    colors = dict(zip(VERSIONS, ("#859eaf", "#77a8a7", "#8269a5", "#067f8a", "#d6a132")))
    fig, ax = plt.subplots(figsize=(16, 4.8)); ax.axis("off")
    boxes = [(.01, "Exact shared RNA input", "HJL scVI-corrected expression\n69,740 cells x 3,000 genes\nAlready log1p CP10k; no second log"),
             (.26, "Native frozen knowledge", "v0-v4 published local E1 snapshots\nExact 3,000 gene rows\nNo E1 retraining; no SysVI30 input"),
             (.51, "Fresh E2 training", "Native classifier and objective\n3 seeds x 2,580 updates\nTrain-only scaling; same donor bags"),
             (.76, "Donor evaluation", "55 / 19 / 19 donor split\nWithin-dataset ASD-Control AUC\nSame test-to-train kNN panels")]
    for x, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, .22), .225, .57, boxstyle="round,pad=.01", fc="#eef5f7", ec="#347c88"))
        ax.text(x+.1125, .68, title, ha="center", weight="bold", fontsize=11)
        ax.text(x+.1125, .46, body, ha="center", va="center", fontsize=9)
    for x in (.24, .49, .74):ax.annotate("",(x+.02,.50),(x-.005,.50),arrowprops=dict(arrowstyle="->", color="#467782"))
    ax.set_title("v0-v4: one corrected-expression input, five frozen-prior models", weight="bold", fontsize=16)
    ax.text(.01, .05, "Original scVI saw all96 donors. Existing19 test donors are reused; this is exploratory validation.", fontsize=10)
    output["pipeline"] = _save_figure(fig, folder, "pipeline")
    shown = [(PRIMARY, "Within-dataset ASD-Control AUROC"), ("auroc_ovr_macro", "Three-class Macro AUROC"),
             ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro F1"), ("control_recall", "Control recall")]
    fig, axes = plt.subplots(2, len(shown), figsize=(21, 8), constrained_layout=True)
    for row, split in enumerate(("val", "test")):
        for ax, (metric, title) in zip(axes[row], shown):
            selected = summary.loc[summary.split.eq(split)].set_index("version").reindex(VERSIONS)
            ax.bar(range(5), selected[metric+"_mean"], yerr=selected[metric+"_std"], capsize=3, color=[colors[v] for v in VERSIONS])
            for i, version in enumerate(VERSIONS):
                values = metrics.loc[metrics.split.eq(split)&metrics.version.eq(version), metric].to_numpy()
                ax.scatter(i+np.linspace(-.12,.12,len(values)), values, s=20, color="#19384b", zorder=4)
            if "auroc" in metric:ax.axhline(.5,color="gray",ls="--",lw=1)
            ax.set(title=f"{split}: {title}", xticks=range(5), xticklabels=VERSIONS, ylim=(0,1))
    output["classification"] = _save_figure(fig, folder, "classification_metrics")
    fig, axes = plt.subplots(1, 5, figsize=(18, 4), constrained_layout=True)
    primary = int(config.get("primary_seed", SEEDS[0]))
    for ax, version in zip(axes, VERSIONS):
        frame = predictions[(version, primary, "test")]
        cm = confusion_matrix(frame.diagnosis, frame[list(PROBS)].to_numpy().argmax(1), labels=range(3))
        fractions = cm / np.maximum(cm.sum(1,keepdims=True),1)
        ax.imshow(fractions,vmin=0,vmax=1,cmap="Blues")
        for i in range(3):
            for j in range(3):ax.text(j,i,str(cm[i,j]),ha="center",va="center")
        ax.set(title=version,xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel="Predicted",ylabel="Diagnosis")
        ax.tick_params(axis="x",rotation=35)
    output["confusion"] = _save_figure(fig,folder,"confusion_matrices")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, row in bootstrap.reset_index(drop=True).iterrows():
        if pd.notna(row.ci_lower_95) and pd.notna(row.ci_upper_95):
            ax.plot([row.ci_lower_95,row.ci_upper_95],[i,i],color=colors[row.candidate],lw=2)
            ax.scatter(row.difference,i,color=colors[row.candidate],s=35)
    ax.axvline(0,color="gray",ls="--")
    ax.set(yticks=range(len(bootstrap)),yticklabels=[f"{v} - v0" for v in bootstrap.candidate],
        xlabel="Primary-seed paired donor difference in within-dataset AUROC")
    ax.invert_yaxis(); output["bootstrap"] = _save_figure(fig,folder,"paired_within_dataset_auroc")
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, version in enumerate(VERSIONS):
        values = knn.loc[knn.version.eq(version),"purity"].to_numpy()
        ax.bar(i,np.mean(values),yerr=np.std(values,ddof=1),capsize=3,color=colors[version])
        ax.scatter(i+np.linspace(-.12,.12,len(values)),values,color="#19384b",s=20,zorder=4)
    ax.set(xticks=range(5),xticklabels=VERSIONS,ylim=(0,1),ylabel=f"Test-to-train cell-type kNN purity, k={config.get('knn_k',30)}")
    output["knn"] = _save_figure(fig,folder,"knn_purity")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for version in VERSIONS:
        folder_run = paths[(version,primary)]
        training = pd.read_csv(folder_run/"training.tsv",sep="\t")
        axes[0].plot(training["update"],training.loss.rolling(100,min_periods=1).mean(),label=version,color=colors[version])
        validation = pd.DataFrame(read_json(folder_run/"validation_history.json"))
        axes[1].plot(validation["update"],validation.macro_donor_class_ce,marker=".",label=version,color=colors[version])
    axes[0].set(xlabel="E2 update",ylabel="Native training objective, rolling100 mean")
    axes[1].set(xlabel="E2 update",ylabel="Validation macro donor/class CE")
    axes[1].legend(); output["training"] = _save_figure(fig,folder,"training_validation_curves")
    if len(source_metrics):
        datasets = sorted(source_metrics.dataset.unique())
        fig, axes = plt.subplots(1,len(datasets),figsize=(6*len(datasets),4),squeeze=False,constrained_layout=True)
        for ax, dataset in zip(axes[0],datasets):
            for i,version in enumerate(VERSIONS):
                values = pd.to_numeric(source_metrics.loc[source_metrics.dataset.eq(dataset)&source_metrics.version.eq(version)&source_metrics.split.eq("test"),"asd_vs_control_auroc"],errors="coerce").dropna().to_numpy()
                if len(values):ax.bar(i,values.mean(),yerr=values.std(ddof=1) if len(values)>1 else 0,capsize=3,color=colors[version])
            ax.axhline(.5,color="gray",ls="--");ax.set(title=dataset,xticks=range(5),xticklabels=VERSIONS,ylim=(0,1),ylabel="Within-source ASD-Control AUROC")
        output["sources"] = _save_figure(fig,folder,"dataset_specific_auroc")
    for key,title in (("diagnosis","Diagnosis"),("cell_type","Cell type"),("dataset","Source dataset")):
        if not coordinates:continue
        categories=sorted(panel[key].astype(str).unique());fig,axes=plt.subplots(1,5,figsize=(20,4.6))
        order=np.random.default_rng(0).permutation(len(panel))
        for ax,version in zip(axes,VERSIONS):
            xy=coordinates[version]
            for i,category in enumerate(categories):
                pick=order[panel[key].astype(str).to_numpy()[order]==category]
                ax.scatter(xy[pick,0],xy[pick,1],s=2,alpha=.55,linewidths=0,color=plt.get_cmap("tab10")(i%10),label=category,rasterized=True)
            ax.set(title=version,xticks=[],yticks=[])
        handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=min(5,len(categories)),markerscale=4)
        fig.suptitle(title);fig.tight_layout(rect=(0,.07,1,.95))
        output["umap_"+key]=_save_figure(fig,folder,"umap_"+key)
    return output


def _table(frame, columns):
    rows=["| "+" | ".join(columns)+" |","|"+"---|"*len(columns)]
    for _,row in frame.iterrows():
        values=[]
        for key in columns:
            value=row[key]
            if isinstance(value,(float,np.floating)):value=f"{value:.4f}" if np.isfinite(value) else "—"
            values.append(str(value).replace("|","\\|"))
        rows.append("| "+" | ".join(values)+" |")
    return "\n".join(rows)


def render_report(report,config,metadata,summary,ranking,bootstrap,knn_summary,source_table,figures_,runtime,source_baseline):
    test=summary.loc[summary.split.eq("test")].copy()
    counts=metadata[["donor_id","diagnosis","split"]].drop_duplicates().groupby(["split","diagnosis"]).size().unstack(fill_value=0).reindex(["train","val","test"])
    counts.columns=CLASSES;counts=counts.reset_index()
    lines=["# scVI 보정 발현 3,000유전자 · v0–v4 재평가","",
        f"완료: {now()} · 학습 서버 · 기존 E1 고정 · E2 5모델 × 3 seed = 15회","",
        f"**같은 보정 발현을 사용한 validation 데이터셋 내부 ASD–Control AUROC의 점추정 상위 버전은 `{ranking.version.iloc[0]}`다.** "
        "각 모델의 test 결과와 정상군 recall을 함께 확인한다. 이 순위는 통계적으로 입증된 우월성과 다르다.","",
        "## 입력과 비교한 모델","",
        "협업 모델 원본 `corrected_expr.npy`의 73,340세포 × 3,000유전자는 이미 **log1p CP10k** 단위다. "
        "기존 정책에 따라 혼합 진단 donor 세 명을 제외한 69,740세포·93 donor를 사용했다. "
        "원본의 3,000유전자 순서와 세포 대응을 그대로 유지하며, 다시 log1p·library-size 정규화·HVG 선택을 하지 않았다. "
        "이 목록은 보호한 risk/target 유전자와 train-HVG 보충으로 구성된 기존 목록이며 단순한 새 3,000-HVG 선택이 아니다.","",
        _table(counts,["split",*CLASSES]),"",
        "| 버전 | 대표 모델 | E1 지식 유전자 범위 | 이번 E2 입력 |","|---|---|---:|---|",
        *[f"| {v} | {DESCRIPTIONS[v]} | {'30,031' if v=='v4' else '78,414'} | {'384차원 RNA 근거 → 7토큰' if v=='v2' else '128차원 RNA 가중 평균'} |" for v in VERSIONS],"",
        "각 버전의 기존 확정 E1을 읽기 전용으로 재사용하고 정확한 3,000개 유전자 행만 RNA 집계에 사용했다. "
        "v4는 네 text view를 결합한 `all` 조건의 사전 지정 E1(seed20261126)을 세 E2 seed에 공통으로 사용했다. "
        "원래 E1의 유전자·관계 범위가 버전별로 달라 **지식 그래프까지 동일하게 맞춘 순수 구조 대조실험은 아니다.** "
        "이번 변동성은 새로운 세 E2 학습의 seed 차이이며 E1 재학습 불확실성을 포함하지 않는다.","",
        f"![그림 1. 공통 입력과 학습 흐름]({figures_['pipeline']})","",
        "그림 1. 보정 발현을 행합으로 나눈 가중치와 버전별 H로 readout을 새로 계산하고, 훈련 donor 통계로 표준화했다. "
        "v2는 전역 및 두 질환별 근거를 별도로 정규화한다. **SysVI30 좌표는 어떤 버전에도 추가하지 않았다.** "
        "E2는 세 seed 각각 2,580 update를 새로 학습했다. v2는 CE+0.1 disease-NCE, 나머지는 CE+0.1 donor-SupCon을 유지했다.","",
        "## 모델 선택과 질환 분류","",
        "각 seed의 checkpoint는 전체 적격 validation donor×세포 유형×영역의 macro donor/class CE가 가장 낮은 상태로 선택했다. "
        "그 다음 세 seed의 validation 데이터셋 내부 ASD–Control AUROC 평균으로 버전을 정렬했다. Test로 모델이나 checkpoint를 선택하지 않았다.","",
        _table(ranking,["validation_point_rank","version",PRIMARY+"_mean",PRIMARY+"_std","control_recall_mean","balanced_accuracy_mean"]),"",
        "Test 결과(세 E2 seed 평균 ± 표준편차의 원값):","",
        _table(test,["version",PRIMARY+"_mean",PRIMARY+"_std","auroc_ovr_macro_mean","balanced_accuracy_mean","macro_f1_mean","control_recall_mean","asd_recall_mean"]),"",
        "주 AUROC는 각 데이터셋 안에서 실제 ASD·Control donor만 남겨 `P(ASD)/(P(ASD)+P(Control))`로 계산한 AUROC의 동일 가중 평균이다. "
        "원래 평가 집단에서 두 진단이 모두 있는 출처를 고정한다. 3분류 Macro OVR AUROC는 Control·ASD·Dup15q 각각의 일대나머지 AUROC 평균으로 다른 질문이다. "
        "같은 donor가 여러 dataset에 포함될 수 있어 출처별 donor 수를 더해 독립 donor 수로 세지 않는다.","",
        "실제 예측은 그룹의 **세포 embedding 평균 → 해당 버전의 진단 head → softmax**이며 donor 안 그룹 확률을 동일 가중한다. "
        "데이터셋 내부 평가는 donor×dataset×유형×영역에 같은 절차를 적용한다. 세포 확률의 단순 평균을 대체값으로 쓰지 않았다.","",
        f"![그림 2. Validation과 test 분류]({figures_['classification']})","",
        "그림 2. 막대·오차막대는 세 seed 평균±표준편차, 점은 개별 seed다. AUROC 점선은 0.5다. "
        "세 seed는 같은 donor를 공유하므로 독립 cohort 세 개의 재현성을 뜻하지 않는다.","",
        f"![그림 3. 대표 seed의 진단별 혼동행렬]({figures_['confusion']})","",
        "그림 3. 색은 실제 진단별 정규화 비율, 숫자는 donor 수다. 정상군을 실제로 얼마나 맞추는지 AUROC와 함께 본다.","",
        "## 출처별 질환 구분과 대응 비교","",
        _table(source_table,["version","dataset","asd_vs_control_auroc_mean","asd_vs_control_auroc_std"]),"",
    ]
    if "sources" in figures_:lines += [f"![그림 4. 데이터셋별 ASD–Control AUROC]({figures_['sources']})","",
        "그림 4. 같은 출처 안의 ASD·Control 비교다. 두 진단이 모두 없는 출처의 이진 AUROC는 정의하지 않는다.",""]
    lines += [_table(bootstrap,["candidate","baseline","seed","difference","ci_lower_95","ci_upper_95","valid_replicates"]),"",
        f"![그림 5. v0 대비 대응 donor 차이]({figures_['bootstrap']})","",
        f"그림 5. 사전에 정한 대표 학습 seed {config.get('primary_seed',SEEDS[0])}에서 v1–v4를 v0와 비교했다. "
        f"진단별 donor 수를 유지한 {config.get('bootstrap_replicates',999):,}회 재추출에서 같은 donor의 여러 출처 행을 함께 이동시킨다. "
        "필요한 출처의 ASD·Control이 빠진 반복은 제외하고 유효 반복 수를 기록했다. "
        "구간은 고정 대표 모델의 donor 불확실성으로, 세 seed 평균 차이의 신뢰구간이 아니다. "
        "네 비교의 개별 95% 구간이며 동시 구간·AUROC 차이의 보정 p값으로 해석하지 않는다.","",
        "## 세포 유형 보존과 표현","",
        _table(knn_summary,["version","purity_mean","purity_std","accuracy_mean","accuracy_std"]),"",
        f"![그림 6. 공통 패널의 kNN 순도]({figures_['knn']})","",
        f"그림 6. 같은 test query 최대 {config.get('knn_query_cap',3000):,}세포와 train reference 최대 {config.get('knn_reference_cap',12000):,}세포를 모든 버전·seed에 사용했다. "
        "donor 분할이 달라 같은 donor가 이웃에 들어가지 않는다. cosine 거리의 k=30 이웃에서 같은 유형 비율을 구하고, "
        "donor×유형 평균 → 유형 안 donor 평균 → 유형 동일 가중 평균으로 요약했다. 질환 예측 정확도와 다른 지표다.","",
    ]
    for key,title in (("diagnosis","진단"),("cell_type","세포 유형"),("dataset","연구 출처")):
        if "umap_"+key in figures_:lines += [f"![UMAP: {title}]({figures_['umap_'+key]})",""]
    if any(k.startswith("umap_") for k in figures_):lines += ["UMAP은 대표 seed에서 같은 최대 12,000개 cell ID를 사용하고 버전별로 독립 적합했다. "
        "모든 분할을 포함한 기술적 시각화이며 패널 간 축·방향·거리값 자체를 직접 비교하지 않는다.",""]
    lines += [f"![그림 7. 학습·검증 곡선]({figures_['training']})","",
        "그림 7. 각 버전의 원래 학습 목표와 validation CE다. v2의 보조 목표가 다르므로 학습 loss 절대값을 버전 간 공통 성능 점수로 비교하지 않는다.","",
        "## 실행·해석 범위","",
        _table(runtime,["version","seed","readout_dim","best_update","updates_completed","trainable_parameters","elapsed_seconds"]),"",
        "학습 시간은 초기화·데이터 접근이 포함된 실행 시간이며 동일한 warm-up의 CUDA kernel benchmark가 아니다. "
        "원본 scVI는 기존 96 donor 전체로 적합돼 test도 upstream 보정에 포함됐다. 현재 93 donor와 test19명도 이미 사용한 cohort다. "
        "새 train-only 보정이나 외부 연구 일반화 검증으로 해석하지 않는다. Test Dup15q는 2 donor다.","",
        "연구 출처별 세포 비율만 입력하는 참고 분류:","",
        _table(pd.DataFrame([dict(split=s,**{k:source_baseline.get(s,{}).get(k,np.nan) for k in ['asd_vs_control_auroc','auroc_ovr_macro','balanced_accuracy','control_recall']}) for s in ('val','test')]),
            ["split","asd_vs_control_auroc","auroc_ovr_macro","balanced_accuracy","control_recall"]),"",
        "이 참고값은 전체 donor 분류의 출처 연관 진단이며 주 지표인 데이터셋 내부 AUROC와 직접 같은 수치로 비교하지 않는다. "
        "출처만으로 진단이 예측된다는 사실만으로 특정 모델의 정보 누출이나 생물학적 신호를 확정하지 않는다.","",
        "## 결과 위치","",
        "- [전체 seed 지표](tables/metrics.tsv) · [seed 평균·표준편차](tables/seed_summary.tsv)",
        "- [Validation 순위](tables/validation_ranking.tsv) · [대응 donor 구간](tables/paired_donor_bootstrap.tsv)",
        "- [kNN 결과](tables/knn_metrics.tsv) · [공통 query 패널](tables/knn_query_panel.tsv) · [공통 reference 패널](tables/knn_reference_panel.tsv)",
        "- [최종 검증](final_verification.json) · [산출물 해시](report_manifest.json)","",
    ]
    (report/"report.md").write_text("\n".join(lines))


def evaluate(study_root, config=None, progress=None):
    root=Path(study_root).resolve()
    if config is None:config=read_json(root/"config.json")
    elif isinstance(config,(str,Path)):config=read_json(config)
    report=root/"reports";report.mkdir(parents=True,exist_ok=True)
    for name in ("tables","figures"):(report/name).mkdir(exist_ok=True)
    helper,helper_path=merged_helpers(root,config)
    paths,records,inputs=load_runs(root,config)
    metadata_path=root/"prepared/metadata.tsv"
    metadata=normalize_metadata(pd.read_csv(metadata_path,sep="\t",keep_default_na=False))
    require(len(metadata)==int(config.get("expected_cells",69740)) and metadata.donor_id.nunique()==int(config.get("expected_donors",93)),"Cohort dimensions changed")
    expected_split=config.get("expected_split_donors",{"train":55,"val":19,"test":19})
    require(metadata.drop_duplicates("donor_id").split.value_counts().to_dict()==expected_split,"Donor partition changed")
    inputs[str(metadata_path)]=sha(metadata_path);inputs[str(helper_path)]=sha(helper_path)
    genes_path=root/"prepared/genes.tsv"
    require(genes_path.exists() and len(pd.read_csv(genes_path,sep="\t"))==int(config.get("n_genes",3000)),"The exact3000gene list is required")
    inputs[str(genes_path)]=sha(genes_path)
    rows,source_rows,predictions,source_predictions,runtime=[],[],{},{},[]
    for (version,seed),folder in paths.items():
        record=records[(version,seed)]
        runtime.append(dict(version=version,seed=seed,readout_dim=record["readout_dim"],
            best_update=record.get("best_update",-1),updates_completed=record["updates_completed"],
            trainable_parameters=record.get("trainable_parameters",record.get("E2_trainable_parameters",np.nan)),
            elapsed_seconds=record.get("elapsed_seconds",record.get("run_elapsed_seconds",np.nan))))
        for split in ("val","test"):
            dpath=folder/f"{split}_donor_predictions.tsv";spath=folder/f"{split}_dataset_donor_predictions.tsv"
            donors,sources=prediction_frame(dpath),prediction_frame(spath,source=True)
            _check_units(donors,metadata,split);_check_units(sources,metadata,split,source=True)
            _check_group_means(folder,split,donors,inputs)
            donors["split"]=split;sources["split"]=split
            ordinary=helper.classification_metrics(donors.diagnosis.to_numpy(),donors[list(PROBS)].to_numpy())
            within=helper.within_dataset_metrics_from_donors(sources,split)
            rows.append(dict(version=version,seed=seed,split=split,
                **{key:ordinary[key] for key in METRICS if key!=PRIMARY},
                **{PRIMARY:within[PRIMARY]},n_donors=ordinary["n_donors"],
                n_datasets_with_asd_and_control=within["n_datasets_with_asd_and_control"]))
            for dataset,value in within["by_dataset"].items():
                source_rows.append(dict(version=version,seed=seed,split=split,dataset=dataset,
                    **{key:value[key] for key in ['n_donors','asd_vs_control_auroc','balanced_accuracy','control_recall','asd_recall']}))
            predictions[(version,seed,split)]=donors;source_predictions[(version,seed,split)]=sources
            inputs[str(dpath)],inputs[str(spath)]=sha(dpath),sha(spath)
    metrics=pd.DataFrame(rows);source_metrics=pd.DataFrame(source_rows)
    summary,ranking=seed_summary(metrics)
    selection=dict(criterion="mean seed validation within-dataset ASD-Control AUROC",validation_point_top_version=str(ranking.version.iloc[0]),
        test_used_for_model_selection=False,point_rank_is_not_proven_superiority=True)
    save_json(report/"selection.json",selection)
    bootstrap=[];primary=int(config.get("primary_seed",SEEDS[0]))
    for candidate in VERSIONS[1:]:
        _progress(progress,"scvi3000_paired_bootstrap",candidate=candidate,baseline="v0")
        value=helper.paired_within_dataset_bootstrap(source_predictions[("v0",primary,"test")],source_predictions[(candidate,primary,"test")],
            int(config.get("bootstrap_replicates",999)),seed=int(config.get("bootstrap_seed",20261203)))
        value.pop("seed",None)
        bootstrap.append(dict(candidate=candidate,baseline="v0",seed=primary,**value))
    bootstrap=pd.DataFrame(bootstrap)
    runtime=pd.DataFrame(runtime)
    for name,table in [("metrics",metrics),("seed_summary",summary),("validation_ranking",ranking),
        ("dataset_metrics",source_metrics),("paired_donor_bootstrap",bootstrap),("runtime",runtime)]:
        table.to_csv(report/"tables"/f"{name}.tsv",sep="\t",index=False)
    source_table=source_metrics.loc[source_metrics.split.eq("test")].groupby(["version","dataset"],as_index=False).agg(
        asd_vs_control_auroc_mean=("asd_vs_control_auroc","mean"),asd_vs_control_auroc_std=("asd_vs_control_auroc","std"))
    source_table.to_csv(report/"tables/dataset_seed_summary.tsv",sep="\t",index=False)
    knn,coordinates,panel=geometry(root,config,metadata,paths,helper,report,progress)
    knn_summary=knn.groupby("version",as_index=False).agg(purity_mean=("purity","mean"),purity_std=("purity","std"),
        accuracy_mean=("accuracy","mean"),accuracy_std=("accuracy","std"))
    knn_summary.to_csv(report/"tables/knn_seed_summary.tsv",sep="\t",index=False)
    source_baseline=helper.source_only_baseline(metadata,seed=0)
    save_json(report/"source_only_baseline.json",source_baseline)
    images=figures(report,config,metrics,summary,source_metrics,bootstrap,knn,predictions,coordinates,panel,paths)
    render_report(report,config,metadata,summary,ranking,bootstrap,knn_summary,source_table,images,runtime,source_baseline)
    broken=[]
    for ref in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',(report/"report.md").read_text()):
        if ref.startswith(("http:","https:","#")) or ref in ("final_verification.json","report_manifest.json"):continue
        if not (report/ref.split("#")[0]).exists():broken.append(ref)
    require(not broken,f"Broken report references: {broken}")
    outputs=[report/"report.md",report/"selection.json",report/"source_only_baseline.json"]
    outputs += [p for name in ("tables","figures") for p in (report/name).rglob("*") if p.is_file() and not p.name.endswith(".partial")]
    manifest=dict(complete=True,completed_KST=now(),versions=list(VERSIONS),seeds=list(map(int,config.get("seeds",SEEDS))),
        completed_runs=15,inputs_sha256=inputs,output_sha256={str(p.relative_to(report)):sha(p) for p in outputs},
        evaluator_code_path=str(Path(__file__).resolve()),evaluator_code_sha256=sha(__file__),figures=images,selection=selection,
        prior_retrained=False,use_sysvi=False,upstream_scvi_fit_scope="original96donors, frozen",test_cohort_previously_inspected=True,
        evaluation_launched_training=False,source_data_modified=False,primary_bootstrap_scope="fixed primary E2 seed; paired donor blocks")
    save_json(report/"report_manifest.json",manifest)
    final=dict(complete=True,completed_KST=now(),runs_completed=15,expected_runs=15,figures=len(images),
        all_committed_artifact_hashes_verified=True,identical_donor_and_source_units=True,report_links_broken=broken,
        report=str(report/"report.md"),test_used_for_model_selection=False,prior_retrained=False,use_sysvi=False,
        validation_point_top_version=selection["validation_point_top_version"],evaluation_launched_training=False)
    save_json(report/"final_verification.json",final)
    _progress(progress,"scvi3000_report_complete",**final)
    return final


def main(argv=None):
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=root)
    parser.add_argument("--config",type=Path)
    args=parser.parse_args(argv)
    final=evaluate(args.root,args.config)
    print(json.dumps(final,ensure_ascii=False,indent=2))
    return 0


if __name__=="__main__":raise SystemExit(main())
