#!/usr/bin/env python3
"""Seven-model UMAP illustrations of completed, unchanged benchmark embeddings.

No encoder, probe, benchmark metric or existing figure is recomputed. Each
model gets its own full-cohort UMAP; its two annotation rows share coordinates.
The optional P2 heldout view only subsets those same coordinates.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import sys
import time
import warnings

# This process alone uses CPU. Set before NumPy/Numba/UMAP imports.
for _name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[3]
TRAIN_SEED = 20261111
UMAP_SEED = 20261112
MODELS = ["scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50"]
LABELS = {"scnet": "scNET", "scgnn": "scGNN 2.0", "scgae": "scGAE",
          "cgc": "CGCompass", "gcn": "GCN", "mlp": "MLP", "pca50": "PCA50"}
VERSIONS = {"P1": "p1_native_loss_v1", "P2": "p2_diagnosis_loss_v1"}
SPLITS = {"velmeshev": "seed_20261105_fold_0", "perez": "pair_0"}
DATA_LABELS = {"velmeshev": "Velmeshev", "perez": "Perez"}
UMAP_PARAMETERS = {"n_components": 2, "n_neighbors": 30, "metric": "cosine",
                   "min_dist": .3, "spread": 1., "random_state": UMAP_SEED,
                   "transform_seed": UMAP_SEED, "n_jobs": 1,
                   "low_memory": True, "init": "spectral"}


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def environment():
    versions = {}
    for package in ["umap-learn", "numpy", "pandas", "scipy", "scikit-learn",
                    "numba", "pynndescent", "matplotlib"]:
        versions[package] = importlib.metadata.version(package)
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "packages": versions, "available_ram_gib": psutil.virtual_memory().available / 1024**3,
            "disk_free_gib": shutil.disk_usage(ROOT).free / 1024**3,
            "cpu_count": psutil.cpu_count(), "umap_jobs": 1,
            "gpu_used": False, "script_sha256": sha256(__file__)}


def prepared_dataset(dataset):
    folder = ROOT / "Common/data/metadata/gnn_benchmark_v1" / dataset
    metadata = read_json(folder / "manifest.json")
    execution = read_json(folder / "execution_manifest.json")
    for name in ["obs.tsv", "source_rows.npy"]:
        if sha256(folder / name) != metadata["artifact_sha256"][name]:
            raise ValueError(f"Prepared cell-order artifact changed: {dataset}/{name}")
    for name in ["x512.npy", "execution_gene_indices.npy"]:
        if sha256(folder / name) != execution["artifact_sha256"][name]:
            raise ValueError(f"Prepared execution input changed: {dataset}/{name}")
    obs = pd.read_csv(folder / "obs.tsv", sep="\t", dtype={"cell_id": str, "donor_id": str})
    if len(obs) != metadata["cells"] or obs.cell_id.isna().any() or obs.cell_id.duplicated().any():
        raise ValueError("A unique, complete prepared cell ID order is required.")
    if set(obs.cell_type) != set(metadata["cell_types"]):
        raise ValueError("Cell type annotations disagree with the prepared cohort.")
    source_rows = np.load(folder / "source_rows.npy", allow_pickle=False)
    if len(source_rows) != len(obs) or not np.array_equal(source_rows, obs.source_row.to_numpy()):
        raise ValueError("Prepared source-row/cell ID association changed.")
    cell_digest = hashlib.sha256(("\n".join(obs.cell_id) + "\n").encode()).hexdigest()
    splits = read_json(folder / "splits.json")["splits"]
    selected = next(s for s in splits if s["id"] == SPLITS[dataset])
    if set(map(str, selected["train"])) & set(map(str, selected["test"])):
        raise ValueError("Overlapping training/heldout donors.")
    return {"folder": folder, "metadata": metadata, "execution": execution, "obs": obs,
            "split": selected, "cell_id_sha256": cell_digest,
            "source_hashes": {name: sha256(folder / name) for name in
                              ["manifest.json", "execution_manifest.json", "obs.tsv", "source_rows.npy",
                               "execution_gene_indices.npy", "x512.npy", "splits.json"]}}


def source_embedding(pipeline, dataset, model, run_id, data):
    if model == "pca50":
        folder = ROOT / "Common/reports/gnn_benchmark/pca50" / run_id / dataset
        metadata_path = folder / "run.json"
        metadata = read_json(metadata_path)
        completion_path = folder / "completion.json"
    else:
        split = "all_splits" if pipeline == "P1" else SPLITS[dataset]
        folder = (ROOT / "GNN_pilot" / pipeline / "results/benchmarks" / VERSIONS[pipeline]
                  / run_id / dataset / model / split / f"seed_{TRAIN_SEED}")
        metadata_path = folder / "manifest.json"
        metadata = read_json(metadata_path)
        completion_path = folder / "completion.json"
    completion = read_json(completion_path)
    if completion.get("status") not in {"complete", "completed"}:
        raise ValueError(f"Source is not complete: {folder}")
    if metadata.get("seed") != TRAIN_SEED or metadata.get("model") != model:
        raise ValueError(f"Unexpected source model/seed: {folder}")
    if metadata.get("dataset") != dataset:
        raise ValueError(f"Source dataset mismatch: {folder}")
    if model != "pca50":
        updates = metadata.get("completed_updates", metadata.get("optimizer_updates"))
        if updates != 3000 or Path(metadata["prepared"]).resolve() != data["folder"].resolve():
            raise ValueError("Source must use the same completed primary prepared cohort.")
        if model == "scgae":
            if metadata.get("preprocessing_backend") != "scgae_global_zscore_v1":
                raise ValueError("Legacy unscaled scGAE is excluded.")
            if pipeline == "P2" and metadata.get("encoder_backend") != "spektral_equations_torch_scaled_v2":
                raise ValueError("Unexpected P2 scGAE encoder backend.")
        if pipeline == "P1" and model == "cgc" and metadata.get("optimizer_backend") != "cgc_official_optimizer_v1":
            raise ValueError("Legacy P1 CGCompass optimizer is excluded.")
        if pipeline == "P2":
            if metadata["split_id"] != SPLITS[dataset]:
                raise ValueError("Unexpected P2 source fold.")
            if metadata["prepared_manifest_sha256"] != data["source_hashes"]["manifest.json"]:
                raise ValueError("P2 prepared manifest changed after fitting.")
            if metadata["execution_manifest_sha256"] != data["source_hashes"]["execution_manifest.json"]:
                raise ValueError("P2 execution context changed after fitting.")
            for field in ["train", "test"]:
                if set(map(str, metadata[field + "_donors"])) != set(map(str, data["split"][field])):
                    raise ValueError("P2 diagnosis-mask split mismatch.")
        else:
            saved = metadata["execution_manifest"]["artifact_sha256"]
            if saved != data["execution"]["artifact_sha256"]:
                raise ValueError("P1 execution input/context artifacts changed after fitting.")
    path = folder / "embedding.npy"
    original_sha = sha256(path)
    values = np.array(np.load(path, allow_pickle=False), dtype=np.float32, copy=True)
    if values.ndim != 2 or values.shape[0] != len(data["obs"]) or not np.isfinite(values).all():
        raise ValueError(f"Invalid or mismatched cell embedding: {path}")
    match = {"rows_equal_prepared_cells": True, "unique_prepared_cell_ids": True,
             "ordered_cell_id_sha256": data["cell_id_sha256"],
             "explicit_cell_ids_stored_inside_embedding": False,
             "row_order_evidence": "prepared cohort and frozen input/context provenance; canonical full-row readout contract"}
    if model == "pca50":
        if metadata.get("cells") != len(values) or metadata.get("components") != 50 or values.shape[1] != 50:
            raise ValueError("PCA50 reference cohort/shape mismatch.")
        with np.load(folder / "pca_transform.npz", allow_pickle=False) as transform:
            if not np.array_equal(transform["gene_indices"], np.load(data["folder"] / "execution_gene_indices.npy")):
                raise ValueError("PCA reference feature order differs from execution512.")
            x = np.load(data["folder"] / "x512.npy", mmap_mode="r")
            reconstructed = (x - transform["mean"]) @ transform["components"].T
        error = float(np.max(np.abs(reconstructed - values)))
        if not np.allclose(reconstructed, values, atol=5e-5, rtol=1e-5):
            raise ValueError("PCA projection does not reproduce the prepared cell row order.")
        match.update(pca_projection_max_abs_error=error,
                     row_order_evidence="recomputed saved PCA transform on the ordered prepared x512; matching gene indices and prepared obs/source-row hashes")
    return values, {"model": model, "source_dir": str(folder), "embedding_path": str(path),
                    "embedding_sha256_before": original_sha, "embedding_dimension": values.shape[1],
                    "manifest_path": str(metadata_path), "manifest_sha256": sha256(metadata_path),
                    "completion_sha256": sha256(completion_path),
                    "encoder_backend": metadata.get("encoder_backend", "native_source_encoder"),
                    "cell_matching": match, "zero_norm_embedding_rows": int((np.linalg.norm(values, axis=1) == 0).sum())}


def coordinates(values, provenance, data, table_folder, memory_cache, force=False):
    import umap
    key_record = {"embedding_sha256": provenance["embedding_sha256_before"],
                  "ordered_cell_id_sha256": data["cell_id_sha256"],
                  "umap_version": umap.__version__, "parameters": UMAP_PARAMETERS}
    key = hashlib.sha256(json.dumps(key_record, sort_keys=True).encode()).hexdigest()
    path = table_folder / f"{provenance['model']}_coordinates.npz"
    reused = False
    recorded_warnings = []
    began = time.monotonic()
    if not force and path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["cache_key"]) != key:
                raise ValueError(f"Existing UMAP cache has different inputs/settings: {path}; choose --force to replace it.")
            result = archive["coordinates"].copy()
        reused = True
    elif key in memory_cache:
        result = memory_cache[key].copy()
        reused = True
    else:
        print(f"  UMAP fitting {provenance['model']}: {len(values):,} cells × {values.shape[1]}D", flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = umap.UMAP(**UMAP_PARAMETERS).fit_transform(values)
        recorded_warnings = [str(item.message) for item in caught]
    result = np.asarray(result, dtype=np.float32)
    if result.shape != (len(values), 2) or not np.isfinite(result).all():
        raise ValueError("UMAP did not preserve a finite coordinate for every input cell.")
    if not reused or not path.exists():
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, coordinates=result, cache_key=np.array(key),
                                input_and_parameter_record=np.array(json.dumps(key_record, sort_keys=True)))
        temporary.replace(path)
    memory_cache[key] = result.copy()
    return result, {"coordinate_cache": str(path), "coordinate_cache_sha256": sha256(path),
                    "cache_key": key, "reused_exact_input_parameter_cache": reused,
                    "elapsed_seconds": time.monotonic() - began, "warnings": recorded_warnings,
                    "peak_process_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2}


def panel(paths, coords, sources, obs, pipeline, dataset, heldout_mask=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    cell_types = sorted(set(obs.cell_type))
    palette = ["#3976ab", "#e18d2d", "#489667"]
    type_colors = dict(zip(cell_types, palette))
    conditions = sorted(set(obs.condition), key=lambda x: (str(x).lower() != "control", str(x)))
    condition_colors = {condition: "#87909c" if str(condition).lower() == "control" else "#bd4053"
                        for condition in conditions}
    order = np.random.default_rng(UMAP_SEED).permutation(len(obs))
    selected = np.ones(len(obs), bool) if heldout_mask is None else np.asarray(heldout_mask, bool)
    order = order[selected[order]]
    fig, axes = plt.subplots(2, len(MODELS), figsize=(23.5, 7.4))
    for column, model in enumerate(MODELS):
        xy = coords[model]
        center = (xy.min(0) + xy.max(0)) / 2
        radius = max(float(np.ptp(xy, axis=0).max()) * .54, 1e-3)
        for row, (field, colors) in enumerate([("cell_type", type_colors), ("condition", condition_colors)]):
            ax = axes[row, column]
            ax.scatter(xy[order, 0], xy[order, 1], s=2.0, c=obs.iloc[order][field].map(colors),
                       alpha=.65, linewidths=0, rasterized=True)
            ax.set_xlim(center[0] - radius, center[0] + radius)
            ax.set_ylim(center[1] - radius, center[1] + radius)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#d5d9de"); spine.set_linewidth(.6)
            if row == 0:
                ax.set_title(f"{LABELS[model]}\n{sources[model]['embedding_dimension']}D embedding", fontsize=12, pad=8)
            if column == 0:
                ax.set_ylabel(("Cell type" if row == 0 else "Condition") + "\nUMAP 2", fontsize=12)
            if row == 1:
                ax.set_xlabel("UMAP 1", fontsize=9)
    selection = "full primary cohort" if heldout_mask is None else "heldout donors/lines only; original full-cohort coordinates"
    split = "all_splits encoder" if pipeline == "P1" else SPLITS[dataset]
    fig.suptitle(f"{pipeline} | {DATA_LABELS[dataset]} | {selection} | n={int(selected.sum()):,}", fontsize=17, y=.992)
    fig.text(.5, .948, f"Training seed {TRAIN_SEED} · {split} · separate cosine UMAP per model · k=30, min_dist=0.3, UMAP seed {UMAP_SEED}",
             ha="center", fontsize=10, color="#444b54")
    type_handles = [Line2D([], [], marker="o", linestyle="", markersize=6, color=type_colors[t], label=t) for t in cell_types]
    condition_handles = [Line2D([], [], marker="o", linestyle="", markersize=6, color=condition_colors[t], label=t) for t in conditions]
    fig.legend(handles=type_handles, title="Top row: cell type", loc="upper left", bbox_to_anchor=(.035, .927), ncol=len(type_handles), frameon=False, fontsize=10, title_fontsize=10)
    fig.legend(handles=condition_handles, title="Bottom row: condition", loc="upper right", bbox_to_anchor=(.965, .927), ncol=len(condition_handles), frameon=False, fontsize=10, title_fontsize=10)
    fig.text(.5, .012, "Coordinates are shared between annotation rows, not aligned across models. UMAP separation is descriptive, not a disease-performance test.", ha="center", fontsize=10, color="#555e68")
    fig.subplots_adjust(left=.032, right=.99, bottom=.07, top=.80, wspace=.12, hspace=.19)
    for path in paths:
        path = Path(path)
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        fig.savefig(temporary, format=path.suffix[1:], dpi=180, bbox_inches="tight", facecolor="white")
        temporary.replace(path)
    plt.close(fig)


def write_markdown(summary, pipeline, run_id):
    lines = [f"# {pipeline} · 7개 모델 UMAP 비교", "", f"실행: `{run_id}` · 학습 seed: `{TRAIN_SEED}` · UMAP seed: `{UMAP_SEED}`", "",
             "같은 주분석 세포를 일곱 모델에서 비교한 시각화다. 각 열은 별도로 fit한 UMAP이며, 열 안의 cell type·condition 두 행은 같은 좌표를 사용한다. 모델 간 회전·축·군집 간 거리는 정렬되어 있지 않다.", "",
             "UMAP은 전체 cohort의 embedding에 cosine, 이웃30, min_dist0.3, n_jobs1로 fit한다. 진단·cell type을 UMAP 학습에 넣지 않고 색상으로만 표시했다. 좌표는 모든 세포 ID와 함께 저장했다.", "",
             "원 encoder·probe·통계·기존 그림을 재학습하거나 바꾸지 않았다. UMAP에서 질환이 분리되어 보인다는 사실이 질환 AUROC·독립 shift 검증을 대신하지 않는다.", ""]
    if pipeline == "P2":
        lines += ["P2는 **전체 cohort 발현에 조건부인 transductive diagnosis-label holdout**이다. 고정한 한 fold의 진단 감독학습 표현이며 전체 세포 그림에는 훈련·heldout 세포가 함께 들어 있다. Heldout 보조 그림도 전체 cohort에서 만든 UMAP 좌표 중 해당 세포만 표시하므로 새 donor의 발현까지 제외한 일반화 검증은 아니다.", ""]
    for dataset in ["velmeshev", "perez"]:
        path = summary / "tables/umap" / dataset / "manifest.json"
        if not path.exists() or read_json(path).get("status") != "complete":
            lines += [f"## {DATA_LABELS[dataset]}", "", "UMAP 생성 대기 중.", ""]
            continue
        manifest = read_json(path)
        split = "P1 all_splits encoder" if pipeline == "P1" else SPLITS[dataset]
        lines += [f"## {DATA_LABELS[dataset]}", "", f"{manifest['cells']:,}세포 · `{split}` · 같은 cell ID 순서 확인. 원래 전체 singlet의 모든 영역·DIV·cell type을 표시한 그림은 아니다.", "",
                  f"![{dataset} seven models](figures/umap/{dataset}_seven_model_umap.png)", "",
                  f"[PDF](figures/umap/{dataset}_seven_model_umap.pdf) · [좌표 TSV.gz](tables/umap/{dataset}/coordinates.tsv.gz) · [입력 SHA·UMAP 설정·cell matching 기록](tables/umap/{dataset}/manifest.json)", ""]
        if pipeline == "P2":
            lines += [f"![{dataset} heldout cells on fixed coordinates](figures/umap/{dataset}_seven_model_umap_heldout.png)", "",
                      f"Heldout {manifest['heldout_cells']:,}세포만 같은 좌표·축 범위에 표시했다. UMAP을 다시 fit하지 않았다. [Heldout PDF](figures/umap/{dataset}_seven_model_umap_heldout.pdf)", ""]
    lines += ["## 읽을 때의 주의점", "", "- 네 GNN과 GCN·MLP·PCA50은 입력·prior·차원·학습 목표가 다르다. CGCompass는128 gene과64차원, 다른 neural 조건은512 gene과32차원, PCA 참조는50차원이다.",
              "- PCA는 동일한 x512·세포 순서와 저장 transform의 수치 재현으로 확인했다. 원 embedding 파일 자체에 독립 cell ID 배열이 저장되어 있다고 주장하지 않는다.",
              "- 세포 유형을 잘 나눈 그림과 질환 상태를 보존한 그림은 같은 의미가 아니다. 정량 AUROC·kNN 순도·C3/C4 결과와 함께 읽는다.",
              "- 한 seed·한 P2 fold를 사전에 고정한 그림이다. 다른 fold·seed의 좌표를 섞거나 보기 좋은 실행을 골라 합치지 않았다.", ""]
    (summary / "umap.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="run_20261111")
    parser.add_argument("--pipeline", nargs="+", choices=["P1", "P2"], default=["P1", "P2"])
    parser.add_argument("--dataset", nargs="+", choices=["velmeshev", "perez"], default=["velmeshev", "perez"])
    parser.add_argument("--check-only", action="store_true", help="Check resources/input provenance without fitting UMAP or writing outputs.")
    parser.add_argument("--force", action="store_true", help="Replace derived UMAP caches for the same output location; original embeddings remain read-only.")
    args = parser.parse_args()
    env = environment()
    print(json.dumps({"stage": "environment_check", **env}), flush=True)
    if env["available_ram_gib"] < 2 or env["disk_free_gib"] < .3:
        raise RuntimeError("UMAP preparation requires at least 2 GiB available RAM and 0.3 GiB free output disk.")
    memory_cache = {}
    started = time.monotonic()
    for pipeline in args.pipeline:
        summary = (ROOT / "GNN_pilot" / pipeline / "results/benchmarks" / VERSIONS[pipeline]
                   / args.run_id / "summary")
        if not summary.is_dir():
            raise FileNotFoundError(summary)
        for dataset in args.dataset:
            data = prepared_dataset(dataset)
            arrays, sources = {}, {}
            for model in MODELS:
                arrays[model], sources[model] = source_embedding(pipeline, dataset, model, args.run_id, data)
            print(f"{pipeline}/{dataset}: all seven sources match {len(data['obs']):,} ordered cells", flush=True)
            if args.check_only:
                continue
            tables = summary / "tables/umap" / dataset
            figures = summary / "figures/umap"
            tables.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
            progress_path = tables / "progress.json"
            progress = {"status": "running", "pipeline": pipeline, "dataset": dataset,
                        "models_completed": [], "started_at_unix": time.time()}
            write_json(progress_path, progress)
            try:
                fitted = {}
                for model in MODELS:
                    progress["current_model"] = model; write_json(progress_path, progress)
                    fitted[model], fit_info = coordinates(arrays[model], sources[model], data, tables, memory_cache, args.force)
                    sources[model].update(fit_info)
                    progress["models_completed"].append(model); write_json(progress_path, progress)
                    print(f"  {pipeline}/{dataset}/{model}: coordinates ready in {fit_info['elapsed_seconds']:.1f}s", flush=True)
                obs = data["obs"]
                heldout = obs.donor_id.isin(set(map(str, data["split"]["test"]))).to_numpy()
                partitions = np.where(heldout, "heldout", "training") if pipeline == "P2" else np.full(len(obs), "label_free_encoder")
                frames = []
                for model in MODELS:
                    frame = obs[["cell_id", "donor_id", "cell_type", "condition"]].copy()
                    frame.insert(0, "row_index", np.arange(len(obs)))
                    frame.insert(1, "model", model)
                    frame["diagnosis_label_partition"] = partitions
                    frame["UMAP1"] = fitted[model][:, 0]; frame["UMAP2"] = fitted[model][:, 1]
                    frames.append(frame)
                coordinate_table = tables / "coordinates.tsv.gz"
                temporary = coordinate_table.with_name(coordinate_table.name + f".{os.getpid()}.tmp")
                pd.concat(frames, ignore_index=True).to_csv(temporary, sep="\t", index=False, float_format="%.8g", compression="gzip")
                temporary.replace(coordinate_table)
                full_paths = [figures / f"{dataset}_seven_model_umap.{ext}" for ext in ["png", "pdf"]]
                panel(full_paths, fitted, sources, obs, pipeline, dataset)
                outputs = full_paths.copy()
                if pipeline == "P2":
                    heldout_paths = [figures / f"{dataset}_seven_model_umap_heldout.{ext}" for ext in ["png", "pdf"]]
                    panel(heldout_paths, fitted, sources, obs, pipeline, dataset, heldout)
                    outputs += heldout_paths
                unchanged = True
                for source in sources.values():
                    source["embedding_sha256_after"] = sha256(source["embedding_path"])
                    source["original_embedding_unchanged"] = source["embedding_sha256_after"] == source["embedding_sha256_before"]
                    unchanged &= source["original_embedding_unchanged"]
                if not unchanged:
                    raise ValueError("An original embedding changed while making a derived figure.")
                manifest = {"status": "complete", "pipeline": pipeline, "dataset": dataset,
                            "run_id": args.run_id, "training_seed": TRAIN_SEED,
                            "selected_encoder_split": "all_splits" if pipeline == "P1" else SPLITS[dataset],
                            "cells": len(obs), "groups": int(obs.donor_id.nunique()),
                            "heldout_cells": int(heldout.sum()) if pipeline == "P2" else None,
                            "train_donors": list(map(str, data["split"]["train"])) if pipeline == "P2" else None,
                            "heldout_donors": list(map(str, data["split"]["test"])) if pipeline == "P2" else None,
                            "umap_parameters": UMAP_PARAMETERS, "model_order": MODELS,
                            "same_cell_ids_and_order_for_all_models": True,
                            "ordered_cell_id_sha256": data["cell_id_sha256"],
                            "ordered_cell_id_hash_definition": "sha256(UTF8(newline-joined prepared cell_id plus final newline))",
                            "prepared_artifact_sha256": data["source_hashes"], "sources": sources,
                            "labels_used_for_umap_fitting": False,
                            "umap_fit_scope": "all primary cohort cells separately per model",
                            "heldout_view_refitted_umap": False,
                            "cross_model_coordinate_alignment": False,
                            "original_embeddings_unchanged": unchanged,
                            "encoder_probe_or_metric_rerun": False,
                            "environment": env, "elapsed_process_seconds": time.monotonic() - started,
                            "coordinate_table": str(coordinate_table), "coordinate_table_sha256": sha256(coordinate_table),
                            "outputs": {str(path): sha256(path) for path in outputs}}
                write_json(tables / "manifest.json", manifest)
                progress.update(status="complete", current_model=None, finished_at_unix=time.time())
                write_json(progress_path, progress)
                write_markdown(summary, pipeline, args.run_id)
                print(f"COMPLETE {pipeline}/{dataset}: {full_paths[0]}", flush=True)
            except Exception as error:
                progress.update(status="failed", error=f"{type(error).__name__}: {error}")
                write_json(progress_path, progress)
                raise
    print(json.dumps({"status": "inputs_checked" if args.check_only else "complete",
                      "pipelines": args.pipeline, "datasets": args.dataset,
                      "elapsed_seconds": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()
