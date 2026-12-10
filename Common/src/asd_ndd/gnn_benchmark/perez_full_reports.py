"""Evidence-based full-Perez P2 reports, figures, UMAP and diagnostic summaries.

The old 150-DIV experiment remains immutable.  The stable P2 report entrypoints
are refreshed only after all 162 new neural evaluations and the PCA reference
are complete and the new report artifacts have passed their source/link audit.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np
import pandas as pd

from .data import PROJECT, sha256_file, write_json
from .evaluation import _finite_json
from .perez_full_evaluation import PROTOCOL, load_full, supported_types

MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50")
SEEDS = (20261111, 20261112, 20261113)
LABELS = {"scnet": "scNET", "scgnn": "scGNN 2.0", "scgae": "scGAE", "cgc": "CGCompass",
          "gcn": "GCN baseline", "mlp": "MLP baseline", "pca50": "PCA50 reference"}
RUN_ID = "run_20261112_perez_all_div"
OLD_SUMMARY = PROJECT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261111/summary"


def run_root(run_id=RUN_ID):
    return PROJECT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1" / run_id


def _table(path):
    try:
        return pd.read_csv(path, sep="\t")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _write_text(path, text):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text.rstrip() + "\n")
    temporary.replace(path)


def _save(frame, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, sep="\t", index=False); temp.replace(path)


def _markdown(frame, columns=None, formats=None):
    if columns is not None:
        frame = frame.loc[:, columns].copy()
    formats = formats or {}
    def value(column, v):
        if pd.isna(v): return "NA"
        if column in formats: return formats[column](v)
        if isinstance(v, (float, np.floating)): return f"{v:.4f}"
        return str(v)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines += ["| " + " | ".join(value(c, row[c]) for c in frame.columns) + " |"
              for _, row in frame.iterrows()]
    return "\n".join(lines)


def collect(run_id=RUN_ID):
    root = run_root(run_id)
    records = []
    for model in MODELS:
        seeds = SEEDS if model != "pca50" else (SEEDS[0],)
        split_names = [f"pair_{i}" for i in range(9)] if model != "pca50" else ["all_splits"]
        for split in split_names:
            for seed in seeds:
                folder = root / "perez" / model / split / f"seed_{seed}"
                marker = folder / "completion.json"
                if not marker.exists():
                    raise RuntimeError(f"Full-Perez report waits for completed evaluation: {folder}")
                completion = json.loads(marker.read_text())
                if (completion.get("status") != "complete" or completion.get("evaluation_protocol") != PROTOCOL
                        or not completion.get("extras_complete")):
                    raise RuntimeError(f"Unqualified full-Perez result: {folder}")
                embedding = folder / "embedding.npy"
                if completion.get("embedding_sha256") != sha256_file(embedding):
                    raise ValueError(f"Evaluated embedding changed: {folder}")
                records.append({"model": model, "seed": seed, "split_id": split,
                                "path": folder, "completion": completion,
                                "completion_sha256": sha256_file(marker),
                                "embedding_sha256": sha256_file(embedding)})
    if len(records) != 163:
        raise ValueError("Expected 162 neural runs and one fixed PCA reference.")
    return records


def aggregate(records, summary):
    summary = Path(summary)
    table_dir = summary / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    comparison, context_rows, c3_rows, c4_rows, coverage_rows, distance_rows, extra1_rows, extra2_rows = [], [], [], [], [], [], [], []
    for record in records:
        m, seed, folder = record["model"], record["seed"], record["path"]
        eval_dir = folder / "evaluation"
        meta = {"model": m, "seed": seed, "source_split": record["split_id"]}
        ev = record["completion"]["evaluation"]
        comparison.append({**meta, "auroc": ev["macro_auroc"], "balanced_accuracy": ev["macro_balanced_accuracy"],
                           "knn_k30": ev["knn_purity_k30"]})
        for name in ["within_split_metrics", "per_div_metrics"]:
            frame = _table(eval_dir / "tables" / (name + ".tsv"))
            frame["model"] = m; frame["seed"] = seed
            context_rows.append(frame)
        frame = _table(eval_dir / "tables/c3_donor_effects.tsv")
        frame["model"] = m; frame["seed"] = seed; frame["source_split"] = record["split_id"]
        c3_rows.append(frame)
        c4 = _table(eval_dir / "tables/c4_donor_effects.tsv") if (eval_dir / "tables/c4_donor_effects.tsv").exists() else pd.DataFrame()
        if not c4.empty:
            c4["model"] = m; c4["seed"] = seed; c4["source_split"] = record["split_id"]
            c4_rows.append(c4)
        coverage = _table(eval_dir / "tables/c4_target_effects.tsv")
        coverage["model"] = m; coverage["seed"] = seed; coverage["source_split"] = record["split_id"]
        coverage_rows.append(coverage)
        distance = _table(eval_dir / "tables/distribution_distances.tsv")
        distance["model"] = m; distance["seed"] = seed; distance["source_split"] = record["split_id"]
        distance_rows.append(distance)
        extra1 = folder / "extra_exp/01_cell_type_preservation/tables"
        k = _table(extra1 / "knn_fold_metrics.tsv"); c = _table(extra1 / "classifier_fold_metrics.tsv")
        k = k.loc[k.k.eq(30)].copy()
        combined = k.merge(c, on=["condition", "mode", "split"], how="outer", validate="one_to_one")
        combined["model"] = m; combined["seed"] = seed
        extra1_rows.append(combined)
        e2 = _table(folder / "extra_exp/02_covariate_increment/tables/within_split_metrics.tsv")
        e2["model"] = m; e2["seed"] = seed; extra2_rows.append(e2)
    raw_comparison = pd.DataFrame(comparison)
    per_seed = raw_comparison.groupby(["model", "seed"], sort=True)[["auroc", "balanced_accuracy", "knn_k30"]].mean().reset_index()
    main = per_seed.groupby("model", sort=True).agg(
        auroc_mean=("auroc", "mean"), auroc_seed_sd=("auroc", "std"),
        balanced_accuracy=("balanced_accuracy", "mean"), knn_k30=("knn_k30", "mean"), seeds=("seed", "size")).reindex(MODELS).reset_index()
    contexts = pd.concat(context_rows, ignore_index=True)
    context_seed = contexts.groupby(["model", "seed", "context", "predictor", "cell_type"], sort=True)[["auroc", "balanced_accuracy"]].mean().reset_index()
    context_seed = context_seed.groupby(["model", "seed", "context", "predictor"], sort=True)[["auroc", "balanced_accuracy"]].mean().reset_index()
    context_summary = context_seed.groupby(["model", "context", "predictor"], sort=True).agg(
        auroc_mean=("auroc", "mean"), auroc_seed_sd=("auroc", "std"), balanced_accuracy=("balanced_accuracy", "mean")).reset_index()
    c3 = pd.concat(c3_rows, ignore_index=True)
    c3 = c3.loc[c3.normalization.eq("library_fixed")].copy()
    # Collapse repeated heldout pair appearances first.  Each line and ordered
    # type pair gets equal weight, then the six lines, then the learning seeds.
    c3_donor = c3.groupby(["model", "seed", "donor_id", "source_type", "target_type"], observed=True).marker_minus_control_gain.mean().reset_index()
    c3_donor = c3_donor.groupby(["model", "seed", "donor_id"]).marker_minus_control_gain.mean().reset_index()
    c3_seed = c3_donor.groupby(["model", "seed"]).marker_minus_control_gain.mean().reset_index()
    c3_summary = c3_seed.groupby("model").agg(c3_mean=("marker_minus_control_gain", "mean"), c3_seed_sd=("marker_minus_control_gain", "std")).reindex(MODELS).reset_index()
    positive = c3_donor.groupby(["model", "donor_id"]).marker_minus_control_gain.mean().gt(0).groupby("model").sum()
    c3_summary["positive_lines"] = c3_summary.model.map(positive).astype(int)
    c4 = pd.concat(c4_rows, ignore_index=True) if c4_rows else pd.DataFrame()
    if not c4.empty:
        c4 = c4.loc[c4.normalization.eq("library_fixed")]
        columns = ["matched_control_percentile", "axis_projection", "projection_minus_control", "embedding_delta_norm"]
        c4_donor = c4.groupby(["model", "seed", "donor_id", "cell_type", "gene", "factor"])[columns].mean().reset_index()
        c4_seed = c4_donor.groupby(["model", "seed", "gene", "factor"])[columns].mean().reset_index()
        c4_summary = c4_seed.groupby(["model", "gene", "factor"])[columns].mean().reset_index()
    else:
        c4_donor = pd.DataFrame(); c4_seed = pd.DataFrame(); c4_summary = pd.DataFrame()
    coverage = pd.concat(coverage_rows, ignore_index=True)
    coverage = coverage.loc[coverage.normalization.eq("library_fixed")].copy()
    coverage_summary = coverage.groupby(["model", "gene", "factor", "status"]).size().rename("query_conditions").reset_index()
    distances = pd.concat(distance_rows, ignore_index=True)
    e1 = pd.concat(extra1_rows, ignore_index=True)
    e1_seed = e1.groupby(["model", "seed", "condition", "mode"])[["purity", "purity_minus_chance", "weighted_balanced_accuracy", "macro_f1"]].mean().reset_index()
    e1_summary = e1_seed.groupby(["model", "condition", "mode"])[["purity", "purity_minus_chance", "weighted_balanced_accuracy", "macro_f1"]].mean().reset_index()
    e2 = pd.concat(extra2_rows, ignore_index=True)
    e2_seed = e2.groupby(["model", "seed", "predictor", "cell_type"])[["auroc", "balanced_accuracy"]].mean().reset_index()
    e2_seed = e2_seed.groupby(["model", "seed", "predictor"])[["auroc", "balanced_accuracy"]].mean().reset_index()
    e2_summary = e2_seed.groupby(["model", "predictor"])[["auroc", "balanced_accuracy"]].mean().reset_index()
    e2_summary = e2_summary.pivot(index="model", columns="predictor", values="auroc").reindex(MODELS).reset_index()
    e2_summary["delta_auroc_combined_minus_covariates"] = e2_summary.covariates_plus_embedding - e2_summary.covariates_only
    for name, frame in [("model_comparison", main), ("model_seed_metrics", per_seed),
                         ("context_comparison", context_summary), ("within_split_all_context_metrics", contexts),
                         ("c3_summary", c3_summary), ("c3_line_effects", c3_donor),
                         ("c4_summary", c4_summary), ("c4_line_effects", c4_donor),
                         ("c4_query_status", coverage_summary), ("c4_queries", coverage),
                         ("distribution_distances", distances), ("extra1_summary", e1_summary),
                         ("extra1_seed_metrics", e1_seed), ("extra2_summary", e2_summary),
                         ("extra2_seed_metrics", e2_seed)]:
        _save(frame, table_dir / (name + ".tsv"))
    # Check the independently refitted embedding-only diagnostic against the
    # main probe.  These must be the same probabilities/objective, not a new
    # definition of diagnosis AUROC.
    check = main.set_index("model").auroc_mean - e2_summary.set_index("model").embedding_only
    if float(check.abs().max()) > 1e-12:
        raise ValueError("Covariate diagnostic embedding-only AUROC did not reproduce the main score.")
    return {"main": main, "contexts": context_summary, "c3": c3_summary, "c4": c4_summary,
            "coverage": coverage_summary, "distances": distances, "extra1": e1_summary, "extra2": e2_summary}


def figures(tables, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(summary) / "figures"; out.mkdir(parents=True, exist_ok=True)
    colors = ["#3676b6"]*4 + ["#8e9398"]*2 + ["#d78c2c"]
    labels = [LABELS[m].replace(" baseline", "").replace(" reference", "") for m in MODELS]
    def finish(fig, name):
        fig.tight_layout()
        for suffix in ["png", "pdf"]:
            fig.savefig(out / (name + "." + suffix), dpi=170, bbox_inches="tight")
        plt.close(fig)
    main = tables["main"].set_index("model").reindex(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    axes[0].bar(np.arange(7), main.auroc_mean, color=colors)
    for i, model in enumerate(MODELS):
        if model != "pca50": axes[0].errorbar(i, main.loc[model, "auroc_mean"], yerr=main.loc[model, "auroc_seed_sd"], color="black", capsize=3)
    axes[0].axhline(.5, color="gray", ls="--"); axes[0].set_ylabel("Heldout-line diagnosis AUROC")
    axes[1].bar(np.arange(7), main.knn_k30, color=colors); axes[1].set_ylabel("Cross-line cell-type kNN purity (k=30)")
    for ax in axes:
        ax.set_xticks(range(7), labels, rotation=30, ha="right"); ax.set_ylim(0, 1.04)
    fig.suptitle("Perez all DIV: 97,412 singlets; diagnosis macro over 10 complete types")
    finish(fig, "perez_model_overview")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for index, context in enumerate(["50", "100", "150"]):
        part = tables["contexts"].loc[tables["contexts"].context.astype(str).eq(context) & tables["contexts"].predictor.eq("embedding")].set_index("model").reindex(MODELS)
        ax.bar(np.arange(7)+(index-1)*.25, part.auroc_mean, .24, label=context+" DIV")
    ax.set_xticks(range(7), labels, rotation=25, ha="right"); ax.axhline(.5, color="gray", ls="--")
    ax.set_ylim(0, 1.04); ax.set_ylabel("Heldout-line AUROC (DIV-specific supported types)"); ax.legend()
    finish(fig, "perez_per_div_auroc")
    part = tables["c3"].set_index("model").reindex(MODELS)
    fig, ax = plt.subplots(figsize=(10, 4.5)); ax.bar(range(7), part.c3_mean, color=colors)
    for i, model in enumerate(MODELS):
        if model != "pca50": ax.errorbar(i, part.loc[model, "c3_mean"], yerr=part.loc[model, "c3_seed_sd"], color="black", capsize=3)
    ax.axhline(0, color="gray"); ax.set_xticks(range(7), labels, rotation=25, ha="right")
    ax.set_ylabel("Marker minus exact-RNA-matched control gain"); finish(fig, "perez_c3")
    if not tables["c4"].empty:
        genes = ["UBE3A", "GABRB3", "GABRA5", "GABRG3"]
        fig, axes = plt.subplots(1, 4, figsize=(18, 4.4), sharey=True)
        for gene, ax in zip(genes, axes):
            for factor in [1.5, 2.0]:
                local = tables["c4"].loc[tables["c4"].gene.eq(gene) & tables["c4"].factor.eq(factor)].set_index("model").reindex(MODELS)
                ax.plot(range(7), local.matched_control_percentile, marker="o", label=f"x{factor}")
            ax.axhline(.5, color="gray", ls="--"); ax.set_ylim(-.03, 1.03); ax.set_title(gene)
            ax.set_xticks(range(7), labels, rotation=60, ha="right"); ax.legend()
        axes[0].set_ylabel("Mass-matched-control percentile"); finish(fig, "perez_c4")
    e1 = tables["extra1"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for i, condition in enumerate(["control", "Dup15q"]):
        local = e1.loc[e1.condition.eq(condition) & e1["mode"].eq("within_condition")].set_index("model").reindex(MODELS)
        axes[0].plot(range(7), local.purity, marker="o", label=condition)
        axes[1].plot(range(7), local.weighted_balanced_accuracy, marker="o", label=condition)
    for ax in axes:
        ax.set_xticks(range(7), labels, rotation=30, ha="right"); ax.set_ylim(0, 1.03); ax.legend()
    axes[0].set_ylabel("Within-condition heldout-line kNN purity")
    axes[1].set_ylabel("Within-condition cell-type LR balanced accuracy")
    finish(fig, "extra1_cell_type_preservation")
    e2 = tables["extra2"].set_index("model").reindex(MODELS)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, field in enumerate(["covariates_only", "embedding_only", "covariates_plus_embedding"]):
        ax.bar(np.arange(7)+(i-1)*.25, e2[field], .24, label=field.replace("_", " "))
    ax.axhline(.5, color="gray", ls="--"); ax.set_xticks(range(7), labels, rotation=30, ha="right")
    ax.set_ylim(0, 1.03); ax.set_ylabel("Heldout-line diagnosis AUROC"); ax.legend(fontsize=8)
    finish(fig, "extra2_covariate_increment")


def umap_panels(records, prepared, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import umap
    data = load_full(prepared); obs = data["obs"]
    out = Path(summary); coord_dir = out / "tables/umap/perez"; coord_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures/umap"; fig_dir.mkdir(parents=True, exist_ok=True)
    parameters = {"metric": "cosine", "n_neighbors": 30, "min_dist": .3, "random_state": 20261112,
                  "n_components": 2, "n_jobs": 1, "low_memory": True}
    umap_version = importlib.metadata.version("umap-learn")
    coordinates, sources = {}, []
    for model in MODELS:
        record = next(r for r in records if r["model"] == model and r["seed"] == SEEDS[0]
                      and r["split_id"] == ("all_splits" if model == "pca50" else "pair_0"))
        path = coord_dir / (model + "_coordinates.npz")
        identity = hashlib.sha256(json.dumps({"embedding": record["embedding_sha256"], "parameters": parameters,
                                             "umap_version": umap_version}, sort_keys=True).encode()).hexdigest()
        if path.exists():
            with np.load(path) as archive:
                if str(archive["identity"]) != identity: raise ValueError("UMAP cache input changed.")
                xy = archive["coordinates"]
        else:
            write_json(out / "report_progress.json", {"status": "running", "phase": "umap", "model": model,
                                                       "completed_models": list(coordinates), "updated_at_unix": time.time()})
            z = np.load(record["path"] / "embedding.npy", mmap_mode="r")
            xy = umap.UMAP(**parameters, verbose=True).fit_transform(np.asarray(z, np.float32)).astype(np.float32)
            temporary = path.with_name(path.name + ".tmp.npz")
            np.savez_compressed(temporary, coordinates=xy, identity=np.array(identity)); temporary.replace(path)
        if xy.shape != (97412, 2) or not np.isfinite(xy).all(): raise ValueError("Invalid full-Perez UMAP coordinates.")
        coordinates[model] = xy
        sources.append({"model": model, "embedding": str(record["path"] / "embedding.npy"),
                        "embedding_sha256": record["embedding_sha256"], "coordinate_sha256": sha256_file(path)})
    test = set(next(s for s in data["splits"] if s["id"] == "pair_0")["test"])
    heldout = obs.donor_id.isin(test).to_numpy()
    type_labels = sorted(set(obs.cell_type.astype(str))); type_cmap = plt.get_cmap("tab20")
    palettes = {"cell_type": {t: type_cmap(i) for i, t in enumerate(type_labels)},
                "condition": {"control": "#3274a1", "Dup15q": "#d85a45"},
                "context": {"50": "#6c83b5", "100": "#db9a36", "150": "#4b9d78"}}
    for kind, mask in [("all", np.ones(len(obs), bool)), ("heldout", heldout)]:
        fig, axes = plt.subplots(3, 7, figsize=(23, 10.4), squeeze=False)
        for col, model in enumerate(MODELS):
            xy = coordinates[model]
            for row, key in enumerate(["cell_type", "condition", "context"]):
                ax = axes[row, col]
                labels = ["50", "100", "150"] if key == "context" else list(palettes[key])
                for label in labels:
                    select = mask & obs[key].astype(str).eq(label).to_numpy()
                    ax.scatter(xy[select, 0], xy[select, 1], s=.35, alpha=.55, color=palettes[key][label], rasterized=True)
                # The same limits and fitted coordinates are used for all-cell
                # and heldout displays, never a second fit or pooled fold space.
                pad = np.maximum(np.ptp(xy, axis=0)*.03, 1e-3)
                ax.set_xlim(xy[:, 0].min()-pad[0], xy[:, 0].max()+pad[0]); ax.set_ylim(xy[:, 1].min()-pad[1], xy[:, 1].max()+pad[1])
                ax.set_xticks([]); ax.set_yticks([])
                if row == 0: ax.set_title(LABELS[model], fontsize=10)
                if col == 0: ax.set_ylabel({"cell_type": "Cell type", "condition": "Diagnosis", "context": "DIV"}[key])
        for row, key in enumerate(["cell_type", "condition", "context"]):
            handles = [Line2D([0], [0], marker="o", lw=0, color=color, label=label, markersize=4)
                       for label, color in palettes[key].items()]
            axes[row, -1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, .5), frameon=False, fontsize=7)
        fig.suptitle(f"Perez all DIV / P2: {'all 97,412 singlets' if kind=='all' else str(int(mask.sum()))+' heldout-line cells (same coordinates)'}\nTraining seed 20261111 / pair_0; independently fitted cosine UMAP per model", fontsize=12)
        fig.tight_layout(rect=(0, 0, .94, .94))
        name = "perez_seven_model_umap" + ("_heldout" if kind == "heldout" else "")
        for suffix in ["png", "pdf"]: fig.savefig(fig_dir / (name + "." + suffix), dpi=170, bbox_inches="tight")
        plt.close(fig)
    frame = obs[["cell_id", "donor_id", "cell_type", "condition", "context"]].copy()
    frame["heldout_pair_0"] = heldout
    for model, xy in coordinates.items(): frame[model+"_UMAP1"] = xy[:, 0]; frame[model+"_UMAP2"] = xy[:, 1]
    frame.to_csv(coord_dir / "coordinates.tsv.gz", sep="\t", index=False)
    manifest = {"status": "complete", "cells": len(obs), "types": type_labels, "contexts": ["50", "100", "150"],
                "parameters": parameters, "umap_version": umap_version, "source_models": sources,
                "representative_training_seed": SEEDS[0], "split": "pair_0", "heldout_lines": sorted(test),
                "heldout_cells": int(heldout.sum()), "heldout_uses_same_all_cell_coordinates": True,
                "separate_coordinates_per_model": True, "descriptive_transductive": True}
    write_json(coord_dir / "manifest.json", manifest)
    return manifest


def _estimate(row, field="auroc"):
    mean, sd = row[field+"_mean"], row[field+"_seed_sd"]
    return f"{mean:.4f}" + (" · SD=NA" if pd.isna(sd) else f" ± {sd:.4f}")


def create_documents(tables, data, summary, umap_manifest, run_id):
    out = Path(summary)
    main = tables["main"].copy()
    ranked = main.loc[main.model.isin(MODELS[:4])].sort_values("auroc_mean", ascending=False)
    best = ranked.iloc[0]
    baseline = main.loc[main.model.isin(MODELS[4:])].sort_values("auroc_mean", ascending=False).iloc[0]
    display = pd.DataFrame({"모델": main.model.map(LABELS), "질환 AUROC 평균 ± seed SD": [_estimate(r) for _, r in main.iterrows()],
                            "질환 BA": main.balanced_accuracy, "Cell-type kNN 순도 · k30": main.knn_k30})
    div_rows = []
    for model in MODELS:
        row = {"모델": LABELS[model]}
        for context in ["50", "100", "150"]:
            p = tables["contexts"].loc[tables["contexts"].model.eq(model) & tables["contexts"].context.astype(str).eq(context) & tables["contexts"].predictor.eq("embedding")].iloc[0]
            row[context+" DIV"] = _estimate(p)
        div_rows.append(row)
    c3 = tables["c3"].copy()
    c3_display = pd.DataFrame({"모델": c3.model.map(LABELS), "Marker−대조 효과": c3.c3_mean,
                              "Seed SD": c3.c3_seed_sd, "평균 효과 양성 line": c3.positive_lines.astype(str)+"/6"})
    c4 = tables["c4"]
    c4_display = c4.pivot(index=["gene", "factor"], columns="model", values="matched_control_percentile").reindex(columns=MODELS).reset_index() if not c4.empty else pd.DataFrame()
    if not c4_display.empty: c4_display = c4_display.rename(columns={"gene": "유전자", "factor": "입력 배수", **LABELS})
    extra1 = tables["extra1"].loc[tables["extra1"]["mode"].eq("within_condition")].copy()
    extra1["model"] = extra1.model.map(LABELS)
    extra2 = tables["extra2"].copy(); extra2["model"] = extra2.model.map(LABELS)
    context_types = {c: supported_types(data, c) for c in ["all", "50", "100", "150"]}
    lines = ["# P2 · Perez 전체 DIV에서의 GNN 비교", "",
             f"서버: **d6** · 실행: **`{run_id}`** · 상태: **162/162개 neural 학습·평가·C3/C4·추가 분석 완료**, PCA50 별도 참조", "",
             f"결과 절대경로: **{out}**", "",
             "이번 재분석은 Perez singlet **97,412개 전체**, **50·100·150 DIV 전체**, **원래 11개 cell type 전체**의 표현을 생성했다. 기존 150 DIV·세 뉴런 유형 10,148세포 분석은 과거 결과로 보존했다. P1과 Velmeshev 모델은 다시 학습하지 않았다.", "",
             "## 먼저 볼 결과", "",
             f"- 전체 DIV를 합친 고정 10개 유형의 질환 분류에서 평균 AUROC가 가장 높은 GNN은 **{LABELS[best.model]}**였다(**{_estimate(best)}**).",
             f"- Baseline 중 가장 높은 평균은 **{LABELS[baseline.model]}**의 **{_estimate(baseline)}**였다.",
             "- 순위는 이 cohort·공통 진단 loss·고정 학습 예산에서의 탐색 결과다. 입력 유전자·prior·표현 차원까지 통제한 구조 단독 효과가 아니다.", "",
             "## 분석 범위와 파이프라인", "",
             "| 항목 | 실제 실행 |", "|---|---|",
             "| 입력 | Perez singlet 97,412세포 · 원본 counts·주석 보존 |",
             "| 배양 시점 | 50 DIV 21,037 · 100 DIV 45,275 · 150 DIV 31,100세포 |",
             "| 독립 비교 단위 | Control 3 + Dup15q 3 iPSC line; 서로 다른 6명인지는 미확인 |",
             "| 분할 | Control·Dup15q line을 하나씩 제외한 9개 LPO; 같은 line의 모든 DIV는 같은 쪽 |",
             "| GNN 4개 | scNET · scGNN 2.0 · scGAE · CGCompass |",
             "| Baseline | 같은 진단 loss의 GCN·MLP; 고정 PCA50 참조 |",
             "| 입력 특징 | 전체 DIV 발현에서 label-free로 정한 512 genes; CGCompass는 그중128+CLS |",
             "| 학습 | Fold마다 무작위 초기화; BCE+logit ranking; 3,000 update × 3 seed |",
             "| 표현 범위 | 모든11유형·모든DIV·97,412세포 |",
             "| 주 진단 지표 | 모든DIV를 합친 line×유형 평균; 전체6line이 유형당20세포 이상인 고정10유형 |", "",
             "| 모델 | 선정 이유 | P2에서 사용한 계산 경로 |", "|---|---|---|",
             "| scNET | 유전자 PPI와 세포 간 관계를 함께 사용하는 구조 | 발현 → cell/PPI 상호 메시지 전달 → cell encoder →32차원 표현 |",
             "| scGNN 2.0 | 별도 발현 압축 후 다중 head attention을 적용하는 구조 | 발현 → feature encoder → GAT →32차원 표현 |",
             "| scGAE | 발현에 직접 graph attention을 적용하는 구조 | 고정 gene z-score →2층 graph-attention encoder →32차원 표현 |",
             "| CGCompass | 유전자 관계의 국소 정보와 전역 문맥을 결합하는 구조 | Gene/value/text 특징 → gene GNN → Transformer →64차원 CLS 표현 |",
             "| GCN·MLP | 단순 그래프 모델 및 그래프 없는 학습과 비교 | 512유전자 →32차원 표현; 같은 공통 진단 loss |",
             "| PCA50 | 진단 학습 없이 만든 발현 요약 표현과 비교 | 512유전자 → 고정50차원 PCA; 같은 후단 진단 probe |", "",
             "기존 reconstruction·cluster·EM loss와 decoder는 제외했다. scGNN의 반복 graph 갱신도 제외했으므로 scGAE와의 차이는 원래 완성형 방법보다 작아졌다. 네 모델의 고정 prior와 유전자 수·표현 차원은 다르다.", "",
             "```mermaid", "flowchart LR", 'A["전체 Perez singlets<br/>50·100·150 DIV / 97,412 cells"] --> B["Line 단위 고정 분할<br/>9 leave-pair-out"]',
             'B --> C["4 GNN encoders<br/>scNET / scGNN / scGAE / CGCompass"]',
             'B --> D["Trainable baselines<br/>GCN / MLP"]',
             'C --> E["Line × type bag 평균<br/>+ 공통 BCE / ranking loss"]', 'D --> E',
             'E --> F["고정 encoder<br/>전체 세포 embedding"]', 'F --> G["별도 공통 Logistic Regression<br/>Heldout-line AUROC"]',
             'F --> H["kNN / C3 / C4<br/>UMAP / 추가 분석1·2"]', 'B --> I["고정 PCA50 참조"]', 'I --> G', 'I --> H', "```", "",
             "진단 label은 훈련 line의 정답으로만 사용한다. 최종 AUROC는 학습 head가 아니라, encoder를 고정한 후 각 유형의 훈련 line에만 StandardScaler와 balanced L2 Logistic Regression(C=1, liblinear)을 fit한 별도 probe의 점수다.", "",
             "이번에는 LLM 파일럿과 세포·DIV 범위를 맞췄다. 다만 기존 LLM의 leave-one-line-out와 P2의9개 leave-pair-out, 모델별 유전자 입력과 학습 목표가 같다는 뜻은 아니다. 서로 다른 평가 계약의 AUROC를 동일 조건의 직접 비교로 사용하지 않는다.", "",
             "전체 cohort의 발현은 feature·graph·scaling·문맥 구성에 포함된다. 따라서 **transductive / diagnosis-label holdout**이며, 평가 line의 발현까지 완전히 제외한 새 donor 검증이 아니다. Cell graph는 256-cell 고정 context 내부 PCA15 k25 연결이며 원본 전체 전역 그래프 재현이 아니다.", "",
             "AST는 일부 line에서 없거나20세포 미만이므로 진단 loss·주 AUROC·조건별 cell-type probe·C3/C4의 공통 유형 목록에서 제외했다. **AST 세포 자체는 제거하지 않았고 encoder 문맥·표현·전체 UMAP·기술적 이웃 진단에 유지했다.** [적격성 표](tables/diagnosis_eligibility.tsv)", "",
             "## 1. 전체 DIV의 질환 구분과 세포 유형 보존", "", _markdown(display), "",
             "![전체 DIV 모델 비교](figures/perez_model_overview.png)", "",
             "왼쪽은 질환 AUROC 평균과 학습 seed의 표본 SD다. 오른쪽 kNN은 같은 line을 이웃에서 제외하고 같은 DIV 안에서 cosine k30으로 계산한 순도이며, DIV×유형을 동일 가중해 집계했다. PCA50은 하나의 고정 표현이므로 seed SD를 제시하지 않는다. 높은 cell-type 순도와 높은 질환 구분 성능은 서로 다른 특성이다.", "",
             "주 AUROC는 각 유형의9fold 평균 → 고정10유형 동일 가중 → 3seed 평균이다. 9개 LPO는 같은6line을 반복 사용하므로 독립적인9환자쌍이 아니다. Perez 질환 AUROC에는 확인적 신뢰구간이나 재학습 없는 순열 p값을 붙이지 않았다.", "",
             "## 2. DIV별 질환 구분", "", _markdown(pd.DataFrame(div_rows)), "",
             "![DIV별 질환 분류](figures/perez_per_div_auroc.png)", "",
             "전체 DIV로 학습한 각 encoder를 고정한 뒤, 각 DIV의 훈련 line 평균만으로 별도 probe를 fit해 같은 DIV의 heldout line을 평가했다. DIV마다 encoder를 새로 학습한 실험은 아니다.", "",
             f"- **50 DIV · {len(context_types['50'])}개 유형:** " + ", ".join(context_types["50"]),
             f"- **100 DIV · {len(context_types['100'])}개 유형:** " + ", ".join(context_types["100"]),
             f"- **150 DIV · {len(context_types['150'])}개 유형:** " + ", ".join(context_types["150"]), "",
             "각 DIV에서 모든6line이 유형당20세포 이상인 목록을 결과를 보기 전에 고정했다. 분모가4·8·8유형으로 다르므로 DIV 간 점수 차이를 배양 시점 하나의 효과로 해석하지 않는다. 전체 DIV의 line 평균도 세포 수로 가중된 평균이어서 DIV 구성 차이가 반영될 수 있다. DIV별 결과와 추가 분석2의 DIV 비율 공변량을 함께 확인한다.", "",
             "## 3. C3 · Marker 양성 대조", "", _markdown(c3_display, formats={"Marker−대조 효과": lambda v: f"{v:.6f}", "Seed SD": lambda v: f"{v:.6f}"}), "",
             "![Marker 양성 대조](figures/perez_c3.png)", "",
             "고정10유형의 서로 다른 source→target 유형쌍을 평가했다. 훈련 line에서 정한 target marker10개에 원래 library의1% RNA를 더하고, 같은 총 RNA를 바꾼20대조 묶음과 목표 중심까지의 cosine 거리 개선을 비교했다. Marker·대조는 모든 모델이 지원하는 공통128 gene 범위에서 정했다.", "",
             "Query는 heldout line×source유형마다 전체 DIV에서 최대2개를 고정 추출했다. 따라서 C3는 세 DIV를 모두 후보로 포함한 pooled 평가이며, 모든 유형쌍에서 DIV별로2개씩 실험한 설계는 아니다. 반복 LPO·세포·유형쌍을 먼저 line 안에서 평균한 뒤6line과3seed를 집계했다. 오차막대는 학습 seed SD이며6명의 환자 신뢰구간이 아니다.", "",
             "## 4. C4 · 단일 유전자 입력 변화", "", _markdown(c4_display) if not c4_display.empty else "계산 가능한 표적 반응 없음.", "",
             "![단일 유전자 입력 변화](figures/perez_c4.png)", "",
             "Heldout 대조군 세포의 UBE3A·GABRB3·GABRA5·GABRG3 count를1.5배·2배로 높이고 훈련 line에서 만든 같은 유형의 Dup15q 축에 이동을 투영했다. 같은 실제 count 변경량을 적용한 대조20유전자와 비교했다. 표는 원 count 변경과 대조가 유효한 경우의 상대 순위다.", "",
             "**Rank0.5는 대조 중앙이며, rank>0.5가 질환 축의 양수 방향이나 생물학적 성공을 뜻하지 않는다.** Raw0→변경0은 유전자 효과를 시험하지 못한 사례다. CGCompass는 raw 변경 후에도 quantile bin이 같을 수 있다. [모든 상태·분모](tables/c4_query_status.tsv)와 [query별 원 count·이동량](tables/c4_queries.tsv)을 함께 본다. In silico 입력 민감도이며 실제 perturbation response를 검증한 결과가 아니다.", "",
             "Frozen graph·전처리 통계·유전자순서·가중치는 바꾸지 않았다. 두 정규화(library 고정/재계산)를 계산했고 본문은 library_fixed다. 강제 no-op 재입력은 실제 encoder를 호출하고 수치 오차를 측정한다. 변경 입력 forward의 SQLite cache는 중단 후 재개를 위한 것이며 강제 no-op에는 사용하지 않는다.", "",
             "## 5. UMAP · 일곱 모델의 같은 세포", "",
             "![전체 Perez UMAP](figures/umap/perez_seven_model_umap.png)", "",
             "각 열은 모델별로 독립 fit한 UMAP이다. 세 행은 같은 좌표를 cell type·진단·DIV로 색칠했다. 원11개 유형·97,412세포가 모두 포함된다. 학습 seed20261111·pair_0를 사전에 고정했으며, 서로 다른 fold/seed의 좌표를 이어 붙이지 않았다.", "",
             f"[Heldout {umap_manifest['heldout_cells']:,}세포 보조 패널](figures/umap/perez_seven_model_umap_heldout.png)은 같은 전체 좌표에서 평가 line의 점만 표시한 것이다. Cosine·k30·min_dist0.3·UMAP seed20261112를 썼다. 축 방향과 군집 간 거리를 모델 사이에서 직접 비교하거나 UMAP 분리를 독립 질환 검증으로 해석하지 않는다. [좌표·입력 SHA](tables/umap/perez/manifest.json)", "",
             "## 6. 추가 분석1 · 같은 진단 안의 세포 유형 보존", "",
             _markdown(extra1[["model", "condition", "purity", "weighted_balanced_accuracy", "macro_f1"]]), "",
             "![조건별 세포 유형 보존](figures/extra1_cell_type_preservation.png)", "",
             "Line×유형당 최대30개를 모델·학습 seed와 무관한 동일 panel로 고정했다. 훈련 line의 세포를 reference, heldout line의 세포를 query로 사용하고 전체 조건/같은 조건의 후보 풀에서 k10·30·50을 계산했다. 별도의 cell-type LR은 훈련 reference에만 fit했다. 본문은 같은 조건·k30이며, 전반 kNN과 reference/query·가중치가 다른 진단용 보조 지표다. 정답 진단을 알고 후보를 제한하므로 질환 예측 성능이 아니다. 모든 DIV를 합친10유형의 결과이며 DIV를 고정한 추가 실험은 아니다.", "",
             "## 7. 추가 분석2 · 공변량을 넘는 질환 예측", "", _markdown(extra2), "",
             "![공변량 추가 가치](figures/extra2_covariate_increment.png)", "",
             "Covariates-only, embedding-only, 두 정보를 합친 모델을 같은 fold×유형에서 비교했다. 공변량은 검출 유전자·UMI의 log값, sex, capture/sequencing batch 비율과 **DIV별 세포 비율**이다. 결측 대체·범주 vocabulary·scaling은 훈련 line에서만 fit했다. 평가 전용 범주는 새 feature로 추가하지 않고 unknown 비율을 기록했다. ΔAUROC는 combined−covariates-only다.", "",
             "Embedding-only는 주 AUROC를 수치적으로 재현한다. 큰 Δ가 모든 교란 제거를 보장하지 않으며,6line에서 공변량 모델이 약하거나 범주가 겹치지 않으면 해석이 제한된다. 확인적 CI·p/q는 제시하지 않는다. [Extra1 집계](tables/extra1_summary.tsv) · [Extra2 집계](tables/extra2_summary.tsv)", "",
             "## 해석과 남은 검증", "",
             f"관찰된 질환 AUROC의 GNN 선두는 **{LABELS[best.model]}**다. 모델 선택에는 kNN·C3·C4 특이성과 입력 변경 coverage를 함께 사용한다. 단순 baseline보다 유리한지, DIV별로 결과가 유지되는지, 공변량 추가 분석에서 일관되는지를 함께 판단한다.", "",
             "현재6line·반복 LPO·지도 진단 학습으로 얻은 개발 결과다. 같은 관측 자료의 질환 분리와 입력 반응만으로 질환 기전이나 유전자 교란의 인과 반응을 확정하지 않는다. 외부 cohort 또는 평가 발현까지 제외한 새 line 검증, 같은 입력·prior·readout에서 구조 모듈만 바꾸는 대조가 후속 과제다.", "",
             "[실행 환경·상세 조건](technical_details.md) · [UMAP 안내](umap.md) · [집계 원표](tables/model_comparison.tsv) · [검증](validation.json)"]
    _write_text(out / "report.md", "\n".join(lines))
    _write_text(out / "umap.md", "\n".join([
        "# P2 · Perez 전체 DIV UMAP", "", "97,412세포, 원래11개 cell type, 50·100·150 DIV 전체를 포함한다. 이전150 DIV·세 유형 그림은 분석 범위를 제한했던 과거 결과다.", "",
        "![전체 패널](figures/umap/perez_seven_model_umap.png)", "", "![평가 line 패널](figures/umap/perez_seven_model_umap_heldout.png)", "",
        "상세 색상·seed·분할·전처리 설명은 [주보고서](report.md#5-umap--일곱-모델의-같은-세포)에 있다. 각 모델의 독립 좌표이며 heldout 패널은 전체 좌표에서 점만 선택했다.", "",
        "[설정·입력 SHA](tables/umap/perez/manifest.json) · [세포별 좌표](tables/umap/perez/coordinates.tsv.gz)"]))
    _write_text(out / "technical_details.md", "\n".join([
        "# P2 · Perez 전체 DIV 실행 환경과 평가 계약", "", f"서버d6 · 실행`{run_id}` · 원본`Common/data/processed/perez2025_organoid_singlets.h5ad`", "",
        "학습과 neural checkpoint의 CPU 평가는 `.envs/gnn`을 사용한다. scGAE는 검증된 Spektral0.6 attention의 Torch 이식본이다. PCA 참조·보고서·UMAP은 `.envs/analysis`를 사용한다. 정확한 Python 실행 경로와 NumPy·SciPy·scikit-learn 버전은 각 evaluation.json의 evaluation_runtime 및 PCA manifest의 runtime을 따른다.", "",
        f"준비 데이터: `{data['root']}`", f"실행 결과: `{run_root(run_id)}`", "",
        "기존150 DIV·세 뉴런 유형에서 데이터 범위를 전체 DIV·원11개 annotation으로 확장했다. 진단 학습은6line 모두20세포 이상인 고정10유형을 사용한다. AST행은 삭제하지 않았다. 같은 line의 모든 DIV는 같은 fold에 둔다.", "",
        "512유전자 panel은 전체 DIV에서 label-free HVG variance와 사전8개 C4표적으로 다시 준비했다. 이전150 DIV panel의 유전자를 그대로 쓴 조건은 아니다. CGCompass의128node와 text·TF·염색체·공발현 prior, scNET의 PPI는 새 유전자 순서로 정렬했다. 모델별 prior·입력 수·표현 차원은 다르다.", "",
        "무작위 초기화한 encoder+선형 head를 AdamW(lr1e-4, wd1e-4, eps1e-8), 3,000 optimizer update, 3seed로 학습한다. 매 update에서 훈련 line×10유형마다 최대8cell을 추출한다. BCE는 조건 균형, ranking은 같은 유형의 모든 disease/control line logit pair, margin1·λ1이며 유형을 동일 가중한다. Native reconstruction·cluster·EM 목표는 제외했다.", "",
        "Encoder는 full-cohort-expression transductive 조건이다. Cell graph는 PCA15 첫 축으로 정렬한256-cell context 안의 Euclidean25 neighbors·union·self-loop이며 학습 중 고정한다. Tail filler는 loss와 최종 출력에서 제외한다. scGAE gene z-score는 전체 cohort의 label-free 통계(ddof1)를 고정하고 원본·교란 입력 모두에 적용한다.", "",
        "최종 frozen 표현은 모든 세포의 CPU canonical embedding이다. GPU/CPU 비교용 고정 소표본의 GPU 표현을 보존하고 C3·C4·강제 no-op도 CPU callback으로 계산한다. Checkpoint·RNG·optimizer의 원자적 저장과 별도 service 실행으로 SSH 종료와 작업을 분리했다. 서버 전원 종료 중 계산은 불가능하지만 저장 checkpoint와 forward cache에서 재개할 수 있다.", "",
        "주 AUROC는 모든 DIV의 line×type cell 평균 → 각 fold/type에서 훈련 line만 scaler+balanced L2 LR fit →9fold 평균 →10유형 평균 →3seed 평균이다. DIV 보조 probe는 같은 encoder에서 DIV별로 따로 fit하며50/100/150의 고정 지원 유형은4/8/8개다. Perez 질환 CI와 정식 지도 순열 p/q는 미계산이다.", "",
        "PCA50은 같은 전체 DIV·512유전자에서 randomized solver·seed20261111로 fit한다. 이 호스트의 SciPy/OpenBLAS LU가 bounded multi-thread 조건에서 SIGSEGV를 일으켜, 알고리즘·seed를 유지한 채 PCA fit/transform의 BLAS를1thread로 제한했다. 전체 크기 fit과 원본 입력 재투영을 검증하고 실제 runtime을 manifest에 기록했다.", "",
        "C3/C4의 기존 공통128지원·질량 일치 수식은 유지하고, 지원되는10유형 view의 query를 전체97,412행의 원래 index로 매핑한다. AST를 graph에서 제거하지 않는다. Query는 line×type마다 pooled DIV에서2cell, 대조20개, 정규화2종류다. SQLite cache는 입력 row·정규화·checkpoint·준비 manifest·실제 adapter source로 검증하며 강제 no-op은 cache를 우회한다.", "",
        "추가 분석1은 전체 DIV·10유형의 고정30cell/line/type panel과 train reference/test query를 사용한다. 추가 분석2는 기존 QC·sex·batch에 DIV별 세포 비율을 사전 추가했다. Encoder 재학습이나 원 진단 probe 변경이 없는 보조 분석이다.", "",
        "모델별 config·backend·gradient audit·학습 장치·source SHA는 각 run manifest/checkpoint와 source provenance를 우선한다. 같은 update 횟수는 같은 FLOPs·세포 노출·수렴을 뜻하지 않는다. 원논문 전체 방법의 수치 재현이나 구조만의 인과효과 실험이 아니다.", "",
        "[주보고서](report.md) · [원표](tables/model_comparison.tsv) · [완료·검증](validation.json)"]))


def _links_valid(path):
    missing = []
    for match in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", Path(path).read_text()):
        target = match.group(1).strip("<>").split("#", 1)[0]
        if not target or "://" in target or target.startswith("mailto:"): continue
        destination = Path(target) if target.startswith("/") else Path(path).parent / target
        if not destination.exists(): missing.append(str(destination))
    return missing


def archival_readers(backup, original_parent, destination, additional_map=None):
    """Keep exact byte backups and provide separately rebased readable copies."""
    backup, original_parent, destination = Path(backup), Path(original_parent), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    originals = {str(Path(os.path.abspath(original_parent / p.name))): destination / p.name
                 for p in backup.glob("*.md")}
    mapping = {**(additional_map or {}), **originals}
    for original, reader in originals.items():
        raw = backup / reader.name
        def rebase(match):
            target = match.group(1).strip("<>")
            if not target or target.startswith(("#", "mailto:")) or "://" in target:
                return match.group(0)
            path, separator, anchor = target.partition("#")
            source = Path(path) if path.startswith("/") else original_parent / path
            absolute = str(Path(os.path.abspath(source)))
            href = str(mapping.get(absolute, absolute)) + (separator + anchor if separator else "")
            return "](" + href + ")"
        body = re.sub(r"\]\(([^)]+)\)", rebase, raw.read_text())
        _write_text(reader, "\n".join([
            "> 과거 결과의 열람용 사본입니다. 그림·표 링크를 당시 문서 위치 기준으로 바꿨습니다. 수치와 본문은 보존 원문을 따릅니다.", "",
            body.rstrip()]))
    return originals


def publish_extra_reports(summary, run_id):
    """Expose the newly computed Perez diagnostics under results/extra_exp."""
    summary = Path(summary)
    root = PROJECT / "GNN_pilot/P2/results/extra_exp/perez_all_div_20261112"
    root.mkdir(parents=True, exist_ok=True)
    definitions = [
        ("01_cell_type_preservation", "extra1", "같은 조건 안의 세포 유형 보존", "extra1_cell_type_preservation",
         "고정10유형의 line×type당 최대30세포를 같은 panel로 추출했다. 훈련 line을 reference, 평가 line을 query로 두고 all/within-condition kNN과 cell-type Logistic Regression을 비교했다. 진단 정답은 후보 풀을 제한하는 데 사용하므로 질환 예측 성능이 아니다. 전체 DIV를 합친 진단용 보조 분석이다."),
        ("02_covariate_increment", "extra2", "공변량을 넘는 질환 예측", "extra2_covariate_increment",
         "각 fold×유형에서 covariates-only, embedding-only, 두 정보를 합친 모델을 비교했다. QC·sex·batch와 DIV별 세포 비율을 사용했다. 결측 대체·범주 vocabulary·scaling은 훈련 line에서만 fit했다. Encoder는 고정했고 embedding-only가 주 AUROC를 재현함을 확인했다. ΔAUROC=combined−covariates-only이며6line에서 확인적 CI·p/q를 붙이지 않았다.")]
    for folder, prefix, title, figure, explanation in definitions:
        destination = root / folder
        (destination / "tables").mkdir(parents=True, exist_ok=True)
        (destination / "figures").mkdir(exist_ok=True)
        for name in ["summary", "seed_metrics"]:
            shutil.copy2(summary / "tables" / (prefix+"_"+name+".tsv"), destination / "tables" / (name+".tsv"))
        for suffix in ["png", "pdf"]:
            shutil.copy2(summary / "figures" / (figure+"."+suffix), destination / "figures" / (figure+"."+suffix))
        _write_text(destination / "report.md", "\n".join([
            "# P2 · Perez 전체 DIV · "+title, "", "서버: d6 · 50·100·150 DIV · 원97,412 singlet의 고정 표현 · 진단 비교10유형", "",
            explanation, "", f"![결과](figures/{figure}.png)", "",
            _markdown(_table(destination / "tables/summary.tsv")), "",
            "평균은 고정 fold·유형·seed에 따라 집계했다. 같은6개 line의 반복 fold나3개 seed를 독립 환자로 세지 않는다. AST는 조건별 비교에 필요한 지원이 부족해 이 보조 지표에서 제외했으며 전체 embedding에는 유지했다.", "",
            f"[통합 보고서]({summary / 'report.md'}) · [집계표](tables/summary.tsv) · [Seed별 값](tables/seed_metrics.tsv)"]))
    _write_text(root / "README.md", "\n".join([
        "# P2 · Perez 전체 DIV 추가 분석", "", f"실행 `{run_id}` · 상태: **완료**", "",
        "P2 Perez의50·100·150 DIV 전체97,412세포 표현을 사용한 추가 분석1·2다. 기존150 DIV 범위의 보조 결과는 상위 extra_exp에 과거 결과로 보존했다. Velmeshev와 P1은 다시 실행하지 않았다.", "",
        "- [추가 분석1 · 같은 조건의 세포 유형 보존](01_cell_type_preservation/report.md)",
        "- [추가 분석2 · 공변량 추가 가치](02_covariate_increment/report.md)", "",
        f"[모델 비교·C3/C4·UMAP 전체 보고서]({summary / 'report.md'})"]))
    write_json(root / "validation.json", {"status": "passed", "run_id": run_id,
                                          "source_summary": str(summary), "source_cells": 97412,
                                          "all_contexts": ["50", "100", "150"], "main_supported_types": 10,
                                          "source_evaluations": 163, "extra_1": "complete", "extra_2": "complete"})
    return root


def update_common_documents(summary, provenance, run_id):
    """Replace obsolete paired-scope conclusions with explicit current scopes."""
    common = PROJECT / "Common/reports/gnn_execution_20261111/run_20261111/summary"
    backup = Path(provenance) / "common_documents_before"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ["report.md", "marker_perturbation_confounders_report.md"]:
        source = common / name
        if source.exists() and not (backup / name).exists(): shutil.copy2(source, backup / name)
    p2_readers = Path(provenance) / "archive_readers/p2_summary"
    p2_map = {str(OLD_SUMMARY / name): p2_readers / name for name in ["report.md", "umap.md", "technical_details.md"]}
    archive = Path(provenance) / "archive_readers/common_summary"
    archival_readers(backup, common, archive, additional_map=p2_map)
    p1 = PROJECT / "GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/run_20261111/summary/report.md"
    p2 = OLD_SUMMARY / "report.md"
    summary = Path(summary)
    _write_text(common / "report.md", "\n".join([
        "# GNN 파일럿 · 현재 결과와 분석 범위", "",
        f"**P2의 Perez를 `{run_id}`의 전체 DIV 결과로 갱신했다.** P1과 Velmeshev는 기존 실행을 유지했다. 아래 두 파이프라인의 Perez 분석 범위가 달라졌으므로 같은 입력을 사용한 P1/P2 대조로 해석하지 않는다.", "",
        "| 분석 | Velmeshev | Perez |", "|---|---|---|",
        "| P1 · 기존 loss | PFC 12,608세포 · 세 뉴런 유형 · 21 donor | 150 DIV 10,148세포 · 세 뉴런 유형 · 6 line |",
        "| P2 · 공통 진단 loss | 기존 PFC 결과 유지 | **50·100·150 DIV 전체97,412세포 · 원11유형 표현 / 진단10유형 · 6 line** |", "",
        f"- [P1 현재 보고서]({p1})", f"- [P2 현재 통합 보고서]({p2})", f"- [P2 Perez 전체 DIV 상세 보고서]({summary / 'report.md'})", "",
        f"![P2 Perez 전체 DIV 비교]({summary / 'figures/perez_model_overview.png'})", "",
        "P2의 주 진단 점수는 같은 line의 모든 DIV를 같은 fold에 둔9개 leave-pair-out에서 계산했다. 모든 DIV를 합친 line×type 평균과 DIV별 보조 probe를 구분한다. AST 세포는 표현에 포함하지만6개 line의 지원이 부족해 고정10유형의 진단 비교에서 제외했다. 진단 label을 가린 transductive 개발 결과이며, 새 line의 발현까지 제외한 일반화 검증은 아니다.", "",
        "기존150 DIV 범위에서 관찰된 P1/P2의 Perez 순위나 C3/C4 차이를 새 전체DIV 결과의 원인 설명으로 사용하지 않는다. Loss 외에도 데이터 범위·유형 수·유전자 panel·stage와optimizer 차이가 있다.", "",
        f"[C3·C4·추가 분석 안내](marker_perturbation_confounders_report.md) · [이전 동일범위 통합 보고서 열람본]({archive / 'report.md'})"]))
    _write_text(common / "marker_perturbation_confounders_report.md", "\n".join([
        "# GNN 파일럿 · Marker·유전자 입력 변화와 공변량 분석", "",
        "P2 Perez는 전체 DIV로 재분석했고, P1 Perez는150 DIV·세 뉴런 유형을 유지한다. 이전에 같은 범위로 그린 P1/P2 그림은 과거 결과로 보존하며, 현재 해석은 각 보고서의 실제 범위를 따른다.", "",
        f"## P2 Perez · 전체50·100·150 DIV · `{run_id}`", "",
        f"![C3]({summary / 'figures/perez_c3.png'})", "",
        "C3는 지원되는10유형의 source→target 유형쌍에서 marker에 원래 library의1% RNA를 추가하고, 같은 RNA 질량을 바꾼 대조20묶음과 비교했다. Query는 line×유형마다 모든 DIV에서 최대2개를 선택했다. 양성 반응은 세포 유형 marker에 대한 입력 민감도이며 질환 기전의 정답은 아니다.", "",
        f"![C4]({summary / 'figures/perez_c4.png'})", "",
        "C4는 대조군 입력의 UBE3A·GABRB3·GABRA5·GABRG3를1.5배·2배로 변경하고, 질환 축에 투영한 이동을 같은 count 변경량의 대조와 비교했다. Rank0.5는 대조 중앙이다. 높은 rank가 축의 양수 방향·인과효과·생물학적 성공을 뜻하지 않는다. 원 count0과 CGCompass의 bin 불변 등 실제 입력 변경 coverage를 원표에서 확인한다.", "",
        f"![공변량 추가 가치]({summary / 'figures/extra2_covariate_increment.png'})", "",
        "추가 분석2는 QC·sex·batch와 DIV별 세포 비율을 사용하고, 훈련 line에서만 전처리를 fit해 비교했다. 6개 line의 작은 표본과 범주 불일치, 메타데이터 예측의 한계가 남는다. 확인적 CI·p값은 제시하지 않는다.", "",
        f"[P2 전체 설명·분모·원표]({summary / 'report.md'}) · [P1 기존 범위 보고서]({p1}) · [이전 통합 그림 보고서 열람본]({archive / 'marker_perturbation_confounders_report.md'})"]))
    return [common / name for name in ["report.md", "marker_perturbation_confounders_report.md"]]


def publish_stable(summary, provenance, tables, run_id):
    """Update reader-facing P2 entrypoints only, retaining all old numerical artifacts."""
    source = Path(summary)
    backup = Path(provenance) / "documents_before"
    backup.mkdir(parents=True, exist_ok=True)
    for name in ["report.md", "umap.md", "technical_details.md"]:
        previous = OLD_SUMMARY / name
        if previous.exists() and not (backup / name).exists(): shutil.copy2(previous, backup / name)
    archive = Path(provenance) / "archive_readers/p2_summary"
    archival_readers(backup, OLD_SUMMARY, archive)
    old_report = (backup / "report.md").read_text()
    vel = old_report.split("## Velmeshev · 사후 뇌 PFC", 1)[1].split("## Perez ·", 1)[0]
    vel = "## Velmeshev · 사후 뇌 PFC" + vel
    vel = vel.replace(
        "저장된 C3 구간은 seed·유형쌍을 donor 안에서 먼저 묶은 뒤 진단별 donor 블록을 재표집한 조건부 구간이다. Perez C3의6 line 구간은 탐색적이며, 위 질환 AUROC 표에 Perez 신뢰구간을 제시하지 않은 것과 구별한다.",
        "Velmeshev의 저장된 C3 구간은 seed·유형쌍을 donor 안에서 먼저 묶은 뒤 진단별 donor 블록을 재표집한 조건부 구간이다. Perez 전체 DIV 재분석의 C3 오류막대는 새 보고서에 설명한 학습 seed SD를 따른다.")
    # Rebase existing relative figure/table links without rewriting source data.
    vel = re.sub(r"\]\(([^)]+)\)", lambda m: "]("+str(OLD_SUMMARY / m.group(1))+")" if not m.group(1).startswith(("/", "http", "#")) else m.group(0), vel)
    perez = (source / "report.md").read_text()
    perez = re.sub(r"\]\(([^)]+)\)", lambda m: "]("+str(source / m.group(1))+")" if not m.group(1).startswith(("/", "http", "#")) else m.group(0), perez)
    perez = perez.replace("# P2 · Perez 전체 DIV에서의 GNN 비교", "## Perez · 전체 DIV에서의 GNN 비교", 1)
    # Reduce the new standalone report headings one level inside the combined
    # entrypoint; the complete standalone report remains available unchanged.
    perez = re.sub(r"(?m)^## (?!Perez ·)", "### ", perez)
    best = tables["main"].loc[tables["main"].model.isin(MODELS[:4])].sort_values("auroc_mean", ascending=False).iloc[0]
    combined = "\n".join([
        "# P2 · 공통 진단 학습 목표로 비교한 GNN 파일럿", "",
        f"서버d6 · Velmeshev=`run_20261111` 유지 · Perez=`{run_id}` 전체DIV 재분석", "",
        "**Perez의50·100·150 DIV와97,412 singlet 전체를 포함한 재분석으로 갱신했다.** Velmeshev의 기존12,608세포·21 donor 분석과 P1은 다시 실행하지 않았다. 이전 Perez150 DIV·세 뉴런 유형 결과는 원래 run 폴더에 과거 artifact로 보존했다.", "",
        f"Perez의 고정10유형 질환 AUROC에서 관찰된 GNN 최고 평균은 **{LABELS[best.model]}**({_estimate(best)})다. 기존150 DIV에 한정된 순위를 전체 Perez의 결론으로 사용하지 않는다.", "",
        vel.rstrip(), "", perez.rstrip(), "",
        f"[Perez 전체 결과 원문]({source / 'report.md'}) · [새 실행·검증]({source / 'validation.json'})"]) 
    _write_text(OLD_SUMMARY / "report.md", combined)
    _write_text(OLD_SUMMARY / "umap.md", "\n".join([
        "# P2 · 모델별 UMAP", "", "Velmeshev는 기존 PFC 범위를 유지했고, Perez는50·100·150 DIV 전체97,412세포로 확장했다.", "",
        f"![Velmeshev]({OLD_SUMMARY / 'figures/umap/velmeshev_seven_model_umap.png'})", "",
        f"![Perez 전체DIV]({source / 'figures/umap/perez_seven_model_umap.png'})", "",
        f"[Perez heldout line 패널]({source / 'figures/umap/perez_seven_model_umap_heldout.png'}) · [Perez 좌표·설정]({source / 'tables/umap/perez/manifest.json'})", "",
        "각 모델에서 독립적으로 fit한 좌표를 유형·진단·DIV로 색칠했다. Heldout 패널은 같은 전체 좌표에서 평가 line의 점만 선택한 것이며, 새 donor의 발현까지 제외한 검증은 아니다."]))
    _write_text(OLD_SUMMARY / "technical_details.md", "\n".join([
        "# P2 · 실행 환경과 기술 기록", "", f"Perez 전체 DIV 재분석의 최종 기술 조건은 [새 기술 기록]({source / 'technical_details.md'})을 우선한다.", "",
        "기존150 DIV·세 뉴런 유형의 기록은 아래 열람용 보존 문서에 있다. Velmeshev의 실행 조건과 수치는 변경하지 않았다.", "",
        f"[기존 실행 환경·backend 이력]({archive / 'technical_details.md'}) · [현재 통합 보고서](report.md)"]))
    return [OLD_SUMMARY / name for name in ["report.md", "umap.md", "technical_details.md"]]


def refresh(run_id=RUN_ID, prepared=None, publish=True):
    if publish:
        gate_path = PROJECT / "Common/provenance/p2_perez_full_20261112/final_validation.json"
        gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
        if not (gate.get("status") == "passed" and gate.get("passed") is True and gate.get("run_id") == run_id):
            raise RuntimeError("Stable publication waits for the independent full-run final validation.")
    records = collect(run_id)
    root = run_root(run_id); summary = root / "summary"; summary.mkdir(parents=True, exist_ok=True)
    data = load_full(prepared or records[0]["completion"]["evaluation"].get("prepared", json.loads((records[0]["path"] / "manifest.json").read_text())["prepared"]))
    provenance = PROJECT / "Common/provenance" / ("perez_full_reports_"+run_id)
    provenance.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(json.dumps({"run_id": run_id, "reporter": sha256_file(Path(__file__)),
                       "prepared": sha256_file(Path(data["root"]) / "manifest.json"),
                       "sources": [{k: str(v) if isinstance(v, Path) else v for k, v in r.items() if k != "completion"} for r in records],
                       "umap_version": importlib.metadata.version("umap-learn")}, sort_keys=True).encode()).hexdigest()
    build_path = summary / "report_build.json"
    build = json.loads(build_path.read_text()) if build_path.exists() else {}
    cached = build.get("status") == "complete" and build.get("identity") == identity
    if cached:
        for name, digest in build["artifact_sha256"].items():
            if sha256_file(summary / name) != digest:
                raise ValueError("A qualified report artifact changed before publication: "+name)
        tables = {"main": _table(summary / "tables/model_comparison.tsv"),
                  "contexts": _table(summary / "tables/context_comparison.tsv"),
                  "c3": _table(summary / "tables/c3_summary.tsv"),
                  "c4": _table(summary / "tables/c4_summary.tsv"),
                  "coverage": _table(summary / "tables/c4_query_status.tsv"),
                  "distances": _table(summary / "tables/distribution_distances.tsv"),
                  "extra1": _table(summary / "tables/extra1_summary.tsv"),
                  "extra2": _table(summary / "tables/extra2_summary.tsv")}
    else:
        write_json(summary / "report_progress.json", {"status": "running", "phase": "aggregate", "updated_at_unix": time.time()})
        tables = aggregate(records, summary)
        _save(eligibility_table(data), summary / "tables/diagnosis_eligibility.tsv")
        figures(tables, summary)
        umap_manifest = umap_panels(records, data["root"], summary)
        create_documents(tables, data, summary, umap_manifest, run_id)
    missing = [value for name in ["report.md", "umap.md", "technical_details.md"] for value in _links_valid(summary / name)
               if not value.endswith("validation.json")]
    if missing: raise ValueError("New report links missing: "+str(missing))
    if not cached:
        artifacts = [p for p in summary.rglob("*") if p.is_file()
                     and (p.relative_to(summary).parts[0] in {"tables", "figures"}
                          or p.name in {"report.md", "umap.md", "technical_details.md"})]
        write_json(build_path, {"status": "complete", "identity": identity,
                               "artifact_sha256": {str(p.relative_to(summary)): sha256_file(p) for p in artifacts}})
    validation = {"status": "passed", "run_id": run_id, "neural_runs": 162, "pca_references": 1,
                  "source_cells": 97412, "retained_cell_types": 11, "main_diagnosis_types": 10,
                  "per_DIV_types": {c: len(supported_types(data, c)) for c in ["50", "100", "150"]},
                  "all_original_embedding_sha256_verified": True, "source_runs": [{k: str(v) if isinstance(v, Path) else v for k, v in r.items() if k != "completion"} for r in records],
                  "missing_links": [], "reporter_sha256": sha256_file(Path(__file__)), "finished_at_unix": time.time()}
    write_json(summary / "validation.json", validation)
    extra_root = publish_extra_reports(summary, run_id)
    validation["extra_exp_directory"] = str(extra_root)
    published = publish_stable(summary, provenance, tables, run_id) if publish else []
    if publish:
        published += update_common_documents(summary, provenance, run_id)
    published_missing = [link for path in published for link in _links_valid(path)]
    if published_missing: raise ValueError("Published entrypoint links missing: "+str(published_missing))
    validation["published_documents"] = [{"path": str(p), "sha256": sha256_file(p)} for p in published]
    validation["created_documents"] = [{"path": str(summary / name), "sha256": sha256_file(summary / name)} for name in ["report.md", "umap.md", "technical_details.md"]]
    write_json(summary / "validation.json", validation)
    write_json(summary / "report_progress.json", {"status": "complete", "phase": "complete", "updated_at_unix": time.time()})
    write_json(root / "report_completion.json", validation)
    return validation


# Kept here to make the report module depend on the evaluator's frozen support
# rule rather than separately approximating it.
from .perez_full_evaluation import eligibility_table
