"""Reader reports for both full P2 cohorts and four prespecified followups.

No estimator, encoder, hypothesis or p-value is fitted here. Tables and figures
are derived from completed, source-pinned artifacts. Historical numerical files
and P1 are preserved. Preview image copies live beside published Markdown;
the original scientific figures remain unchanged.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .data import PROJECT, sha256_file, write_json
from .p2_full_extra_io import load_protocol

MODELS = ["scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50"]
LABELS = {"scnet": "scNET", "scgnn": "scGNN 2.0", "scgae": "scGAE", "cgc": "CGCompass",
          "gcn": "GCN baseline", "mlp": "MLP baseline", "pca50": "PCA50 reference"}
SEEDS = [20261111, 20261112, 20261113]
EXTRA = PROJECT / "GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112"


def read(path):
    return json.loads(Path(path).read_text())


def text(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(value.rstrip()+"\n"); temporary.replace(path)


def table(path):
    try:
        return pd.read_csv(path, sep="\t", float_precision="round_trip")
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def md(frame):
    if frame.empty:
        return "해당 조건에서 계산 가능한 결과가 없다. 원표의 NA 사유를 확인한다."
    def value(x):
        if isinstance(x, (float, np.floating)):
            return "NA" if not np.isfinite(x) else f"{x:.4g}"
        return str(x).replace("|", "/").replace("\n", " ")
    return "\n".join(["| "+" | ".join(map(str, frame.columns))+" |", "|"+"---|"*len(frame.columns)] +
                     ["| "+" | ".join(value(x) for x in row)+" |" for row in frame.itertuples(index=False, name=None)])


def sources(protocol, dataset):
    setting = protocol["datasets"][dataset]
    prepared = PROJECT / setting["prepared"]
    splits = read(prepared / "splits.json")["splits"]
    result = []
    for model in MODELS:
        combinations = [(SEEDS[0], "all_splits")] if model == "pca50" else [(seed, s["id"]) for seed in SEEDS for s in splits]
        for seed, split in combinations:
            path = PROJECT / setting["run_root"] / dataset / model / split / f"seed_{seed}"
            done = read(path / "completion.json")
            if (done.get("status") != "complete" or not done.get("extras_complete")
                    or done["evaluation"]["cells"] != setting["source_shape"][0]):
                raise ValueError(f"Incomplete source: {path}")
            if sha256_file(path / "embedding.npy") != done["embedding_sha256"]:
                raise ValueError(f"Changed source embedding: {path}")
            result.append({"dataset": dataset, "model": model, "seed": seed, "split": split,
                           "path": path, "completion": done})
    return result


def aggregate_core(records, output):
    rows, covariates = [], []
    for record in records:
        metric = record["completion"]["evaluation"]
        perturb = record["completion"]["perturbation"]
        for context, value in metric["by_context"].items():
            rows.append({"model": record["model"], "seed": record["seed"], "split": record["split"],
                         "context": context, "auroc": value["macro_auroc"],
                         "type_count": len(value["cell_types"]),
                         "knn": metric.get("knn_purity_k30") if context == "all" else np.nan,
                         "C3_type_marker": perturb.get("c3_mean_donor_effect") if context == "all" else np.nan})
        path = record["path"] / "extra_exp/02_covariate_increment/tables/within_split_metrics.tsv"
        if path.exists():
            frame = table(path)
            if not frame.empty:
                frame["model"] = record["model"]; frame["seed"] = record["seed"]
                covariates.append(frame)
    raw = pd.DataFrame(rows)
    seed = raw.groupby(["model", "seed", "context"], observed=True)[["auroc", "knn", "C3_type_marker"]].mean().reset_index()
    summary = seed.groupby(["model", "context"], observed=True).agg(
        AUROC=("auroc", "mean"), seed_SD=("auroc", "std"), kNN_k30=("knn", "mean"),
        C3_type_marker=("C3_type_marker", "mean")).reset_index()
    raw.to_csv(output / "core_fold_metrics.tsv", sep="\t", index=False)
    seed.to_csv(output / "core_seed_metrics.tsv", sep="\t", index=False)
    summary.to_csv(output / "core_model_comparison.tsv", sep="\t", index=False)
    if covariates:
        pd.concat(covariates, ignore_index=True).to_csv(output / "covariate_increment_raw.tsv.gz", sep="\t", index=False)
    return summary


def aggregate_decomposition(records, destination):
    rows = []
    for record in records:
        base = EXTRA / record["dataset"] / "03_decomposition" / record["model"] / record["split"] / f"seed_{record['seed']}"
        done = read(base / "completion.json")
        if done.get("status") != "complete":
            raise ValueError(f"Incomplete decomposition: {base}")
        verify_followup_identity(done, record, base)
        for stratum in done["strata"]:
            if stratum["status"] != "computed":
                continue
            for representation in stratum["representations"]:
                within_knn = [r["purity"] for r in representation["euclidean_k30"] if r["mode"] == "within_condition"]
                within_class = [r["weighted_balanced_accuracy"] for r in representation["classification"] if r["mode"] == "within_condition"]
                rows.append({"model": record["model"], "seed": record["seed"], "split": stratum["split"],
                    "context": stratum["context"], "representation": representation["representation"],
                    "cell_type_BA": np.mean(within_class) if within_class else np.nan,
                    "kNN_k30": np.mean(within_knn) if within_knn else np.nan,
                    "diagnosis_AUROC": stratum["diagnosis_AUROC_by_representation"].get(representation["representation"]),
                    "parallel_energy_fraction": stratum["parallel_energy_fraction_on_balanced_panel"],
                    "type_count": stratum["type_denominator"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(destination / "decomposition_by_fold.tsv", sep="\t", index=False)
    seed = frame.groupby(["model", "seed", "context", "representation"], observed=True)[
        ["cell_type_BA", "kNN_k30", "diagnosis_AUROC", "parallel_energy_fraction"]].mean().reset_index()
    summary = seed.groupby(["model", "context", "representation"], observed=True)[
        ["cell_type_BA", "kNN_k30", "diagnosis_AUROC", "parallel_energy_fraction"]].mean().reset_index()
    summary.to_csv(destination / "decomposition_summary.tsv", sep="\t", index=False)
    return summary


def aggregate_perturbations(records, destination):
    frames = {"C3prime": [], "C4": []}
    coverage = []
    for record in records:
        base = EXTRA / record["dataset"] / "02_perturbation" / record["model"] / record["split"] / f"seed_{record['seed']}"
        done = read(base / "completion.json")
        if done.get("status") != "complete":
            raise ValueError(f"Incomplete disease perturbations: {base}")
        verify_followup_identity(done, record, base)
        for stratum in done["strata"]:
            coverage.append({"model": record["model"], "seed": record["seed"],
                             "split": stratum.get("split"), "context": stratum.get("context"),
                             "cell_type": stratum.get("cell_type"), "status": stratum["status"],
                             "reason": stratum.get("reason", ""),
                             "C3prime_status_counts": json.dumps(stratum.get("C3prime_status_counts", {})),
                             "C4_status_counts": json.dumps(stratum.get("C4_status_counts", {}))})
        for name in frames:
            for path in (base / "strata").glob(f"*/{name}_donor_effects.tsv.gz"):
                frame = table(path)
                if not frame.empty:
                    frames[name].append(frame)
    pd.DataFrame(coverage).to_csv(destination / "perturbation_coverage.tsv.gz", sep="\t", index=False)
    summaries = {}
    for name, values in frames.items():
        frame = pd.concat(values, ignore_index=True) if values else pd.DataFrame()
        frame.to_csv(destination / f"{name}_donor_effects.tsv.gz", sep="\t", index=False)
        if frame.empty:
            summaries[name] = frame
            continue
        frame = frame.loc[frame.normalization.eq("library_fixed")]
        keys = ["model", "context", "cell_type", "training_seed", "donor_id"]
        keys += ["dose", "orientation"] if name == "C3prime" else ["target", "factor"]
        metrics = ["signed_projection_delta", "projection_minus_matched_control", "matched_control_percentile",
                   "SD_standardized_signed_delta", "SD_standardized_control_adjusted_delta"]
        # The same line may be held out in multiple LPOs. Average its repeats
        # before group/type/seed summaries, rather than calling folds patients.
        donor = frame.groupby(keys, observed=True, dropna=False)[metrics].mean().reset_index()
        typeseed = donor.groupby([k for k in keys if k != "donor_id"], observed=True, dropna=False)[metrics].mean().reset_index()
        summary_keys = [k for k in keys if k not in {"donor_id", "training_seed", "cell_type"}]
        summary = typeseed.groupby(summary_keys, observed=True, dropna=False)[metrics].mean().reset_index()
        counts = typeseed.groupby(summary_keys, observed=True, dropna=False).cell_type.nunique().reset_index(name="computed_cell_types")
        summary = summary.merge(counts, on=summary_keys)
        summary["aggregation_scope"] = "conditional_on_computed_types; see_coverage_not_a_model_ranking"
        summary.to_csv(destination / f"{name}_summary.tsv", sep="\t", index=False)
        summaries[name] = summary
    return summaries


def verify_followup_identity(done, record, folder):
    identity = done.get("identity", {})
    expected_protocol = PROJECT / "GNN_pilot/P2/configs/p2_full_followup_20261112.json"
    if (identity.get("embedding_sha256") != record["completion"]["embedding_sha256"]
            or identity.get("protocol", {}).get("sha256") != sha256_file(expected_protocol)):
        raise ValueError(f"Followup source/protocol differs from the report: {folder}")
    for name, digest in done.get("artifact_sha256", {}).items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Changed followup table: {folder / name}")


def ordered_contexts(dataset, values):
    """Use biological context order rather than lexical DIV order."""
    values = [str(value) for value in values]
    preferred = ["all", "ACC", "PFC"] if dataset == "velmeshev" else ["all", "50", "100", "150"]
    rank = {value: index for index, value in enumerate(preferred)}
    return sorted(set(values), key=lambda value: (rank.get(value, len(rank)), value))


def figures(dataset, core, decomposition, effects, directions, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    def save(fig, name):
        fig.tight_layout(rect=(0, 0, 1, .94) if fig._suptitle is not None else None)
        for extension in ("png", "pdf"):
            fig.savefig(folder / (name+"."+extension), dpi=165, bbox_inches="tight")
        plt.close(fig)
    main = core.loc[core.context.eq("all")].set_index("model").reindex(MODELS)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
    for ax, metric, title in [(axes[0], "AUROC", "Heldout diagnosis AUROC"), (axes[1], "kNN_k30", "Cell-type cross-group kNN purity")]:
        y = main[metric].to_numpy(float); x = np.arange(7)
        ax.bar(x, y, color=["#3b7b9e"]*4+["#a8a8a8"]*2+["#d99039"])
        if metric == "AUROC":
            uncertainty = main.seed_SD.to_numpy(float)[:6]
            estimated = np.isfinite(y[:6]) & np.isfinite(uncertainty)
            ax.errorbar(x[:6][estimated], y[:6][estimated], yerr=uncertainty[estimated], fmt="none", ecolor="black", capsize=3)
            ax.axhline(.5, color="black", lw=.7, ls="--")
        ax.set_ylim(0, 1.03); ax.set_title(title)
        ax.set_xticks(x, [LABELS[m] for m in MODELS], rotation=32, ha="right")
    save(fig, "model_overview")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, metric in zip(axes, ("cell_type_BA", "kNN_k30", "diagnosis_AUROC")):
        for i, representation in enumerate(("original", "parallel", "orthogonal")):
            frame = decomposition.loc[decomposition.context.eq("all") & decomposition.representation.eq(representation)].set_index("model").reindex(MODELS)
            ax.plot(np.arange(7), frame[metric], "o-", label=representation, color=["#3b7b9e", "#d99039", "#529865"][i])
        ax.set_ylim(0, 1.03); ax.set_title(metric); ax.set_xticks(np.arange(7), [LABELS[m] for m in MODELS], rotation=38, ha="right")
    axes[-1].legend(fontsize=8); save(fig, "axis_decomposition")
    # Raw projection units differ across encoders; give every model its own
    # vertical scale and show signed target/control-adjusted values together.
    c4 = effects["C4"]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7), squeeze=False)
    primary_factor = .5 if dataset == "velmeshev" else 1.5
    for ax, model in zip(axes.ravel(), MODELS):
        frame = c4.loc[c4.model.eq(model) & c4.context.eq("all") & c4.factor.eq(primary_factor)] if not c4.empty else c4
        if frame.empty:
            ax.text(.5, .5, "Not estimable", transform=ax.transAxes, ha="center")
        else:
            x = np.arange(len(frame)); ax.plot(x, frame.signed_projection_delta, "o-", label="signed delta")
            ax.plot(x, frame.projection_minus_matched_control, "s--", label="minus matched control")
            ax.set_xticks(x, frame.target, rotation=30, ha="right")
        ax.axhline(0, color="gray", lw=.6); ax.set_title(LABELS[model]); ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes.ravel()[-1].axis("off")
    for ax in axes.ravel()[:-1]:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            axes.ravel()[-1].legend(handles, labels, loc="center", frameon=False, fontsize=10)
            break
    fig.suptitle(f"Single-gene response / factor {primary_factor:g}x / native signed projection units / independent y scales")
    save(fig, "C4_signed_projection")
    c3 = effects["C3prime"]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.8), squeeze=False)
    for ax, model in zip(axes.ravel(), MODELS):
        frame = c3.loc[c3.model.eq(model) & c3.context.eq("all") & c3.dose.eq("primary")] if not c3.empty else c3
        if frame.empty:
            ax.text(.5, .5, "Not estimable", transform=ax.transAxes, ha="center")
        else:
            x = np.arange(len(frame)); ax.bar(x, frame.projection_minus_matched_control, color="#3b7b9e")
            ax.set_xticks(x, frame.orientation, rotation=20)
        ax.axhline(0, color="gray", lw=.6); ax.set_title(LABELS[model]); ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    axes.ravel()[-1].axis("off"); fig.suptitle("Disease-marker signatures: control-adjusted signed response; independent y scales")
    save(fig, "C3prime_disease_markers")
    required = {"gene_symbol", "cell_type", "context", "log2FoldChange"}
    primary = directions.loc[directions.family.eq("target_nb_primary")].copy() if "family" in directions else directions.copy()
    if primary.empty or not required.issubset(primary.columns):
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.axis("off")
        ax.text(.5, .6, "Target expression direction: not estimable", ha="center", va="center", fontsize=14)
        ax.text(.5, .35, "No primary target NB estimates are available.\nSee target_directions.tsv for support and model-fit status.",
                ha="center", va="center", fontsize=10)
    else:
        primary["context"] = primary["context"].astype(str)
        primary["log2FoldChange"] = pd.to_numeric(primary["log2FoldChange"], errors="coerce")
        targets = sorted(primary.gene_symbol.dropna().unique())
        contexts = ordered_contexts(dataset, primary.context)
        cell_types = sorted(primary.cell_type.dropna().unique())
        fig, axes = plt.subplots(1, max(1, len(targets)), figsize=(3.8*max(1, len(targets)), max(4.5, .34*len(cell_types)+1.8)), squeeze=False)
        values = primary.log2FoldChange.to_numpy(float)
        limit = max(float(np.max(np.abs(values[np.isfinite(values)]))) if np.isfinite(values).any() else 1., .1)
        cmap = plt.get_cmap("coolwarm").copy(); cmap.set_bad("#f3f3f3")
        for ax, gene in zip(axes.ravel(), targets):
            frame = primary.loc[primary.gene_symbol.eq(gene)].pivot(index="cell_type", columns="context", values="log2FoldChange")
            frame = frame.reindex(index=cell_types, columns=contexts)
            arr = frame.to_numpy(float)
            shown = ax.imshow(np.ma.masked_invalid(arr), aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
            missing_y, missing_x = np.where(~np.isfinite(arr))
            ax.scatter(missing_x, missing_y, marker="x", color="#777777", s=16, linewidths=.8)
            labels = [f"{value} DIV" if dataset == "perez" and value.isdigit() else value for value in contexts]
            ax.set_xticks(np.arange(len(contexts)), labels, rotation=25, ha="right")
            ax.set_yticks(np.arange(len(cell_types)), cell_types, fontsize=8)
            ax.set_title(gene+" / disease - control")
            fig.colorbar(shown, ax=ax, shrink=.7, label="log2 fold change")
        fig.suptitle("Observed target expression / primary NB model / shared color scale / x = NA")
    save(fig, "target_expression_direction")


def umap_panels(dataset, records, prepared, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import umap
    obs = pd.read_csv(prepared / "obs.tsv", sep="\t", dtype={"context": str, "donor_id": str}, low_memory=False)
    splits = read(prepared / "splits.json")["splits"]; chosen = splits[0]
    parameters = {"metric": "cosine", "n_neighbors": 30, "min_dist": .3, "random_state": 20261112,
                  "n_components": 2, "n_jobs": 1, "low_memory": True}
    coordinates = {}; provenance = []
    coord = output / "tables/umap"; coord.mkdir(parents=True, exist_ok=True)
    previous_sources = {item["model"]: item for item in read(coord / "manifest.json").get("sources", [])} if (coord / "manifest.json").exists() else {}
    for model in MODELS:
        record = next(r for r in records if r["model"] == model and r["seed"] == SEEDS[0]
                      and r["split"] == ("all_splits" if model == "pca50" else chosen["id"]))
        path = coord / (model+".npz"); zpath = record["path"] / "embedding.npy"
        identity = hashlib.sha256(json.dumps({"embedding": sha256_file(zpath), "parameters": parameters,
            "umap_version": importlib.metadata.version("umap-learn")}, sort_keys=True).encode()).hexdigest()
        # The Perez controller may already have fitted these exact coordinates
        # for its numerical audit report. Reuse only a complete atomic cache
        # with the same embedding/parameters/version fingerprint.
        reused = previous_sources.get(model, {}).get("coordinate_cache_reused_from") if path.exists() else None
        if not path.exists() and dataset == "perez":
            prior = PROJECT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261112_perez_all_div/summary/tables/umap/perez" / (model+"_coordinates.npz")
            if prior.exists():
                with np.load(prior) as value:
                    valid = (str(value["identity"]) == identity and value["coordinates"].shape == (len(obs), 2)
                             and np.isfinite(value["coordinates"]).all())
                if valid:
                    temporary = path.with_name(path.name+".tmp")
                    shutil.copy2(prior, temporary); temporary.replace(path)
                    reused = str(prior)
        if path.exists():
            with np.load(path) as value:
                if str(value["identity"]) != identity:
                    raise ValueError("UMAP source changed")
                xy = value["coordinates"]
        else:
            write_json(output / "progress.json", {"status": "running", "stage": "UMAP", "model": model, "dataset": dataset})
            xy = umap.UMAP(**parameters, verbose=True).fit_transform(np.load(zpath, mmap_mode="r")).astype(np.float32)
            temporary = path.with_name(path.name+".tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, coordinates=xy, identity=identity)
            temporary.replace(path)
        if xy.shape != (len(obs), 2) or not np.isfinite(xy).all():
            raise ValueError("Invalid UMAP")
        coordinates[model] = xy
        provenance.append({"model": model, "embedding": str(zpath), "embedding_sha256": sha256_file(zpath),
                           "coordinate_sha256": sha256_file(path), "coordinate_cache_reused_from": reused})
    palettes = {}
    for key in ("cell_type", "condition", "context"):
        labels = ordered_contexts(dataset, obs[key]) if key == "context" else sorted(set(obs[key].astype(str)))
        cmap = plt.get_cmap("tab20" if key == "cell_type" else "Set2")
        palettes[key] = {label: cmap(i) for i, label in enumerate(labels)}
    for label, mask in (("all", np.ones(len(obs), bool)), ("heldout", obs.donor_id.isin(chosen["test"]).to_numpy())):
        fig, axes = plt.subplots(3, 7, figsize=(23, 10.5), squeeze=False)
        for col, model in enumerate(MODELS):
            xy = coordinates[model]
            for row, key in enumerate(("cell_type", "condition", "context")):
                ax = axes[row, col]
                for name, color in palettes[key].items():
                    use = mask & obs[key].astype(str).eq(name).to_numpy()
                    ax.scatter(xy[use, 0], xy[use, 1], s=.35, alpha=.55, color=color, rasterized=True)
                ax.set_xlim(xy[:, 0].min()-.1, xy[:, 0].max()+.1); ax.set_ylim(xy[:, 1].min()-.1, xy[:, 1].max()+.1)
                ax.set_xticks([]); ax.set_yticks([])
                if row == 0: ax.set_title(LABELS[model], fontsize=10)
                if col == 0: ax.set_ylabel(key)
        for row, key in enumerate(("cell_type", "condition", "context")):
            handles = [Line2D([0], [0], marker="o", color=color, lw=0, label=name, markersize=4) for name, color in palettes[key].items()]
            axes[row, -1].legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, .5), frameon=False, fontsize=7)
        fig.suptitle(f"P2 / {dataset} / {label} / {int(mask.sum()):,} cells / seed20261111 / {chosen['id']}")
        fig.tight_layout(rect=(0, 0, .94, .95))
        for extension in ("png", "pdf"):
            fig.savefig(output / "figures" / f"UMAP_{label}.{extension}", dpi=170, bbox_inches="tight")
        plt.close(fig)
    write_json(coord / "manifest.json", {"status": "complete", "cells": len(obs), "parameters": parameters,
        "sources": provenance, "chosen_fold": chosen, "heldout_uses_same_coordinates": True,
        "cell_order_sha256": hashlib.sha256(("\n".join(obs.cell_id)+"\n").encode()).hexdigest()})


def links_valid(path):
    missing = []
    for target in re.findall(r"\]\(([^)]+)\)", Path(path).read_text()):
        if target.startswith(("http", "#", "mailto:")):
            continue
        actual = Path(target) if target.startswith("/") else Path(path).parent / target
        if not actual.exists(): missing.append(str(actual))
    return missing


def dataset_document(protocol, dataset, records, output):
    setting = protocol["datasets"][dataset]
    output.mkdir(parents=True, exist_ok=True); (output / "tables").mkdir(exist_ok=True); (output / "figures").mkdir(exist_ok=True)
    core = aggregate_core(records, output / "tables")
    decomposition = aggregate_decomposition(records, output / "tables")
    effects = aggregate_perturbations(records, output / "tables")
    pb = EXTRA / dataset / "01_pseudobulk"; formal = EXTRA / dataset / "04_formal_tests"
    directions = table(pb / "tables/target_directions.tsv")
    tests = table(formal / "tables/hypothesis_tests.tsv")
    directions.to_csv(output / "tables/target_directions.tsv", sep="\t", index=False)
    tests.to_csv(output / "tables/hypothesis_tests.tsv", sep="\t", index=False)
    figures(dataset, core, decomposition, effects, directions, output / "figures")
    prepared = PROJECT / setting["prepared"]
    umap_panels(dataset, records, prepared, output)
    primary = core.loc[core.context.eq("all")].copy()
    ptests = tests.loc[tests.family.eq("heldout_macro_AUROC_primary") & tests.context.astype(str).eq("all")]
    primary = primary.merge(ptests[["model", "p", "q_BH", "q_BY", "status"]], on="model", how="left")
    primary["모델"] = primary.model.map(LABELS)
    best = primary.loc[primary.model.isin(MODELS[:4])].sort_values("AUROC", ascending=False).iloc[0]
    contexts = "ACC·PFC" if dataset == "velmeshev" else "50·100·150 DIV"
    body = [f"# P2 · {dataset} 전체 자료와 추가 분석", "", f"서버 **d6** · {setting['source_shape'][0]:,}세포 · {setting['groups']} donor/line · 원래 {setting['original_cell_types']}개 유형 · **{contexts}**", "",
        f"실행: `{Path(setting['run_root']).name}` · 결과: `{output}`", "",
        "## 분석 흐름", "", "원본 raw counts → 전체 cohort의 라벨 없는 입력·그래프 준비 → donor/line 분할 → 네 GNN과 GCN·MLP의 공통 진단 loss 학습 → 전체 세포의 CPU canonical embedding → train-only frozen probe·기본 지표 → 아래 네 추가 분석 → 사전 고정 검정군의 p/q값 → 보고서.", "",
        "PCA50은 별도 고정 참조다. 학습형 모델은 3,000 update와 세 seed를 사용한다. scNET·scGNN·scGAE·GCN·MLP는 512 gene/32차원, CGCompass는 128 gene+CLS/64차원이므로 구조 하나만 다른 인과효과 비교는 아니다. 전체 발현을 graph 등에 사용하는 transductive diagnosis-label holdout이며, 새 donor의 발현까지 제외한 일반화 검증은 아니다.", "",
        "Velmeshev는 모든 31 donor를 라벨 없이 KFold3(seed20261105)에 배정하고 같은 donor의 ACC/PFC를 같은 fold에 둔다. 유형별 적격 donor는 최소20세포 기준으로 달라질 수 있다. 학습 update마다 유형·클래스별 최대2 donor와 donor당8세포를 뽑는다. 이는 같은 BCE+ranking 형식의 자원 제한 minibatch 조건이며, BatchNorm을 포함한 전체-bag 학습 궤적의 동일성을 주장하지 않는다. Perez는 같은 6 line의 모든 DIV를 같은 쪽에 둔 기존9 LPO와 학습 조건을 유지했다.", "",
        "## 기본 모델 비교", "", md(primary[["모델", "AUROC", "seed_SD", "kNN_k30", "p", "q_BH", "q_BY", "status"]]), "",
        "![질환 분류와 유형 순도](figures/model_overview.png)", "",
        "**그림 1.** AUROC는 같은 세포 유형 안에서 평가 donor/line의 ASD·Dup15q 대 control 진단을 구분하는 frozen probe의 성능이다. 오류막대는 세 학습 seed의 SD이며 환자 신뢰구간이 아니다. kNN은 기본 평가의 context×유형 평균 cosine 순도이며 pooled-all 질환 AUROC와 집계 범위가 같다고 가정하지 않는다. p/q값은 아래의 조건부 heldout 검정이며 전체 CV 평균의 global null 검정으로 해석하지 않는다.", "",
        "## 1. 질환 표적의 실제 발현 방향", "",
        "원본 counts를 donor/line×cell type×영역/DIV별 pseudobulk로 합산했다. 세포 수를 독립 반복 수로 세지 않았다. 주 분석은 condition-only NB Wald 검정이고, 공변량 보정은 사전에 정한 별도 secondary 분석이다. 보정 설계가 식별 불가능하거나 표본이 부족하면 NA와 이유를 남긴다. 관측된 증가·감소는 질환 연관 발현 방향이며 유전자 변이의 기능상실 방향이나 인과적 치료 효과와 같지 않다.", "",
        "![표적의 발현 방향](figures/target_expression_direction.png)", "",
        f"**그림 2.** 양수 log2FC는 질환군의 상대 발현 증가, 음수는 감소다. 통계값·모형·donor 수는 [표적 원표]({pb / 'tables/target_directions.tsv'})와 [전체 유전자 원표]({pb / 'tables/all_gene_results.tsv.gz'})에서 확인한다. 원래 모든 feature의 pseudobulk는 보존했다.", "",
        "## 2. 질환 marker와 단일 유전자 입력 변화", "",
        "기존 cell-type marker C3를 유지하고 질환 marker C3′를 추가했다. Marker·실제 발현 방향·질환 축은 해당 fold의 훈련 donor만으로 정했다. C3′는 질환에서 증가/감소한 유전자 signature와 반대 signature를 비교하며, C4는 원래 표적별 입력 배수를 유지하고 관측된 훈련 발현 방향과의 일치를 별도 표시한다.", "",
        "Signed delta는 단위 질환 축 u에 대한 `(z변경−z원본)·u`, 대조 대비 차이는 그 값에서 같은 실제 RNA 증감량을 맞춘 대조의 평균을 뺀 값이다. Percentile은 상대 순위이며 p값이 아니다. 아래 그림은 모델마다 다른 y축을 사용한다. 원래 임베딩 단위가 달라 raw 이동량으로 모델을 순위화하지 않는다.", "",
        "![질환 marker 반응](figures/C3prime_disease_markers.png)", "", "**그림 3.** 기본 signature의 대조 대비 signed 반응이다. 실제 변경량0, 표적 미지원, bin 불변, marker 부족과 축 미정의는 coverage 표에서 구분한다.", "",
        "![단일 표적의 signed 반응](figures/C4_signed_projection.png)", "", "**그림 4.** 기본 표적 배수에서 raw signed delta와 대조 대비 투영 차이를 함께 표시했다. 높은 percentile이 반드시 질환 축의 양수 방향이라는 뜻은 아니다.", "",
        f"[C3′ 평균과 coverage](tables/C3prime_summary.tsv) · [C4 평균과 coverage](tables/C4_summary.tsv) · [유형별·표본별 원효과](tables/C4_donor_effects.tsv.gz) · [전체 실패/미계산 사유](tables/perturbation_coverage.tsv.gz)", "",
        "## 3. 질환 정보와 세포 유형 정보의 분해", "",
        "훈련 reference만으로 표준화와 donor/type 균형 질환 축을 만들었다. 같은 표현을 원본·질환 축의1차원 성분·직교 잔여 성분으로 분해한 뒤, 같은 heldout 그룹에서 유형 분류·kNN과 질환 분류를 평가했다. 세 공간 모두 Euclidean kNN을 주 비교로 사용한다. 1차원 cosine은 두 방향만 있어 주 지표로 쓰지 않는다.", "",
        "![질환 축 분해](figures/axis_decomposition.png)", "",
        "**그림 5.** 낮은 kNN에도 유형 분류가 유지되는지, 축 성분을 제거한 뒤 이웃과 유형 분류가 어떻게 달라지는지 본다. 한 선형 축을 제거해도 모든 비선형 질환 정보가 사라지는 것은 아니다. 잔여 성분의 진단 AUROC도 함께 확인한다.", "",
        md(decomposition.loc[decomposition.context.eq("all"), ["model", "representation", "cell_type_BA", "kNN_k30", "diagnosis_AUROC"]]), "",
        "## 4. 정식 검정과 다중검정 보정", "",
        "결과를 보기 전에 target NB primary/adjusted secondary와 heldout macro/type AUROC의 네 검정군을 고정했다. 검정군과 데이터셋별로 BH-FDR을 적용하고, 임의 의존성에 더 보수적인 BY 결과를 함께 제시한다. 미계산 가설은 원표에서 p/q=NA로 두고, 계획된 family 크기를 유지하기 위한 보정 내부 계산에만1을 넣었다.", "",
        "AUROC는 현재 fold에서 훈련에 쓰지 않은 donor/line 라벨만 바꾸고, 원래 fold 선택과 전체 유형 적격성 조건을 재현하는 합법적인 배정만 열거한다. Seed 평균 통계량을 사용하고, fold p값은 의존성을 가정하지 않는 Bonferroni min 방식으로 합친다. 이 가설은 어느 heldout fold에서라도 예측 연관성이 있는지이며 전체 CV 평균이 우연인지에 대한 재학습 null과 다르다. P2 embedding 전체를 고정한 채 전체 라벨을 섞어 global p값을 만들지 않았다.", "",
        "Perez는 조건으로 만든9개 LPO를 고정하고 나머지 훈련 라벨도 고정하면 대체 가능한 배정이 하나뿐이므로 조건부 검정 p=1이다. 이는 동등성 증명이 아니다. 발현·marker·분해 효과는 별도의 수치와 coverage로 해석한다. C3′/C4의 비무작위 표적 대조나 분해 그림에는 검증되지 않은 p값을 붙이지 않는다.", "",
        f"[전체 가설·p·q·검정 불가 이유]({formal / 'tables/hypothesis_tests.tsv'}) · [Fold별 합법 배정과 p값]({formal / 'tables/fold_tests.tsv'}) · [사전 고정 설정]({PROJECT / 'GNN_pilot/P2/configs/p2_full_followup_20261112.json'})", "",
        "## 전체 세포 UMAP", "", "![전체 cohort](figures/UMAP_all.png)", "",
        "**그림 6.** 같은 원본 세포 순서에서 모델별로 독립 fit한 UMAP이다. 세포 유형·진단·영역/DIV의 세 행은 같은 좌표를 색만 바꿔 그렸다. Fold와 seed의 서로 다른 embedding을 이어 붙이지 않았다. 모델 사이의 축 방향이나2차원 거리를 정량 비교하지 않는다.", "",
        "![평가 그룹만 표시](figures/UMAP_heldout.png)", "", "**그림 7.** 같은 전체 좌표에서 대표 fold의 평가 그룹만 표시했다. 평가 발현을 graph에서 제외한 새로운 일반화 검증이 아니다.", "",
        "## 결론과 해석 범위", "",
        f"네 GNN 중 이번 고정 조건에서 전체-context 평균 AUROC가 가장 높은 모델은 **{LABELS[best.model]}**였다({best.AUROC:.4f}). 이는 모델 간 유의한 우승이나 구조만의 기여를 입증한 결과가 아니다. 원래 cell type 보존, 분해 후 유형 정보, 실제 표적 발현 방향, marker/C4의 signed·대조 대비 반응과 coverage를 함께 봐야 한다.", "",
        "추가 연구에서는 선택한 구조를 공통 입력·prior·목표에서 한 모듈씩 바꾸고, 독립 자료 또는 발현까지 제외한 donor 검증으로 확인해야 한다. P1은 이번에 다시 학습하지 않았으므로 현재 전체 P2와 동일 cohort의 loss-only 대조로 해석하지 않는다.", "",
        f"환경: 학습 `.envs/gnn/`, 수치 평가·그림 `.envs/analysis/`, NB·정식 검정 `.envs/stats/`. 모든 경로는 학습 서버의 절대경로로 추적한다. GPU 초기화 장애 시 CPU로 같은 학습 예산을 유지했고 실행 장치와 시간은 각 manifest에 보존했다. [검증]({EXTRA / 'report/validation.json'})"]
    recovered = []
    for record in records:
        manifest = read(record["path"] / "manifest.json")
        if manifest.get("finalization_recovery"):
            recovered.append((record, manifest["finalization_recovery"]))
    if recovered:
        notes = ["## 추론 경로 복구 기록", "",
            "학습을 완료한 뒤 전체 embedding과 원본 재입력 callback의 일치 검증에서 실패한 조건을 복구했다. Native scGNN attention의 전체 max와 분모 epsilon 때문에, 연결되지 않은 context를 한꺼번에 계산하는 수가 결과에 영향을 줄 수 있었다. 각 context의 세포·이웃·edge를 유지하면서 CPU 전체 추론을 기존 callback과 같은 context 1개 단위로 맞췄다. 학습용 context batch 32, 가중치, 진단 라벨·분할, loss와 3,000 update는 유지했고 추가 gradient update는 0회다.", "",
            "이전 embedding과 새 embedding이 bitwise 같다는 주장은 하지 않는다. 기존 허용 오차를 완화하지 않고, 모든 원래 유형의 강제 재입력과 고정 추가 query를 재검증했다. 아래 기록에 이전 산출물·checkpoint checksum과 추론 전후 수치 차이를 보존했다.", ""]
        notes += [f"- {LABELS[record['model']]} / {record['split']} / seed {record['seed']}: [복구 검증]({record['path'] / recovery['validation']})"
                  for record, recovery in recovered]
        notes += [""]
        index = body.index("## 기본 모델 비교")
        body[index:index] = notes
    from .p2_full_result_interpretation import build_interpretations
    interpretation = build_interpretations(dataset, output / "tables", formal)
    write_json(output / "tables/result_interpretations.json", interpretation)
    sections = interpretation["sections"]
    # Keep the original inferential table above; add concrete findings without
    # repeating its seven-row overview table a second time.
    overview_prose = "\n".join(line for line in sections["overview"].splitlines() if not line.startswith("|"))
    additions = {"**그림 1.": overview_prose+"\n\n### 영역·배양시점별 보조 결과\n\n"+sections["context"],
        "**그림 2.": sections["pseudobulk"], "**그림 3.": sections["c3prime"],
        "**그림 4.": sections["c4"], "**그림 5.": sections["decomposition"]+
        "\n\n[세 공간의 전체 분해 원표](tables/decomposition_summary.tsv)"}
    expanded = []
    for item in body:
        if item.startswith("| model | representation |"):
            continue
        if item.startswith("네 GNN 중 이번 고정 조건에서"):
            item = sections["conclusion"]+"\n\n"+sections["scope"]
        expanded.append(item)
        for prefix, addition in additions.items():
            if item.startswith(prefix):
                expanded += ["", "**관찰된 결과와 해석**", "", addition, ""]
        if item == "## 4. 정식 검정과 다중검정 보정":
            expanded += ["", sections["formal"], ""]
    body = expanded
    model_usage = ["### 이번 P2에서 실제 사용한 모델", "",
        "Encoder와 진단 head를 무작위 초기화부터 공통 진단 loss로 학습했다. CGCompass의 유전자 text prior는 고정 입력으로 사용했다. 전체 자료라는 표현은 모든 원본 세포·영역/DIV를 유지했다는 뜻이며, 모델 입력 유전자 수는 아래의 자원 제한 규격을 유지했다. Pseudobulk는 원본 모든 feature를 합산했다.", "",
        "| 모델 | 실제 사용한 encoder 부분 | 입력 유전자 / 세포 표현 |",
        "|---|---|---|",
        "| scNET | 유전자 PPI·cell graph의 상호 메시지 전달과 cell attention | 512 / 32차원 |",
        "| scGNN 2.0 | Feature encoder와 고정 cell graph의 GAT | 512 / 32차원 |",
        "| scGAE | 표준화 발현을 받는 두 graph-attention 층; 검증된 Torch 이식본 | 512 / 32차원 |",
        "| CGCompass | 고정 유전자 text prior·유전자 관계 GNN·Transformer CLS readout | 128+CLS / 64차원 |",
        "| GCN baseline | 같은 cell graph를 사용하는 2층 GCN | 512 / 32차원 |",
        "| MLP baseline | 발현을 입력하는 2층 MLP | 512 / 32차원 |",
        "| PCA50 reference | 질환 loss 학습 없이 전체 cohort의 발현을 투영한 참조 | 512 / 50차원 |", "",
        "학습에서는 훈련 donor/line×유형의 세포 최대8개 평균을 진단 head에 넣어 BCE+ranking을 계산했다. 이후 encoder를 고정해 모든 세포의 embedding을 추출하고, 유형별 훈련 donor/line 평균에 StandardScaler와 balanced L2 LogisticRegression(C=1)을 fit했다. 주 AUROC는 그 분할의 평가 donor/line에서 계산했다. 진단 head의 출력값 자체를 세포 embedding으로 쓰지 않았다.", ""]
    index = body.index("## 기본 모델 비교")
    body[index:index] = model_usage
    body += ["", "## 실행 환경과 추적", "",
        "| 역할 | 학습 서버의 Python 절대경로 |", "|---|---|",
        f"| 학습·신경망 추론 | `{PROJECT / '.envs/gnn/bin/python'}` |",
        f"| 수치 평가·그림·보고서 | `{PROJECT / '.envs/analysis/bin/python'}` |",
        f"| Pseudobulk NB·정식 검정 | `{PROJECT / '.envs/stats/bin/python'}` |", "",
        "모든 학습형 실행은 3,000 update×3 seed다. 실행 장치는 CPU·CUDA가 섞여 있으므로 시간으로 구조 효율을 순위화하지 않는다. 최종 embedding과 입력 교란 callback은 CPU 경로로 맞췄다. Perez scGNN 한 조건의 추론 복구는 위 기록을 따른다.", "",
        "[해석에 사용한 원표 값과 checksum](tables/result_interpretations.json)"]
    text(output / "report.md", "\n".join(body))
    write_json(output / "progress.json", {"status": "complete", "stage": "report_written", "dataset": dataset})
    return output / "report.md"


def preserve_document(path):
    path = Path(path)
    backup = PROJECT / "Common/provenance/p2_full_followup_20261112/documents_before_publication" / path.relative_to(PROJECT)
    if path.exists() and not backup.exists():
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup)


def localize_report_images(value, document):
    """Export real relative image files for workspace Markdown previews.

    Bare '/data1/...' links can be interpreted relative to the workspace by
    VS Code, and source figures may resolve through symlinks outside it.
    Run this after combining/rebasing report sections, per destination.
    """
    document = Path(document)
    exports = []

    def replace(match):
        alt, target = match.groups()
        if target.startswith(("http://", "https://", "data:")):
            return match.group(0)
        source = Path(target) if Path(target).is_absolute() else document.parent / target
        if not source.is_file():
            raise FileNotFoundError(f"Report image is missing: {source}")
        dataset = source.parent.parent.name
        if dataset not in {"velmeshev", "perez"}:
            dataset = next((name for name in ("velmeshev", "perez") if source.name.startswith(name+"_")), "reference")
        track = "p1_reference" if "P1" in source.parts else "full_cohort"
        destination = document.parent / "figures" / track / dataset / source.name
        # Already-local physical images remain stable when this helper is
        # applied twice to an existing published document.
        if source.resolve().is_relative_to(document.parent.resolve()) and not source.is_symlink():
            destination = source
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.parent.resolve().is_relative_to(document.parent.resolve()):
                raise ValueError(f"Preview export escapes report folder: {destination}")
            if destination.is_symlink() or not destination.exists() or sha256_file(destination) != sha256_file(source):
                temporary = destination.with_name(destination.name+f".{time.time_ns()}.tmp")
                try:
                    shutil.copy2(source, temporary)
                    if sha256_file(temporary) != sha256_file(source):
                        raise ValueError("Preview image copy differs from its scientific source")
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
        relative = destination.relative_to(document.parent).as_posix()
        exports.append({"report": str(document), "source": str(source), "destination": str(destination),
                        "target": relative, "sha256": sha256_file(destination)})
        return f"![{alt}]({relative})"

    return re.sub(r"!\[([^\]]*)\]\(([^)\n]+)\)", replace, value), exports


def publish_navigation(reports):
    marker = "<!-- p2-full-followup-20261112-current -->"
    line = ("> **P2 전체 자료 재분석과 후속 검증 완료.** Velmeshev는 ACC·PFC 전체 99,634세포·31 donor·17유형, "
            "Perez는 50·100·150 DIV 전체 97,412세포·6 line·11유형을 표현에 보존했다. "
            "표적 발현 방향·질환 marker와 signed perturbation·표현 분해·사전 검정/BH-FDR 결과와 그림을 갱신했다. "
            f"[Velmeshev 보고서]({reports['velmeshev']}) · [Perez 보고서]({reports['perez']}) · "
            f"[독립 검증]({EXTRA / 'report/validation.json'}).")
    paths = [PROJECT / name for name in ("README.md", "GNN_pilot/README.md", "GNN_pilot/P2/README.md",
        "GNN_pilot/P2/results/README.md", "GNN_pilot/P2/results/extra_exp/README.md", "Common/data/README.md",
        "GNN_pilot/docs/p2_diagnosis_loss.md", "GNN_pilot/docs/p2_perez_all_div_20261112.md")]
    paths += list((PROJECT / "Common/handoffs").glob("*.md"))
    changed = []
    for path in paths:
        if not path.exists():
            continue
        value = path.read_text()
        if marker not in value:
            continue
        preserve_document(path)
        value = re.sub(re.escape(marker)+r"\n>[^\n]*", lambda _: marker+"\n"+line, value, count=1)
        text(path, value)
        changed.append(path)
    return changed


def historical_p1_section():
    prior = PROJECT / "Common/provenance/p2_full_followup_20261112/documents_before/Common/reports/gnn_execution_20261111/run_20261111/summary/report.md"
    lines = prior.read_text().splitlines() if prior.exists() else []
    rows = [line for line in lines if line.startswith("| P1 |")]
    p1 = PROJECT / "GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/run_20261111/summary"
    body = ["# GNN 분석 · 기존 P1과 전체 자료 P2", "", "## P1 · 이전 실행 보존", "",
        "P1은 Velmeshev PFC 12,608세포·Perez 150 DIV 10,148세포의 이전 실행이다. 수치·가중치·그림은 유지했다. 아래 전체 자료 P2와 cohort가 다르므로 loss만 바꾼 직접 비교로 해석하지 않는다.", "",
        f"[P1 보고서]({p1 / 'report.md'}) · [P1 UMAP 설정]({p1 / 'umap.md'})", ""]
    if rows:
        body += ["| pipeline | dataset | model_label | status | complete_seeds | macro_auroc | knn_purity_k30 |",
                 "|---|---|---|---|---|---|---|", *rows, ""]
    body += [f"![P1 Velmeshev]({p1 / 'figures/umap/velmeshev_seven_model_umap.png'})", "",
             f"![P1 Perez]({p1 / 'figures/umap/perez_seven_model_umap.png'})", ""]
    return "\n".join(body)


def publish(protocol_path, output):
    protocol, _ = load_protocol(protocol_path)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for dataset in ("velmeshev", "perez"):
        records = sources(protocol, dataset)
        reports[dataset] = dataset_document(protocol, dataset, records, output / dataset)
    # Independent read-only numerical/source audit is required before replacing
    # the user's currently open reports. Its implementation is a separate tool.
    import importlib.util
    spec = importlib.util.spec_from_file_location("_p2_full_final_audit", PROJECT / "Common/scripts/121_verify_p2_full_followup.py")
    audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)
    validation = audit.verify(protocol_path)
    if validation.get("status") != "passed":
        raise ValueError("Full P2 final audit failed")
    paths = [PROJECT / "GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261111/summary/report.md",
             PROJECT / "Common/reports/gnn_execution_20261111/run_20261111/summary/report.md"]
    date = dt.datetime.now(ZoneInfo("Asia/Seoul")).date().isoformat()
    combined = ["# P2 · 전체 Velmeshev와 Perez 모델 비교", "", f"학습 서버 · 완료일 {date} KST", "",
                "**P2의 두 자료를 모두 전체 singlet 범위로 다시 분석했다.** Velmeshev는 ACC·PFC99,634세포·31donor·17유형, Perez는50·100·150DIV97,412세포·6line·11유형 표현을 보존했다. P1은 이전 범위의 실행으로 유지했다.", "",
                f"[Velmeshev 상세 보고서]({reports['velmeshev']}) · [Perez 상세 보고서]({reports['perez']})", ""]
    for dataset, report in reports.items():
        value = report.read_text(); value = re.sub(r"(?m)^(#{1,5}) ", lambda m: m.group(1)+"# ", value)
        value = re.sub(r"\]\(([^)]+)\)", lambda m: "]("+str(report.parent / m.group(1))+")" if not m.group(1).startswith(("/", "http", "#")) else m.group(0), value)
        combined.extend([value, ""])
    image_exports = []
    for path in paths:
        preserve_document(path)
        value = "\n".join(combined)
        if path == paths[1]:
            value = historical_p1_section()+"\n"+re.sub(r"(?m)^# ", "## ", value, count=1)
        value, assets = localize_report_images(value, path)
        text(path, value)
        image_exports.extend(assets)
    secondary = PROJECT / "Common/reports/gnn_execution_20261111/run_20261111/summary/marker_perturbation_confounders_report.md"
    preserve_document(secondary)
    text(secondary, "\n".join(["# P2 · 표적 발현·입력 변화·표현 분해·검정", "",
        "현재 결과는 두 데이터셋 모두 전체 singlet 범위다. 원래 cell-type marker C3와 새 질환-marker C3′를 구분하고, signed 투영과 대조 대비 차이를 함께 확인한다.", "",
        *[f"- [{dataset} 보고서]({report})" for dataset, report in reports.items()], "",
        f"[통합 보고서]({paths[0]}) · [사전 고정 설정]({Path(protocol_path).resolve()})"]))
    umap = paths[0].parent / "umap.md"
    preserve_document(umap)
    umap_value = "\n".join(["# P2 전체 자료 UMAP", "", *[f"## {dataset}\n\n![전체 세포]({report.parent / 'figures/UMAP_all.png'})\n\n![평가 그룹]({report.parent / 'figures/UMAP_heldout.png'})\n\n[해석·좌표]({report})\n" for dataset, report in reports.items()]])
    umap_value, assets = localize_report_images(umap_value, umap)
    text(umap, umap_value)
    image_exports.extend(assets)
    technical = paths[0].parent / "technical_details.md"
    preserve_document(technical)
    text(technical, "\n".join(["# P2 전체 자료 · 환경과 실행 계약", "", "학습 서버 · 학습/평가/통계 환경은 `.envs/gnn`, `.envs/analysis`, `.envs/stats`다. 실행별 source hash·장치·재개·정규화 통계를 원래 manifest에 보존한다.", "",
        f"[고정 설정]({Path(protocol_path).resolve()}) · [검증]({output / 'validation.json'})", "", *[f"- [{dataset} 실제 범위·학습·추가 분석]({report})" for dataset, report in reports.items()]]))
    published = paths+[secondary, umap, technical]+publish_navigation(reports)
    missing = [link for path in list(reports.values())+published for link in links_valid(path)]
    if missing:
        raise ValueError(f"Missing report links: {missing[:5]}")
    result = {"status": "complete", "datasets": list(reports), "validation": validation,
              "published_documents": [{"path": str(path), "sha256": sha256_file(path)} for path in published],
              "dataset_reports": {key: str(value) for key, value in reports.items()}, "missing_links": [],
              "published_image_assets": image_exports,
              "report_source_sha256": {str(path.relative_to(PROJECT)): sha256_file(path) for path in
                  (Path(__file__), PROJECT / "Common/src/asd_ndd/gnn_benchmark/p2_full_result_interpretation.py",
                   PROJECT / "Common/scripts/120_render_p2_full_followup.py", PROJECT / "Common/scripts/121_verify_p2_full_followup.py")},
              "protocol_sha256": protocol["protocol_sha256"], "finished_at_unix": time.time()}
    write_json(output / "completion.json", result)
    write_json(PROJECT / "Common/reports/p2_full_followup_20261112/publication_owner.json", {"status": "complete", "owner": protocol["protocol_id"], "datasets": list(reports)})
    return result
