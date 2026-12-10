"""Render report overviews from completed, immutable benchmark summaries.

This module reads saved summary means/seed SD and PCA completion values. It
does not load cell embeddings, fit a model, or estimate a new uncertainty.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
VERSIONS = {"P1": "p1_native_loss_v1", "P2": "p2_diagnosis_loss_v1"}
MODELS = ("scnet", "scgnn", "scgae", "cgc", "gcn", "mlp", "pca50")
LABELS = ("scNET", "scGNN 2.0", "scGAE", "CGCompass", "GCN", "MLP", "PCA50")
DATASETS = {"velmeshev": "Velmeshev singlets", "perez": "Perez singlets"}
COLORS = ("#326D9E",) * 4 + ("#818995",) * 2 + ("#B8882F",)
PROVENANCE = ROOT / "Common/provenance/gnn_main_report_refresh_20261112"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_inputs(pipeline: str, run_id: str) -> tuple[Path, dict, dict]:
    """Validate completed stored rows and retain their exact numeric values."""
    pipeline = pipeline.upper()
    if pipeline not in VERSIONS:
        raise ValueError(f"Unknown pipeline {pipeline!r}; choose P1 or P2.")
    summary = (ROOT / f"GNN_pilot/{pipeline}/results/benchmarks"
               / VERSIONS[pipeline] / run_id / "summary")
    table_path = summary / "tables/model_comparison.tsv"
    table = pd.read_csv(table_path, sep="\t")
    needed = {"pipeline", "dataset", "model", "status", "complete_seeds",
              "expected_seeds", "complete_jobs", "expected_jobs", "macro_auroc",
              "observed_seed_mean_auroc", "seed_auroc_sd",
              "macro_balanced_accuracy", "knn_purity_k30"}
    if missing := needed - set(table):
        raise ValueError(f"Missing saved summary fields: {sorted(missing)}")
    if table.duplicated(["dataset", "model"]).any():
        raise ValueError("Duplicate dataset/model summary rows.")
    source_hashes = {str(table_path): _sha256(table_path)}
    datasets = {}
    for dataset in DATASETS:
        part = table.loc[table.dataset.eq(dataset)]
        if set(part.model) != set(MODELS[:-1]) or len(part) != 6:
            raise ValueError(f"Expected six completed neural models for {dataset}.")
        rows = []
        for model in MODELS[:-1]:
            saved = part.loc[part.model.eq(model)].iloc[0]
            if (saved.pipeline != pipeline or saved.status != "complete"
                    or int(saved.complete_seeds) != 3 or int(saved.expected_seeds) != 3
                    or int(saved.complete_jobs) != int(saved.expected_jobs)):
                raise ValueError(f"Incomplete or inconsistent {pipeline}/{dataset}/{model}.")
            if not np.isclose(saved.macro_auroc, saved.observed_seed_mean_auroc,
                              rtol=0, atol=1e-12):
                raise ValueError("Stored macro AUROC differs from stored seed mean.")
            row = {"model": model, "auroc": float(saved.macro_auroc),
                   "auroc_seed_sd": float(saved.seed_auroc_sd),
                   "balanced_accuracy": float(saved.macro_balanced_accuracy),
                   "knn_purity_k30": float(saved.knn_purity_k30),
                   "training_seeds": 3, "reference_kind": "three_training_seeds",
                   "completed_jobs": int(saved.complete_jobs),
                   "source": str(table_path)}
            rows.append(row)
        pca_path = (ROOT / "Common/reports/gnn_benchmark/pca50" / run_id
                    / dataset / "completion.json")
        completion = json.loads(pca_path.read_text())
        pca = completion["evaluation"]
        if (completion["status"] != "complete" or pca["model"] != "pca50"
                or pca["dataset"] != dataset):
            raise ValueError(f"PCA reference is not complete for {dataset}.")
        source_hashes[str(pca_path)] = _sha256(pca_path)
        rows.append({"model": "pca50", "auroc": float(pca["macro_auroc"]),
                     "auroc_seed_sd": None,
                     "balanced_accuracy": float(pca["macro_balanced_accuracy"]),
                     "knn_purity_k30": float(pca["knn_purity_k30"]),
                     "training_seeds": None, "reference_kind": "one_fixed_reference",
                     "source_seed": int(pca["seed"]), "cells": int(pca["cells"]),
                     "splits": int(pca["splits"]),
                     "fitting_scope": pca["fitting_scope"], "source": str(pca_path)})
        for row in rows:
            for key in ("auroc", "balanced_accuracy", "knn_purity_k30"):
                if not np.isfinite(row[key]) or not 0 <= row[key] <= 1:
                    raise ValueError(f"Invalid saved {key}: {row}")
            if row["auroc_seed_sd"] is not None and (
                    not np.isfinite(row["auroc_seed_sd"]) or row["auroc_seed_sd"] < 0):
                raise ValueError(f"Invalid stored seed SD: {row}")
        datasets[dataset] = rows
    return summary, datasets, source_hashes


def render_overview_figures(pipeline: str, run_id: str = "run_20261111") -> list[Path]:
    """Write two dataset overviews (PNG + PDF), returning their four paths.

    AUROC uses the stored mean and sample SD across three training seeds.
    Purity uses its stored mean alone. PCA has no training-seed error bar.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    pipeline = pipeline.upper()
    summary, datasets, source_hashes = _read_inputs(pipeline, run_id)
    output = summary / "figures"
    output.mkdir(parents=True, exist_ok=True)
    generated = []
    records = {}
    for dataset, rows in datasets.items():
        x = np.arange(len(rows))
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8))
        fig.subplots_adjust(left=.07, right=.985, bottom=.29, top=.78, wspace=.22)
        for column, (key, ylabel, title) in enumerate([
                ("auroc", "Donor diagnosis AUROC", "Disease prediction"),
                ("knn_purity_k30", "Cross-donor / line kNN purity (k=30)",
                 "Cell-type preservation")]):
            ax = axes[column]
            values = np.array([row[key] for row in rows])
            ax.bar(x, values, width=.65, color=COLORS, edgecolor="white", linewidth=.6)
            if key == "auroc":
                sd = np.array([row["auroc_seed_sd"] for row in rows[:-1]])
                ax.errorbar(x[:-1], values[:-1], yerr=sd, fmt="none", color="#263442",
                            capsize=3, elinewidth=1.2, capthick=1.2)
                ax.axhline(.5, color="#A9ADB3", linestyle="--", linewidth=.8, zorder=0)
            else:
                sd = np.zeros(6)
            for i, value in enumerate(values):
                padding = sd[i] if key == "auroc" and i < 6 else 0
                ax.text(i, value + padding + .022, f"{value:.3f}",
                        ha="center", va="bottom", fontsize=9, color="#24313E")
            ax.set_ylim(0, 1.12)
            ax.set_yticks(np.arange(0, 1.01, .2))
            ax.set_xticks(x, LABELS, rotation=25, ha="right", fontsize=10)
            ax.set_ylabel(ylabel, fontsize=11)
            ax.set_title(title, fontsize=13, pad=12)
            ax.tick_params(axis="y", labelsize=10, labelleft=True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#E8EBEE", linewidth=.6)
            ax.set_axisbelow(True)
            for separator in (3.5, 5.5):
                ax.axvline(separator, color="#CDD2D7", linewidth=.8, linestyle=":")
        fig.suptitle(f"{pipeline} | {DATASETS[dataset]}", fontsize=16, y=.965)
        fig.legend(handles=[Patch(facecolor=COLORS[0], label="Four candidate GNNs"),
                            Patch(facecolor=COLORS[4], label="GCN / MLP baselines"),
                            Patch(facecolor=COLORS[6], label="PCA50 fixed reference")],
                   loc="upper center", bbox_to_anchor=(.5, .91), ncol=3,
                   frameon=False, fontsize=10)
        fig.text(.07, .105,
                 "AUROC bars: mean +/- sample SD across 3 training seeds; "
                 "these are not the earlier conditional donor-bootstrap CIs.", fontsize=9)
        fig.text(.07, .065,
                 "PCA50: one fixed reference, no seed SD. kNN: saved cross-group mean; "
                 "uncertainty is not estimated.", fontsize=9)
        fig.text(.07, .025,
                 "Full-cohort expression is transductive; diagnosis labels are held "
                 "out by donor / line.", fontsize=9, color="#59636E")
        paths = [output / f"{dataset}_model_overview.{extension}"
                 for extension in ("png", "pdf")]
        for path in paths:
            fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        if not paths[1].read_bytes().startswith(b"%PDF-"):
            raise ValueError(f"Invalid PDF output {paths[1]}")
        generated.extend(paths)
        records[dataset] = {"stored_values_plotted": rows,
                            "auroc_error_bars": "stored_sample_sd_across_three_training_seeds",
                            "pca_seed_sd": None,
                            "knn_error_bars": "none_no_uncertainty_estimated",
                            "figure_sha256": {str(p): _sha256(p) for p in paths},
                            "pdf_header_valid": True,
                            "view_image_checked": False}
    for path, digest in source_hashes.items():
        if _sha256(Path(path)) != digest:
            raise ValueError(f"Source changed during rendering: {path}")
    PROVENANCE.mkdir(parents=True, exist_ok=True)
    proof_path = PROVENANCE / "figure_validation.json"
    proof = json.loads(proof_path.read_text()) if proof_path.exists() else {"pipelines": {}}
    proof.update({"status": "rendered_visual_review_pending", "run_id": run_id,
                  "module_path": str(Path(__file__).resolve()),
                  "module_sha256": _sha256(Path(__file__)),
                  "model_order": list(MODELS), "model_training_performed": False,
                  "statistics_recomputed": False})
    proof["pipelines"][pipeline] = {"inputs_sha256": source_hashes,
                                     "input_files_unchanged": True,
                                     "datasets": records}
    proof_path.write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n")
    return generated
