"""Describe completed full-master v0 results without reopening cell-level data.

This is an offline CPU analysis of small, saved prediction/history tables. It
neither fits a model nor recalibrates probabilities, changes decision rules, or
reads the master H5AD, prepared cell metadata/readouts, or full-cell embeddings.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, cohen_kappa_score,
    confusion_matrix, f1_score, precision_recall_curve,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)


HERE = Path(__file__).resolve().parents[1]
COLORS = ["#008895", "#4267B2", "#D99000"]
SOURCE_COLOR = "#333840"
COUNT_UNIT = "canonical/source donor groups; independent-person identity across studies unverified"


def _json(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _table(frame, path):
    frame.to_csv(path, sep="\t", index=False, na_rep="NA")
    return str(Path(path).resolve())


def _save_figure(fig, path):
    paths = []
    for extension in ("png", "pdf"):
        destination = path.with_suffix("." + extension)
        fig.savefig(destination, dpi=190, bbox_inches="tight", facecolor="white")
        paths.append(str(destination.resolve()))
    plt.close(fig)
    return paths


def _metric_rows(cm, labels, aucs, *, method, seed, aps=None):
    cm = np.asarray(cm, dtype=np.int64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    correct = np.diag(cm)
    precision = np.divide(correct, predicted, out=np.zeros(len(labels), float), where=predicted > 0)
    recall = np.divide(correct, support, out=np.zeros(len(labels), float), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(labels), float), where=(precision + recall) > 0)
    return [{"method": method, "seed": seed, "class_index": index,
             "class_label": label, "support": int(support[index]),
             "predicted_groups": int(predicted[index]), "correct_groups": int(correct[index]),
             "precision": float(precision[index]), "recall": float(recall[index]),
             "f1": float(f1[index]), "ovr_auroc": float(aucs[str(index)]),
             "average_precision": float(aps[index]) if aps is not None else np.nan,
             "ovr_positive_prevalence": float(support[index] / support.sum()),
             "count_unit": COUNT_UNIT}
            for index, label in enumerate(labels)]


def _verify_predictions(predictions, groups, stored, labels):
    """Recalculate evaluation metrics and equal-context aggregation exactly."""
    n_classes = len(labels)
    probability_columns = [f"probability_{index}" for index in range(n_classes)]
    if predictions.donor_id.duplicated().any():
        raise ValueError("saved donor predictions must contain one row per donor group")
    probabilities = predictions[probability_columns].to_numpy(float)
    truth = predictions.class_index.to_numpy(int)
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5, rtol=0)):
        raise ValueError("saved original class probabilities are not valid")
    predicted = probabilities.argmax(axis=1)
    cm = confusion_matrix(truth, predicted, labels=np.arange(n_classes))
    if not np.array_equal(cm, np.asarray(stored["confusion_matrix"])):
        raise ValueError("saved donor probabilities do not reproduce the stored confusion matrix")
    aucs = {str(i): float(roc_auc_score(truth == i, probabilities[:, i])) for i in range(n_classes)}
    aps = [float(average_precision_score(truth == i, probabilities[:, i])) for i in range(n_classes)]
    if not np.isfinite(aps).all():
        raise ValueError("average precision must be finite for every supported class")
    nll = -np.log(np.clip(probabilities[np.arange(len(truth)), truth], 1e-12, 1))
    recalculated = {
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=np.arange(n_classes), average="macro", zero_division=0)),
        "auroc_ovr_macro": float(np.mean(list(aucs.values()))),
        "macro_donor_class_ce": float(np.mean([nll[truth == i].mean() for i in range(n_classes)])),
    }
    errors = {key: abs(value - float(stored[key])) for key, value in recalculated.items()}
    errors.update({f"auroc_class_{i}": abs(aucs[str(i)] - float(stored["auroc_ovr_by_class"][str(i)]))
                   for i in range(n_classes)})
    if max(errors.values()) > 1e-9:
        raise ValueError(f"recalculated metrics differ from saved metrics: {errors}")
    per_class = precision_recall_fscore_support(truth, predicted, labels=np.arange(n_classes), zero_division=0)
    if not np.array_equal(per_class[3], cm.sum(axis=1)):
        raise ValueError("class support mismatch")
    for i in range(n_classes):
        if int(stored["donor_counts_by_class"][str(i)]) != int((truth == i).sum()):
            raise ValueError("saved donor/class support mismatch")
    aggregate = groups.groupby("donor_id", sort=False)[probability_columns].mean().reindex(predictions.donor_id)
    aggregate_error = float(np.abs(aggregate.to_numpy() - probabilities).max())
    if aggregate.isna().any().any() or aggregate_error > 1e-8:
        raise ValueError("saved donor probabilities are not the equal mean of saved context probabilities")
    if (groups.groupby("donor_id").class_index.nunique() != 1).any():
        raise ValueError("same donor group has multiple true labels")
    group_truth = groups.groupby("donor_id").class_index.first().reindex(predictions.donor_id).to_numpy(int)
    if not np.array_equal(group_truth, truth):
        raise ValueError("group and donor diagnosis mismatch")
    sizes = groups.groupby("donor_id").agg(evaluated_groups=("class_index", "size"), evaluated_cells=("cells", "sum"))
    for key in ("evaluated_groups", "evaluated_cells"):
        if not np.array_equal(sizes[key].reindex(predictions.donor_id).to_numpy(int), predictions[key].to_numpy(int)):
            raise ValueError(f"saved {key} disagrees with context-level accounting")
    return probabilities, truth, predicted, cm, aucs, aps, recalculated, {
        "passed": True, "maximum_metric_absolute_error": max(errors.values()),
        "maximum_equal_context_probability_error": aggregate_error,
        "saved_count_accounting_matches": True,
        "probability_sum_maximum_absolute_error": float(np.abs(probabilities.sum(1) - 1).max()),
    }


def _control_diagnostics(probabilities, truth, seed, control_index):
    """Describe raw saved probabilities; no threshold fitting or recalibration."""
    p_control = probabilities[:, control_index]
    is_control = truth == control_index
    disease_indices = [i for i in range(probabilities.shape[1]) if i != control_index]
    p_max_disease = probabilities[:, disease_indices].max(axis=1)
    predicted = probabilities.argmax(axis=1)
    bin_index = np.minimum((p_control * 10).astype(int), 9)
    calibration = []
    for index in range(10):
        select = bin_index == index
        count = int(select.sum())
        calibration.append({"seed": seed, "bin_index": index,
                            "probability_lower": index / 10, "probability_upper": (index + 1) / 10,
                            "groups": count,
                            "mean_predicted_control_probability": float(p_control[select].mean()) if count else np.nan,
                            "observed_control_fraction": float(is_control[select].mean()) if count else np.nan})
    ece = sum(row["groups"] / len(truth) * abs(row["mean_predicted_control_probability"] - row["observed_control_fraction"])
              for row in calibration if row["groups"])
    facts = {"seed": seed, "test_groups": len(truth), "true_control_groups": int(is_control.sum()),
             "true_other_groups": int((~is_control).sum()),
             "observed_control_prevalence": float(is_control.mean()),
             "predicted_control_groups_original_14_class_argmax": int((predicted == control_index).sum()),
             "correct_control_groups": int(((predicted == control_index) & is_control).sum()),
             "control_recall_original_14_class_argmax": float((predicted[is_control] == control_index).mean()),
             "control_ovr_auroc": float(roc_auc_score(is_control, p_control)),
             "control_average_precision": float(average_precision_score(is_control, p_control)),
             "control_brier_score_ovr": float(np.mean((p_control - is_control) ** 2)),
             "control_ece_fixed_10_bins_descriptive": float(ece),
             "all_groups_mean_control_probability": float(p_control.mean()),
             "true_control_mean_control_probability": float(p_control[is_control].mean()),
             "true_other_mean_control_probability": float(p_control[~is_control].mean()),
             "all_groups_max_control_probability": float(p_control.max()),
             "true_control_mean_max_other_class_probability": float(p_max_disease[is_control].mean()),
             "true_control_mean_argmax_margin_control_minus_max_other": float((p_control - p_max_disease)[is_control].mean()),
             "threshold_fitted": False, "probabilities_recalibrated": False}
    for prefix, values in (("true_control_probability", p_control[is_control]),
                           ("true_other_probability", p_control[~is_control]),
                           ("true_control_margin", (p_control - p_max_disease)[is_control])):
        for quantile in (0, 25, 50, 75, 100):
            facts[f"{prefix}_q{quantile:02}"] = float(np.percentile(values, quantile))
    return facts, calibration, p_control, p_max_disease


def _plot_confusion(cm, labels, output):
    normalized = cm / cm.sum(axis=1, keepdims=True)
    tick_labels = [f"{name} (n={int(n)})" for name, n in zip(labels, cm.sum(1))]
    fig, ax = plt.subplots(figsize=(12.7, 10.2))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, fraction=.038, pad=.025, label="Fraction within recorded diagnosis")
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)), xticklabels=labels,
           yticklabels=tick_labels, xlabel="Predicted diagnosis: original 14-class argmax",
           ylabel="Recorded diagnosis (canonical/source donor groups)",
           title="Primary seed 20261126 | held-out donor-group confusion\nRow fractions with original counts in parentheses")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for (row, col), value in np.ndenumerate(cm):
        if value:
            ax.text(col, row, f"{normalized[row,col]:.0%}\n({value})", ha="center", va="center",
                    fontsize=8.5, color="white" if normalized[row,col] > .5 else "#182B3B")
    fig.tight_layout()
    return _save_figure(fig, output / "fig01_primary_confusion_normalized")


def _plot_per_class(frame, labels, seeds, output):
    fig, axes = plt.subplots(2, 2, figsize=(17.4, 10.0), sharex=True, sharey=True)
    metric_specs = [("ovr_auroc", "One-vs-rest AUROC"), ("recall", "Recall: original 14-class argmax"),
                    ("f1", "F1: original 14-class argmax"), ("average_precision", "One-vs-rest average precision")]
    support = frame.query("method == 'v0' and seed == @seeds[0]").sort_values("class_index").support.to_numpy()
    for ax, (metric, title) in zip(axes.flat, metric_specs):
        for index, seed in enumerate(seeds):
            current = frame[(frame.method == "v0") & (frame.seed == seed)].sort_values("class_index")
            ax.scatter(np.arange(len(labels)) + (index-1)*.13, current[metric], color=COLORS[index],
                       marker=("o", "s", "^")[index], s=34, zorder=3)
        baseline = frame[frame.method == "source_only"].sort_values("class_index")
        if metric != "average_precision":
            ax.scatter(np.arange(len(labels)) + .25, baseline[metric], marker="D", color=SOURCE_COLOR, s=26, zorder=3)
        else:
            ax.plot(np.arange(len(labels)), support / support.sum(), color="#A8A8A8", ls=":", lw=1.5,
                    label="Class prevalence")
            ax.text(.02, .04, "Source-only AP unavailable: raw baseline probabilities were not saved",
                    transform=ax.transAxes, fontsize=8.2, color="#555555")
        if metric == "ovr_auroc":
            ax.axhline(.5, color="#888888", ls="--", lw=.8)
        ax.set(title=title, ylim=(-.035, 1.055), yticks=np.linspace(0, 1, 6),
               xticks=np.arange(len(labels)), xticklabels=[f"{name}\nn={n}" for name,n in zip(labels,support)])
        ax.grid(axis="y", alpha=.22)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    handles = [Line2D([], [], linestyle="", marker=marker, color=COLORS[i], label=f"v0 seed {seed}")
               for i,(seed,marker) in enumerate(zip(seeds,("o","s","^")))]
    handles += [Line2D([], [], linestyle="", marker="D", color=SOURCE_COLOR, label="Source-only baseline (same split)"),
                Line2D([], [], linestyle=":", color="#A8A8A8", label="Class prevalence (AP reference)")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle("Per-diagnosis performance | same 185 held-out donor groups across seeds", fontsize=15)
    fig.tight_layout(rect=(0,.07,1,.96), h_pad=2.6)
    return _save_figure(fig, output / "fig02_per_class_metrics")


def _plot_baseline(summary, seeds, output):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.1))
    specifications = [("macro_ovr_auroc", "Macro one-vs-rest AUROC"),
                      ("balanced_accuracy", "Balanced accuracy"), ("macro_f1", "Macro F1")]
    selected = pd.concat([summary[summary.method == "v0"], summary[summary.method == "source_only"]], ignore_index=True)
    for ax, (metric, label) in zip(axes, specifications):
        values = selected[metric].to_numpy(float)
        bars = ax.bar(np.arange(4), values, color=COLORS + [SOURCE_COLOR], width=.66)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value+.015, f"{value:.3f}", ha="center", fontsize=10)
        ax.set(title=label, ylim=(0,1.04), xticks=np.arange(4),
               xticklabels=[f"v0\n{seed}" for seed in seeds]+["Source\nonly"])
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("v0 vs source-only baseline | identical held-out donor-group split", fontsize=15)
    fig.text(.5,.018,"The source-only classifier uses source-dataset proportions; seeds are optimization repeats, not independent cohorts.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=(0,.055,1,.93))
    return _save_figure(fig, output / "fig03_model_vs_source_baseline")


def _plot_control(primary, calibration, seeds, output):
    p_control, p_max_disease, is_control = primary
    fig, axes = plt.subplots(2, 2, figsize=(13.3, 10.4))
    ax = axes[0,0]
    bins = np.linspace(0, max(.35, np.max(p_control) * 1.1), 17)
    ax.hist(p_control[is_control], bins=bins, alpha=.65, color=COLORS[0], label=f"Recorded Control (n={is_control.sum()})")
    ax.hist(p_control[~is_control], bins=bins, alpha=.50, color=COLORS[2], label=f"Recorded other diagnosis (n={(~is_control).sum()})")
    ax.set(xlabel="Raw P(Control), before any recalibration", ylabel="Donor groups",
           title="A. Control scores overlap between recorded groups")
    ax.legend(fontsize=9)
    ax = axes[0,1]
    for select, color, label, marker in ((is_control,COLORS[0],"Recorded Control","o"),
                                        (~is_control,COLORS[2],"Recorded other diagnosis","^")):
        ax.scatter(p_control[select], p_max_disease[select], color=color, alpha=.64, s=28,
                   label=label, marker=marker, edgecolors="none")
    ax.plot([0,1],[0,1],ls="--",color="#555555",lw=1)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="P(Control)",ylabel="Largest probability among 13 other classes",
           title="B. Every donor has a higher-scoring disease class")
    ax.text(.04,.93,"Above diagonal: original argmax selects another class",transform=ax.transAxes,fontsize=8.5)
    ax = axes[1,0]
    margins = p_control - p_max_disease
    bins = np.linspace(min(-1, margins.min()), max(.1,margins.max()), 23)
    ax.hist(margins[is_control], bins=bins, alpha=.65, color=COLORS[0], label="Recorded Control")
    ax.hist(margins[~is_control], bins=bins, alpha=.50, color=COLORS[2], label="Recorded other diagnosis")
    ax.axvline(0,color="#555555",ls="--",lw=1)
    ax.set(xlabel="P(Control) - max P(other single class)",ylabel="Donor groups",
           title="C. All original decision margins are negative")
    ax = axes[1,1]
    ax.plot([0,1],[0,1],ls="--",color="#888888",lw=1,label="Perfect calibration")
    for i,seed in enumerate(seeds):
        frame=calibration[(calibration.seed==seed)&(calibration.groups>0)]
        ax.plot(frame.mean_predicted_control_probability,frame.observed_control_fraction,
                marker=("o","s","^")[i],color=COLORS[i],label=str(seed))
        if i==0:
            for row in frame.itertuples():
                ax.annotate(f"n={row.groups}",(row.mean_predicted_control_probability,row.observed_control_fraction),
                            xytext=(7,-14 if row.observed_control_fraction>.9 else 6),
                            textcoords="offset points",fontsize=8)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted P(Control) in fixed probability bin",
           ylabel="Observed Control fraction in bin",title="D. Descriptive calibration: no probability adjustment")
    ax.legend(fontsize=8,loc="lower right")
    fig.suptitle("Control diagnostics | primary seed 20261126 (A-C), three seeds (D)",fontsize=15)
    fig.text(.5,.015,"Original 14-way probabilities and argmax are retained. Bin curves on this test split are descriptive; no threshold or calibration was fitted.",
             ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.95),h_pad=2.3)
    return _save_figure(fig, output / "fig04_control_diagnostics")


def _plot_losses(histories, runs, seeds, output, window):
    fig, axes = plt.subplots(2,len(seeds),figsize=(15.5,7.8),sharex=True,sharey="row")
    for column,seed in enumerate(seeds):
        history=histories[seed]
        for row,(key,label,multiplier) in enumerate((("classification_loss","Classification CE",1),
                                                    ("contrastive_loss","Weighted donor SupCon (0.1 x loss)",.1))):
            ax=axes[row,column]
            raw=history[key]*multiplier
            smooth=raw.rolling(window,min_periods=1).mean()
            ax.plot(history["update"],raw,color=COLORS[column],alpha=.13,lw=.6)
            ax.plot(history["update"],smooth,color=COLORS[column],lw=1.8)
            ax.axvline(runs[seed]["best_update"],color="#333333",ls="--",lw=1)
            ax.grid(alpha=.18)
            if column==0:ax.set_ylabel(label)
            if row==0:ax.set_title(f"Seed {seed}\nSelected update {runs[seed]['best_update']}")
            else:ax.set_xlabel("Optimizer updates")
    fig.suptitle(f"Disease-stage learning | raw minibatch loss and trailing {window}-update mean",fontsize=15)
    fig.text(.5,.02,"Dashed line: checkpoint chosen by validation CE. Training minibatch losses are not held-out performance estimates.",
             ha="center",fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.94))
    return _save_figure(fig, output / "fig05_training_losses")


def _plot_support(support, labels, output):
    selected=support.set_index("class_label").loc[labels].reset_index()
    fig,axes=plt.subplots(1,2,figsize=(15.0,7.4),gridspec_kw={"width_ratios":[1.3,1]})
    counts=selected[["train_donors","val_donors","test_donors"]].to_numpy(int)
    im=axes[0].imshow(np.log1p(counts),cmap="Blues",aspect="auto")
    for (r,c),value in np.ndenumerate(counts):
        axes[0].text(c,r,str(value),ha="center",va="center",color="white" if value>=50 else "#17324D",fontsize=11)
    axes[0].set(xticks=np.arange(3),xticklabels=["Train","Validation","Test"],
                yticks=np.arange(len(labels)),yticklabels=labels,title="Group support by prespecified split")
    fig.colorbar(im,ax=axes[0],fraction=.04,pad=.03,label="log(1 + donor-group count)")
    colors=["#A9AFB5" if n>=5 else "#D99000" for n in counts[:,2]]
    axes[1].barh(np.arange(len(labels)),counts[:,2],color=colors)
    for row,n in enumerate(counts[:,2]):axes[1].text(n+1,row,str(n),va="center",fontsize=10)
    axes[1].invert_yaxis()
    axes[1].set(yticks=np.arange(len(labels)),yticklabels=labels,xlabel="Held-out donor groups",xlim=(0,counts[:,2].max()*1.2),
                title="Test support: orange marks n < 5")
    axes[1].grid(axis="x",alpha=.2);axes[1].set_axisbelow(True)
    fig.suptitle("14 diagnosis classes | support, not the total number of cells",fontsize=15)
    fig.text(.5,.018,"Counts refer to canonical/source donor groups; cross-study independent-person identity is not verified. Dup15q is an exploratory rare class.",
             ha="center",fontsize=9.5)
    fig.tight_layout(rect=(0,.055,1,.95))
    return _save_figure(fig, output / "fig06_donor_class_support")


def summarize(config_path, output, *, smooth_window=101):
    config_path=Path(config_path).resolve();output=Path(output).resolve()
    if smooth_window<1:raise ValueError("smooth_window must be positive")
    config=_json(config_path);seeds=config["seeds"];primary_seed=config["primary_seed"]
    root=Path(config["model_root"]).resolve()
    results=root/"results/disease_20261126";prepared=root/"results/prepared_20261126"
    paths=[config_path,results/"seed_summary.json",prepared/"preparation_manifest.json",
           prepared/"class_support.json",prepared/"donor_splits.tsv",prepared/"splits.json",
           root/"assets/full_master_prior_20261126/prior_manifest.json"]
    summary=_json(results/"seed_summary.json");prep=_json(prepared/"preparation_manifest.json")
    support=_json(prepared/"class_support.json");prior=_json(paths[-1]);splits=_json(prepared/"splits.json")
    if summary.get("complete") is not True or prep.get("complete") is not True or prior.get("complete") is not True:
        raise ValueError("upstream integration/prior/training must be complete")
    if [r["seed"] for r in summary["runs"]]!=seeds:raise ValueError("seed roster differs from prespecified config")
    labels=[name for name,index in sorted(prep["class_to_index"].items(),key=lambda pair:pair[1])]
    if len(seeds)!=3 or len(labels)!=14:raise ValueError("this descriptive report expects the completed 3-seed/14-class run")
    donor_splits=pd.read_csv(prepared/"donor_splits.tsv",sep="\t",dtype={"donor_id":str})
    if donor_splits.donor_id.duplicated().any():raise ValueError("donor group appears in multiple split rows")
    split_sets={key:set(donor_splits.loc[donor_splits.split.eq(key),"donor_id"]) for key in ("train","val","test")}
    if any(split_sets[a]&split_sets[b] for a,b in (("train","val"),("train","test"),("val","test"))):
        raise ValueError("donor group leakage across saved splits")
    for name in split_sets:
        if split_sets[name]!=set(splits[f"{name}_donors"]):raise ValueError("split JSON and donor_splits table disagree")
    table_dir=output/"tables";figure_dir=output/"figures"
    table_dir.mkdir(parents=True,exist_ok=True);figure_dir.mkdir(parents=True,exist_ok=True)
    inputs={str(path):{"bytes":path.stat().st_size,"sha256":_sha(path)} for path in paths}
    runs={};histories={};predictions={};per_class=[];seed_metrics=[];audits={};controls=[];calibration=[]
    roc_rows=[];pr_rows=[];control_predictions=[];training_summaries=[];source_reference=None;primary_data=None
    primary_cm=None
    for seed in seeds:
        folder=results/f"seed_{seed}"
        for name in ("run_manifest.json","evaluation.json","test_donor_predictions.tsv","test_group_predictions.tsv",
                     "training.tsv","validation_history.json"):
            path=folder/name;inputs[str(path)]={"bytes":path.stat().st_size,"sha256":_sha(path)}
        run=_json(folder/"run_manifest.json");evaluation=_json(folder/"evaluation.json")
        if run.get("complete") is not True or run.get("test_used_for_selection") is not False:
            raise ValueError(f"seed {seed} incomplete or test-selected")
        if run["class_to_index"]!=prep["class_to_index"]:raise ValueError("class order mismatch")
        for key in ("splits","settings","best_update","updates_completed","source_only_baseline"):
            if run[key]!=evaluation[key]:raise ValueError(f"evaluation and run manifest disagree: {seed}/{key}")
        pred=pd.read_csv(folder/"test_donor_predictions.tsv",sep="\t",dtype={"donor_id":str})
        groups=pd.read_csv(folder/"test_group_predictions.tsv",sep="\t",dtype={"donor_id":str})
        history=pd.read_csv(folder/"training.tsv",sep="\t")
        if set(pred.donor_id)!=split_sets["test"]:raise ValueError("prediction roster differs from saved held-out split")
        if not np.array_equal(history["update"],np.arange(1,run["updates_completed"]+1)):
            raise ValueError("training history does not account for all actual updates")
        loss_error=float(np.abs(history.loss-(history.classification_loss+run["settings"]["contrastive_weight"]*history.contrastive_loss)).max())
        if loss_error>1e-5:raise ValueError("recorded loss differs from CE + configured SupCon weight")
        probabilities,truth,predicted,cm,aucs,aps,recomputed,audit=_verify_predictions(pred,groups,run["splits"]["test"],labels)
        audit.update(loss_composition_maximum_absolute_error=loss_error,contiguous_actual_updates=len(history),
                     positive_contrastive_loss_updates=int((history.contrastive_loss>0).sum()),
                     valid_anchor_updates=int((history.valid_contrastive_anchors>0).sum()),
                     source_column_in_group_predictions=any(name in groups for name in ("dataset","source","dataset_id")))
        audits[str(seed)]=audit;runs[seed]=run;histories[seed]=history
        predictions[seed]=pred.assign(predicted_class_index=predicted)
        per_class.extend(_metric_rows(cm,labels,aucs,method="v0",seed=seed,aps=aps))
        metric={"method":"v0","seed":seed,"primary":seed==primary_seed,
                "actual_updates":run["updates_completed"],"max_updates":run["settings"]["max_updates"],
                "selected_update":run["best_update"],"test_groups":len(truth),
                "balanced_accuracy":recomputed["balanced_accuracy"],"macro_f1":recomputed["macro_f1"],
                "macro_ovr_auroc":recomputed["auroc_ovr_macro"],"macro_average_precision":float(np.mean(aps)),
                "macro_donor_class_ce":recomputed["macro_donor_class_ce"],
                "accuracy":float(np.mean(predicted==truth)),"prior_unchanged":run["prior_gene_vectors_unchanged"],
                "supcon_updates":run["updates_with_valid_contrastive_anchors"],"count_unit":COUNT_UNIT}
        seed_metrics.append(metric)
        for i,label in enumerate(labels):
            fpr,tpr,thresholds=roc_curve(truth==i,probabilities[:,i])
            roc_rows.extend({"seed":seed,"class_label":label,"class_index":i,"false_positive_rate":float(f),
                             "true_positive_rate":float(t),"threshold":float(z) if np.isfinite(z) else np.nan}
                            for f,t,z in zip(fpr,tpr,thresholds))
            precision,recall,thresholds=precision_recall_curve(truth==i,probabilities[:,i])
            pr_rows.extend({"seed":seed,"class_label":label,"class_index":i,"precision":float(p),"recall":float(r),
                            "threshold":float(thresholds[j]) if j<len(thresholds) else np.nan}
                           for j,(p,r) in enumerate(zip(precision,recall)))
        diagnostics,bins,p_control,p_other=_control_diagnostics(probabilities,truth,seed,prep["class_to_index"]["Control"])
        controls.append(diagnostics);calibration.extend(bins)
        control_predictions.extend({"seed":seed,"donor_id":str(d),"recorded_class":labels[y],"recorded_control":bool(y==0),
                                    "predicted_class":labels[z],"raw_control_probability":float(c),
                                    "max_other_class_probability":float(o),"original_argmax_margin_control_minus_other":float(c-o)}
                                   for d,y,z,c,o in zip(pred.donor_id,truth,predicted,p_control,p_other))
        for key in ("loss","classification_loss","contrastive_loss","valid_contrastive_anchors"):
            training_summaries.append({"seed":seed,"metric":key,"first_101_mean":float(history[key].head(101).mean()),
                                       "last_101_mean":float(history[key].tail(101).mean()),"all_updates_mean":float(history[key].mean()),
                                       "minimum":float(history[key].min()),"maximum":float(history[key].max())})
        baseline=run["source_only_baseline"]["splits"]["test"]
        if source_reference is None:source_reference=baseline
        elif source_reference!=baseline:raise ValueError("source-only baseline differs across identical splits")
        if seed==primary_seed:
            primary_data=(p_control,p_other,truth==prep["class_to_index"]["Control"]);primary_cm=cm
    baseline=source_reference
    baseline_rows=_metric_rows(baseline["confusion_matrix"],labels,baseline["auroc_ovr_by_class"],method="source_only",seed="shared")
    per_class.extend(baseline_rows)
    baseline_cm=np.asarray(baseline["confusion_matrix"])
    if not np.array_equal(baseline_cm.sum(1),primary_cm.sum(1)):
        raise ValueError("source-only and v0 class supports differ")
    baseline_check={
        "balanced_accuracy_from_saved_cm_error":abs(float(np.mean([row["recall"] for row in baseline_rows]))-baseline["balanced_accuracy"]),
        "macro_f1_from_saved_cm_error":abs(float(np.mean([row["f1"] for row in baseline_rows]))-baseline["macro_f1"]),
        "AUROC_cannot_be_independently_recomputed_without_raw_baseline_probabilities":True,
    }
    if max(baseline_check["balanced_accuracy_from_saved_cm_error"],baseline_check["macro_f1_from_saved_cm_error"])>1e-9:
        raise ValueError("source-only confusion matrix does not reproduce saved decision metrics")
    seed_metrics.append({"method":"source_only","seed":"shared","primary":False,"test_groups":baseline["donors"],
                         "balanced_accuracy":baseline["balanced_accuracy"],"macro_f1":baseline["macro_f1"],
                         "macro_ovr_auroc":baseline["auroc_ovr_macro"],"macro_average_precision":np.nan,
                         "macro_donor_class_ce":baseline["macro_donor_class_ce"],
                         "accuracy":float(np.trace(baseline_cm)/baseline_cm.sum()),"count_unit":COUNT_UNIT})
    per_class_frame=pd.DataFrame(per_class);metric_frame=pd.DataFrame(seed_metrics)
    support_frame=pd.DataFrame(support["class_support"])
    for label in labels:
        row=support_frame[support_frame.class_label.eq(label)].iloc[0]
        for split in split_sets:
            actual=int((donor_splits.split.eq(split)&donor_splits.class_label.eq(label)).sum())
            if actual!=int(row[f"{split}_donors"]):raise ValueError("class support differs from saved split assignment")
    agreements=[]
    for index,a in enumerate(seeds):
        for b in seeds[index+1:]:
            left=predictions[a].set_index("donor_id").sort_index();right=predictions[b].set_index("donor_id").reindex(left.index)
            if not np.array_equal(left.class_index,right.class_index):raise ValueError("held-out donor truth differs between seeds")
            pa=left.predicted_class_index.to_numpy(int);pb=right.predicted_class_index.to_numpy(int);truth=left.class_index.to_numpy(int)
            agreements.append({"seed_a":a,"seed_b":b,"test_groups":len(left),"same_argmax_groups":int((pa==pb).sum()),
                               "argmax_agreement":float((pa==pb).mean()),"cohen_kappa":float(cohen_kappa_score(pa,pb)),
                               "both_correct_groups":int(((pa==truth)&(pb==truth)).sum()),
                               "only_a_correct_groups":int(((pa==truth)&(pb!=truth)).sum()),
                               "only_b_correct_groups":int(((pa!=truth)&(pb==truth)).sum()),
                               "neither_correct_groups":int(((pa!=truth)&(pb!=truth)).sum())})
    primary=predictions[primary_seed].copy()
    primary["recorded_class"]=primary.class_index.map(dict(enumerate(labels)))
    primary["predicted_class"]=primary.predicted_class_index.map(dict(enumerate(labels)))
    source_per_class=per_class_frame[per_class_frame.method.eq("source_only")].set_index("class_index")
    comparison=per_class_frame[(per_class_frame.method.eq("v0"))&(per_class_frame.seed.eq(primary_seed))].copy()
    for key in ("precision","recall","f1","ovr_auroc"):
        comparison[f"source_only_{key}"]=comparison.class_index.map(source_per_class[key])
        comparison[f"v0_minus_source_only_{key}"]=comparison[key]-comparison[f"source_only_{key}"]
    tables={
        "per_class_metrics":_table(per_class_frame,table_dir/"per_class_metrics.tsv"),
        "primary_vs_source_per_class":_table(comparison,table_dir/"primary_vs_source_per_class.tsv"),
        "seed_metrics":_table(metric_frame,table_dir/"seed_metrics.tsv"),
        "control_diagnostics":_table(pd.DataFrame(controls),table_dir/"control_diagnostics.tsv"),
        "control_calibration_bins":_table(pd.DataFrame(calibration),table_dir/"control_calibration_bins.tsv"),
        "control_donor_scores":_table(pd.DataFrame(control_predictions),table_dir/"control_donor_scores.tsv"),
        "seed_prediction_agreement":_table(pd.DataFrame(agreements),table_dir/"seed_prediction_agreement.tsv"),
        "primary_donor_predictions":_table(primary,table_dir/"primary_donor_predictions.tsv"),
        "roc_points":_table(pd.DataFrame(roc_rows),table_dir/"roc_points.tsv"),
        "pr_points":_table(pd.DataFrame(pr_rows),table_dir/"pr_points.tsv"),
        "class_support":_table(support_frame,table_dir/"class_support.tsv"),
        "training_loss_summary":_table(pd.DataFrame(training_summaries),table_dir/"training_loss_summary.tsv"),
        "primary_confusion_counts":_table(pd.DataFrame(primary_cm,columns=labels).assign(recorded_class=labels),table_dir/"primary_confusion_counts.tsv"),
        "primary_confusion_row_fractions":_table(pd.DataFrame(primary_cm/primary_cm.sum(1,keepdims=True),columns=labels).assign(recorded_class=labels),table_dir/"primary_confusion_row_fractions.tsv"),
    }
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"ps.fonttype":42})
    figures=[]
    figures.extend(_plot_confusion(primary_cm,labels,figure_dir))
    figures.extend(_plot_per_class(per_class_frame,labels,seeds,figure_dir))
    figures.extend(_plot_baseline(metric_frame,seeds,figure_dir))
    figures.extend(_plot_control(primary_data,pd.DataFrame(calibration),seeds,figure_dir))
    figures.extend(_plot_losses(histories,runs,seeds,figure_dir,smooth_window))
    figures.extend(_plot_support(support_frame,labels,figure_dir))
    captions={
        "fig01_primary_confusion_normalized":"Primary seed row-normalized confusion; annotations retain original group counts. Control 0/74 is visible; counts are not individual cells.",
        "fig02_per_class_metrics":"Per-diagnosis AUROC, original-argmax recall/F1, and average precision; all seeds use the same held-out groups. Source-only AP is unavailable. Test support must accompany small-class scores.",
        "fig03_model_vs_source_baseline":"Three v0 optimization repeats versus the single deterministic source-only baseline on the identical held-out split. This is descriptive, without inferential error bars.",
        "fig04_control_diagnostics":"Unmodified raw P(Control), maximum competing single-class probability, original argmax margin, and descriptive 10-bin calibration. No probability rescaling, threshold selection, or recalibration is performed.",
        "fig05_training_losses":f"Training CE and 0.1-weighted SupCon: raw minibatch values plus trailing {smooth_window}-update mean; selected checkpoint chosen only by validation CE. Training losses do not measure held-out performance.",
        "fig06_donor_class_support":"Saved train/validation/test canonical/source donor-group counts; test groups below 5 are highlighted. Dup15q is exploratory and excluded HD/PTSD remain listed in the support table.",
    }
    primary_metric=next(row for row in seed_metrics if row["method"]=="v0" and row["seed"]==primary_seed)
    primary_control=next(row for row in controls if row["seed"]==primary_seed)
    manifest={
        "schema_version":1,"complete":True,"model_name":"v0","analysis":"offline_saved_full_master_results",
        "created_at_KST":datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds"),
        "primary_seed":primary_seed,"prespecified_seeds":seeds,"config":str(config_path),"count_unit":COUNT_UNIT,
        "encoded_cells":prep["cells"],"genes":prep["genes"],"supervised_classes":labels,
        "split_group_counts":{key:len(value) for key,value in split_sets.items()},
        "input_files":inputs,"script_sha256":_sha(__file__),
        "verification":audits,"tables":tables,"figures":figures,"figure_captions":captions,
        "primary_metrics":primary_metric,"primary_control_diagnostics":primary_control,
        "all_seed_control_recall_zero":all(row["correct_control_groups"]==0 for row in controls),
        "source_only_baseline":{"one_shared_baseline_across_seeds":True,"test":baseline,
                                "raw_probabilities_available":False,"AP_or_calibration_recalculated":False,
                                "verification":baseline_check},
        "seed_prediction_agreement":agreements,
        "small_test_classes":[row["class_label"] for row in support["class_support"]
                              if row["included_in_supervision"] and row["test_donors"]<5],
        "gene_prior_summary":{"pretraining_updates":prior["pretraining_updates"],"functional_description_genes":prior["nodes"]["functional_description_genes"],
                              "identifier_only_genes":prior["nodes"]["identifier_only_genes"],"connected_genes":prior["graph"]["connected_genes"],
                              "isolated_genes":prior["graph"]["isolated_genes"],"edges":prior["graph"]["canonical_undirected_edges"]},
        "source_supervision_contingency":{"available":False,"reason":"Saved group prediction tables have no source/dataset field. The 20.6-million-row metadata table was deliberately not reopened."},
        "scope":{"model_training_performed":False,"model_refit_performed":False,"probability_calibration_fitted":False,
                 "threshold_fitted":False,"master_h5ad_opened":False,"cell_metadata_or_embeddings_read":False,
                 "test_results_used_for_selection":False,"bootstrap_or_hypothesis_tests_performed":False,
                 "source_only_per_class_AUROC_provenance":"stored evaluation; CM-derived precision/recall/F1; no new source-only fit"},
        "limitations":["Cross-study canonical/source donor groups are not genotype-verified independent people.",
                       "The three seeds share one held-out split and are optimization repeats, not independent cohorts.",
                       "OVR AUROC is not binary disease-vs-control performance, calibration, or 14-class decision accuracy.",
                       "Small held-out classes contain only 2-4 donor groups, so class scores are unstable.",
                       "Strong source-only performance makes study/diagnosis confounding a material concern; this split does not establish unseen-study generalization.",
                       "New plots are post hoc descriptive analyses; no formal significance claim is made."],
    }
    output_files=list(tables.values())+figures
    manifest["output_files"]={path:{"bytes":Path(path).stat().st_size,"sha256":_sha(path)} for path in output_files}
    _write_json(output/"metrics_manifest.json",manifest)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=HERE/"configs/run_20261126.json")
    parser.add_argument("--output",type=Path,default=HERE/"reports/full_master_20261126/extended")
    parser.add_argument("--smooth-window",type=int,default=101)
    args=parser.parse_args()
    result=summarize(args.config,args.output,smooth_window=args.smooth_window)
    print(json.dumps({"complete":result["complete"],"manifest":str(args.output.resolve()/"metrics_manifest.json"),
                      "figures":len(result["figures"]),"tables":len(result["tables"]),
                      "primary_metrics":result["primary_metrics"]},ensure_ascii=False))


if __name__=="__main__":
    main()
