"""Runtime additions for a controlled HJL v0 checkpoint-selection comparison."""
from __future__ import annotations

from pathlib import Path
import copy
import hashlib
import json
import sys

from selection_metrics import compute_clinical_selection_metrics, compute_final_donor_metrics


def load_shared_data(source_root, settings, knowledge, progress):
    """Reuse the original loader's verified output without changing its values."""
    from hjl_edit.workflow import read_json
    source_config = source_root / "configs/v0_transformer_raw.json"
    original = read_json(source_config)
    administrative = {"name", "checkpoint_selection", "output", "report", "logs"}
    changed = [key for key in set(original) | set(settings)
               if key not in administrative and original.get(key) != settings.get(key)]
    if changed:
        raise ValueError(f"Scientific settings differ from original v0: {changed}")
    sys.path.insert(0, str(source_root / "monitor"))
    from metrics_worker import load_cached_data
    return load_cached_data(source_root, original, knowledge, progress,
                            config_path=source_config, once=True)


def embed_rows(torch, np, model, data, rows, settings, device, dtype, progress=None):
    from hjl_edit.workflow import autocast_context
    from data import batches
    model.eval()
    result = np.full((data.n, settings["d_z"]), np.nan, dtype=np.float32)
    with torch.no_grad(), autocast_context(torch, device, dtype):
        joint = model.prior.forward_joint()
        genes = joint[:len(data.genes)]
        for number, (x, cond, labels) in enumerate(
                batches(data, rows, settings["batch_size"], device), 1):
            result[labels["index"]] = model.embed(x, cond, genes).float().cpu().numpy()
            if progress is not None and number % 500 == 0:
                progress("clinical_embedding", embedded_cells=min(number * settings["batch_size"], len(rows)),
                         clinical_evaluation_cells=len(rows), test_cells_embedded_or_scored=0)
    return result


def clinical_selection(torch, np, model, data, fold, settings, device, dtype, progress):
    """Additional evaluation must not alter the following training trajectory."""
    from hjl_edit.workflow import rng_state, restore_rng
    state = rng_state(torch, np)
    was_training = model.training
    try:
        # Diagnosis filtering and axis fitting happen in the scorer. Inference
        # itself never touches test cells during checkpoint selection.
        rows = np.flatnonzero(np.isin(fold, [1, 2]))
        embeddings = embed_rows(torch, np, model, data, rows, settings, device, dtype, progress)
        return compute_clinical_selection_metrics(embeddings, data, fold)
    finally:
        restore_rng(torch, np, state)
        model.train(was_training)


def _sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def export_comparison(torch, np, model, data, fold, settings, output, report,
                      progress, device, dtype, binding, step):
    """Freeze both policy choices, then evaluate them; never reselect on test."""
    from hjl_edit.workflow import save_json, evaluate, autocast_context, now
    paths = {"clinical": output / "best_clinical.pt",
             "reconstruction": output / "best_recon.pt"}
    frozen = {}
    for policy, path in paths.items():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["identity_sha256"] != binding:
            raise ValueError("Selected checkpoint identity changed")
        frozen[policy] = {"checkpoint": str(path), "sha256": _sha(path),
                          "epoch": checkpoint["epoch"], "step": checkpoint["step"],
                          "selection_value": (checkpoint["clinical"]["clinical_macro"]
                              if policy == "clinical" else checkpoint["validation"]["reconstruction_MSE"])}
        del checkpoint
    save_json(output / "selection_frozen.json", {
        "policies": frozen, "frozen_at_KST": now(),
        "selection_frozen_before_test": True,
        "test_used_for_checkpoint_selection": False,
        "clinical_tie_breaker": "earliest epoch with the maximum AUROC",
        "reconstruction_tie_breaker": "earliest epoch with the minimum MSE"})
    policies = {}
    evaluated = {}
    import pandas as pd
    pd.DataFrame({"cell_type": data.cell_type, "donor": data.donor,
                  "diagnosis": data.diagnosis, "fold": fold,
                  "dataset": data.dataset}).to_csv(output / "obs.tsv", sep="\t", index=False)
    for policy, path in paths.items():
        progress("final_evaluation", policy=policy, selection_frozen_before_test=True)
        if _sha(path) != frozen[policy]["sha256"]:
            raise ValueError("A selected checkpoint changed after freezing")
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        signature = checkpoint["epoch"], checkpoint["step"]
        if signature in evaluated:
            policies[policy] = copy.deepcopy(evaluated[signature])
            policies[policy]["same_weights_as_other_policy"] = True
            continue
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        destination = output / "exports" / policy
        destination.mkdir(parents=True, exist_ok=True)
        # Preserve the exact selection-time batching for train/validation.
        # Only after that forward pass do test cells enter inference.
        embeddings = embed_rows(torch, np, model, data, np.flatnonzero(np.isin(fold, [1, 2])),
                                settings, device, dtype)
        test_embeddings = embed_rows(torch, np, model, data, np.flatnonzero(fold == 0),
                                     settings, device, dtype)
        embeddings[fold == 0] = test_embeddings[fold == 0]
        del test_embeddings
        np.save(destination / "embeddings.npy", embeddings)
        with torch.no_grad(), autocast_context(torch, device, dtype):
            joint = model.prior.forward_joint().float().cpu().numpy()
        np.save(destination / "gene_embeddings.npy", joint[:len(data.genes)])
        np.save(destination / "disease_embeddings.npy", joint[len(data.genes):])
        donor_metrics = compute_final_donor_metrics(embeddings, data, fold)
        # This assertion also detects train/validation inference drift between
        # selection and final scoring; no sign or threshold may change here.
        if not np.isclose(donor_metrics["validation"]["clinical_macro"],
                          checkpoint["clinical"]["clinical_macro"], atol=1e-12, rtol=0):
            raise ValueError("Final validation score differs from the selected checkpoint score")
        test_reconstruction = evaluate(torch, model, data, np.flatnonzero(fold == 0),
                                       settings["batch_size"], device, dtype, settings["mask_ratio"])
        values = {"selected_epoch": checkpoint["epoch"], "selected_step": checkpoint["step"],
                  "validation": checkpoint["validation"], "donor_metrics": donor_metrics,
                  "test_reconstruction": test_reconstruction,
                  "export_directory": str(destination), "same_weights_as_other_policy": False}
        policies[policy] = values
        evaluated[signature] = copy.deepcopy(values)
        save_json(destination / "metrics.json", values)
        del embeddings, checkpoint
    comparison = {"complete": True, "total_training_steps": step, "policies": policies,
                  "selection_frozen_before_test": True, "training_loss_unchanged": True,
                  "training_budget_unchanged": True, "validation_diagnosis_used_for_selection": True,
                  "test_used_for_checkpoint_selection": False, "seed": settings["seed"],
                  "epochs": settings["epochs"], "updated_KST": now()}
    save_json(output / "comparison.json", comparison)
    from build_report import build_report
    build_report(Path(__file__).resolve().parent)
    return {"complete": True, "selected_clinical_epoch": policies["clinical"]["selected_epoch"],
            "selected_reconstruction_epoch": policies["reconstruction"]["selected_epoch"],
            "clinical_validation_AUROC": policies["clinical"]["donor_metrics"]["validation"]["clinical_macro"],
            "clinical_test_AUROC": policies["clinical"]["donor_metrics"]["test"]["clinical_macro"],
            "reconstruction_validation_AUROC": policies["reconstruction"]["donor_metrics"]["validation"]["clinical_macro"],
            "reconstruction_test_AUROC": policies["reconstruction"]["donor_metrics"]["test"]["clinical_macro"],
            "report": str(report / "report.md"), "total_training_steps": step}
