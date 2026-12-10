"""Native v0--v4 disease learners on the same fixed scVI RNA input.

The original external E1 priors are buffers.  This module changes only the
expression readout to consume the supplied corrected values directly; it never
repeats raw-count CP10K/log1p preprocessing or appends a SysVI latent vector.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
import torch


MODEL_ROOT = Path(__file__).resolve().parents[4]
for _version in ("v0", "v1", "v2"):
    _source = str(MODEL_ROOT / _version / "src")
    if _source not in sys.path:
        sys.path.insert(0, _source)

from all_brain_model import AllBrainDiseaseModel
from biobert_graph_contrastive import objectives
from disease_prior.model import DiseasePriorClassifier
from disease_transformer.model import DiseaseTransformerClassifier


VERSIONS = ("v0", "v1", "v2", "v3", "v4")


def _version(value):
    if value not in VERSIONS:
        raise ValueError(f"Expected one of {VERSIONS}, got {value!r}")
    return value


def _matrix(value, name):
    result = np.asarray(value, dtype=np.float32)
    if result.ndim != 2 or min(result.shape) < 1 or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return result


def _evidence_projection(genes, diseases):
    # Load the existing, version-pinned mathematical helper under a private
    # name, without importing its raw-count cache builder or changing it.
    path = MODEL_ROOT / "v2/scripts/01_01_prepare_expression_evidence.py"
    spec = importlib.util.spec_from_file_location("scvi3000_v2_evidence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_evidence_projection(genes, diseases, temperature=.1)


def build_readout(version, x_corrected, gene_embeddings, disease_embeddings=None):
    """Use nonnegative corrected values as weights, with no second transform.

    Ordinary versions return 128 features.  v2 returns the native layout of
    global/ASD/Dup15q evidence (3 x 128 = 384 features), applying the original
    fixed disease-query weights and normalizing each token independently.
    The caller may stream cell chunks; gene order must already match exactly.
    """
    version = _version(version)
    expression = _matrix(x_corrected, "x_corrected")
    genes = _matrix(gene_embeddings, "gene_embeddings")
    if genes.shape[1] != 128 or expression.shape[1] != len(genes):
        raise ValueError("Corrected expression and 128-dimensional gene prior must match")
    if np.any(expression < 0):
        raise ValueError("Clip original corrected negatives before this readout")
    totals = expression.sum(axis=1, dtype=np.float64)
    if np.any(totals <= 0) or not np.isfinite(totals).all():
        raise ValueError("Every retained cell needs a positive corrected-expression sum")
    if version != "v2":
        return np.asarray((expression @ genes) / totals[:, None], dtype=np.float32)
    diseases = _matrix(disease_embeddings, "disease_embeddings")
    if diseases.shape != (2, 128):
        raise ValueError("v2 requires ASD/Dup15q disease priors in that exact order")
    projection, layout = _evidence_projection(genes, diseases)
    weighted = expression @ projection
    width = layout["tokens"] * layout["token_dim"]
    numerator = weighted[:, :width].reshape(len(expression), layout["tokens"], layout["token_dim"])
    denominator = weighted[:, width:]
    if not np.isfinite(denominator).all() or np.any(denominator <= 0):
        raise ValueError("Invalid corrected disease-evidence denominator")
    result = (numerator / denominator[:, :, None]).reshape(len(expression), width)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite corrected-expression readout")
    return np.asarray(result, dtype=np.float32)


def make_classifier(version, gene_embeddings, disease_embeddings, train_mean, train_std):
    """Construct the original E2 class, with a three-class clinical decoder."""
    version = _version(version)
    genes = _matrix(gene_embeddings, "gene_embeddings")
    if genes.shape[1] != 128:
        raise ValueError("All five priors require 128-dimensional gene knowledge")
    common = dict(num_classes=3, disease_dim=128, projection_dim=64, dropout=.1)
    if version == "v0":
        model = AllBrainDiseaseModel(genes, train_mean, train_std, **common)
    else:
        diseases = _matrix(disease_embeddings, "disease_embeddings")
        if diseases.shape != (2, 128):
            raise ValueError("Disease priors must be ASD then Dup15q, without a Control row")
        if version == "v2":
            common["projection_dim"] = 128
            model = DiseaseTransformerClassifier(genes, diseases, train_mean, train_std,
                variant="transformer_real", transformer_layers=2, transformer_heads=4,
                initial_temperature=.1, **common)
        else:
            model = DiseasePriorClassifier(genes, diseases, train_mean, train_std,
                initial_temperature=.1, **common)
    # Keep native architecture kwargs untouched for native checkpoint loaders.
    model.scvi_version = version
    model.scvi_input_mode = "original_HJL_corrected_expression_no_SysVI_latent"
    return model


def _setting(settings, key):
    return settings[key] if isinstance(settings, dict) else getattr(settings, key)


def _forward(model, batch, device):
    return model.forward_readout_bags(batch["readouts"].to(device), batch["cell_mask"].to(device))


def disease_update(model, sampler, optimizer, device, settings):
    """Preserve each version's native loss while pairing every CE draw.

    Every update consumes classification_batch then contrastive_batch exactly
    once.  v2 discards the latter, because its native contrastive loss uses the
    CE donor bags against disease prototypes, rather than donor--donor SupCon.
    Drawing the otherwise unused batch keeps the next CE draw aligned with
    v0/v1/v3/v4 without imposing another loss on the Transformer.
    """
    version = _version(getattr(model, "scvi_version", None))
    weight = float(_setting(settings, "contrastive_weight"))
    temperature = float(_setting(settings, "temperature"))
    if not math.isfinite(weight) or weight <= 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Positive finite native contrastive settings are required")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    classification_batch = sampler.classification_batch()
    output = _forward(model, classification_batch, device)
    labels = classification_batch["labels"].to(device)
    ce = objectives.balanced_classification_loss(output["logits"], labels)
    contrastive_batch = sampler.contrastive_batch()
    contrastive, anchors = ce * 0., 0
    if version == "v2":
        result = model.disease_nce_loss(output, labels)
        if result["valid_anchors"] != len(labels) or result["disease_candidates"] != 3:
            raise RuntimeError("v2 must score every donor against all three prototypes")
        contrastive, anchors = result["loss"], result["valid_anchors"]
    elif contrastive_batch is not None:
        cl_output = _forward(model, contrastive_batch, device)
        result = objectives.donor_supcon_loss(cl_output["contrastive_embedding"],
            contrastive_batch["labels"].to(device), contrastive_batch["donor_ids"],
            contrastive_batch["cell_types"], contrastive_batch["contexts"],
            temperature=temperature, num_classes=model.num_classes)
        contrastive, anchors = result["loss"], result["valid_anchors"]
    loss = ce + weight * contrastive
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite corrected-expression disease objective")
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.)
    optimizer.step()
    return dict(loss=float(loss.detach()), classification_loss=float(ce.detach()),
        contrastive_loss=float(contrastive.detach()), valid_contrastive_anchors=int(anchors),
        contrastive_kind="disease_prototype_NCE" if version == "v2" else "donor_SupCon",
        matched_classification_and_contrastive_draws=True)


__all__ = ["make_classifier", "build_readout", "disease_update", "VERSIONS"]
