"""Fresh HJL-v2 architecture with a trainable native SCZ/Control head.

Only implementation code and external frozen LangCell text features are reused.
This module never opens an old HJL checkpoint, brain RNA, or learned v3 prior.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

EXPERIMENT = Path(__file__).resolve().parents[1]
HJL_V2 = EXPERIMENT.parents[1]
sys.path.insert(0, str(HJL_V2 / "src"))
from hjl_v2.bootstrap import activate_vendor
activate_vendor()
from cell_encoder import CellModel
from hjl_v2.model import ProjectionOnlyDiseaseGenePrior
from hjl_v2.graph_objective import MAPGraphContrastiveLoss


class NativeDiagnosisCellModel(CellModel):
    """The original v2 cell encoder, reconstruction and cell-type heads plus CE."""

    def __init__(self, prior, *, d_z=64, n_cell_types=3, n_region=2,
                 n_species=2, n_dataset=1, dropout=.1, **backbone_options):
        super().__init__(prior, "transformer", d_z, n_cell_types=n_cell_types,
                         n_region=n_region, n_species=n_species,
                         n_dataset=n_dataset, dropout=dropout, **backbone_options)
        # All categorical schemas reserve zero for unknown. Its zero vector is
        # frozen via padding_idx, including categories occurring only held out.
        for embedding in (self.cond.sex, self.cond.region,
                          self.cond.species, self.cond.dataset):
            embedding.padding_idx = 0
            with torch.no_grad():
                embedding.weight[0].zero_()
        self.diagnosis_head = nn.Linear(d_z, 2)

    def forward(self, x, cond, mask=None, p=None):
        result = super().forward(x, cond, mask, p)
        result["diagnosis_logits"] = self.diagnosis_head(result["z"])
        return result


def build_model(settings, knowledge, metadata, device="cpu"):
    """Construct every trainable parameter afresh; caller owns RNG seeding."""
    if settings.get("initial_checkpoint") or settings.get("brain_data"):
        raise ValueError("This experiment forbids old checkpoints and brain RNA")
    labels = np.asarray(knowledge["disease_labels"]).astype(str).tolist()
    if labels != ["SCZ"]:
        raise ValueError("A genuine SCZ-only external knowledge node is required")
    tensor = lambda name: torch.as_tensor(np.array(knowledge[name], copy=True))
    d = int(settings.get("d", 128))
    prior = ProjectionOnlyDiseaseGenePrior(tensor("gene_text"), tensor("gene_has_text"),
                                         tensor("disease_text"), d=d)
    # Fresh scratch initialization avoids exactly-zero cosine vectors in GG.
    # New iPSC genes include missing descriptions touching real GG edges.
    # No pretrained HJL parameter is read or changed by this initialization.
    no_text_std = float(settings.get("fresh_no_text_std", .02))
    if not np.isfinite(no_text_std) or no_text_std <= 0:
        raise ValueError("Fresh no-text initialization requires a positive finite std")
    nn.init.normal_(prior.no_text, std=no_text_std)
    train = np.asarray(metadata["fold"]) == 2
    if not train.any():
        raise ValueError("Training rows are required to construct condition vocabularies")
    n_vocab = lambda key: max(1, int(np.max(np.asarray(metadata[key])[train])) + 1)
    for key in ("sex", "region", "species", "dataset"):
        values = np.asarray(metadata[key])
        if (values < 0).any() or (values >= (3 if key == "sex" else n_vocab(key))).any():
            raise ValueError(f"{key} must use train-only vocabulary or reserved unknown0")
    model = NativeDiagnosisCellModel(prior, d_z=int(settings.get("d_z", 64)),
        n_cell_types=3, n_region=n_vocab("region"), n_species=n_vocab("species"),
        n_dataset=n_vocab("dataset"), dropout=float(settings.get("dropout", .1)),
        n_layers=int(settings.get("transformer_layers", 4)),
        n_heads=int(settings.get("transformer_heads", 4)),
        ff=int(settings.get("transformer_ff", 256)))
    graph = {key: tensor(key) for key in ("src", "dst", "etype", "weight")}
    graph["n_rel"] = len(knowledge["rel_names"])
    model.graph_objective = MAPGraphContrastiveLoss(graph, tensor("rel_text"),
        len(knowledge["genes"]), 1, d=d,
        sample_size=int(settings.get("graph_sample_size", 128)),
        mode_threshold=float(settings.get("map_mode_threshold", .5)),
        dg_norm_floor=float(settings.get("dg_norm_floor", .1)))
    if any("rgcn" in type(module).__name__.lower() for module in model.modules()):
        raise AssertionError("HJL v2 has no graph message-passing module")
    return model.to(device)


def source_dependencies():
    """Code dependencies only, for the scientific source manifest."""
    paths = list((HJL_V2 / "src/hjl_v2").glob("*.py"))
    paths += list((HJL_V2 / "vendor/collaborator_v2/scripts/model").glob("*.py"))
    return sorted(paths)
