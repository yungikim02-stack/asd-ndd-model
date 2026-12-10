"""MAP-style, graph-supervised contrast without graph message passing.

The mathematical reference is ``MAGIC-AI4Med/MAP``, MAP-KG/model/model.py:
GatedFusion (54--82), SoftCrossEntropy (265--272), and forward (296--361).
This adapts that objective to fixed LangCell features and disease/gene nodes;
it is not a reproduction of MAP's multimodal encoders or dataset sampler.

Observed edges select paired examples. Positives inside each edge batch share
the *corresponding endpoint identity*, as in the original code. They are not
obtained by looking up all known graph neighbours. Other batch examples are
contrastive candidates, not experimentally established biological negatives.
The original column-L2 label normalization and directly multiplied learnable
logit scale are intentional, including their unusual scaling semantics.

Adapted MAP components are covered by its MIT license:
Copyright (c) 2026 MAGIC: Medical Artificial General Intelligence Consortium
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


MAP_REFERENCE_URL = "https://github.com/MAGIC-AI4Med/MAP/blob/main/MAP-KG/model/model.py"
MAP_REFERENCE_COMMIT = "335cb2de3e6b3be41a5cabe07fdd8a9f81ae3f1f"
MAP_REFERENCE_SHA256 = "7d3da3f392792d2ddfad135766bba88ad47676798625ee39a69fc2377b6ad62c"
MAP_REFERENCE_LICENSE = "MIT"


class GatedFusion(nn.Module):
    """Original MAP gate/fusion topology; argument order is significant."""

    def __init__(self, d):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU(),
            nn.Linear(d, d), nn.Sigmoid(),
        )
        self.fusion_net = nn.Sequential(
            nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d),
        )

    def forward(self, first, second):
        gate = self.gate_net(torch.cat((first, second), dim=-1))
        return self.fusion_net(torch.cat((first, gate * second), dim=-1))


def _indices(value, name):
    result = torch.as_tensor(value).detach().cpu()
    if result.ndim != 1 or result.dtype == torch.bool or result.is_floating_point():
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return result.long().clone()


def _same_multiset(first, second):
    if first.shape != second.shape:
        return False
    a, ac = torch.unique(first, dim=0, sorted=True, return_counts=True)
    b, bc = torch.unique(second, dim=0, sorted=True, return_counts=True)
    return torch.equal(a, b) and torch.equal(ac, bc)


class MAPGraphContrastiveLoss(nn.Module):
    """Separate GG/DG edge batches with original MAP-style batch objectives.

    Input graph is the unchanged nine-relation HJL v0 graph. Its objective view
    has one unordered PPI record per pair, biological forward TF records only
    (types 1/3/5), and disease-to-gene records only (type 7). Synthetic reverse
    TF and gene-to-disease records are verified before being omitted. PPI is
    randomly oriented on sampling; directed TF and DG retain their orientation.

    Each group samples up to ``sample_size`` observed edges without replacement.
    GG and DG each contribute one loss with weight one. Confidence weights are
    validated but are not used for sampling, labels, or loss, matching MAP's
    unweighted relation objective. The relation text projection is an HJL
    adaptation (Linear(text_dim -> d)); the fusion and batch loss follow MAP.

    Gene node IDs are 0..G-1 and disease IDs G..G+D-1. This global namespace
    prevents gene 0 and disease 0 from accidentally becoming positive matches.
    Relation IDs select relation text; they do not restrict identity positives.
    """

    def __init__(self, graph, relation_text, n_genes, n_diseases, d=128,
                 sample_size=128, mode_threshold=.5):
        super().__init__()
        if not all(isinstance(x, int) and x > 0 for x in (n_genes, n_diseases, d, sample_size)):
            raise ValueError("node counts, d and sample_size must be positive integers")
        if not math.isfinite(mode_threshold) or not 0 <= mode_threshold <= 1:
            raise ValueError("mode_threshold must be in [0, 1]")
        self.n_genes, self.n_diseases, self.d = n_genes, n_diseases, d
        self.sample_size, self.mode_threshold = sample_size, float(mode_threshold)
        n_nodes = n_genes + n_diseases
        src, dst, etype = [_indices(graph[name], name) for name in ("src", "dst", "etype")]
        if not (len(src) == len(dst) == len(etype)):
            raise ValueError("graph endpoint/type arrays must have equal lengths")
        if len(src) and ((src < 0).any() or (dst < 0).any() or
                         (src >= n_nodes).any() or (dst >= n_nodes).any()):
            raise ValueError("graph endpoints fall outside the global node namespace")
        if int(graph["n_rel"]) != 9 or (len(etype) and ((etype < 0).any() or (etype >= 9).any())):
            raise ValueError("the HJL graph must have the original nine relation types")
        weights = torch.as_tensor(graph["weight"], dtype=torch.float32).detach().cpu()
        if weights.shape != src.shape or not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("original graph weights must be finite, positive and aligned")
        text = torch.as_tensor(relation_text, dtype=torch.float32).detach().cpu().clone()
        if text.ndim != 2 or text.shape[0] != 9 or text.shape[1] < 1:
            raise ValueError("relation_text must contain all nine fixed relation features")
        if not torch.isfinite(text).all() or (text.norm(dim=-1) == 0).any():
            raise ValueError("relation features must be finite and nonzero")
        is_gg = etype < 7
        if ((src[is_gg] >= n_genes).any() or (dst[is_gg] >= n_genes).any()):
            raise ValueError("GG records may only reference gene nodes")
        dg, gd = etype == 7, etype == 8
        if ((src[dg] < n_genes).any() or (dst[dg] >= n_genes).any() or
                (src[gd] >= n_genes).any() or (dst[gd] < n_genes).any()):
            raise ValueError("DG/GD records must use disease-global and gene-global IDs")

        def pairs(relation, reverse=False):
            mask = etype == relation
            return torch.stack((dst[mask], src[mask]) if reverse else (src[mask], dst[mask]), dim=1)

        if not _same_multiset(pairs(0), pairs(0, reverse=True)):
            raise ValueError("PPI records must contain the original reciprocal pairs")
        for forward, reverse in ((1, 2), (3, 4), (5, 6), (7, 8)):
            if not _same_multiset(pairs(forward), pairs(reverse, reverse=True)):
                raise ValueError(f"relation {reverse} does not mirror forward relation {forward}")

        ppi = pairs(0)
        if len(ppi):
            if (ppi[:, 0] == ppi[:, 1]).any():
                raise ValueError("PPI objective records must not contain self edges")
            ppi = torch.unique(ppi.sort(dim=1).values, dim=0, sorted=True)
        gg_blocks = [torch.cat((ppi, torch.zeros(len(ppi), 1, dtype=torch.long)), dim=1)]
        for relation in (1, 3, 5):
            endpoints = pairs(relation)
            gg_blocks.append(torch.cat((endpoints, torch.full((len(endpoints), 1), relation, dtype=torch.long)), dim=1))
        gg_edges = torch.cat(gg_blocks, dim=0)
        dg_edges = torch.cat((pairs(7), torch.full((int(dg.sum()), 1), 7, dtype=torch.long)), dim=1)
        self.register_buffer("gg_edge_records", gg_edges)
        self.register_buffer("dg_edge_records", dg_edges)
        self.register_buffer("relation_text", F.normalize(text, dim=-1))
        self.relation_projector = nn.Linear(text.shape[1], d)
        self.fusion_module = GatedFusion(d)
        # Original MAP multiplies this parameter directly; it does not exp().
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1. / .07)))
        self.graph_weights_used = False

    def _check_h(self, joint_h):
        if joint_h.shape != (self.n_genes + self.n_diseases, self.d):
            raise ValueError("joint_h must contain G gene rows followed by D disease rows")

    def _sample_group(self, group, generator=None):
        if group not in ("gg", "dg"):
            raise ValueError("group must be gg or dg")
        if generator is not None and generator.device.type != "cpu":
            raise ValueError("the edge sampling generator must be a CPU generator")
        records = getattr(self, f"{group}_edge_records")
        count = min(len(records), self.sample_size)
        indices = torch.randperm(len(records), generator=generator, device="cpu")[:count]
        selected = records[indices.to(records.device)].clone()
        ppi_mask = selected[:, 2] == 0
        if group == "gg":
            flip = torch.randint(2, (int(ppi_mask.sum()),), generator=generator, device="cpu").bool()
            ppi_rows = ppi_mask.nonzero(as_tuple=True)[0][flip.to(records.device)]
            selected[ppi_rows, :2] = selected[ppi_rows, :2].flip(dims=(1,))
        source_conditioned = (torch.rand(count, generator=generator, device="cpu") < self.mode_threshold).to(records.device)
        return selected, source_conditioned

    def batch_objective(self, joint_h, edge_records, source_conditioned):
        """Expose one sampled batch for auditable loss/logit/label parity tests."""
        self._check_h(joint_h)
        if edge_records.ndim != 2 or edge_records.shape[1] != 3:
            raise ValueError("edge_records must have source, target, relation columns")
        if source_conditioned.shape != (len(edge_records),) or source_conditioned.dtype != torch.bool:
            raise ValueError("source_conditioned must be a boolean value per edge")
        count = len(edge_records)
        if not count:
            zero = joint_h.sum() * 0. + self.logit_scale * 0.
            empty = joint_h.new_empty((0, 0))
            return {"loss": zero, "logits": empty, "reverse_logits": empty,
                    "labels": empty, "corresponding_ids": edge_records.new_empty((0,))}
        with torch.autocast(device_type=joint_h.device.type, enabled=False):
            h = joint_h.float()
            source, target, relation = edge_records.unbind(dim=1)
            start, end = h[source].clone(), h[target].clone()
            r = self.relation_projector(self.relation_text[relation])
            if source_conditioned.any():
                start[source_conditioned] = self.fusion_module(start[source_conditioned], r[source_conditioned])
            target_conditioned = ~source_conditioned
            if target_conditioned.any():
                end[target_conditioned] = self.fusion_module(r[target_conditioned], end[target_conditioned])
            start_norm, end_norm = F.normalize(start, dim=-1), F.normalize(end, dim=-1)
            logits = self.logit_scale * start_norm @ end_norm.T
            reverse_logits = self.logit_scale * end_norm @ start_norm.T
            corresponding_ids = torch.where(source_conditioned, target, source)
            matches = (corresponding_ids[:, None] == corresponding_ids[None, :]).float()
            labels = F.normalize(matches, dim=0)  # p=2, exactly as MAP source.
            first = -(F.log_softmax(logits, dim=1) * labels).sum() / count
            second = -(F.log_softmax(reverse_logits, dim=1) * labels).sum() / count
        return {"loss": .5 * (first + second), "logits": logits,
                "reverse_logits": reverse_logits, "labels": labels,
                "corresponding_ids": corresponding_ids}

    def forward(self, joint_h, *, generator=None):
        self._check_h(joint_h)
        result = {}
        for group in ("gg", "dg"):
            records, modes = self._sample_group(group, generator)
            batch = self.batch_objective(joint_h, records, modes)
            result[f"{group}_loss"] = batch["loss"]
            result[f"{group}_edges"] = len(records)
            result[f"{group}_positive_pairs"] = int((batch["labels"] > 0).sum().detach())
            result[f"{group}_source_conditioned"] = int(modes.sum())
        result["loss"] = result["gg_loss"] + result["dg_loss"]
        return result

    def relation_query(self, source_h, relation_id=7):
        """Return the source+relation branch, without implying a reverse edge."""
        if source_h.ndim != 2 or source_h.shape[1] != self.d:
            raise ValueError("source_h must be a matrix with d feature columns")
        if not isinstance(relation_id, int) or not 0 <= relation_id < len(self.relation_text):
            raise ValueError("relation_id must be a valid scalar relation index")
        with torch.autocast(device_type=source_h.device.type, enabled=False):
            relation = self.relation_projector(self.relation_text[relation_id]).expand(len(source_h), -1)
            return self.fusion_module(source_h.float(), relation)

    def disease_gene_scores(self, joint_h):
        """All-gene scores for supplemental *training-link* AUROC/AP only.

        These scaled cosines evaluate only source+relation -> gene, whereas
        training randomly conditions either side and uses symmetric batches.
        The supplied graph was used for training; this is not held-out link
        prediction and is not a clinical diagnosis AUROC.
        """
        self._check_h(joint_h)
        with torch.autocast(device_type=joint_h.device.type, enabled=False):
            query = self.relation_query(joint_h[self.n_genes:], relation_id=7)
            return self.logit_scale * F.normalize(query, dim=-1) @ F.normalize(joint_h[:self.n_genes].float(), dim=-1).T
