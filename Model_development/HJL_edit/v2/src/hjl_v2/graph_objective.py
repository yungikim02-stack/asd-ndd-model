"""HJL v2 graph contrast: unchanged MAP GG, adjacency-based multi-positive DG.

The mathematical reference is ``MAGIC-AI4Med/MAP``, MAP-KG/model/model.py:
GatedFusion (54--82), SoftCrossEntropy (265--272), and forward (296--361).
This adapts that objective to fixed LangCell features and disease/gene nodes;
it is not a reproduction of MAP's multimodal encoders or dataset sampler.

The GG objective retains original MAP's sampled, corresponding-endpoint
identity positives, column-L2 labels and directly multiplied learnable scale.
The DG objective is a separate HJL v2 adaptation: one disease+relation query
scores all unique gene nodes, with a uniform probability target over all known
neighbours of that disease. Disease losses receive equal weight. Unlinked
candidate genes are not experimentally established biological negatives.

DG_CL is ordinary multi-positive cross entropy. Its target entropy is reported
separately, along with DG_KL = DG_CL - target entropy. This subtraction changes
only the reference value, not gradients; a positive raw-CE floor is expected.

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
    """Unchanged MAP GG batches plus full-candidate disease-to-gene contrast.

    Graph parsing preserves the original HJL relation namespace: genes occupy
    0..G-1 and diseases G..G+D-1. PPI pairs are canonicalized; biological TF
    directions remain; synthetic inverse tables must mirror their forwards.

    GG uses the original MAP sampler and symmetric endpoint-identity loss.
    DG uses every known unique type-7 disease/gene pair. Each disease has one
    query from its representation and the type-7 relation, and scores all G
    genes. All its linked genes are positives, each weighted 1/positive_count.
    The D per-disease cross entropies are averaged, so an edge-rich disease
    does not automatically dominate. There is no reverse gene-to-disease DG
    softmax, random DG mode, or DG edge-batch sampling in forward().

    Confidence weights remain validated but do not change either objective.
    The fusion topology and shared directly multiplied learnable logit scale
    are unchanged from v1. DG adds only graph-derived buffers, no parameters.
    DG cosine normalization uses an explicit norm floor: the 106 missing-text
    fallback rows start at zero, where the usual eps1e-12 Jacobian would amplify
    their gradients by 1e12. The floor leaves ordinary norm~11 gene rows alone;
    it changes only DG zero/near-zero normalization. GG normalization is intact.
    """

    def __init__(self, graph, relation_text, n_genes, n_diseases, d=128,
                 sample_size=128, mode_threshold=.5, dg_norm_floor=.1):
        super().__init__()
        if not all(isinstance(x, int) and x > 0 for x in (n_genes, n_diseases, d, sample_size)):
            raise ValueError("node counts, d and sample_size must be positive integers")
        if not math.isfinite(mode_threshold) or not 0 <= mode_threshold <= 1:
            raise ValueError("mode_threshold must be in [0, 1]")
        if isinstance(dg_norm_floor, bool) or not math.isfinite(dg_norm_floor) or dg_norm_floor <= 0:
            raise ValueError("dg_norm_floor must be finite and positive")
        self.dg_norm_floor = float(dg_norm_floor)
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
        # One target entry per known association, even if the source table
        # repeats a mirrored disease/gene pair. Duplicate records must not
        # increase that gene's probability target or a disease's weight.
        dg_pairs = torch.unique(pairs(7), dim=0, sorted=True)
        dg_edges = torch.cat((dg_pairs, torch.full((len(dg_pairs), 1), 7, dtype=torch.long)), dim=1)
        positive_mask = torch.zeros((n_diseases, n_genes), dtype=torch.bool)
        if len(dg_pairs):
            positive_mask[dg_pairs[:, 0] - n_genes, dg_pairs[:, 1]] = True
        positive_counts = positive_mask.sum(dim=1)
        if (positive_counts == 0).any():
            raise ValueError("Every disease must have at least one known DG positive")
        if (positive_counts == n_genes).any():
            raise ValueError("Every disease must have at least one unlinked comparison candidate")
        targets = positive_mask.float() / positive_counts[:, None]
        entropy = positive_counts.float().log()
        self.register_buffer("gg_edge_records", gg_edges)
        self.register_buffer("dg_edge_records", dg_edges)
        self.register_buffer("dg_positive_mask", positive_mask)
        self.register_buffer("dg_positive_counts", positive_counts)
        self.register_buffer("dg_targets", targets)
        self.register_buffer("dg_target_entropy", entropy)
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

    def dg_objective(self, joint_h):
        """Uniform all-neighbour CE for each disease, then a disease macro mean.

        Other known positive genes remain in the common softmax denominator,
        as in standard multi-positive CE. They are also target positives; this
        is not the separately proposed negative-only-denominator objective.
        Target entropy is a parameter-independent constant, so reporting KL
        does not introduce an extra training term or alter CE gradients.
        """
        self._check_h(joint_h)
        logits = self.disease_gene_scores(joint_h)
        with torch.autocast(device_type=joint_h.device.type, enabled=False):
            log_probability = F.log_softmax(logits.float(), dim=1)
            ce_per_disease = -(self.dg_targets * log_probability).sum(dim=1)
            entropy_per_disease = self.dg_target_entropy
            kl_per_disease = ce_per_disease - entropy_per_disease
        return {"loss": ce_per_disease.mean(), "ce": ce_per_disease.mean(),
                "entropy": entropy_per_disease.mean(), "kl": kl_per_disease.mean(),
                "ce_per_disease": ce_per_disease,
                "entropy_per_disease": entropy_per_disease,
                "kl_per_disease": kl_per_disease,
                "logits": logits, "targets": self.dg_targets,
                "positive_counts": self.dg_positive_counts}

    def forward(self, joint_h, *, generator=None):
        self._check_h(joint_h)
        records, modes = self._sample_group("gg", generator)
        gg = self.batch_objective(joint_h, records, modes)
        dg = self.dg_objective(joint_h)
        result = {"gg_loss": gg["loss"], "gg_edges": len(records),
                  "gg_positive_pairs": int((gg["labels"] > 0).sum().detach()),
                  "gg_source_conditioned": int(modes.sum()),
                  "dg_loss": dg["loss"], "dg_ce": dg["ce"],
                  "dg_entropy": dg["entropy"], "dg_kl": dg["kl"],
                  "dg_ce_per_disease": dg["ce_per_disease"],
                  "dg_entropy_per_disease": dg["entropy_per_disease"],
                  "dg_kl_per_disease": dg["kl_per_disease"],
                  "dg_positive_counts": dg["positive_counts"],
                  "dg_edges": len(self.dg_edge_records),
                  "dg_positive_pairs": int(self.dg_positive_counts.sum()),
                  "dg_source_conditioned": self.n_diseases,
                  "dg_queries": self.n_diseases,
                  "dg_candidate_genes": self.n_genes}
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
        """Full D-by-G logits used by training and training-link diagnostics.

        Each row has one disease+relation query. The supplied associations are
        training edges; diagnostics on them are not held-out link prediction
        and are not clinical donor diagnosis AUROC.
        """
        self._check_h(joint_h)
        with torch.autocast(device_type=joint_h.device.type, enabled=False):
            query = self.relation_query(joint_h[self.n_genes:], relation_id=7)
            return self.logit_scale * F.normalize(query, dim=-1, eps=self.dg_norm_floor) @ F.normalize(
                joint_h[:self.n_genes].float(), dim=-1, eps=self.dg_norm_floor).T
