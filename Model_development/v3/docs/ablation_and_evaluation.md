# Removing GNN message passing from v1

This experiment removes both GNN message-passing layers from the v1 true-edge model and measures diagnosis performance and cell representations on the same task.

## 1. Architectural change

v1 projects BioBERT features to 128 dimensions. Each of two message-passing blocks transforms and aggregates GG and DG neighbors separately, then applies a residual connection, GELU, dropout, and LayerNorm. v3 removes the two blocks and uses the input projection output directly as the node vector.

```text
v1: text → input projection → relation-specific neighbor update → relation-specific neighbor update → node vector
v3: text → input projection                                                                     → node vector
```

The input projection is `Linear(768,128) → LayerNorm → GELU`. Initialize v1 with the same seed and retain the shared module to match initialization of parameters present in both versions. The reference model uses two message-passing layers. v3 uses zero.

v3 reuses v1 feature reconstruction, attribute alignment, relation contrast, and frozen-prior export. Edge lists still define positive pairs and exclude known neighbors from negative sampling. v3's node forward pass does not aggregate neighbors.

## 2. Shared training objectives

```text
E1 = cosine reconstruction of text features for all nodes
   + 0.1 × gene/disease attribute contrastive loss
   + GG relation contrastive loss
   + DG relation contrastive loss

E2 = class-balanced classification CE
   + 0.1 × donor supervised contrastive loss
```

E1 uses external knowledge only. The model contrasts queries conditioned on GG or DG relation descriptions with the associated node vectors. Patient RNA and individual diagnoses are excluded. Gene–gene contrast remains part of the shared v1 objective.

E2 positives are different donors with the same diagnosis, cell type, and region. SupCon uses a separate `128→128→64` projection. Classification averages embeddings within donor/type/region and compares them against 13 disease prototypes and a learned Control prototype. The disease vectors stay frozen and a shared linear projection and temperature are learned. This is the v1 objective rather than v2's donor→disease prototype NCE.

## 3. Shared inputs and training

- Retain all 20,610,023 singlet cells and 78,414 genes, with the original annotations and global row order.
- Retain the original 14 diagnoses and the 1,271 training, 364 validation, and 185 test donor groups.
- Use the same BioBERT features, 183,441 GG and 8,660 DG relations, disease descriptions, and relation descriptions.
- Run E1 for 1,000 updates with seed 20261126 and E2 for 2,580 updates per original seed.
- Retain v1's E2 sampler, scaling, learning rate, loss weights, maximum 32 cells per bag, and full-validation selection policy.
- Training uses the prespecified bag sampler for each seed. Final validation and test group averages include all eligible cells in each group.

The three saved v1 true-edge runs are reused. v3 trains one condition with three new runs. A shared fixed cell panel is sampled from each model's primary-seed full-cell embeddings.

## 4. Evaluation and reporting

The primary endpoint is **14-class macro OVR AUROC** across 185 test donor groups. Additional outcomes are balanced accuracy, macro F1, Control recall, confusion matrices, and disease-versus-Control conditional AUROC. Within a donor, donor/type/region group probabilities are averaged equally.

kNN retains the original 16,000-cell panel, 4,000 queries, cosine k=10, 30, and 50, and exclusion of neighbors from the same donor. The primary comparison uses 454 test queries and 10,905 training reference cells. It averages donors within cell type and then weights types equally. UMAP is fitted independently for each model. Coordinates and distances are specific to each panel.

The report distinguishes three-seed means ± standard deviations from the primary-seed paired donor comparison. For the 95% interval of `v3−v1`, it uses 1,999 diagnosis-stratified donor bootstrap draws shared by both models. One exact McNemar test compares correct and incorrect predictions.

## 5. Interpretation

Removing the GNN blocks removes message passing along with the blocks' parameters, dropout, and normalization. The comparison estimates the effect of the full blocks under the shared protocol.

The ablation reuses the original test split for all three seeds. Study source and diagnosis are associated, and person-level overlap between canonical and source donor identifiers remains unverified.

Macro AUROC and Control recall measure different aspects of performance, so both are reported. v3 retains relation contrast without message passing and does not reproduce MAP-KG's original multimodal inputs or gated relation composition.
