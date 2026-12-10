# v2 architecture and evaluation protocol

v2 asks **whether a Transformer improves over an MLP with the same disease-aware inputs and contrastive supervision**, and **whether true disease memory improves over random memory**. Every new contrastive term uses disease information.

## 1. Learning gene and disease knowledge

The graph includes 78,414 genes and 13 external disease nodes. It uses 183,441 gene–gene relations and 8,660 disease–gene relations supported by direct human genetics evidence. External descriptions use the existing validated frozen BioBERT assets.

The E1 objective has three terms.

```text
L_E1 = cosine reconstruction of gene features
     + 0.1 × NCE between disease graph and description views
     + multi-positive NCE from disease queries to related genes
```

The first term reconstructs features. Both contrastive terms use disease anchors. Known disease–gene links are treated as positives within the candidate set. This design excludes gene–gene and gene-only attribute contrastive terms, as well as patient RNA and individual diagnosis labels.

## 2. Expression evidence across all genes

Let `H_g` be the frozen E1 gene vector, `P_d` the disease vector, and `x_cg=log1p(count_cg×10000/library_c)` the cell's expression weight for gene g.

```text
a_dg = exp(cos(P_d,H_g)/0.1 - max_g cos(P_d,H_g)/0.1)

global_c    = Σ_g x_cg H_g / Σ_g x_cg
evidence_cd = Σ_g x_cg a_dg H_g / Σ_g x_cg a_dg
```

The disease-specific constant shift cancels in the numerator and denominator. This computes attention pooling using a fixed disease query and log-expression weights. It includes all 78,414 genes, with zero weight for zero counts.

Each cell stores one global and 13 disease-specific readouts, for 14×128=1,792 float32 values. All three conditions reuse the approximately 147.7 GB cache. Normalization denominators are computed separately for every cell and disease. Scaling statistics use training donors only and balance donors, cell types, and regions as in the original protocol.

**Gene attention pooling uses fixed scores.** This avoids learning a 78,414×78,414 self-attention matrix across the 20.61 million cells. The architecture uses disease queries rather than the original MAP drug-token sequence.

## 3. Fusion and diagnosis supervision

The input sequence contains 29 tokens: 14 expression readouts, 14 memory tokens for the 13 diagnoses and Control, and one shared CELL token. Token type and disease slot have separate identifiers. All memory tokens are supplied independently of the target label.

- The MLP flattens and fuses the same tokens.
- The Transformer has 2 layers, 4 heads, width 128, and an FFN width of 512.
- The random-memory condition uses fixed vectors from an independent RNG for its input memory. True and random memory have matched L2 scales and training initializations.

Average the 128-dimensional CELL output within each donor/type/region bag. Separate heads compute classification CE and disease NCE.

```text
L_E2 = class-balanced clinical CE
     + 0.1 × NCE(projection(donor CELL), true disease/Control anchors)
```

Control memory and the Control NCE anchor share one learned parameter. The 13 disease anchors are frozen E1 vectors. The random-input condition still uses the true disease anchors for NCE, which is standard cross-entropy over cosine logits. Individual diagnosis `y` enters only as the loss target.

## 4. Training budget and storage

E1 runs once for 1,000 updates. E2 runs for 2,580 updates per condition and seed, for nine runs across three conditions and three seeds. The update budget is fixed. Conditions sharing a seed use the same donor and cell schedule and initialization.

Each seed schedules up to 2,311,680 training rows before deduplication, about 16.57 GB of float32 payload. The loader sorts the rows while preserving master row IDs, loads them into RAM, and reuses them across all three conditions. Validation uses a shared row panel.

Select the checkpoint by macro donor/class CE on a fixed validation panel of up to 128 cells per donor/type/region. Panel sampling does not use diagnoses. Final validation and test evaluation and full-cell export for the primary seed use all eligible cells. The complete dataset is retained, while training and selection use the prespecified bags and panel.

## 5. Prespecified comparisons

| Comparison | Question |
|---|---|
| True-memory Transformer − MLP | Does fusion architecture matter with comparable parameter counts and the same inputs and loss? |
| True-memory Transformer − random-memory Transformer | Does the input knowledge memory add information beyond shared expression evidence and true-disease NCE? |

The primary endpoint is 14-class donor macro OVR AUROC. Secondary metrics include balanced accuracy, macro F1, and Control recall. Cell-type kNN uses the primary seed's label-free CELL space, the original panel of up to 16,000 reference cells and 4,000 query cells, same-donor exclusion, and cosine k=10, 30, and 50. The primary k=30 evaluation uses 454 test queries and 10,905 training reference cells. It averages donors within each cell type, then weights types equally.

The primary seed uses the same 1,999 diagnosis-stratified donor bootstrap draws in both comparisons. The individual 95% intervals are unadjusted. The two exact McNemar tests compare correct and incorrect predictions and use BH-FDR adjustment. They target a different endpoint from AUROC.

The three results for the original v1 true-edge model are provided for context. Its loss, inputs, classification head, and validation selection differ. This extension reused a test split examined in prior analyses.
