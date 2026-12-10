# HJL_edit

This project adapts the collaborator's `wordvec-disease` v2 cell model to incorporate disease–gene relationships into its gene prior and contrastive objective. The local experiments used authorized copies of the original code under each version's `vendor/` directory. This release contains the modified implementation under `src/` and requires the original model and inputs separately.

The first experimental model is [v0](v0/README.md). Its configuration is [v0_transformer_raw.json](v0/configs/v0_transformer_raw.json).

| Component | v0 setting |
|---|---|
| Cell model | Collaborator v2 Transformer, `prior=both` |
| Input | Original 73,340 cells and 96 donors, fixed set of 3,000 genes, original donor split |
| Conditioning tokens | Age, sex, region, species, and dataset |
| Joint prior | 3,000 gene nodes and two disease nodes, ASD and Dup15q, initialized from frozen LangCell features |
| Graph | Existing gene–gene (GG) relations and separate disease→gene and gene→disease relation types |
| Training loss | Masked RNA reconstruction, cell-type classification, and external disease–gene (DG) contrastive learning |
| Initial run | One Transformer condition, seed 0, 8 epochs, batch size 16 |

The DG objective treats known external associations as positives and compares them against all 3,000 genes. It replaces the ASD risk/control gene anchor loss. Individual diagnoses are reserved for evaluation and excluded from the input tokens and classification loss.

The [v0 README](v0/README.md) explains preparation, training and resumption, and records the edge counts, objective, and evaluation scope. The local vendor manifest recorded the provenance and SHA-256 of the original code copies.
