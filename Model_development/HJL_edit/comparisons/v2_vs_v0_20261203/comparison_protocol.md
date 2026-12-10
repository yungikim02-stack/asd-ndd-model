# Matched comparison of the original v2 and HJL v0

This comparison was planned on December 3, 2026, after reviewing the modified v0 validation results. The training, selection, and evaluation procedures below were fixed before the original v2 baseline produced final results.

Archived runs did not combine the same raw RNA, Transformer, text and graph prior, and ASD anchor. The comparison therefore retrains the original v2 under matched conditions.

## Models

- The v2 baseline uses the original GenePriorEncoder, CellModel, and AnchorLoss, with 3,000 genes, 28,772 directed GG message edges, and 7 relation types. The ASD anchor uses 113 positives and 267 negatives. The original constructor order and seeded initialization are retained.
- The modified v0 model is the completed `v0_transformer_both_raw_s0` run. It adds ASD and Dup15q nodes and DG/GD messages, and replaces the ASD anchor with contrastive supervision over 445 external DG pairs.
- The comparison tests the combined change in nodes, messages, and contrastive supervision.

## Shared training conditions

Both runs use the original 73,340 cells, the same 3,000 genes and cell order, and the original donor split. Train, validation, and test contain 44,038, 13,126, and 16,176 cells across 57, 19, and 20 donors, respectively. Counts are normalized to CP10k over the full gene set and log1p-transformed before selecting the 3,000 columns. The baseline uses a local cache of the original loader output, checked for file identity, gene order, metadata arrays, and donor split.

Both models use a four-layer Transformer, a 128-dimensional prior, 64-dimensional cell embeddings, 5 metadata tokens, seed 0, 8 epochs, batches of 16, and 22,024 updates. Shared settings are AdamW with lr 0.0003 and weight decay 0.01, OneCycleLR, a mask fraction of 0.15, gradient clipping at 1, and a BF16 cell encoder. The original v2 anchor and loss remain in FP32. The original initialization procedure is retained for the baseline. The two architectures still differ in their initialized weights and dropout draws.

For both models, the selected checkpoint is the epoch with the lowest validation masked RNA reconstruction MSE. Donor AUROC and test results are reserved for evaluation. Model construction and numerical checks verify the original v2 parameters, ASD description, and risk/control gene split.

## Shared evaluation

The primary endpoint is validation donor-level ASD–Control AUROC. For each cell type, each model defines its ASD−Control axis using the same training donors. Cells are averaged per donor before computing equally weighted donor centroids. The same validation donors are evaluated in both models under the same cell-type and minimum-10-cell criteria. Mixed-diagnosis donors and donors with Dup15q are excluded from both. Axis direction is fixed on the training split.

Test diagnosis AUROC is computed identically after both models are fixed. It is exploratory because the comparison was planned after reviewing the modified model's validation results. RNA reconstruction MSE and cell-type accuracy are also compared across the full splits, using the evaluation samples appropriate to those endpoints.

Every difference is `modified v0 − original v2`. The model comparison uses the evaluation endpoints above. Training-edge AUROC and the absolute total loss describe the respective training objectives.

## Donor-level uncertainty

The diagnosis-stratified donor bootstrap uses 1,999 resamples and seed 20261203. Each draw is shared by both models and all cell types. The 95% percentile interval captures uncertainty across evaluation donors conditional on the two fixed models and axes fitted on the training split. It excludes training-seed variability and multiplicity adjustment.

Each architecture ran once with seed 0. The observed differences apply to those runs and to the combined architectural change.

## Run records

`configs/baseline_v2_raw_s0.json`, `inputs/source_manifest.json`, and `reports/comparison_preflight.json` record the settings, hashes of the original anchor files, and the alignment check for all 73,340 rows. The baseline run's `protocol.json` and checkpoint record its configuration, initialization, and resumption state.
