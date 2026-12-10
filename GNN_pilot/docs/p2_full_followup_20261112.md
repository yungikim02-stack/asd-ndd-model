# P2 · Full-cohort analysis and follow-up validation

Design frozen on **2026-11-12** under protocol `p2_full_followup_v1`, revision 1.1. [Frozen configuration](../P2/configs/p2_full_followup_20261112.json)

P2 covers the full original Velmeshev and Perez singlet datasets. Existing P1 outputs and earlier results are retained. The supervisor runs new Velmeshev training, follow-up analyses and tests for both datasets, and final reporting. Runs and outputs are designated complete after verification.

## Data and models

| Item | Velmeshev | Perez |
|---|---|---|
| Original cells | All **99,634** | All **97,412** |
| Original annotations | 17 cell types | 11 cell types |
| Context | 40,510 ACC and 59,124 PFC cells | 21,037 cells at 50 DIV, 45,275 at 100 DIV, and 31,100 at 150 DIV |
| Groups | 31 donors, 15 ASD and 16 control | Six iPSC lines, three Dup15q and three control |
| Splits | Label-blind KFold3 with shuffle and seed 20261105 after sorting donor IDs | Retain the nine existing leave-pair-out splits |
| Context within splits | ACC and PFC from one donor stay together | All DIVs from one line stay together |
| Primary diagnosis types | 17 fixed types using donors eligible at a minimum of 20 cells | 10 fixed types with at least 20 cells in all six lines. AST is included in the embedding and excluded from diagnosis evaluation |
| Context-specific evaluation | 15 eligible ACC types and 16 PFC types | 4 types at 50 DIV, 8 at 100 DIV, and 8 at 150 DIV |
| Neural training runs | 6 models × 3 folds × 3 seeds = **54** | **162** in the full-DIV run |

Both datasets compare **scNET, scGNN 2.0, scGAE, and CGCompass**, trained **GCN and MLP** baselines, and a fixed **PCA50** reference. The default uses 512 genes and a 32-dimensional embedding. CGCompass uses 128 of those genes plus CLS and a 64-dimensional embedding. All source cells remain in the embeddings. The evaluation tables record unsupported types and groups as NA with a reason.

Velmeshev training samples up to two training donors uniformly for each type and class and up to eight cells per donor. All eligible donors can enter the repeated sampling, and the exposure counts are audited. The models use a common BCE-plus-ranking objective, AdamW, and **3,000 updates × three seeds**. At fixed logits, the expected donor-loss and gradient estimators recover the full-donor objective. Stochastic forwards and learning trajectories can still differ from full-bag execution for models with BatchNorm, including CGCompass. All compared models use the same minibatch rules and seeds.

## Follow-up 1 · Observed target expression

- Sum original raw counts per **donor or line × cell type × region or DIV**. Retain pseudobulk counts for all features and the numbers of cells with detected expression.
- Velmeshev targets are **CHD8, SHANK3, SYNGAP1, and ARID1B**. Perez targets are **UBE3A, GABRB3, GABRA5, and GABRG3**.
- The primary test is a condition-only NB Wald test with poscounts size factors. It requires at least 20 cells per group, three groups per condition, and the prespecified count support.
- Age, sex, PMI, RIN, and batch adjustments belong to a separate prespecified secondary model. Report NA when sample size, missingness, or rank prevent fitting. RIN can vary by region or sample, so check it at the corresponding level.
- The full-cohort NB results describe observed expression associations. Subsequent marker and direction selection uses **only training-fold pseudobulk profiles**.

The counts and design follow the [DESeq2 vignette](https://www.bioconductor.org/packages/devel/bioc/vignettes/DESeq2/inst/doc/DESeq2.html). Statistics run in a separate `.envs/stats/` environment.

## Follow-up 2 · Disease markers and single-gene input sensitivity

Retain cell-type-marker C3 and add **disease-marker C3′**. Training profiles identify up to 10 upregulated and 10 downregulated genes from the shared 128-gene panel. Exclude the eight prespecified single-gene targets from marker selection. The primary signature multiplies upregulated genes by 1.5 and downregulated genes by 0.5. Secondary factors are 2 and 0.25, and the reverse-direction signature is evaluated as well.

C4 keeps the original single-gene multipliers and records how each relates to the observed training expression direction. Use up to two fixed queries per evaluation group, type, and context and 20 controls matched on the actual RNA increase or decrease. Query and control selection are fixed across model and training-seed performance.

The outputs include the following.

- **Signed projection delta** `(z_modified − z_original) · u`, where u is the unit disease axis estimated from training data.
- **Difference from controls** given by the target delta minus the mean delta of controls matched on the actual count change.
- **Percentile** as the relative rank within the control distribution.
- Actual zero change, no detected expression, insufficient controls, undefined axes, unchanged CGCompass bins, control gene IDs, and RNA mass.

Raw projections use different units across models. The saved results cover both fixed and recomputed library sizes. Comparisons with matched genes are descriptive because the biological targets were selected in advance.

## Follow-up 3 · Disease-axis and cell-type information decomposition

Standardize on training references and form a unit axis from the average diagnostic difference with equal weighting across donors and types. Compute held-out cell-type BA and macro-F1, kNN, and diagnosis AUROC in the **original representation, one-dimensional disease-axis component, and orthogonal residual**.

The primary kNN evaluation uses Euclidean distance with k=30 across all three spaces. k=10 and k=50 are secondary. Cosine is a secondary measure for the original and residual spaces. It is NA in one dimension because it reduces to two directions. Results using only same-condition references are reported separately from those using all conditions.

The decomposition distinguishes a loss of cell-type information from changes in neighbor geometry despite preserved cell-type classification. Removing one linear axis can leave other diagnosis information. Report NA for undefined axes or insufficient marker profiles.

## Follow-up 4 · Prespecified hypotheses and FDR

| Test family | Planned tests for Velmeshev | Planned tests for Perez |
|---|---:|---:|
| Primary target NB by type and region or DIV | 136 | 132 |
| Covariate-adjusted secondary NB | 136 | 132 |
| Held-out macro AUROC by model and context | 21 | 28 |
| Secondary held-out AUROC by model, type, and context | 357 | 308 |

Apply **BH-FDR** and the more conservative **BY** correction for arbitrary dependence within each dataset and family. Unavailable p- and q-values stay NA in the report. The adjustment uses p=1 for those tests to retain the planned family size. Pooled pseudobulk is a separate descriptive secondary analysis.

A global CV permutation test requires refitting the supervised encoder and downstream estimator for each permutation. The [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.permutation_test_score.html) also specifies refitting the estimator for CV permutation tests.

This conditional test permutes **only labels of the evaluation donors in the current fold**. Enumerate the exact null including the observed assignment, retaining assignments that reproduce the original split and eligibility across all types. Training labels, the current fold's model, and its probe are fixed. Fold p-values use the Bonferroni minimum procedure, testing for prediction association in at least one held-out fold.

Velmeshev has 17/330, 80/210, and 48/210 admissible assignments across the three folds. Holding fixed the nine label-defined Perez leave-pair-out splits leaves one admissible assignment per fold, so p=1. The report includes test resolution and the selection conditions.

## Output paths and session-independent execution

| Purpose | Absolute path |
|---|---|
| Full workflow status | `/workspace/asd-ndd-model/Common/reports/p2_full_followup_20261112/status.json` |
| Supervisor log | `/workspace/asd-ndd-model/Common/reports/p2_full_followup_20261112/supervisor.log` |
| Prepared Velmeshev data | `/workspace/asd-ndd-model/Common/data/metadata/gnn_benchmark_velmeshev_full_v1/velmeshev/` |
| New Velmeshev runs | `/workspace/asd-ndd-model/GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261112_velmeshev_all_regions/` |
| Follow-up analyses for both datasets | `/workspace/asd-ndd-model/GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112/` |
| Pseudobulk inputs | `/workspace/asd-ndd-model/Common/data/metadata/p2_full_pseudobulk_v1/` |

The project links Velmeshev preparation matrices, the statistics environment, and follow-up outputs to their task storage under `/inputs/research-storage/`. Velmeshev model outputs go to a new local run directory. SHA-verified lossless archives reduce storage for completed forward caches while preserving weights, embeddings, and effects tables.

The `asd-ndd-p2-full-followup.service` and `asd-ndd-p2-perez-full.service` user services use `Linger=yes` to continue after logout. The run used CPU fallback during a GPU driver issue. Only GPU1 was eligible for reuse after recovery. GPU0 and other jobs were left in place.

```bash
systemctl --user status asd-ndd-p2-full-followup.service
cat '/workspace/asd-ndd-model/Common/reports/p2_full_followup_20261112/status.json'
tail -f '/workspace/asd-ndd-model/Common/reports/p2_full_followup_20261112/supervisor.log'
```

The full-cohort supervisor owns the combined report, so the Perez-only updater leaves the earlier Velmeshev subset results in their historical reports. The combined P2 reports and figures are updated after work on both datasets and all follow-up analyses passes independent verification.
