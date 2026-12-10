# P2 full-cohort follow-up · Pseudobulk and statistical testing

The expression-direction and diagnosis-prediction tests follow revision 1.1 of the [official configuration](../P2/configs/p2_full_followup_20261112.json), frozen before examining the results. The JSON alongside this document is a reference copy. Runs use the official configuration.

## 1. Data

| Item | Velmeshev | Perez |
| --- | --- | --- |
| All singlet cells | 99,634 | 97,412 |
| Original gene features | 65,217 | 36,601 |
| Comparison groups | 31 donors | Six iPSC lines |
| Original cell types | 17 | 11 |
| Contexts analyzed separately | ACC, PFC | 50, 100, and 150 DIV |
| Prespecified targets | CHD8, SHANK3, SYNGAP1, ARID1B | UBE3A, GABRB3, GABRA5, GABRG3 |

All source cells and gene columns are retained. For testing, sum the counts of columns with the same gene name and retain the original column information. Unnamed columns retain their source feature IDs. Read the source H5AD without modifying it and verify its hashes and total counts before and after preparation.

The analysis of Perez assumes line-level independence. It is unverified whether the six lines came from six different people.

## 2. Pseudobulk per donor or line

For example, sum the raw counts by gene across L2/3 neurons from one donor's ACC. Each **donor × cell type × region** contributes one sample. For Perez, use **line × cell type × DIV**. The group counts, rather than the numbers of cells, determine independent replication.

The prepared tables contain 690 Velmeshev and 178 Perez profiles. Save all observed groups and require at least 20 cells in each group at test time. For pooled-context analysis, sum counts across contexts within each donor or line first.

Expression differences are estimated with a negative binomial model in PyDESeq2 0.5.2. Raw counts and `poscounts` size factors account for library size. The model yields the disease-versus-control log2 fold change and Wald test. See the [DESeq2 vignette](https://bioconductor.org/packages/release/bioc/vignettes/DESeq2/inst/doc/DESeq2.html) and [PyDESeq2 0.5.2 source](https://github.com/owkin/PyDESeq2/blob/v0.5.2/pydeseq2/dds.py).

Each test requires the following.

- At least three independent groups per condition with at least 20 cells each.
- Gene count of at least 10 in at least three pseudobulk samples.
- An identifiable design matrix and at least three residual degrees of freedom.
- An `NA` p-value and a reason when a requirement is unmet.
- Cook's-distance filtering of p-values. Independent filtering, LFC shrinkage, and outlier count replacement and refitting were disabled.

The primary design is `~ condition`. Secondary models adjust for age, sex, PMI, RIN, capture batch, and sequencing batch in Velmeshev and for sex and both batches in Perez. A pooled profile with multiple batches uses cell-count-weighted batch proportions. Constant terms are recorded and dropped. Missing data, perfect confounding, or rank deficiency yield `NA`. Covariates are prespecified. Effects of perfectly confounded batch and condition are not separately identifiable. [DESeq2 design-matrix guidance](https://bioconductor.org/packages/release/bioc/vignettes/DESeq2/inst/doc/DESeq2.html)

Estimates for all genes are saved. Formal multiplicity correction applies to the four prespecified targets per dataset. Other gene-level p-values are exploratory. The pooled-context NB results provide descriptive expression directions and add no formal test family.

## 3. Conditional diagnosis AUROC in held-out groups

P2 trains the encoder with diagnoses. Permuting labels across all donors after training leaves the original labels encoded in the fitted model. Permutation testing the full learning procedure requires rerunning splitting, training, and prediction. [Ojala and Garriga, 2010](https://www.jmlr.org/papers/v11/ojala10a.html)

The conditional test permutes **only the evaluation labels in one fold**.

1. Freeze the current fold's encoder, training labels, train-only probe, and evaluation predictions.
2. Enumerate evaluation-label assignments that preserve the number of cases.
3. Retain assignments satisfying the original split-selection and eligibility rules across all types and contexts.
4. Recompute the current fold's AUROC for each assignment using only predictions from that fold.
5. The exact p-value is the proportion of admissible assignments with AUROC at least as high as observed. Include the observed assignment.
6. Combine fold p-values as `min(1, planned fold count × minimum p-value)`. Treat unavailable fold p-values as 1 in this calculation.

The primary statistic averages AUROC across seeds and then equally across the fixed eligible cell types. Velmeshev has 17 pooled, 15 ACC, and 16 PFC types. Perez has 10 pooled types and 4, 8, and 8 types at 50, 100, and 150 DIV. All cells and embeddings from the original 17 or 11 types are retained.

The hypothesis concerns **prediction–diagnosis association in at least one evaluation fold given the fixed training and selection conditions**. Its interpretation requires donor or line label exchangeability conditional on the fixed counts, annotations, and selection. The procedure tests an association rather than comparative model performance or a causal effect.

The Velmeshev split uses label-blind KFold with three splits on sorted donor IDs and fixed seed 20261105. The eligibility constraints leave 17, 80, and 48 admissible assignments across folds. These counts were determined from cohort support before examining model performance.

Perez's nine existing leave-one-line-per-condition-out splits use labels for selection. Preserving that selection leaves only the observed assignment in each fold, so p=1. The conditional test has no power under these constraints. A global p-value would require a separate study that retrains the encoder for each label permutation.

## 4. Formal hypotheses and multiplicity

| Family | Question | Velmeshev | Perez |
| --- | --- | ---: | ---: |
| `target_nb_primary` | Does target expression differ between disease and control? | 4 genes × 17 types × 2 regions = 136 | 4 × 11 × 3 DIV = 132 |
| `target_nb_adjusted_secondary` | Is there an expression difference after prespecified adjustment? | 136 | 132 |
| `heldout_macro_AUROC_primary` | Does each model's fixed-type average diagnosis prediction show an association in an evaluation fold? | 7 models × 3 contexts = 21 | 7 × 4 = 28 |
| `heldout_type_AUROC_secondary` | Is there a held-out association for each model, type, and context? | 7 × 17 × 3 = 357 | 7 × 11 × 4 = 308 |

Compute BH and BY q-values within each dataset and test family. An unavailable hypothesis enters the correction as p=1 to retain the planned denominator, while its reported p and q stay `NA`. The BH guarantee requires independence or specific positive dependence. BY is a more conservative secondary adjustment that allows arbitrary dependence. [SciPy BH and BY documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.false_discovery_control.html)

The current tests enumerate all admissible assignments. A future separately approved Monte Carlo test would use `p=(b+1)/(B+1)`, which excludes p=0. [Phipson and Smyth](https://arxiv.org/abs/1603.05766)

## 5. Relating expression direction to input perturbation

Full-cohort NB log2 fold changes describe observed RNA increases or decreases. The analysis does not identify causal effects of variants or the direction of protein-function loss. The prior RNA direction for each target is `unknown`.

C3′ marker selection and direction use **only training donors in the current fold**. Pool contexts within each donor, take equally weighted donor CP10K means, and use `log2((disease mean + 0.01)/(control mean + 0.01))` to determine direction. This is a descriptive marker-selection statistic. Require at least two training groups per condition and gene detection in at least two training donors.

C3′, C4, and disease/cell-type axis decomposition record signed shift, differences from control genes, relative rank, actual count change, and no-op rates. Control genes are matched comparators. Repeated folds and seeds reuse the same people or lines. Reporting therefore uses descriptive control percentiles without cell-level t-tests or a simple sign-flip test over all folds.

## 6. Code, environment, and outputs

The project path convention is `/workspace/asd-ndd-model`.

- Shared statistics [p2_full_stats.py](../../Common/src/asd_ndd/gnn_benchmark/p2_full_stats.py)
- Raw aggregation and NB [114_p2_full_pseudobulk.py](../scripts/02_evaluation/followup.py)
- Formal testing [116_p2_full_formal_tests.py](../scripts/02_evaluation/followup.py)
- Isolated NB environment `/workspace/asd-ndd-model/.envs/stats` with Python 3.10 and PyDESeq2 0.5.2. The analysis and GNN environments are separate.
- Pseudobulk counts in `/workspace/asd-ndd-model/Common/data/metadata/p2_full_pseudobulk_v1/{velmeshev,perez}`
- Dataset results in `/workspace/asd-ndd-model/GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112/{velmeshev,perez}`

Within each dataset, `01_pseudobulk/tables/target_directions.tsv` records the target direction, p/q, and reasons for unavailable results. `all_gene_results.tsv.gz` contains all gene-level NB estimates. The four complete test families are in `04_formal_tests/tables/hypothesis_tests.tsv`. Conditional fold tests and counts of admissible assignments are in `fold_tests.tsv`.

Completion files record configuration, source, input, and output hashes. Completed strata are reused after hash verification. Preparation, isolation of the environment, and synthetic-data checks are documented in `/workspace/asd-ndd-model/Common/provenance/p2_full_statistics_20261112`.
