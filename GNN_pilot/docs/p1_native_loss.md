# P1 training and evaluation with native model objectives

Finalized November 12, 2026 · Run `run_20261111` · Workspace `/workspace/asd-ndd-model`

All 36 neural network fits, representation evaluations, and C3 and C4 tests were completed for Velmeshev and Perez. The independent review passed 34,559 checks. See the [execution history](execution_20261111.md) for the original proposal and subsequent corrections.

## 1. Research question and scope

Which GNN methods best represent cell type and diagnosis when each is trained with its native objective? The comparison covered scNET, scGNN 2.0, scGAE, and CGCompass, with GCN and MLP autoencoders as baselines. The two datasets, six conditions, and three seeds yielded **36 neural fits**, including 24 for the four GNNs. A single PCA50 fit per dataset served as an additional reference.

P1 uses compact adaptations with fixed gene panels, local contexts, smaller hidden layers, and limited training budgets. The original studies used larger models, global graphs, or large-scale pretraining.

Encoder training used no diagnosis labels. Trainable GNN, Transformer, and autoencoder weights were randomly initialized, including CGCompass with the default pretrained path disabled. External PPI, gene text, transcription factor, and chromosome relationship priors were used with their sources and hashes recorded. [P2](p2_diagnosis_loss.md) separately evaluates a shared diagnosis objective.

## 2. Data, gene panel, and information available to the models

| Item | Velmeshev | Perez |
|---|---|---|
| Input | `Common/data/processed/velmeshev2019_singlets.h5ad` | `Common/data/processed/perez2025_organoid_singlets.h5ad` |
| Primary subset | PFC L2/3, L4, and L5/6 | L2-3, L4, and L5-6 at 150 days in vitro |
| Cells and groups | 12,608 cells from 21 donors (12 ASD, 9 controls) | 10,148 cells from six lines (three Dup15q, three controls) |
| Evaluation splits | Existing three donor folds with `seed=20261105` | Nine leave-pair-out (LPO) splits |
| Training seeds | 20261111, 20261112, and 20261113 | Same |

Eligibility required at least 20 cells per group in each of the three cell types. The original `layers["counts"]`, `.X`, and annotations were preserved. The full singlet datasets contain 99,634 Velmeshev and 97,412 Perez cells. In Perez, each line is an evaluation group and can recur across LPO splits and training seeds. Line counts do not establish the number of independent people. Prepared inputs and splits record cell IDs, genes, folds, and manifests.

Common RNA inputs were `log1p` counts per 10,000, normalized by original full-library totals. A **512-gene panel** was selected using label-free highly variable gene (HVG) variance and the eight prespecified C4 targets. **CGCompass used 128 fixed genes from this panel plus CLS**. scNET applied context-specific gene standardization, scGAE used fixed global gene z-scores, and CGCompass applied 51-bin discretization. scGNN used the common logCP10K rather than its upstream raw-count `log1p` input.

### Context and graph construction

- Cells were sorted along the first component of label-free PCA15 and partitioned into **fixed 256-cell contexts**. The last context used distinct filler cells, which were excluded from the direct loss and final output.
- scNET, scGAE, and GCN used symmetrized PCA15 cell graphs with 25 nearest neighbors and self-loops within each context. scGNN updated the kNN graph from the stage-specific Feature AE representation within the same context.
- CGCompass operated on **a separate gene graph for each cell** with fixed transcription factor, coexpression, chromosome, and gene-to-CLS links.
- The HVGs used for PCA15 and the 512-gene model input serve different purposes. Cell graphs are local to their context.

### Transductive evaluation

Expression from the full primary subset for each dataset contributed to gene selection, graph construction, and encoder fitting. The probe scaler and classifier, C3 centroids, and C4 axes and matched controls used only training donor or line rows from each fold. Groups stayed together in the probe split.

This was a **transductive diagnosis-label holdout** because evaluation-group expression contributed to encoder and graph fitting. The encoders were fitted separately for the two datasets. The comparison therefore addresses diagnosis-label holdout within each dataset.

## 3. Models, losses, readouts, and optimizers

| Condition | Active training objectives | Final representation | Optimizer |
|---|---|---|---|
| scNET | PPI edge reconstruction, expression MSE, and Pearson/PPI regularization of reconstructed expression | Native cell branch, 32 dimensions | Adam, learning rate 1e-4, weight decay 1e-5 |
| scGNN 2.0 with GAT | Initial Feature and Graph AEs, then cluster, Feature, and Graph AEs across two EM cycles | GAT from the last completed cycle, 32 dimensions | Feature and cluster Adam at 1e-3, graph Adam at 1e-2 |
| scGAE representation | Expression MSE + 0.4 × adjacency MSE | Last linear GAT layer before clustering, 32 dimensions | TensorFlow Adam at 2e-3 |
| CGCompass | MVG masked MSE + MVC MSE + 10 × ECS + DAB batch cross-entropy | Unmasked L2-normalized CLS, 64 dimensions | Official Uni-Core 0.0.1 preset |

GCN and MLP autoencoders used expression reconstruction MSE and 32-dimensional outputs. PCA50 was fitted to the same cohort and 512-gene input. Representations were re-extracted in evaluation mode from the final checkpoints. For GPU-trained models, canonical embeddings were also extracted on CPU, matching the device used for primary evaluation and C3 and C4 callbacks.

### 3.1 scNET and scGNN adaptations

scNET retained the three native loss terms with epsilon stabilization for Pearson calculations at zero variance. Its fixed cell partitions define local graphs.

scGNN used `graph_AE_use_GAT=True` and the official default of unfitted TRS = 0, leaving LTMG unfitted. The initial Feature loss was 0.1 × sum MSE, the later Feature loss was sum MSE, the Graph loss was binary cross-entropy on adjacency, and the cluster AE used the native Celltype regularizer plus an L1 term. Each stage used a new optimizer. Feature weights were copied, and Graph AE weights were reinitialized. Frozen query inference used the stored Feature and cluster decoder chain and the final GAT.

The adaptation uses common logCP10K input, sparse row-average regularization, and a compact clustering controller. This avoids the incidental dense behavior of the upstream `np.matrix` product. Louvain k is recomputed every cycle with a cap of 30 before KMeans. The upstream `k_float` exponentially weighted moving average and post-clustering trim differ from this controller. This design was audited against source and numerical fixtures.

### 3.2 scGAE preprocessing correction

The final runs use **`preprocessing_backend=scgae_global_zscore_v1`**. Following the official `normalize(..., scale=True)`, per-gene means and sample standard deviations (ddof = 1) were computed in float64 across the label-free cohort. Zero standard deviations were replaced by one. The statistics were stored in the checkpoint and applied to the original inputs and C3 and C4 modified counts. The prepared logCP10K matrix stayed intact.

Earlier unscaled fits were archived and excluded from the final aggregation. This comparison used the representation stage, leaving the optional distance term and clustering/KL phase inactive.

### 3.3 CGCompass optimizer correction

The final runs use **`optimizer_backend=cgc_official_optimizer_v1`**, with `do_mvg/do_mvc/do_ecs/do_dab=True`, `do_cls/do_cce/explicit_zero_prob=False`, and an ECS threshold of 0.8. DAB used the technical batch label `batch_capture`. With `use_batch_labels=True` and `domain_spec_batchnorm=False`, batch labels were used by the native decoder and DAB.

The official cellClus and Uni-Core 0.0.1 FP32 Adam preset uses a learning rate of 1e-4, betas (0.9, 0.999), epsilon 1e-8, zero weight decay, and global gradient norm clipping at 1.0. It warms up for 500 calls, then uses the staircase decay

```text
1e-4 × 0.95 ** floor(total_completed_updates / 300)
```

The 3,000 optimizer calls include the initial scheduler call at learning rate zero, leaving 2,999 calls with nonzero learning rates.

Earlier generic Adam runs with a fixed 1e-3 learning rate and no clipping were archived and retrained with the official preset. The correction was specified independently of measured performance. Inputs, masking, loss, and readout were retained. The compact recipe uses 128 fixed genes, deterministic quantile tie handling, and Bernoulli masking with probability 0.4, excluding CLS. Upstream randomized ties and a fixed masking count limit exact numerical reproduction.

Upstream sources informed the four implementations. [scNET](https://github.com/madilabcode/scNET/blob/35ae4485cc411850c1b9c7335067f0b671fa38db/scNET/MultyGraphModel.py) · [scGNN 2.0](https://github.com/OSU-BMBL/scGNN2.0/blob/aa96aad4668ecde094bad88658b1dfc917447209/scGNN_v2.py) · [scGAE](https://github.com/ZixiangLuo1161/scGAE/blob/70e512f8590155537efad8dd9f7c29adfab33232/scgae.py) · [CGCompass preset](https://github.com/epang-ucas/Cell-Graph-Compass/blob/e3a959d143d2930da93c96752ede7940a440f0db/exps/cellClus.sh)

## 4. Fixed training budget

Each fit had **3,000 optimizer calls**. All seeds were included, using the final checkpoint from each fit. scNET, scGAE, CGCompass, and the GCN and MLP baselines used 3,000 calls with their respective losses. scGNN divided its budget as follows.

| Stage | Optimizer calls |
|---|---:|
| Initial Feature AE | 500 |
| Initial Graph AE | 500 |
| Cycle 1 cluster AEs combined / Feature / Graph | 500 / 250 / 250 |
| Cycle 2 cluster AEs combined / Feature / Graph | 500 / 250 / 250 |
| Total | 3,000 |

Each cycle's cluster AE budget was divided evenly among its K clusters, with any remainder assigned in fixed order. The final checkpoint preserved the model, graph, and cluster assignments after both cycles. Equal optimizer counts control one aspect of the budget. Cell exposure, FLOPs, effective updates to the final encoder, and convergence vary by architecture.

## 5. Representation metrics and aggregation

Eligible embeddings were averaged by donor or line and cell type. For each fold and type, training groups alone were used to fit a StandardScaler and balanced L2 logistic probe with `C=1`, `solver=liblinear`, `max_iter=2000`, and a threshold of 0.5. The label-free encoder for each dataset was shared across folds.

| Outcome | Calculation |
|---|---|
| Primary AUROC | Average folds within each cell type, give all three cell types equal weight, then average the three training seeds |
| Secondary classification | Balanced accuracy and type-, fold-, and seed-level scores |
| Cell-type preservation | Cosine kNN purity at k = 10, 30, and 50, excluding same-donor or same-line neighbors |
| Confounding | Batch ASW within diagnosis and cell type, plus QC-only and batch-only probes |
| State shift | Donor-balanced energy distance, MMD, and sliced Wasserstein summaries, with split-half directional stability |
| Input response | Frozen C3 and C4, no-op checks, matched RNA-mass controls, and CGCompass bin audit |

The primary ranking used the fold-level AUROC aggregation. Reported ± values are the sample standard deviation across three seeds (ddof = 1). Velmeshev confidence intervals used 1,000 donor-block bootstrap resamples conditional on fixed checkpoints, probe predictions, and splits. The nine overlapping Perez LPO splits were kept out of the AUROC interval calculation. Perez C3 line-bootstrap intervals are exploratory. Diagnosis-label permutation p- and q-values and uncertainty from training the entire encoder and probe pipeline again were outside the completed analyses.

## 6. C3 marker positive control

Both datasets used **up to two evaluation queries per donor or line and source cell type** and **20 matched control bundles**. Markers and control candidates came from the shared set of 128 supported genes, excluding the eight C4 targets.

1. Select the 10 genes most specific to the target type from donor-balanced training expression.
2. Use target-type donor mean embeddings to form diagnosis-specific means, then give the disease and control means equal weight in the centroid.
3. Add RNA equivalent to **1% of the query's original total library**, distributed over marker genes by their training target-type expression proportions.
4. Add the same RNA mass to each of 20 ten-gene controls matched on expression and detection in the training source type.
5. Re-embed the original, marker-modified, and control-modified inputs using the same frozen encoder and graph or token set.

```text
approach = cosine_distance(original, target_centroid) − cosine_distance(modified, target_centroid)
C3 effect = marker_approach − mean_approach_of_20_control_bundles
```

A positive value indicates a larger approach for markers than for RNA-mass-matched controls. Cell and repeated-fold observations were aggregated first by donor and source–target type, then across type pairs and seeds. The primary normalization was `library_fixed`. The sensitivity analysis used `recompute` with the modified library total. Markers, queries, RNA amounts, and the model-independent deterministic control recipe were verified. The saved outputs omit the individual C3 control bundle lists.

## 7. C4 single-gene input perturbation

| Item | Velmeshev | Perez |
|---|---|---|
| Queries | Up to two per evaluation control donor and cell type | Up to two per evaluation control line and cell type |
| Targets | CHD8, SHANK3, SYNGAP1, ARID1B | UBE3A, GABRB3, GABRA5, GABRG3 |
| Multipliers | 0.25 and 0.5 times the original count | 1.5 and 2.0 times the original count |
| Candidate controls | Shared 128-gene panel, matched by expression and detection in training controls | Same |
| Valid controls | 20 genes with the same absolute count change | Same |
| Normalization | Primary `library_fixed`, sensitivity `recompute` | Same |

All models used the same query IDs and control recipe. Targets and C3 markers were excluded from the control pool. For decreases, eligible control genes had sufficient counts to remain nonnegative. Cases with fewer than 20 eligible controls were marked `insufficient_controls`. A target count of zero was marked `zero_input_change`, and an undefined axis was marked `axis_undefined`. N/A values were retained and the C4 control lists were saved.

```text
a[type] = mean_train_disease(donor centroid) − mean_train_control(donor centroid)
u[type] = a[type] / ||a[type]||
t = dot(modified_representation − original_representation, u[type])
rank = (number of control t < target t + 0.5 × numerical ties) / 20
```

Axes were defined from training donors for the relevant type and held fixed after modification. Positive movement is toward the training diagnosis axis. A rank of 0.76 is the 76th percentile relative to controls. The primary denominator included valid raw count changes. CGCompass bin changes were audited separately, so the denominator also included count changes that stayed in the same bin. Independent review found zero undefined axes across the three corrected P1 seeds and verified that calculated C3 and C4 values were finite.

## 8. Frozen input sensitivity and interpretation

Weights, preprocessing statistics, graph topology, gene and token IDs, and order were fixed while query counts changed. Expression-dependent features and attention were recomputed. kNN, HVGs, coexpression, centroids, and diagnosis axes stayed fixed. Frozen inference checks covered the scNET query gene-feature path, the saved scGNN imputation chain, the scGAE scale, and CGCompass tokens, edges, and binning. The original GPU outputs were preserved, with canonical CPU representations and evaluation callbacks on the same device.

C3 and C4 measure sensitivity to in silico input changes. Interpretation depends on zero counts, insufficient or unsupported controls, unchanged bins, and the number of independent donors or lines. PCA50 used the fixed query panel from seed 20261111. Direct comparisons with the LLM pilot require matched cohorts, inputs, queries, and perturbation recipes.

## 9. Artifacts and independent checks

| Item | Location |
|---|---|
| Configuration | `GNN_pilot/P1/configs/p1_native_loss_v1.yaml` |
| Implementation | `GNN_pilot/P1/src/gnn_p1/` |
| Public entry point | `GNN_pilot/P1/scripts/train_native.py` |
| Historical run directory | `GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/run_20261111/` |
| Independent review directory | `Common/reports/gnn_benchmark/p1_complete_independent_review_20261112/` |

The public entry point dispatches scGAE to `train_scgae_scaled.py` and CGCompass to `train_cgc_native_optimizer.py`. Shared inputs, splits, and evaluation use `Common/`. Training and primary evaluation used `.envs/gnn`. Independent re-aggregation and figures used `.envs/analysis`.

The 36 fits qualified for primary reporting after checks of `completion.json`, the 3,000-call budget, the representation and C3 and C4 tables, the `shared_supported128_v2` version, and the corrected scGAE and CGCompass tags. The qualification manifest records the included fits.

The 34,559 independent checks covered split definitions, donor separation, cell-type coverage, valid and missing values, queries, matched RNA controls, and canonical CPU hashes. The review also checked that all 36 logs ended at step 3,000, all six scGAE checkpoints contained the frozen scale, and all six CGCompass runs recorded the expected optimizer source, counters, and final learning rate.

## 10. Results

| Condition | Velmeshev mean AUROC | Perez mean AUROC |
|---|---:|---:|
| scNET | 0.6049 | 0.7407 |
| scGNN 2.0 | 0.5185 | 0.5432 |
| scGAE | 0.5617 | 0.8025 |
| CGCompass | 0.5031 | 0.7654 |
| GCN AE | 0.5833 | 0.8025 |
| MLP AE | 0.6080 | 0.9012 |
| PCA50 fixed reference | 0.7870 | 0.8148 |

Among the four GNNs, scNET had the highest mean AUROC in Velmeshev and scGAE in Perez. The simpler baselines were competitive, and the GNN rankings varied across diagnosis classification and C3 and C4 outcomes. The comparisons combine differences in loss, prior, preprocessing, readout, and effective gene support, so architecture selection requires a separate controlled experiment.

Follow-up evaluation questions include strict holdout of new donor expression, frozen transfer to a separate cohort, matched inputs, priors, losses, and readouts in architecture ablations, and validation against measured perturbations.
