# P1 and P2 execution record for both singlet datasets

Runs took place on 2026-11-11 and 2026-11-12 KST. **Training, common evaluation, and C3/C4 checks were completed for all 252 runs that qualified for the main analysis, including 36 of 36 P1 and 216 of 216 P2 runs.** The two PCA50 references were separate. The final summary used 1,000 conditional bootstrap resamples. The supervisor exited with code 0.

Combined report · P1 results · P2 results · Completion verification

## Scope

| Dataset | Cells in the main analysis | Independent groups | Evaluation |
|---|---:|---|---|
| Velmeshev singlets | 12,608 PFC L2/3, L4, and L5/6 cells | 12 ASD and nine control donors | Original primary three-fold split |
| Perez singlets | 10,148 L2-3, L4, and L5-6 cells at 150 DIV | Three Dup15q and three control lines | Nine leave-pair-out splits |

The original singlet files contain 99,634 and 97,412 cells, respectively. This analysis used the subsets above. The evaluation conditions on expression from the full analysis cohort and holds out diagnoses by donor or line. Models were trained separately by dataset, including on Perez.

## Compact configuration after resource checks

- Retain all cells in each analysis subset. Use 512 genes selected by label-free HVG variance and the eight prespecified C4 targets.
- Compute graphs in fixed 256-cell contexts. Exclude the filler entries in the last context from the loss and output.
- Use 128 genes plus CLS for CGCompass, with hidden dimension 64, three GNN layers, and two Transformer layers.
- Record the other hidden and latent dimensions in the configuration. The starting latent dimension is 32, and the scGNN GAT uses hidden dimension 32 with two heads.
- Use eight-cell bags per donor and cell type in P2, with up to two C3/C4 queries and 20 controls per group and cell type.
- Use 3,000 optimizer updates and three seeds in both pipelines.

These runs use official architectures and native losses within a compact model and context budget. Their scope is the local architecture comparison. The earlier LLM results use different inputs, splits, and perturbation recipes. The scGNN LTMG setting follows the default TRS=0 route, which does not fit R LTMG.

## Assets, environments, and checks

The official checkouts live in `GNN_pilot/assets/source/`. The CGCompass gene-text vectors and TF and chromosome relationships, as well as the scNET PPI, come from the upstream files. The PPI cutoff is 0.5 as in the upstream code. Gene, edge, and token selections and source hashes are retained. Additional dependencies were installed in the dedicated `.envs/gnn/` environment. [Package freeze](../envs/runtime_freeze_20261111.txt)

Model checks included short training runs, full-cohort output, checkpoint save and reload, and re-encoding original counts with the cache bypassed. Diagnosis loss and logit gradients agreed numerically between Torch and TensorFlow. Native scNET restores the frozen PPI from its checkpoint. The initial main runs verified 780 Velmeshev PPI edges, 416 Perez edges, 3,000 updates, and no-op agreement.

## Evaluation corrections

The initial `shared_supported512_v1` results were excluded from comparisons because marker or control candidates could fall outside the CGCompass input. The corrected **`shared_supported128_v2`** restricts candidates for every model to the 128 supported genes. Existing weights were retained, the earlier evaluations were archived, and the models were evaluated again under v2. A donor-ID integer/string mismatch that could affect C3 intervals was also corrected. Inclusion in the final summary requires v2, 3,000 updates, the evaluation and C3/C4 tables, and a completion marker.

## Run tracking and final outputs

- Supervisor state
- Initial execution contract and source commit. These preserve the preflight state. The completion check above determines final status.
- Combined final report
- P1 results in `GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/run_20261111/`
- P2 results in `GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261111/`
- PCA50 references in `Common/reports/gnn_benchmark/pca50/run_20261111/`

The four GNNs account for 24 P1 fits and 144 P2 fits, for 168 total. Adding 84 GCN and MLP baseline fits gives 252 neural fits. P1 shares each label-free encoder across evaluation folds. P2 trains separately for each fold. Completion requires frozen evaluation and C3/C4 checks as well as training. Failed runs retain their logs and state for correction and restart.

Refresh the summary from the project root with the command below.

```bash
.envs/analysis/bin/python GNN_pilot/scripts/03_reporting/summarize_gnn_benchmarks.py --run-id run_20261111
```

The command updates the summary without launching another training run. Formal supervised label-permutation tests would require retraining, so these runs report no permutation p- or q-values. Nine leave-pair-out splits reuse the same six Perez lines, limiting independent replication and interval estimation. C3/C4 measure model sensitivity to input changes.

## Execution adjustments and compute devices

GPU runs used one worker per device, a 5% allocator limit, and a 2 GiB cap on their own usage. Native CPU training ran in parallel. After GPU training, the primary evaluation and C3/C4 used canonical embeddings re-extracted on CPU. The original GPU embedding, re-extraction hash, and enforced no-op error were saved to distinguish device-related numerical variation from input perturbation. Wall-clock times across devices reflect both the model and execution environment.

The P2 scGAE Torch backend implements the Spektral 0.6 GraphAttention equations. It copies initial weights from the TensorFlow layers and was checked on both datasets for agreement in outputs, common loss, and input and weight gradients. It uses the same AdamW configuration as the other P2 Torch encoders, with eps=1e-8. Dropout random streams and optimizer trajectories may differ across frameworks. P1 scGAE retains the native TensorFlow loss path.

On 2026-11-11, a temporary gradient-guard wrapper wrote its generated function to the P2 trainer source path. New launches were paused and the original source was restored to SHA `04992b9525d134a0e4eb542385ab25ad33ff4229a92b7b39be7e6670d6b6fafc`. The wrapper now writes `generated_train.py` in each run directory and rejects attempts to overwrite the source. Active processes had already loaded the module into memory. The trainer hash for Perez/P2/CGC/pair_0/seed_20261111 records the generated function. An additional audit records that the abstract syntax trees agree apart from the finite-gradient check. Existing manifests preserve that history.

An independent-process reproducibility check found that the initial P2 scGAE attention initializer did not seed Python's random generator. Before diagnosis evaluation, the affected partial run was moved to `P2/results/archive/superseded/archived_unseeded_scgae_20261111/` and excluded. The corrected version seeds Python, NumPy, and TensorFlow via `tf.keras.utils.set_random_seed` and saves the initial encoder weights as `initial_encoder_state.pt`. Independent processes matched on two-update losses, all gradients, AdamW state, outputs, and RNG state for both datasets. P1 already used this initialization procedure.

## scGAE native preprocessing correction

In the first Velmeshev/P1/scGAE batch, all 12,608 cells produced the same nonzero vector. ReLU zeroed the first GAT's outputs, and the final embedding equalled the learned bias of the second GAT. The error arose before saving and re-extraction. C4 was undefined because the output had no disease axis. The initial implementation had omitted gene-wise centering and scaling from the official `normalize(..., scale=True)` preprocessing.

The correction restores the official preprocessing with the same learning rate and update budget. It computes the mean and sample standard deviation (ddof=1) over the 512 logCP10K genes in the entire label-free analysis cohort. A zero-variance gene gets scale 1. These fixed statistics transform both the original and C3/C4-modified inputs. Both pipelines completed corrected scGAE training and evaluation. The source data, prepared matrix, and other model runs were retained.

The four earlier scGAE runs across P1, P2, and the two datasets were preserved with hashes in `GNN_pilot/{P1|P2}/results/archive/superseded/archived_unscaled_scgae_20261111/` and excluded from the main comparison. The independent audit of the first 24 runs records input and evaluation agreement before the correction. The corrected results have separate verification.

The corrected tags are `scgae_global_zscore_v1` in P1 and `spektral_equations_torch_scaled_v2` in P2. The 512-gene means and standard deviations agree exactly across pipelines for both datasets. Statistics are computed in float64, and the maximum difference from official Scanpy 1.9.3 scaling is 4.77e-7. The first corrected 3,000-update Velmeshev/P1 run produced 12,498 distinct vectors among 12,608 rows. The primary evaluation uses the corrected final checkpoint.

## Native optimizer and implementation audit

The four-model source audit numerically checked the scNET native loss, readout, and optimizer and all four CGCompass loss terms. The scGNN implementation documents its shared logCP10K input, sparse row normalization, and compact clustering cap and controller. The original NumPy matrix multiplication and EWMA controller differ from these declared choices. The source and numerical fixtures capture those differences.

The initial P1 CGCompass optimizer differed from the upstream preset. The two completed runs were archived under `P1/results/archive/superseded/archived_generic_optimizer_cgc_20261111/` and excluded from the main results. The archival record and correction checks document the change.

The corrected `cgc_official_optimizer_v1` follows Uni-Core 0.0.1 Adam, base lr=1e-4, warmup 500, staircase decay of .95 every 300 updates, and global norm clipping at 1.0. Parameter, moment, clipping, and learning-rate differences from the 3,000-step source oracle were zero. The official first step uses lr=0, so 3,000 steps include 2,999 nonzero-LR steps. The budget stays at 3,000 rather than 3,001. Inputs, masking, loss, readout, and other models were retained.

The public entry points `P1/scripts/train_native.py` and `P2/scripts/train_diagnosis.py` now select the corrected backends. Earlier CLI and configuration versions and verification are kept with the correction provenance. The final summary requires the corrected scGAE and CGC tags and distinguishes completed driver jobs from eligible main-analysis runs.

## Independent verification and uncertainty

- All 36 completed P1 runs passed independent verification, with 34,559 checks covering main-analysis qualification, checkpoints, evaluation, and input contracts.
- All 216 P2 runs passed independent verification of source, sampler, common loss, and evaluation contracts. Evidence is retained for each model.

AUROC seed SD measures variability across training seeds for the fixed evaluation data and split. C3/C4 seeds also determine query and control sampling, so their variability reflects training and input sampling. Within a given seed and fold, models share query, marker, and control selection rules. The saved files do not enumerate every actual C3 control bundle. Independent verification checked the stored queries and markers, deterministic generation code, and the actual C4 control table. The verification report documents these limits and the conditional bootstrap interpretation.

Energy distance, MMD, and Wasserstein distance are descriptive statistics over the full analysis cohort. P2 distributions include donors whose labels informed training. The primary diagnosis comparison therefore uses common probe results from folds with held-out donor or line diagnoses. Shared loss still permits differences in gene counts, priors, contexts, and readouts. The rankings identify candidates under these implementation settings.
