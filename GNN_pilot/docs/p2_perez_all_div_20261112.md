<!-- p2-full-followup-20261112-current -->
> **Full-cohort P2 analysis and follow-up verification are complete.** Embeddings retain all 99,634 Velmeshev cells across ACC and PFC, with 31 donors and 17 types, and all 97,412 Perez cells across 50, 100, and 150 DIV, with six lines and 11 types. Updated reports cover target expression, disease markers, signed input sensitivity, representation decomposition, and prespecified tests with BH-FDR. See the Velmeshev report, Perez report, and independent verification.

# P2 · Design and execution across all Perez DIVs

This document records the first Perez expansion to all DIVs on **2026-11-12**. The workflow later expanded to all Velmeshev ACC and PFC cells and four follow-up analyses. The Perez data and training contract below remains in place. The [full-cohort P2 design](p2_full_followup_20261112.md) gives the complete scope and reporting criteria.

Run **`run_20261112_perez_all_div`** uses the same original Perez cells as the previous LLM analysis to compare GNN architectures. The expanded P2 workflow uses **all 97,412 Perez cells and all 99,634 Velmeshev cells**. P1 and earlier subset scores, weights, and embeddings are preserved. The shared supervisor updates the main report and UMAP after required evaluation, follow-up analysis, and independent verification for both datasets.

## Data and evaluation units

| Item | Setting |
|---|---|
| Input | `/workspace/asd-ndd-model/Common/data/processed/perez2025_organoid_singlets.h5ad` |
| Cells | **All 97,412 source singlets**, retaining original cell IDs and annotations |
| Culture times | **21,037 cells at 50 DIV, 45,275 at 100 DIV, and 31,100 at 150 DIV** |
| Cell types | All 11 original types retained for embedding and visualization |
| Diagnosis types | **10 types** with at least 20 cells in all six lines. AST is excluded from diagnosis evaluation, with the reason and cell count recorded |
| Independent groups | Three control and three Dup15q iPSC lines. Their correspondence to six distinct people is unverified |
| Splits | **Nine leave-pair-out splits**, with one control and one Dup15q line held out |
| DIV and splits | The same line's 50, 100, and 150 DIV cells stay together in training or evaluation |

Primary AUROC uses representations averaged across all DIVs within each line and type. This is the same aggregation scope as the native pooled-DIV LLM evaluation. Average across folds within each type, then equally across the 10 eligible types, then across training seeds. Report separate scores for supported types by DIV, with NA and reasons for unsupported combinations. The DIV-specific analysis stratifies the output of an encoder trained on all DIVs.

LLM and GNN methods still differ in gene support, input transforms, and objectives. This is transductive diagnosis-label holdout because preprocessing and graph construction use full-cohort expression without labels.

## Models and training

| Condition | Architecture |
|---|---|
| scNET | Reciprocal messages between the cell graph and gene PPI, followed by a cell encoder |
| scGNN 2.0 | Feature encoder → multihead GAT, with a fixed graph and no EM updates |
| scGAE | Standardized expression → validated Torch encoder implementing the published attention equations |
| CGCompass | Gene IDs, binned expression, and fixed text features → gene GNN → Transformer → CLS |
| GCN baseline | Two-layer cell-graph GCN |
| MLP baseline | MLP on expression |
| PCA50 reference | Fixed 50-dimensional reference from the same full-cohort 512-gene inputs |

The six trained conditions use random initialization in every fold and train the encoder and diagnosis head jointly with **BCE + logit margin ranking**. Sample up to eight cells per update from each training line and eligible type. Donor, class, and type weights are fixed. AdamW uses lr=1e-4, weight decay=1e-4, and eps=1e-8. Ranking uses λ=1 and margin=1. The design totals **3,000 updates × 3 seeds × 9 splits × 6 models = 162 fits**. PCA50 is a separate fixed reference.

Gene preparation retains the earlier GNN input size but uses label-free selection on the full cohort. scNET, scGNN, scGAE, GCN, and MLP use 512 genes and 32-dimensional outputs. CGCompass uses 128 genes plus CLS and a 64-dimensional output. The cell graph uses PCA15 and k=25 in fixed 256-cell contexts. Processing only the contexts needed for a loss reduces memory while preserving their neighbors and edges. Evaluation and C3/C4 use canonical CPU embeddings from the final weights.

## Outputs

- Diagnosis AUROC and balanced accuracy, QC-only and batch-only comparisons, and pooled and DIV-specific results by type.
- Cross-line kNN purity at k=10, 30, and 50, batch ASW, distribution distances, and disease-axis stability.
- C3 marker positive controls and C4 single-gene sensitivity. The design uses a shared 128-gene panel, up to two queries, 20 controls matched on RNA changes, and both fixed and recomputed library sizes.
- UMAPs for seven models using the same 97,412 cells, colored by cell type, diagnosis, and DIV, with supplementary evaluation-line panels.
- Cell-type preservation within conditions and the change in diagnostic prediction when embeddings are added to covariates.

Model and PCA completion records and output hashes are verified. The combined report is updated after the full P2 supervisor completes and verifies both datasets and all follow-up analyses. The nine repeated leave-pair-out splits provide evaluations of six lines, and the C3/C4 results describe input sensitivity.

## Paths

| Purpose | Absolute path |
|---|---|
| Configuration | `/workspace/asd-ndd-model/GNN_pilot/P2/configs/p2_perez_full_all_div_v1.yaml` |
| Prepared data | `/workspace/asd-ndd-model/Common/data/metadata/gnn_benchmark_perez_full_v1/perez/` |
| Model results | `/workspace/asd-ndd-model/GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/run_20261112_perez_all_div/` |
| Perez supplementary evaluations 1 and 2 | `/workspace/asd-ndd-model/GNN_pilot/P2/results/extra_exp/perez_all_div_20261112/` |
| Four follow-up analyses | `/workspace/asd-ndd-model/GNN_pilot/P2/results/extra_exp/full_cohort_followup_20261112/perez/` |
| Run status | `/workspace/asd-ndd-model/Common/reports/p2_perez_full_20261112/status.json` |
| Supervisor log | `/workspace/asd-ndd-model/Common/reports/p2_perez_full_20261112/supervisor.log` |
| Change and verification records | `/workspace/asd-ndd-model/Common/provenance/p2_perez_full_20261112/` |

The prepared data and outputs use `/inputs/research-storage/p2_perez_all_div_20261112/` to conserve local disk space. Project paths are symlinks to that storage. The original H5AD and earlier results were retained at their existing locations.

## Disconnecting and resuming

The `asd-ndd-p2-perez-full.service` systemd user service verifies preparation and preflight checks before training, evaluating, and refreshing reports and figures. With `Linger=yes`, the service continues after SSH or VS Code disconnects. During the GPU initialization issue, the workflow used **CPU fallback with two threads** and periodically checked GPU1. GPU0 and other jobs were left in place. The device, thread count, and memory limits are recorded in `resources.json`. The `asd-ndd-p2-full-followup.service` handles both datasets' follow-up analyses and final reporting. New Velmeshev training uses four threads and auxiliary tasks default to two.

Training periodically saves weights, optimizer state, sampler state, and RNG state atomically. On restart, the supervisor skips completed jobs and resumes monitoring only active child processes tied to the exact output path. Recovery checks memory, logs, and completion records. The service was configured to restart on host reboot.

Check status.

```bash
systemctl --user status asd-ndd-p2-perez-full.service
cat '/workspace/asd-ndd-model/Common/reports/p2_perez_full_20261112/status.json'
tail -f '/workspace/asd-ndd-model/Common/reports/p2_perez_full_20261112/supervisor.log'
```

Restart manually.

```bash
systemctl --user restart asd-ndd-p2-perez-full.service
```

Checkpoint resumption and supervisor execution require code that has passed the numerical and input checks. Storage failures or file changes require separate recovery. The completion state in `status.json` confirms success.
