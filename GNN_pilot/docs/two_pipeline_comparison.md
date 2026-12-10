# P1 and P2 study designs

Last reviewed on 2026-11-12. Training, evaluation, and C3/C4 checks are complete for all **252 of 252 runs** across the two singlet datasets. The [execution record](execution_20261111.md) gives the final settings, scope, and results.

The two pipelines have separate designs. This page summarizes their scope, and the linked design documents specify how each pipeline runs.

| Item | [P1 · native losses](p1_native_loss.md) | [P2 · common diagnosis loss](p2_diagnosis_loss.md) |
|---|---|---|
| Primary question | How do the GNN methods compare under their native objectives? | How do the GNN encoders compare under a common diagnosis objective? |
| Main comparison | scNET, scGNN 2.0, scGAE, and CGCompass | Encoders adapted from the same four models |
| Diagnosis supervision of encoder | None | Diagnosis labels from training donors only |
| Training objective | Each model's official native loss | Donor-balanced BCE + logit ranking |
| Iteration and graph handling | Budget-limited variants with explicit native stages, pruning, and graph updates | Fixed initial topology with a trainable tensor encoder and head |
| Primary downstream evaluation | Frozen representations with a separate scaler and logistic probe per cell type | Same frozen probe. Head scores were saved, with no separate head AUROC |
| Input sensitivity | C3 and C4 in the P1 design | C3 and C4 in the P2 design |
| Results | Comparison of the four P1 models | Comparison of the four P2 encoders |
| Working directory | `GNN_pilot/P1/` | `GNN_pilot/P2/` |
| Configuration | `GNN_pilot/P1/configs/p1_native_loss_v1.yaml` | `GNN_pilot/P2/configs/p2_diagnosis_loss_v1.yaml` |
| Implementation | `GNN_pilot/P1/src/gnn_p1/` | `GNN_pilot/P2/src/gnn_p2/` |
| Entry points | `GNN_pilot/P1/scripts/` | `GNN_pilot/P2/scripts/` |
| Results directory | `GNN_pilot/P1/results/benchmarks/p1_native_loss_v1/` | `GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/` |

**The primary comparisons are among the four models within each pipeline.** Differences between P1 and P2 reflect label use, training objectives, procedures, and graph construction. P2 adapts the encoders from the published methods to a common objective.

## Shared conditions

- Velmeshev PFC singlets from three cell types, 12,608 cells and 21 donors, with the original primary three-fold split.
- Perez 150 DIV singlets from three cell types, 10,148 cells and six lines, with nine leave-pair-out splits. The two datasets are trained separately.
- 3,000 optimizer updates and three training seeds.
- The same source counts, eligible cell IDs, donor-level aggregation, and primary AUROC, C3, and C4 definitions.
- Records of input provenance, fixed checkpoints, completed stages, label access, supported inputs, and re-encoding capability.

Each design defines its own input transforms, graphs, and optimization parameters. P1 graphs and checkpoints are kept separate from P2. Native priors and latent dimensions can differ by model.

## Initial comparison and unseen-donor validation

The initial comparison uses **transductive diagnosis-label holdout with expression from the full cohort**. Held-out donor diagnoses are reserved for evaluation. Their expression contributes to graph construction and encoding. Model selection on these data calls for subsequent independent validation. Using training donors for C3/C4 centroids and disease axes retains the same transductive scope.

Unseen-donor evaluation also excludes held-out expression from fitting. Implementations that depend on the number of nodes require a validated adapter and separate reporting. The initial comparison and unseen-donor results use separate rankings.

## Run counts

The four primary GNNs account for 24 encoder fits in P1 and 144 in P2, for a total of 168. P1 shares each label-free encoder across evaluation folds for a given dataset, model, and seed. P2 fits a new encoder with the corresponding diagnosis mask for each fold or leave-pair-out split.

The GCN and MLP baselines add 84 fits, for 252 neural fits overall. The two PCA50 references are separate. Completion requires training, common evaluation, and C3/C4 checks. Formal shuffled-label retraining and its p- and q-values were outside this run. The [execution record](execution_20261111.md) lists completed runs, errors, and outputs.

[Plan B overview](training_allowed.md) · [P1 design](p1_native_loss.md) · [P2 design](p2_diagnosis_loss.md)
