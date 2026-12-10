# GNN pilot B · Model and architecture comparison with dataset-specific training

Last reviewed on 2026-11-12. The project path is `/workspace/asd-ndd-model`. Training, evaluation, and C3/C4 checks are complete for **all 252 of 252 P1 and P2 runs** across both singlet datasets. See the [executed settings and verification](execution_20261111.md) and the final results.

P1 and P2 compare four GNNs within each pipeline to identify architectural candidates for the new model. The pipelines have separate configurations, training, and results in `GNN_pilot/P1/` and `GNN_pilot/P2/`. The shared data, split, and evaluation code lives in `Common/`.

| Design | Models | Training objective | Main output |
|---|---|---|---|
| **[P1 · native losses](p1_native_loss.md)** | scNET, scGNN 2.0, scGAE, and CGCompass | Budget-limited training with each model's official native loss | Comparison of the four P1 models |
| **[P2 · common diagnosis loss](p2_diagnosis_loss.md)** | Encoders adapted from the same four models | Donor-balanced diagnosis BCE + logit ranking | Comparison of the four P2 encoders |

Each design documents the data, training, evaluation, C3/C4 checks, and execution order. See the [comparison overview](two_pipeline_comparison.md) for their scope. [Plan A](checkpoint_required.md) covers fixed public checkpoints.

## Scope of Plan B

- The initial Velmeshev input comprises 12,608 PFC singlets from L2/3, L4, and L5/6 across 21 donors.
- The Perez input comprises 10,148 singlets from L2-3, L4, and L5-6 at 150 DIV across six lines. The datasets were trained and evaluated separately, with three-fold evaluation for Velmeshev and nine leave-pair-out splits for Perez.
- Compare the four models within each pipeline. Differences between P1 and P2 for a given model are secondary.
- Each run used 3,000 optimizer updates and three training seeds. Resource checks established the compact execution settings, including 512 genes (128 for CGCompass) and 256-cell contexts.
- The initial label-holdout comparison uses expression from the full cohort. Unseen-donor generalization requires a separate evaluation.
- Evaluation covers diagnosis AUROC, cell-type information, confounding, C3 marker sensitivity, and C4 gene input sensitivity.
- The primary result comes from a common frozen-representation probe per cell type. Training-head scores were saved, with separate head AUROC reporting unimplemented.
- Model-specific priors, inputs, training schedules, and compute costs affect the comparison.

## Details added during review

P1 specifies MVG, MVC, ECS, and DAB as the native CGCompass objectives. For scGNN 2.0, it records GAT settings and per-stage budgets, including the differences from the official training schedule. P2 defines an end-to-end tensor path from the encoder to the common loss. The scGNN NumPy handler and model reconstruction require adaptation for that path.

Evaluation representations are re-extracted in evaluation mode from completed checkpoints. C3/C4 centroids and disease axes use training donors, while the first experiment's context graph uses the full cohort. A formal P2 label-permutation test requires retraining the encoder. Existing fixed-embedding p-values apply to a different test.

## After model selection

The initial rankings narrow the candidate methods and encoders. Settings chosen using diagnosis labels require separate evaluation. Validate the selection process using an inner comparison within outer-training donors or a separate brain cohort.

To test an adapted module, hold inputs, priors, losses, readout, and training budget fixed in a common model. A cell graph's connection rule needs separate validation before being applied to a gene graph. For unseen-donor validation, keep held-out expression out of encoder and graph fitting.

The Perez 150 DIV comparison was completed with separate retraining. Both datasets are development cohorts used to explore architectures. Follow-up validation uses an independent brain cohort or an unseen-donor design that excludes held-out expression from fitting. Retraining the architecture and transferring frozen Velmeshev weights answer different questions. Keep all DIVs for each of the six Perez lines in the same split and report that these development data were already examined.

Shared resources include the data, common evaluation rules, and project handoff.
