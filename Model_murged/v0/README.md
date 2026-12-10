# Fusion model v0

This model combines the frozen gene and disease knowledge from local v3 with a structural cell encoder adapted from a collaborator model. **The December 3, 2026 experiment uses the original scVI-corrected expression.** Other experiments combine expression with 30-dimensional SysVI coordinates.

**Initial comparison:** Four conditions and three seeds gave 12 runs. Within-dataset ASD–Control AUROC was 0.593 for knowledge and 0.524 for fusion/fusion_aux. Fusion did not improve the primary endpoint in this experiment. The local comparison report records the evaluation and selected checkpoints.

**58 tests passed**, and all **12/12 checkpoints and exports** passed verification. A CPU reevaluation after a reporting correction reproduced the original metrics and model hashes. The local verification record preserves the original and updated code hashes.

## Inputs

- Original expression: **73,340 cells × 3,000 genes** from the collaborator model's `corrected_expr.npy`, in log1p CP10k units and in original `genes.txt` order.
- Original scVI: batch=`dataset`, 30 latent dimensions, ZINB, and 109 epochs. The corrected expression averages the three `transform_batch` outputs. This model uses the resulting 3,000-gene expression matrix.
- Analysis cohort: **69,740 cells from 93 donors**, after applying the original mixed-diagnosis exclusion rule. The example IDs are `D_EXAMPLE001`, `D_EXAMPLE002`, and `D_EXAMPLE003`.
- Split: **55 train, 19 validation, and 19 test donors**, with **41,638, 13,126, and 14,976 cells**, respectively.
- Diagnoses: Control=0, ASD=1, Dup15q=2. Cell types: L2/3 IT, L4-5 IT, and Pvalb.
- Both branches use the same 3,000 corrected genes. The 30,031-gene raw-expression input is outside this comparison.
- The pipeline checks original H5AD cell and gene IDs and ordering against the local metadata. It verifies corrected column order with the original genes.txt, graph genes, and generation code.
- The supplied scVI model was fitted on all 96 original donors, including the downstream test donors. The comparison reuses that preprocessing and test cohort.

The [configuration](configs/v0_scvi_20261203.json) records the paths and training budget. The local preparation manifest records alignment and hashes. The original raw-expression pilot uses a separate run name and is excluded from the scVI comparison.

## Architecture

```text
Frozen v3 E1 gene H128 and disease P128 vectors
             │
3,000 scVI-corrected genes ── weighted mean(H) ── train-only scaling ── r128 ──┐
             │                                                       │
             └─ H adapter and continuous-expression MLP                      │
                → shared gene MLP → mean pooling → z64 ────────────────────────┤
                                        │                            │
                                reconstruction / cell-type CE     concat192 → E2 128
                                                                     │
                                      mean within donor × type × region → disease/Control prototypes
```

- The model reuses the frozen v3 E1 prior, trained without patient expression or individual diagnosis.
- The structural branch uses a per-gene `H128 → Linear128 → LayerNorm` adapter, a `1→128→128` expression MLP, a shared `128→128→128` MLP, mean pooling, and a `128→256→64` projection.
- The reconstruction head is `[z64, gene128]→256→1` and the cell-type head is `64→3`. Reconstruction receives only structural features and gene embeddings.
- The fusion head is `192→128→128` with LayerNorm, GELU, and dropout 0.1. The fixed ASD and Dup15q vectors use a learned shared projection. Control uses a separately learned prototype.
- The forward pass excludes diagnosis, donor and dataset IDs, and target cell type. Donor, type, and region define bags, sampling strata, and evaluation groups.
- v0 holds the v3 prior fixed and adapts the collaborator's structural cell-learning design, keeping the text encoder fixed.

## Conditions and training

| Condition | Input to the shared 192-dimensional head | Structural auxiliary loss |
|---|---|---|
| knowledge | `[r128, 0]` | Unused during diagnosis training |
| structure | `[0, z64]` | Shared structural pretraining only |
| fusion | `[r128, z64]` | Shared structural pretraining only |
| fusion_aux | `[r128, z64]` | Adds reconstruction and cell-type CE during joint training |

1. For each seed, pretrain the structural branch on training cells for **1,000 updates**, with batch size 32, 15% masking, and reconstruction MSE plus cell-type CE. All four conditions share the resulting structural initialization.
2. Freeze the structural branch and train each classifier head for **1,000 updates**.
3. Run **300 further updates**. The knowledge condition updates the head only. The other conditions also fine-tune the structural branch at a lower learning rate. Only fusion_aux adds reconstruction and cell-type CE weighted at 0.1 each.
4. Choose the final checkpoint by minimum donor/class macro CE over all eligible validation cells. Reserve test donors for evaluation.

Diagnosis CE chooses two donors per class and uses up to eight cells per bag. All training donors are eligible for CE sampling. SupCon separately samples cross-donor pairs matched by cell type and region and uses weight 0.1. Fusion and fusion_aux share initialization, diagnosis samples, and diagnosis dropout order. Auxiliary losses use a separate RNG. Training uses FP32.

Seeds are `20261203, 20261204, 20261205`, for **12 runs**. This budget applies to fusion v0. The earlier 2,580-update SysVI runs used a different input and training budget.

## Running the workflow

Run from the project root, `/workspace/asd-ndd-model`.

```bash
# Synthetic CPU smoke test: train, evaluate, and report all four conditions
.envs/gnn/bin/python Model_murged/v0/scripts/02_run.py --synthetic

# Prepare inputs only, reusing artifacts after identity and hash checks
.envs/gnn/bin/python Model_murged/v0/scripts/01_prepare.py

# Four conditions × three seeds with a detached worker and duplicate-worker protection
.envs/gnn/bin/python Model_murged/v0/scripts/02_run.py --detach

# Check current stage and number of completed runs
.envs/gnn/bin/python Model_murged/v0/scripts/02_run.py --status

# Reevaluate completed predictions and embeddings without training
.envs/gnn/bin/python Model_murged/v0/scripts/03_evaluate.py

# Run verification
.envs/gnn/bin/python -m pytest Model_murged/v0/tests -q -c Model_murged/v0/pytest.ini
```

The original worker checked the GPU0 UUID and shared memory with a configured SysVI process, leaving GPU1 available. It limited its own memory to 20% of the device. Startup required at most 2 GiB of other occupancy, at least 16 GiB free, and at most 30% device utilization. It also checked the configured PID's start time and command hash. It shared an advisory flock on the existing lock file or created an empty lock if absent. Resumption checks the code, configuration, and input identities.

After training, the report corrected the labeling of model and resampling seeds and the reevaluation completion status. The original source and configuration hashes are recorded under `results/hybrid_scvi_20261203/training_source/`. The correction preserved model weights and metric calculations. `03_evaluate.py` can reevaluate saved results. Use new config name and output/report/log paths when retraining with changed code.

## Evaluation and outputs

The primary comparison is **fusion_aux − knowledge** on within-dataset donor ASD–Control AUROC. Additional outcomes include Control recall, ASD recall, balanced accuracy, and F1. Three-class macro OVR AUROC and fixed-panel test-to-train kNN purity and accuracy are secondary metrics.

Evaluation averages cell embeddings per group, computes prototype logits and softmax probabilities, and weights group probabilities equally within a donor. Within-dataset evaluation applies the same procedure to each donor × dataset group. The primary-seed paired donor bootstrap resamples all rows belonging to the same donor together. Its interval applies to the primary-seed comparison.

| Path | Contents |
|---|---|
| `results/prepared_scvi_20261203/` | Shared scVI input, standardized readouts, priors, metadata, alignment, and hashes |
| `results/hybrid_scvi_20261203/shared_structure/` | Shared structural pretraining and embedding cache per seed |
| `results/hybrid_scvi_20261203/<arm>/seed_<seed>/` | Final and resume checkpoints, training history, cell embeddings, and donor predictions |
| `reports/hybrid_scvi_20261203/` | Condition metrics, confidence intervals, figures, report, and completion checks |
| `logs/hybrid_scvi_20261203/workflow.log` | Detached worker log |

This exploratory comparison reuses an existing test cohort. Interpret the results in light of low Control recall, study-source association with diagnosis, few test donors with Dup15q, and scVI preprocessing fitted on all original donors.
