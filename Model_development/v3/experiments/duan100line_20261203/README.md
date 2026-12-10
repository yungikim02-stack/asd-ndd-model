# v3 diagnosis classification on the 100-line iPSC data

This experiment applies **one v3 architecture** to 100 iPSC lines. The target is **SCZ versus Control** using RNA across all stimulation times. Existing E1 is frozen, while E2, the disease prototype projection, and the Control prototype are trained from scratch.

**Preprocessing, three-seed training, evaluation, and reporting finished on December 3, 2026, at 14:13:32 KST.** The run started at 13:58:37 KST and took about 15 minutes. The local run recorded results and figures, completion status, independent training checks, and logs.

| Test outcome | Three-seed mean ± SD |
|---|---:|
| SCZ/Control AUROC | 0.651 ± 0.055 |
| Balanced accuracy | 0.619 ± 0.000 |
| Macro F1 | 0.583 ± 0.000 |
| Control recall | 0.571 ± 0.000 |
| SCZ recall | 0.667 ± 0.000 |
| Cell-type kNN purity at k=30 | 0.520 ± 0.004 |

The batch-only baseline reached **0.667** test AUROC. v3's mean AUROC stayed below that baseline, leaving the added disease signal beyond batch unresolved. This is an exploratory evaluation with 10 test donors and three co-culture components.

Each seed completed 2,580 updates and saved a 651,012 × 128 cell embedding matrix. All 2,004,116,979 stored counts were finite, nonnegative integers. Every cell's RNA total matched its original `nCount_RNA` exactly. Matched genes accounted for **94.67%** of raw RNA mass.

## Inputs and split

| Component | Setting |
|---|---|
| Input access | Remote input server over SSH |
| Original input | `/inputs/ipsc/LiangDuan_100line_RNA_integrated_labeled.h5ad` |
| Original scope | 651,012 cells × 36,601 genes and 100 donor/line IDs |
| Diagnosis | 72 Control and 28 SCZ |
| Time | 0, 1, and 6 hours. All time points for the same donor share one split. |
| Split unit | 28 connected components of the donor–co-culture graph |
| Train | 19 co-culture components, 69 donors: 50 Control and 19 SCZ |
| Validation | 6 components, 21 donors: 15 Control and 6 SCZ |
| Test | 3 components, 10 donors: 7 Control and 3 SCZ |
| Split selection | Seed 20261203, with only diagnosis counts and co-culture composition |
| Supervised cell types | Author labels GABA, NEFM+ glut, and NEFM- glut |
| Other cells | Labels such as `glut?` and `unidentified` remain in the full-cell embedding exports |

The input is the author-processed dataset. Doublet removal could not be confirmed, and this experiment applied no additional singlet filter. Batches `018` and `029` contain only controls, so evaluation includes both a batch-only baseline and diagnosis performance by batch.

## Combining expression and frozen knowledge

```text
Input server: raw RNA counts across 36,601 genes
    → CP10k and log1p using each cell's total RNA
    → expression-weighted mean of the frozen v3 gene vectors (128 dimensions)
    → transfer readouts for all 651,012 cells to the training server

Training server: standardize on training data only
    → v3 E2 MLP → 128-dimensional cell embedding
    → donor × time × cell type mean
    → SCZ/Control prototype classification CE + 0.1 donor SupCon
```

Counts for all original genes contribute to normalization and the readout denominator, without HVG selection. A total of **34,142 genes (93.28%)** map unambiguously to the v3 prior. The remaining **2,459** use zero prior vectors, with mapping status in `genes.tsv). They still contribute to the RNA normalization and aggregation denominator.

The original **78,414 E1 gene vectors** and the SCZ vector remain frozen. The SCZ vector is row 12 in the original 13-disease axis, selected by name. E2 receives the raw-RNA readout without scVI correction or SysVI or Harmony coordinates.

Preprocessing streams the CSC matrix. Every count must be finite, nonnegative, and integral, and each cell's recomputed total must exactly match `nCount_RNA` before the readout is accepted. The original H5AD is read-only.

## Training and evaluation

| Component | Setting |
|---|---|
| E2 seed | 20261203 · 20261204 · 20261205 |
| Updates | 2,580 per seed with a fixed budget |
| Optimizer | AdamW, learning rate 1e-4 |
| Classification batch | Two donors per diagnosis and at most 32 cells per donor × time × type |
| Contrastive pairs | Different donors at the same time and cell type, with matching diagnosis as positives |
| Loss | CE + 0.1 donor SupCon |
| Scaling | Eligible training cells only, balanced by diagnosis, donor, time, and type |
| Checkpoint | Lowest macro donor/class CE on the full validation split |
| Diagnosis metrics | Donor AUROC, balanced accuracy, macro F1, and recall by diagnosis |
| Further evaluation | AUROC by time and batch, batch-only baseline, kNN purity, and UMAP |
| Uncertainty | Bootstrap resampling of entire co-culture components |

The test split contains 10 donors in three co-culture components. The seed SD measures training variability on the same test split. Test metrics are reserved for evaluation, after model and seed settings are fixed.

## Running the workflow

Input preparation uses `/usr/bin/python3` on the input server. Training uses `/workspace/asd-ndd-model/.envs/gnn/bin/python` on the training server. The example points to physical GPU0, an RTX 3090 in the original run, with UUID placeholder `GPU-00000000-0000-4000-8000-000000000001`. The workflow uses the configured device.

```bash
cd /workspace/asd-ndd-model
.envs/gnn/bin/python \
  Model_development/v3/experiments/duan100line_20261203/scripts/02_run.py --status
```

Use `--detach` to resume. The launcher rejects duplicate workers. It verifies input and artifact hashes before reusing existing input preparation and completed seeds. Incomplete training resumes from the last saved state. The detached worker survives SSH or VS Code disconnection.

| Path | Contents |
|---|---|
| [config.json](config.json) | Fixed configuration |
| `src/duan_v3/` | Input preparation, training adapter, evaluation, and worker supervision |
| `assets/` | Frozen E1 copy, SCZ vector, and original gene mapping |
| `prepared/` | Full-cell readouts, metadata, and fixed split |
| `results/seed_<seed>/` | Checkpoints, training history, donor predictions, and full-cell embeddings |
| `reports/` | Evaluation tables, figures, and report |
| `logs/` | Worker logs |

Input and outputs are separate from prior v3, collaborator-model, and 3,000-gene scVI experiments. This run evaluates SCZ versus Control. Earlier ASD versus Control results describe a different endpoint.
