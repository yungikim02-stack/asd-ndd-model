# model_v3_edit

This standalone work area adapts v3 to compare E1 loss terms. It uses copies of the v0, v1, and v3 implementation under `vendor/`, so it can run independently of the active version directories.

## Implementation

- `src/v3_edit/model.py`: v3 E1 and loss selection. The main projection is `Linear768→128 → LayerNorm → GELU` with zero GNN message-passing layers.
- `vendor/v1/src/disease_prior/model.py`: copied E1 base and v3 E2 classifier used within this work area.
- `src/v3_edit/data.py`: checks scVI-corrected expression, gene and cell alignment, and donor splits.
- `src/v3_edit/workflow.py`: E1 training, fixed-prior RNA aggregation, E2 training, and checkpoint selection.
- `configs/loss_ablation_20261203.json`: input paths, conditions, seeds, and training budgets.
- `src/v3_edit/reporting.py`: recalculation of metrics, paired comparisons, and reporting.

## Ablation conditions

| Condition | GG + DG | Feature reconstruction | Attribute CL |
|---|---:|---:|---:|
| `full` | 1 | 1 | 0.1 |
| `no_attribute` | 1 | 1 | 0 |
| `no_feature` | 1 | 0 | 0.1 |
| `relation_only` | 1 | 0 | 0 |

Each condition trains E1 and E2 from scratch for three seeds (20261126/27/28). Within a seed, all four conditions share E1/E2 parameter initialization, GG/DG samples, and the order of E2 donor and cell samples. Disabled auxiliary heads remain in initialization and the state dict to preserve RNG state, with their forward and gradient computations skipped.

E1 uses external BioBERT features and GG/DG links only. Patient expression and individual diagnosis are excluded. E1 trains for 1,000 updates with AdamW at lr=0.001 and then freezes. E2 trains the existing RNA-readout-only MLP and disease prototype head with CE+0.1 donor SupCon for 2,580 updates at lr=0.0001.

## Input

The input is the original collaborator model's `corrected_expr.npy`. The pipeline uses corrected expression in place of SysVI, scANVI, or 30-dimensional scVI latents.

`/inputs/collaborator-model/model/v0/results/run_20261124/integration/scvi/corrected_expr.npy`

The original matrix contains 73,340 cells × 3,000 genes in `log1p CP10k` units. The loader checks the original scVI checkpoint's `var_names` against the `genes.txt` order. It preserves the cell labels and excludes three prespecified donors with mixed diagnoses (D_EXAMPLE001/D_EXAMPLE002/D_EXAMPLE003). The resulting dataset contains 69,740 cells and 93 donors, with the original folds of 55 train, 19 validation, and 19 test donors.

Corrected expression is already log-transformed. Each cell uses the stored expression divided by its row sum for aggregation weights.

```
scVI-corrected expression x: 3,000
  → w_g = x_g / sum_g(x_g)
  → readout = sum_g(w_g × frozen H_g): 128
  → standardize using training donors only
  → original v3 E2
```

E1 uses the same 3,000 genes and two disease nodes, ASD and Dup15q. The pipeline reindexes 7,334 GG links and 445 DG links (442 ASD and 3 Dup15q) to the chosen gene order. The Attribute sample comprises 254 genes and both diseases. The reference `full` condition includes all losses on this input. The prior results for 78,414 genes and 14 diagnoses were produced on a different dataset.

## Running the workflow

From this directory, use the following environment.

```bash
V3_PYTHON=/workspace/asd-ndd-model/.envs/gnn/bin/python
$V3_PYTHON scripts/02_run_comparison.py --prepare-only
$V3_PYTHON scripts/02_run_comparison.py --detach
$V3_PYTHON scripts/02_run_comparison.py --status
$V3_PYTHON scripts/03_compare.py
$V3_PYTHON scripts/04_verify.py
$V3_PYTHON -m pytest tests -q
```

The worker selects GPU0 by UUID. The original protocol left other work on GPU1 available. `--detach` survives disconnection, and rerunning the same command resumes from E1/E2 checkpoints. Use a new experiment name and output path when code, inputs, or settings change.

Results are written to `results/loss_ablation_20261203`, the report to `reports/loss_ablation_20261203/report.md`, and logs to `logs/loss_ablation_20261203/workflow.log`.

## Interpreting the comparisons

Checkpoints are selected solely by validation donor/class CE. All four conditions are evaluated on the same test donors. The report distinguishes three-seed means ± standard deviations from paired donor-resampling intervals. These comparisons are exploratory. The original scVI model was fitted on the full dataset before the downstream train/validation/test split, so the experiment does not measure generalization of the complete pipeline to new donors.

Most DG links are for ASD. Under the original loss policy, a DG sample containing only known positives produces zero DG loss for that batch. The original sampler is retained. Each `prior_manifest.json` records how many updates had usable DG anchors.
