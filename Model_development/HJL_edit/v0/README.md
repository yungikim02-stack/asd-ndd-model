# HJL_edit v0

v0 retains the collaborator model's LangCell and R-GCN prior and its Transformer cell encoder. It adds ASD and Dup15q nodes to the joint graph and learns from external disease–gene associations. This DG loss replaces the risk/control anchor loss. The initial run uses one condition, `Transformer / both / raw RNA / seed 0`.

[configs/v0_transformer_raw.json](configs/v0_transformer_raw.json) configures the run. [src/hjl_edit/model.py](src/hjl_edit/model.py) implements the extension. Running it requires an authorized copy of the collaborator's original v2 under `vendor/collaborator_v2/`.

## Inputs and split

| Input | Path or setting |
|---|---|
| Original h5ad | `/inputs/collaborator-model/data/processed/integrated/v0_neurons.h5ad` |
| Original donor split | `/inputs/collaborator-model/data/processed/integrated/v0_split.tsv` |
| Fixed gene order | `/inputs/collaborator-model/model/v0/inputs/genes.txt` |
| Cells and donors | Original 73,340 cells and 96 donors |
| Expression input | Normalize raw counts to CP10k using the full library total, apply `log1p`, and select the 3,000 genes in the fixed order |
| Conditioning information | Original `age`, `sex`, `region`, `species`, and `dataset` |

With `expr_npy=null`, the run uses raw RNA rather than scVI-corrected expression or latent coordinates. It keeps all original donors and the original train/validation/test split. Following the original preprocessing, age is standardized across all input cells. Diagnosis labels remain available for evaluation and are excluded from conditioning tokens and the diagnosis classification loss.

## Preparing fixed external knowledge

[scripts/01_prepare.py](scripts/01_prepare.py) loads the original LangCell features and GG graph. It matches ASD and Dup15q associations from the existing Open Targets snapshot by exact Ensembl ID. The original frozen LangCell text encoder computes features for disease descriptions and the new relation descriptions on CPU. It uses the original `CLS → pretrained text projection → L2 normalization` pipeline and produces 256-dimensional features.

The inputs have the following dimensions and counts.

| Component | Size or rule |
|---|---|
| Node order | 3,000 genes, ASD, and Dup15q, for 3,002 nodes |
| Frozen node text features | `3,002 × 256` |
| Original GG graph | 28,772 edge entries with 7 relation types |
| External DG pairs | 445 pairs, including 442 ASD and 3 Dup15q |
| Added message edges | 445 DG and 445 GD edges, for 890 additions |
| Total message edges | 29,662 |
| Total relation types | 7 original types plus `disease_gene_association` and `gene_disease_association`, for 9 types |

DG and GD are separate relation types that pass messages in opposite directions using the same association evidence. These directions carry no causal interpretation. The original positive association scores become edge weights, with duplicate evidence for a disease–gene pair collapsed to its maximum weight. Original GG edges are preserved. Control remains a donor diagnosis category and has no external disease node.

Preparation writes `assets/knowledge.npz`, `assets/disease_nodes.tsv`, `assets/disease_gene_edges.tsv`, and `assets/knowledge_manifest.json`. The manifest identifies the inputs, code, and outputs and records node, edge, and relation counts. The preparation cache is reused after validating its inputs and outputs.

## Model computation

The prior computes gene and disease representations jointly.

1. Pass the frozen LangCell features through the original text MLP, `Linear(256→128) → GELU → Linear(128→128)`. Genes without descriptions use the original shared learned vector.
2. Apply both original R-GCN layers to the 3,002 joint nodes. Each layer adds the projected relation text to relation-specific neighbor messages and computes a weighted mean within each relation type. The self linear transform, GELU, dropout, residual connection, and LayerNorm follow the original implementation. The final prior also uses LayerNorm.
3. Send the 3,000 gene rows of `H: 3,002 × 128` to the cell encoder. The DG objective uses both disease rows and all gene rows. The prior trains jointly with the cell model.

Each gene token sums the gene prior and the expression-value embedding, computed by `Linear(1→128) → GELU → Linear(128→128)`. Masked positions use a learned mask vector. The encoder uses all 3,000 tokens, including genes with a value of zero.

The conditioning tokens use the original linear projection for age and embedding tables for sex, region, species, and dataset. The Transformer receives 3,006 tokens.

```text
[1 CLS token] + [5 conditioning tokens] + [3,000 gene tokens]
```

The original Transformer has width 128, 4 layers, 4 attention heads, and a 256-dimensional GELU feed-forward network. A `Linear(128→64)` on the final normalized CLS token produces the cell embedding. Per-gene outputs pass through a reconstruction head, `Linear(128→128) → GELU → Linear(128→1)`. A linear head on the 64-dimensional cell embedding predicts cell type.

## Training losses

The total loss combines the following terms.

```text
L = L_masked_RNA_MSE + 1.0 × L_celltype_CE + 1.0 × L_DG
```

RNA reconstruction and cell-type classification retain their original definitions. The original anchor objective used 113 ASD risk genes and 267 controls. This version replaces it with the DG objective and uses no individual diagnosis classification loss.

The DG loss is computed as follows.

1. Project the frozen 256-dimensional LangCell feature for the DG relation with a separate `Linear(256→128)`.
2. Concatenate each 128-dimensional disease prior with the 128-dimensional relation representation. Form the disease query with `Linear(256→128) → GELU → Linear(128→128)`.
3. Use all 3,000 gene priors as keys. Divide the normalized query–key cosine similarities by temperature `0.1` to obtain `2 × 3,000` scores.
4. Apply softmax over the 3,000 candidates per disease. Genes linked in the full external DG table are positives. The remaining genes are unobserved comparison candidates, with unknown biological association status.
5. Within each disease, average the positives' `−log probability` using the original edge weights. Average the resulting disease losses equally across diseases with both positives and unobserved candidates.

In the equations below, `P_d` is the set of known genes linked to disease d and `w_dg` is the original association weight.

```text
p_dg = softmax_g(cosine(Query_d, H_gene_g) / 0.1)
L_d  = sum[g in P_d](w_dg × -log(p_dg)) / sumg in P_d
L_DG = mean[L_d over valid diseases]
```

Each disease contributes equally to the final mean, including ASD with 442 positives and Dup15q with 3. All 3,000 candidates, including positives, appear in the softmax denominator. Message passing uses DG and GD directions, while the contrastive queries run from disease to gene.

## Training and checkpoints

| Component | Initial run setting |
|---|---|
| backbone / prior | `transformer` / `both` |
| seed / epoch / batch size | `0` / `8` / `16` |
| Optimizer | AdamW with OneCycleLR, maximum learning rate `0.0003`, weight decay `0.01` |
| Gene masking fraction | `0.15` |
| dropout | `0.1` |
| Gradient clipping | Global parameter norm `1.0` |
| CPU threads | `4` |
| Intermediate checkpoint | Every 100 steps |
| Training log | Every 25 steps |
| Checkpoint selection | Lowest masked RNA reconstruction MSE on the full validation split across epochs |

The example GPU UUID is `GPU-00000000-0000-4000-8000-000000000001`. The process selects the configured CUDA device and sets its PyTorch memory fraction to `0.3`. The original run avoided GPU1. AMP uses BF16 when supported and FP16 otherwise. `gpu_runtime.json` records the actual dtype and startup GPU status.

## Preparation, training, status, and resumption

Run from the v0 directory. Preparation uses the CPU LangCell environment, and training uses the CUDA-enabled sysvi environment.

```bash
cd /workspace/asd-ndd-model/Model_development/HJL_edit/v0

HJL_V0_PREP_PYTHON=/workspace/asd-ndd-model/.envs/langcell_cpu/bin/python
HJL_V0_TRAIN_PYTHON=/workspace/asd-ndd-model/.envs/sysvi/bin/python

# Prepare fixed external knowledge. The default root is this v0 directory.
"$HJL_V0_PREP_PYTHON" scripts/01_prepare.py
```

The smoke command runs 2 training steps with a small validation subset on the real input. Its output, report, and log directories carry the `_smoke` suffix. Start the full run once the smoke status is `smoke_complete`.

```bash
"$HJL_V0_TRAIN_PYTHON" scripts/02_train.py \
  --config configs/v0_transformer_raw.json --smoke-steps 2 --detach

# Check smoke-test status
"$HJL_V0_TRAIN_PYTHON" scripts/02_train.py \
  --config configs/v0_transformer_raw.json --smoke-steps 2 --status
```

Use these commands to start the full run and check its status.

```bash
# Start training as a detached process
"$HJL_V0_TRAIN_PYTHON" scripts/02_train.py \
  --config configs/v0_transformer_raw.json --detach

# Check run status
"$HJL_V0_TRAIN_PYTHON" scripts/02_train.py \
  --config configs/v0_transformer_raw.json --status
```

To resume from the stored checkpoint, rerun `--detach` with the same configuration. If preparation inputs or code change, select a new output path or explicitly regenerate inputs with `scripts/01_prepare.py --force`. Changing inputs or settings mid-training starts a different run.

## Outputs and interpretation

The configuration fixes the initial run's output paths.

| Output | Relative path |
|---|---|
| Models, checkpoints, and embeddings | `results/v0_transformer_both_raw_s0/` |
| Status and reports | `reports/v0_transformer_both_raw_s0/` |
| Process and training logs | `logs/v0_transformer_both_raw_s0/` |

`last.pt` supports resumption and stores the optimizer, scheduler, training position, and RNG state. `best.pt` holds the model selected by validation reconstruction MSE. Both go in the results directory. The full run exports `gene_embeddings.npy`, `disease_embeddings.npy`, `embeddings.npy`, `obs.tsv`, and `metrics.json` for the selected model. The report directory contains `status.json`. The detached process sends stdout and stderr to `train.log` in the log directory. The smoke run ends after the small verification and skips full embedding export.

The local `vendor_manifest.json` recorded the original file provenance and SHA-256 values. The preparation manifest and configuration identify the external knowledge and training inputs.

This experiment learns cell representations on the original donor split and selects a checkpoint by validation RNA reconstruction. The external DG knowledge is a fixed, shared prior. Performance on genes present in that prior or on the original split cannot establish generalization to held-out genes or a new cohort.
