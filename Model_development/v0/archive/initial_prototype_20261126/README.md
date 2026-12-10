# Initial implementation and experiment record (2026-11-26)

The current model is **[v0](../../README.md)**. This directory preserves the initial implementation and experiment on the limited HJL dataset. Its version labels, values, and figures describe that historical run. The full integrated run uses the v0 `configs/`, `results/`, and `reports/` directories.

The prototype tested a text, graph, and diagnosis-contrastive design independently of P1/P2. **Official BioBERT encoded descriptions for all 30,031 genes. The first GNN ran for 1,000 updates and the second encoder and diagnosis classifier for 2,000 updates on GPU0. The checkpoint at update 1,700 had the lowest validation loss and was selected. It predicted ASD for all nine test donors, so the prototype did not provide adequate class discrimination.** Synthetic checkpoints serve only to test the pipeline.

## Model design

1. Encode gene descriptions using **frozen BioBERT** and build a graph from external gene relationships. BioBERT encodes the supplied descriptions.
2. Pretrain the first GNN on **masked-edge reconstruction and description preservation** without diagnosis labels.
3. Freeze the pretrained GNN. Aggregate the gene representations within each cell using expression weights.
4. Encode each cell with the second encoder. Average representations within donor × cell type × region groups to obtain donor-level representations.
5. Train the donor representations with **diagnosis-supervised contrastive loss and three-class classification loss**. The classes are Control, ASD, and Dup15q.

Model architecture

PDF · SVG · [Confirmed and pending settings](configs/design_decisions.yaml)

## Parameter updates by objective

| Component | Edge reconstruction | Description preservation | Diagnosis SupCon | Diagnosis classification CE |
|---|---|---|---|---|
| BioBERT, input description vectors, and graph edges | Frozen | Frozen | Frozen | Frozen |
| First GNN encoder | Updated | Updated | **Frozen** | **Frozen** |
| Pretraining edge prediction head | Updated | — | Unused | Unused |
| Pretraining description reconstruction head | — | Updated | Unused | Unused |
| Second diagnosis encoder | — | — | Updated | Updated |
| Contrastive projection head | — | — | Updated | — |
| Final diagnosis decoder | — | — | — | Updated |

Stage one uses `L_prior = L_relation + L_description`. It masks some relationships in **both directions** in the message-passing graph and predicts the masked edges. Unobserved pairs are contrastive examples of unknown biological status. Description preservation uses cosine loss to reconstruct the original frozen BioBERT vector from the GNN output.

Stage two uses `L_disease = L_CE + 0.1 × L_SupCon`. The weight, learning rate, dimensions, and update budget are configurable prototype settings. The frozen first GNN also stays in evaluation mode, which disables dropout.

A positive pair has the **same cell type, region, and diagnosis and different donors**. A negative pair has the same type and region and different diagnoses and donors. Cells or regions from one donor do not count as independent replicates. Sampling balances sufficiently represented diagnoses within each stratum and requires at least two training donors in each of at least two diagnoses. The manifest records strata and diagnoses with insufficient support. The training loop checks that batches have usable contrastive pairs.

The classifier uses the **donor-level representation from the second encoder**. SupCon and classification both train that representation, while each head receives gradients from its own objective.

Classification groups need at least **3 cells** per donor × type × region, and contrastive groups need at least **20 cells**. The objectives use separate batches. All **65** training donors are eligible for classification and **64** for the contrastive objective. Pooling excludes padding positions. The data check verifies these minimum counts.

## Input data

The input is `/inputs/collaborator-rna/data/processed/integrated/v0a_neurons.h5ad`, which combines **brain tissue from Velmeshev 2019, Wamsley 2024, and Perez 2025**. This Perez dataset differs from the earlier organoid input. Before integration, the input was limited to **L2/3 IT, L4-5 IT, and Pvalb**, with up to **400 cells per donor and type**. These results describe the selected cells.

| Component | Analysis scope |
|---|---|
| Original integrated file | 73,340 cells × 30,031 genes, 96 donors |
| Exclusions | All cells from three donors with mixed diagnosis labels |
| Remaining data | **69,740 cells from 93 donors** |
| Donors by diagnosis | Control 44, ASD 41, Dup15q 8 |
| Split | New donor-level **7:2:1** split, with 65 train, 19 validation, and 9 test donors |
| Dup15q split | 5 train, 2 validation, and 1 test donor |
| Expression input | Raw counts from `.X` |
| Donor ID | `obs.donor` groups the same person across studies |

[Input configuration](configs/hjl_input_20261126.json) · Donor split and input verification recorded in the local run

Source dataset and diagnosis are associated. Dup15q is concentrated in Perez, for example. Classification may therefore reflect study effects alongside disease differences, and separation in the learned representation does not by itself establish a disease shift. Test evaluation includes only one Dup15q donor.

## Running the workflow

The run used `/workspace/asd-ndd-model/.envs/gnn/bin/python`. The CLI defaults to CPU and the original full run selected physical GPU0 after its training budget was fixed. Existing data and results are protected against automatic overwrites.

```bash
cd '/workspace/asd-ndd-model/Model_development/v0/archive/initial_prototype_20261126'
/workspace/asd-ndd-model/.envs/gnn/bin/python scripts/run_model.py --help
```

The workflow runs `encode → pretrain → prepare → train`.

- `encode`: Encode `gene_id, description` records from a TSV using frozen BioBERT. Name/ID-only inputs remain identifiable as such.
- `pretrain`: Train the first GNN using the cache and a `source, target, weight` gene-edge TSV. The audit record preserves relation sources and evidence fields. This implementation uses one undirected relation type.
- `prepare`: Read raw CSR counts in batches and compute cell-level representations with the frozen first encoder. Use library sizes from all features in the input H5AD and avoid creating a dense cohort-by-gene matrix. Sum duplicated gene IDs at the raw-count level.
- `train`: Fit the second encoder, projection, and classifier using training donors only. The full run uses 2,000 updates and **selects the lowest classification loss on 19 validation donors, evaluated every 100 updates**. The nine test donors are reserved for final evaluation. The selected model is restored before saving all cell embeddings and final predictions. The CLI compatibility default is `--checkpoint-selection last`. This run explicitly uses `--checkpoint-selection best_validation_loss --validation-every 100`.

Node IDs must align exactly across the feature cache, edge table, and expression columns. The graph uses **official MAP-KG gene–gene relationships** and includes **all 30,031 input genes**. Genes without descriptions retain name/ID features, and genes without edges remain isolated. Computational self-loops support graph operations. The graph uses the supplied relationships rather than inferred links from description similarity.

## Results and verification

Frozen BioBERT inference finished on GPU0 on November 26, 2026. The `assets/biobert_gene_features_30031.npz` cache has shape **30,031 × 768, float32**. The official cased model used `do_lower_case=False`, batch size 16, and maximum length 256. Inputs included 18,081 functional descriptions and 11,950 name/ID-only nodes. This step uses neither patient expression nor diagnosis labels and performs no optimizer updates.

The first GNN completed 1,000 full-graph updates in about 128 seconds. Each update masks 20% of edges, contrasts them with an equal number of unobserved pairs, and reconstructs description vectors. Outputs are under `results/first_encoder_1000_20261126/`. The process runs independently of the SSH session. A terminated worker cannot resume from intermediate optimizer state.

| Training loss | First update | Update 1,000 |
|---|---:|---:|
| Total | 1.6823 | 0.2053 |
| Masked-edge reconstruction | 0.6955 | 0.1914 |
| Description preservation | 0.9868 | 0.0140 |

First GNN training loss

The total loss briefly rose to 0.9822 at update 963 before falling. All values were finite, and the run used the final checkpoint at update 1,000. This stage did not include a held-out edge test or a separate diagnosis assessment.

The gene embeddings have shape **30,031×128, float32**. Checks covered retained BioBERT inputs, exact gene ordering, consistency after saving and reloading, all 1,000 update records, and the frozen GNN's evaluation and no-gradient state. The local run records verification, settings, sources, and a loss plot.

Expression-weighted aggregation of the frozen GNN output produced **69,740×128 cell readouts** under `results/hjl_frozen_readouts_20261126/`. The preprocessing removed 3,600 cells from the three excluded donors and preserved the original row order. The readout is the fixed input to the second encoder. Its preparation uses no diagnosis loss, parameter updates, or cohort-level expression fitting.

Stage-two outputs are stored at `results/disease_joint_2000_valbest_20261126/`. Validation averages **donor × type × region CE within donor, then across donors within diagnosis, then across the three diagnoses**. Each donor receives equal weight within a diagnosis. Evaluation uses all cells from eligible groups in `eval()` and `no_grad()` mode. Ties retain the earliest selected checkpoint.

`validation_history.tsv` records validation every 100 updates. `best_trainable_state.pt` contains the E2 encoder, projection, and classifier with the lowest validation loss. `last_trainable_state.pt` keeps the update-2,000 state. The final `disease_model.pt` stores the **selected state**. Checkpoint fields `updates` and `selected_update` give the selected step, while `total_training_updates` and the manifest's `updates` give all 2,000 completed updates. The detached job survives SSH disconnection, while a terminated worker has no optimizer-state resumption.

All **150 CPU tests** passed before training. They cover donor-balanced validation loss, restoration of the best state, evaluation split boundaries, consistency of final embeddings and predictions with the selected state, and first-encoder freezing.

Stage two completed 2,000 updates on GPU0. Of the 20 validation checks, **update 1,700 had the lowest CE, 0.855579**. Validation CE at update 2,000 was 1.028659. The first GNN's state was unchanged. Classification involved 65 donors and SupCon involved 64. Final cell embeddings have shape **69,740×128**. The projection head produces 64-dimensional donor × type × region representations.

Training loss

Validation checkpoint selection

Final evaluation averages donor × type × region probabilities equally within each donor and evaluates **each independent donor once**. **Three-class macro one-vs-rest AUROC** is the mean of the Control, ASD, and Dup15q one-vs-rest AUROCs. This differs from the binary ASD–Control endpoint. Validation performance includes model selection.

| Split | Independent donors | Accuracy | Balanced accuracy | Macro F1 | Macro OVR AUROC |
|---|---:|---:|---:|---:|---:|
| Train | 65 | 0.3385 | 0.5258 | 0.3184 | 0.6739 |
| Validation | 19 | 0.4211 | 0.5833 | 0.3810 | 0.6818 |
| Test | 9 | 0.4444 | **0.3333** | 0.2051 | 0.6750 |

Test donor confusion matrix

The model predicted **ASD for every test donor**, including 4 Control, 4 ASD, and 1 Dup15q donor. Accuracy was 4/9 and macro AUROC was 0.675. AUROC ranks scores, while predictions choose the largest of the three probabilities. Test AUROC by class was 0.750 for Control, 0.400 for ASD, and 0.875 for Dup15q. Only one test donor had Dup15q, and this diagnosis appeared only in Perez.

The initial run verified implementation, training, validation-based selection, freezer behavior, and output generation. It did not compare the prototype against P1/P2 or other models. Training ended before reviewing test results.

The saved artifacts passed 28 independent CPU checks. Final weights matched the update-1,700 state exactly, and all first-GNN weights and buffers were preserved. Recomputing predictions from 366 stored donor × type × region representations gave a maximum probability error of 1.79×10⁻⁷.

Local run records include performance and integrity checks, donor and group predictions, embedding row order, validation history, and the final checkpoint.

Stage one writes `first_encoder.pt`, `gene_embeddings.npy`, and `genes.tsv`. Stage two writes `disease_model.pt`, `cell_embeddings.npy`, `donor_embeddings.npy`, `contrastive_donor_embeddings.npy`, and `donor_predictions.tsv` with three-class probabilities and donor/type/context fields. Metadata or prediction tables identify the embedding row order.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -m pytest -q tests
/workspace/asd-ndd-model/.envs/gnn/bin/python scripts/run_model.py smoke \
  --num-classes 3 --output reports/new_synthetic_check
```

Synthetic tests use generated inputs instead of real BioBERT, patient, or gene-edge data. They check numerical stability, gradients, donor isolation, checkpointing, and CSR processing.

Design references are [MAP](https://www.nature.com/articles/s42256-026-01286-w), [SupCon](https://arxiv.org/abs/2004.11362), and the [official BioBERT implementation](https://github.com/dmis-lab/biobert). The prototype combines text features, a GNN, and disease-supervised contrastive learning.
