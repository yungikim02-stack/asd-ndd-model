<!-- p2-full-followup-20261112-current -->
> **Full-cohort P2 analysis and follow-up verification are complete.** Embeddings retain all 99,634 Velmeshev cells across ACC and PFC, with 31 donors and 17 types, and all 97,412 Perez cells across 50, 100, and 150 DIV, with six lines and 11 types. Updated reports cover target expression, disease markers, signed input sensitivity, representation decomposition, and prespecified tests with BH-FDR. See the Velmeshev report, Perez report, and independent verification.

# P2 · Common diagnosis loss for the initial subset

This document records the **2026-11-11 subset run and its acceptance criteria**. The settings below apply to `run_20261111`, with 12,608 Velmeshev PFC cells and 10,148 Perez cells at 150 DIV. The [full-cohort P2 design](p2_full_followup_20261112.md) and P2 overview describe the expanded analyses.

The initial design dates to 2026-11-11 and the execution contract to 2026-11-12. The project path is `/workspace/asd-ndd-model`. By 2026-11-12, **all 216 of 216 eligible runs** across the two singlet datasets had completed training, evaluation, and C3/C4 checks. The [execution record](execution_20261111.md) specifies the compact settings, backend, and evaluation changes.

These are the compact settings used in `run_20261111`. Resource checks reduced the proposed 32-cell bags, 20 queries, and 100 controls to **8, 2, and 20**, respectively. The P2 results report covers the final comparison, with supporting evidence in the independent review.

## 1. Research question

**Which GNN encoder learns the most useful state representation under a shared diagnosis classification and ranking objective?** P2 compares encoders adapted from scNET, scGNN 2.0, scGAE, and CGCompass. It trains with diagnosis labels as loss targets for training donors and omits the native reconstruction, clustering, and auxiliary losses.

This document defines the inputs, computational paths, shared loss, training budget, evaluation, and C3/C4 for P2. [P1](p1_native_loss.md) is a separate pipeline that keeps each model's native loss. P2 performance applies to the adapted diagnosis-trained encoders.

## 2. Encoder components

| Model | Path to the shared head | Omitted training components |
|---|---|---|
| **scNET encoder** | Expression → mutual encoder for cell and PPI messages → cell branch → cell embedding | PPI reconstruction rows branch, feature decoder, native reconstruction loss, and graph-pruning schedule |
| **scGNN 2.0 encoder · GAT** | Expression → persistent feature encoder → persistent GAT → cell embedding | Native handler's model recreation and NumPy conversion, cluster AE and EM controller, and reconstruction loss |
| **scGAE encoder** | Expression and cell adjacency → published graph-attention encoder → cell embedding | Expression and adjacency decoders, clustering, and related losses |
| **CGCompass encoder** | Gene, value, and text features → gene GNN → Transformer → cell CLS/readout | Native losses and decoders such as MVG, MVC, ECS, DAB, CCE, and CLS |

Aggregate cell embeddings by donor and type, then apply the same linear diagnosis-head form to each model. Initialize the GNNs, autoencoders, Transformers, and heads randomly. P2 does not warm-start from P1 checkpoints, graphs, or feature encoders. External PPI and gene-text features are recorded as fixed model-specific priors.

### 2.1 Trainable adapters

- **scNET.** The `rows_encoder` is outside the cell-readout path and receives no diagnosis gradient. Audit the gene and cell paths of the mutual encoder that transmits PPI information, along with the `cols_encoder` and head. The unused rows decoder is kept outside the cell representation.
- **scGNN 2.0.** Set `graph_AE_use_GAT=True`. The upstream handler returns embeddings via `detach→NumPy` and recreates the Graph AE. The adapter constructs the feature and GAT modules once and maintains a tensor path to the head. The primary condition omits the nondifferentiable cluster and EM loop. This can make the adapted encoder more similar to scGAE than the complete published methods.
- **scGAE.** Attach the head to the tensor-returning encoder. Use the **`spektral_equations_torch_scaled_v2`** backend, verified against Spektral 0.6 attention equations, and common AdamW. Copy native TensorFlow initial weights. Optimizer and dropout trajectories can differ between frameworks. P2 uses the encoder and head variables and bypasses the NumPy-returning `embedding()` and native-loss `train()` methods.
  - To reproduce the default `scale=True` transform, compute each gene's float64 mean and sample standard deviation (ddof=1) on logCP10K512 from the full label-free cohort. Set the standard deviation to 1 for zero-variance genes. The same fixed statistics apply to `forward`, single-context re-encoding, and C3/C4. The preprocessing tag is `scgae_global_zscore_v1`.
  - Seed Python, NumPy, and TensorFlow with `tf.keras.utils.set_random_seed` and save the initial encoder weights. Store scaling statistics in the checkpoint buffer, `scaling_stats.npz`, and `scaling.json`, and record their SHAs in the manifest. Earlier unscaled and unseeded versions remain in the archive.
- **CGCompass.** Attach the head to the tensor encoder's `cell_emb` rather than the no-grad NumPy output of `test_clus.py` or `encode_batch`. Use `mask_ratio=0` and disable native losses. Read the cell CLS through differentiable tensor L2 normalization for training and evaluation. Set `use_batch_labels=False` and `domain_spec_batchnorm=False` and exclude the unused batch encoder from the optimizer. With `use_batch_labels=True`, batch conditioning is limited to downstream paths that consume the batch embeddings. The P2 readout does not directly take diagnosis or batch as input.

Verify a finite `L_common` gradient and a parameter change after one step for each intended branch. Inspect optimizer membership alongside the gradient audit, since unused native decoders can remain in the module. Record removed branches, new fusion, and changes to normalization. Conditions qualify for the four-model comparison after tensor connectivity and the common loss are verified.

Upstream implementations [scNET](https://github.com/madilabcode/scNET/blob/35ae4485cc411850c1b9c7335067f0b671fa38db/scNET/MultyGraphModel.py), [scGNN Feature AE](https://github.com/OSU-BMBL/scGNN2.0/blob/aa96aad4668ecde094bad88658b1dfc917447209/auto_encoders/feature_AE.py), [scGNN Graph AE](https://github.com/OSU-BMBL/scGNN2.0/blob/aa96aad4668ecde094bad88658b1dfc917447209/auto_encoders/graph_AE.py), [scGAE](https://github.com/ZixiangLuo1161/scGAE/blob/70e512f8590155537efad8dd9f7c29adfab33232/scgae.py), and [CGCompass](https://github.com/epang-ucas/Cell-Graph-Compass/blob/e3a959d143d2930da93c96752ede7940a440f0db/src/models/gene_model.py).

### 2.2 Compact model and input settings

| Model | Inputs and compact architecture | Cell embedding dimensions |
|---|---|---:|
| scNET | 512 genes, cell/PPI mutual path, 256-cell context | 32 |
| scGNN 2.0 | 512 genes, feature hidden dimension 128, GAT hidden dimension 32 with two heads, 256-cell context | 32 |
| scGAE | Fixed scaling of 512 genes, attention 64→32, 256-cell context | 32 |
| CGCompass | **128 genes plus CLS**, hidden dimension 64, three GNN and two Transformer layers, fixed gene-text and relation priors | **64** |

Select 512 genes by label-free HVG variance across the cohort, including the eight prespecified C4 targets. CGCompass uses 128 of those nodes and reserves the C4 targets. Models share the linear head form while retaining their own input gene counts, priors, and latent dimensions. GCN and MLP use 512 genes and 32-dimensional outputs.

C3 markers and controls come from a **shared 128-gene panel** supported by all models (`shared_supported128_v2`). The panel aligns marker and control support while the models retain their own expression inputs. CGCompass quantile-bins values per cell in a fixed gene order, so count changes can leave a bin unchanged. Evaluate model-input changes and report the number of queries eligible to respond.

## 3. Data, graphs, and label access

| Item | Fixed setting |
|---|---|
| Input | `/workspace/asd-ndd-model/Common/data/processed/velmeshev2019_singlets.h5ad` |
| Source data | `layers["counts"]`. The input file, `.X`, and annotations are retained |
| Cohort | PFC L2/3, L4, and L5/6, with **12,608 cells from 21 donors, 12 ASD and nine control** |
| Eligibility | Existing common donor list with at least 20 cells in all three types |
| Primary splits | Existing donor three-fold split with `seed=20261105` |
| Training seeds | 20261111, 20261112, and 20261113 |
| Metadata | Existing singlet list and folds |

Perez uses a separate model comparison with 10,148 L2-3, L4, and L5-6 singlets at 150 DIV from six lines, three per condition. Each of the nine leave-pair-out splits holds out one control and one Dup15q line and trains a new model. The datasets retain separate labels and weights. [Execution record](execution_20261111.md)

The inputs are fixed prepared artifacts for the Velmeshev and Perez subsets. The full datasets include additional regions, DIVs, and types.

### 3.1 Transductive diagnosis-label holdout

Preprocessing, feature selection, and prior fitting can use **unlabeled expression and graphs from the full analysis cohort**. Cell-graph encoders pass messages in contexts that include held-out donors. CGCompass and MLP forward only the bags selected for the training loss, so exposure to evaluation cells differs by architecture. Interpret results as `transductive / diagnosis-label holdout`.

The common loss and diagnosis-aware sampler use **training labels only**. Evaluation diagnoses, pseudo-labels, and donor IDs stay out of node features and head inputs. Held-out scores are excluded from hyperparameter, early stopping, and graph decisions. Cell type defines bags and evaluation strata but is not a head input or an auxiliary classification target. Diagnosis and donor ID are excluded from CGCompass batch inputs.

### 3.2 Fixed training graphs

P2 uses an initial label-free topology held fixed during training. Encoder parameters, including feature encoders and linear layers, train jointly with the head under the common diagnosis loss. The fixed topology replaces native iterative or graph-update procedures tied to other objectives.

Compute CP10K with the original total UMI count, apply log1p, and fit a common PCA15. Stably sort cells by the first component and split them into **256-cell contexts**. Within each context build Euclidean kNN25, symmetrize the directed links by union, and add self-loops. Fill the last context with other unique cells, excluding filler cells from loss and outputs.

scNET, scGNN, scGAE, and GCN share the fixed contexts and edges. Each encoder retains its own self-message and adjacency convention. PCA can use the full cohort, and graph artifacts share a hash. Graph k=25 is separate from evaluation kNN purity at k=30. scNET PPI and CGCompass gene relationships are separate fixed prior graphs. Record node genes, feature transformations, and support masks. Feature selection does not use diagnosis DEG.

P2 excludes feature, gene, or co-expression initialization fitted by P1. P1 native graphs and P2 initial graphs can differ. Topology updates, scNET pruning, and scGNN iteration effects are separate follow-up ablations.

Use **training-donor rows** for C3 centroids, C4 axes, and control selection. Those embeddings still use the full-cohort graph. Primary C3/C4 keeps that original context graph. Unseen-donor evaluation that also excludes expression requires separate fitting and inference adapters after model selection.

## 4. Common loss and sampler

### 4.1 What each update compares

In every update, sample `min(8, cell count)` without replacement from **every training donor × each of the three types**. Redraw in the next update and share the selected cell IDs and order among the four models. Donor means within a type have equal weight. The selected bags define the loss while other cells can still contribute in the context graph. A fold must support both diagnoses.

```text
z[d,c] = mean embedding of donor d and type c in the current bag
s[d,c] = wᵀ z[d,c] + b                 # logit before sigmoid
y[d]   = 1 for disease (ASD or Dup15q), 0 for control

L_diag for type c
  = 0.5 × mean_disease_donor BCEWithLogits(s[d,c], 1)
  + 0.5 × mean_control_donor BCEWithLogits(s[d,c], 0)

L_rank for type c
  = mean { max(0, margin − (s[p,c] − s[n,c])) }
    over all training disease donor p × control donor n pairs in type c

L_common = mean_3types { L_diag + λ × L_rank }
Fixed settings: λ=1, margin=1
```

Ranking pairs use donor logits before sigmoid. The head has the same `Linear(encoder_dim, 1)` form for each native embedding dimension. The three types share one encoder and head. Final evaluation aggregates all eligible cells per donor rather than the training bag.

### 4.2 Objective and optimizer equivalence

Use the same BCE reduction, pair average, diagnosis weights, λ, and margin across conditions. Preflight checks verified numerical agreement between the PyTorch and TensorFlow losses and logit gradients. The main run uses the Torch backend for scGAE as well. The four encoders and GCN and MLP baselines use **AdamW with learning rate=1e-4, weight decay=1e-4, and eps=1e-8**. Encoder and head share the decay policy. The run uses no learning-rate scheduler, gradient clipping, or native-loss pretraining.

Microbatches partition the forward pass. **One loss and optimizer update combine all donor means and pairs.** Optimizing each microbatch separately or detaching saved embeddings would change that objective. CGCompass uses 32-cell microbatches and verified gradient checkpointing and recomputation. Batched finite-gradient checks on GPU are recorded as a separate backend that retains the same loss, gradient, and optimizer calculations. Changes in graph contexts, batch-normalization scope, or model-specific bag size would require separate reporting.

`training.tsv` records total, diagnosis, and ranking losses, the active hinge fraction, and elapsed time. The run also stores the first-step branch gradient audit, checkpoints, and device records. Head norm and embedding-variance time series are planned instrumentation. Check kNN and C3 for a collapsed embedding or a margin satisfied mainly by scaling the head. The primary setting retains its shared objective after failures.

BCE and margin ranking are established objectives. Their combination here is the pilot's shared training criterion. Diagnosis separation in the training data is directly encouraged by that criterion. The common loss does not include C3/C4 targets, perturbation directions, or post-perturbation outcomes. [BCE definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html) · [Ranking definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.MarginRankingLoss.html)

## 5. Training budget and evaluation

Fix **3,000 actual optimizer updates** per fold, seed, and condition. Use one encoder/head optimizer with no per-microbatch step, warmup, or native-loss pretraining. Report all three seeds using the final checkpoints. Model-specific epochs, extra updates, and seed selection are outside the comparison.

Matching update counts controls one part of the training budget. Epoch coverage, FLOPs, cell exposure, message counts, and convergence can still differ. The cell-graph models compute contexts for the same bag loss that CGCompass and MLP compute on selected bags. Device and concurrent workload influence time and memory. Incomplete convergence limits performance conclusions at this budget.

The main comparison freezes the encoder and fits the **same downstream probe**. Fit StandardScaler and balanced L2 logistic regression on training donor means. Use `C=1`, `liblinear`, `max_iter=2000`, and threshold=0.5. Fit a separate scaler and probe using training donors for each **fold × model × seed × type**. This probe differs from the shared diagnosis head trained across all three types. `head_scores.npy` stores head scores. Separate head AUROC reporting was unimplemented.

Use embeddings re-extracted in evaluation mode from the final checkpoint for the primary evaluation and C3/C4. After GPU training, evaluation uses canonical CPU embeddings from the same weights. Save original GPU embeddings, re-extraction SHA, and forced no-op errors separately.

| Evaluation dimension | Metric |
|---|---|
| **Primary score** | Average AUROC across folds for each type, then equally across the three types, then across the three training seeds |
| Supplementary classification | Frozen-probe balanced accuracy and results by type, fold, and seed |
| Cell-type preservation | kNN purity excluding same-donor neighbors, primary k=30 and secondary k=10 and 50 |
| Confounding | Batch ASW within condition and type, and QC-only and batch-only scores. Supplementary covariate-only classification was unimplemented |
| State differences | Donor-balanced energy distance, MMD, sliced Wasserstein distance, and axis stability by type |
| Input response | C3, C4, no-op, mass-matched controls, and dose response |
| Practical checks | Coverage, runtime, memory, and completion |

The primary statistic stays within folds before aggregation. The analysis considers AUROC, kNN purity, and C3 jointly because diagnosis training can trade off against cell-type preservation. Larger distances, UMAP separation, and C3 responses answer different questions. If one primary type fails, the macro result stays incomplete with the originally planned denominator. Baselines are **a simple GCN and MLP trained with the same diagnosis loss**, and a PCA-plus-probe reference in the same transductive fitting scope. The primary comparison is among the four GNN encoders.

### Uncertainty and supervised label permutation

The Velmeshev summary resamples donors with replacement 1,000 times within each fold and diagnosis at fixed checkpoints and splits. Preserve the donor block across all types, models, and training seeds, then recalculate the fold → type → seed mean. The interval is conditional on the fitted encoders and probes, which are reused across resamples. It omits the uncertainty of encoder retraining and architecture selection. For C3/C4, average cell responses within donor first and resample those donor blocks.

Sample SD across three training seeds reflects training variation. The nine Perez leave-pair-out evaluations reuse six lines, so the report does not provide a formal LPO bootstrap CI.

Formal supervised label permutation requires **permuting donor labels and rerunning encoder, head, probe, and selection fitting**. A fixed diagnosis-trained embedding retains the original diagnosis information. The five exploratory shuffled-label retraining checks in the original design and the full permutation test were outside this run. Five checks alone would be diagnostic. The current p/q status is `not_computed`.

## 6. C3 · Marker positive control

**Does the representation retain cell-type marker sensitivity after training for diagnosis prediction?**

1. Use cell-type specificity in training donors to pick the top 10 markers per type from the shared 128 genes, excluding the C4 targets.
2. From evaluation cells of other types, select up to **two** per donor or line and source type. Share the fixed cell IDs across models.
3. Compute the target-type centroid from training donor rows. First average within donor and then balance diagnosis and donor weights.
4. Distribute simulated RNA equal to **1%** of the original query library in proportion to the markers' expression in the target type in training data.
5. Allocate the same total RNA to **20** control bundles matched on expression and detection rate.
6. Re-encode original, marker-modified, and control inputs with the frozen encoder and original context graph.

```text
approach = cosine_distance(original embedding, target centroid)
         − cosine_distance(modified embedding, target centroid)
C3 effect = marker approach − mean matched-control approach
```

Evaluation donors contribute to the original context graph and are excluded from the centroid. Aggregate cells within donor × source/target type, then weight type pairs equally. Plot counts of donors with positive effects, effects and conditional intervals, and type-pair results for the four encoders and PCA. High diagnosis scores can coexist with weaker C3 and kNN cell-type preservation. The compact settings are 1% additional RNA, up to two queries, and 20 controls. Direct comparison with earlier LLM figures requires the same recipe and query panel.

## 7. C4 · Single-gene input perturbation

**Does projection along the diagnosis axis respond specifically to the target, beyond matched RNA increases or decreases?**

| Item | Setting |
|---|---|
| Query | Up to **two cells** per evaluation control donor or line and type, with shared IDs |
| Velmeshev targets and factors | CHD8, SHANK3, SYNGAP1, and ARID1B at **0.5× and 0.25×** the original count |
| Perez targets and factors | UBE3A, GABRB3, GABRA5, and GABRG3 at **1.5× and 2.0×** the original count |
| Control candidates | Match on mean expression and detection rate in training controls within the shared 128 genes. Exclude the targets and C3 markers |
| RNA mass | Match the actual increase or decrease of the target Δcount in each query |
| Valid controls | Require **20**. Fewer yield `insufficient_controls` |

Drop controls that require negative counts and record the number of valid controls and mass error. Query expression determines the mass match. Model responses and evaluation diagnoses are held out of control selection. Freeze a separate axis for each **type, fold, model, and seed** using original training-donor embeddings.

```text
a[c] = mean_train_disease(donor centroid[c]) − mean_train_control(donor centroid[c])
u[c] = a[c] / ||a[c]||
t = dot(modified embedding − original embedding, u[c])
rank = (number of control t < target t + 0.5 × number of ties) / number of valid controls
```

Keep the original axes, centroids, and references fixed after perturbation, separately by type. Positive scores point toward the training disease group, ASD or Dup15q. P2 explicitly trains for that separation. Interpret positive donor counts alongside specificity relative to controls, dose response, and the axis's evaluation performance. Treat a weak axis as exploratory and a zero axis as N/A. Rank is a descriptive relative position. Report rank, target-minus-control projection, donor counts by direction, displacement, within-model RMS scale, and no-op error.

## 8. Frozen re-encoding for C3/C4

- Freeze weights, topology, and reference coordinates. Change the counts of one query. Recompute its features and expression-dependent attention while holding kNN, PPI, HVGs, and co-expression fitting fixed.
- Use saved scGAE means and standard deviations for the modified query.
- In scNET, update the query in both the cell branch and the paths that affect gene features.
- Re-encode scGNN feature→GAT with the same saved tensor modules and weights.
- For CGCompass, share fixed per-query token IDs, order, and edges across original, target, and all control inputs. Keep the data loader from resampling edges and tokens even in `eval()` mode.
- Verify original-embedding reproduction, repeated no-ops, and factor=1. Record changes in actual counts, model inputs, and tokens.
- Distinguish `zero_input_change`, `unsupported_gene`, `input_transform_no_change`, and `embedding_change_at_noise_floor`. Report total and eligible query counts and the fraction with target count=0, including queries with no response.
- Fix the original library denominator for the primary analysis and recompute it for the secondary analysis. Both match controls on actual RNA mass changes. Preserve the observed counts separately from simulated fractional counts.
- Changes propagated to neighboring cells and recomputation of query edges are separate secondary conditions. The primary run retains the full context graph and original checkpoint.

The upstream loader includes random edge sampling. Mark unsupported targets or adapters as `unsupported` and report four-model coverage explicitly. [CGCompass dataset](https://github.com/epang-ucas/Cell-Graph-Compass/blob/e3a959d143d2930da93c96752ede7940a440f0db/src/data/single_cell_dataset.py)

## 9. Execution and outputs

1. Freeze the cohort, label mask, node features, graph hash, linear head, loss equations, optimizer, and budget.
2. On a small shared panel, verify tensor flows, intended branch gradients, numerical loss agreement, and no-op behavior for each adapter.
3. Initialize a new encoder for each donor fold or leave-pair-out split and run the fits below. A checkpoint trained on diagnoses in another fold is outside the holdout design.
4. Freeze the encoder and run the same probe, shift, and C3/C4 evaluations.
5. Report AUROC, kNN, C3, C4, coverage, cost, and completion for the four P2 encoders.

| Dataset | Four GNNs | GCN and MLP | Total P2 fits |
|---|---:|---:|---:|
| Velmeshev, 3 folds × 3 seeds | 36 | 18 | 54 |
| Perez, 9 LPO × 3 seeds | 108 | 54 | 162 |
| Total | **144** | **72** | **216** |

Including 36 P1 fits gives 252 neural fits, plus separate fixed PCA50 references for both datasets. Aggregation requires all three folds or all nine leave-pair-out splits within each of the 36 dataset × model × seed groups.

P2 files live under **`/workspace/asd-ndd-model/GNN_pilot/P2/`**.

| Item | Path relative to project root | Contents |
|---|---|---|
| Configuration | `GNN_pilot/P2/configs/p2_diagnosis_loss_v1.yaml` | Common loss, sampler, budget, seeds, and evaluation |
| Implementation | `GNN_pilot/P2/src/gnn_p2/` | Tensor adapters, shared diagnosis loss, and trainer |
| Entry points | `GNN_pilot/P2/scripts/` | Training, representation extraction, C3/C4, and reporting |
| Results | `GNN_pilot/P2/results/benchmarks/p2_diagnosis_loss_v1/` | Per-run checkpoints, tables, figures, logs, and manifests |

Shared inputs, splits, and evaluation code use `Common/`, and shared upstream assets use `GNN_pilot/assets/`. Store P2 checkpoints and outputs under P2. The public runner adds `Common/src` and `GNN_pilot/P2/src` to the module path to load `gnn_p2`. `train_diagnosis.py --model scgae` directly selects scaled_v2. The main entry point is independent of the GPU supervisor's backend redirect and the legacy compiled TensorFlow path. P1 code, settings, and outputs live separately.

Completion requires a corrected backend contract, canonical CPU re-encoding, common evaluation, C3/C4, and `completion.json`, in addition to the training manifest's 3,000 updates. `embedding_evaluated_perturbation_pending` in `evaluation.json` identifies a completed embedding-evaluation stage with perturbation work pending. Retain code and asset hashes, changed modules, optimizer variables, label access, graphs, loss bags, and completed steps.

Model selection from these results is exploratory. Keep loss, λ, genes, and graphs fixed after evaluation. Validate selection using an inner comparison on outer-training data or a separate brain cohort. The unseen-donor stage excludes evaluation expression from encoder and graph fitting and verifies each inference adapter. In particular, check the cell-axis parameters of scNET and the fixed adjacency size of scGAE. Follow-up structural ablations can isolate a module with the same common model. C3/C4 outputs describe sensitivity to changed model inputs. Measured post-perturbation transcriptomes and treatment responses are outside their scope.
