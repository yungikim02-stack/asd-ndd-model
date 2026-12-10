# Analysis environments and code walkthrough

> The `my_*` run paths are historical examples. Paths for outputs outside this checkout are shown as text. Follow the results links in the LLM overview for available outputs.

Reviewed on 2026-11-07 against the code and the run records in `LLM_pilot/results/analyses/`.
This walkthrough describes implemented behavior. The v0.1 design describes planned common preprocessing and evaluation rules. The master handoff covers the overall research questions.

## 1. Pipeline overview and code reading order

The workflow preserves original counts in H5AD, generates model-specific cell embeddings, averages them per donor or line within each cell type, and evaluates diagnosis classification and disease shift.

```mermaid
flowchart TD
    V[Velmeshev original matrix and annotations] --> P4[04 Convert original data]
    D[Dup15q Organoids original matrix and annotations] --> P6[06 Convert original data]
    P4 --> H[raw-count H5AD]
    P6 --> H
    H --> Q[01 Validate inputs and generate fold TSV separately]
    H --> R[30 Analysis runner fixes folds for the full cohort]
    Q -. Optional fold TSV .-> R
    A[Assets from public gene vectors and checkpoints] --> M[20 Model-specific preprocessing and embedding]
    R --> M
    M --> E[embedding H5AD]
    E --> S[21 Donor aggregation, classification, and shift evaluation]
    S --> O[One analysis directory with embeddings, figures, tables, metrics, and logs]
    H -. Metadata only .-> P7[07 Define common genes, cohorts, and splits for the proposed protocol]
```

`30` automatically calls `20 → 21`. The other script numbers describe separate jobs. `04/06` prepare original inputs, `05` prepares model assets, and `10/11/12` check installation and execution.

Read the code in this order.

1. The integrated command shows which steps run and in what order. [30_run_analysis.py](../scripts/02_embedding/run_analysis.py)
2. The model command shows how options are passed to each implementation. [20_run_model.py](../scripts/02_embedding/run_model.py)
3. The shared input module controls count reading and normalization. [model_io.py](../../Common/src/asd_ndd/model_io.py)
4. The representation module implements model-specific computation. [representations.py](../src/asd_ndd/representations.py)
5. The evaluation command sets options and output locations. [21_evaluate_embeddings.py](../../Common/scripts/03_evaluation/evaluate_embeddings.py)
6. The evaluation module implements aggregation, classification, shift metrics, and plotting. [evaluation.py](../../Common/src/asd_ndd/evaluation.py)
7. Read `04/06` to trace the input sources and `01` and `validation.py` to check the input contract.

## 2. Environments and directories

| Location | Purpose |
|---|---|
| `.envs/analysis/` | Data, statistics, plots, PCA, GenePT, and scELMo. Python 3.10.22, NumPy 1.26.4, Scanpy 1.10.4, AnnData 0.10.9, scikit-learn 1.5.2. |
| `.envs/models/` | LangCell and biolord. Python 3.10.22, PyTorch 2.0.1, Transformers 4.39.1, biolord 0.0.3, scvi-tools 1.1.6. |
| `LLM_pilot/models/` | Official model source checkouts pinned to specific commits, separate from the Python environments. |
| `LLM_pilot/assets/` | Pretrained gene embeddings, LangCell checkpoint, and tokenizer. Experimental inputs are stored separately. |
| `Common/data/raw/` | Author-deposited matrices, barcodes, genes, and metadata. |
| `Common/data/processed/` | Raw-count H5AD model inputs. Processing here standardizes the format and metadata. |
| `Common/src/asd_ndd/` | Shared project code called by CLI scripts in `LLM_pilot/scripts/`. |
| `LLM_pilot/results/analyses/<analysis_name>/` | Outputs from one model extraction and evaluation run. |
| `LLM_pilot/reports/` | Input validation, provenance, installation, and smoke-test records. Final metrics are stored in each analysis directory. |

`source Common/scripts/01_environment/activate.sh analysis` configures Python, `PYTHONPATH=src`, caches, plotting, and threads. It performs environment setup only. Model extraction defaults to CPU. Use an argument such as `--device cuda:0` for LangCell or biolord on GPU.

Start integrated runs in the analysis environment. `30` uses analysis Python for PCA, GenePT, and scELMo and models Python for LangCell and biolord. All subsequent evaluation uses analysis Python.
The VS Code interpreter setting applies when this project is opened as the workspace root. Terminal workflows can run independently of Jupyter.

## 3. Model inputs

| Item | Velmeshev2019 | Perez Dup15q Organoids |
|---|---|---|
| Assay and tissue | Human postmortem brain snRNA-seq | iPSC-derived cortical organoid scRNA-seq |
| Original files | `Common/data/raw/Velmeshev2019/rawMatrix/` | `Common/data/raw/Perez_Dup15q_Organoids/` |
| Input H5AD | `Common/data/processed/velmeshev2019_original_counts.h5ad` | `Common/data/processed/dup15q_cortical_organoids_counts.h5ad` |
| Size | 104,559 cells × 65,217 original feature rows | 106,302 cells × 36,601 original feature rows |
| Conditions | 16 control donors and 15 ASD donors | 3 control lines and 3 Dup15q lines |
| Repeated measures | 41 tissue samples, PFC/ACC | 18 line × DIV samples, DIV 50/100/150 |
| Author-defined cell types | 17 | 11 |
| Meaning of `donor_id` | The original dataset's individual field | A compatibility alias for `cell_line_id`. The verified unit is the cell line. |

Both inputs use the following structure.

```text
adata.X                    cells × genes, original integer counts
adata.layers["counts"]     the same original counts
adata.obs                  per-cell donor_id, condition, cell_type, batch, and other metadata
adata.var                  feature_id, gene_symbol, ensembl_id, and other feature metadata
```

`Common/scripts/02_data/prepare_original_velmeshev.py` converts the original gene × cell matrix to cell × gene CSR and aligns metadata to barcode order. It adds fields including `individual → donor_id`, `cluster → cell_type`, and `region → brain_region`. It preserves original cells, feature rows, and annotations and verifies counts before and after writing. The earlier BrainAtlas-derived files under `Common/data/reference/Velmeshev2019_BrainAtlas_QC/` are retained as reference material.

`Common/scripts/02_data/prepare_dup15q_organoids.py` preserves the author-deposited **Organoids subset** in the same way. It adds `line → cell_line_id/donor_id` and `DIV → days_in_vitro`. Since the source features are gene symbols, it adds Ensembl IDs by exact symbol lookup in the official LangCell/Geneformer dictionary. The 13,138 unmapped rows are retained. DIV is time in culture. All DIV values for a line stay in the same fold.

**Preparation preserves the authors' deposited cell set and raw counts.** Additional mitochondrial, doublet, and low-expression QC, normalization, HVG selection, batch correction, and integration are outside this stage. The deposited cells can reflect filtering performed in the original study.

## 4. Script inventory

| File | Inputs, operation, and outputs | Use |
|---|---|---|
| [fetch_model_sources.py](../scripts/01_assets/fetch_model_sources.py) | Read `model_sources.json` and check out official repositories at pinned revisions under `LLM_pilot/models/` | Initial setup |
| [bootstrap.sh](../../Common/scripts/01_environment/bootstrap.sh) | Install analysis and model dependencies from `Common/envs/*.in` or lockfiles, then run pip check under `.envs/` | Initial setup. Fetch the official sources before installing the model environment |
| [register_kernels.sh](../../Common/scripts/01_environment/register_kernels.sh) | Register Jupyter kernels for the two Python environments | Notebook setup |
| [activate.sh](../../Common/scripts/01_environment/activate.sh) | Set interpreter, PATH, and shared environment variables from the environment name | Start a terminal session |
| [00_check_environment.py](../../Common/scripts/01_environment/check_environment.py) | Inspect imports, versions, pip, memory, and GPU and write JSON | Installation diagnostics |
| [01_dataset_validation.py](../../Common/scripts/02_data/dataset_validation.py) | Check required metadata, IDs, all count values, and split feasibility, then write JSON and a donor-fold TSV | Validate new inputs without changing them |
| [02_inventory_local_data.py](../../Common/scripts/02_data/inventory_local_data.py) | Create file and metadata inventories and reference symlinks for the older BrainAtlas data | Historical data inventory |
| [03_reconcile_candidate_metadata.py](../../Common/scripts/02_data/reconcile_candidate_metadata.py) | Compare labels and cohorts in historical atlas and original metadata and write a report and tables | Provenance comparison. Existing diagnosis labels are preserved |
| [04_prepare_original_velmeshev.py](../../Common/scripts/02_data/prepare_original_velmeshev.py) | Convert and verify the original archive while preserving counts and annotations in a Velmeshev H5AD | Prepare the dataset from the original files |
| [05_download_model_assets.py](../scripts/01_assets/download_model_assets.py) | Download registered assets from their official sources and record integrity under `LLM_pilot/assets/` | Initial model setup. Model analysis uses the downloaded assets locally |
| [06_prepare_dup15q_organoids.py](../../Common/scripts/02_data/prepare_dup15q_organoids.py) | Convert and verify the original Organoids matrix and metadata and write the count H5AD and line folds | Prepare the dataset from the original files |
| [07_prepare_pilot_protocol.py](../../Common/scripts/02_data/prepare_pilot_protocol.py) | Read design YAML and H5AD metadata and define common genes, cohorts, and splits under `Common/data/metadata/pilot_protocol_v01/` | Prepare the common protocol without changing counts or running a model |
| [10_smoke_analysis.py](../../Common/scripts/01_environment/smoke_analysis.py) | Use synthetic counts to test Scanpy, PCA, UMAP, and splitting | Installation check |
| [11_smoke_models.py](../scripts/01_assets/smoke_models.py) | Use synthetic or arbitrary inputs to test tokenizers and model packages | Installation check |
| [12_verify_model_assets.py](../scripts/01_assets/verify_model_assets.py) | Check gene projection, LangCell, and biolord briefly with real counts and official assets and write readiness reports | Verify assets and inference or training paths |
| [20_run_model.py](../scripts/02_embedding/run_model.py) | Preprocess count H5AD with model assets and extract or train representations, then write embedding H5AD, run JSON, and gene TSV | Extract embeddings directly or through `30` |
| [21_evaluate_embeddings.py](../../Common/scripts/03_evaluation/evaluate_embeddings.py) | Aggregate donors, classify, calculate shifts, and plot using an embedding H5AD and metadata | Evaluate existing embeddings directly or through `30` |
| [22_redraw_figures.py](../scripts/03_comparison/redraw_figures.py) | Replace figures using saved coordinates, metadata, and shift tables, with smaller points | Added 2026-11-08. `--all` or `--input ANALYSIS_DIRECTORY` redraws figures in place |
| [30_run_analysis.py](../scripts/02_embedding/run_analysis.py) | Fix folds from counts and CLI settings, call `20 → 21`, and save one analysis directory | Main analysis entry point |

Rerunning `10/11/12` can create smoke and readiness subdirectories. Use those checks when preparing or diagnosing the environment.

`01` uses the following helpers. [validation.py](../../Common/src/asd_ndd/validation.py)

- `validate_obs()` validates donor, condition, and cell-type columns, cell IDs, missing values, and consistency of condition within donors.
- `validate_count_block()` checks that counts are finite, nonnegative, and integer-valued. Provenance of the original counts must be established separately.
- `make_donor_folds()` applies StratifiedKFold to the **donor list**, balancing conditions across folds.

The asset checker `12` uses a separate set of helpers. `digest_file()` calculates hashes. `NumpyDictionaryReader` and `read_gene_dictionary()` load gene dictionaries. `sample_counts()` draws a small condition-balanced sample. `gene_coverage()` measures matching and count coverage. `weighted_gene_probe()` and `langcell_probe_input()` prepare smoke-test inputs and outputs. The GenePT probe in `weighted_gene_probe()` uses L2 normalization. The main extraction command `20` defaults to aa pooling. [model_assets.py](../src/asd_ndd/model_assets.py)

## 5. Blocks in `LLM_pilot/scripts/02_embedding/run_analysis.py`

The blocks below follow `main()` in the reviewed code.

| Code location | Operation |
|---|---|
| Lines 29–48 | Register model, input, output, model options, and shared evaluation options from `21`. Select one model per run |
| Lines 49–62 | Validate options and input paths and require an empty new output directory |
| Lines 65–70 | Read metadata with `CountReader` and fix folds for the full input cohort with `resolve_donor_folds()` |
| Lines 71–81 | Create subdirectories, `planned_donor_folds.tsv`, `analysis_config.json`, and the run manifest |
| Lines 82–93 | Select a Python environment for the model and build the command for `20` |
| Lines 94–102 | Build the command for `21` with the same output directory and fixed folds |
| Lines 103–120 | Run `20` and then `21` on success. Save stdout, stderr, and the commands in `LLM_pilot/logs/` |

The fixed folds apply to **the downstream donor classifier**. `20` does not receive the folds, so PCA and biolord fit once on the supplied cells in the native workflow.

`--region PFC` filters **the evaluation in `21`**. When the full dataset is supplied to PCA or biolord, the full input is still used to learn the representation.

Run `01`, input or asset downloads, and `07` separately as needed.
`--max-cells` uniformly samples cells with a seed in `20`. Use separate preprocessing for QC or donor-balanced sampling.

## 6. `LLM_pilot/scripts/02_embedding/run_model.py` and shared I/O

### Blocks in `20`

| Code location | Operation |
|---|---|
| `named_path()`, line 21 | Convert an explicit path or terminal response to a Path |
| `main()`, lines 31–85 | Validate model-specific options and output H5AD name and protect the input from overwriting |
| Lines 86–98 | Set the batch default and open the count file to select cell rows. The default uses all cells |
| Lines 99–113 | Call `run_gene_projection`, `run_pca`, `run_biolord`, or `run_langcell` |
| Lines 116–145 | Check embedding shape and finiteness and record preprocessing, asset hashes, fitting scope, versions, and runtime |
| Lines 146–163 | Save the embedding H5AD, `.run.json`, and `.genes.tsv` |

`--batch-size` is the number of cells per compute batch. Experimental batches remain in metadata.
`--n-top-genes` applies only to PCA and biolord, and `--epochs` applies only to biolord. If a GenePT config JSON contains `n_top_genes=2000` or `epochs=50`, those options have no effect on GenePT.
`normalization/pooling=null` means no explicit choice was passed. Check `<model>.run.json` for the defaults used.

### `model_io.py`

| Function or method | Operation |
|---|---|
| `CountReader.__init__()` | Open obs, var, and the requested count data. The default is `layers/counts`, with X selected by `--counts-layer X`. Check dimensions and uniqueness of IDs |
| `CountReader.block()` | Read selected cell rows, validate finite nonnegative integer values, and convert to float32 for computation. Read CSR inputs in row blocks and create a full CSR cache for some other formats |
| `CountReader.close()` | Close the original file |
| `normalize_counts()` | Keep a copy as raw counts or transform it to CP10K or log1p(CP10K). A zero-total cell stops processing |

The default logCP10K transform for cell i and gene g is

```text
U_i = sum of counts across all input genes for cell i
Y_ig = log(1 + 10,000 × C_ig / U_i)
```

The original H5AD counts are preserved. `01` checks every row, while the model's `CountReader.block()` checks the rows it actually reads.

## 7. Model inputs and computations

### 7.1 GenePT and scELMo use expression-weighted public gene vectors

`run_gene_projection()` is the shared implementation. The two models use their own public gene dictionaries and default pooling. [representations.py](../src/asd_ndd/representations.py)

```text
raw counts
  → Select the gene ID column
  → Sum counts for matching IDs
  → CP10K using total counts, followed by log1p
  → Sum public gene vectors with expression weights
  → Apply the aa or wa denominator
  → Produce a 1,536-dimensional vector per cell
```

| Function | Purpose |
|---|---|
| `canonical_gene()` | Strip surrounding whitespace and Ensembl version suffixes. Gene aliases remain as supplied |
| `load_gene_embeddings()` | Read the local official gene-to-vector dictionary from pickle or NPZ and validate dimensions, finiteness, and ambiguous duplicates |
| `gene_values()` | Read IDs from the selected `.var` column or `var_names` |
| `aggregation()` | Create a sparse transform that sums original counts for identical IDs. Empty IDs get individual placeholders |
| `run_gene_projection()` | Match IDs, aggregate counts, normalize, project, pool, and record gene and count coverage |
| `file_sha256()` | Identify the asset used by its hash |

`--gene-column auto` chooses among gene_symbol, ensembl_id, feature_id, and var_names by the largest number of **original feature rows** matching the official dictionary. Its criterion is row coverage.

Let G be the complete gene set after aggregation, S the set supported by the dictionary, and E_g the public gene vector.

```text
numerator_i = Σ(g∈S) Y_ig × E_g
GenePT default aa: z_i = numerator_i / |G|
scELMo default wa: z_i = numerator_i / Σ(g∈G) Y_ig
```

Unsupported genes contribute no vectors to the numerator and still enter library normalization and the pooling denominator. The native workflow uses the full G for each dataset. The common 22,838-gene filter is used in a separate route.
The default GenePT and scELMo routes omit HVG selection and cell-vector L2 normalization.

The runner loads the authors' pretrained text-derived gene vectors locally and combines them with per-cell expression. The projection uses a frozen prior with no language-model inference on each cell, target-data training, diagnosis input, or scELMo adaptor training. Published downstream training is outside the scope of these runs.

### 7.2 PCA as an expression baseline

`expression_data() → run_pca()` follows these steps.

```text
raw counts → CP10K → log1p → Seurat HVG selection, 2,000 by default
           → PCA, up to 50 dimensions by default
```

PCA dimensionality is capped by the number of cells and features. `--n-top-genes 0` retains all features. This workflow uses the original features instead of GenePT's symbol aggregation.
Both HVG selection and PCA are fitted on all supplied cells. In this setting, donor cross-validation assesses the downstream classifier conditional on the fitted representation.

### 7.3 LangCell rank tokens and the pretrained cell encoder

`run_langcell()` calls the official `LangCellTranscriptomeTokenizer.tokenize_anndata()`.

```text
raw counts → Align by Ensembl ID and sum duplicates
           → Select the official coding and miRNA vocabulary
           → CP10K using total UMIs, divided by the pretraining gene median
           → Convert relative ranks of expressed genes to a sequence of token IDs
           → CLS and up to 2,047 gene tokens, with padding and attention mask
           → Pretrained cell BERT → CLS hidden state → pretrained projection
           → L2-normalized 256-dimensional cell embedding
```

The encoder uses the official rank-tokenizer workflow on raw counts. Shared logCP10K preprocessing and HVG selection are unnecessary for this route.
Load the checkpoint's `cell_bert/` and `cell_proj.bin` in evaluation mode without gradients and without condition labels.
`20` uses the cell encoder and projection. `12` separately tests text encoding and cell–text matching during asset verification.

### 7.4 Biolord learns a representation on the supplied dataset

`expression_data() → run_biolord()` follows these steps.

```text
raw counts → CP10K → log1p → 2,000 HVGs by default
           → biolord with a Gaussian expression likelihood
           → Train on all supplied cells for 50 epochs by default
           → Save the unknown latent, 32-dimensional by default, and checkpoint
```

This path uses `train_size=1`, validation=0, and no early stopping.
`--known-attributes` defaults to an empty list and supplies categorical attributes when set. If diagnosis is a known attribute, disease separation is conditional on that input.

The unknown latent is a learned parameter per cell. The adapter fits an exploratory representation on the full supplied data. Inference of new donor cells with a frozen encoder would require a separate protocol.

### 7.5 Model output H5AD

```text
Input:  X = cells × genes, original counts
Output: X = cells × embedding dimensions
        obsm["X_genept" and similar keys] = the same cell embedding
        obs = metadata for the selected input cells
        var_names = embedding_0, embedding_1, ...
        uns["model_run_json"] = preprocessing, assets, and fit-scope records
```

Use the embedding H5AD for downstream evaluation. Model extraction still requires the raw-count input.
`<model>.genes.tsv` records gene support or the features retained by PCA or biolord.

## 8. Downstream evaluation with `21` and `evaluation.py`

`add_evaluation_arguments()` in `Common/scripts/03_evaluation/evaluate_embeddings.py` defines the options shared with `30`.
`validate_arguments()` checks labels, thresholds, seed, and invalid nuisance-variable inputs.
`main()` prepares the output directory and calls `evaluate_embedding()`.

### Evaluation functions in order

| Function | Input, computation, and result |
|---|---|
| `load_embedding()` | Read the selected `.obsm` key and obs from H5AD, check shape and finiteness, and return cell embedding Z. Provenance or `--embedding-key` is required |
| `resolve_donor_folds()` | Validate the two conditions, donor labels, and optional fold TSV and return the shared folds |
| Region block in `evaluate_embedding()` | When `--region` is set, filter only the **already computed Z and obs** |
| `donor_centroids()` | Compute an arithmetic mean within each donor × cell type and report vectors and cell counts |
| `aggregate_covariates()` | Summarize numeric covariates by mean and missing fraction and categorical covariates by the cell fraction in each category |
| Eligibility checks | Exclude comparisons below the default minimum of 20 cells per group or 5 groups per condition within the cell type. Source counts are preserved |
| `confounding_table()` | Count donors by category and condition. Withhold the permutation p-value for a cell type under complete categorical confounding |
| `shift_statistics()` | Compute condition-level centroid differences, norms, resampling, direction agreement, and sensitivity |
| `classify_donors()` | Use fixed folds, fit scaling, covariate processing, and the classifier in training, and produce OOF probabilities for held-out donors |
| `prediction_metrics()` | Pool OOF predictions and calculate AUROC, balanced accuracy, and bootstrap intervals |
| `bh_adjust()` | Convert valid cell-type shift p-values in the current analysis to BH q-values |
| `create_figures()` | Plot UMAP or PCA, cell composition, ROC, and shift using the embeddings and evaluation tables |
| `write_json()`, `stable_seed()`, `cosine()` | Helpers for JSON output, reproducible cell-type-specific random numbers, and directional similarity |

### 8.1 Classification uses donor vectors within each cell type

For example, average the embeddings of 1,000 L4 cells from a donor into **one L4 donor vector**.
Compare donor vectors within a cell type. Every donor contributes equal weight to the disease and control means.

When there is no region filter, the centroid can combine the same donor's PFC and ACC cells. For Dup15q, it combines several DIV values for the same line. Each cell contributes equal weight within its group, so the result can depend on the time or region composition of the cells. Report the pooled scope explicitly.

### 8.2 Fit the downstream classifier and covariate model within each fold

Exclude test donors from fitting and compare three predictors.

1. `embedding` fits StandardScaler on training embeddings, followed by balanced L2 logistic regression (C=1).
2. `covariates_only` applies training median imputation and scaling to covariates, then fits the same classifier.
3. `embedding_residualized` fits a Ridge model (alpha=1) to predict training embeddings from covariates. Subtract those predictions from the training and test embeddings and classify the residuals. Compute predictors 2 and 3 only when covariates are supplied.

The adjustment is fitted on training donors only and operates on the embedding. It leaves counts and the GenePT encoder untouched.
Skip cell-type classification if filtering leaves a fold whose train or test set lacks one of the conditions.

This AUROC uses **pooled OOF probabilities** across folds. The proposed protocol's primary evaluation averages fold-specific AUROCs instead.
Balanced accuracy uses a probability threshold of 0.5. Confidence intervals resample donors within conditions with fixed OOF predictions. They condition on the fitted encoder and classifier.

### 8.3 Disease shift

After calculating donor means for cell type k, calculate the following.

```text
delta_k = mean(disease donor vectors) − mean(control donor vectors)
shift_norm = ||delta_k||₂
```

Additional outputs include a donor-bootstrap norm interval within conditions, a label-permuted norm null, standardized shift relative to the null, cosine agreement between disjoint donor halves, and leave-one-donor-out sensitivity of the norm and direction. Bootstrap and permutation default to 1,000 each.
Permutations are unstratified by covariates. `permutation_null.tsv` reports the **shift-norm null**.

The shift describes the observed difference across all eligible donors. Predictions of transitions in held-out donors and causal changes after gene knockout or treatment are separate tasks. Raw norms depend on latent scale, so compare them within each model's space.

### 8.4 Plotting space

`create_figures()` samples up to 20,000 cells for plots and projects their embeddings through PCA with up to 50 dimensions followed by two-dimensional UMAP. Use `--no-umap` for PCA plots.
Since 2026-11-08, `plot_cell_coordinates()` has used a default point area of 2 pt², no outline, and seeded plotting order. Set `--point-size` to change the area.
`LLM_pilot/scripts/03_comparison/redraw_figures.py` uses the same helper and saved coordinates to replace existing plots.
`plot_shift_summary()` uses the saved shift statistics with a point area of 12 pt².
This PCA is a plotting transform, distinct from the expression baseline selected with `--model pca`. Classification and shift use the original representation.

`umap_condition.png`, `umap_cell_type.png`, and `umap_donor_id.png` color the same coordinates differently. The plots can include cells excluded from the donor-level comparisons on eligibility grounds.
`disease_shift.png` summarizes standardized shift and direction reproducibility.
`embeddings/disease_directions.npz` retains the directions in the original embedding space. The current plotting pipeline does not draw control-to-disease arrows on UMAP. UMAP is nonlinear, so the first two components of a 1,536-dimensional delta cannot be read as a UMAP arrow.

## 9. Trace the historical `my_genept1` run

The historical settings and eligibility decisions are recorded in `../results/analyses/my_genept1/analysis_config.json`, `../results/analyses/my_genept1/embeddings/genept.run.json`, `../results/analyses/my_genept1/evaluation_config.json`, and `../results/analyses/my_genept1/tables/cell_type_status.tsv`.

```text
Dup15q organoid count H5AD: 106,302 × 36,601
  → counts layer, all cells and DIV 50/100/150
  → gene_symbol, with 36,601 genes retained after aggregation
  → 22,499 matches to the public GenePT dictionary
  → CP10K using total UMIs, followed by log1p
  → Expression-weighted matched gene vectors divided by all 36,601 genes (aa)
  → 106,302 × 1,536 cell embeddings
  → For each cell type, average cells from all DIVs within each line
  → 3 control lines and 3 Dup15q lines, using the specified 3-fold map
  → At least 20 cells per group and 3 lines per condition
  → Complete classification and shift for 10 of 11 cell types, excluding AST
```

Approximately 61.5% of genes matched. The matched genes covered approximately 95.2% of raw counts on average across cells. These figures describe asset coverage.
Covariates were days_in_vitro, sex, capture/sequencing batch, source, and reprograming. `source` records the iPSC tissue of origin, independently of the assayed cell type.

| Analysis | Input and pooling | Cells and supported genes | Minimum groups per condition | Cell types with completed classification |
|---|---|---|---:|---:|
| `my_genept` | Velmeshev / aa | 104,559 / 30,430 | 5 | 17 |
| `my_scelmo` | Velmeshev / wa | 104,559 / 33,117 | 5 | 17 |
| `my_genept1` | Dup15q / aa | 106,302 / 22,499 | 3 | 10 |
| `my_scelmo1` | Dup15q / wa | 106,302 / 23,489 | 5 | 0 |

In `my_scelmo1`, there were 3 lines per condition and the minimum was 5. All cell types were excluded from evaluation. The run produced embeddings, but its eligibility rule left no comparable classification metric.
Velmeshev's GenePT and scELMo runs aggregated 65,217 original features by symbol to a 59,074-gene universe. All four runs used the pooled regions or DIV values.

## 10. Reading the outputs

```text
LLM_pilot/results/analyses/<analysis_name>/
├── analysis_config.json          User options and CLI defaults
├── evaluation_config.json        Options used for evaluation
├── run_manifest.json             Completion or failure status
├── report.md                     Evaluation summary and reasons for exclusion
├── embeddings/
│   ├── <model>.h5ad              Cell-level latent
│   ├── <model>.run.json          Normalization, pooling, coverage, asset hashes, and fit scope
│   ├── <model>.genes.tsv         Gene support or selected features
│   ├── donor_centroids.h5ad      Donor × cell-type vectors, including groups below thresholds
│   └── disease_directions.npz    Disease-minus-control directions by cell type
├── tables/
│   ├── planned_donor_folds.tsv   Folds fixed by 30 before model execution
│   ├── donor_folds.tsv           Folds used in evaluation
│   ├── donor_cell_type_counts.tsv  Cell counts and eligibility by group
│   ├── cell_type_status.tsv      Completion or exclusion with reasons
│   ├── donor_covariates.tsv      Covariates aggregated by group
│   ├── donor_oof_predictions.tsv  Test prediction probabilities by group
│   ├── donor_classification.tsv  AUROC, BA, and CI for the three predictors
│   ├── disease_shift.tsv         Direction magnitude, null, p/q, and reproducibility
│   ├── permutation_null.tsv      Shift norms under donor-label permutation
│   ├── split_half_*.tsv          Cosine agreement between donor halves
│   ├── leave_one_donor_out.tsv    Sensitivity to leaving out one donor
│   ├── confounder_overlap*.tsv    Overlap of categorical covariates and diagnosis
│   └── plot_coordinates.tsv      Cell IDs and 2D coordinates used in plots
├── figures/                     UMAP or PCA, cell counts, ROC, and shift summaries
├── metrics/evaluation.json      Structured evaluation settings, metrics, and limitations
└── LLM_pilot/logs/                        Model and evaluation logs and commands
```

Start with `report.md`, then read `cell_type_status.tsv`, `<model>.run.json`, `donor_classification.tsv` or `disease_shift.tsv`, and finally `figures/`. Eligibility determines which comparisons have reported metrics. Shift files are written when at least one cell type is evaluable.
`held_out_donor_evaluation_performed=false` in `<model>.run.json` refers to extraction in `20`. Check `run_manifest.json` and `metrics/evaluation.json` for the status of the downstream evaluation in `21`.

## 11. Changing the input, preprocessing, or evaluation

Use CLI options for standard runs. Extend the corresponding module for new behavior.

| Change | Option and implementation |
|---|---|
| Input file and analysis name | `30 --input ... --output LLM_pilot/results/analyses/<new_name>` |
| Raw-count location | `--counts-layer counts` or `X` in `model_io.py` |
| Donor, condition, cell type, and labels | `--donor-key`, `--condition-key`, `--cell-type-key`, `--control-label`, `--disease-label` in the shared options for `21` |
| Model | `--model pca/genept/scelmo/langcell/biolord` in `20` |
| Gene IDs and dictionary for GenePT or scELMo | `--gene-column` and `--asset` in `run_gene_projection()` |
| GenePT or scELMo normalization and pooling | `--normalization`, `--target-sum`, and `--pooling` in `normalize_counts()` and `run_gene_projection()` |
| LangCell checkpoint | `--checkpoint` in `run_langcell()` |
| PCA or biolord HVGs and dimensions | `--n-top-genes` and `--n-components` in `expression_data()` and the model functions |
| Biolord training settings | `--epochs` and `--known-attributes` in `run_biolord()` |
| Minimum groups or cells and resampling counts | `--min-donors`, `--min-cells`, `--bootstrap`, and `--permutations` in `EvaluationConfig` and `evaluate_embedding()` |
| Fixed splits and seed | `--folds-file` or `--folds`, and `--seed` in `resolve_donor_folds()` |
| Evaluation region or time point | `--region-key` and `--region` filter during evaluation. Prepare a separate input to restrict the training cohort |
| Covariates | `--covariates` and `--numeric-covariates` in `aggregate_covariates()` and `classify_donors()` |
| Evaluation of another encoder or integration latent | An option such as `21 --embedding-key X_scVI` in `load_embedding()` |
| Shared genes, primary cohort, and explicit group splits | `20/30 --protocol <YAML> --dataset <key>`. Use `--plan-only` to check the scope first |
| New QC, models, or evaluation algorithms | Implement in the corresponding module |

Native runs use CLI options and do not automatically read `benchmark.yaml` or `dup15q_organoids.yaml`.
Since 2026-11-10, `20/30 --protocol` has loaded the common preprocessing and cohort from the design YAML.
In protocol mode, `30` computes primary AUROC and BA within the specified splits, replacing `21`'s pooled OOF evaluation. PCA HVGs and loadings are fitted on training groups. Supplemental inference for the full design remained outside this implementation.
The runner rejects CLI overrides of protocol-controlled options and copies the applied settings, cells, genes, and splits to the output directory. The singlet config is `Common/configs/pilot_protocol_singlets_v01.yaml`.
`model_sources.json` and `model_assets.json` are registries for preparing source checkouts and assets.

Use a new output name when starting an analysis from these prepared inputs.

```bash
cd '/workspace/asd-ndd-model'
source Common/scripts/01_environment/activate.sh analysis

# Validate a new input file first. The original counts are preserved.
python Common/scripts/02_data/dataset_validation.py \
  --input Common/data/processed/dup15q_cortical_organoids_counts.h5ad \
  --output LLM_pilot/reports/dup15q_walkthrough_validation.json

# Run the exploratory analysis across all DIVs. The v0.1 primary analysis has a separate protocol.
python LLM_pilot/scripts/02_embedding/run_analysis.py \
  --model genept \
  --input Common/data/processed/dup15q_cortical_organoids_counts.h5ad \
  --output LLM_pilot/results/analyses/dup15q_genept_walkthrough \
  --disease-label Dup15q \
  --min-donors 3 \
  --folds-file LLM_pilot/reports/dup15q_walkthrough_validation.donor_folds.tsv \
  --covariates days_in_vitro sex batch_capture batch_sequencing source reprograming \
  --numeric-covariates days_in_vitro
```

The example illustrates the execution flow. No training, extraction, or evaluation was run while writing the walkthrough. When using another dataset, match the H5AD schema and actual independent group IDs and specify the input, labels, and covariates. Convert source matrices and metadata to H5AD before using this path.

## 12. Implementation status for the historical walkthrough

| Item | Scope of the reviewed runs |
|---|---|
| Preservation of original inputs, model extraction by dataset, and within-type donor classification and shift | Implemented, with full-data GenePT and scELMo run records |
| Full-cohort LangCell and biolord benchmarks | Execution paths and smoke tests were available. Full evaluations were outside the four analysis directories reviewed here |
| Shared 22,838 gene symbols, brain PFC cohort, organoid 150 DIV, and PP0/PP1/PP2 | The v0.1 design and metadata specification were prepared. The four reviewed runs used native processing |
| Fold-specific HVG selection and PCA or encoder training, and nine organoid leave-one-case/one-control splits | Specified in the v0.1 proposal. The native `20 → 21` examples use three folds |
| Text shuffling and random-prior controls | Planned in the master handoff. The reviewed workflow had no automated entry point for these controls |
| scVI, mrVI, or scPoli integration | Outside `30`. Use `21` to evaluate an externally generated `.obsm` latent |
| GEARS, TxPert, cgCompass, scNet, and scPriorgraph | Outside the reviewed CLI and model registry. Each requires an adapter and a comparison protocol |
| Perturbation encoders, transition modeling, and gene-graph or chemical-prior fusion | Follow-up objectives in the master handoff. The reviewed pilot covers state representations and observed disease differences |
| DEG and pathway analysis and external brain-to-organoid validation with a fixed model | Separate analyses outside the reviewed evaluator |

The two datasets were evaluated separately. Even when they share the public gene prior, donor aggregation and classifiers were fitted on each dataset. External validation of a brain-trained model on organoids is a separate experiment. For the native workflow documented here, v0.1 supplies the common preprocessing and evaluation design.
