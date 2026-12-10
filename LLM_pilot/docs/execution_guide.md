# Running the LLM pilot

> The `my_*` run paths are historical examples. Paths for outputs outside this checkout are shown as text. Follow the results links in the LLM overview for available outputs.

The overall study direction is described in Research_Master_Handoff.md. The project develops pipelines and models for predicting cell states and perturbation responses by comparing expression, text, gene-graph, and chemical priors.

The initial ASD/NDD pilot implements input preparation, model execution, and donor-level evaluation for scELMo, GenePT, LangCell, and biolord. Runs were recorded for GenePT, scELMo, PCA, LangCell, and biolord on the full Velmeshev2019 and Dup15q cohorts. The analysis reports document eligibility and reasons for excluding specific comparisons. Combining text, graph, and chemical priors and modeling perturbation transitions were planned as follow-up work. Earlier handoff notes were archived in `Common/handoffs/archive/`.

The walkthrough covers **the current workflow from inputs through preprocessing, model execution, and evaluation**, including the roles of the scripts and functions. It uses the settings from `my_genept1` and distinguishes implemented features from proposed experiments. [Analysis and code walkthrough](analysis_pipeline_walkthrough.md)

A separate review describes the published analysis procedures and experimental controls for the four models. [Published pipelines and comparison design](original_paper_shift_pipelines_20261106.md)

The pilot preprocessing and evaluation design v0.1 specifies common preprocessing for Velmeshev2019 and Dup15q, three pooling and normalization conditions, primary and secondary metrics, and criteria for retaining or deferring results. Since 2026-11-10, `20/30 --protocol <YAML> --dataset <key>` has supported common preprocessing and the primary evaluation. The remaining supplemental tests and decision rules were outside the implemented scope. Existing native runs omit `--protocol`. The original-data specification is under `Common/data/metadata/pilot_protocol_v01/`, and the singlet specification is under `Common/data/metadata/pilot_protocol_singlets_v01/`.

## Run a new analysis with common preprocessing

```bash
cd '/workspace/asd-ndd-model'
source Common/scripts/01_environment/activate.sh analysis

# Check the cohort, genes, and split without executing a model.
python LLM_pilot/scripts/02_embedding/run_analysis.py --model genept \
  --protocol Common/configs/pilot_protocol_singlets_v01.yaml \
  --dataset velmeshev --plan-only

# Apply PP1 and save embeddings, the primary evaluation, and figures to a new directory.
python LLM_pilot/scripts/02_embedding/run_analysis.py --model genept \
  --protocol Common/configs/pilot_protocol_singlets_v01.yaml \
  --dataset velmeshev --preprocessing-condition PP1 \
  --output LLM_pilot/results/analyses/velmeshev_common_genept_PP1
```

The runner reads input paths from the YAML. To use different inputs, make a copy of the YAML and set `datasets.<key>.input` and `metadata_directory` to the new paths. If metadata is missing, the runner invokes `07` to generate and freeze it. It stops if the inputs, settings, genes, or splits in an existing specification have changed.

- The singlet primary analysis uses 22,838 shared gene symbols, 12,608 Velmeshev PFC cells from 21 donors (12 ASD, 9 controls), and 10,148 Perez 150 DIV cells from 6 lines. It selects groups that meet all three anchor criteria and retains cells from those anchors.
- Use `--dataset dup15q` for Perez. The alternative model options are `--model scelmo/langcell/pca/biolord`.
- GenePT and scELMo support PP0=`aa`, PP1=`wa`, and PP2=`wa` followed by per-cell L2 normalization. PP1 is the default. All conditions sum duplicate-gene raw counts, then calculate CP10K and log1p using the original full library size.
- Omit `--preprocessing-condition` for LangCell, PCA, and biolord. LangCell uses the official tokenizer and native gene vocabulary on the same cohort.
- `30 --protocol --model pca` fits HVG selection and PCA on the training groups in each split. It saves transforms and split records in `artifacts/<split>/`. Running `20 --protocol --model pca` to produce embeddings alone fits a descriptive PCA on the full selected cohort.
- Biolord is a transductive reference on the same cohort. Downstream evaluation uses the splits explicitly specified in YAML for every model.
- This workflow covers **common preprocessing and the within-split primary AUROC/BA evaluation**. Bootstrap confidence intervals, shift permutations, and QC-only controls remain outside this workflow.

The existing `LLM_pilot/results/analyses/*_singlets_*` and `disease_signal_v1/run_001` runs use the native preprocessing workflow. Keep them separate from runs under the common protocol. See the common preprocessing guide for the implementation scope.

**The common PP1 rerun finished on 2026-11-10.** Primary AUROC and BA for two datasets × five models were saved in a new run directory. The historical outputs include the integrated results and interpretation, the model comparison table, and a 133/133 verification record.
The historical storage path is `/inputs/research-storage/common_protocol_20261110/run_001`.
GenePT and scELMo recomputed PP1 on the shared genes, PCA was refitted on 39 training splits, and biolord trained for 50 epochs on each cohort. LangCell reused frozen embeddings with matching count and checkpoint hashes and was evaluated again.
LangCell had the highest observed score for the primary seed. Velmeshev rankings varied substantially by seed, so that result alone does not establish overall superiority.
This rerun covered the primary endpoints. Disease axes, input perturbation, Milo, confidence intervals, and permutation tests were outside its scope.

To rerun the same settings in a new batch directory, use the following commands.

```bash
python LLM_pilot/scripts/02_embedding/run_protocol_batch.py --output /path/to/new_batch --workers 3
python LLM_pilot/scripts/02_embedding/summarize_protocol_batch.py --input /path/to/new_batch
```

## Five-model comparison on singlets

**The comparison metrics, Milo analysis, figures, and verification for two datasets × five models were completed on 2026-11-09.** The workflow applied the same evaluation settings to existing singlet embeddings. It saved results for four models and the PCA baseline separately by dataset.

| Dataset | Comparison report | Metrics table |
|---|---|---|
| Velmeshev singlets | Historical report | Historical comparison metrics |
| Perez singlets | Historical report | Historical comparison metrics |

The historical figure guide documents the workflow, calculation and aggregation units for the metrics, and the results and interpretation of **eight figures**. It replotted the existing AUC values and used the saved Milo tables for supplemental region- and DIV-level figures. Sections 6–7 of the report document the conclusions, discussion items, and near-term work identified in the master handoff. A companion publication draft listed the training environment and output locations. Its figure bundle contained eight PNGs numbered to match the text.

Artifact verification passed 82/82 checks for Velmeshev and 87/87 for Perez. The reports include metric definitions, donor-level AUC intervals, classification of the common PFC or 150 DIV cohort, context- and cell-type-specific distance tests, and Milo tables. The vectorized Milo distance computation was checked against the original implementation and reproduced logFC, p-values, and Spatial FDR.

The historical analysis directories were preserved. Separate comparison directories contain kNN purity, batch ASW, native donor AUROC, LODO/LPO, group-balanced E-distance, MMD, sliced Wasserstein distance, group-level permutations, and Milo results. Distance and batch metrics are calculated within brain region or DIV. The 3-versus-3 line tests exhaustively evaluate all 20 label assignments. The comparison retains native preprocessing by model and the transductive fitting scope of PCA and biolord. [Evaluation settings](../configs/evaluation_metrics_v1.yaml)

```bash
source Common/scripts/01_environment/activate.sh analysis
python LLM_pilot/scripts/03_comparison/compare_models.py --dataset velmeshev --output /path/to/new_comparison
python LLM_pilot/scripts/03_comparison/summarize_comparison.py --input /path/to/new_comparison
python LLM_pilot/scripts/03_comparison/validate_comparison.py --input /path/to/new_comparison
```

Use `--dataset perez` for Perez. `24` computes metrics and runs Milo for all five models.
`25` adds native macro AUC intervals and contrasts against PCA using shared donor resamples. It also adds PFC or 150 DIV classification on the same groups and primary types and generates the comparison figures.
`26` checks cell sampling across models, permutations, BH adjustment, reproduction of existing AUCs, and Milo results, then writes `validation.json`.
Use `24 --resume` only to continue an interrupted run with the recorded settings.
MiloR and edgeR use the separate R environment in `Common/envs/milo.yml`, with exact versions in `Common/envs/milo.conda-explicit.txt`. Set the Rscript path in the evaluation YAML.
The historical comparison files were stored under `/inputs/research-storage/metrics_20261109/benchmarks/`, with symlinks from the project paths.

## Full singlet analysis, 2026-11-09

The archived singlet inputs were used for two datasets × five models, for ten completed analyses.
Velmeshev used **99,634 cells from 31 donors and 17 cell types**. Perez used **97,412 cells from 6 iPSC lines and 10 evaluable cell types**.

| Model | Velmeshev singlets | Perez singlets |
|---|---|---|
| biolord | Historical report | Historical report |
| GenePT | Historical report | Historical report |
| LangCell | Historical report | Historical report |
| PCA | Historical report | Historical report |
| scELMo | Historical report | Historical report |

All singlet counts and gene definitions were verified against the original inputs.
GenePT, scELMo, and LangCell reused frozen per-cell embeddings. Classification, shift metrics, and UMAPs were recomputed.
PCA and biolord fitted HVGs and representations on the singlets. Biolord completed 50 epochs.
When embeddings are reused, distinguish analysis time from the initial encoder cost recorded in `original_extraction_runtime_seconds`.

The runs used all singlets, retained the original annotations and the iPSC line described in the run record, and froze the existing donor or line folds. The depth sensitivity check included `log1p_total_counts` as a covariate. Plot point area was 2.
The verification covered **115 figures**, with 12 per brain-tissue model and 11 per organoid model.
The historical files include the input and storage notes, batch plan, completion summary, file verification, and per-model classification and shift tables.
The tables use pooled OOF AUROC under the current runner, with confidence intervals from bootstrapping the fixed OOF predictions.

## Model asset readiness, 2026-11-06

**The official code and packages, gene embeddings, and pretrained LangCell weights were downloaded.**

| Model | Assets and training setup | Smoke test on real inputs |
|---|---|---|
| scELMo | GPT-3.5 embeddings of gene descriptions | 32 cells → 1,536-dimensional embeddings |
| GenePT-w | NCBI gene embeddings with an MD5 matching the official archive | 32 cells → 1,536-dimensional embeddings |
| LangCell | Cell and text encoders, projections, matching head, and tokenizer | 4 cells → 256-dimensional embeddings, plus text and matching inference |
| biolord | Environment for fitting to each dataset. The workflow does not assume reusable general pretrained weights | 32 cells, one CPU training epoch, latent extraction, and saving and reloading weights |

The model asset notes record file locations, official sources, and check results.
These smoke tests verify execution. Performance on the full cohorts is evaluated separately. The weights under `LLM_pilot/results/readiness/biolord_execution_only/` were reserved for the execution check.

## Full-data runs, 2026-11-08

The following runs completed embedding extraction, evaluation, figure generation, and file verification.

| Analysis directory or report | Input dataset | Cells | Cell types evaluated for classification | Figures |
|---|---|---:|---:|---:|
| `../results/analyses/my_langcell/report.md` | Velmeshev2019 | 104,559 | 17 | 12 |
| `../results/analyses/my_biolord/report.md` | Velmeshev2019 | 104,559 | 17 | 12 |
| `../results/analyses/my_langcell1/report.md` | Dup15q Organoids | 106,302 | 10 | 11 |
| `../results/analyses/my_pca1/report.md` | Dup15q Organoids | 106,302 | 10 | 11 |
| `../results/analyses/my_biolord1/report.md` | Dup15q Organoids | 106,302 | 10 | 11 |

Each dataset used the same full cell set and splits as its existing GenePT run.
Biolord's unknown latent was fitted for 50 epochs on all supplied cells with diagnosis labels withheld from the model.
The three Dup15q runs used the same line-level folds, covariates, and minimum of three lines per condition as `my_genept1`.
The historical `my_scelmo1` run retains its original five-group minimum and exclusion decisions.
The historical batch log, completion summary, and file verification record the commands, status, and checks.

## Start by validating input data in the terminal

`Common/scripts/02_data/dataset_validation.py` checks whether the **metadata and count values in an H5AD satisfy the input contract and support donor-level cross-validation**.

| Check | Requirement |
|---|---|
| File and count location | The H5AD is readable and the selected count layer exists. `--counts-layer X` checks `.X`. |
| Required metadata | Separate donor, condition, and cell-type columns exist in `.obs`, and none has missing or empty values. |
| Cell and gene IDs | `.obs_names` (cell IDs) and `.var_names` (gene IDs) are each unique. This check does not validate duplicates in a separate `gene_symbol` column. |
| Condition labels | At least two conditions are present, and each donor ID has only one condition label. |
| Count values | Scan the **entire** selected matrix in chunks of 1,024 cells. Values must be finite, nonnegative, and within an absolute tolerance of `1e-6` of an integer. |
| Donor split feasibility | `--folds` is at least 2 and the number of unique donor IDs per condition is at least the number of folds. Assign each donor one fold with condition ratios in mind. |

On success, the JSON records cell, gene, and donor totals, counts by condition and cell type, and the validation settings. The TSV records each donor's fold. For `batch`, `brain_region`, `age`, and `sex`, the JSON records **column presence only**.
Validation errors stop execution before any modification to the inputs, cells, or genes.

**Passing these checks establishes input format and split feasibility.** Confirm raw-count provenance in the source documentation. The validator does not establish donor independence, annotation accuracy, or the absence of confounding by batch or sex. QC for low-quality cells, doublets, and mitochondrial fractions and model-specific gene matching are separate steps. The minimum cell count per donor × cell type and the minimum donor count per condition within a type are evaluated downstream. This validator checks donor counts across the whole metadata table.

```bash
cd '/workspace/asd-ndd-model'
source Common/scripts/01_environment/activate.sh analysis
python Common/scripts/02_data/dataset_validation.py \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad \
  --output Common/reports/data/my_validation.json
```

Use **`--input` for the H5AD path and `--output` for the desired output file**.
The example creates `Common/reports/data/my_validation.json` and `Common/reports/data/my_validation.donor_folds.tsv`.
Relative paths are resolved from the working directory. Output directories are created automatically.

When paths are omitted, the script prompts for them in the terminal.

```bash
python Common/scripts/02_data/dataset_validation.py
```

```text
Input H5AD path: Common/data/processed/velmeshev2019_original_counts.h5ad
Output JSON path and filename: LLM_pilot/reports/my_validation.json
```

A missing extension defaults to `.json`. Condition names can differ from `ASD/control`.
Default metadata columns are `donor_id`, `condition`, and `cell_type`. Set alternative names with `--donor-key`, `--condition-key`, and `--cell-type-key`.
Use `--counts-layer X` when raw counts are stored only in `.X`.
Each condition needs at least `--folds` distinct donor IDs (default 3).

The script does not read `LLM_pilot/configs/benchmark.yaml` automatically.
For environment diagnostics, run `python Common/scripts/01_environment/check_environment.py` separately.

## From model execution to evaluation

**One invocation of `LLM_pilot/scripts/02_embedding/run_analysis.py` generates embeddings, evaluates donors, and saves figures, tables, and a report.**
`--input` is the raw-count H5AD and `--output` is the **analysis directory**. The runner prompts for either argument if omitted.
Use one directory per analysis. The runner preserves directories containing existing results.

```bash
source Common/scripts/01_environment/activate.sh analysis
python LLM_pilot/scripts/02_embedding/run_analysis.py \
  --model genept \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad \
  --output LLM_pilot/results/analyses/my_genept
```

For an initial small pilot, add `--max-cells 8192`. Omitting it uses all cells.
A sample of 256 cells can leave too few cells per donor × cell type for most evaluations.
The same input, seed, and max-cells value select the same cells. Donor splits are fixed on the full input before sampling.

To run the same workflow with a different model, start from the `analysis` environment. The runner uses Python from the `models` environment for LangCell or biolord extraction and returns to `analysis` for evaluation.

```bash
python LLM_pilot/scripts/02_embedding/run_analysis.py --model pca \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad --output LLM_pilot/results/analyses/my_pca
python LLM_pilot/scripts/02_embedding/run_analysis.py --model scelmo \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad --output LLM_pilot/results/analyses/my_scelmo
python LLM_pilot/scripts/02_embedding/run_analysis.py --model langcell \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad --output LLM_pilot/results/analyses/my_langcell \
  --batch-size 8 --device cpu
python LLM_pilot/scripts/02_embedding/run_analysis.py --model biolord \
  --input Common/data/processed/velmeshev2019_original_counts.h5ad --output LLM_pilot/results/analyses/my_biolord \
  --epochs 50
```

LangCell and biolord default to CPU. Select a GPU explicitly, for example with `--device cuda:0`.
If the required assets are missing, first run `python LLM_pilot/scripts/01_assets/download_model_assets.py`.

### Analysis directory layout

```text
LLM_pilot/results/analyses/my_genept/
├── report.md                       # Results, exclusions, and interpretive limits
├── analysis_config.json             # Model and evaluation input settings
├── evaluation_config.json           # Settings used for evaluation
├── run_manifest.json                # Completion or failure status and commands
├── embeddings/                      # Cell embeddings, donor centroids, and shift directions
│   ├── genept.h5ad
│   ├── genept.run.json              # Asset SHA-256, preprocessing, fit scope, and cost
│   ├── genept.genes.tsv
│   ├── donor_centroids.h5ad
│   └── disease_directions.npz       # When any cell type is evaluable
├── figures/                         # UMAP, cell composition, donor ROC, shift reproducibility
├── tables/                          # Metrics, OOF predictions, folds, covariates, permutations, sensitivity
├── metrics/evaluation.json          # Structured metrics and limitations
└── LLM_pilot/logs/                            # Model and evaluation logs and commands
```

Biolord weights are saved to `embeddings/biolord.biolord_model/` within the analysis directory.
The result H5AD contains embeddings. The original counts are retained in the input file.

### Evaluation outputs

- **Donor holdout classification by cell type.** Evaluate L2-regularized logistic regression on donor-mean embeddings. Save balanced accuracy, AUROC, donor-bootstrap 95% intervals, and donor-level OOF predictions.
- **Covariate sensitivity.** Compare a baseline using the available age, sex, region, batch, PMI, and RIN variables with embeddings linearly adjusted for covariates in each training fold. Use the same folds for both. Fit scaling, imputation, adjustment, and classification on training donors only. Summarize multiple region or batch values within a donor as cell fractions and numeric covariates as donor means.
- **Disease shift.** Calculate the difference of donor-balanced centroids, a within-model donor-label permutation null, donor-bootstrap estimates, direction agreement between disjoint halves of the donors, and leave-one-donor-out sensitivity. Report BH-adjusted permutation p-values across cell types.
- **Figures and records.** Save UMAPs by condition, cell type, donor, batch, region, age, and sex, plus plots for composition, ROC, and shift. Record covariate overlap and run cost. PCA or UMAP coordinates generated for figures are excluded from classifier inputs.

The defaults require **at least 20 cells per donor × cell type and 5 donors per condition**, with 3 folds and 1,000 bootstrap and 1,000 permutation draws. When an eligibility threshold fails or an existing fold loses one of its conditions after filtering, record the exclusion in `tables/cell_type_status.tsv`.
Set `--min-cells`, `--min-donors`, `--folds`, `--bootstrap`, `--permutations`, and `--seed` before running. The runner saves the actual settings in each analysis directory and does not load `LLM_pilot/configs/benchmark.yaml` automatically.

Use `--region PFC` or `--region ACC` for a single brain region. The default uses all provided regions and adjusts for region composition.
Specify metadata with `--donor-key`, `--condition-key`, `--cell-type-key`, `--region-key`, `--control-label`, and `--disease-label`. Set covariates with `--covariates` and `--numeric-covariates`.
To reuse donor splits for another model, set `--folds-file LLM_pilot/results/analyses/my_genept/tables/donor_folds.tsv`.

Permutations are **exploratory and unstratified by covariates** and assume exchangeable donor labels. The pipeline withholds a cell type's p-value if it detects complete categorical confounding. Linear adjustment alone cannot establish disease specificity.
Bootstrap intervals for norms describe variability, while prediction intervals resample fixed OOF predictions and omit variation from refitting.
Interpret shift norms and UMAP separation within their respective spaces. DEG and pathway analyses, external replication, and integration evaluation were planned as follow-up work.

GenePT-w uses `aa` pooling by default, and scELMo uses `wa`. Both sum duplicate-ID counts before CP10K and log1p transformation. They use frozen official gene priors. Disease adaptors and fine-tuning are outside this run's scope.
Control the settings with `--pooling`, `--normalization`, `--gene-column`, and `--asset`.
LangCell uses raw counts and the official rank tokenizer. PCA and biolord use CP10K and log1p with 2,000 HVGs by default.

**PCA and biolord are transductive in this workflow**, as they fit to all supplied cells. Downstream donor cross-validation therefore assesses the classification procedure conditional on those fitted representations.
Biolord defaults to no known attributes. To supply one, use an option such as `--known-attributes cell_type`. Disease separation after providing the diagnosis label as an input is conditional on that label.

### Evaluate existing embeddings

```bash
python Common/scripts/03_evaluation/evaluate_embeddings.py \
  --input /path/to/existing_embedding.h5ad \
  --output LLM_pilot/results/analyses/my_existing_embedding
```

The runner preserves the original embedding and copies it to the new analysis directory. Use an `.obsm` key such as `--embedding-key X_scVI` to evaluate an existing encoder or integration result.
If the fit scope of an external embedding is undocumented, report it as `unknown`. Use `--no-umap` to generate PCA figures without computing UMAP.

UMAP and PCA plots default to borderless points with area `2 pt²`. Set `--point-size 0.25`, for example, in `30` or `21`. The legend size stays fixed, and a seed controls random plotting order.
Existing coordinates can be reused to redraw figures. Redrawing replaces the PNGs in place.

```bash
python LLM_pilot/scripts/03_comparison/redraw_figures.py --all
# Redraw one analysis only.
python LLM_pilot/scripts/03_comparison/redraw_figures.py --input LLM_pilot/results/analyses/my_langcell --point-size 0.25
```

To extract embeddings without running evaluation, use `LLM_pilot/scripts/02_embedding/run_model.py --model ... --input ... --output FILE.h5ad`. For this command, `--output` is an **H5AD filename**. For the analysis and evaluation commands above, it is an **analysis directory**.
`Common/scripts/01_environment/smoke_analysis.py` and `LLM_pilot/scripts/01_assets/smoke_models.py` check installation with synthetic data.
The earlier model smoke tests were recorded in `LLM_pilot/reports/readiness/model_execution_status.json`. Their temporary embeddings and checkpoints were removed.

## Optional Jupyter setup

```bash
jupyter lab --no-browser --ip=127.0.0.1
```

This command starts a server for notebook work. Terminal-based validation can run directly.

In VS Code, the default interpreter for this project is `.envs/analysis/bin/python`.
The notebook kernels are `ASD+NDD (analysis, Python 3.10)` and `ASD+NDD (models, Python 3.10)`. Jupyter listens on localhost and can use the remote IDE's port forwarding.

## Environments

| Environment | Purpose | Key packages |
|---|---|---|
| `.envs/analysis` | Shared QC, metadata, statistics, visualization, and the scELMo and GenePT matrix workflows | Python 3.10, NumPy 1.26.4, Scanpy 1.10.4, AnnData 0.10.9, sklearn 1.5.2, JupyterLab |
| `.envs/models` | Compatible older dependencies for LangCell and biolord | torch 2.0.1 CUDA 11.7, Scanpy 1.9.3, NumPy 1.23.4, Transformers 4.39.1, scvi-tools 1.1.6 |

The existing Conda environments and shell initialization files were preserved. A separate environment shares dependencies between the two models to reduce duplicated CUDA storage. Switch with `source Common/scripts/01_environment/activate.sh models`.
PyTorch can use the GPU, while the supplemental JAX dependency is configured for CPU. Check available GPU memory with `nvidia-smi` before starting GPU training. The default is CPU.

If the prompt shows both `.venv` and the analysis environment and the command returns `No module named 'anndata'`, rerun `source Common/scripts/01_environment/activate.sh analysis`. The activation script cleans up virtual-environment paths inherited from the editor.
Use `.envs/analysis/bin/python` directly to select the interpreter containing `anndata`.

To reinstall the environments, run the following.

```bash
python3 LLM_pilot/scripts/01_assets/fetch_model_sources.py
bash Common/scripts/01_environment/bootstrap.sh analysis
bash Common/scripts/01_environment/bootstrap.sh models
bash Common/scripts/01_environment/register_kernels.sh
```

Direct dependencies are in `Common/envs/*.in`, the verified package set is in `Common/envs/*.lock.txt`, and the base Conda packages are in `Common/envs/analysis.conda-explicit.txt`. Official source revisions are pinned in `LLM_pilot/configs/model_sources.json`.
The model environment installs the local Geneformer and biolord sources in editable mode.

## Verify execution

### Downloaded assets and pretrained weights

```bash
source Common/scripts/01_environment/activate.sh analysis
python LLM_pilot/scripts/01_assets/download_model_assets.py

source Common/scripts/01_environment/activate.sh models
python LLM_pilot/scripts/01_assets/verify_model_assets.py
```

The downloader checks existing files and retrieves missing ones.
The verification script reads a few cells from the original published inputs and leaves those files unchanged.
To check a single model, pass `--only scelmo`, `--only genept`, `--only langcell`, or `--only biolord`.
Results go to `LLM_pilot/reports/ready_*.json` and `LLM_pilot/results/readiness/`. CPU is the default.

### Synthetic-data environment checks

```bash
source Common/scripts/01_environment/activate.sh analysis
python Common/scripts/01_environment/smoke_analysis.py
python Common/scripts/02_data/dataset_validation.py \
  --input Common/results/smoke/synthetic_analysis.h5ad \
  --output Common/reports/data/smoke_validation.json

source Common/scripts/01_environment/activate.sh models
python LLM_pilot/scripts/01_assets/smoke_models.py
```

The smoke outputs use synthetic data to verify installation, I/O, and minimal training paths. ASD performance is evaluated separately.
See `Common/reports/environment/environment_check.json`, `LLM_pilot/reports/smoke_*.json`, and `LLM_pilot/logs/` for synthetic checks. The small-scale checks on real data use `LLM_pilot/reports/ready_*.json`.

## Input preparation

On 2026-11-06, the study adopted `rawMatrix.zip` from the author-deposited dataset referenced by the original paper. It retains **104,559 cells × 65,217 genes**, 41 tissue samples, 15 ASD donors and 16 controls, and 17 cell types from the original study. [Author-deposited data](https://cells.ucsc.edu/autism/downloads.html)

The original files are expected at `Common/data/raw/Velmeshev2019/`. The format-converted input, with counts otherwise unchanged and without additional filtering or normalization, is `Common/data/processed/velmeshev2019_original_counts.h5ad`. The default input is set in `LLM_pilot/configs/benchmark.yaml`.
`Common/reports/data/original_velmeshev_preparation.json` records the preparation and verification of all counts before and after saving.

The 43 historical BrainAtlas QC files were archived at `Common/data/reference/Velmeshev2019_BrainAtlas_QC/`. Donor, diagnosis, and matching information from that historical subset is retained as context. The current cohort comes from the author-deposited data.
The input contract and source-preservation rules are described in data/README.md.

Dup15q cortical organoids provide a second input. The dataset includes only the UCSC `Organoids` subset, with 106,302 cells × 36,601 genes, 3 control and 3 Dup15q iPSC lines, and culture days 50, 100, and 150.
The input is `Common/data/processed/dup15q_cortical_organoids_counts.h5ad`, and its dataset record is `LLM_pilot/configs/dup15q_organoids.yaml`.
Since `condition` uses `control` and `Dup15q`, set `--disease-label Dup15q`.
The independent unit is the line. The six lines yield fewer than five groups per condition, so use the separate exploratory criteria and line-level folds.

## Follow-up work identified in the ASD/NDD pilot

1. Inspect QC distributions and donor, batch, and region composition by cell type. Preserve original inputs. If an analysis requires cell or gene selection, use a separate copy and document the selection rules.
2. Preserve duplicate gene symbols until model-specific matching, and record gene mapping and input coverage for every model.
3. Finalize input processing and select the representations to evaluate using the prepared scELMo and GenePT embeddings and the LangCell checkpoint.
4. Apply the specified donor splits and covariate rules to the full cohorts using the shared evaluation. Run model comparisons on the same cells, seeds, and evaluation settings. Use full-cohort evidence for model selection.
5. Design inference on cells from new donors for biolord, which uses fitted cell-specific latents. Report diagnosis-supervised training separately from comparisons using pretrained representations.

The initial GenePT setup check used 8,192 cells from 31 donors, 20 cells per donor × cell type, 5 donors per condition, and 200 bootstrap and 200 permutation draws. It verifies the execution path. Full-cohort evidence is recorded in the separate singlet and model-comparison reports.
The environment preparation record continues in reports/setup_status.md.

## Disease-signal evaluation and input sensitivity v1

On 2026-11-09, a separate pipeline was implemented for diagnosis-stratified kNN purity, diagnostic proximity within a cell type, held-out disease-axis evaluation, and small simulated expression changes. [Configuration](../configs/disease_signal_v1.yaml) · [Methods, inputs, and rerun instructions](disease_signal_v1.md)

The completed run was saved to `LLM_pilot/results/benchmarks/disease_signal_v1/run_001/`.
Each dataset × model directory contains `figures/`, `tables/`, `metrics/`, `artifacts/`, `LLM_pilot/logs/`, and `report.md`.
The historical storage path is `/inputs/research-storage/disease_signal_v1_20261109`. The original inputs and prior outputs were preserved.
Baseline evaluation covered two datasets × five models. Small perturbation tests covered the four models that accept changed inputs. The integrated report and verification record document the outputs.

The expression changes measure input sensitivity. Biological response prediction requires separate validation. Biolord's unknown latent is excluded from re-input testing. Text controls without an identical embedding generation procedure are recorded as `unavailable`. Full-cohort UMAP is optional.
