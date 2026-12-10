# v4 workflow scripts

The version directory is `/workspace/asd-ndd-model/Model_development/v4`. Use `/workspace/asd-ndd-model/.envs/gnn/bin/python`.

| Stage | Script | Purpose |
|---|---|---|
| 01 | `01_01_prepare_disease_texts.py` | Prepare and validate sourced disease descriptions, the original v3 text, and source hashes |
| 01 | `01_02_prepare_coexpression.py` | Build a gene coexpression graph from training donor RNA and generate supporting evidence and reports |
| 02 | `02_01_run_disease_views.py` | Validate shared inputs, encode BioBERT features, and train, evaluate, and report eight conditions × three seeds |
| 02 | `02_02_run_edge_screen.py` | Run the initial 15 E1/E2 fits for R0–R4 × three seeds when GPU 0 is available |
| 02 | `02_03_run_gpu1_graph_comparison.py` | Train and evaluate six new E1/E2 fits for R2 and R3 × three seeds on physical GPU 1 |
| 02 | `02_04_run_projector_comparison.py` | Train and evaluate nine E1/E2 fits for three projector architectures × three seeds on physical GPU 1 |
| 03 | `03_01_evaluate_disease_views.py` | Rebuild metrics, figures, and reports from saved predictions and embeddings |
| 03 | `03_02_evaluate_edge_screen.py` | Re-evaluate the initial 15 graph screen fits and rebuild the report |
| 03 | `03_03_evaluate_gpu1_graph_comparison.py` | Re-evaluate the six GPU 1 fits and rebuild the report |
| 03 | `03_04_evaluate_projector_comparison.py` | Rebuild paired comparisons, figures, and the report for the nine projector fits |

## 01 Prepare disease descriptions

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/01_01_prepare_disease_texts.py'
```

The workflow prepares four types of descriptions for ASD and Dup15q, with four sentences for each type. It verifies hashes before reusing downloaded text and fetches missing sources. This step runs on CPU with public text. To verify the prepared inputs in read-only mode, use the following command.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/01_01_prepare_disease_texts.py' \
  --verify-only
```

Treat any change to the descriptions as a separate experiment. Resuming in an existing result directory requires matching configuration, code, and asset hashes.

## 01_02 Prepare the gene coexpression graph

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/01_02_prepare_coexpression.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/coexpression_20261202.json' \
  --detach
```

This workflow uses raw counts from 41,638 cells across 55 training donors. It aggregates counts by donor, study, cell type, and region and estimates cell-type-specific coexpression from donor expression after covariate adjustment. Graph construction uses neither diagnosis labels, validation or test expression, nor SysVI embeddings. It retains 30,031 gene nodes, BioBERT features, disease–gene links, and the 24 earlier classifier fits.

The configuration is `configs/coexpression_20261202.json`. New edges and relation text are saved in `assets/coexpression_20261202/`, estimates and edge evidence in `results/coexpression_20261202/`, and figures, tables, and reports in `reports/coexpression_20261202/`.

Check status with the following command.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/01_02_prepare_coexpression.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/coexpression_20261202.json' \
  --status
```

Follow the live log with the following command.

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/coexpression_20261202/workflow.log'
```

In the shared CLI select `--workflow coexpression` and either `01_prepare` or `05_run`. This workflow ends after graph preparation. Check `reports/coexpression_20261202/final_verification.json` and `status.json` for completion. The same directory holds `launch.json` and `failure.json`.

## 02_01 Run the disease-description comparison

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_01_run_disease_views.py' \
  --detach
```

The detached worker uses physical GPU 0 and waits for the shared lock when another job is active. Resubmitting checks for an active worker before launching. Interrupted runs resume from verified checkpoints with compatible inputs.

The existing SysVI integration contains 73,340 cells from 96 donors. Removing three donors with mixed diagnosis labels leaves **69,740 cells and 93 donors**, with the original **55/19/19** training, validation, and test assignments and **30,031 genes**. The SysVI representation fitted on the full 96 donors is frozen. Each condition and seed receives 1,000 E1 and 2,580 E2 updates. The report is written after all 24 fits finish.

Check the stage, condition, seed, progress, and estimated completion time.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_01_run_disease_views.py' \
  --status
```

Follow the workflow log with the following command.

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/disease_text_views_20261202/workflow.log'
```

For errors, read `reports/disease_text_views_20261202/failure.json` and the full log. A `complete: true` entry in `status.json` indicates that training, evaluation, and reporting have finished. The first completed fit calibrates the time estimate.

## 02_02 Run the initial R0–R4 screen on GPU 0

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_02_run_edge_screen.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/edge_screen_20261202.json' \
  --detach
```

The screen runs **15 fits for R0–R4 × seeds 20261126, 20261127, and 20261128**. R0 excludes gene–gene (GG) and disease–gene (DG) pairs. R1 uses DG pairs alone. R2 uses 50,000 MAP-KG GG pairs, R3 uses 50,000 coexpression GG pairs, and R4 uses 25,000 GG pairs from each source. R1–R4 share 918 DG pairs. Edge weights are one, GG pairs share a generic relation description, and node text uses `name_only`. A fixed graph seed keeps edges identical across training seeds.

Each fit uses 1,000 E1 and 2,580 E2 updates. The report follows all 15 fits. Edge-count sweeps, type-specific relation text, and rewiring are separate experiments. The prior disease-description fits and coexpression assets are preserved.

After preparing inputs on CPU, the worker waits for GPU 0. It checks for zero other compute processes, at most 256 MiB of memory in use, and at most 5% utilization. It takes the shared lock and rechecks after five seconds. When the GPU is busy or a query fails, it checks again every 30 seconds. The detached worker preserves existing jobs and targets GPU 0 throughout.

Check status with the following command.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_02_run_edge_screen.py' \
  --status
```

Follow the live log with the following command.

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/edge_screen_20261202/workflow.log'
```

GPU wait time depends on other jobs. The training time estimate uses the first completed fit and excludes report generation. Check `reports/edge_screen_20261202/status.json` for stage, completed fits, and wait reason. `launch.json` records the PID and log path, and `failure.json` records failures.

| Path | Contents |
|---|---|
| `configs/edge_screen_20261202.json` | Initial 15 conditions, GPU wait settings, and shared budgets |
| `assets/edge_screen_20261202/` | R0–R4 graphs, shared relation features, evidence, and hashes |
| `results/edge_screen_20261202/<condition>/seed_<number>/` | New E1 and E2 checkpoints, training logs, and predictions |
| `reports/edge_screen_20261202/report.md` | Initial 15-fit comparison report |
| `reports/edge_screen_20261202/final_verification.json` | Final completion checks |
| `logs/edge_screen_20261202/workflow.log` | Preparation, GPU wait, training, and evaluation logs |

Use `--prepare-only` for CPU input checks. In the shared CLI select `edge_screen`. Stage `01_prepare` checks inputs, `02_train` and `05_run` run the workflow after GPU 0 becomes available, and `03_evaluate` or `04_report` evaluates the completed fits.

## 02_03 Retrain and compare two graphs on GPU 1

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_03_run_gpu1_graph_comparison.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/graph_comparison_gpu1_20261202.json' \
  --detach
```

Train **six new fits on physical GPU 1**, comparing R2 (MAP-KG) and R3 (coexpression) across three seeds. The 15 earlier GPU 0 fits are preserved. Both stages are trained from scratch in a separate output directory. This repeat uses the same cohort on a different device.

The conditions use the fixed 50,000 GG and 918 DG pairs, unit weights, the same generic GG relation sentence, and `name_only` disease text. They match 1,000 E1 updates, 2,580 E2 updates, and donor sampling order. Existing RNA preprocessing, SysVI, gene features, and graph assets are read-only inputs.

The runner checks the physical GPU 1 UUID and availability and takes its dedicated lock. It makes only that GPU visible, so **`cuda:0` inside the process is physical GPU 1**. Other GPU jobs remain independent.

Check status, completed fits, and estimated completion time.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_03_run_gpu1_graph_comparison.py' \
  --status
```

Follow the live log with the following command.

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/graph_comparison_gpu1_20261202/workflow.log'
```

| Path | Contents |
|---|---|
| `configs/graph_comparison_gpu1_20261202.json` | GPU 1 and fixed six-fit comparison settings |
| `results/graph_comparison_gpu1_20261202/<condition>/seed_<number>/` | New E1 and E2 checkpoints, predictions, and training logs |
| `reports/graph_comparison_gpu1_20261202/report.md` | Final comparison report |
| `reports/graph_comparison_gpu1_20261202/gpu_identity.json` | Physical and logical device mapping |
| `reports/graph_comparison_gpu1_20261202/final_verification.json` | Final completion checks |
| `logs/graph_comparison_gpu1_20261202/workflow.log` | Preparation, training, and evaluation logs |

Use `--prepare-only` for CPU input validation. In the shared CLI, select `graph_comparison_gpu1`. Stage `01_prepare` checks inputs, `02_train` and `05_run` run on GPU 1, and `03_evaluate` or `04_report` evaluates completed fits. The detached worker survives client disconnection. A server reboot requires an explicit restart.

## 02_04 Compare three projector architectures

**All nine fits, evaluation, and final verification completed on December 2, 2026 at 17:27:55 KST.** The comparison used the same R2 MAP-KG input for `simple`, the parameter-matched `mlp`, and `gated_residual`, each across three seeds. The dataset comprised 69,740 cells, 93 donors, and 30,031 genes, with 55 training, 19 validation, and 19 test donors. The output dimension was fixed at 128. E1 losses, relation modules, frozen BioBERT features, mean pooling, SysVI, and E2 were held fixed.

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/02_04_run_projector_comparison.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/projector_comparison_20261202.json' \
  --detach
```

Each run uses 1,000 E1 updates, freezes H and P, and recomputes the RNA readout and training-set standardization. E2 is trained anew for 2,580 updates. Relation and donor-bag sampling are matched within each seed. Each fit produces its own checkpoints.

The detached worker checks GPU 1 UUID and availability and takes its dedicated lock. Its `cuda:0` maps to physical GPU 1. Interrupted runs with matching configurations and inputs can resume from checkpoints. A server reboot requires an explicit restart.

Check status and estimated completion time through the shared CLI.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py status --version v4 --workflow projector_comparison --watch
```

Follow the workflow log with the following command.

```bash
tail -n 30 -F '/workspace/asd-ndd-model/Model_development/v4/logs/projector_comparison_20261202/workflow.log'
```

| Path | Contents |
|---|---|
| `configs/projector_comparison_20261202.json` | Three conditions, three seeds, fixed inputs, training budgets, and GPU settings |
| `results/projector_comparison_20261202/<condition>/seed_<number>/` | New E1 and E2 checkpoints, readouts, predictions, and training logs |
| `reports/projector_comparison_20261202/report.md` | Metrics, figures, and paired comparison report |
| `reports/projector_comparison_20261202/final_verification.json` | Final checks for nine fits and their outputs |
| `logs/projector_comparison_20261202/workflow.log` | Preparation, GPU wait, training, and evaluation logs |

Use `--prepare-only` for CPU validation. In the shared CLI select `projector_comparison`, then `01_prepare` for CPU checks, `02_train` or `05_run` for the detached workflow, or `03_evaluate` or `04_report` for completed runs.

## 03_01 Regenerate the disease-description report

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/03_01_evaluate_disease_views.py'
```

This stage evaluates the 24 completed fits. The report includes donor-level classification metrics, paired uncertainty, adjusted tests for predefined families, kNN and UMAP on the same cells, and the comparison with v3. The output is `/workspace/asd-ndd-model/Model_development/v4/reports/disease_text_views_20261202/report.md`, alongside `figures/`, `tables/`, `report_manifest.json`, and `final_verification.json`.

## 03_02 Regenerate the initial graph screen report

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/03_02_evaluate_edge_screen.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/edge_screen_20261202.json'
```

This step reads the 15 completed R0–R4 fits and recalculates donor-level classification, ASD–control comparisons, kNN, UMAP, learning curves, and paired comparisons. This exploratory evaluation reuses SysVI fitted on the original 96 donors and the previously evaluated 19 test donors.

## 03_03 Regenerate the GPU 1 graph report

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/03_03_evaluate_gpu1_graph_comparison.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/graph_comparison_gpu1_20261202.json'
```

This stage rebuilds metrics, figures, and the report from the six completed GPU 1 fits for R2 and R3. The original GPU 0 outputs are stored separately.

## 03_04 Regenerate the projector comparison report

```bash
/workspace/asd-ndd-model/.envs/gnn/bin/python -u \
  '/workspace/asd-ndd-model/Model_development/v4/scripts/03_04_evaluate_projector_comparison.py' \
  --config '/workspace/asd-ndd-model/Model_development/v4/configs/projector_comparison_20261202.json'
```

This stage reads the nine completed `simple`, `mlp`, and `gated_residual` fits to recalculate donor-level classification, ASD–control comparisons, kNN, learning curves, and paired intervals. The primary contrast, C − B, tests different architectures with similar parameter counts. The secondary contrast, C − A, compares the gated projector with the current architecture.
