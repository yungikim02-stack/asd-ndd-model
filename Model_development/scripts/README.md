# Model workflow command line

Versioned scripts use numbered filenames such as `01_01_...py` and `02_01_...py`. See the script indexes for [v0](../v0/scripts/README.md), [v1](../v1/scripts/README.md), [v2](../v2/scripts/README.md), [v3](../v3/scripts/README.md), [v4](../v4/scripts/README.md), and [v5](../v5/scripts/README.md), plus the [filename map](numbering_map.json).

Use [00_model.py](00_model.py) to select preparation, training, evaluation, reporting, and status commands across versions. [stages.json](stages.json) lists the available workflows and entry points.

## Stages

| Number | Command or stage name | Purpose |
|---|---|---|
| 00 | `status` / `00_status` | Read workflow status, completion manifests, process IDs, and recent logs |
| 01 | `prepare` / `01_prepare` | Prepare inputs, gene priors, or frozen cell representations |
| 02 | `train` / `02_train` | Train models. Integrated workflows may also prepare inputs and evaluate results. |
| 03 | `evaluate` / `03_evaluate` | Evaluate saved representations and predictions statistically and biologically |
| 04 | `report` / `04_report` | Generate tables, figures, and reports |
| 05 | `run` / `05_run` | Invoke the workflow's integrated runner |

`--stage 01`, `--stage prepare`, and `--stage 01_prepare` select the same stage. Stage 05 is an independent entry point for integrated execution. Use `list` to see which stages are available for each model.

## 00 Status

These read-only commands require Python 3.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py status
python3 Model_development/scripts/00_model.py status --version v2 --workflow disease_transformer --watch
python3 Model_development/scripts/00_model.py status --version v4 --workflow disease_text_views --watch
python3 Model_development/scripts/00_model.py status --version v5 --workflow attribute_repair --watch
python3 Model_development/scripts/00_model.py status --version v5 --workflow v4_subset_comparison --watch
python3 Model_development/scripts/00_model.py 00_status --version v0 --workflow additional
```

The default command prints status once and exits. `--watch` refreshes every five seconds by default. Use `--interval 10` to change the interval, Ctrl+C to close the display, or `--json` to print machine-readable output.

Missing status files appear as `missing`, and incomplete JSON from a concurrent update can appear as `unreadable`. The command checks the recorded `complete` flag and verifies a PID against the current command line and version path. An absent PID alone is insufficient to classify a run as failed. The status view reads small JSON files and up to the last 64 KiB of logs.

## 01–05 List and inspect entry points

```bash
python3 Model_development/scripts/00_model.py list
python3 Model_development/scripts/00_model.py list --version v0 --workflow text_controls
python3 Model_development/scripts/00_model.py show --version v2 --workflow disease_transformer --stage 02
python3 Model_development/scripts/00_model.py run --version v0 --workflow master --stage 01 --task prior --dry-run
```

`list` displays tasks by stage. `show` and `run --dry-run` print the resolved Python interpreter, script, arguments, and working directory. Calling the command without arguments displays help.

| Version | `--workflow` | Scope |
|---|---|---|
| v0 | `master` | Original v0 analysis of the full integrated singlet dataset |
| v0 | `additional` | Representation, biological, and external atlas evaluation plus module ablations |
| v0 | `text_encoders` | Historical comparison of three text encoders |
| v0 | `text_controls` | Three text encoders and two controls without text |
| v0 | `atlases` | Quality control, training, and reporting for five RNA atlases |
| v0 | `jubao` | Jubao SCZ–control workflow requiring clinical metadata |
| v1 | `disease_prior` | Disease descriptions, real disease–gene links, and shuffled links |
| v2 | `disease_transformer` | MLP, Transformer, and random-memory Transformer |
| v3 | `no_gnn_prior` | Remove v1's two-layer GNN and compare with v1 |
| v4 | `disease_text_views` | Four types of disease descriptions on the GNN-free v3 design, eight conditions × three seeds, with v3 as a reference |
| v4 | `coexpression` | Build a gene coexpression graph from training donor RNA while preserving previous classification results |
| v4 | `edge_screen` | Initial R0–R4 screen with three seeds per condition on GPU 0, matched edge counts where applicable, generic relation text, and unit weights |
| v4 | `graph_comparison_gpu1` | Train the same R2 and R3 conditions from scratch on GPU 1 with three seeds each |
| v4 | `projector_comparison` | Three main projector architectures × three seeds on GPU 1, holding the R2 input, BioBERT, SysVI, and 128-dimensional output fixed |
| v5 | `attribute_repair` | Replace v3 E1's attribute objective with a name–attribute contrastive loss on the original dataset, using the same E2 for comparison |
| v5 | `v4_subset_comparison` | Train new E1 and E2 models for v3 and v5 across three seeds on the reduced v4 dataset, on GPU 0 |

Use `--task` when a stage offers multiple tasks. For example, `v0/master/01_prepare` offers `prior` and `readouts`. Stage execution invokes the selected task only. Complete any prerequisites first. Input checks, locking, and resumption are handled by the underlying workflow.

`text_encoders` records the original three-condition comparison. Use `text_controls` for the five-condition comparison. The historical status `superseded_by_expanded_scope` indicates that the five-condition workflow replaced it.

## Execute a workflow

The examples preview the resolved commands. Omit `--dry-run` to execute the chosen command.

```bash
# 02. Train the text controls.
python3 Model_development/scripts/00_model.py run --version v0 --workflow text_controls --stage 02 --dry-run

# 03. Pass additional arguments to the representation evaluation script.
python3 Model_development/scripts/00_model.py run --version v0 --workflow additional --stage 03 --task representation --dry-run -- --permutations 1999

# 04. Re-evaluate saved v1 results and regenerate the report.
python3 Model_development/scripts/00_model.py run --version v1 --workflow disease_prior --stage 04 --dry-run -- --skip-umap

# 05. Launch the v2 supervisor in a detached session.
python3 Model_development/scripts/00_model.py run --version v2 --workflow disease_transformer --stage 05 --dry-run -- --detach

# 05. Launch the v4 workflow. Its preset arguments include --detach.
python3 Model_development/scripts/00_model.py run --version v4 --workflow disease_text_views --stage 05 --dry-run

# 03. Rebuild the metrics, figures, and report for completed v4 runs.
python3 Model_development/scripts/00_model.py run --version v4 --workflow disease_text_views --stage 03 --dry-run
```

Arguments after `--` are passed directly to the underlying script without shell expansion. Use arguments supported by that script. Individual atlas training runs require `--dataset`, `--fold`, and `--seed`. Use `status` to check registered runs before launching.

Workflows use **`.envs/gnn/bin/python`**, including CPU evaluation and reporting. Individual atlas and Jubao count preparation and quality control use **`.envs/data_qc/bin/python`**. Set up these environments before execution. The underlying workflows handle detachment, GPU 0 locking, and recovery when available.

**Stage `02_train` is integrated for v1–v4**, covering E1, representation preparation, E2, evaluation, and reporting. v2 and v3 preparation runs as part of `02_train` or `05_run`. For example, `v2/scripts/01_01_prepare_expression_evidence.py` provides functions called by other modules. The Jubao workflow requires clinical metadata to pass its preparation checks.

### v4 workflows

The `disease_text_views` task `01_prepare/audit_texts` checks the hashes and format of prepared disease descriptions. BioBERT encoding, E1 training, and RNA readout preparation run inside `02_train` or `05_run`. Both stages dispatch the underlying runner with `--detach` and acquire the GPU 0 lock. Stages `03_evaluate` and `04_report` call the same evaluation and reporting script after all eight conditions × three seeds have completed.

The separate **`coexpression` workflow prepares the graph only**. Stages `01_prepare` and `05_run` call `01_02_prepare_coexpression.py --detach`. The configuration is `v4/configs/coexpression_20261202.json`. The workflow builds coexpression links from raw counts for training donors and preserves the 24 earlier classification runs, node features, and disease–gene prior. Status comes from `status.json`, `launch.json`, `failure.json`, and `final_verification.json` in `v4/reports/coexpression_20261202/`.

```bash
python3 Model_development/scripts/00_model.py run --version v4 --workflow coexpression --stage 01 --dry-run
python3 Model_development/scripts/00_model.py status --version v4 --workflow coexpression
```

**`edge_screen` runs the initial 15 fits (R0–R4 × three seeds).** Stage `01_prepare` uses `02_02_run_edge_screen.py --prepare-only` to prepare and validate inputs on CPU. Stages `02_train` and `05_run` launch a detached worker. It checks GPU 0 processes, memory, and utilization, acquires the shared lock, and rechecks after five seconds. It waits while the GPU is busy or status queries fail. Stages `03_evaluate` and `04_report` call `03_02_evaluate_edge_screen.py` for the 15 completed fits. See `v4/configs/edge_screen_20261202.json` and the corresponding `edge_screen_20261202/` subdirectories under `v4/results/`, `v4/reports/`, and `v4/logs/`. Follow-up ablations require separate runs.

```bash
python3 Model_development/scripts/00_model.py run --version v4 --workflow edge_screen --stage 02 --dry-run
python3 Model_development/scripts/00_model.py status --version v4 --workflow edge_screen --watch
```

**`projector_comparison` changes only the main E1 projector** across three architectures and three seeds, for nine fits. The conditions are the current single linear block (`simple`), a two-layer MLP matched to the gated model's parameter count (`mlp`), and a MAP-KG-style projector with 128-dimensional output (`gated_residual`). All runs use R2's 50,000 MAP-KG gene–gene and 918 disease–gene pairs, the same BioBERT features, mean pooling, SysVI, 93-donor split, E1 objectives, and E2. Each run uses 1,000 E1 updates, recomputes the readout and training-set standardization, and uses 2,580 E2 updates.

Stage `01_prepare` calls `02_04_run_projector_comparison.py --prepare-only`. Stages `02_train` and `05_run` launch a detached worker after checking GPU 1 availability and UUID and acquiring its lock. Stages `03_evaluate` and `04_report` call `03_04_evaluate_projector_comparison.py` on the nine completed fits. See `v4/configs/projector_comparison_20261202.json` and the corresponding `projector_comparison_20261202/` subdirectories under `v4/results/` and `v4/reports/`. All nine fits and final verification were completed on **December 2, 2026**.

```bash
python3 Model_development/scripts/00_model.py run --version v4 --workflow projector_comparison --stage 02 --dry-run
python3 Model_development/scripts/00_model.py status --version v4 --workflow projector_comparison --watch
```

v4 reuses the original SysVI representation for the pooled three-study dataset. Dropping three donors with mixed diagnosis labels leaves **69,740 cells from 93 donors** and preserves the original assignments for the 55 training, 19 validation, and 19 test donors. SysVI was originally fitted to all 96 donors, so these evaluations reuse transductive representations. The historical 96-donor v3-prior/SysVI comparison on the common 19 test donors is a reference. The current `legacy_v3` condition is fitted anew on the 93-donor dataset.

The v4 disease text workflow status reads `status.json`, `launch.json`, `failure.json`, and report and verification manifests under `v4/reports/disease_text_views_20261202/`, plus `v4/results/disease_text_views_20261202/training_runs.json`. It also displays recent JSON entries from `v4/logs/disease_text_views_20261202/workflow.log`, as recorded in `launch.json`. Check the worker status and timestamp to determine whether a failure record is current.

## Numbered filenames and compatibility aliases

Versioned scripts use a two-part prefix such as `02_01_train_model.py`. The first two digits identify the stage, and the next two identify the script within that stage. The integrated runner uses the numbered paths in [stages.json](stages.json).

Legacy names remain available for imports, active jobs, and earlier commands. Most numbered files are the targets of symlinks from legacy names. Five comparison scripts whose paths are part of result identifiers keep the original file as the target and use a symlink for the numbered name. Both paths resolve to the same implementation.

The `06` prefix identifies support modules outside the CLI stage list. Shared support modules include `02_02_atlas_training.py`, `04_07_text_encoder_ablation_report.py`, `04_11_publish_validation_in_existing_report.py`, `06_01_gpu0_lease.py`, and v2's `01_01_prepare_expression_evidence.py`. Their functions are called by other scripts.

## Verify the command line

```bash
python3 -B -m unittest discover -s Model_development/scripts/tests -v
python3 Model_development/scripts/00_model.py --help
python3 Model_development/scripts/00_model.py run --help
```

The tests use temporary fixtures to verify paths, interpreter selection, version restrictions, argument forwarding, numbered aliases, and read-only status inspection.
