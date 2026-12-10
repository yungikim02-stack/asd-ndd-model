# v1 script index

Directory: `/workspace/asd-ndd-model/Model_development/v1/scripts`

Filenames follow **stage_order_name.py**. For example, `02_01_...py` is the first training script. Numbering groups files by role. Each experiment uses a subset of the scripts.

| Stage | Role |
|---|---|
| **01** | Prepare inputs, priors, and representations |
| **02** | Train models |
| **03** | Evaluate performance, representations, and biological associations |
| **04** | Update the existing report with additional validation |

## Script catalog

Entry points can be run directly. Other scripts call the shared modules.

| Numbered file | Function | Invocation |
|---|---|---|
| [01_01_prepare_disease_assets.py](01_01_prepare_disease_assets.py) | Collect external disease definitions and disease–gene relations | Entry point |
| [01_02_encode_disease_text.py](01_02_encode_disease_text.py) | Use BioBERT to embed disease and relation descriptions | Entry point |
| [02_01_run_disease_prior.py](02_01_run_disease_prior.py) | Run v1 E1, readout, E2, evaluation, and reporting | Entry point |
| [02_02_repeat_disease_prior.py](02_02_repeat_disease_prior.py) | Cross E1 seeds and shuffled graphs. Verify 9 existing runs and train 36 more. | Entry point |
| [03_01_compare_disease_prior.py](03_01_compare_disease_prior.py) | Evaluate stored v1 predictions with paired tests, kNN, UMAP, and a report | Entry point |
| [03_02_validate_auroc_significance.py](03_02_validate_auroc_significance.py) | Compare three-seed mean AUROC with donor bootstrap and multiplicity adjustment | Entry point |
| [03_03_summarize_graph_reproducibility.py](03_03_summarize_graph_reproducibility.py) | Summarize 45 runs by E1 and graph, with plots and donor-level intervals | Entry point |
| [04_01_publish_additional_validation.py](04_01_publish_additional_validation.py) | Update the additional validation section of the v1 report | Entry point |
## Previewing commands

Run these commands from the project root to inspect available stages, status, and exact commands without training.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py list --version v1
python3 Model_development/scripts/00_model.py 00_status --version v1
python3 Model_development/scripts/00_model.py run --version v1 --workflow disease_prior --stage 02 --dry-run
```

Remove `--dry-run` to execute the selected `run` command. Pass workflow arguments after `--`. See the [shared launcher guide](../../scripts/README.md) for options.

**`02_01_...py` runs the full v1 workflow**, including E1, representation preparation, E2 training, evaluation, and reporting. `03_01_...py` evaluates saved results and updates the report.

Unnumbered aliases support existing processes, Python imports, and earlier commands. Use the numbered filenames for new work. [Numbering map](../../scripts/numbering_map.json)

## Additional validation and run status

The `prior_validation` workflow builds on the nine original v1 runs and updates the same report. It uses the original cohort.

```bash
python3 Model_development/scripts/00_model.py list --version v1 --workflow prior_validation
python3 Model_development/scripts/00_model.py 00_status --version v1 --workflow prior_validation
python3 Model_development/v1/scripts/02_02_repeat_disease_prior.py --plan
```

The stage-02 repeat runner waits for the shared GPU0 reservation and can resume from a checkpoint. `--detach` runs independently of SSH. It reuses full-cell E1 readouts, the original sampler, and the 185-test-donor evaluation without writing a new full-cell E2 embedding file for every repeat. Tables and figures update sections 9 and 10 of the original report.


## SysVI three-cohort follow-up with and without a GNN

[02_03_run_sysvi_prior.py](02_03_run_sysvi_prior.py) waits for completion of the v3 GNN-removal run and the queued v1 training, evaluation, and reporting repeats. It leaves the GPU unreserved while waiting. [06_02_sysvi_prior_workflow.py](06_02_sysvi_prior_workflow.py) prepares inputs and trains and evaluates two conditions across three seeds.

```bash
python3 Model_development/scripts/00_model.py status --version v1 --workflow sysvi_prior
python3 Model_development/scripts/00_model.py run --version v1 --workflow sysvi_prior --stage 05 --dry-run
```

The supplied SysVI input retains all 73,340 cells and 96 donors. A learned projector maps the 30-dimensional SysVI embedding to 128 dimensions. It is summed with the 128-dimensional v1 expression readout and divided by √2 to retain the E2 input width. Both existing external E1 priors are reused read-only. Each fresh E2 run uses 2,580 updates across three seeds per condition, with outputs under `sysvi_prior_gnn_ablation_20261201`.
