# v2 script index

Directory: `/workspace/asd-ndd-model/Model_development/v2/scripts`

Filenames follow **stage_order_name.py**. For example, `02_01_...py` is the first training script. Numbering groups files by role. Each experiment uses a subset of the scripts.

| Stage | Role |
|---|---|
| **01** | Prepare inputs, priors, and representations |
| **02** | Train models |
| **03** | Evaluate performance, representations, and biological associations |

## Script catalog

Entry points can be run directly. Other scripts call the shared modules.

| Numbered file | Function | Invocation |
|---|---|---|
| [01_01_prepare_expression_evidence.py](01_01_prepare_expression_evidence.py) | Build or recover the full-gene expression evidence cache | Shared module |
| [02_01_run_disease_transformer.py](02_01_run_disease_transformer.py) | Run v2 E1, expression evidence, E2, evaluation, and reporting | Entry point |
| [03_01_compare_disease_transformer.py](03_01_compare_disease_transformer.py) | Evaluate stored v2 predictions with paired tests, kNN, UMAP, and a report | Entry point |

## Previewing commands

Run these commands from the project root to inspect available stages, status, and exact commands without training.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py list --version v2
python3 Model_development/scripts/00_model.py 00_status --version v2
python3 Model_development/scripts/00_model.py run --version v2 --workflow disease_transformer --stage 02 --dry-run
```

Remove `--dry-run` to execute the selected `run` command. Pass workflow arguments after `--`. See the [shared launcher guide](../../scripts/README.md) for options.

**`02_01_...py` runs the full v2 workflow**, including E1, representation preparation, E2 training, evaluation, and reporting. `03_01_...py` evaluates saved results and updates the report.

**`01_01_prepare_expression_evidence.py` is a shared module.** The stage-02 runner calls its expression-preparation functions.

Unnumbered aliases support existing processes, Python imports, and earlier commands. Use the numbered filenames for new work. [Numbering map](../../scripts/numbering_map.json)
