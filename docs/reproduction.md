# Code and reproducibility

This repository contains the implementations and experiment configurations for the published embedding model and GNN benchmarks, knowledge-prior models v0–v5, ablation studies, and extensions to a collaborator's architecture. The [aggregate results](../results_summary) provide the tables behind selected metrics in the README.

## Entry points

| Task | Entry point |
|---|---|
| Shared inputs, donor splits, and evaluation | [Common](../Common) |
| RNA quality control, integration, and SysVI preparation | [Data/scripts](../Data/scripts) |
| Embeddings and disease-signal evaluation | [LLM_pilot/scripts](../LLM_pilot/scripts) |
| GNN experiments with native objectives (P1) and a shared diagnosis objective (P2) | [GNN_pilot/P1](../GNN_pilot/P1) · [GNN_pilot/P2](../GNN_pilot/P2) |
| v0–v5 workflows and arguments | [00_model.py](../Model_development/scripts/00_model.py) |
| E2 comparison using a common scVI input | [scvi3000_20261203](../Model_development/comparisons/scvi3000_20261203) |
| v3 E1 loss ablation | [model_v3_edit](../Model_development/model_v3_edit) |
| iPSC SCZ classification with a frozen v3 prior | [Duan iPSC experiment](../Model_development/v3/experiments/duan100line_20261203) |
| Disease–gene loss extensions and iPSC-only training | [HJL_edit](../Model_development/HJL_edit) |
| Knowledge prior and cellular structure fusion | [Model_murged/v0](../Model_murged/v0) |

## Check the code with synthetic inputs

Use Python 3.10 and run these commands from the repository root. The original training environment used PyTorch 2.0.1, NumPy 1.26.4, SciPy 1.10.1, pandas 2.2.1, scikit-learn 1.3.0, and AnnData 0.9.2. See the [pilot dependency guide](pilot-dependencies.md) for encoder-specific environments and external assets.

```bash
python3 Model_development/scripts/00_model.py list
python3 Model_development/scripts/00_model.py show --version v3 --workflow no_gnn_prior --stage 02
python3 -m unittest discover -s Model_development/scripts/tests -v

# Check the E2 models and loss functions in an environment with PyTorch and pytest.
(
  cd Model_development/comparisons/scvi3000_20261203
  python -m pytest -q tests/test_models.py tests/test_workflow.py
)
```

The common scVI workflow tests run short training jobs for the v0–v4 implementations on synthetic inputs and check checkpoint loading. The synthetic tests in `Model_murged/v0/tests/test_workflow.py` exercise the fusion workflow from data preparation through evaluation. Integration tests for the original donor splits and graphs require the corresponding research inputs and artifacts.

## Run with cohort RNA data

- The example configurations use `/workspace/asd-ndd-model` for the checkout and `/inputs` for external data. Run the workspace tool below to substitute the current checkout path and your input root in code and configurations. For workflows with GPU UUID checks, map the example UUIDs to your local devices. Pass `--gpu-map` once per mapping.
- Use each workflow configuration to locate its required inputs, including raw-count H5AD files, cell annotations and donor splits, scVI or SysVI representations, text features, and knowledge graph files. The `D_EXAMPLE` donor exclusions are placeholders. Use a verified list from the study data to reproduce cohort eligibility.
- Some experiments load an existing E1 artifact as a frozen prior. The common scVI comparison requires the existing E1 for each version and a matched 3,000-gene expression matrix. The fusion model's cohort configuration requires a frozen v3 prior and scVI-corrected expression.
- End-to-end training for the collaborator-model branch requires access to the original LangCell-based model and its inputs. Place authorized copies of the relevant source in `vendor/collaborator_v2/scripts/model` and `vendor/collaborator_v2/scripts/prior` under the corresponding branch. The public implementation provides the disease–gene objective, projection layers, training and evaluation adapters, and unit tests.
- For iPSC preprocessing, set `source_host`, `source_h5ad`, and the preprocessing destination. Set `ASD_NDD_IPSC_INPUT_HOST`, `ASD_NDD_IPSC_PYTHON`, and `ASD_NDD_IPSC_REMOTE_WORKDIR` for the remote preprocessing workflow in the collaborator-model branch.
- Original patient expression data, cell- and donor-level metadata, checkpoints, and institutional operational records are managed separately. Reproducing the cohort experiments requires the research inputs above and the appropriate data access.

```bash
python3 tools/configure_workspace.py --inputs-root /path/to/local/inputs
nvidia-smi --query-gpu=index,uuid --format=csv,noheader
```

`configure_workspace.py` updates path templates in tracked research code and configurations. Keep environment-specific settings local to your checkout.

## Upstream implementations

See [pilot dependencies](pilot-dependencies.md) for the official repositories and versions of GenePT, scELMo, LangCell, biolord, scNET, scGNN 2.0, scGAE, and CGCompass. Obtain original code and weights from their distributors under the applicable terms. The models developed here draw on MAP-KG for relation learning and retain the upstream copyright notices for directly reused implementations.
