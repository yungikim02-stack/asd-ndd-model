# v3 entry points

| Stage | File | Role |
|---|---|---|
| 02 | `02_01_run_no_gnn_prior.py` | Run GNN-free E1, complete cell readouts, E2 for three seeds, and evaluation/reporting in a detached session |
| 03 | `03_01_compare_no_gnn_prior.py` | Generate metrics, kNN, UMAP, figures, and reports from stored v1–v3 results |

The main entry point prepares E1 and cell representations. This version reuses the original v1 E1 loss and E2 implementation.

Run these commands from the project root.

```bash
cd '/workspace/asd-ndd-model'
python3 Model_development/scripts/00_model.py list --version v3
python3 Model_development/scripts/00_model.py status --version v3 --workflow no_gnn_prior
python3 Model_development/scripts/00_model.py run --version v3 --workflow no_gnn_prior --stage 05 --dry-run -- --detach
```

`--dry-run` previews execution without training. Consult status and completion manifests before starting a worker to avoid duplicate supervisors.
