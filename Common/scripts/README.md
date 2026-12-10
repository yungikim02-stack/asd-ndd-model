# Shared workflow scripts

| Stage | Directory | Purpose |
| --- | --- | --- |
| 01 | `01_environment/` | Install, activate, and diagnose environments and run synthetic-data checks |
| 02 | `02_data/` | Validate inputs, prepare existing datasets, and set up the common evaluation protocol |
| 03 | `03_evaluation/` | Evaluate embeddings, run Milo, and plot metrics shared by the LLM and GNN workflows |

Run these commands from the project root.

```bash
source Common/scripts/01_environment/activate.sh analysis
python Common/scripts/02_data/dataset_validation.py --help
python Common/scripts/02_data/inspect_100line_h5ad.py --help
python Common/scripts/03_evaluation/evaluate_embeddings.py --help
```

`inspect_100line_h5ad.py` uses h5py to inspect the metadata, matrix structure, and QC tables in a large H5AD file. The default run skips expression values. With `--sample-count-values`, it reads a limited sample from `layers/counts`. The script leaves donor folds untouched. This is the inspection procedure used for the 100-line iPSC dataset.

Numbered files still at the top level provide compatibility paths for shared code, historical reports, and the existing P2 service. Each implementation lives in its stage directory. Use those directories for new work. The original scripts and relocation map were archived as `Common/provenance/reorganization_20261201_sources.tar.gz` and `reorganization_20261201_pilot_script_mapping.json`. Historical source hashes and manifests were preserved.
