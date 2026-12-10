# LLM workflow entry points

| Stage | Directory | Main commands |
| --- | --- | --- |
| 01 | `01_assets/` | `assets.py download`, `assets.py verify`, `assets.py sources` |
| 02 | `02_embedding/` | `run_model.py`, `run_analysis.py`, `run_protocol_batch.py` |
| 03 | `03_comparison/` | `compare_models.py`, `summarize_comparison.py`, `validate_comparison.py` |
| 04 | `04_disease_signal/` | `disease_signal.py <stage>` |

Run commands from the project root. For `assets.py` and `disease_signal.py`, `--list` lists stages and `--help` shows usage. The dry run displays the command path and arguments without validating inputs or creating files.

```bash
python LLM_pilot/scripts/01_assets/assets.py --list
python LLM_pilot/scripts/02_embedding/run_analysis.py --help
python LLM_pilot/scripts/03_comparison/compare_models.py --help
python LLM_pilot/scripts/04_disease_signal/disease_signal.py --list
python LLM_pilot/scripts/04_disease_signal/disease_signal.py perturb --help
```

The disease-signal workflow runs `prepare → neighbors → axis → perturb → text-controls → report → verify`. The `run` subcommand starts the resumable supervisor, `umap` generates the optional visualization, and `status` saves progress. The top-level `20_run_model.py` is a retained compatibility entry point, and `05_download_model_assets.py` handles legacy asset errors. Their implementations live in `02_embedding/run_model.py` and `01_assets/download_model_assets.py`, respectively.
