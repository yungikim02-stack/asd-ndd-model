# GNN workflow entry points

| Stage | Directory | Purpose |
| --- | --- | --- |
| 01 | `01_prepare/` | Data preparation and input audit |
| 02 | `02_evaluation/` | Embedding metrics, follow-up experiments, pseudobulk, statistical tests, and representation decomposition |
| 03 | `03_reporting/` | UMAP, summaries, reports, and independent verification |
| 04 | `04_orchestration/` | CPU/GPU queues, full-cohort run supervision, and progress tracking |
| 05 | `05_maintenance/` | Historical recovery, completed-cache cleanup, and documentation updates |

Each pipeline's training implementation lives in `GNN_pilot/P1/scripts/` or `GNN_pilot/P2/scripts/`. The shared scripts here call those trainers or evaluate their outputs.

```bash
python GNN_pilot/scripts/01_prepare/prepare_full.py --dataset velmeshev --help
python GNN_pilot/scripts/02_evaluation/evaluate_full.py --dataset perez --help
python GNN_pilot/scripts/02_evaluation/followup.py --list
python GNN_pilot/scripts/02_evaluation/followup.py pseudobulk fit --help
python GNN_pilot/scripts/03_reporting/verify_p2_full_followup.py --help
python GNN_pilot/scripts/04_orchestration/run_p2_full_followup.py --help
```

`prepare_full.py`, `evaluate_full.py`, and `followup.py` support `--list`, `--help`, and `--dry-run`. The dry run shows the command path and arguments without validating inputs, training, or writing results. The preparation and evaluation CLIs accept either Perez or Velmeshev. Statistical analysis, input sensitivity, and representation decomposition are subcommands of `followup.py`. Dataset-specific defaults and analysis implementations are retained.

The full-cohort supervisor resumes existing work. Review its help before starting it. Use `05_maintenance/` for the specific maintenance tasks it documents. Report generation and final verification run independently. Existing outputs and source hashes were retained.
