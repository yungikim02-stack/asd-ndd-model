# v5 scripts

Base directory: `/workspace/asd-ndd-model/Model_development/v5`

| Stage | Script | Role |
|---|---|---|
| 01 | `01_01_prepare_attributes.py` | Separate names and genuine attributes, validate recovered attributes and relation coverage, and prepare frozen BioBERT features |
| 02 | `02_01_run_attribute_repair.py` | Run detached E1, full RNA readout, three-seed E2, checkpointing, and recovery on GPU1 |
| 03 | `03_01_compare_attribute_repair.py` | Compare completed v3/v5 predictions, generate coverage, classification, kNN and UMAP figures, and produce the Korean report and final checks |

Follow the v5 README to train. To reevaluate completed runs, use the commands below.

```bash
cd '/workspace/asd-ndd-model'
.envs/gnn/bin/python Model_development/v5/scripts/03_01_compare_attribute_repair.py \
  --root Model_development/v5 \
  --config Model_development/v5/configs/attribute_repair_20261202.json
```

The report checks completion of all three v5 runs, alignment to the original test donors and labels, input dimensions, and the E1 design change. Existing v3 outputs are read-only. Tables, figures, and intermediate panels are written under v5. `--skip-umap` supports diagnostics without generating the final completion report.

After E1 completes, use `--e1-alignment-only` on CPU to evaluate name–attribute alignment. The diagnostic compares before/after cosine similarity for matched pairs and attributes from other nodes on a fixed panel of 1,000 genes with genuine attributes and 13 diseases. Outputs are `e1_alignment_diagnostic.json` and `.tsv`. The panel checks the intended E1 behavior on its training inputs.

## v3–v5 comparison on the reduced v4 input

`02_02_run_v4_subset_comparison.py` trains v3 and v5 from scratch on the v4 input with three seeds each. `03_02_compare_v4_subset.py` produces metrics, figures, and reports from saved results. Both models share the split, GG/DG links, E2, and training budget.

```bash
cd '/workspace/asd-ndd-model'
.envs/gnn/bin/python Model_development/v5/scripts/02_02_run_v4_subset_comparison.py \
  --config Model_development/v5/configs/v4_subset_comparison_20261202.json --detach
```

The launcher rejects duplicate workers. `--prepare-only` prepares and verifies input alignment. This comparison uses physical GPU0 with memory limits and status logs separate from the existing SysVI process.
