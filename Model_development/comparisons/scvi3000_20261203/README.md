# Comparing v0–v4 on 3,000 genes with scVI-corrected expression

**All 15 E2 runs, evaluations, and report checks were completed on December 3, 2026, at 11:50:30 KST.** The comparison uses the collaborator model's original scVI-corrected expression as shared input. Representative v0–v4 variants use identical cells, genes, and donor splits. Each model retains its existing E1 embeddings and trains a new E2 for **2,580 updates in each of three seeds**. The experiment retained the prior runs and original corrected expression file and produced 10 figures, a comparison report, and a verification record.

Directory **`/workspace/asd-ndd-model/Model_development/comparisons/scvi3000_20261203`** · Python **`/workspace/asd-ndd-model/.envs/gnn/bin/python`**

## Results

v0 had the highest validation within-dataset ASD–Control AUROC, **0.6911**. The table reports test means across the three E2 seeds, including kNN cell-type purity.

| Model | Within-dataset ASD–Control AUROC | Three-class macro OVR AUROC | Cell-type kNN purity |
|---|---:|---:|---:|
| v0 | 0.5333 | 0.5868 | 0.8400 |
| v1 | 0.4759 | 0.6236 | 0.8679 |
| v2 | 0.6167 | 0.6127 | 0.8584 |
| v3 | 0.6278 | 0.7320 | 0.9010 |
| v4 | 0.5944 | 0.6300 | 0.8946 |

v3 had the highest test ASD–Control AUROC point estimate. All four paired representative-seed intervals against v0 included zero. v0 remains the highest-ranked model by the validation point estimate. Interpret the primary endpoint alongside control recall, balanced accuracy, and the uncertainty from the small evaluation sample.

## Inputs and scope

| Component | Matched comparison |
|---|---|
| Cells and donors | 69,740 cells from 93 donors |
| Split | 55 training, 19 validation, and 19 test donors |
| Diagnoses | Control, ASD, and Dup15q |
| RNA input | Original scVI-corrected expression from the collaborator model for 3,000 genes |
| Expression units | Precomputed log1p CP10k with no further library normalization or log transform |
| Gene order | Original 3,000 IDs and column order from `genes.txt`, with no new HVG selection |
| Shared corrected input | Read-only reuse of `Model_murged/v0/results/prepared_scvi_20261203/x.npy` |
| E1 | Read-only reuse of the completed knowledge pretraining outputs |
| E2 | 2,580 fresh updates per version and seed, with matched donor bag sampling order |
| Seed | 20261203 · 20261204 · 20261205 |
| SysVI coordinates or dataset input branch | Excluded |

This comparison uses **scVI-corrected expression at the gene level**, while the earlier v4 experiment used 30-dimensional SysVI coordinates. The original scVI model was fitted on all 96 original donors, so preprocessing did not hold out the evaluation donors. The analysis keeps the prior 93-donor cohort and 55/19/19 split after excluding three donors with mixed diagnoses.

## Components by version

| Version | Frozen E1 and diagnosis architecture | Original E1 gene coverage |
|---|---|---:|
| v0 | Original GG graph prior and MLP diagnosis head | 78,414 |
| v1 | GNN prior trained with true disease–gene relations and prototype classification | 78,414 |
| v2 | Transformer with true disease memory, shared/ASD/Dup15q expression evidence, and the original disease NCE | 78,414 |
| v3 | Original prior with no GNN message passing and prototype classification | 78,414 |
| v4 | Frozen `ALL` prior, trained on all four disease descriptions with seed 20261126, and prototype classification | 30,031 |

Expression aggregation always uses the same 3,000 genes, but **E1 graph and gene coverage differ across versions**. This v4 variant excludes SysVI coordinates. The comparison estimates how representative versions perform on a shared input. A matched graph context or a full sweep of each version would address different questions.

## Training workflow

```text
[1] Verify the shared input
    Match original corrected expression, genes.txt, cell IDs, and donor splits
                        ↓
[2] Attach frozen knowledge for each version
    Align E1 gene priors to the same 3,000-gene order
    Select disease priors for ASD and Dup15q
                        ↓
[3] Recompute readouts and scaling
    Aggregate each row of corrected expression into a version-specific RNA representation
    Fit the scaler on training donors only
                        ↓
[4] Train E2 on the shared input
    Run v0–v4 with three seeds and 2,580 updates per run
    Select the checkpoint with the lowest validation donor/class macro CE
                        ↓
[5] Evaluate stored models
    Donor diagnosis, within-dataset ASD/Control, matched-panel kNN, and UMAP
```

The existing `readout.npy` from `Model_murged/v0` was already standardized using the v3 prior. The comparison computes a **new readout and training scaler for each version** from the shared corrected expression. E2 training leaves BioBERT, E1, and the original scVI model frozen.

## Running and checking status

Run the commands below from the project root. `01_prepare.py` checks the input, frozen priors, and version-specific readouts on CPU without starting training.

```bash
cd '/workspace/asd-ndd-model'
.envs/gnn/bin/python \
  Model_development/comparisons/scvi3000_20261203/scripts/01_prepare.py
```

The following detached worker performs training, evaluation, and reporting.

```bash
.envs/gnn/bin/python -u \
  Model_development/comparisons/scvi3000_20261203/scripts/02_run.py \
  --detach
```

[config.json](config.json) specifies the workflow. The worker verifies the physical GPU0 UUID and checks PID, startup time, and command hash for existing long-running jobs. It allows only the configured jobs to coexist within the memory constraints and limits the new worker to 20% GPU memory. GPU1 runs were outside this workflow.

`--detach` launches a session independent of SSH and VS Code. Rerunning with identical inputs and settings checks completed outputs and resumes from checkpoints. Restart the worker after a server reboot or shutdown.

```bash
# Check the current stage and completed run count
.envs/gnn/bin/python \
  Model_development/comparisons/scvi3000_20261203/scripts/02_run.py \
  --status

# Follow the live log. Ctrl+C only stops log viewing.
tail -n 30 -F \
  Model_development/comparisons/scvi3000_20261203/logs/workflow.log

# Rebuild evaluation outputs, figures, and report from completed runs
.envs/gnn/bin/python \
  Model_development/comparisons/scvi3000_20261203/scripts/03_evaluate.py
```

## Evaluation and interpretation

The primary outcome is **within-dataset donor-level ASD–Control AUROC**, averaged equally across Velmeshev and Wamsley, which each include both diagnoses. The report also includes control recall, three-class balanced accuracy, macro F1, and overall three-class macro AUROC. Donors appearing in several datasets count once in the total independent donor count.

Cell embeddings are averaged within donor × cell type × region and passed through the diagnosis head. Group probabilities receive equal weights within each donor. Within-dataset metrics use head predictions from actual donor × dataset groups. The primary comparisons pair **v1, v2, v3, and v4 separately against v0**, with intervals obtained by resampling the same donors. Test scores are reserved for evaluation.

kNN uses `k=30`, up to 3,000 fixed test query cells, and up to 12,000 fixed training reference cells. The same cell IDs are used for all versions and seeds. UMAP uses the same cell panel with a separate fit per model, so coordinates and axes are specific to each fit.

The test set contains 19 donors, including two with Dup15q, and was used in previous analyses. The comparison is an exploratory reevaluation on the supplied corrected input. The earlier 14-diagnosis evaluation on 20.61 million cells and the collaborator model's cell-type classification evaluated different tasks.

## Output layout

```text
scvi3000_20261203/
├── config.json
├── scripts/              # 01_prepare · 02_run · 03_evaluate
├── src/scvi3000_comparison/
├── tests/
├── prepared/             # Shared metadata, genes, aligned priors, readouts, and scalers
├── results/
│   ├── protocol_identity.json
│   ├── training_runs.json
│   └── <v0-v4>/seed_<number>/  # E2 checkpoint, predictions, and whole-cohort cell embeddings
├── reports/              # report.md, figures, tables, and final verification
└── logs/workflow.log
```

The local experiment recorded the report in `reports/report.md` and final verification in `reports/final_verification.json`. It checked all 15 runs, artifact hashes, donor/source alignment, and report links. The comparison reused the existing versions' original source, settings, priors, and outputs.

A final CPU reevaluation checked the report against the stored outputs without retraining. The local experiment recorded the recovery and matching metric checks.
