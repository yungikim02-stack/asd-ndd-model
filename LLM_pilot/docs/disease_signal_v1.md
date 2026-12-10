# Disease-signal evaluation and input sensitivity v1

Implemented on 2026-11-09. The pipeline uses the existing Velmeshev and Perez singlet inputs and preserves the original counts and prior analysis outputs.

## Execution order and scope

| Order | Entry point | Purpose |
|---|---|---|
| 0 | `60_prepare_disease_signal.py` | Align original and embedding cell IDs and metadata, define the eligible cohort, and prepare a common reference set and donor-label assignments |
| 1–2 | `61_evaluate_neighborhoods.py` | Measure cell-type purity by diagnosis and diagnostic proximity within each cell type |
| 3 | `62_validate_disease_axis.py` | Evaluate the disease axis learned from training donors on held-out donors |
| 4–5 | `63_run_input_perturbation.py` | Verify that the frozen models reproduce the baseline embeddings and evaluate small expression changes with matched gene controls |
| 6 | `64_run_text_controls.py` | Prepare original and redacted descriptions and check whether comparable embeddings can be regenerated |
| Summary | `65_summarize_disease_signal.py` | Generate figures, tables, and reports by model, calculate FDR by dataset, and summarize the comparisons |
| Verification | `66_validate_disease_signal.py` | Check donor exclusion, reference balance, PCA splits, original input hashes, and outputs |
| Optional | `LLM_pilot/scripts/04_disease_signal/draw_full_umap.py` | Calculate coordinates once for all cells and reuse them across color schemes |

`LLM_pilot/scripts/04_disease_signal/run_disease_signal.py` runs these steps in order and reuses completed stages and group-level perturbation chunks.
LangCell retains the official 2,048-token limit and normalized projected CLS embedding. This run used the CPU after GPU initialization failed.
Separate LangCell workers process different query groups with the model weights frozen.

CPU inference used a separate `.envs/langcell_cpu` environment (PyTorch 2.5.1+cpu) with the same float32 weights and optimized PyTorch scaled dot-product attention. The existing analysis and model environments were preserved.
Numerical agreement between eager and optimized attention and the existing frozen embeddings, together with the dtype-only no-op check, is recorded in `LLM_pilot/logs/langcell_backend_validation.json`. Small floating-point differences remain across libraries and kernels.
The optimization changes the attention backend while keeping the text, weights, and token limit fixed.

## Data and splits

- Velmeshev has 99,634 cells from 31 donors. Perez has 97,412 cells from 6 iPSC lines.
- The independent unit is the donor or line. All regions or DIV values for the same group are held out together.
- A group × cell type × context needs at least 20 cells to qualify. The disease axis requires at least 5 brain donors or 3 Perez lines per condition.
- Same-diagnosis kNN also excludes all cells from the query donor.
- All models share the same diagnosis-independent reference and query cell IDs and the same group-level label assignments.
- Velmeshev uses 999 random label assignments. Perez enumerates all 20 balanced 3-versus-3 assignments.
- When confounders violate diagnosis-label exchangeability, the p- and q-values cannot establish a disease-specific effect.
- Uncertainty is assessed using group-level scores and label permutations. Bootstrap confidence intervals are outside the scope of this stage.

## Neighborhood evaluation

The reference uses 4 cells and the query uses 1 cell per group × cell type × context. The resulting estimates describe these sampled neighborhoods.
After excluding the query group, the procedure balances the number of donors from the two diagnoses within each reference cell type. Each donor contributes the same number of cells.

Diagnosis-specific purity searches across multiple cell types within one diagnosis and uses k=30 as its primary setting.
Diagnostic proximity searches across the two diagnoses within the same cell type and uses k=10 as its primary setting.
The balanced Perez reference typically has 16 cells, which supports k=10 for diagnostic proximity.
Available estimates at k=10/30/50 are retained, with NA when there are too few candidates.

The metric uses cosine distance. Scores are computed per donor before averaging with equal weights across cell types and contexts.
Two-sided label permutations assess the difference in purity between diagnoses. One-sided permutations assess same-diagnosis proximity above 0.5.
When any assignment lacks the required statistic, the stratum's p-value is withheld and the number of evaluable assignments is recorded.

## Disease axis

Compute the difference between the disease and control means and their midpoint from the training data.
The held-out score is the dot product of the test vector minus the midpoint with the disease-minus-control vector, divided by the squared axis length. The two training-group means therefore score −0.5 and +0.5.

- **Velmeshev.** Leave out one eligible group at a time. Pool normalized out-of-fold scores for AUC and use their signs to calculate balanced accuracy.
- **Perez.** Compute and average AUCs across 1+1 held-out pairs. Rebuild the pairs for every label permutation.
- The primary brain anchors are L2/3, L4, and L5/6 in PFC. The Perez anchors are L2-3, L4, and L5-6 at 150 DIV. The protocol does not assume equivalent maturation.
- For PCA, fit HVG selection and PCA separately for each holdout using a training panel of at most 12 cells per group × type × context, then save the frozen transform.
- For Perez, prepare label-free PCA for all 15 possible held-out pairs to cover the pairs encountered during permutation.
- The existing native PCA neighborhood results and the new fold-local PCA axis use different fitting scopes.
- Biolord's unknown latent is fitted for each cell ID. Its axis results are reported as a reference conditional on the existing full-cohort representation.

Distances and neighborhoods are calculated within individual folds. The summary combines scores and other scalar statistics computed using each fold's own axis.

## Small-scale input sensitivity

Use 1 cell per control group at each of the three anchors in the primary context. This sample cannot adequately represent within-donor cell-state variation.

- **Velmeshev.** CHD8, SHANK3, SYNGAP1, and ARID1B at expression multipliers of 0.5/0.25.
- **Perez.** UBE3A, GABRB3, GABRA5, and GABRG3 at multipliers of 1.5/2.0. The experiment does not verify line-specific CNV boundaries or RNA fold changes. CYFIP1 is excluded.
- Evaluate the target set and individual targets, 100 control sets matched by mean expression and detection rate in training controls, and a small number of individual matched controls.
- Matching excludes the evaluated control and all disease groups. The three Perez leave-pair-out comparisons that evaluate the same control share matched genes.
- The primary analysis fixes the original cell library size. The sensitivity analysis recalculates library size after the change. Each model retains its downstream input procedure.
- GenePT and scELMo retain a fixed projection. LangCell regenerates the ranking and applies a frozen encoder. PCA retains fixed HVGs, means, and loadings.
- Biolord lacks an expression-to-unknown-latent path and is excluded from this experiment.
- The original counts are preserved. Fractional simulated expression is kept separate from observed UMI counts.
- The reference remains fixed and excludes the query donor and the entire held-out pair from the same leave-pair-out split. Change in neighborhood composition uses k=5.

Metrics include displacement from the original representation, projection onto the disease axis, cosine similarity, and the change in the fraction of disease neighbors in the fixed reference.
Empirical p-values from matched sets and single-gene ranking AUCs are supplemental measures, distinct from donor-label permutation p-values.
A confirmatory test that reruns the perturbation under every donor-label permutation is outside the scope of this analysis.
The experiment measures input sensitivity. A subsequent gene response, a biological perturbation transition, and therapeutic effects would each require separate validation.

## Current limits of the text control

Create a copy of the provided GenePT NCBI descriptions with explicit autism, autistic, ASD, and dup15q terms removed and record the edits.
Record the performance comparison as `unavailable` unless embeddings can be regenerated from both text sets with the same model.
For scELMo, first verify the descriptions and generation procedure used for the supplied vectors.
A valid text comparison requires running the same embedding model on the original and redacted descriptions.

## Outputs and reruns

```text
LLM_pilot/results/benchmarks/disease_signal_v1/run_001/
  config.yaml, manifest.json, execution_metadata.json, validation.json
  shared/{velmeshev,perez}/   # cohort, query/reference, labels, training panels, matched genes
  {velmeshev,perez}/{genept,scelmo,langcell,pca,biolord}/
    report.md
    figures/, tables/, metrics/, artifacts/, LLM_pilot/logs/
    text_ablation/disease_terms_removed/status.json  # applicable models only
  summary/report.md
  summary/figures/, summary/tables/
```

The historical run stored large outputs under `/inputs/research-storage/disease_signal_v1_20261109` and used a symlink from the project path.
Resume an interrupted run with the same settings in the same output directory. Use a fresh run directory for a changed condition.

```bash
cd '/workspace/asd-ndd-model'
.envs/analysis/bin/python LLM_pilot/scripts/04_disease_signal/run_disease_signal.py \
  --config LLM_pilot/configs/disease_signal_v1.yaml \
  --output LLM_pilot/results/benchmarks/disease_signal_v1/run_001
```

The config controls inputs, models, and sampling budgets. Every entry point accepts `--output`.
Stages that reuse existing embeddings check cell-ID and annotation alignment. A new input dataset therefore requires matching embeddings.
