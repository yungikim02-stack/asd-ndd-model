# GNN comparison A with frozen public checkpoints

Drafted and reviewed November 11, 2026. The review retained the model list and refined the evaluation protocol and acceptance criteria for frozen inference. The proposed workspace was `/workspace/asd-ndd-model`. This document records the design stage, before installation, checkpoint download, or model execution.

The proposed comparison uses published GNN checkpoints and their input assets to identify architectural components worth testing in later development. Encoders stay frozen on Velmeshev. [Comparison B](training_allowed.md) describes a separate design with training.

## 1. Models

| Model | Graph and architecture | Components of interest | Pretraining |
|---|---|---|---|
| **CGCompass** | Per-cell gene graph with transcription factor targets, coexpression, and chromosomal relations. GNN and Transformer with gene text features. | Relation-specific message passing and global attention | Self-supervision on a large cell corpus |
| **scDeepSort, human brain** | Bipartite cell–gene graph with expression-weighted edges. Modified GraphSAGE with shared gene-specific confidence scores. | Expression-weighted aggregation and gene-specific confidence | Supervision with cell-type labels from a reference atlas |

CGCompass provides general cell representations, zero-shot experiments, and official checkpoints. The official archive lists `CGCompass_pretrain_weights.pt` and the noGNN weights. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12485608/) · [Official release](https://zenodo.org/records/14650474)

scDeepSort uses a weighted GNN trained on a reference atlas to process query cells. Its documentation supports pretrained inference on human brain tissue, and the release API lists `pretrained.tar.gz`. Include the reference gene features and required expression assets when checking the checkpoint. [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8643674/) · [Pretrained inference](https://scdeepsort.readthedocs.io/en/master/get_started.html) · [Supported tissues](https://github.com/ZJUFanLab/scDeepSort/wiki/Human-tissues-and-cell-types) · [Release](https://github.com/ZJUFanLab/scDeepSort/releases/tag/scDeepSort)

The scDeepSort experiment asks whether a representation trained for cell-type annotation retains disease information within each cell type. Record how pretraining annotations differ in type and maturity from the evaluation cohort. Both models still require asset, input, and weight-loading checks before evaluation.

## 2. Baselines

| Baseline | Purpose |
|---|---|
| Official pretrained CGCompass noGNN | Assess the contribution of graph processing with the same pretraining data |
| scDeepSort's input cell features | Test for diagnosis signal in the expression-weighted gene feature projection before the GNN |
| PCA fitted on training folds | Measure diagnosis performance with expression dimensionality reduction |
| Existing LangCell embeddings | Provide a reference from the representation model pilot |

The main comparison is between CGCompass and scDeepSort. The difference between scDeepSort's input features and its final representation reflects both neighborhood aggregation and learned transformations. Encoder weights stay frozen. The training folds are used to fit PCA and the diagnosis probes.

## 3. Procedure

1. Record the official checkpoints, gene order, reference features, code revisions, and input transformations.
2. Extract the official CGCompass cell CLS or readout and the scDeepSort cell representation immediately before the final linear classifier.
3. Average embeddings within the same donor, cell type, and context and compare them with a common diagnosis probe.
4. Examine coverage, node and edge construction, batch and quality control, and the differences from baselines.
5. Record aggregation, relation integration, and readout candidates for follow-up experiments.

Use the original cell annotations for stratification and the pre-classifier scDeepSort representation as the input to the diagnosis probe. Exposing the pre-classifier layer is an inference output change. [GNN and classifier implementation](https://github.com/ZJUFanLab/scDeepSort/blob/a12d3dc1eeaef903147aedbdfe6b021ff2dcf153/models/gnn.py)

For scDeepSort, preserve the reference gene features and attach the query cells as in the official implementation. Record the version, order, and seed of the support data used for the official gene PCA. Keep reference features fixed when applying the model to Velmeshev. [Feature construction and query attachment](https://github.com/ZJUFanLab/scDeepSort/blob/a12d3dc1eeaef903147aedbdfe6b021ff2dcf153/utils/preprocess.py)

Fit target-cohort input statistics such as CGCompass HVG selection and coexpression using only the training portion of each donor split. Verify that running statistics and weights are fixed and that dropout and random masking are disabled during inference.

## 4. Data and metrics

Start with the shared Velmeshev 2019 singlet cohort for PFC L2/3, L4, and L5/6 excitatory neurons. It contains **12,608 cells and 21 donors (12 ASD and 9 controls)**. Reuse the three folds of the main seed (20261105) and the splits from the nine additional seeds.

- **Primary outcome.** Donor-holdout AUROC for each cell type and an equal-weight macro AUROC across the three types.
- **Secondary outcomes.** Balanced accuracy, kNN purity at k = 30 with k = 10 and 50 as sensitivity checks, and batch average silhouette width (ASW) within comparable diagnosis, cell-type, and context strata.
- **Distribution shift.** Donor-balanced energy distance, maximum mean discrepancy (MMD), and sliced Wasserstein distance, with donor-label permutations and reproducibility of shift directions.
- **Confounding and feasibility.** QC-only and covariate-only performance, gene and count coverage, runtime, and memory.

Store representations separately when HVGs or coexpression differ by fold. Distribution analysis and plots based on a fixed whole-cohort representation are descriptive. Compare shifts within a single coordinate system. Use diagnosis only as the training label for the downstream probe.

### Evaluation protocol

Follow the shared [classification and aggregation implementation](../../Common/src/asd_ndd/pilot_protocol_evaluation.py).

| Item | Specification |
|---|---|
| Input and cells | Begin with counts and apply the official transformation for each model. Preserve cell IDs, original annotations, and cohort eligibility. Record failures or exclusions. |
| Readout | Document outputs, normalization, and dimensionality. Use the CGCompass cell L2 representation and the scDeepSort pre-classifier representation. Freeze pooling before inspecting results. |
| PCA | Use the common gene symbols. Select 2,000 HVGs and fit up to 50 components on training donors. |
| Diagnosis probe | StandardScaler followed by balanced L2 logistic regression on training-group means, with C = 1, `liblinear`, 2,000 maximum iterations, and a threshold of 0.5. |
| AUROC aggregation | Average fold AUROCs within each type, then give all three types equal weight. This is the primary outcome. |
| Repeats and uncertainty | Report paired differences on the same donor folds and variation across additional seeds. Donors are the independent sampling units. |
| kNN | Use the same query and reference panels and exclude same-donor neighbors. Report the strict holdout analysis with evaluation queries and training references separately. |
| Distances and directions | Balance donors within each type and context and adjust scale using an RMS measure independent of diagnosis labels. Use a single fixed representation for each comparison. |
| Descriptive results | Label distributions and figures built from whole-cohort input statistics as descriptive. Compute batch ASW in comparable diagnosis, type, and context strata. |
| Tests | Use 1,000 donor-label permutations for distribution tests. Apply Benjamini–Hochberg correction to the primary energy family across fixed comparisons and three cell types, with separate exploratory families for MMD and Wasserstein. |

Interpret distances and shift lengths relative to each model's own representation. In a paired bootstrap, resample the same donors across models and types and describe the resulting intervals as conditional on fixed predictions. When batch and diagnosis are fully confounded, report the combined association. Record zero vectors with undefined directions as N/A.

## 5. Interpretation

The comparison evaluates the usefulness of available frozen GNN representations. Performance reflects architecture, pretraining scale and objective, and input features. Check overlap between pretraining data and evaluation donors separately. Treat the two checkpoints as prespecified conditions and keep any final independent validation separate from the donor folds used to choose between them.

Promising components can inform a follow-up comparison in which individual modules change under matched inputs and objectives. Testing those modules requires training, beyond this frozen-encoder design.

A follow-up applies the same checkpoints and prespecified input rules to Perez. Fitting a new probe on Perez and transferring a trained ASD probe unchanged are separate evaluation questions.

## 6. Acceptance criteria for frozen inference

Check that cell IDs match, gene mappings are valid, the full encoder loads from its checkpoint, representations are finite and vary across cells, repeat inference is stable, and donors stay separated in downstream evaluation. Use a separate environment for legacy APIs such as scDeepSort's older DGL interface. Verify that any API replacement reproduces original inference. All active encoder parameters must come from the checkpoint.

CGCompass's official inference loader can fall back to loading a subset of parameters. Check coverage for every parameter used to produce the embedding, including batch embeddings and domain-specific batch normalization where active. Parameters in an unused classifier head may be excluded if the exclusion and actual execution path are documented. [Official inference loader](https://github.com/epang-ucas/Cell-Graph-Compass/blob/e3a959d143d2930da93c96752ede7940a440f0db/src/test_clus.py)

Include models that can process new batches without training and whose inferred outputs are stable to changes in other query cells, their order, and batch size. If a model fails these checks, record the two-model comparison as incomplete.

The proposed output directory was `/workspace/asd-ndd-model/GNN_pilot/results/benchmarks/frozen_v1/`.
