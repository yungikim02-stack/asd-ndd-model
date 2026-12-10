# Published analysis pipelines and a comparison design for the Velmeshev pilot

Reviewed on 2026-11-06. This review covers disease and state changes in scELMo, GenePT-w, LangCell, and biolord and proposes controls for comparing them. It documents the literature and official code review. A Velmeshev run and its performance evaluation were outside the scope of this review.

## 1. Comparison rationale

The four papers use different definitions of a shift and different metrics.
The proposed common task is the **observed ASD–Control difference within the same cell type**. Gene deletion, text matching, and counterfactuals address their own model-specific questions.

| Model | Disease or state analysis in the paper | Distinction for this comparison |
|---|---|---|
| scELMo | Train a disease-classification adaptor, then measure changes in control–disease cosine similarity after gene deletion | Evaluate disease detection in frozen representations separately from changes in representations trained using diagnosis labels |
| GenePT | Pool frozen gene representations into cell embeddings. The published paper presents fine-tuned disease representations and UMAPs | Record the frozen GenePT-w experiment separately from the published fine-tuned results |
| LangCell | Cell–text matching, classification, and UMAP for two NSCLC subtypes | The published task distinguishes cancer subtypes. An observed disease-versus-control shift is an additional task |
| biolord | Reconstruct expression under swapped known attributes, investigate infection programs, and predict perturbation responses | Latent separation that incorporates condition labels does not provide an independent measure of disease detection |

See the linked papers, sections, and figures in each model's entry for the supporting evidence.

## 2. Published pipelines by model

### 2.1 scELMo and in silico gene deletion in learned representations

See the Methods section on fine-tuning, Fig. 4, and the Results section on in silico treatment analysis. [Published Patterns paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12921509/)

1. Combine normalized expression with embeddings of gene functional descriptions. The aggregation uses `aa` or `wa`, with optional cell metadata representations.
2. Train a disease-classification adaptor. The paper describes classification and contrastive losses in its training framework.
3. Select differentially expressed genes (DEGs) in cardiomyopathy and aortic disease, set expression of a candidate gene to zero, and recalculate the embeddings.
4. Evaluate candidates by the change in cosine similarity between mean control and disease embeddings, `CS_after − CS_before`. Fig. 4 covers the top 10 DEGs and uses a threshold of `1e-4`. The authors interpret candidates using GOEA, IPA, and the literature.

The analysis measures sensitivity to removal of a gene input after training with diagnosis labels. Evidence of biological recovery after knockout would require a separate experiment. Applying the paper's `1e-4` threshold to other models or to ASD requires its own statistical justification.

The official notebook clarifies the following implementation details. [Official notebook](https://github.com/HelloWorldLTY/scELMo/blob/2bdbb6a80e5e184324209db0856e744dd784dcb5/In%20silico%20treatment/in-silico%20treatment.ipynb)

- Cell 2 applies normalization, log1p, and 2,000 HVGs. Cell 5 uses a random 80/20 cell-level split.
- Cell 8 trains with cross-entropy in the example. The paper describes a broader contrastive framework.
- Cell 13 identifies DEGs in the full `sampled_adata`.
- Cell 15 sets gene expression to zero throughout the test AnnData, changing both control and disease cells.

For donor generalization, define donor splits, select genes on the training data, and decide whether to keep the controls fixed before adapting the example.

### 2.2 Frozen GenePT-w and fine-tuned representations

The published paper, Fig. 3, and supplement distinguish these representations. [Published Nature Biomedical Engineering paper](https://www.nature.com/articles/s41551-024-01284-6) · [Fig. 3](https://www.nature.com/articles/s41551-024-01284-6/figures/3) · [Public supplement](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41551-024-01284-6/MediaObjects/41551_2024_1284_MOESM1_ESM.pdf)

1. Embed NCBI gene descriptions and weight those embeddings by expression to obtain GenePT-w cell representations.
2. The published Fig. 3 uses fine-tuned representations to show disease-specific UMAPs for held-out cardiomyopathy patients.
3. Section 2.1 of the supplement uses cosine 10-NN for cell-type evaluation and compares fine-tuning with a two-layer MLP that projects to 256 dimensions.
4. Section 3 and Fig. 10 of the supplement show disease- and patient-colored UMAPs for **GenePT-s**. Report those results under GenePT-s.

The review covered the public abstract, Fig. 3, the supplement, and the official implementation. The subscription restriction prevented review of the complete published Methods. The exact disease fine-tuning loss, patient split ratio, and training settings remain unverified. The two-layer MLP details above are documented for the cell-type task.

The aorta example uses `X @ gene_embedding / n_genes` and a random cell-level split. Specify which variant was used after checking how its normalization and fine-tuning differ from the published analysis. If a scELMo adaptor is added to the frozen GenePT-w input, report the combined model separately. [Official aorta example](https://github.com/yiqunchen/GenePT/blob/3602699e7425a7be577771f8f07e218db6c79b9f/aorta_data_analysis.ipynb)

### 2.3 LangCell and alignment between disease subtypes and text

See §§3.1–3.4 and 4.2.2, Fig. 5, Table 2, and Appendix D.2. [ICML 2024 paper](https://proceedings.mlr.press/v235/zhao24u.html) · [Public PDF](https://arxiv.org/pdf/2405.06708)

1. Adjust raw counts using library size and pretrained gene-specific reference values, then rank genes to build each token sequence.
2. Project the pretrained cell encoder's CLS representation.
3. Encode descriptions of the two conditions and combine cell–text similarity with the matching score.
4. Classify LUAD and LUSC in 2,658 malignant NSCLC cells under a zero-shot setting. The paper reports UMAP, accuracy, and macro-F1 for these two cancer subtypes.

The pilot adds a separate task that uses cell embeddings to evaluate the ASD–Control shift. The common embedding evaluation uses the cell encoder alone. In zero-shot classification, descriptions are shared across candidate classes, with the true diagnosis of each input cell withheld.

The official tokenizer and bundled Geneformer use supported Ensembl genes and enforce an input-length limit. The default LangCell input retains this procedure without restricting the input to 2,000 HVGs. [Official tokenizer](https://github.com/PharMolix/LangCell/blob/69e41ef2fae485b67703294b50f3150bb1d5bb9b/data_preprocess/utils.py) · [Bundled Geneformer](https://github.com/PharMolix/LangCell/blob/69e41ef2fae485b67703294b50f3150bb1d5bb9b/geneformer_001/geneformer/tokenizer.py)

### 2.4 biolord and expression reconstruction after swapping attributes

See Fig. 1–2, the section on counterfactual predictions and infection gene programs, and Methods. [Nature Biotechnology paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11554562/)

1. Use expression and known attributes to jointly train attribute-specific latents, a cell-specific unknown latent, and a generator.
2. The mouse hepatocyte infection analysis supplies infection status, spatial zone, and time.
3. Swap the infection attribute for a control cell while holding its other attributes fixed to generate counterfactual expression.
4. Analyze the difference between observed and predicted expression using UMAP and gene-level paired t-tests and GSEA. The drug task uses R² against measured expression, while the gene perturbation task uses metrics including DEG MSE.

The pairing compares a cell's observed expression with its own model prediction. A study matching ASD donors one-to-one with controls would be a separate design. Disease separation in the full latent is conditional on the supplied disease label. If disease is a known attribute, a weaker signal in the unknown latent should be interpreted in light of the model objective.

The paper and official code optimize an unknown code for each cell index. Applying biolord to new donors requires a procedure for inferring these codes. Changing X and rereading the code for the same cell index simply retrieves its existing latent. [Official code](https://github.com/nitzanlab/biolord/blob/b7688790e49728d7f8d0906b980a629de484b19b/src/biolord/_module.py)

## 3. Controls to specify before comparison

The following design is a **proposal** based on the review. Existing run configs were preserved and the proposal had yet to be tested at this stage.

| Item | Shared protocol | Model-specific details to preserve and document |
|---|---|---|
| Cohort | Use the same Velmeshev ASD and Control donor, sample, and cell IDs. Define epilepsy-only inclusion and missing-data handling | Differences between the original study and the local subset |
| Unit of analysis | Compare within a cell type and region where possible. Check neuronal subtype composition | Eligible donor and cell counts by type |
| QC and original input | Use the same cells passing QC and preserve original counts | Inference failures, cells with insufficient input, and reasons for exclusion |
| Gene universe | Freeze the symbol-to-Ensembl mapping, duplicate aggregation, and original gene universe | Vocabulary, gene embedding coverage, and token truncation |
| Preprocessing | Start from the same raw counts and save the transformation history | Retain each model's official normalization, rank encoding, or likelihood |
| Training information | Specify use of diagnosis labels, permissible covariates, and frozen, trained, or adapted representations | Pretraining, computational cost, and labels used by supervised models |
| Evaluation splits | Keep all samples and regions from a donor in the same split and use one train/validation/test manifest | Test-time inference for models trained on the study dataset |
| Representation | Prespecify the layer, pooling, and dimensionality used for evaluation | scELMo aa/wa, GenePT variant, LangCell CLS projection, and biolord latent components |
| Downstream evaluation | Use the same classifier, scaling, and tuning scope, with fitting restricted to training data | Training seed, inference cost, and original dimensionality |
| Shift | Use the same donor weights, controls, cell types, and bootstrap/permutation rules | Distances and null distributions are specific to each embedding space. Raw norms do not determine model rankings |
| Covariates | Check capture or sequencing batch, region, age, sex, PMI, and RIN. Apply the same adjustment and sensitivity analyses | State when complete confounding prevents attribution |
| Interpretation | Use the same pseudobulk, DEG, and pathway references and versions | DEG concordance in the same cohort is exploratory. Independent validation is a separate result |

Starting from the same counts allows the models to retain their official preprocessing rather than imposing a common log-normalized X or 2,000-HVG input. Use the **intersection of supported genes for a secondary sensitivity analysis**. LangCell's per-cell token limit still applies in that analysis.

scELMo and GenePT-w can produce identical or very similar results if the gene embeddings, aggregation, and normalization are the same. Verify the actual assets and computation, including scELMo's LLM-generated descriptions and GenePT's NCBI descriptions, before reporting them as separate model outcomes.

## 4. Proposed common evaluation

### 4.1 Observed ASD–Control shift as the primary task

```text
Common counts and donor/cell-type metadata
    → Model-specific input processing
    → Extract a frozen representation or train as specified
    → Average embeddings per donor × cell type
    → Compare disease discrimination, shift reproducibility, and covariate effects
      with the same evaluation rules
```

For cell type c and donor d, calculate `m[d,c] = mean(cell embeddings)`. Define `Δ[c] = mean_ASD(m[d,c]) − mean_Control(m[d,c])` to give donors equal weight. Compute cosines only between vectors in the same embedding space.

Proposed evaluation priorities

1. **Disease discrimination.** Apply the same scaling and regularized logistic regression to donor centroids. Report held-out donor balanced accuracy, AUROC, and uncertainty. Defer cell types with insufficient sample sizes.
2. **Shift reproducibility.** In a fixed embedding space, compare direction agreement between donor subsets, assess donor-bootstrap variability, and standardize distances against the within-model null. A refitted space requires alignment before comparing directions.
3. **Specificity.** Compare a covariate-only baseline, analyses restricted by region or subtype, and adjusted results. Check whether the representation captures differences in donor identity, age, or cell composition.
4. **Biological concordance.** Compare the signal with independent donor-level pseudobulk DEGs and pathways. Label concordance within the same cohort as exploratory.

Permute at the donor level and check exchangeability with respect to region, batch, and related factors. Donors are also the independent bootstrap unit. Use the same UMAP colors, seed, and neighborhood settings for visualization. Model rankings use quantitative evaluation metrics.

### 4.2 Comparing the four models by training regime

| Analysis | Eligible setups | Interpretation |
|---|---|---|
| No diagnosis labels in representation training | Frozen scELMo or GenePT gene representations, frozen LangCell cell encoder, and a separately trained biolord representation without disease as a known attribute | Signal without direct disease supervision. Report frozen models separately from representations fitted on the target data |
| Supervised comparison | scELMo adaptor, additional GenePT training, LangCell fine-tuning, or biolord disease conditioning | Use labels only from the common training donors. Document label use, training budget, and task differences |
| Model-specific follow-up | scELMo gene deletion, biolord attribute swap, and related analyses | Mechanism exploration. Each model-specific analysis has its own estimand |

**First verify held-out inference for biolord.**

- Training a diagnosis-free representation on the entire cohort then splitting only the downstream classifier uses test-donor expression to fit representations. This is a transductive analysis.
- A strict holdout comparison requires fitting the model on training donors and inferring latents for new cells without their diagnoses. One possible design is to optimize the input-expression latent with the generator fixed. This design remained unimplemented and unverified in this review, and availability through the published default API remained unverified.
- Until then, report biolord's transductive results separately from the other models' inductive results, and mark the unmeasured quantities in the table.

### 4.3 Additional gene-deletion experiment

The common primary evaluation concerns the observed shift. Use a separate protocol to compare removal of a gene input.

- Use the same candidate genes, evaluation cells, and control reference across models. Select candidates using the training data.
- Specify which groups are changed and whether expression is set to zero in raw counts or transformed values.
- Record library-size recalculation, renormalization, and LangCell retokenization.
- Include random gene controls matched for expression, detection rate, and other relevant features.
- Report biolord attribute swaps as a separate intervention from gene deletion.
- Evaluate input sensitivity separately from the biological effect of experimental gene suppression.

## 5. Decisions required before running the benchmark

1. Final donors, cells, regions, and subtypes, with a common cell-ID manifest.
2. Whether the diagnosis-free representation analysis is primary and whether a supervised comparison will also be run.
3. Each model's assets, training method, output components, and permitted metadata.
4. Feasibility of new-cell inference in biolord and how to label transductive and inductive results.
5. Common donor split, primary metric, scaling and classifier tuning rules, and uncertainty estimates.
6. Gene coverage, original gene universe, and rules for the secondary shared-gene analysis.

Run the benchmark once these choices are fixed. The four published scores address different tasks and do not define a shared model ranking.

## 6. Sources and limits of the review

- scELMo. Published in Patterns in 2026, DOI `10.1016/j.patter.2025.101431`, with the official notebook.
- GenePT. Published online in 2024-12 and in the 2025 issue, DOI `10.1038/s41551-024-01284-6`. The review used the publisher's Fig. 3 and public supplement. The disease-training details in the paywalled main text remain unverified.
- LangCell. ICML 2024, PMLR 235, pp. 61159–61185, and the official preprocessing code. The relevant sections and figures in the final conference PDF were checked alongside the initial arXiv v1 description.
- biolord. Public Nature Biotechnology paper, DOI `10.1038/s41587-023-02079-x`, and official source.
- The local code revisions are recorded in `LLM_pilot/configs/model_sources.json`.
- The supplementary PDFs, publisher figure pages, and notebook reviewed at the time were archived under `LLM_pilot/reports/sources/`. Some publisher or PMC PDF endpoints were inaccessible. Details from the unavailable sections remain unverified.

The common benchmark and controls proposed here are the project's interpretation of that evidence. The four publications provide separate precedents for the proposed donor-level ASD benchmark.
