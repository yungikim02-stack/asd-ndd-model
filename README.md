# Single-Cell RNA Modeling for Autism and Neurodevelopmental Disorders

I used single-cell and single-nucleus RNA sequencing data from human brain tissue and induced pluripotent stem cell (iPSC) models to ask whether **gene descriptions and knowledge graphs improve donor-level diagnosis classification and preserve cell-type structure**. I benchmarked published embedding models and graph neural networks (GNNs), then developed six versions of a model that combines gene expression with external knowledge. Each experiment used matched inputs and training conditions where possible to isolate the effect of a design change.

**Research period** November–December 2026 · **Scope** Autism spectrum disorder (ASD), duplication 15q syndrome (Dup15q), schizophrenia (SCZ), and other brain disorders · **Tools** Python, PyTorch, AnnData, scVI, SysVI, and scikit-learn

## My contributions

- **Data processing.** I harmonized gene identifiers and applied library-level quality control and doublet removal to build a sparse raw count matrix of **20,610,023 cells × 78,414 genes**. I tracked donor, diagnosis, and study provenance and grouped cells by donor for supervised splits.
- **Model design.** I adapted published representation models and GNNs to shared evaluation protocols. In my models, I learned gene and disease knowledge representations (E1), combined them with RNA expression, and used the resulting cell and donor representations for diagnosis classification (E2). I tested graph edges, text inputs, projector architectures, and loss terms in controlled comparisons.
- **Evaluation.** I recorded configurations and seeds and automated checkpoint resumption and result validation. I reported donor-level area under the receiver operating characteristic curve (AUROC), balanced accuracy, and control recall alongside cell-type k-nearest-neighbor (kNN) purity. I used paired bootstrap intervals and study-source and metadata baselines to interpret the results.

## Pilot benchmarks

I compared cell representations in a postmortem ASD–control brain cohort (99,634 cells from 31 donors) and a Dup15q–control organoid cohort (97,412 cells from six iPSC lines). Some experiments used fixed subsets of each cohort.

| Experiment | Models and comparison design |
|---|---|
| [Representation benchmark](LLM_pilot/docs/analysis_pipeline_walkthrough.md) | **GenePT-w, scELMo, LangCell, biolord, and PCA.** I compared fixed embeddings or cohort-trained latent representations, depending on the model. I evaluated full cohorts and ran a shared protocol on the same cell subset within each cohort. The evaluation included donor- or line-level diagnosis probes, cell-type preservation, differences in distribution between diagnosis groups, and sensitivity to input perturbations. |
| [GNN P1](GNN_pilot/docs/p1_native_loss.md) | I ran **scNET, scGNN 2.0, scGAE, and CGCompass** with their model-specific training objectives. I used GCN and MLP autoencoders and 50-component PCA as baselines, completing **36 neural network fits** across the two fixed subsets. |
| [GNN P2](GNN_pilot/docs/p2_diagnosis_loss.md) | I trained the four GNNs and the GCN and MLP baselines with the same diagnosis objective, **class-balanced binary cross-entropy plus a ranking loss**. I first compared them on subsets, then ran **216 additional neural network fits** on the full cohorts. Diagnosis labels for the evaluation groups were held out during training. Their expression data were used to construct the graph, making this a transductive evaluation. |

**Pilot findings.** Model rankings differed between diagnosis classification and cell-type preservation. In the full-cohort representation benchmark, the diagnosis AUROC intervals for all models included 0.5. In GNN P2, postmortem brain AUROC was **0.749 for scGNN 2.0** and **0.783 for the MLP**. Organoid AUROC was **0.963 for CGCompass** and **0.944 for the MLP**, based on repeated splits of the same six lines.

## How the models evolved

The pilots motivated a closer look at what information the RNA representation was capturing. I started with gene descriptions and gene–gene relationships in v0, then built separate versions to test disease-specific knowledge, the fusion architecture, graph message passing, and the training objective. v3 was a separate branch from v1 that isolated the effect of removing message passing.

| Version | Motivation and design change |
|---|---|
| [**v0**](Model_development/v0/scripts/README.md) | I asked whether combining gene knowledge with expression could capture diagnosis-related differences. I built a prior from BioBERT gene descriptions and the MAP-KG gene graph and used an expression-weighted readout for supervised contrastive learning and donor-level classification across 14 diagnosis categories in the pooled brain dataset. I compared BioBERT, LangCell text embeddings, PubMed Word2Vec, and controls without text, and varied the graph and contrastive loss. |
| [**v1**](Model_development/v1/scripts/README.md) | v0 encoded gene knowledge. To test what disease-specific knowledge added, I introduced disease nodes, Open Targets disease–gene links, and disease prototypes. I compared **disease descriptions alone**, **real links**, and **shuffled links with the same edge count**. |
| [**v2**](Model_development/v2/docs/architecture_and_evaluation.md) | I tested whether combining disease-specific RNA evidence and disease representations through a Transformer improved diagnosis classification. With the same expression summaries and similar parameter counts, I compared an **MLP**, a **Transformer with learned disease memory**, and a **Transformer with random memory**. |
| [**v3**](Model_development/v3/docs/ablation_and_evaluation.md) | v1 used both relation contrastive learning and graph message passing. I removed the two-layer GNN, retained the relation objective and diagnosis head, and compared the two versions on the same pooled brain dataset. |
| [**v4**](Model_development/v4/scripts/README.md) | With message passing removed in v3, I examined the inputs to the knowledge prior and its projector. Across three brain cohorts comprising 93 donors, I compared disease descriptions, MAP-KG versus a coexpression graph built from training donors, and different projector architectures. |
| [**v5**](Model_development/v5/docs/design_and_evaluation.md) | In v3, the attribute alignment objective used the same input for both views. I encoded node names and functional annotations or disease definitions separately, and excluded nodes with missing attributes from that loss. I compared v5 with v3 on the full dataset and on the 93-donor subset. |

### Additional experiments

| Experiment | Design |
|---|---|
| **v3 loss ablation** | I held the relation contrastive loss fixed and crossed the inclusion of text reconstruction and attribute alignment in a 2 × 2 design. I ran three seeds per condition with the same 3,000-gene scVI-corrected expression input. |
| **Knowledge prior and cellular structure** | I combined the frozen v3 knowledge branch with a collaborator-developed branch that learns cellular structure through RNA reconstruction and cell-type supervision. I compared knowledge alone, structure alone, fusion, and fusion with an auxiliary loss, with three seeds per condition. |
| **Disease prior extension of a collaborator's model** | Starting from an existing **LangCell and Transformer cell model**, I added disease nodes and positive disease–gene links. I separately tested R-GCN removal and a multi-positive disease–gene loss. I also compared checkpoints selected by RNA reconstruction and by diagnostic AUROC. |
| **Additional RNA atlases** | I ran **48 v0 fits** across five atlases. Depending on the atlas, the task was to classify SCZ or neurodevelopmental disorder diagnosis, culture treatment, or wild-type versus gene knockout status using dataset-specific splits. |
| **iPSC SCZ classification** | I evaluated a model with a frozen v3 prior and a LangCell-prior Transformer trained from scratch on iPSC data. The dataset comprised **100 donors and 651,012 cells**. Both models used the same co-culture group split, with model-specific inputs and objectives. |

## Selected results

![Validation and test donor-level ASD–control AUROC for v0–v4 on common scVI input, with paired test confidence intervals versus v0](assets/scvi-auroc.png)

**Figure 1. Comparison on a common scVI input.** I froze each version's existing E1 prior and trained a new E2 for v0–v4 with three seeds, using the same 3,000-gene expression input and splits across 93 donors. **(A)** ASD–control AUROC was computed within each study and averaged with equal study weights. Across three seeds, v0 had the highest mean validation AUROC (**0.691**) and v3 had the highest mean test AUROC (**0.628**). Error bars show one standard deviation across seeds. **(B)** In one representative seed, paired donor bootstrap 95% confidence intervals for all four test AUROC differences versus v0 included zero. The analysis reused scVI correction fitted on the original full cohort.

| Finding | Evidence |
|---|---|
| **Study source alone gave a similar AUROC to v0.** | On the full brain dataset, the representative v0 test run reached **0.896 macro one-vs-rest AUROC** across 14 classes and correctly classified **0 of 74 control donor groups**. A study-source-only baseline reached **0.899 AUROC**. |
| **The estimated benefit of real disease–gene links depended on the comparator.** | In the extended v1 reproducibility analysis, real links yielded a **+0.0074 AUROC** contrast with shuffled links and **+0.0006** with descriptions alone. The adjusted interval for the latter comparison included zero. |
| **The MLP had the highest AUROC in the disease memory comparison.** | In v2, mean test macro AUROC across 14 classes was **0.911** for the MLP and **0.897** for each Transformer, with real or random memory. |
| **The effect of name–attribute alignment varied across cohorts.** | v5 improved name–attribute alignment. Relative to v3, mean test macro AUROC fell from **0.9175 to 0.9027** on the full 14-class dataset and rose from **0.6719 to 0.7141** on the reduced three-class dataset. The paired donor bootstrap 95% intervals included zero for the representative full-dataset seed and for the three-seed mean on the reduced dataset. |
| **The iPSC metadata baseline outperformed the expression model.** | The iPSC-only model reached **0.8095 AUROC** and **0.5889 average precision** for SCZ versus control on 10 test donors. Age, sex, and batch alone reached **0.8571 AUROC** on the same split. |

<details>
<summary>Figure 2. Name–attribute alignment and E1 loss ablation</summary>

![Test macro AUROC for v3 and v5 in two cohorts, and validation and test AUROC for four v3 E1 loss configurations](assets/e1-ablations.png)

**(A–B)** v3 and v5 on the full and reduced cohorts. **(C)** Four v3 E1 loss configurations on the common scVI input. **(D)** Differences in test AUROC from the full-loss configuration averaged across three seeds. All paired donor bootstrap 95% confidence intervals included zero.

</details>

<details>
<summary>Figure 3. Brain checkpoint comparison and iPSC test ROC curves</summary>

![Donor macro AUROC for brain checkpoints, and SCZ–control test ROC curves for the iPSC-only model and metadata baselines](assets/ipsc-roc.png)

**(A)** Donor-level ASD–control AUROC averaged across three cell types for checkpoints from the collaborator-model branch. **(B)** Donor-level SCZ–control ROC curves for the iPSC-only model and metadata baselines, evaluated on the same 10 donors.

</details>

## Code and reproducibility

| Directory | Contents |
|---|---|
| [LLM_pilot](LLM_pilot) and [GNN_pilot](GNN_pilot) | Published representation models, GNN P1 and P2, baselines, training, and evaluation |
| [Model_development](Model_development) | v0–v5, shared scVI comparison, E1 loss ablations, disease–gene loss extensions, and iPSC training |
| [Model_murged](Model_murged) | Knowledge and cellular structure fusion model with synthetic workflow tests |
| [Common](Common) and [Data](Data) | Quality control, RNA preparation, splits, evaluation, and reproducibility checks |

[Reproduction guide](docs/reproduction.md) · [Upstream models and dependencies](docs/pilot-dependencies.md) · [Aggregate results](results_summary)

```bash
python3 Model_development/scripts/00_model.py list
```
