# v5 inputs, loss, and v3 comparison

## Motivation

v3 aligns projections of the same text features. MAP-KG-style attribute contrast aligns a name with separately supplied functional or sequence attributes. v5 **pairs names with genuine attributes** and restricts attribute supervision to nodes with usable additional information.

## Inputs and final knowledge vectors

- Genes retain the original 78,414 canonical rows. Names and functional descriptions are separate inputs. Records track description availability, source, and recovery evidence.
- Diseases retain the original 13-node order, with separate names and definitions. An external ontology supplies an additional definition for MS. Existing DG links stay fixed.
- Repeated names or IDs and `[functional description unavailable]` lack additional attribute information. Matching names or IDs without supporting evidence cannot establish a functional description.
- BioBERT remains frozen, with mean pooling over non-padding tokens. Attribute preparation uses no patient expression, differential expression, or individual diagnosis labels.
- Name and attribute views share `Linear768→128 → LayerNorm → GELU`. The final gene H and disease P vectors are **the trained outputs of the name branch**, frozen before E2.

## E1 objective

| Node status | Name–attribute contrast | GG/DG relation contrast |
|---|---|---|
| Genuine additional attribute | Used | Used when external links exist |
| Name only, with external links | Excluded | Used |
| Name only, with no external links | Excluded | No directly observed positive relation |

`L_E1 = 0.1 × L_name_attribute + L_GG + L_DG`

The name and genuine attribute for one node form a positive pair. The relation objective uses the original 183,441 GG and 8,660 DG links. It excludes additional known positives from the negative set. Unobserved edges have unknown biological status. DG uses disease queries and gene keys in that direction.

The v3 same-input attribute projector and text reconstruction decoder are removed. Relation conditioning and projection remain as before. The architecture remains free of GNN message passing and Transformer layers.

## Shared v3 and v5 protocol

- 20,610,023 singlet cells, 78,414 genes, and 14 diagnoses.
- Original split of 1,271 training, 364 validation, and 185 test donor groups.
- CP10k followed by log1p using the complete RNA library size, with expression-weighted pooling across all genes.
- Scaling balanced across training donors, cell types, and regions.
- Original E2 MLP, disease prototype head, Control prototype, and donor SupCon.
- Identical E2 sampler, three seeds, 2,580 updates per run, and CE-based checkpoint selection over all eligible validation cells.

Genes with missing attributes remain in the RNA readout. Their inclusion or exclusion is a separate experiment. Coverage on 78,414 genes is specific to this experiment. v4 used 30,031 genes.

## Comparison and statistics

The experiment reuses v3's three completed seeds read-only and trains v5. It tests a **bundle of changes** to the name branch, genuine attribute pairing, eligibility, attribute recovery, and removal of reconstruction. The individual contributions of these changes remain unmeasured.

On the same test donors, the report includes 14-class macro OVR AUROC, balanced accuracy, macro F1, Control recall, and accuracy. Macro OVR AUROC averages ranking performance across diagnoses. Confusion matrices and recall by diagnosis characterize the final predictions.

For the primary-seed pair, 1,999 paired donor bootstrap draws preserve diagnosis counts and estimate individual 95% intervals for differences in AUROC, balanced accuracy, and macro F1. Those intervals describe the fixed primary-seed models on the existing test split. They do not account for three-seed averages, rerunning E1/E2, or sampling a fresh cohort.

One prespecified **exact McNemar test on correct and incorrect donor predictions** compares v5 against v3 in the primary seed. With one test in the family, BH q equals p. Diagnosis-specific findings are exploratory.

## kNN·UMAP

The evaluation reuses the panel of 16,000 unique cells and 4,000 queries and checks row alignment. It uses cosine k=10, 30, and 50 and excludes same-donor neighbors. The main k=30 purity compares test queries against training references, first averaging within each cell type across donors and then averaging across types equally.

UMAP is fitted separately to each model on the same panel. Coordinates, directions, and distances apply to each fit. UMAP shows representations across all splits. Held-out donor predictions quantify diagnosis performance.

## Interpretation limits

The across-seed standard deviations describe three runs on one test cohort with the same pretrained E1. A dataset-source-only classifier also has high AUROC, so source and biological diagnosis effects remain entangled. Person-level donor overlap and generalization across external studies require separate evaluation.
