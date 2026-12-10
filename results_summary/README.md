# Aggregate results

The public tables summarize results by experimental condition, random seed, or evaluation split. The common scVI comparison in the main README holds expression inputs and donor splits fixed, freezes each version's E1 prior, and retrains E2.

| Table | Evaluation |
|---|---|
| [v0 on the pooled brain dataset](v0-full-master-seeds.tsv) | 14 diagnosis categories and 185 test donor groups |
| [v1 disease prior](v1-disease-prior.tsv) | Disease descriptions alone, real links, and shuffled links |
| [v2 disease memory](v2-disease-memory.tsv) | MLP and Transformer comparison |
| [v0–v4 on the common scVI input](scvi-v0-v4-seed-summary.tsv) | Validation and test means and standard deviations across seeds in the 93-donor cohort |
| [Paired scVI AUROC contrasts](scvi-v0-v4-paired-auroc.tsv) | Test AUROC differences versus v0 with paired donor bootstrap intervals for a representative seed |
| [v3 E1 loss ablation](v3-e1-loss-ablation.tsv) | Four E1 loss configurations with the same scVI input |
