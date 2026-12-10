# Fusion v0 design and implementation

## Objective

Combine a frozen knowledge readout with a structural branch that encodes expression tokens. Compare four conditions on the same inputs and protocol to test whether structural features and auxiliary structural losses improve diagnosis.

## Implementation

| File | Role |
|---|---|
| `src/merged_v0/data.py` | Align raw and corrected input to prior IDs, fit training statistics, and cache verified inputs |
| `src/merged_v0/model.py` | Structural encoder, 192→128 fusion head, all-class prototypes, and bag aggregation |
| `src/merged_v0/losses.py` | Masked MSE, cell and donor CE, and cross-donor SupCon |
| `src/merged_v0/workflow.py` | GPU configuration, staged training, checkpoint and RNG resumption, validation selection, and prediction export |
| `src/merged_v0/evaluate.py` | Donor and source evaluation, fixed kNN panel, source-only baseline, paired intervals, and reporting |

## Equations

Input `x_ig` is the original scVI-corrected log1p CP10k expression. Following the original preprocessing, clip negative values at zero and apply no further CP10k normalization or log transform. H_g is the frozen 128-dimensional knowledge vector from local v3.

```
w_ig = x_ig / sum_g(x_ig)
r_i = sum_g(w_ig H_g)
r_scaled = (r_i - mean_train) / std_train
t_ig = LayerNorm(Adapter(H_g)) + ValueMLP(x_ig)
z_struct_i = Rho(mean_g(Phi(t_ig)))           # 64
h_i = E2(concat(r_scaled_i, z_struct_i))       # 128
h_bag = mean_i(h_i), within donor/type/region
logit_bag,k = scale * cosine(h_bag, projected_prototype_k)
```

Structural masking retains the gene ID and replaces only its expression embedding with a mask vector. Reconstruction uses `[z_struct,p_g]` only. Cell type is the CE target. The prior is frozen as a buffer. The new representation stays in the computation graph so diagnosis gradients can reach the structural branch during joint training.

## Interpreting the results

- Pooled AUROC can reflect differences among datasets. Interpret it alongside the within-source metrics.
- Check within-source ASD–Control discrimination and Control recall.
- Compare conditions with the same kNN panel and metric. The collaborator model's three-neuron-class accuracy and cohort-wide neighborhood purity measure different outcomes.
- Conditions B, C, and D share structural pretraining. C and D differ in the structural auxiliary losses during final joint training. Their comparison covers both auxiliary terms together.
- One existing E1 seed supplies the external prior for all three E2/structural seeds applied to the same cohort.
- The comparison reuses the supplied corrected matrix and existing test split. Upstream scVI was fitted before the downstream split.

## Sources

- Collaborator-provided model design: continuous expression embeddings, shared gene MLP, reconstruction, and cell-type learning.
- Local v3: external-only gene and disease priors at `Model_development/v3/results/no_gnn_prior_20261201/no_gnn/`.
- The fusion modules are implemented in this directory and share the GPU lock with the original workflows.
