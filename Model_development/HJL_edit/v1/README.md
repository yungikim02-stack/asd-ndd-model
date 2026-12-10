# HJL v1 graph contrastive model

HJL v1 removes the R-GCN and uses the fixed gene and disease relations to sample contrastive examples. It retains the original LangCell features and cell Transformer. Node encoding is independent of graph neighbors.

## Node representations and cell encoder

Stack the frozen LangCell features for 3,000 genes, ASD, and Dup15q into a 3,002×256 matrix. Apply row-wise L2 normalization and `Linear(256,128) → GELU → Linear(128,128)`. Genes without descriptions use the original shared learned vector. Finally apply `LayerNorm(128)`. All nodes share projection weights and are computed independently.

Add the 3,000×128 gene rows to the expression-value embeddings and feed them to the original four-layer Transformer. The age, sex, region, species, and dataset tokens, 64-dimensional cell embedding, RNA reconstruction head, and cell-type classifier follow v0. Individual diagnoses are reserved for evaluation.

## Graph contrastive loss

Training uses the fixed original graph. The sample pool contains 14,386 GG edges, counting each PPI pair and biologically forward TF edge once, and 445 disease→gene DG edges. The implementation verifies the original reverse message edges before excluding them from the pool. Sampling assigns a random direction to PPIs and preserves the original TF and DG directions.

At each RNA training step, sample up to 128 GG and 128 DG edges. With equal probability, compare `fuse(source, relation) ↔ target` or `source ↔ fuse(relation, target)`. Fusion uses the original MAP gate and fusion MLPs. A linear layer maps the frozen 256-dimensional relation text to the 128-dimensional HJL space.

Examples with the same matching endpoint ID are positives within a batch. MAP's bidirectional soft cross-entropy, column-wise L2 label normalization, and directly multiplied learned logit scale are retained. The graph file keeps the association confidence weights for provenance.

`Total loss = masked RNA reconstruction MSE + cell-type CE + GG contrastive loss + DG contrastive loss`

This implementation adapts MAP's relation contrastive objective to HJL and disease–gene edges. It uses a different candidate set and label normalization from v0, so total loss magnitudes are on different scales.

## Training and evaluation

Training uses the original 73,340 cells, 3,000 genes, and donor splits, with seed 0, 8 epochs, and 22,024 steps. The pipeline verifies the cached data SHA-256 and original file identities. Both models select checkpoints by minimum validation reconstruction MSE. AUROC is the primary outcome and AP the main secondary outcome. `reports/v0_vs_v1` records the matching procedure and results.

```bash
/workspace/asd-ndd-model/.envs/sysvi/bin/python scripts/02_train.py --detach
/workspace/asd-ndd-model/.envs/sysvi/bin/python scripts/02_train.py --status
```

- [Training configuration](configs/v1_transformer_raw.json)
- [Node projection](src/hjl_v1/model.py), [graph contrastive loss](src/hjl_v1/graph_objective.py), [training code](src/hjl_v1/workflow.py)
- [Original MAP implementation](https://github.com/MAGIC-AI4Med/MAP/blob/335cb2de3e6b3be41a5cabe07fdd8a9f81ae3f1f/MAP-KG/model/model.py)

Unit tests check the projection and node independence, agreement with the original MAP loop for fusion, logits, and loss, preservation of forward relations, and gradient behavior of fixed features. A four-step GPU run on the full input confirmed finite loss and gradients before full training.
