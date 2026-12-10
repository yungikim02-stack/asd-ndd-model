#!/usr/bin/env python
"""Synthetic-only smoke: counts/H5AD, PCA, neighbors, UMAP, donor folds."""
import argparse
_parser = argparse.ArgumentParser(description=__doc__)
_parser.parse_args()

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Common/src"))
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from asd_ndd.validation import validate_obs, validate_count_block, make_donor_folds

rng = np.random.default_rng(20261105)
out = ROOT / "Common/results/smoke"
out.mkdir(parents=True, exist_ok=True)
obs = pd.DataFrame({
    "donor_id": np.repeat([f"synthetic_{i}" for i in range(12)], 20),
    "condition": np.repeat(["control"] * 6 + ["ASD"] * 6, 20),
    "cell_type": ["synthetic_astrocyte"] * 240,
}, index=[f"synthetic_cell_{i}" for i in range(240)])
data = ad.AnnData(sparse.csr_matrix(rng.poisson(0.8, (240, 120)).astype(np.float32)), obs=obs)
data.var_names = [f"SYNTHETIC_GENE_{i}" for i in range(120)]
data.layers["counts"] = data.X.copy()
validate_obs(data.obs)
validate_count_block(data.layers["counts"])
folds = make_donor_folds(data.obs)
cell_folds = data.obs.donor_id.map(folds.set_index("donor_id").fold)
for fold in range(3):
    assert not set(data.obs.loc[cell_folds.eq(fold), "donor_id"]) & set(data.obs.loc[~cell_folds.eq(fold), "donor_id"])
# Confirm log-transformed input cannot silently pass as raw counts.
try:
    validate_count_block(np.array([[0, 1.25]]))
except ValueError:
    pass
else:
    raise AssertionError("Non-integer counts were not rejected.")
sc.pp.normalize_total(data, target_sum=1e4)
sc.pp.log1p(data)
sc.pp.pca(data, n_comps=10, random_state=20261105)
sc.pp.neighbors(data, n_neighbors=10, use_rep="X_pca", random_state=20261105)
sc.tl.umap(data, random_state=20261105)
data.uns["synthetic_only"] = True
path = out / "synthetic_analysis.h5ad"
data.write_h5ad(path, compression="gzip")
loaded = ad.read_h5ad(path)
assert (loaded.layers["counts"] != data.layers["counts"]).nnz == 0
assert loaded.obsm["X_pca"].shape == (240, 10)
assert loaded.obsm["X_umap"].shape == (240, 2)
assert np.isfinite(loaded.obsm["X_umap"]).all()
result = {"synthetic_only": True, "status": "passed", "checks": ["sparse_counts", "invalid_counts_rejected", "H5AD_roundtrip", "PCA", "neighbors", "UMAP", "donor_disjoint_folds"], "output": str(path)}
(ROOT / "Common/reports/data/smoke_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
