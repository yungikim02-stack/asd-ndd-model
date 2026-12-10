"""Neighborhood conservation and within-condition technical batch ASW."""
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_samples


def balanced_panel(obs, context, cap, seed, min_cells=20):
    rng = np.random.default_rng(seed)
    selected = []
    keys = [context, "cell_type", "donor_id"]
    for _, positions in obs.groupby(keys, observed=True, sort=True).indices.items():
        if len(positions) >= min_cells:
            selected.extend(rng.choice(positions, min(cap, len(positions)), replace=False))
    return np.sort(np.asarray(selected, int))


def knn_purity(z, obs, context, reference_cap=80, query_cap=12,
               ks=(10, 30, 50), seed=20261109):
    reference = balanced_panel(obs, context, reference_cap, seed)
    panel = obs.iloc[reference].reset_index(drop=True)
    rng = np.random.default_rng(seed + 1)
    rows = []
    for ctx, local in panel.groupby(context, observed=True, sort=True).indices.items():
        local = np.asarray(local)
        # Float64 resolves close cosine angles of nearly collinear gene priors.
        ref_z = np.asarray(z[reference[local]], dtype=np.float64)
        norm = np.linalg.norm(ref_z, axis=1)
        if (norm == 0).any():
            raise ValueError("Zero vector cannot be used for cosine neighbors.")
        ref_z = ref_z / norm[:, None]
        p = panel.iloc[local].reset_index(drop=True)
        queries = []
        for _, positions in p.groupby(["cell_type", "donor_id"], observed=True, sort=True).indices.items():
            queries.extend(rng.choice(positions, min(query_cap, len(positions)), replace=False))
        donors, types = p.donor_id.astype(str).to_numpy(), p.cell_type.astype(str).to_numpy()
        max_k = min(max(ks), len(p) - 1)
        if max_k < 1:
            continue
        for start in range(0, len(queries), 128):
            q = np.asarray(queries[start:start + 128])
            similarity = ref_z[q] @ ref_z.T
            similarity[donors[q, None] == donors[None, :]] = -np.inf
            nearest = np.argpartition(-similarity, max_k - 1, axis=1)[:, :max_k]
            order = np.argsort(-np.take_along_axis(similarity, nearest, axis=1), axis=1)
            nearest = np.take_along_axis(nearest, order, axis=1)
            for i, index in enumerate(q):
                available = int(np.isfinite(similarity[i]).sum())
                for k in ks:
                    if available < k:
                        continue
                    rows.append({"context": str(ctx), "cell_type": types[index],
                                 "donor_id": donors[index], "k": k,
                                 "purity": float(np.mean(types[nearest[i, :k]] == types[index]))})
    if not rows:
        return pd.DataFrame(), reference
    frame = pd.DataFrame(rows)
    result = frame.groupby(["context", "cell_type", "donor_id", "k"], sort=True).agg(
        purity=("purity", "mean"), query_cells=("purity", "size")).reset_index()
    return result, reference


def batch_asw(z, obs, context, cap=40, seed=20261109):
    positions = balanced_panel(obs, context, cap, seed)
    panel = obs.iloc[positions].reset_index(drop=True)
    rows = []
    for (ctx, typ, condition), local in panel.groupby(
            [context, "cell_type", "condition"], observed=True, sort=True).indices.items():
        part = panel.iloc[local]
        for key in ("batch_capture", "batch_sequencing"):
            record = {"context": str(ctx), "cell_type": str(typ), "condition": str(condition),
                      "batch_key": key, "sampled_cells": len(part)}
            labels = part[key].astype(str).to_numpy()
            if len(np.unique(labels)) < 2 or len(np.unique(labels)) >= len(labels):
                rows.append({**record, "donor_id": "", "asw": np.nan,
                             "status": "not_estimable", "reason": "Fewer than 2 usable batches."})
                continue
            scores = 1 - np.abs(silhouette_samples(np.asarray(z[positions[local]], float), labels))
            local_scores = pd.DataFrame({"donor_id": part.donor_id.astype(str).to_numpy(), "asw": scores})
            for donor, group in local_scores.groupby("donor_id"):
                rows.append({**record, "donor_id": donor, "asw": float(group.asw.mean()),
                             "status": "completed", "reason": ""})
    return pd.DataFrame(rows)
