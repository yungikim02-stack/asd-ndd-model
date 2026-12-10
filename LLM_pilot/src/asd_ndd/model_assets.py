"""Small, memory-bounded helpers for checking downloaded model files."""
import hashlib
import pickle
from pathlib import Path

import anndata as ad
from anndata._io.specs import read_elem
import h5py
import numpy as np
from scipy import sparse


def digest_file(path, algorithm="sha256"):
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class NumpyDictionaryReader(pickle.Unpickler):
    """Read the authors' numpy dictionaries without importing arbitrary globals."""

    def find_class(self, module, name):
        allowed = {
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy.core.numeric", "_frombuffer"): np.core.numeric._frombuffer,
        }
        module = module.replace("numpy._core.", "numpy.core.")
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported pickle global: {module}.{name}")
        return allowed[module, name]


def read_gene_dictionary(path):
    with Path(path).open("rb") as handle:
        values = NumpyDictionaryReader(handle).load()
    if not isinstance(values, dict) or not values:
        raise ValueError("Expected a non-empty gene -> vector dictionary.")
    keys = np.array(list(values), dtype=str)
    dimensions = {np.asarray(value).size for value in values.values()}
    if len(dimensions) != 1:
        raise ValueError(f"Inconsistent gene vector dimensions: {dimensions}")
    matrix = np.stack([np.asarray(value).reshape(-1) for value in values.values()]).astype(np.float32)
    if not np.isfinite(matrix).all() or np.linalg.norm(matrix, axis=1).min() == 0:
        raise ValueError("Invalid/non-finite/zero gene embeddings.")
    return keys, matrix


def sample_counts(path, n_cells=32, seed=20261106):
    """Read a small condition-balanced subset without loading full count layers."""
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as handle:
        obs, var = read_elem(handle["obs"]), read_elem(handle["var"])
        selected = []
        groups = list(obs.groupby("condition", observed=True, sort=True).indices.values())
        for number, rows in enumerate(groups):
            count = n_cells // len(groups) + int(number < n_cells % len(groups))
            selected.extend(rng.choice(rows, size=min(count, len(rows)), replace=False).tolist())
        selected = np.array(sorted(selected), dtype=int)
        counts = handle["layers/counts"]
        if counts.attrs.get("encoding-type") != "csr_matrix":
            raise ValueError("Readiness sampling requires CSR raw counts.")
        pointers = counts["indptr"][:]
        data, indices, indptr = [], [], [0]
        for row in selected:
            start, stop = int(pointers[row]), int(pointers[row + 1])
            data.append(counts["data"][start:stop])
            indices.append(counts["indices"][start:stop])
            indptr.append(indptr[-1] + stop - start)
        matrix = sparse.csr_matrix((np.concatenate(data), np.concatenate(indices), np.array(indptr)),
                                   shape=(len(selected), len(var)))
    result = ad.AnnData(matrix.astype(np.float32), obs=obs.iloc[selected].copy(), var=var.copy())
    result.layers["counts"] = result.X.copy()
    result.uns["readiness_probe_only"] = True
    return result


def gene_coverage(adata, keys, namespace="gene_symbol"):
    names = adata.var[namespace].astype(str).to_numpy()
    if namespace == "ensembl_id":
        names = np.array([name.split(".")[0] for name in names])
    else:
        names = np.char.upper(names.astype(str))
    lookup = {key: i for i, key in enumerate(keys.tolist())}
    matched = np.array([lookup.get(name, -1) for name in names])
    selected = matched >= 0
    counts = adata.layers["counts"]
    total = np.asarray(counts.sum(axis=1)).ravel()
    covered = np.asarray(counts[:, selected].sum(axis=1)).ravel()
    detected = np.asarray((counts > 0).sum(axis=0)).ravel() > 0
    report = {
        "namespace": namespace,
        "input_feature_rows": adata.n_vars,
        "matched_feature_rows": int(selected.sum()),
        "matched_unique_input_genes": len(set(names[selected])),
        "feature_row_coverage": float(selected.mean()),
        "probe_detected_feature_rows": int(detected.sum()),
        "probe_detected_matched_feature_rows": int((detected & selected).sum()),
        "probe_count_fraction_mean": float(np.mean(covered / total)),
        "probe_count_fraction_min": float(np.min(covered / total)),
    }
    return matched, report


def weighted_gene_probe(adata, keys, vectors, model):
    match, coverage = gene_coverage(adata, keys)
    valid = match >= 0
    expression = adata.layers["counts"].copy().astype(np.float32)
    totals = np.asarray(expression.sum(axis=1)).ravel()
    expression = sparse.diags(10000 / totals) @ expression
    expression.data = np.log1p(expression.data)
    result = np.asarray(expression[:, valid] @ vectors[match[valid]])
    if model == "scELMo":
        result /= np.asarray(expression.sum(axis=1)).ravel()[:, None]
    elif model == "GenePT":
        result /= np.linalg.norm(result, axis=1)[:, None]
    else:
        raise ValueError(model)
    if not np.isfinite(result).all() or (np.linalg.norm(result, axis=1) == 0).any():
        raise ValueError(f"Invalid {model} probe output.")
    return result.astype(np.float32), coverage


def langcell_probe_input(adata, tokenizer):
    supported = {gene for gene in tokenizer.gene_median_dict
                 if gene in tokenizer.gene_token_dict and tokenizer.gene_median_dict[gene] > 0}
    names = np.array([name.split(".")[0] for name in adata.var.ensembl_id.astype(str)])
    valid = np.array([gene in supported for gene in names])
    genes = list(dict.fromkeys(names[valid]))
    lookup = {gene: i for i, gene in enumerate(genes)}
    # Sum duplicate feature IDs only in this model-specific probe copy.
    mapping = sparse.csr_matrix((np.ones(valid.sum()),
                                (np.arange(valid.sum()), [lookup[gene] for gene in names[valid]])),
                               shape=(valid.sum(), len(genes)))
    matrix = (adata.layers["counts"][:, valid] @ mapping).astype(np.float32).tocsr()
    result = ad.AnnData(matrix, obs=adata.obs.copy())
    result.var_names = genes
    result.var["ensembl_id"] = genes
    # Keep library size from all original feature rows, as in official preprocessing.
    result.obs["n_counts"] = np.asarray(adata.layers["counts"].sum(axis=1)).ravel()
    result.obs["filter_pass"] = 1
    _, coverage = gene_coverage(adata, np.array(sorted(supported)), "ensembl_id")
    return result, coverage
