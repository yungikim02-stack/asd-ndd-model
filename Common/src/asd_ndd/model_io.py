"""Read selected raw count rows without loading every AnnData layer."""
from pathlib import Path
import h5py
import numpy as np
from scipy import sparse
from anndata._io.specs import read_elem

from .validation import validate_count_block


class CountReader:
    def __init__(self, path, counts_layer="counts"):
        self.path = Path(path).resolve()
        self.file = h5py.File(self.path, "r")
        try:
            self.obs = read_elem(self.file["obs"])
            self.var = read_elem(self.file["var"])
            node = "X" if counts_layer == "X" else f"layers/{counts_layer}"
            if node not in self.file:
                raise ValueError(f"Missing {node}. Use --counts-layer X only if X contains raw counts.")
            self.node = self.file[node]
            self.shape = tuple(map(int, self.node.shape if isinstance(self.node, h5py.Dataset) else self.node.attrs["shape"]))
            self.cached = None
            if self.shape != (len(self.obs), len(self.var)) or min(self.shape) < 1:
                raise ValueError("Count dimensions and metadata disagree, or the input is empty.")
            if not self.obs.index.is_unique or not self.var.index.is_unique:
                raise ValueError("Cell and feature IDs must be unique.")
        except Exception:
            self.file.close()
            raise

    def close(self):
        self.file.close()

    def block_with_library(self, rows):
        block = self.block(rows)
        return block, np.asarray(block.sum(axis=1)).ravel()

    def block(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        if isinstance(self.node, h5py.Dataset):
            block = sparse.csr_matrix(self.node[rows, :])
        elif self.node.attrs.get("encoding-type") == "csr_matrix":
            starts = self.node["indptr"][rows]
            ends = self.node["indptr"][rows + 1]
            if len(rows) == 1 or np.all(np.diff(rows) == 1):
                lo, hi = int(starts[0]), int(ends[-1])
                ptr = np.r_[starts, ends[-1]] - lo
                block = sparse.csr_matrix((self.node["data"][lo:hi], self.node["indices"][lo:hi], ptr), shape=(len(rows), self.shape[1]))
            else:
                data = [self.node["data"][int(lo):int(hi)] for lo, hi in zip(starts, ends)]
                indices = [self.node["indices"][int(lo):int(hi)] for lo, hi in zip(starts, ends)]
                ptr = np.r_[0, np.cumsum(ends - starts)]
                block = sparse.csr_matrix((np.concatenate(data), np.concatenate(indices), ptr), shape=(len(rows), self.shape[1]))
        else:
            if self.cached is None:
                self.cached = sparse.csr_matrix(read_elem(self.node))
            block = self.cached[rows]
        validate_count_block(block)
        return block.astype(np.float32)


def normalize_counts(matrix, method="log1p_cp10k", target_sum=10000, library_sizes=None):
    result = matrix.copy().tocsr()
    totals = np.asarray(result.sum(axis=1)).ravel() if library_sizes is None else np.asarray(library_sizes).ravel()
    if len(totals) != result.shape[0] or not np.isfinite(totals).all() or (totals <= 0).any():
        raise ValueError("Zero-library cells require an explicit QC policy; no cells were silently dropped.")
    if method in {"cp10k", "log1p_cp10k"}:
        result = sparse.diags(target_sum / totals).dot(result).tocsr()
    if method == "log1p_cp10k":
        result.data = np.log1p(result.data)
    return result
