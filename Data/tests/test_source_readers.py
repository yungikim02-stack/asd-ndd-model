"""Real local miniature HDF5/MTX/ZIP fixtures; no network, GPU or source cohorts."""
import gzip
from pathlib import Path
import sys
import zipfile

import anndata
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import io as scipy_io
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import source_readers as readers


@pytest.fixture
def count_h5ad(tmp_path):
    matrix = np.array([[0, 2, 0, 3], [1, 0, 4, 0], [0, 0, 2, 5], [4, 1, 0, 0]], dtype=np.int32)
    adata = anndata.AnnData(X=sparse.csr_matrix(matrix), obs=pd.DataFrame(index=["a", "b", "c", "d"]), var=pd.DataFrame(index=["G0", "G1", "G2", "G3"]))
    adata.layers["counts"] = sparse.csr_matrix(matrix)
    adata.raw = adata[:, :3].copy()
    path = tmp_path / "csr.h5ad"; adata.write_h5ad(path)
    return path, matrix


def test_h5ad_rows_restore_unsorted_repeated_rows_and_raw_var(count_h5ad):
    path, matrix = count_h5ad
    info = readers.inspect_h5ad(path, "raw/X")
    assert info["shape"] == (4, 3)
    assert info["var"].index.tolist() == ["G0", "G1", "G2"]
    assert info["raw_counts_validated"] is False
    result = readers.read_h5ad_rows(path, "layers/counts", [3, 1, 3, 0])
    assert sparse.isspmatrix_csr(result)
    np.testing.assert_array_equal(result.toarray(), matrix[[3, 1, 3, 0]])
    assert readers.read_h5ad_rows(path, "X", []).shape == (0, 4)


@pytest.mark.parametrize("bad", [-1., np.nan, np.inf, 0.25])
def test_counts_reject_non_counts(bad):
    with pytest.raises(ValueError):
        readers.validate_count_values([1., bad])


def test_h5ad_selected_read_does_not_load_other_csr_rows(count_h5ad):
    path, matrix = count_h5ad
    with h5py.File(path, "r+") as handle:
        handle["X/data"][0] = -2
    np.testing.assert_array_equal(readers.read_h5ad_rows(path, "X", [2]).toarray(), matrix[[2]])
    with pytest.raises(ValueError):
        readers.read_h5ad_rows(path, "X", [0])
    with pytest.raises(KeyError):
        readers.read_h5ad_rows(path, "layers/nonexistent", [2])
    with pytest.raises(ValueError, match="max_rows"):
        readers.read_h5ad_rows(path, "X", [1, 2], max_rows=1)


def test_csc_row_chunks_and_explicit_large_guard(tmp_path, count_h5ad):
    _, matrix = count_h5ad
    adata = anndata.AnnData(X=sparse.csc_matrix(matrix))
    path = tmp_path / "csc.h5ad"; adata.write_h5ad(path)
    np.testing.assert_array_equal(readers.read_h5ad_rows(path, "X", [2, 0, 2], csc_column_chunk=1).toarray(), matrix[[2, 0, 2]])
    with pytest.raises(NotImplementedError, match="convert once to CSR"):
        readers.read_h5ad_rows(path, "X", [0], max_csc_scan_nnz=1)


def test_dense_reads_are_bounded_and_validate(tmp_path):
    adata = anndata.AnnData(X=np.array([[0., 1.], [2., 3.]]))
    path = tmp_path / "dense.h5ad"; adata.write_h5ad(path)
    np.testing.assert_array_equal(readers.read_h5ad_rows(path, "X", [1]).toarray(), [[2, 3]])
    with pytest.raises(NotImplementedError, match="max_dense_elements"):
        readers.read_h5ad_rows(path, "X", [0, 1], max_dense_elements=2)


def test_duplicate_gene_aggregation_stable_and_not_symbol_based():
    matrix = sparse.csr_matrix([[1, 2, 4, 8], [0, 3, 1, 2]])
    var = pd.DataFrame({"gene_symbol": ["S", "T", "S_alias", "S"]}, index=["G2", "G1", "G2", "G3"])
    result, genes = readers.aggregate_duplicate_genes(matrix, var)
    assert genes.index.tolist() == ["G2", "G1", "G3"]
    assert genes.source_feature_count.tolist() == [2, 1, 1]
    assert genes.gene_symbol_aliases.tolist() == ["S|S_alias", "T", "S"]
    np.testing.assert_array_equal(result.toarray(), [[5, 2, 8], [1, 3, 2]])


def _write_10x(path, matrix, *, legacy=False):
    matrix = sparse.csc_matrix(matrix)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("GRCh38" if legacy else "matrix")
        for name, value in [("data", matrix.data), ("indices", matrix.indices), ("indptr", matrix.indptr), ("shape", matrix.shape)]:
            group.create_dataset(name, data=value)
        group.create_dataset("barcodes", data=np.array([b"C0", b"C1"]))
        if legacy:
            group.create_dataset("genes", data=np.array([b"G0", b"G1", b"G0", b"AB"]))
            group.create_dataset("gene_names", data=np.array([b"A", b"B", b"Alias", b"Antibody"]))
        else:
            features = group.create_group("features")
            features.create_dataset("id", data=np.array([b"G0", b"G1", b"G0", b"AB"]))
            features.create_dataset("name", data=np.array([b"A", b"B", b"Alias", b"Antibody"]))
            features.create_dataset("feature_type", data=np.array([b"Gene Expression"] * 3 + [b"Antibody Capture"]))


def test_10x_v3_gene_expression_filter_duplicate_sum(tmp_path):
    path = tmp_path / "10x.h5"
    _write_10x(path, [[1, 0], [0, 2], [3, 4], [100, 200]])
    counts, obs, var = readers.read_10x_h5(path)
    assert obs.index.tolist() == ["C0", "C1"]
    assert var.index.tolist() == ["G0", "G1"]
    np.testing.assert_array_equal(counts.toarray(), [[4, 0], [4, 2]])
    with pytest.raises(NotImplementedError, match="max_cells"):
        readers.read_10x_h5(path, max_cells=1)


def test_10x_v2_and_reject_fractional_counts(tmp_path):
    path = tmp_path / "legacy.h5"
    _write_10x(path, [[1, 0], [0, 2], [3, 4], [10, 20]], legacy=True)
    counts, _, var = readers.read_10x_h5(path)
    assert var.index.tolist() == ["G0", "G1", "AB"]
    np.testing.assert_array_equal(counts.toarray(), [[4, 0, 10], [4, 2, 20]])
    bad = tmp_path / "bad.h5"
    _write_10x(bad, [[0.1, 0], [0, 2], [3, 4], [10, 20]])
    with pytest.raises(ValueError, match="non-integer"):
        readers.read_10x_h5(bad)


def test_gz_mtx_features_and_stable_duplicates(tmp_path):
    matrix = sparse.coo_matrix([[1, 0], [0, 2], [3, 4], [100, 200]])
    plain = tmp_path / "tmp.mtx"; scipy_io.mmwrite(plain, matrix, symmetry="general")
    with gzip.open(tmp_path / "matrix.mtx.gz", "wb") as stream:
        stream.write(plain.read_bytes())
    plain.unlink()
    with gzip.open(tmp_path / "features.tsv.gz", "wt") as stream:
        stream.write("G0\tA\tGene Expression\nG1\tB\tGene Expression\nG0\tAlias\tGene Expression\nAB\tAntibody\tAntibody Capture\n")
    with gzip.open(tmp_path / "barcodes.tsv.gz", "wt") as stream:
        stream.write("C0\nC1\n")
    counts, obs, var = readers.read_mtx_directory(tmp_path)
    assert obs.index.tolist() == ["C0", "C1"]
    assert var.index.tolist() == ["G0", "G1"]
    np.testing.assert_array_equal(counts.toarray(), [[4, 0], [4, 2]])
    with pytest.raises(NotImplementedError, match="max_cells"):
        readers.read_mtx_directory(tmp_path, max_cells=1)


def test_mtx_fractional_duplicate_entries_cannot_hide_as_integer_sum(tmp_path):
    (tmp_path / "matrix.mtx").write_text("%%MatrixMarket matrix coordinate real general\n1 1 2\n1 1 0.5\n1 1 0.5\n")
    (tmp_path / "features.tsv").write_text("G0\tA\n")
    (tmp_path / "barcodes.tsv").write_text("C0\n")
    with pytest.raises(ValueError, match="non-integer"):
        readers.read_mtx_directory(tmp_path)


def _zip(path, content):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("nested/counts.csv", content)


def test_brainscope_sparse_stream_preserves_orientation_zero_rows_and_nnz_limit(tmp_path):
    path = tmp_path / "counts.zip"
    _zip(path, "gene,C0,C1\nG0,0,0\nG1,1,2\nG2,3,0\nG3,0,4\n")
    chunks = list(readers.read_brainscope_zip(path, "nested/counts.csv", orientation="genes_by_cells", rows_per_chunk=3, max_chunk_nnz=2))
    assert [ids for _, ids, _ in chunks] == [["G0", "G1"], ["G2", "G3"]]
    assert all(sparse.isspmatrix_csr(matrix) for matrix, _, _ in chunks)
    assert all(matrix.nnz <= 2 for matrix, _, _ in chunks)
    np.testing.assert_array_equal(sparse.vstack([matrix for matrix, _, _ in chunks]).toarray(), [[0, 0], [1, 2], [3, 0], [0, 4]])


@pytest.mark.parametrize("content,match", [
    ("gene,C0,C0\nG0,0,1\n", "cell column"),
    ("gene,C0,C1\nG0,0,0.2\n", "invalid raw counts"),
    ("gene,C0,C1\nG0,0\n", "wrong number"),
])
def test_brainscope_rejects_invalid_counts_or_metadata(tmp_path, content, match):
    path = tmp_path / "bad.zip"; _zip(path, content)
    with pytest.raises(ValueError, match=match):
        list(readers.read_brainscope_zip(path, "nested/counts.csv", orientation="genes_by_cells"))


def test_brainscope_cell_rows_duplicate_ids_rejected_across_chunks(tmp_path):
    path = tmp_path / "duplicate.zip"; _zip(path, "cell,G0,G1\nC0,1,0\nC0,0,1\n")
    with pytest.raises(ValueError, match="cell row IDs"):
        list(readers.read_brainscope_zip(path, "nested/counts.csv", orientation="cells_by_genes", rows_per_chunk=1))


def test_brainscope_preserves_large_integer_text_and_bounds_seen_metadata(tmp_path):
    path = tmp_path / "large_integer.zip"
    _zip(path, "cell,G0\nC0,9007199254740993\nC1,1\n")
    first = next(readers.read_brainscope_zip(path, "nested/counts.csv", orientation="cells_by_genes", rows_per_chunk=1))
    assert int(first[0][0, 0]) == 9007199254740993
    with pytest.raises(NotImplementedError, match="max_seen_cell_ids"):
        list(readers.read_brainscope_zip(path, "nested/counts.csv", orientation="cells_by_genes", max_seen_cell_ids=1))
