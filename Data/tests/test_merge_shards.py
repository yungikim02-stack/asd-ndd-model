import json
from pathlib import Path
import sys

import anndata
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import merge_shards
from merge_shards import CORE_OBS, _iter_csr_row_chunks, merge_h5ad_shards


def make_shard(path, name, values, genes, cells=None):
    cells = cells or [f"{name}:C{i}" for i in range(len(values))]
    obs = pd.DataFrame(index=pd.Index(cells, name="cell_id"))
    for column in CORE_OBS:
        obs[column] = ""
    obs["dataset"] = name; obs["study_id"] = name; obs["source_cell_id"] = [f"C{i}" for i in range(len(obs))]
    obs["source_row"] = np.arange(len(obs)); obs["library_id"] = name + ":lib"
    obs["library_resolution"] = "author_library"; obs["donor_id"] = pd.Categorical([None] * len(obs))
    obs["donor_mapping_status"] = "unknown"; obs["diagnosis"] = "Control"; obs["diagnosis_original"] = "control"
    obs["label_known"] = True; obs["qc_n_counts"] = np.asarray(values).sum(axis=1)
    obs["qc_n_genes"] = (np.asarray(values) > 0).sum(axis=1)
    obs["qc_pct_mito"] = np.nan; obs["qc_mito_evaluated"] = False; obs["qc_doublet_score"] = 0.1; obs["qc_pass"] = True
    var = pd.DataFrame({"symbol": [f"S{gene}" for gene in genes], "id_mapping_status": "ensembl_id", "mito": False}, index=pd.Index(genes, name="gene_id"))
    data = anndata.AnnData(X=sparse.csr_matrix(values, dtype=np.int64), obs=obs, var=var)
    data.uns["integration_source"] = {"source_paths": ["/synthetic/source"], "QCconfig": {"minimum_genes": 1}, "library_id": name + ":lib", "status": "passed", "counts_unchanged": True}
    data.write_h5ad(path)
    return path


def test_streamed_union_counts_presence_and_anndata_roundtrip(tmp_path):
    a = make_shard(tmp_path / "a.h5ad", "A", [[1, 0, 2], [0, 3, 0]], ["G2", "G0", "G1"])
    b = make_shard(tmp_path / "b.h5ad", "B", [[4, 5, 0]], ["G1", "G3", "G4"])
    output = tmp_path / "master.h5ad"; metadata = tmp_path / "metadata"
    report = merge_h5ad_shards([a, b], output, metadata, chunk_rows=1)
    data = anndata.read_h5ad(output)
    assert data.var_names.tolist() == ["G2", "G0", "G1", "G3", "G4"]
    assert data.obs_names.tolist() == ["A:C0", "A:C1", "B:C0"]
    np.testing.assert_array_equal(data.X.toarray(), [[1, 0, 2, 0, 0], [0, 3, 0, 0, 0], [0, 0, 4, 5, 0]])
    assert data.X.dtype == np.int32 and len(data.layers) == 0
    np.testing.assert_array_equal(data.X[np.array([2, 0, 2]), :][:, [4, 0, 2]].toarray(),
        [[0, 0, 4], [0, 1, 2], [0, 0, 4]])
    assert data.obs.donor_id.isna().all()
    with h5py.File(output, "r") as handle:
        assert handle["X/indptr"].dtype == np.int64
        assert handle["X/indices"].dtype == np.int64
        np.testing.assert_array_equal(handle["X/indptr"][()], [0, 2, 3, 5])
    backed = anndata.read_h5ad(output, backed="r")
    try:
        np.testing.assert_array_equal(backed.X[np.array([2, 0, 2]), :][:, [4, 0, 2]].toarray(),
            [[0, 0, 4], [0, 1, 2], [0, 0, 4]])
    finally:
        backed.file.close()
    presence = sparse.load_npz(report["sidecars"]["availability"])
    np.testing.assert_array_equal(presence.toarray(), [[1, 1, 1, 0, 0], [0, 0, 1, 1, 1]])
    # G4 was supplied but entirely zero: availability still true for B.
    assert presence.dtype == bool and presence[1, 4]
    assert report["raw_count_sum"] == 15 and report["nnz"] == 5
    assert report["shape"] == [3, 5]
    assert json.loads(Path(report["sidecars"]["manifest"]).read_text())["complete"]
    assert not Path(str(output) + ".partial").exists()
    with pytest.raises(FileExistsError):
        merge_h5ad_shards([a, b], output, metadata)


def test_duplicate_cells_rejected_before_output_creation(tmp_path):
    a = make_shard(tmp_path / "a.h5ad", "A", [[1]], ["G0"], cells=["same"])
    b = make_shard(tmp_path / "b.h5ad", "B", [[2]], ["G0"], cells=["same"])
    with pytest.raises(ValueError, match="duplicate experimental"):
        merge_h5ad_shards([a, b], tmp_path / "master.h5ad", tmp_path / "metadata")
    assert not (tmp_path / "master.h5ad").exists()


def test_nonpassed_qc_shards_rejected(tmp_path):
    path = make_shard(tmp_path / "bad.h5ad", "A", [[1]], ["G0"])
    data = anndata.read_h5ad(path); data.obs["qc_pass"] = False; data.write_h5ad(path)
    with pytest.raises(ValueError, match="QC-passed"):
        merge_h5ad_shards([path], tmp_path / "master.h5ad", tmp_path / "metadata")


def test_count_overflow_keeps_final_absent(tmp_path):
    path = make_shard(tmp_path / "overflow.h5ad", "A", [[2**31]], ["G0"])
    out = tmp_path / "master.h5ad"
    with pytest.raises(OverflowError, match="int32"):
        merge_h5ad_shards([path], out, tmp_path / "metadata")
    assert not out.exists()
    assert Path(str(out) + ".partial").exists()


def test_scattered_column_remap_sorts_without_losing_counts(tmp_path):
    a = make_shard(tmp_path / "a.h5ad", "A", [[0, 1]], ["G0", "G1"])
    b = make_shard(tmp_path / "b.h5ad", "B", [[7, 8]], ["G1", "G0"])
    out = tmp_path / "master.h5ad"
    report = merge_h5ad_shards([a, b], out, tmp_path / "metadata", chunk_rows=1)
    data = anndata.read_h5ad(out)
    np.testing.assert_array_equal(data.X.toarray(), [[0, 1], [8, 7]])
    assert data.X.has_sorted_indices and report["raw_count_sum"] == 16


def test_extra_source_donor_metadata_exported_without_fake_donors(tmp_path):
    path = make_shard(tmp_path / "a.h5ad", "A", [[2], [3]], ["G0"])
    data = anndata.read_h5ad(path)
    data.obs["donor_original"] = ["raw-A", "raw-B"]
    data.obs["original_clinical_field"] = ["uncertain", "missing"]
    data.write_h5ad(path)
    report = merge_h5ad_shards([path], tmp_path / "master.h5ad", tmp_path / "metadata")
    master = anndata.read_h5ad(tmp_path / "master.h5ad")
    assert master.obs.donor_id.isna().all()
    assert "donor_original" not in master.obs
    source_obs = pd.read_csv(report["source_shards"][0]["source_obs_sidecar"], sep="\t")
    assert source_obs.donor_original.tolist() == ["raw-A", "raw-B"]
    assert source_obs.original_clinical_field.tolist() == ["uncertain", "missing"]
    assert report["source_shards"][0]["integration_source"]["source_paths"] == ["/synthetic/source"]


def test_high_depth_csr_boundaries_keep_five_million_nnz_budget():
    # A fixed block would load 5,216,653 stored entries, as in the failed
    # production block. Pointer-only selection needs no large count fixture.
    pointers = np.array([0, 1_300_000, 2_600_000, 3_900_000, 5_216_653], dtype=np.int64)
    assert list(_iter_csr_row_chunks(pointers, 4, max_rows=1024, max_nnz=5_000_000)) == [(0, 3), (3, 4)]
    exact = np.array([0, 2_000_000, 5_000_000, 5_000_000, 5_000_001], dtype=np.int64)
    assert list(_iter_csr_row_chunks(exact, 4, max_rows=1024, max_nnz=5_000_000)) == [(0, 3), (3, 4)]
    assert list(_iter_csr_row_chunks(exact, 4, max_rows=1, max_nnz=5_000_000)) == [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_adaptive_nnz_chunks_preserve_every_cell_gene_and_count(tmp_path, monkeypatch):
    a = make_shard(tmp_path / "a.h5ad", "A", [[1, 0, 2], [3, 4, 5], [0, 0, 0], [6, 0, 7]], ["G0", "G1", "G2"])
    b = make_shard(tmp_path / "b.h5ad", "B", [[8, 9], [0, 10]], ["G2", "G3"])
    reads = []
    original_reader = merge_shards.read_h5ad_rows

    def observed_reader(path, matrix_key, rows, **kwargs):
        result = original_reader(path, matrix_key, rows, **kwargs)
        reads.append((Path(path).name, rows.tolist(), result.nnz, kwargs))
        return result

    monkeypatch.setattr(merge_shards, "read_h5ad_rows", observed_reader)
    output = tmp_path / "master.h5ad"
    report = merge_h5ad_shards([a, b], output, tmp_path / "metadata", chunk_rows=1024, max_chunk_nnz=4)
    result = anndata.read_h5ad(output)
    assert result.obs_names.tolist() == ["A:C0", "A:C1", "A:C2", "A:C3", "B:C0", "B:C1"]
    assert result.var_names.tolist() == ["G0", "G1", "G2", "G3"]
    np.testing.assert_array_equal(result.X.toarray(), [
        [1, 0, 2, 0], [3, 4, 5, 0], [0, 0, 0, 0], [6, 0, 7, 0],
        [0, 0, 8, 9], [0, 0, 0, 10]])
    assert report["shape"] == [6, 4] and report["raw_count_sum"] == 55 and report["nnz"] == 10
    assert [(name, rows) for name, rows, _, _ in reads] == [
        ("a.h5ad", [0]), ("a.h5ad", [1, 2]), ("a.h5ad", [3]), ("b.h5ad", [0, 1])]
    assert all(nnz <= 4 and len(rows) <= 1024 for _, rows, nnz, _ in reads)
    assert all(options["max_read_nnz"] == 4 for _, _, _, options in reads)


def test_individual_row_over_nnz_budget_is_explicit_and_never_published(tmp_path):
    path = make_shard(tmp_path / "a.h5ad", "A", [[1, 2, 3]], ["G0", "G1", "G2"])
    output = tmp_path / "master.h5ad"
    with pytest.raises(ValueError, match="one CSR row at index 0.*max_chunk_nnz=2"):
        merge_h5ad_shards([path], output, tmp_path / "metadata", max_chunk_nnz=2)
    assert not output.exists()
    source = anndata.read_h5ad(path)
    np.testing.assert_array_equal(source.X.toarray(), [[1, 2, 3]])
