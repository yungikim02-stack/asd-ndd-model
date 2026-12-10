"""Scientific safeguards: identity, donor separation and train-only statistics."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from merged_v0.data import (align_gene_indices, load_prepared, log_cp10k, prepare_data,
                            select_genes, standardize_readouts, validate_metadata)


def test_gene_alignment_is_exact_and_rejects_missing_or_duplicate():
    assert align_gene_indices(["C", "A"], ["A", "B", "C"]).tolist() == [2, 0]
    with pytest.raises(ValueError, match="no exact"):
        align_gene_indices(["missing"], ["A"])
    with pytest.raises(ValueError, match="unique"):
        align_gene_indices(["A", "A"], ["A"])


def test_normalize_full_library_before_selecting_genes():
    raw = sp.csr_matrix([[1., 9.], [2., 18.]])
    normalized = log_cp10k(raw).toarray()
    np.testing.assert_allclose(normalized[0], normalized[1])
    assert normalized[0, 0] == pytest.approx(np.log1p(1000.))
    assert normalized[0, 0] != pytest.approx(np.log1p(10000.))
    with pytest.raises(ValueError, match="positive"):
        log_cp10k(sp.csr_matrix([[0., 0.]]))


def test_train_only_selection_preserves_external_risk_and_source_order():
    ids = ["A", "B", "C", "D"]
    chosen = select_genes(ids, np.ones(4), np.array([100., 50., 0., 80.]),
                          2, protected=["C"], eligible=[True, True, True, False])
    assert chosen.tolist() == [0, 2]
    with pytest.raises(ValueError, match="exceed"):
        select_genes(ids, np.ones(4), np.ones(4), 1, protected=["A", "C"])


def test_readout_scaling_does_not_fit_validation_or_test():
    values = np.array([[1., 3.], [3., 7.], [10000., -10000.]], dtype=np.float32)
    mean, std = standardize_readouts(values, [True, True, False])
    np.testing.assert_allclose(mean, [2., 5.])
    np.testing.assert_allclose(std, [1., 2.])


def _metadata():
    diagnosis = ["Control", "ASD", "Dup15q"] * 3
    split = ["train"] * 3 + ["val"] * 3 + ["test"] * 3
    return pd.DataFrame({"cell_id": [f"cell{i}" for i in range(9)], "donor_id": [f"D{i}" for i in range(9)],
                         "dataset": ["one", "two", "three"] * 3, "broad_cell_type": ["IT", "IT", "Pvalb"] * 3,
                         "coarse_region": ["PFC"] * 9, "model_split": split, "diagnosis": diagnosis,
                         "source_row": np.arange(9)})


def test_metadata_rejects_donor_leakage_and_diagnosis_inconsistency():
    m = _metadata()
    split = pd.DataFrame({"donor": m.donor_id, "split": m.model_split})
    assert len(validate_metadata(m, split)) == 9
    bad = m.copy(); bad.loc[3, "donor_id"] = "D0"
    with pytest.raises(ValueError, match="exactly one"):
        validate_metadata(bad, split)
    bad = m.copy(); bad.loc[0, "model_split"] = "test"
    with pytest.raises(ValueError, match="differs"):
        validate_metadata(bad, split)


def test_prepare_real_h5ad_paths_keep_ids_raw_rna_and_immutable_binding(tmp_path):
    import anndata as ad
    m = _metadata()
    genes = [f"G{i}" for i in range(6)]
    rng = np.random.default_rng(7)
    counts = rng.poisson(3, size=(9, 6)).astype(np.float32)
    counts[:, 0] += 1
    obs = pd.DataFrame({"donor": m.donor_id, "dataset": m.dataset, "cell_type": m.broad_cell_type,
                        "region": m.coarse_region, "diagnosis": m.diagnosis}, index=m.cell_id)
    # Assign by value because metadata's integer index is deliberately different.
    for source, target in (("donor_id", "donor"), ("dataset", "dataset"), ("broad_cell_type", "cell_type"),
                           ("coarse_region", "region"), ("diagnosis", "diagnosis")):
        obs[target] = m[source].to_numpy()
    a = ad.AnnData(sp.csr_matrix(counts), obs=obs,
                   var=pd.DataFrame({"chr": ["1"] * 6}, index=genes))
    a.obsm["X_sysvi"] = np.full((9, 30), np.nan)
    source = tmp_path / "raw.h5ad"; a.write_h5ad(source)
    # Non-source metadata order must be restored by source_row/cell_id, not assumed.
    m = m.iloc[[2, 0, 1, 5, 3, 4, 8, 6, 7]].reset_index(drop=True)
    metadata = tmp_path / "metadata.tsv"; m.to_csv(metadata, sep="\t", index=False)
    split = tmp_path / "split.tsv"
    pd.DataFrame({"donor": m.donor_id, "split": m.model_split}).to_csv(split, sep="\t", index=False)
    canonical = list(reversed(genes))
    nodes = tmp_path / "nodes.tsv"; pd.DataFrame({"gene_id": canonical}).to_csv(nodes, sep="\t", index=False)
    prior = tmp_path / "gene.npy"; np.save(prior, rng.normal(size=(6, 128)).astype(np.float32))
    disease = tmp_path / "disease.npy"; np.save(disease, rng.normal(size=(3, 128)).astype(np.float32))
    disease_table = tmp_path / "disease.tsv"
    pd.DataFrame({"class_index": [1, 2, 3], "class_label": ["Other", "Dup15q", "ASD"]}).to_csv(disease_table, sep="\t", index=False)
    risk = tmp_path / "risk.tsv"
    pd.DataFrame({"ensembl_id": ["G5"], "ASD185_EAGLE": [1], "in_common": [True]}).to_csv(risk, sep="\t", index=False)
    config = dict(source_h5ad=str(source), source_split=str(split), reference_metadata=str(metadata),
                  gene_nodes=str(nodes), prior_gene_embeddings=str(prior), prior_disease_embeddings=str(disease),
                  prior_disease_table=str(disease_table), risk_genes_tsv=str(risk), n_genes=3, prepare_batch_size=2,
                  expected_cells=9, expected_donors=9, expected_source_genes=6,
                  expected_split_donors={"train": 3, "val": 3, "test": 3})
    out = tmp_path / "prepared"
    manifest = prepare_data(config, out, lambda *args, **kwargs: None)
    result = load_prepared(out)
    assert manifest["sysvi_coordinates_used"] is False
    assert manifest["protected_risk_selected"] == 1
    assert result["metadata"].cell_id.tolist() == m.cell_id.tolist()
    assert "G5" in result["genes"].gene_id.tolist()
    np.testing.assert_allclose(result["disease_prior"], np.load(disease)[[2, 1]])
    selected = result["genes"].source_column.to_numpy()
    expected = log_cp10k(sp.csr_matrix(counts)).toarray()[m.source_row.to_numpy()][:, selected]
    np.testing.assert_allclose(result["x"], expected)
    train = result["metadata"].split.eq("train").to_numpy()
    # Saved scaler/readouts are float32; small coordinates magnify rounding.
    np.testing.assert_allclose(np.asarray(result["readout"])[train].mean(0), 0., atol=1e-5)
    assert prepare_data(config, out, lambda *args, **kwargs: None)["binding"] == manifest["binding"]
    with pytest.raises(ValueError, match="bound to different"):
        prepare_data({**config, "n_genes": 4}, out)


def _corrected_fixture(tmp_path):
    import anndata as ad
    m = _metadata()
    genes = [f"G{i}" for i in range(6)]
    obs = pd.DataFrame(index=m.cell_id)
    for source, target in (("donor_id", "donor"), ("dataset", "dataset"), ("broad_cell_type", "cell_type"),
                           ("coarse_region", "region"), ("diagnosis", "diagnosis")):
        obs[target] = m[source].to_numpy()
    raw = ad.AnnData(sp.csr_matrix(np.ones((9, 6), dtype=np.float32)), obs=obs,
                     var=pd.DataFrame({"chr": ["1"] * 6}, index=genes))
    source = tmp_path / "raw.h5ad"; raw.write_h5ad(source)
    # Corrected source may have a different physical row order: match IDs explicitly.
    original_order = np.array([6, 0, 4, 1, 8, 3, 5, 2, 7])
    corrected_source = tmp_path / "hjl_source.h5ad"
    raw[original_order].copy().write_h5ad(corrected_source)
    m = m.iloc[[2, 0, 1, 5, 3, 4, 8, 6, 7]].reset_index(drop=True)
    metadata = tmp_path / "metadata.tsv"; m.to_csv(metadata, sep="\t", index=False)
    split = tmp_path / "split.tsv"
    pd.DataFrame({"donor": m.donor_id, "split": m.model_split}).to_csv(split, sep="\t", index=False)
    nodes = tmp_path / "nodes.tsv"
    pd.DataFrame({"gene_id": list(reversed(genes))}).to_csv(nodes, sep="\t", index=False)
    rng = np.random.default_rng(31)
    prior = tmp_path / "gene.npy"; np.save(prior, rng.normal(size=(6, 128)).astype(np.float32))
    disease = tmp_path / "disease.npy"; np.save(disease, rng.normal(size=(2, 128)).astype(np.float32))
    disease_table = tmp_path / "disease.tsv"
    pd.DataFrame({"class_index": [1, 2], "class_label": ["ASD", "Dup15q"]}).to_csv(disease_table, sep="\t", index=False)
    fixed = ["G4", "G1", "G5"]  # Deliberately not canonical/source sort order.
    gene_file = tmp_path / "genes.txt"; gene_file.write_text("\n".join(fixed) + "\n")
    graph = tmp_path / "graph.npz"; np.savez(graph, genes=np.array(fixed))
    matrix = rng.uniform(.1, 3, size=(9, 3)).astype(np.float32)
    matrix[0, 0] = -2.
    matrix[8] = [900., 1., 2.]  # Must not alter the train scaler.
    corrected = tmp_path / "corrected.npy"; np.save(corrected, matrix[original_order])
    expression_meta = tmp_path / "meta.json"; expression_meta.write_text(json.dumps({"method": "scvi"}))
    config = dict(source_h5ad=str(source), source_split=str(split), reference_metadata=str(metadata),
                  gene_nodes=str(nodes), prior_gene_embeddings=str(prior), prior_disease_embeddings=str(disease),
                  prior_disease_table=str(disease_table), n_genes=3, prepare_batch_size=2,
                  input_expression_mode="hjl_scvi_corrected", corrected_expression_npy=str(corrected),
                  corrected_genes=str(gene_file), corrected_source_h5ad=str(corrected_source),
                  corrected_expression_meta=str(expression_meta), corrected_graph=str(graph),
                  expected_cells=9, expected_donors=9, expected_source_genes=6,
                  expected_split_donors={"train": 3, "val": 3, "test": 3})
    return config, matrix, fixed, original_order


def test_corrected_mode_preserves_original_columns_maps_rows_clips_and_uses_same_branch_input(tmp_path, monkeypatch):
    import merged_v0.data as module
    config, matrix, fixed, original_order = _corrected_fixture(tmp_path)
    def no_raw_reads(*args, **kwargs):
        raise AssertionError("Corrected mode must not construct a raw count reader")
    monkeypatch.setattr(module._RawMatrix, "__init__", no_raw_reads)
    output = tmp_path / "prepared_scvi"
    manifest = prepare_data(config, output, lambda *args, **kwargs: None)
    data = load_prepared(output)
    assert manifest["input_mode"] == "hjl_scvi_corrected"
    assert manifest["readout_genes"] == 3
    assert manifest["source_genes"] == 6
    assert not manifest["gene_selection_recomputed"]
    assert not manifest["raw_rna_used_for_model_input"]
    assert not manifest["corrected_input_audit"]["source_cell_order_matches_current_h5ad"]
    assert manifest["corrected_input_audit"]["negative_values_clipped"] == 1
    assert data["genes"].gene_id.tolist() == fixed
    expected_x = np.maximum(matrix[data["metadata"].source_row.to_numpy()], 0)
    np.testing.assert_array_equal(data["x"], expected_x)
    # No second log1p or CP10k normalization: the supplied numbers remain exact.
    expected_prior = np.load(config["prior_gene_embeddings"])[[1, 4, 0]]
    np.testing.assert_array_equal(data["gene_prior"], expected_prior)
    weights = expected_x / expected_x.sum(1, keepdims=True)
    raw_readout = weights @ expected_prior
    train = data["metadata"].split.eq("train").to_numpy()
    mean, std = standardize_readouts(raw_readout, train)
    np.testing.assert_allclose(data["readout"], (raw_readout - mean) / std, rtol=2e-5, atol=2e-5)
    row_by_original_id = {int(source): i for i, source in enumerate(original_order)}
    assert data["metadata"].corrected_source_row.tolist() == [row_by_original_id[int(i)] for i in data["metadata"].source_row]


def test_corrected_mode_rejects_unproven_column_order(tmp_path):
    config, *_ = _corrected_fixture(tmp_path)
    np.savez(config["corrected_graph"], genes=np.array(["G1", "G4", "G5"]))
    with pytest.raises(ValueError, match="gene order"):
        prepare_data(config, tmp_path / "bad_order", lambda *args, **kwargs: None)


def test_corrected_mode_rejects_cache_reuse_after_source_change(tmp_path):
    config, *_ = _corrected_fixture(tmp_path)
    output = tmp_path / "prepared_scvi"
    prepare_data(config, output, lambda *args, **kwargs: None)
    before = np.asarray(load_prepared(output)["x"]).copy()
    changed = np.load(config["corrected_expression_npy"]).copy()
    changed[0, 0] += 1
    np.save(config["corrected_expression_npy"], changed)
    with pytest.raises(ValueError, match="bound to different"):
        prepare_data(config, output, lambda *args, **kwargs: None)
    np.testing.assert_array_equal(load_prepared(output)["x"], before)
