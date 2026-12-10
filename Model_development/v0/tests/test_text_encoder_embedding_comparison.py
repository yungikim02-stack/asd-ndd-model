"""Synthetic checks for paired geometry, donor exclusion, and row alignment."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_text_encoder_embeddings as comparison


def panel_frame():
    # Query rows are contained in the full reference panel, as in the existing
    # 16,000-reference/4,000-query artifact.  Repeat donors across libraries.
    return pd.DataFrame({
        "master_row": [0, 1, 2, 3, 4, 5],
        "donor_id": ["test-person", "test-person", "train-a", "train-b", "test-b", "train-zero"],
        "broad_cell_type": ["Exc", "Exc", "Ast", "Exc", "Exc", "Ast"],
        "class_label": ["Case", "Case", "Control", "Case", "Case", "Control"],
        "model_split": ["test", "test", "train", "train", "test", "train"],
        "is_query": [True, False, False, True, False, False],
    })


def vectors():
    return np.array([[1, 0], [1, 0], [.98, .02], [0, 1], [.99, .01], [0, 0]], dtype=np.float32)


def test_full_reference_reuses_original_query_subset_and_excludes_same_donor():
    panel = panel_frame()
    detail, zeros = comparison.query_metrics(panel, vectors(), arm="langcell", representation="E2", k_values=(1, 2), block_size=1)
    query = detail[(detail.scope == "all_query_all_reference") & (detail.master_row == 0)]
    assert query.available_cross_donor_neighbors.unique().tolist() == [3]
    # Both same-person rows, including the query itself, must be excluded.
    assert query.loc[query.k.eq(1), "cell_type_purity"].item() == 1
    assert query.loc[query.k.eq(2), "cell_type_purity"].item() == .5
    assert query.loc[query.k.eq(1), "diagnosis_purity"].item() == 1
    assert zeros.loc[zeros.scope.eq("all_query_all_reference"), "reference_cells"].item() == 6
    assert zeros.loc[zeros.scope.eq("all_query_all_reference"), "zero_reference_vectors"].item() == 1
    assert detail[detail.scope.eq("test_query_all_reference")].master_row.unique().tolist() == [0]


def test_strict_heldout_queries_use_only_training_references():
    panel = panel_frame()
    detail, zeros = comparison.query_metrics(panel, vectors(), arm="biobert", representation="E1", k_values=(1, 3))
    strict = detail[detail.scope.eq("test_query_train_reference")]
    assert strict.model_split.unique().tolist() == ["test"]
    assert strict.reference_cells.unique().tolist() == [3]
    assert strict.available_cross_donor_neighbors.unique().tolist() == [2]
    assert strict.loc[strict.k.eq(1), "cell_type_purity"].item() == 0
    assert strict.loc[strict.k.eq(1), "diagnosis_purity"].item() == 0
    assert strict.loc[strict.k.eq(3), "status"].item() == "insufficient_cross_donor_candidates"
    assert np.isnan(strict.loc[strict.k.eq(3), "cell_type_purity"].item())


def test_zero_queries_and_empty_train_reference_remain_unevaluated():
    panel = panel_frame()
    panel["model_split"] = "test"
    values = np.zeros((len(panel), 2), dtype=np.float32)
    detail, zeros = comparison.query_metrics(panel, values, arm="word2vec", representation="E1", k_values=(1,))
    assert detail.status.eq("zero_query_vector").all()
    assert detail.available_cross_donor_neighbors.eq(0).all()
    assert detail.cell_type_purity.isna().all()
    assert zeros.loc[zeros.scope.eq("test_query_train_reference"), "reference_cells"].item() == 0
    summary = comparison.summarize_queries(detail)
    assert summary.evaluated_query_cells.eq(0).all()
    assert summary.donor_macro_cell_type_purity.isna().all()


def test_macro_means_distinguish_cells_donors_and_cell_types():
    detail = pd.DataFrame({"arm": ["a"] * 4, "representation": ["E1"] * 4,
        "scope": ["all"] * 4, "k": [10] * 4, "donor_id": ["a", "a", "a", "b"],
        "broad_cell_type": ["Exc", "Exc", "Ast", "Ast"], "status": ["evaluated"] * 4,
        "query_zero_vector": [False] * 4, "cell_type_purity": [1., 1., 0., 0.],
        "diagnosis_purity": [1., 1., 0., 0.]})
    result = comparison.summarize_queries(detail).iloc[0]
    assert result.cell_mean_cell_type_purity == .5
    assert result.donor_macro_cell_type_purity == pytest.approx(1 / 3)
    assert result.cell_type_macro_cell_type_purity == .5
    assert result.cell_type_donor_macro_cell_type_purity == .5
    assert result.evaluated_donors == 2


def test_sample_array_preserves_arbitrary_panel_order_and_does_not_change_source(tmp_path):
    data = np.arange(100 * 7, dtype=np.float32).reshape(100, 7)
    source = tmp_path / "full.npy"
    np.save(source, data)
    original = source.read_bytes()
    rows = np.array([73, 2, 99, 0, 40])
    actual = comparison.sample_array(source, rows, expected_full_cells=100, batch_rows=2)
    np.testing.assert_array_equal(actual, data[rows])
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="row count"):
        comparison.sample_array(source, rows, expected_full_cells=101)


def test_panel_alignment_matches_master_rows_not_dataframe_positions(tmp_path):
    metadata = panel_frame().drop(columns="is_query")
    metadata["cell_id"] = [f"cell{i}" for i in range(len(metadata))]
    path = tmp_path / "metadata.tsv.gz"
    metadata.to_csv(path, sep="\t", index=False)
    panel = metadata.iloc[[4, 0, 3]].copy()
    panel["is_query"] = [False, True, True]
    facts = comparison.validate_panel_alignment(panel, path, expected_full_cells=6, chunk_rows=2)
    assert facts["sampled_rows_verified"] == 3
    assert facts["all_panel_rows_verified"]
    changed = panel.copy()
    changed.iloc[0, changed.columns.get_loc("donor_id")] = "wrong-person"
    with pytest.raises(ValueError, match="alignment mismatch in donor_id"):
        comparison.validate_panel_alignment(changed, path, expected_full_cells=6, chunk_rows=2)


def test_panel_boolean_validation_and_duplicate_master_rows(tmp_path):
    path = tmp_path / "panel.tsv.gz"
    panel = panel_frame()
    panel.to_csv(path, sep="\t", index=False)
    loaded = comparison.load_panel(path, expected_cells=6, expected_queries=2)
    assert loaded.is_query.dtype == bool and loaded.is_query.sum() == 2
    panel["is_query"] = panel.is_query.astype(object)
    panel.loc[0, "is_query"] = "maybe"
    panel.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="explicit boolean"):
        comparison.load_panel(path, expected_cells=6, expected_queries=2)
    panel = panel_frame()
    panel.loc[1, "master_row"] = 0
    panel.to_csv(path, sep="\t", index=False)
    with pytest.raises(ValueError, match="must be unique"):
        comparison.load_panel(path, expected_cells=6, expected_queries=2)


def test_nonfinite_sample_and_query_vectors_rejected(tmp_path):
    path = tmp_path / "bad.npy"
    values = vectors()
    values[0, 0] = np.inf
    np.save(path, values)
    with pytest.raises(ValueError, match="nonfinite"):
        comparison.sample_array(path, np.array([0, 2]))
    with pytest.raises(ValueError, match="finite sampled"):
        comparison.query_metrics(panel_frame(), values, arm="a", representation="E1")


def test_umap_handles_zero_and_constant_representations_without_fabricated_geometry():
    points, status, facts = comparison.umap_coordinates(np.zeros((5, 3), dtype=np.float32))
    assert np.isnan(points).all() and set(status) == {"zero_vector"}
    assert facts["fitted_cells"] == 0
    points, status, facts = comparison.umap_coordinates(np.ones((5, 3), dtype=np.float32))
    assert np.isnan(points).all() and set(status) == {"constant_nonzero_representation"}
    assert facts["fitted_cells"] == 0
    points, status, facts = comparison.umap_coordinates(np.arange(1, 6, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32))
    assert np.isnan(points).all() and set(status) == {"constant_nonzero_representation"}
