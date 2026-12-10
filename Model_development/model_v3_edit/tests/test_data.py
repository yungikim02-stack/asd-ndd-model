import numpy as np
import pandas as pd
import pytest

from v3_edit.data import (build_metadata, normalize_corrected_expression,
                          validate_reference_metadata)


def test_saved_log_expression_is_normalized_without_a_second_log():
    original = np.array([[0., 2., 6.], [1., 0., 3.]], dtype=np.float32)
    result = normalize_corrected_expression(original)
    np.testing.assert_allclose(result, [[0., .25, .75], [.25, 0., .75]], atol=1e-7)
    assert result.dtype == np.float32
    assert not np.allclose(result, np.log1p(original) / np.log1p(original).sum(1, keepdims=True))
    np.testing.assert_array_equal(original, [[0., 2., 6.], [1., 0., 3.]])


@pytest.mark.parametrize('bad', [[[0., 0.]], [[-1., 2.]], [[np.nan, 1.]], [[np.inf, 1.]]])
def test_invalid_expression_rows_fail_instead_of_being_silently_repaired(bad):
    with pytest.raises(ValueError):
        normalize_corrected_expression(np.asarray(bad, dtype=np.float32))


def fixture_metadata():
    return pd.DataFrame({'donor': ['a', 'mix', 'b', 'mix', 'c'],
                         'diagnosis': ['Control', 'ASD', 'ASD', 'Dup15q', 'Dup15q'],
                         'dataset': ['d'] * 5, 'cell_type': ['Pvalb'] * 5,
                         'region': ['PFC'] * 5}, index=['cell0','cell1','cell2','cell3','cell4'])


def test_mixed_donor_exclusion_preserves_source_rows_and_original_folds():
    obs = fixture_metadata()
    split = pd.DataFrame({'donor': ['a','b','c','mix'], 'split': ['test','train','val','train']})
    view, keep = build_metadata(obs, split, ['mix'], ['Control','ASD','Dup15q'])
    assert view.source_row.tolist() == [0,2,4]
    assert view.master_row.tolist() == [0,1,2]
    assert view.cell_id.tolist() == ['cell0','cell2','cell4']
    assert view.model_split.tolist() == ['test','train','val']
    assert view.class_index.tolist() == [0,1,2]
    assert keep.tolist() == [True,False,True,False,True]
    with pytest.raises(ValueError, match='mixed donors'):
        build_metadata(obs, split, [], ['Control','ASD','Dup15q'])


def test_reference_cell_permutation_is_detected_even_when_labels_match():
    obs = fixture_metadata()
    split = pd.DataFrame({'donor': ['a','b','c','mix'], 'split': ['test','train','val','train']})
    view, _ = build_metadata(obs, split, ['mix'], ['Control','ASD','Dup15q'])
    assert all(value == 0 for value in validate_reference_metadata(view, view.copy()).values())
    swapped = view.iloc[[1,0,2]].reset_index(drop=True)
    with pytest.raises(ValueError, match='alignment'):
        validate_reference_metadata(view, swapped)
