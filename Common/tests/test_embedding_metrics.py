import numpy as np
import pandas as pd
import pytest
from scipy.stats import energy_distance, wasserstein_distance
from asd_ndd.metrics.distribution import mixture_geometry, distribution_test, sliced_wasserstein_contrasts
from asd_ndd.metrics.resampling import group_contrasts, label_assignments
from asd_ndd.metrics.classification import heldout_classification
from asd_ndd.metrics.neighborhood import knn_purity, batch_asw


def test_multivariate_energy_matches_one_dimensional_reference_and_scale_invariance():
    z = np.array([[0.], [1.], [2.], [5.]])
    _, _, d, _, scale, _ = mixture_geometry(z, [0, 0, 1, 1])
    w = group_contrasts([0, 1])[0]
    expected = energy_distance(z[:2, 0], z[2:, 0]) ** 2 / scale
    assert -w @ d @ w == pytest.approx(expected)
    _, _, d2, _, _, _ = mixture_geometry(100*z+73, [0, 0, 1, 1])
    np.testing.assert_allclose(d, d2, atol=1e-10)


def test_sliced_wasserstein_uses_weighted_group_distributions():
    z = np.array([[0.], [2.], [4.], [5.], [8.]])
    # Unequal cells/group: each of the two control groups has total weight 1/2.
    groups = [np.array([0]), np.array([1, 2]), np.array([3, 4])]
    w = group_contrasts([0, 0, 1])
    result = sliced_wasserstein_contrasts(z, groups, w, 4, np.random.default_rng(5))
    expected = wasserstein_distance(z[:3, 0], z[3:, 0], [.5, .25, .25], [.5, .5])
    assert result[0] == pytest.approx(expected)


def test_group_randomization_is_exact_for_three_vs_three_and_symmetric():
    z = np.arange(12).reshape(6, 2).astype(float)
    rows, _ = distribution_test(z, np.arange(6), [0, 0, 0, 1, 1, 1],
                               permutations=1000, bootstrap=10, projections=4, seed=4)
    for row in rows:
        assert row['exact'] and row['permutations'] == 20
        assert row['p'] >= .1
    labels, exact = label_assignments(np.array([0, 0, 0, 1, 1, 1]), 1000, np.random.default_rng(1))
    assert exact and labels.shape == (20, 6)
    assert (labels.sum(1) == 3).all()


def test_lpo_scores_within_each_pair_and_lodo_collects_one_prediction_per_group():
    z = np.array([[-3.], [-2.], [-1.], [1.], [2.], [3.]])
    y = np.array([0, 0, 0, 1, 1, 1])
    for scheme, splits in [('lpo', 9), ('lodo', 6), ('shared_3fold', 3)]:
        result, prediction = heldout_classification(z, y, list('abcdef'), np.array([0,1,2,0,1,2]), scheme)
        assert result['auroc'] == pytest.approx(1)
        assert result['splits'] == splits
        assert len(prediction) == (18 if scheme == 'lpo' else 6)


def test_knn_rejects_same_donor_neighbors_and_single_batch_is_na():
    # Each donor is internally homogeneous, but the only other donor has type B/A.
    obs = pd.DataFrame({'donor_id': ['x']*20+['y']*20,
                        'cell_type': ['A']*20+['B']*20,
                        'condition': ['control']*40, 'ctx': ['PFC']*40,
                        'batch_capture': ['one']*40, 'batch_sequencing': ['one']*40})
    z = np.vstack([np.tile([1., .1], (20,1)), np.tile([.1, 1.], (20,1))])
    purity, _ = knn_purity(z, obs, 'ctx', reference_cap=20, query_cap=3, ks=[10])
    assert (purity.purity == 0).all()
    batch = batch_asw(z, obs, 'ctx')
    assert (batch.status == 'not_estimable').all() and batch.asw.isna().all()


def test_paired_macro_bootstrap_handles_numeric_ids_and_shared_group_weights():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[2]/'LLM_pilot/scripts/03_comparison/summarize_comparison.py'
    spec=importlib.util.spec_from_file_location('comparison_summary',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    table=pd.DataFrame({'donor_id':list(range(6))*2,'y_true':[0,0,0,1,1,1]*2,
                        'cell_type':['T']*6+['U']*6,'probability':[0,0,0,1,1,1]*2})
    anti=table.assign(probability=1-table.probability)
    result=module.paired_macro_bootstrap({'pca':table,'anti':anti},100,1).set_index('model')
    assert result.loc['pca','native_macro_auc_ci_low']==pytest.approx(1)
    assert result.loc['anti','native_macro_auc_ci_high']==pytest.approx(0)
    assert result.loc['anti','paired_auc_difference_vs_pca_ci_low']==pytest.approx(-1)
