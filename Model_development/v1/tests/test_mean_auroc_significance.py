"""Statistical estimand/pairing checks independent of actual donor predictions."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('v1_mean_auc_validation_tested', ROOT / 'scripts/03_02_validate_auroc_significance.py')
module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


def predictions(seed=123):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(3), [5, 6, 4])
    a = rng.integers(1, 6, size=(3, len(labels), 3)).astype(float)
    b = rng.integers(1, 6, size=(3, len(labels), 3)).astype(float)
    a /= a.sum(axis=2, keepdims=True); b /= b.sum(axis=2, keepdims=True)
    return labels, a, b


def test_paired_seed_mean_bootstrap_matches_explicit_weighted_macro_auc():
    labels, a, b = predictions()
    kernels = module.load_kernels()
    weights = kernels.stratified_donor_weights(labels, repeats=11, seed=44)
    actual = module.bootstrap_mean_difference(labels, a, b, weights, kernels)
    expected = []
    for w in weights:
        expected.append(np.mean([roc_auc_score(labels, x, multi_class='ovr', average='macro', sample_weight=w)
                                 - roc_auc_score(labels, y, multi_class='ovr', average='macro', sample_weight=w)
                                 for x, y in zip(a, b)]))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-16)
    for c in np.unique(labels):
        assert np.all(weights[:, labels == c].sum(axis=1) == np.sum(labels == c))


def test_donor_swap_coefficient_matches_explicit_entire_vector_swap_including_ties():
    labels, a, b = predictions()
    coefficients = module.swap_coefficients(labels, a, b)
    rng = np.random.default_rng(8)
    signs = np.vstack([np.ones(len(labels)), -np.ones(len(labels)),
                       rng.choice([-1, 1], size=(29, len(labels)))])
    for row in signs:
        choose = row[None, :, None] > 0
        swapped_a = np.where(choose, a, b); swapped_b = np.where(choose, b, a)
        actual = (module.seed_macro_auc(labels, swapped_a) - module.seed_macro_auc(labels, swapped_b)).mean()
        np.testing.assert_allclose(row @ coefficients, actual, rtol=0, atol=3e-16)


def test_identical_models_have_zero_differences_for_every_resample_and_swap():
    labels, a, _ = predictions()
    kernels = module.load_kernels()
    weights = kernels.stratified_donor_weights(labels, repeats=23, seed=7)
    assert np.all(module.bootstrap_mean_difference(labels, a, a, weights, kernels) == 0)
    assert np.all(module.swap_coefficients(labels, a, a) == 0)


def test_seed_mean_estimand_is_not_ensemble_auc():
    labels, a, _ = predictions(77)
    mean_auc = module.seed_macro_auc(labels, a).mean()
    ensemble_auc = roc_auc_score(labels, a.mean(axis=0), multi_class='ovr', average='macro')
    assert not np.isclose(mean_auc, ensemble_auc)


def test_aligns_rows_and_rejects_duplicate_or_changed_donor_targets():
    labels, a, _ = predictions()
    donors = [f'fixture_{i:03d}' for i in range(len(labels))]
    frame = pd.DataFrame({'donor_id': donors, 'class_index': labels,
                          **{f'probability_{c}': a[0, :, c] for c in range(3)}})
    shuffled = frame.sample(frac=1, random_state=11)
    _, y, p = module.align_table(shuffled, donors, labels, classes=3)
    np.testing.assert_array_equal(y, labels); np.testing.assert_array_equal(p, a[0])
    broken = shuffled.copy(); broken.iloc[0, broken.columns.get_loc('class_index')] = 1 - int(broken.iloc[0].class_index == 1)
    with pytest.raises(ValueError, match='donor diagnosis'):
        module.align_table(broken, donors, labels, classes=3)
    duplicated = pd.concat([frame.iloc[:1], frame])
    with pytest.raises(ValueError, match='unique donor'):
        module.align_table(duplicated, donors, labels, classes=3)


def test_probability_and_pair_shape_guards():
    labels, a, b = predictions()
    frame = pd.DataFrame({'donor_id': [str(i) for i in range(len(labels))], 'class_index': labels,
                          **{f'probability_{c}': a[0, :, c] for c in range(3)}})
    frame.loc[0, 'probability_0'] += .1
    with pytest.raises(ValueError, match='normalized'):
        module.align_table(frame, classes=3)
    with pytest.raises(ValueError, match='matching'):
        module.swap_coefficients(labels, a[:2], b)


def test_holm_and_bh_preserve_order_and_use_only_two_prespecified_contrasts():
    holm, bh = module.adjust_pvalues([.08, .01])
    np.testing.assert_allclose(holm, [.08, .02])
    np.testing.assert_allclose(bh, [.08, .02])
    with pytest.raises(ValueError, match='valid p'):
        module.adjust_pvalues([-.1, .5])
