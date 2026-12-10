"""Numeric agreement, paired donor units, and saved-prediction report integrity."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import compare_text_encoder_scores as module


def test_weighted_auc_pair_kernel_matches_sklearn_with_ties_and_multiplicities():
    rng = np.random.default_rng(72)
    truth = np.repeat([0, 1], 15)
    scores = rng.integers(0, 5, size=len(truth)).astype(float)
    weights = module.stratified_donor_weights(truth, repeats=71, seed=3)
    actual = module.weighted_kernel_auc(weights, *module.binary_auc_kernel(truth, scores))
    expected = [roc_auc_score(truth, scores, sample_weight=weight) for weight in weights]
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
    fractional = rng.uniform(.01, 2, size=len(truth))
    np.testing.assert_allclose(module.weighted_kernel_auc(fractional, *module.binary_auc_kernel(truth, scores)),
                               [roc_auc_score(truth, scores, sample_weight=fractional)], atol=1e-14)
    for values, expected_auc in [(truth, 1), (-truth, 0), (np.ones(len(truth)), .5)]:
        np.testing.assert_allclose(module.weighted_kernel_auc(weights, *module.binary_auc_kernel(truth, values)), expected_auc)


def test_auc_rejects_nonfinite_scores_and_missing_weighted_classes():
    with pytest.raises(ValueError, match='finite matching scores'):
        module.binary_auc_kernel([0, 1], [0, np.nan])
    with pytest.raises(ValueError, match='positive and negative donors'):
        module.binary_auc_kernel([1, 1], [.2, .4])
    with pytest.raises(ValueError, match='positive and negative donor mass'):
        module.weighted_kernel_auc([1, 0], *module.binary_auc_kernel([0, 1], [.2, .4]))


def test_stratified_donor_weights_are_reproducible_and_preserve_every_class():
    truth = np.repeat(np.arange(4), [2, 4, 8, 15])
    a = module.stratified_donor_weights(truth, repeats=100, seed=20261130)
    b = module.stratified_donor_weights(truth, repeats=100, seed=20261130)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, module.stratified_donor_weights(truth, repeats=100, seed=20261131))
    for label in np.unique(truth):
        np.testing.assert_array_equal(a[:, truth == label].sum(axis=1), np.sum(truth == label))
    np.testing.assert_array_equal(a.sum(axis=1), len(truth))


def test_weighted_classification_and_all_auc_endpoints_match_sklearn():
    rng = np.random.default_rng(18)
    truth = np.repeat(np.arange(4), [5, 7, 6, 9])
    probabilities = rng.dirichlet(np.ones(4), size=len(truth))
    # Include exact probability ties to exercise the disease-Control kernels.
    probabilities[:3] = [.4, .2, .2, .2]
    weights = module.stratified_donor_weights(truth, repeats=30, seed=20261130)
    actual = module.bootstrap_score_metrics(truth, probabilities, weights)
    for index, weight in enumerate(weights):
        predicted = probabilities.argmax(axis=1)
        assert np.isclose(actual['balanced_accuracy'][index], balanced_accuracy_score(truth, predicted, sample_weight=weight))
        assert np.isclose(actual['macro_f1'][index], f1_score(truth, predicted, average='macro', sample_weight=weight, zero_division=0))
        expected_macro = roc_auc_score(truth, probabilities, multi_class='ovr', average='macro', sample_weight=weight)
        assert np.isclose(actual['macro_OVR_AUROC'][index], expected_macro)
        for label in range(1, 4):
            chosen = np.isin(truth, [0, label])
            scores = probabilities[chosen, label] / (probabilities[chosen, label] + probabilities[chosen, 0])
            expected_auc = roc_auc_score(truth[chosen] == label, scores, sample_weight=weight[chosen])
            assert np.isclose(actual[f'disease_control_{label}'][index], expected_auc)
    # Repeated donor weights have exactly the same meaning as expanded rows.
    expanded = np.repeat(np.arange(len(truth)), weights[0])
    assert np.isclose(actual['macro_f1'][0], f1_score(truth[expanded], probabilities[expanded].argmax(axis=1), average='macro', zero_division=0))


def test_exact_mcnemar_tests_donor_correctness_and_BH_has_two_contrasts():
    truth = np.zeros(10, dtype=int)
    baseline = np.tile([.1, .9], (10, 1)); baseline[:8] = [.9, .1]
    candidate = np.tile([.1, .9], (10, 1)); candidate[[0, 8]] = [.9, .1]
    result = module.paired_correctness(truth, baseline, candidate)
    assert result['baseline_only_correct'] == 7
    assert result['candidate_only_correct'] == 1
    assert result['both_correct'] == result['both_incorrect'] == 1
    assert result['p_exact_McNemar'] == .0703125
    same = module.paired_correctness(truth, baseline, baseline)
    assert same['p_exact_McNemar'] == 1 and same['discordant_donors'] == 0
    np.testing.assert_allclose(module.benjamini_hochberg([result['p_exact_McNemar'], same['p_exact_McNemar']]), [.140625, 1])


def test_alignment_restores_original_donors_and_rejects_target_changes():
    table = pd.DataFrame({'donor_id': ['d1', 'd2', 'd3'], 'class_index': [0, 1, 0],
                          'probability_0': [.6, .2, .8], 'probability_1': [.4, .8, .2]})
    actual = module.aligned_probabilities(table.iloc[::-1], table.donor_id, table.class_index, classes=2)
    np.testing.assert_array_equal(actual, table[['probability_0', 'probability_1']])
    with pytest.raises(ValueError, match='targets'):
        module.aligned_probabilities(table.assign(class_index=0), table.donor_id, table.class_index, classes=2)
    with pytest.raises(ValueError, match='exactly one row'):
        module.aligned_probabilities(table.assign(donor_id='same'), table.donor_id, table.class_index, classes=2)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def synthetic_completed_experiment(root):
    report = root / 'reports/text_encoder_ablation_20261130'
    output = root / 'results/text_encoder_ablation_20261130'
    prepared = root / 'results/prepared_20261126'
    config = {'report': str(report), 'output': str(output), 'original_prepared': str(prepared),
              'arms': list(module.ARMS), 'seeds': [20261126, 20261127, 20261128],
              'primary_seed': 20261126, 'report_bootstraps': 199, 'report_bootstrap_seed': 20261130}
    config_path = root / 'configs/text_encoder_ablation_20261130.json'; write_json(config_path, config)
    protocol = {'text_encoder_protocol_sha256': module.sha(config_path), 'schema_version': 3}
    write_json(output / 'protocol_identity.json', protocol)
    execution_binding = hashlib.sha256(json.dumps(protocol, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    classes = {'Control' if label == 0 else f'Diagnosis{label}': label for label in range(14)}
    write_json(prepared / 'preparation_manifest.json', {'class_to_index': classes})
    truth = np.repeat(np.arange(14), [74, 4, 2, 46, 6, 7, 3, 4, 3, 2, 6, 10, 2, 16])
    assert len(truth) == 185
    donor_ids = [f'donor-{index:03}' for index in range(len(truth))]
    rng = np.random.default_rng(187)
    metrics = []; pairwise = []; run_hashes = {}
    for name in module.ARMS:
        for seed in config['seeds']:
            p = rng.dirichlet(np.ones(14), size=len(truth))
            p += np.eye(14)[truth] * rng.uniform(0, .25, size=(len(truth), 1))
            p /= p.sum(axis=1, keepdims=True)
            frame = pd.DataFrame(p, columns=[f'probability_{index}' for index in range(14)])
            frame.insert(0, 'donor_id', donor_ids); frame['class_index'] = truth
            folder = output / name / f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
            prediction_path = folder / 'test_donor_predictions.tsv'
            frame.iloc[::-1].to_csv(prediction_path, sep='\t', index=False)  # enforce alignment in report
            run = {'complete': True, 'variant': name, 'seed': seed,
                   'output_files': {'test_donor_predictions.tsv': {'sha256': module.sha(prediction_path)}}}
            write_json(folder / 'run_manifest.json', run)
            run_hashes[f'{name}/seed_{seed}'] = module.sha(folder / 'run_manifest.json')
            predicted = p.argmax(axis=1)
            matrix_control_recall = np.mean(predicted[truth == 0] == 0)
            metrics.append({'variant': name, 'seed': seed, 'balanced_accuracy': balanced_accuracy_score(truth, predicted),
                'macro_f1': f1_score(truth, predicted, average='macro', zero_division=0),
                'macro_OVR_AUROC': np.mean([roc_auc_score(truth == label, p[:, label]) for label in range(14)]),
                'control_recall': matrix_control_recall})
            for label in range(1, 14):
                selected = np.isin(truth, [0, label])
                scores = p[selected, label] / (p[selected, label] + p[selected, 0])
                pairwise.append({'variant': name, 'seed': seed, 'disease_class_index': label,
                                 'AUROC_conditional': roc_auc_score(truth[selected] == label, scores)})
            if name == 'biobert' and seed == config['primary_seed']:
                original = root / 'results/disease_20261126/seed_20261126/test_donor_predictions.tsv'
                original.parent.mkdir(parents=True, exist_ok=True)
                frame.to_csv(original, sep='\t', index=False)
    report.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(report / 'text_encoder_metrics.tsv', sep='\t', index=False)
    pd.DataFrame(pairwise).to_csv(report / 'disease_vs_control_auc.tsv', sep='\t', index=False)
    core = {'complete': True, 'runs_completed': 9, 'execution_binding': execution_binding,
            'tables_sha256': {name: module.sha(report / name) for name in ('text_encoder_metrics.tsv', 'disease_vs_control_auc.tsv')},
            'run_manifest_sha256': run_hashes}
    write_json(report / 'metrics_manifest.json', core)
    return config_path, report, output


def test_complete_saved_prediction_report_has_verified_tables_CIs_and_figures(tmp_path):
    config, report, output = synthetic_completed_experiment(tmp_path)
    result = module.render(tmp_path, config)
    assert result['complete'] and result['test_donors'] == 185
    assert result['bootstrap']['all_arms_and_endpoints_share_weights']
    assert not result['bootstrap']['training_uncertainty_included']
    assert result['formal_test']['not_an_AUROC_difference_test']
    assert result['post_hoc_analysis'] and not result['new_confirmatory_test_cohort']
    ci = pd.read_csv(report / 'paired_donor_bootstrap.tsv', sep='\t')
    assert len(ci) == 32
    assert np.isfinite(ci[['difference', 'ci_lower_95', 'ci_upper_95']]).all().all()
    assert (ci.ci_lower_95 <= ci.ci_upper_95).all()
    assert len(pd.read_csv(report / 'primary_per_class_metrics.tsv', sep='\t')) == 42
    assert len(pd.read_csv(report / 'primary_confusion_matrices.tsv', sep='\t')) == 588
    assert len(list((report / 'figures').glob('*.png'))) == len(list((report / 'figures').glob('*.pdf'))) == 4
    for name, checksum in result['output_files_sha256'].items():
        assert module.sha(report / name) == checksum
    # Source predictions are evidence, never silently regenerated or adopted.
    stale = output / 'langcell/seed_20261126/test_donor_predictions.tsv'
    stale.write_text(stale.read_text() + '\n')
    with pytest.raises(ValueError, match='predictions changed'):
        module.render(tmp_path, config)
