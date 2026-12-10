"""Five-condition pairing, report cardinality, and stale-evidence safeguards."""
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
import compare_text_encoder_controls_scores as module

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def synthetic_completed_experiment(root):
    report = root / 'reports/text_encoder_controls_20261130'
    output = root / 'results/text_encoder_controls_20261130'
    prepared = root / 'results/prepared_20261126'
    config = {'report': str(report), 'output': str(output), 'original_prepared': str(prepared),
              'arms': list(module.ARMS), 'seeds': [20261126, 20261127, 20261128],
              'primary_seed': 20261126, 'report_bootstraps': 1999, 'report_bootstrap_seed': 20261130}
    config_path = root / 'configs/text_encoder_controls_20261130.json'; write_json(config_path, config)
    protocol = {'text_encoder_controls_protocol_sha256': module.sha(config_path), 'schema_version': 3}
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
    core = {'complete': True, 'runs_completed': 15, 'execution_binding': execution_binding,
            'tables_sha256': {name: module.sha(report / name) for name in ('text_encoder_metrics.tsv', 'disease_vs_control_auc.tsv')},
            'run_manifest_sha256': run_hashes}
    write_json(report / 'metrics_manifest.json', core)
    return config_path, report, output


def test_five_conditions_share_draws_and_create_64_intervals_and_four_tests(tmp_path, monkeypatch):
    config, report, output = synthetic_completed_experiment(tmp_path)
    bootstrap_ids = []
    original = module.bootstrap_score_metrics
    def capture_weights(labels, probabilities, weights):
        if len(weights) == 1999:
            bootstrap_ids.append((id(weights), module.array_sha(weights)))
        return original(labels, probabilities, weights)
    monkeypatch.setattr(module, 'bootstrap_score_metrics', capture_weights)
    result = module.render(tmp_path, config)
    assert result['complete'] and result['runs_completed'] == 15
    assert result['test_donors'] == 185 and len(result['arms']) == 5
    assert len(bootstrap_ids) == 5 and len(set(bootstrap_ids)) == 1
    assert result['bootstrap']['weights_sha256'] == bootstrap_ids[0][1]
    assert result['bootstrap']['repeats'] == 1999
    assert result['bootstrap']['contrast_count'] == 4
    assert result['bootstrap']['interval_count'] == 64
    assert result['formal_test']['BH_family_size'] == 4
    assert result['formal_test']['not_an_AUROC_difference_test']
    assert not result['bootstrap']['training_uncertainty_included']
    assert not result['bootstrap']['simultaneous_CI']
    assert result['post_hoc_analysis'] and not result['new_confirmatory_test_cohort']
    ci = pd.read_csv(report / 'paired_donor_bootstrap.tsv', sep='\t')
    assert len(ci) == 64
    assert set(ci.variant) == set(module.CONTRASTS)
    assert ci.groupby('variant').size().eq(16).all()
    assert ci.endpoint.value_counts().to_dict() == {'disease_control': 52, 'overall': 12}
    assert np.isfinite(ci[['difference', 'ci_lower_95', 'ci_upper_95']]).all().all()
    assert (ci.ci_lower_95 <= ci.ci_upper_95).all()
    metrics = pd.read_csv(report / 'text_encoder_metrics.tsv', sep='\t').query('seed == 20261126').set_index('variant')
    disease = pd.read_csv(report / 'disease_vs_control_auc.tsv', sep='\t').query('seed == 20261126').set_index(['variant', 'disease_class_index'])
    for row in ci.itertuples():
        if row.endpoint == 'overall':
            expected = metrics.loc[row.variant, row.metric] - metrics.loc['biobert', row.metric]
        else:
            expected = disease.loc[(row.variant, int(row.disease_class_index)), 'AUROC_conditional'] - disease.loc[('biobert', int(row.disease_class_index)), 'AUROC_conditional']
        assert np.isclose(row.difference, expected, atol=1e-13)
    tests = pd.read_csv(report / 'paired_correctness_tests.tsv', sep='\t')
    assert len(tests) == 4 and set(tests.variant) == set(module.CONTRASTS)
    np.testing.assert_allclose(tests.q_BH_four_BioBERT_contrasts,
                               module.benjamini_hochberg(tests.p_exact_McNemar))
    assert len(pd.read_csv(report / 'primary_per_class_metrics.tsv', sep='\t')) == 70
    assert len(pd.read_csv(report / 'primary_confusion_matrices.tsv', sep='\t')) == 980
    assert len(list((report / 'figures').glob('*.png'))) == 4
    assert len(list((report / 'figures').glob('*.pdf'))) == 4
    for name, checksum in result['output_files_sha256'].items():
        assert module.sha(report / name) == checksum
    for name, record in result['input_files'].items():
        assert module.sha(name) == record['sha256']
    assert str(Path(module.kernels.__file__).resolve()) in result['input_files']
    assert str(Path(module.__file__).resolve()) in result['input_files']
    # A changed prediction cannot retain the previous completed report marker.
    stale = output / 'no_text_constant/seed_20261126/test_donor_predictions.tsv'
    stale.write_text(stale.read_text() + '\n')
    with pytest.raises(ValueError, match='predictions changed'):
        module.render(tmp_path, config)
    assert json.loads((report / 'score_comparison_manifest.json').read_text())['complete'] is False


def test_four_way_BH_family_has_expected_monotone_adjustment():
    np.testing.assert_allclose(module.benjamini_hochberg([.01, .04, .03, .8]), [.04, .05333333333333334, .05333333333333334, .8])


def test_missing_control_condition_or_fit_is_rejected_before_plots(tmp_path):
    config, report, output = synthetic_completed_experiment(tmp_path)
    table = pd.read_csv(report / 'text_encoder_metrics.tsv', sep='\t')
    table.iloc[:-1].to_csv(report / 'text_encoder_metrics.tsv', sep='\t', index=False)
    core_path = report / 'metrics_manifest.json'
    core = json.loads(core_path.read_text())
    core['tables_sha256']['text_encoder_metrics.tsv'] = module.sha(report / 'text_encoder_metrics.tsv')
    write_json(core_path, core)
    with pytest.raises(ValueError, match='all fifteen'):
        module.render(tmp_path, config)
    assert not (report / 'figures').exists()


def test_control_prediction_target_reassignment_is_rejected(tmp_path):
    config, report, output = synthetic_completed_experiment(tmp_path)
    folder = output / 'no_text_random/seed_20261127'
    path = folder / 'test_donor_predictions.tsv'
    frame = pd.read_csv(path, sep='\t'); frame.loc[0, 'class_index'] = 0
    frame.to_csv(path, sep='\t', index=False)
    run_path = folder / 'run_manifest.json'; run = json.loads(run_path.read_text())
    run['output_files'][path.name]['sha256'] = module.sha(path); write_json(run_path, run)
    core_path = report / 'metrics_manifest.json'; core = json.loads(core_path.read_text())
    core['run_manifest_sha256']['no_text_random/seed_20261127'] = module.sha(run_path)
    write_json(core_path, core)
    with pytest.raises(ValueError, match='targets'):
        module.render(tmp_path, config)


def test_native_coverage_diagnostic_counts_exact_rows_and_rejects_cache_tampering(tmp_path):
    cache = tmp_path / 'old_assets/word2vec/native_cache'; cache.mkdir(parents=True)
    prior = tmp_path / 'prior'; prior.mkdir()
    nodes = prior / 'nodes.tsv'
    nodes.write_text('gene_id\tdescription_available\nA\tTrue\nB\tFalse\nC\tFalse\nD\tFalse\n')
    features = np.asarray([[0, 2], [1, 0], [1, 0], [0, 1]], dtype=np.float32)
    np.save(cache / 'native_features.npy', features)
    metadata = {'hidden_size': 2, 'checkpoint': {'sha256': 'fixture'}, 'descriptions_sha256': 'fixture',
        'coverage': {name: {'gene_count': count, 'token_coverage': .9, 'unique_token_coverage': .1,
                            'all_oov_gene_count': 0} for name, count in
                     [('all_genes', 4), ('functional_description', 1), ('identifier_only', 3)]}}
    write_json(cache / 'feature_metadata.json', metadata)
    manifest = {'complete': True, 'binding': {'nodes_sha256': module.sha(nodes),
        'gene_order_sha256': hashlib.sha256(json.dumps(['A', 'B', 'C', 'D'], separators=(',', ':')).encode()).hexdigest()},
        'outputs': {name: module.sha(cache / name) for name in ('native_features.npy', 'feature_metadata.json')}}
    write_json(cache / 'manifest.json', manifest)
    config = tmp_path / 'config.json'
    write_json(config, {'adopt_source_assets': 'old_assets', 'output': 'new_results',
                        'source_prior': 'prior', 'same_all_master_genes': 4})
    result = module.write_word2vec_coverage_diagnostic(tmp_path, config)
    assert result['identifier_only_genes'] == 3
    assert result['identifier_only_distinct_native_vectors'] == 2
    assert result['identifier_only_largest_identical_vector_group'] == 2
    table = tmp_path / 'new_results/comparison/word2vec_coverage_diagnostic.tsv'
    assert module.sha(table) == result['table_sha256']
    np.save(cache / 'native_features.npy', features + 1)
    with pytest.raises(ValueError, match='cache output changed'):
        module.write_word2vec_coverage_diagnostic(tmp_path, config)
    assert json.loads((table.parent / 'word2vec_coverage_diagnostic.json').read_text())['complete'] is False
