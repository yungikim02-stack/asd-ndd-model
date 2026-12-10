"""Matched-donor/report audits for the original full-master v3→v5 comparison."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v5_attribute_report', ROOT / 'scripts/03_01_compare_attribute_repair.py')
reporter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reporter
spec.loader.exec_module(reporter)


def fixture_predictions(tmp_path, monkeypatch):
    v0, v1, v3, root = (tmp_path / name for name in ('v0', 'v1', 'v3', 'v5'))
    prepared = v0 / 'results/prepared_20261126'; prepared.mkdir(parents=True)
    classes = {'Control': 0, **{f'Disease_{i}': i for i in range(1, 14)}}
    (prepared / 'preparation_manifest.json').write_text(json.dumps({'class_to_index': classes}))
    monkeypatch.setattr(reporter, 'V0', v0); monkeypatch.setattr(reporter, 'V1', v1)
    monkeypatch.setattr(reporter, 'V3', v3)
    output = root / 'results' / reporter.NAME; output.mkdir(parents=True)
    reference = v3 / 'results/no_gnn_prior_20261201/no_gnn'; reference.mkdir(parents=True)
    config = root / 'configs'; config.mkdir()
    (config / f'{reporter.NAME}.json').write_text(json.dumps({'baseline_reference': str(reference)}))
    (output / 'training_manifest.json').write_text(json.dumps({'complete': True,
        'runs_completed': 3, 'arms': ['attribute_repair'], 'seeds': list(reporter.SEEDS),
        'execution_binding': 'synthetic_fixture_only'}))
    labels = np.arange(185) % 14
    values = np.full((185, 14), .01); values[np.arange(185), labels] = .87
    table = pd.DataFrame({'donor_id': [f'fixture_{i:03d}' for i in range(185)], 'class_index': labels})
    for label in range(14): table[f'probability_{label}'] = values[:, label]
    for index, arm in enumerate(reporter.ARMS):
        for seed in reporter.SEEDS:
            folder = reporter.run_folder(root, arm, seed); folder.mkdir(parents=True)
            shuffled = table.sample(frac=1, random_state=seed + index)
            shuffled.to_csv(folder / 'test_donor_predictions.tsv', sep='\t', index=False)
            metric = reporter.training.classification_metrics(shuffled, 14)
            (folder / 'evaluation.json').write_text(json.dumps({'splits': {'test': metric}}))
            (folder / 'run_manifest.json').write_text(json.dumps({'complete': True,
                'seed': seed, 'updates_completed': 2580, 'best_update': 258,
                'all_master_cells_in_readout': 20610023, 'execution_binding': 'synthetic_fixture_only',
                'true_name_attribute_pairs': True, 'invalid_attributes_excluded': True,
                'canonical_prior_from_name': True, 'reconstruction_loss_removed': True,
                'source_data_modified': False}))
            (folder / 'best_model.pt').write_bytes(b'synthetic checksum fixture only')
    monkeypatch.setattr(reporter, 'figures', lambda *args: None)
    return root


def fixture_coverage(root, monkeypatch):
    monkeypatch.setattr(reporter, 'GENES', 4)
    old = reporter.V0 / 'assets/full_master_prior_20261126'; old.mkdir(parents=True)
    pd.DataFrame({'gene_id': ['g0', 'g1', 'g2', 'g3'],
        'description_available': [True, False, False, False]}).to_csv(old / 'nodes.tsv', sep='\t', index=False)
    old_disease = reporter.V1 / 'assets/disease_prior_20261201'; old_disease.mkdir(parents=True)
    pd.DataFrame([{'class_label': f'Disease_{i}', 'name': f'Name {i}',
        'description': f'Definition {i}' if i < 13 else 'Disease_13'} for i in range(1, 14)]).to_csv(
        old_disease / 'disease_nodes.tsv', sep='\t', index=False)
    assets = root / 'assets' / reporter.NAME; assets.mkdir(parents=True)
    rows = [{'node_id': f'g{i}', 'node_type': 'gene', 'attribute_available': i < 2,
        'has_GG': i in [0, 2], 'has_DG': False} for i in range(4)]
    rows += [{'node_id': f'DISEASE::Disease_{i}', 'node_type': 'disease',
        'attribute_available': True, 'has_GG': False, 'has_DG': i < 13} for i in range(1, 14)]
    pd.DataFrame(rows).to_csv(assets / 'node_audit.tsv', sep='\t', index=False)


def test_same_predictions_align_and_produce_zero_paired_difference_without_writing_v3(tmp_path, monkeypatch):
    root = fixture_predictions(tmp_path, monkeypatch)
    baseline = reporter.run_folder(root, 'v3_reference')
    before = {str(p): reporter.sha(p) for p in baseline.rglob('*') if p.is_file()}
    metrics, disease, intervals, correctness = reporter.score_tables(root)
    assert len(metrics) == 6
    assert metrics.groupby('variant').size().to_dict() == {'attribute_repair': 3, 'v3_reference': 3}
    assert metrics[['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall', 'accuracy']].eq(1).all().all()
    assert disease.AUROC_conditional.eq(1).all()
    assert intervals[['difference', 'ci_lower_95', 'ci_upper_95']].eq(0).all().all()
    assert correctness.p_exact_McNemar.iloc[0] == correctness.q_BH_one_predefined_contrast.iloc[0] == 1
    assert before == {str(p): reporter.sha(p) for p in baseline.rglob('*') if p.is_file()}


@pytest.mark.parametrize('field,value', [('complete', False), ('runs_completed', 2),
    ('runs_completed', 9), ('arms', ['other']), ('seeds', [20261126])])
def test_wrong_or_incomplete_grid_cannot_publish(tmp_path, monkeypatch, field, value):
    root = fixture_predictions(tmp_path, monkeypatch)
    path = root / 'results' / reporter.NAME / 'training_manifest.json'
    manifest = reporter.read(path); manifest[field] = value; path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='all three'): reporter.verify_runs(root)


@pytest.mark.parametrize('field,value', [('updates_completed', 2579), ('all_master_cells_in_readout', 20000),
    ('execution_binding', 'changed'), ('true_name_attribute_pairs', False),
    ('invalid_attributes_excluded', False), ('canonical_prior_from_name', False),
    ('reconstruction_loss_removed', False), ('source_data_modified', True)])
def test_wrong_v5_protocol_is_rejected(tmp_path, monkeypatch, field, value):
    root = fixture_predictions(tmp_path, monkeypatch)
    path = reporter.run_folder(root, 'attribute_repair', 20261127) / 'run_manifest.json'
    record = reporter.read(path); record[field] = value; path.write_text(json.dumps(record))
    with pytest.raises(ValueError): reporter.verify_runs(root)


def test_donor_labels_cannot_change_between_models(tmp_path, monkeypatch):
    root = fixture_predictions(tmp_path, monkeypatch)
    path = reporter.run_folder(root, 'attribute_repair', reporter.SEEDS[0]) / 'test_donor_predictions.tsv'
    table = pd.read_csv(path, sep='\t'); table.loc[0, 'class_index'] = (table.loc[0, 'class_index'] + 1) % 14
    table.to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='held-out targets'): reporter.score_tables(root)


def test_false_strings_and_repeated_disease_names_do_not_count_as_attributes(tmp_path, monkeypatch):
    root = fixture_predictions(tmp_path, monkeypatch); fixture_coverage(root, monkeypatch)
    table = reporter.coverage_tables(root).set_index(['variant', 'node_type'])
    assert table.loc[('v3_reference', 'gene'), 'real_attribute_nodes'] == 1
    assert table.loc[('attribute_repair', 'gene'), 'real_attribute_nodes'] == 2
    assert table.loc[('v3_reference', 'disease'), 'real_attribute_nodes'] == 12
    assert table.loc[('attribute_repair', 'disease'), 'real_attribute_nodes'] == 13
    assert table.loc[('v3_reference', 'gene'), 'no_attribute_no_relation'] == 2
    assert table.loc[('attribute_repair', 'gene'), 'no_attribute_no_relation'] == 1


def test_nonfinite_embedding_rejected_and_zero_vectors_are_reported():
    with pytest.raises(ValueError, match='finite'):
        reporter.embedding_quality(np.array([[np.nan, 1.]]), 'fixture')
    quality = reporter.embedding_quality(np.array([[0., 0.], [1., 0.], [2., 0.]]), 'fixture')
    assert quality['zero_vectors'] == 1
    assert quality['constant_nonzero_cosine_direction'] is True
    assert quality['maximum_absolute_value'] == 2


def test_alignment_diagnostic_distinguishes_correct_and_swapped_attribute_pairs():
    names = np.eye(2, dtype=np.float32)
    permutation = reporter.circular_derangement(2)
    matched, shuffled, gap = reporter.cosine_pair_gap(names, names, permutation)
    np.testing.assert_allclose(matched, 1.)
    np.testing.assert_allclose(shuffled, 0.)
    np.testing.assert_allclose(gap, 1.)
    wrong_matched, wrong_shuffled, wrong_gap = reporter.cosine_pair_gap(names, names[::-1], permutation)
    np.testing.assert_allclose(wrong_matched, 0.)
    np.testing.assert_allclose(wrong_shuffled, 1.)
    np.testing.assert_allclose(wrong_gap, -1.)


def test_alignment_reference_is_reproducible_and_has_no_self_pairs():
    for count in (2, 3, 13, 1000):
        permutation = reporter.circular_derangement(count, seed=20261202)
        np.testing.assert_array_equal(permutation, reporter.circular_derangement(count, seed=20261202))
        np.testing.assert_array_equal(np.sort(permutation), np.arange(count))
        assert not np.any(permutation == np.arange(count))
    with pytest.raises(ValueError, match='at least two'):
        reporter.circular_derangement(1)
    with pytest.raises(ValueError, match='without self pairs'):
        reporter.cosine_pair_gap(np.eye(2), np.eye(2), np.arange(2))


def test_metric_direction_reports_average_declines_and_unchanged_accuracy():
    result = reporter.metric_direction_statement({'macro_OVR_AUROC': -.01,
        'balanced_accuracy': -.02, 'macro_f1': -.003, 'control_recall': -.02, 'accuracy': 0.})
    assert 'Macro AUROC·BA·Macro F1·Control recall은 낮아졌다' in result
    assert 'Accuracy는 같았다' in result
    assert '높아졌다' not in result


def test_geometry_reuse_checks_source_and_panel_hash_and_does_not_refit(tmp_path, monkeypatch):
    root = fixture_predictions(tmp_path, monkeypatch)
    directory = root / 'results' / reporter.NAME / 'comparison'; directory.mkdir()
    original_panel = reporter.V0 / 'results/additional_validation_20261130/representation/sampled_cell_panel.tsv.gz'
    original_panel.parent.mkdir(parents=True); original_panel.write_bytes(b'synthetic panel identity fixture')
    panel = pd.DataFrame({'master_row': [1, 5, 9]})
    monkeypatch.setattr(reporter.geometry, 'load_panel', lambda *args, **kwargs: panel)
    calls = []
    monkeypatch.setattr(reporter.geometry, 'plot_umaps', lambda *args, **kwargs: calls.append(kwargs['arms']))
    arrays = {}
    for arm in reporter.ARMS:
        full = reporter.run_folder(root, arm, reporter.SEEDS[0]) / 'cell_embeddings.npy'
        full.write_bytes(b'synthetic stat-identity fixture only')
        sample = directory / f'{arm}_E2_sample.npy'
        np.save(sample, np.arange(3 * 128, dtype=np.float32).reshape(3, 128))
        arrays[arm] = {'full_array_stat': reporter.geometry.stat_identity(full),
                       'panel_array_sha256': reporter.sha(sample)}
        reporter.atomic_json(sample.with_suffix('.json'), {'binding': {
            'source': reporter.geometry.stat_identity(full), 'panel_sha256': reporter.sha(original_panel)}})
        pd.DataFrame({'master_row': [1, 5, 9], 'UMAP_1': [0., 1., 2.], 'UMAP_2': [2., 1., 0.]}).to_csv(
            directory / f'{arm}_E2_umap.tsv', sep='\t', index=False)
    reporter.atomic_json(directory / 'geometry_manifest.json', {'complete': True,
        'arms': list(reporter.ARMS), 'input_arrays': arrays, 'driver_code_sha256': 'original_geometry_driver'})
    reporter.atomic_tsv(directory / 'knn_summary.tsv', pd.DataFrame([
        {'arm': arm, 'scope': scope, 'k': k} for arm in reporter.ARMS
        for scope in reporter.geometry.SCOPES for k in (10, 30, 50)]))
    figures = root / 'reports' / reporter.NAME / 'figures'; figures.mkdir(parents=True)
    for stem in ('knn_cell_type_purity', 'umap_E2_attribute_repair'):
        for extension in ('png', 'pdf'): (figures / f'{stem}.{extension}').write_bytes(b'fixture image identity')
    reused = reporter.reuse_geometry_results(root)
    assert reused['report_only_reuse'] is True
    assert calls == [tuple(reporter.LABELS[arm] for arm in reporter.ARMS)]
    manifest = reporter.read(root / 'reports' / reporter.NAME / 'geometry_results_reused.json')
    assert manifest['knn_or_UMAP_refitted'] is False
    assert manifest['original_driver_code_sha256'] == 'original_geometry_driver'
    (directory / f'{reporter.ARMS[0]}_E2_sample.npy').write_bytes(b'changed vectors')
    with pytest.raises(ValueError, match='sampled embedding changed'):
        reporter.reuse_geometry_results(root)


def test_final_report_has_seven_figures_and_complete_verification(tmp_path, monkeypatch):
    original_figures = reporter.figures
    root = fixture_predictions(tmp_path, monkeypatch); fixture_coverage(root, monkeypatch)
    monkeypatch.setattr(reporter, 'figures', original_figures)
    (root / 'README.md').write_text('Before\n<!--v5-current-->pending<!--/v5-current-->\nAfter')
    def fixture_geometry(root, **kwargs):
        directory = root / 'results' / reporter.NAME / 'comparison'; directory.mkdir()
        reporter.atomic_tsv(directory / 'knn_summary.tsv', pd.DataFrame([
            {'arm': arm, 'scope': 'test_query_train_reference', 'k': 30,
             'cell_type_donor_macro_cell_type_purity': .5} for arm in reporter.ARMS]))
        figures = root / 'reports' / reporter.NAME / 'figures'
        for stem in ('knn_cell_type_purity', 'umap_E2_attribute_repair'):
            fig, ax = reporter.plt.subplots(); ax.scatter([0, 1], [1, 0])
            reporter.save_figure(fig, figures, stem)
        reporter.atomic_json(directory / 'geometry_manifest.json', {'complete': True})
        return {'complete': True}
    monkeypatch.setattr(reporter, 'compare_geometry', fixture_geometry)
    def fixture_alignment(root, *args, **kwargs):
        directory = root / 'reports' / reporter.NAME
        result = {'summary': [{'node_type': kind, 'stage': stage,
            'same_minus_mismatched_mean': .1 if stage == 'initial' else .2}
            for kind in ('gene', 'disease') for stage in ('initial', 'trained')]}
        reporter.atomic_json(directory / 'e1_alignment_diagnostic.json', result)
        reporter.atomic_tsv(directory / 'e1_alignment_diagnostic.tsv', pd.DataFrame(result['summary']))
        return result
    monkeypatch.setattr(reporter, 'e1_alignment_diagnostic', fixture_alignment)
    result = reporter.compare(root)
    assert result['complete'] is True and result['all_report_links_valid'] is True
    assert len([name for name in result['artifact_sha256'] if name.endswith('.png')]) == 7
    assert 'pending' not in (root / 'README.md').read_text()
    report = (root / 'reports' / reporter.NAME / 'report.md').read_text()
    assert 'E1 설계 수정 묶음' in report and '전체 적격 검증 세포' in report
    assert '이 검정군의 BH q값은 p값과 같다' in report
    assert '새 gated projector나 BioBERT 부분 미세조정은 이번 조건에 포함하지 않는다' in report
