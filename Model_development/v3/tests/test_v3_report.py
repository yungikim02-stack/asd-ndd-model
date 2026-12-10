"""v3 reporting requires completed matched runs and paired original test donors."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v3_no_gnn_report', ROOT / 'scripts/03_01_compare_no_gnn_prior.py')
reporter = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reporter
spec.loader.exec_module(reporter)


def fixture_predictions(tmp_path, monkeypatch):
    v0, v1, root = (tmp_path / name for name in ('v0', 'v1', 'v3'))
    prepared = v0 / 'results/prepared_20261126'; prepared.mkdir(parents=True)
    classes = {'Control': 0, **{f'Disease_{i}': i for i in range(1, 14)}}
    (prepared / 'preparation_manifest.json').write_text(json.dumps({'class_to_index': classes}))
    monkeypatch.setattr(reporter, 'V0', v0); monkeypatch.setattr(reporter, 'V1', v1)
    output = root / 'results' / reporter.NAME; output.mkdir(parents=True)
    reference = v1 / 'results/disease_prior_20261201/disease_gene'; reference.mkdir(parents=True)
    (output / 'v1_reference').symlink_to(reference, target_is_directory=True)
    (output / 'training_manifest.json').write_text(json.dumps({'complete': True,
        'runs_completed': 3, 'arms': ['no_gnn'], 'seeds': list(reporter.SEEDS),
        'execution_binding': 'synthetic_fixture_only'}))
    labels = np.arange(185) % 14
    values = np.full((185, 14), .01); values[np.arange(185), labels] = .87
    table = pd.DataFrame({'donor_id': [f'fixture_{i:03d}' for i in range(185)], 'class_index': labels})
    for label in range(14): table[f'probability_{label}'] = values[:, label]
    for index, arm in enumerate(reporter.ARMS):
        for seed in reporter.SEEDS:
            folder = output / arm / f'seed_{seed}'; folder.mkdir(parents=True)
            shuffled = table.sample(frac=1, random_state=seed + index)
            shuffled.to_csv(folder / 'test_donor_predictions.tsv', sep='\t', index=False)
            metric = reporter.training.classification_metrics(shuffled, 14)
            (folder / 'evaluation.json').write_text(json.dumps({'splits': {'test': metric}}))
            (folder / 'run_manifest.json').write_text(json.dumps({'complete': True,
                'seed': seed, 'updates_completed': 2580, 'best_update': 258,
                'all_master_cells_in_readout': 20610023, 'execution_binding': 'synthetic_fixture_only',
                'only_message_passing_removed': True, 'graph_edges_retained_for_losses': True,
                'source_data_modified': False}))
            (folder / 'best_model.pt').write_bytes(b'synthetic checksum fixture only')
    monkeypatch.setattr(reporter, 'figures', lambda *args: None)
    return root


def test_exact_three_new_runs_align_donors_and_identical_scores_have_zero_difference(tmp_path, monkeypatch):
    root = fixture_predictions(tmp_path, monkeypatch)
    baseline = root / 'results' / reporter.NAME / 'v1_reference'
    baseline_hashes = {str(p): reporter.sha(p) for p in baseline.rglob('*') if p.is_file()}
    metrics, disease, intervals, correctness = reporter.score_tables(root)
    assert len(metrics) == 6  # three new fits, three read-only completed v1 fits
    assert metrics.groupby('variant').size().to_dict() == {'no_gnn': 3, 'v1_reference': 3}
    assert metrics[['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall']].eq(1).all().all()
    assert disease.AUROC_conditional.eq(1).all()
    assert intervals[['difference', 'ci_lower_95', 'ci_upper_95']].eq(0).all().all()
    assert len(correctness) == 1
    assert correctness.p_exact_McNemar.iloc[0] == correctness.q_BH_one_predefined_contrast.iloc[0] == 1
    assert baseline_hashes == {str(p): reporter.sha(p) for p in baseline.rglob('*') if p.is_file()}
    manifest = reporter.read(root / 'reports' / reporter.NAME / 'score_comparison_manifest.json')
    assert manifest['all_donor_ids_and_labels_aligned'] is True
    assert manifest['runs_completed'] == 3
    assert manifest['GG_and_DG_relations_retained_for_contrastive_losses'] is True


@pytest.mark.parametrize('field,value', [('complete', False), ('runs_completed', 2),
    ('runs_completed', 9), ('arms', ['other']), ('seeds', [20261126])])
def test_incomplete_or_wrong_grid_cannot_publish(tmp_path, monkeypatch, field, value):
    root = fixture_predictions(tmp_path, monkeypatch)
    path = root / 'results' / reporter.NAME / 'training_manifest.json'
    manifest = reporter.read(path); manifest[field] = value; path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='all three'):
        reporter.verify_runs(root)


def test_changed_donor_diagnosis_rejected(tmp_path, monkeypatch):
    root = fixture_predictions(tmp_path, monkeypatch)
    path = root / 'results' / reporter.NAME / 'no_gnn/seed_20261126/test_donor_predictions.tsv'
    table = pd.read_csv(path, sep='\t')
    table.loc[0, 'class_index'] = (table.loc[0, 'class_index'] + 1) % 14
    table.to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='held-out targets'):
        reporter.score_tables(root)


@pytest.mark.parametrize('field,value', [('complete', False), ('updates_completed', 2579),
    ('all_master_cells_in_readout', 20000), ('execution_binding', 'changed'),
    ('only_message_passing_removed', False), ('graph_edges_retained_for_losses', False),
    ('source_data_modified', True)])
def test_changed_run_protocol_rejected(tmp_path, monkeypatch, field, value):
    root = fixture_predictions(tmp_path, monkeypatch)
    path = root / 'results' / reporter.NAME / 'no_gnn/seed_20261127/run_manifest.json'
    manifest = reporter.read(path); manifest[field] = value; path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError): reporter.verify_runs(root)


def test_duplicate_or_missing_donor_is_rejected(tmp_path, monkeypatch):
    root = fixture_predictions(tmp_path, monkeypatch)
    path = root / 'results' / reporter.NAME / 'no_gnn/seed_20261126/test_donor_predictions.tsv'
    table = pd.read_csv(path, sep='\t'); table.loc[0, 'donor_id'] = table.loc[1, 'donor_id']
    table.to_csv(path, sep='\t', index=False)
    with pytest.raises(ValueError, match='exactly one row'): reporter.score_tables(root)


def test_changed_saved_metric_is_rejected(tmp_path, monkeypatch):
    root = fixture_predictions(tmp_path, monkeypatch)
    path = root / 'results' / reporter.NAME / 'no_gnn/seed_20261126/evaluation.json'
    metric = reporter.read(path); metric['splits']['test']['auroc_ovr_macro'] = .5
    path.write_text(json.dumps(metric))
    with pytest.raises(ValueError, match='recorded test scores'): reporter.score_tables(root)


def test_final_report_figures_links_and_completion_marker(tmp_path, monkeypatch):
    original_figures = reporter.figures
    root = fixture_predictions(tmp_path, monkeypatch)
    monkeypatch.setattr(reporter, 'figures', original_figures)
    (root / 'README.md').write_text('Before\n<!--v3-current-->pending<!--/v3-current-->\nAfter')

    def fixture_geometry(root, **kwargs):
        directory = root / 'results' / reporter.NAME / 'comparison'; directory.mkdir()
        reporter.atomic_tsv(directory / 'knn_summary.tsv', pd.DataFrame([
            {'arm': arm, 'scope': 'test_query_train_reference', 'k': 30,
             'cell_type_donor_macro_cell_type_purity': .5} for arm in reporter.ARMS]))
        figures = root / 'reports' / reporter.NAME / 'figures'
        for stem in ('knn_cell_type_purity', 'umap_E2_no_gnn_prior'):
            fig, ax = reporter.plt.subplots(); ax.scatter([0, 1], [1, 0])
            reporter.save_figure(fig, figures, stem)
        reporter.atomic_json(directory / 'geometry_manifest.json', {'complete': True})
        return {'complete': True}

    monkeypatch.setattr(reporter, 'compare_geometry', fixture_geometry)
    result = reporter.compare(root)
    assert result['complete'] is True and result['all_report_links_valid'] is True
    assert len([name for name in result['artifact_sha256'] if name.endswith('.png')]) == 5
    assert 'pending' not in (root / 'README.md').read_text()
    report = (root / 'reports' / reporter.NAME / 'report.md').read_text()
    assert '그래프 관계 자체를 없앤 실험은 아니다' in report
    assert 'v2의 Transformer' in report and '전체 적격 validation 세포' in report
    assert 'BH q값은 p값과 같다' in report
