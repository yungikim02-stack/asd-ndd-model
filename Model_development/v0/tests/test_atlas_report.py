"""Offline report audits with tiny local artifacts; no model fitting/GPU/network."""
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/atlas_report.py'
spec = importlib.util.spec_from_file_location('v0_atlas_report', SCRIPT)
report = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = report
spec.loader.exec_module(report)


def predictions():
    return pd.DataFrame(dict(unit_id=['a::C', 'b::D', 'c::C', 'd::D'],
        identity_id=['a', 'b', 'c', 'd'], identity_kind=['fixture_identity'] * 4,
        donor_id=['a', 'b', 'c', 'd'], target_label=['C', 'D', 'C', 'D'],
        class_index=[0, 1, 0, 1], probability_0=[.9, .2, .8, .1], probability_1=[.1, .8, .2, .9],
        cells=[3] * 4, groups=[1] * 4))


def fixture_artifacts(tmp_path):
    ds = dict(id='fixture_atlas', key='fixture', task='fixture_binary',
        class_names=['C', 'D'], class_to_index={'C': 0, 'D': 1},
        split_method='stratified_identity', target_authorized=True,
        prepared_data_dir=str(tmp_path / 'input'), results_dir=str(tmp_path / 'results/fixture'),
        source_root=str(tmp_path / 'source'), report_dir=str(tmp_path / 'report/fixture'))
    config = dict(model_name='v0', globals=dict(primary_seed=20261126, seeds=[20261126],
        max_updates=2000, contrastive_weight=.1, qc={}), assets={}, datasets=[ds],
        results_root=str(tmp_path / 'results'), report_root=str(tmp_path / 'report'))
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config))
    prior_folder = tmp_path / 'results/shared_prior'
    prior_folder.mkdir(parents=True)
    vectors = np.random.default_rng(9).normal(size=(3, 128)).astype(np.float32)
    np.savez_compressed(prior_folder / 'frozen_gene_prior.npz', gene_ids=['one', 'two', '0'], embeddings=vectors)
    prior = dict(complete=True, pretraining_updates=1000, first_encoder_frozen_export_verified=True,
        BioBERT_updated=False, diagnosis_labels_used=False, patient_expression_used=False,
        gene_count=3, nodes=dict(functional_description_genes=1, identifier_only_genes=2),
        graph=dict(connected_genes=2, isolated_genes=1, canonical_undirected_edges=1),
        outputs_sha256={'frozen_gene_prior.npz': report.file_sha(prior_folder / 'frozen_gene_prior.npz')})
    report.write_json(prior_folder / 'prior_manifest.json', prior)
    prepared_folder = Path(ds['results_dir']) / 'prepared'
    prepared_folder.mkdir(parents=True)
    n = 18
    readouts = np.random.default_rng(12).normal(size=(n, 128)).astype(np.float32)
    np.save(prepared_folder / 'readouts.npy', readouts)
    metadata = pd.DataFrame(dict(cell_id=[f'cell{i}' for i in range(n)],
        identity_id=np.repeat(['a', 'b', 'c', 'd', 'train0', 'train1'], 3),
        target_label=np.repeat(['C', 'D', 'C', 'D', 'C', 'D'], 3),
        cell_type=np.tile(['Neuron', 'Glia', 'Neuron'], 6), time_point=['D52'] * n,
        supervision_eligible=[True] * n))
    metadata.to_csv(prepared_folder / 'metadata.tsv.gz', sep='\t', index=False)
    prepared = dict(complete=True, cells=n, readout_dim=128,
        readouts_path=str(prepared_folder / 'readouts.npy'), metadata_path=str(prepared_folder / 'metadata.tsv.gz'),
        files={kind: dict(path=str(prepared_folder / name), sha256=report.file_sha(prepared_folder / name))
               for kind, name in [('readouts', 'readouts.npy'), ('metadata', 'metadata.tsv.gz')]})
    report.write_json(prepared_folder / 'preparation_manifest.json', prepared)
    inputs = Path(ds['prepared_data_dir']); inputs.mkdir()
    qc = dict(library_id='capture0', input_cells=24, kept_cells=18, doublets=2, mito_qc_applied=False,
              mito_not_applied_reason='fewer_than_minimum_mito_genes', status='passed')
    report.write_json(inputs / 'dataset_manifest.json', dict(complete=True,
        source_input_cells=24, QC_pass_cells=18, capture_count=1, identity_count=6,
        supervised_identity_count=6, unit_count=6,
        captures=[dict(library_id='capture0', QC_summary=qc)]))
    source = Path(ds['source_root']); source.mkdir()
    (source / 'README.md').write_text('Fixture provenance, no network required.')
    fold = dict(id='fold_00', train_identity_ids=['train0', 'train1'], test_identity_ids=['a', 'b', 'c', 'd'])
    report.write_json(Path(ds['results_dir']) / 'folds.json', dict(complete=True, folds=[fold],
        class_names=ds['class_names'], metadata_sha256=report.file_sha(prepared['metadata_path'])))
    run_folder = Path(ds['results_dir']) / 'fold_00/seed_20261126'; run_folder.mkdir(parents=True)
    predicted = predictions(); predicted.to_csv(run_folder / 'predictions.tsv', sep='\t', index=False)
    groups = predicted.assign(cell_type='Neuron', time_point='D52', context_id='Neuron|D52')
    groups.to_csv(run_folder / 'group_predictions.tsv.gz', sep='\t', index=False)
    metric = report.score_predictions(predicted, ds['class_to_index'])
    report.write_json(run_folder / 'metrics.json', metric)
    history = pd.DataFrame(dict(update=np.arange(1, 2001), classification_loss=np.linspace(1, .3, 2000),
                                contrastive_loss=np.linspace(2, .7, 2000), valid_contrastive_anchors=4))
    history['loss'] = history.classification_loss + .1 * history.contrastive_loss
    history.to_csv(run_folder / 'loss_history.tsv', sep='\t', index=False)
    identity = dict(config_sha256=report.digest({**config['globals'], **ds, 'assets': {}}),
        fold_sha256=report.digest(fold), seed=20261126, inputs=dict(
            prepared_manifest_sha256=report.digest(prepared), files=dict(prior=dict(
                sha256=report.file_sha(prior_folder / 'frozen_gene_prior.npz')))))
    checkpoint = dict(update=2000, run_identity=identity, state_dict={'prior.gene_embeddings': torch.from_numpy(vectors)},
                      history=history.to_dict('records'))
    torch.save(checkpoint, run_folder / 'checkpoint_last.pt')
    np.save(run_folder / 'cell_embeddings.npy', readouts * .7 + .01)
    run = dict(complete=True, fold_id='fold_00', seed=20261126, class_to_index=ds['class_to_index'],
        updates_completed=2000, checkpoint_selection='last_fixed_update_no_validation',
        frozen_E1_unchanged=True, test_used_for_selection=False, validation_used=False,
        updates_with_valid_contrastive_anchors=2000, updates_with_nonzero_contrastive_loss=2000,
        parameter_groups_updated=dict(disease_encoder=True, projection=True, diagnosis_decoder=True),
        classification_train_identities_all_seen=True, run_identity=identity,
        unique_training_cells_sampled_CE=6, unique_training_cells_sampled_SupCon=6,
        all_cell_embeddings=dict(path=str(run_folder / 'cell_embeddings.npy')),
        outputs_sha256={name: report.file_sha(run_folder / name) for name in
            [*report.REQUIRED_OUTPUTS, 'cell_embeddings.npy']})
    report.write_json(run_folder / 'run_manifest.json', run)
    return config_path, config, ds, run_folder


def test_missing_run_generates_clear_incomplete_report(tmp_path):
    path, config, _, folder = fixture_artifacts(tmp_path)
    (folder / 'run_manifest.json').unlink()
    result = report.write_report(path)
    assert result['complete'] is False and result['verified_runs'] == 0
    assert any('run_manifest.json' in error for error in result['failures'])
    text = Path(result['report_path']).read_text()
    assert '미완료' in text and '성능 결론 보류' in text
    metrics = pd.read_csv(Path(config['report_root']) / 'tables/OOF_seed_metrics.tsv', sep='\t')
    assert not bool(metrics.iloc[0].seed_complete)


def test_ko_repeat_units_are_averaged_once_and_accidental_oof_duplicates_rejected():
    first = predictions().assign(fold_id='fold_00')
    second = predictions().assign(fold_id='fold_01')
    second.loc[0, ['probability_0', 'probability_1']] = [.7, .3]
    combined = pd.concat([first, second], ignore_index=True)
    with pytest.raises(ValueError, match='multiple folds'):
        report.collapse_oof_predictions(combined)
    ko = report.collapse_oof_predictions(combined, temporal=True)
    assert len(ko) == 4 and ko.held_out_folds.tolist() == [2] * 4
    assert ko.loc[ko.unit_id.eq('a::C'), 'probability_1'].iloc[0] == pytest.approx(.2)
    assert report.score_predictions(ko, {'C': 0, 'D': 1})['AUROC'] == 1
    duplicate = pd.concat([first, first.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match='within a held-out fold'):
        report.collapse_oof_predictions(duplicate, temporal=True)


def test_tiny_artifacts_produce_real_figures_tables_and_row_matched_embedding_panel(tmp_path, monkeypatch):
    path, config, _, _ = fixture_artifacts(tmp_path)
    calls = []

    def projection(values, seed):
        # Avoid UMAP's numba compilation in a report I/O audit; plotting is real.
        calls.append((values.copy(), seed))
        return values[:, :2]

    monkeypatch.setattr(report, 'umap_coordinates', projection)
    result = report.write_report(path)
    assert result['complete'] is True and result['verified_runs'] == 1
    assert any(path.endswith('run_manifest.json') for path in result['input_manifest_sha256'])
    assert result['datasets'][0]['seed_metrics']['20261126']['AUROC'] == 1
    assert len(result['figures']) == 4 and len(calls) == 2
    assert calls[0][0].shape == calls[1][0].shape == (18, 128)
    assert calls[0][1] == calls[1][1] == 20261126
    for figure in result['figures']:
        pixels = mpimg.imread(figure)
        assert pixels.shape[0] > 100 and pixels.shape[1] > 100 and pixels.std() > .01
    sample = pd.read_csv(Path(config['report_root']) / 'tables/fixture_fold0_UMAP_sample.tsv.gz', sep='\t')
    assert sample.cell_id.nunique() == 18 and set(sample.fold_role) == {'train', 'held_out'}
    assert result['UMAP']['fixture']['different_folds_combined'] is False
    text = Path(result['report_path']).read_text()
    assert '24 | 18' in text
    assert '모델 순위' in text and '새 line 일반화' in text and '원인 기전' in text
    assert '정상과 NDD 4종의 5분류' in text and 'NDD는 5개 질환군' not in text
    assert '| 기능·문헌 설명이 있는 노드 | 1 |' in text
    assert '| 이름/ID만 인코딩한 노드 | 2 |' in text
    assert '고립 노드도 제거하지 않고' in text
    assert all(f"figures/{Path(figure).name}" in text for figure in result['figures'])


@pytest.mark.parametrize('change', ['update', 'frozen_prior'])
def test_manifest_claims_cannot_hide_changed_actual_checkpoint(tmp_path, change):
    path, _, _, folder = fixture_artifacts(tmp_path)
    checkpoint_path = folder / 'checkpoint_last.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if change == 'update':
        checkpoint['update'] = 1999
    else:
        checkpoint['state_dict']['prior.gene_embeddings'][0, 0] += 1
    torch.save(checkpoint, checkpoint_path)
    manifest_path = folder / 'run_manifest.json'
    run = report.read_json(manifest_path)
    run['outputs_sha256']['checkpoint_last.pt'] = report.file_sha(checkpoint_path)
    report.write_json(manifest_path, run)
    result = report.write_report(path)
    assert not result['complete'] and result['verified_runs'] == 0
    assert any('checkpoint' in error for error in result['failures'])


def test_display_sample_is_bounded_balanced_and_deterministic(tmp_path):
    frame = pd.DataFrame(dict(cell_id=[f'cell{i}' for i in range(8000)],
        identity_id=['line'] * 8000, target_label=['C'] * 7900 + ['D'] * 100,
        cell_type=['Neuron'] * 8000, time_point=['D52'] * 8000))
    path = tmp_path / 'meta.tsv.gz'; frame.to_csv(path, sep='\t', index=False)
    first, count = report.balanced_sample(path, 71)
    second, _ = report.balanced_sample(path, 71)
    assert count == 8000 and len(first) == 3000
    assert first.equals(second)
    assert first.target_label.value_counts().to_dict() == {'C': 2900, 'D': 100}


def test_real_umap_projection_runs_on_small_offline_cpu_fixture():
    points = np.random.default_rng(61).normal(size=(24, 8)).astype(np.float32)
    coords = report.umap_coordinates(points, 71)
    assert coords.shape == (24, 2) and np.isfinite(coords).all()


def test_prior_coverage_uses_supplied_counts_and_omits_unavailable_keys():
    rows = report.prior_coverage_rows(dict(gene_count=17,
        nodes=dict(functional_description_genes=4), graph=dict(isolated_genes=0)))
    assert {row['metric']: row['count'] for row in rows} == dict(
        gene_nodes=17, functional_description_nodes=4, isolated_nodes=0)
