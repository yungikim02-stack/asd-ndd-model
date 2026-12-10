"""Gene-only contract and frozen-prior tests: local fixtures, no GPU/network."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/atlas_prior.py'
spec = importlib.util.spec_from_file_location('v0_atlas_prior', SCRIPT)
prior = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = prior
spec.loader.exec_module(prior)


def make_universe(tmp_path):
    genes = [f'ENSG{i:011d}' for i in range(1, 7)] + ['SYMBOL::UNRESOLVED', '0']
    table = pd.DataFrame(dict(gene_id=genes, symbol=['A', 'B', 'C', 'D', 'E', 'F', 'UNRESOLVED', '0']))
    path = tmp_path / 'genes.tsv'
    table.to_csv(path, sep='\t', index=False)
    manifest = dict(schema_version=1, complete=True, gene_universe_only=True,
        clinical_master=False, counts_qc_complete=False, genes_path=path.name,
        var_tsv_sha256=prior.sha(path), gene_count=len(genes),
        gene_orderhash=prior.order_sha(genes), source_var_hashes={'fixture_atlas': prior.sha(path)})
    manifest_path = tmp_path / 'gene_universe.json'
    manifest_path.write_text(json.dumps(manifest))
    return manifest_path, manifest, genes


def test_gene_only_universe_accepts_no_counts_and_retains_zero_identifier(tmp_path):
    path, _, genes = make_universe(tmp_path)
    var, identity = prior.load_gene_universe(path)
    assert var.index.tolist() == genes
    assert var.index[-1] == '0' and var.iloc[-1].symbol == '0'
    assert identity['gene_universe_only'] is True and identity['clinical_master'] is False
    nodes, profile = prior.node_table(var, {'A': 'Function A', '0': 'Do not assign this function'},
                                     symbol_to_ids={'A': [genes[0]]})
    assert nodes.gene_id.tolist() == genes
    assert not bool(nodes.iloc[-1].description_available)
    assert 'Gene ID 0' in nodes.iloc[-1].description
    assert 'Do not assign this function' not in nodes.description.tolist()
    assert profile['all_master_genes_retained']


@pytest.mark.parametrize('change', [dict(complete=False), dict(gene_universe_only=False),
    dict(clinical_master=True), dict(gene_count=1), dict(gene_orderhash='0' * 64),
    dict(var_tsv_sha256='0' * 64), dict(source_var_hashes={'fixture_atlas': 'fabricated'})])
def test_invalid_or_masquerading_gate_stops_before_sources_gpu_or_output(tmp_path, monkeypatch, change):
    path, manifest, _ = make_universe(tmp_path)
    manifest.update(change)
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(prior, 'source_inputs', lambda *_: pytest.fail('invalid gene universe must stop before sources'))
    monkeypatch.setattr(prior, 'guard_device', lambda *_: pytest.fail('invalid gene universe must stop before GPU'))
    with pytest.raises(ValueError):
        prior.prepare_atlas_prior(path, tmp_path / 'absent_config.json', tmp_path / 'output')
    assert not (tmp_path / 'output').exists()


def test_clinical_complete_manifest_cannot_be_used_as_fake_gene_gate(tmp_path):
    path = tmp_path / 'fake_master.json'
    path.write_text(json.dumps(dict(schema_version=1, complete=True,
                                  merge=dict(complete=True, shape=[100, 30000]))))
    with pytest.raises(ValueError, match='gene_universe_only'):
        prior.load_gene_universe(path)


def test_central_settings_fixed_to_original_v0_budget_and_conflicts_rejected():
    config = dict(globals=dict(first_encoder_updates=1000, first_encoder_hidden_dim=128,
                              first_encoder_layers=2, primary_seed=20261126))
    assert prior.settings_from_config(config)['first_encoder_updates'] == 1000
    with pytest.raises(ValueError, match='requires first_encoder_updates=1000'):
        prior.settings_from_config(dict(globals=dict(first_encoder_updates=2)))
    with pytest.raises(ValueError, match='conflicting'):
        prior.settings_from_config(dict(first_encoder_updates=1, **config))


def fixture_sources(tmp_path, monkeypatch):
    manifest_path, manifest, genes = make_universe(tmp_path)
    summaries = tmp_path / 'summaries.json'
    summaries.write_text(json.dumps({'A': 'Functional summary of A.'}))
    reference = tmp_path / 'reference.json'
    reference.write_text(json.dumps({'symbol_to_ids': {symbol: [gene] for gene, symbol in
        zip(genes, ['A', 'B', 'C', 'D', 'E', 'F', 'UNRESOLVED', '0'])}}))
    csv_path = tmp_path / 'mapkg.csv'
    csv_path.write_text('Gene stable ID 1,Gene stable ID 2,relation\n' +
        f'{genes[0]},{genes[1]},directly interacts with (with confidence: 0.8)\n' +
        f'{genes[1]},{genes[2]},colocalizes with (with confidence: 0.5)\n' +
        f'{genes[2]},{genes[3]},directly interacts with (with confidence: 0.9)\n')
    helpers = prior.source_helpers()
    pin_calls = []

    def pinned(directory, revision, check):
        pin_calls.append((revision, check))
        return csv_path, dict(revision=revision, source_sha256=prior.sha(csv_path))

    monkeypatch.setattr(helpers, 'pinned_sources', pinned)
    monkeypatch.setattr(prior, 'source_helpers', lambda: helpers)
    monkeypatch.setattr(prior, 'verify_biobert_assets', lambda _: dict(fixture_only=True, revision='fixture'))
    encode_calls = []

    def encode(ids, descriptions, model, **kwargs):
        encode_calls.append(dict(ids=ids, descriptions=descriptions, **kwargs))
        return np.random.default_rng(71).normal(size=(len(ids), 768)).astype(np.float32), dict(
            frozen=True, do_lower_case=kwargs['do_lower_case'], fixture_only=True)

    monkeypatch.setattr(prior, 'encode_descriptions', encode)
    monkeypatch.setattr(prior, 'guard_device', lambda device: None if device == 'cpu' else pytest.fail('GPU not allowed in test'))
    config = dict(globals=dict(first_encoder_updates=1000, first_encoder_hidden_dim=128,
        first_encoder_layers=2, primary_seed=20261126), assets=dict(
        gene_summaries=str(summaries), gene_reference=str(reference),
        biobert_assets=str(tmp_path / 'fixture_biobert'), mapkg_assets=str(tmp_path / 'fixture_mapkg')))
    config_path = tmp_path / 'central.json'
    config_path.write_text(json.dumps(config))
    return manifest_path, manifest, genes, config_path, config, encode_calls, pin_calls


def test_real_tiny_cpu_graph_1000_updates_freezes_all_nodes_and_checks_cache_identity(tmp_path, monkeypatch):
    path, universe, genes, config_path, config, encode_calls, pin_calls = fixture_sources(tmp_path, monkeypatch)
    output = tmp_path / 'prior'
    progress = []
    manifest = prior.prepare_atlas_prior(path, config_path, output, device='cpu', progress=progress.append)
    assert manifest['complete'] and manifest['pretraining_updates'] == 1000
    assert manifest['gene_universe_only'] is True and manifest['clinical_master'] is False
    assert manifest['counts_qc_completion_claimed'] is False
    assert manifest['diagnosis_labels_used'] is False and manifest['patient_expression_used'] is False
    assert manifest['BioBERT_updated'] is False and manifest['first_encoder_frozen_export_verified']
    assert manifest['all_gene_universe_genes_retained'] and manifest['graph']['isolated_genes'] == 4
    assert all(revision == prior.MAPKG_REVISION and check for revision, check in pin_calls)
    assert len(encode_calls) == 1 and encode_calls[0]['local_files_only'] is True
    assert encode_calls[0]['do_lower_case'] is False
    assert {item['status'] for item in progress} >= {'encoding_BioBERT', 'pretraining_GNN', 'complete'}
    training = pd.read_csv(output / 'first_encoder/training.tsv', sep='\t')
    assert training['update'].tolist() == list(range(1, 1001))
    assert np.isfinite(training[['loss', 'relation_loss', 'description_loss']]).all().all()
    from data_preparation import load_gene_prior
    loaded_genes, values, _ = load_gene_prior(output / 'frozen_gene_prior.npz')
    assert loaded_genes.tolist() == genes
    assert values.shape == (len(genes), 128) and np.isfinite(values).all()
    restored, restored_genes, checkpoint = prior.load_prior(output / 'first_encoder/first_encoder.pt')
    assert restored_genes == genes and checkpoint['updates'] == 1000
    assert not any(parameter.requires_grad for parameter in restored.parameters())
    assert prior.prepare_atlas_prior(path, config_path, output, device='cpu') == manifest
    assert len(encode_calls) == 1
    # A different central config (even a non-model setting) must not reuse output.
    changed = dict(config, unrelated_setting='changed')
    config_path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='identity mismatch'):
        prior.prepare_atlas_prior(path, config_path, output, device='cpu')
    config_path.write_text(json.dumps(config))
    # A source summary change also invalidates reuse, independently of config.
    summaries = Path(config['assets']['gene_summaries'])
    original = summaries.read_text()
    summaries.write_text(json.dumps({'A': 'Changed source summary.'}))
    with pytest.raises(ValueError, match='identity mismatch'):
        prior.prepare_atlas_prior(path, config_path, output, device='cpu')
    summaries.write_text(original)
    altered = dict(universe, source_var_hashes={'fixture_atlas': 'a' * 64})
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match='identity mismatch'):
        prior.prepare_atlas_prior(path, config_path, output, device='cpu')
    path.write_text(json.dumps(universe))
    (output / 'nodes.tsv').write_text('tampered')
    with pytest.raises(ValueError, match='output changed'):
        prior.prepare_atlas_prior(path, config_path, output, device='cpu')


def test_interrupted_encoder_is_preserved_before_restart_without_optimizer_resume(tmp_path, monkeypatch):
    path, _, _, config_path, _, _, _ = fixture_sources(tmp_path, monkeypatch)
    output = tmp_path / 'prior'
    calls = []

    def interrupted(features, edges, destination, **kwargs):
        destination.mkdir()
        (destination / 'partial_training.txt').write_text('keep original attempt')
        calls.append(kwargs['steps'])
        raise RuntimeError('fixture interruption')

    monkeypatch.setattr(prior, 'pretrain_prior', interrupted)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='fixture interruption'):
            prior.prepare_atlas_prior(path, config_path, output, device='cpu')
    preserved = list(output.glob('first_encoder.interrupted.*'))
    assert len(preserved) == 1
    assert (preserved[0] / 'partial_training.txt').read_text() == 'keep original attempt'
    assert (output / 'first_encoder/partial_training.txt').exists()
    assert not (output / 'prior_manifest.json').exists()
    assert json.loads((output / 'prior_status.json').read_text())['status'] == 'failed'
    assert calls == [1000, 1000]


def test_unproven_existing_artifacts_are_never_overwritten(tmp_path, monkeypatch):
    path, _, _, config_path, _, _, _ = fixture_sources(tmp_path, monkeypatch)
    output = tmp_path / 'prior'
    output.mkdir()
    old = output / 'first_encoder.pt'
    old.write_bytes(b'unknown preexisting checkpoint')
    with pytest.raises(ValueError, match='lack run provenance'):
        prior.prepare_atlas_prior(path, config_path, output, device='cpu')
    assert old.read_bytes() == b'unknown preexisting checkpoint'
