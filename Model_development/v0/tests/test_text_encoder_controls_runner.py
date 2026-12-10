"""Unchanged fit adoption and graph-retaining textless control contracts."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_text_encoder_controls as module


def settings():
    return json.loads((ROOT / 'configs/text_encoder_controls_20261130.json').read_text())


def code_identity():
    return {'code_sha256': {'synthetic_scientific_math': 'unchanged'},
            'text_encoder_code_sha256': {'synthetic_frozen_features': 'unchanged'}}


def source_fit(tmp_path):
    s = settings(); genes = tuple(f'g{index}' for index in range(12))
    features = module.original.harmonize_features(np.random.default_rng(15).normal(size=(12, 768)), native_dim=768)
    edges = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6]])
    weights = torch.linspace(.1, .9, edges.shape[1])
    output = tmp_path / 'oldresults'; assets = tmp_path / 'oldassets'
    folder = output / 'biobert'; feature_folder = assets / 'biobert'
    folder.mkdir(parents=True); feature_folder.mkdir(parents=True)
    protocol = {'fixture': 'completed_original_three_arm_identity', **code_identity()}
    module.original.durable_json(output / 'protocol_identity.json', protocol)
    old_binding = module.base.digest_json(protocol)
    module.original.atomic_npy(feature_folder / 'harmonized_features.npy', features)
    module.original.durable_json(feature_folder / 'encoder_provenance.json', {'encoder': 'synthetic_fixture'})
    module.original.durable_json(feature_folder / 'harmonized_features_manifest.json', {
        'complete': True, 'execution_binding': old_binding,
        'features_sha256': module.base.sha(feature_folder / 'harmonized_features.npy'),
        'encoder_provenance_sha256': module.base.sha(feature_folder / 'encoder_provenance.json')})
    identity = module.prior_identity('biobert', features, genes, edges, weights, s, old_binding)
    module.original.durable_json(folder / 'prior_identity.json', identity)
    module.original.durable_torch(folder / 'first_encoder.pt', {'variant': 'biobert', 'updates': 1000,
        'gene_ids': genes, 'prior_identity_sha256': module.base.digest_json(identity),
        'model_state_dict': {'text_features': torch.from_numpy(features), 'edge_index': edges, 'edge_weight': weights}})
    module.original.atomic_npy(folder / 'gene_embeddings.npy', np.random.default_rng(3).normal(size=(12, 128)).astype(np.float32))
    pd.DataFrame({'update': np.arange(1, 1001), 'loss': np.linspace(2, 1, 1000)}).to_csv(folder / 'training.tsv', sep='\t', index=False)
    digests = {key: module.base.sha(folder / key) for key in ('first_encoder.pt', 'gene_embeddings.npy', 'training.tsv')}
    module.original.durable_json(folder / 'prior_manifest.json', {'complete': True, 'variant': 'biobert',
        'updates': 1000, 'execution_binding': old_binding, 'prior_identity_sha256': module.base.digest_json(identity),
        'outputs_sha256': digests})
    return s, genes, features, edges, weights, output, assets, digests


def test_three_completed_E1_outputs_are_copied_unchanged_with_zero_new_updates(tmp_path):
    s, genes, features, edges, weights, output, assets, hashes = source_fit(tmp_path)
    destination = tmp_path / 'newresults/biobert'; feature_destination = tmp_path / 'newassets/biobert'
    result = module.adopt_prior('biobert', output, assets, destination, feature_destination,
        genes, edges, weights, s, 'expanded-five-arm-binding', lambda *a, **k: None, scientific_code_sha256=code_identity())
    np.testing.assert_array_equal(result, np.load(output / 'biobert/gene_embeddings.npy'))
    for filename, checksum in hashes.items():
        assert module.base.sha(destination / filename) == module.base.sha(output / 'biobert' / filename) == checksum
    marker = json.loads((destination / 'prior_manifest.json').read_text())
    assert marker['complete'] and marker['adopted_completed_fit']
    assert marker['adoption']['new_E1_updates_performed_for_adoption'] == 0
    assert marker['adoption']['original_E1_updates_completed'] == 1000
    assert not marker['adoption']['tensor_bytes_rewritten']
    original_checkpoint = torch.load(destination / 'first_encoder.pt', weights_only=False)
    assert original_checkpoint['prior_identity_sha256'] == marker['adoption']['source_prior_identity_sha256']
    assert original_checkpoint['prior_identity_sha256'] != marker['prior_identity_sha256']
    # A second call validates and reuses the same copied tensor bytes.
    module.adopt_prior('biobert', output, assets, destination, feature_destination,
        genes, edges, weights, s, 'expanded-five-arm-binding', lambda *a, **k: None, scientific_code_sha256=code_identity())
    for filename, checksum in hashes.items():
        assert module.base.sha(output / 'biobert' / filename) == checksum


@pytest.mark.parametrize('changed', ['dropout', 'mask', 'description_weight', 'edges', 'weights', 'genes', 'feature'])
def test_adoption_refuses_any_scientific_E1_change(tmp_path, changed):
    s, genes, features, edges, weights, output, assets, hashes = source_fit(tmp_path)
    if changed == 'dropout':
        s['first_encoder_dropout'] = .2
    elif changed == 'mask':
        s['first_encoder_mask_fraction'] = .3
    elif changed == 'description_weight':
        s['first_encoder_description_weight'] = .5
    elif changed == 'edges':
        edges = edges.clone(); edges[1, -1] = 7
    elif changed == 'weights':
        weights = weights.clone(); weights[0] += .1
    elif changed == 'genes':
        genes = tuple(reversed(genes))
    else:
        path = assets / 'biobert/harmonized_features.npy'
        changed_features = features.copy(); changed_features[[0, 1]] = changed_features[[1, 0]]
        module.original.atomic_npy(path, changed_features)
        manifest_path = assets / 'biobert/harmonized_features_manifest.json'
        manifest = json.loads(manifest_path.read_text()); manifest['features_sha256'] = module.base.sha(path)
        module.original.durable_json(manifest_path, manifest)
    with pytest.raises(ValueError, match='scientific identity mismatch'):
        module.adopt_prior('biobert', output, assets, tmp_path / 'newresults/biobert', tmp_path / 'newassets/biobert',
            genes, edges, weights, s, 'five-arm', lambda *a, **k: None, scientific_code_sha256=code_identity())
    for filename, checksum in hashes.items():
        assert module.base.sha(output / 'biobert' / filename) == checksum


def test_adoption_refuses_changed_source_tensor_bytes(tmp_path):
    s, genes, features, edges, weights, output, assets, hashes = source_fit(tmp_path)
    path = output / 'biobert/gene_embeddings.npy'
    values = np.load(path); values[0, 0] += 1; module.original.atomic_npy(path, values)
    with pytest.raises(ValueError, match='source prior outputs changed'):
        module.adopt_prior('biobert', output, assets, tmp_path / 'newresults/biobert', tmp_path / 'newassets/biobert',
            genes, edges, weights, s, 'five-arm', lambda *a, **k: None, scientific_code_sha256=code_identity())


def test_adoption_refuses_changed_shared_scientific_implementation(tmp_path):
    s, genes, features, edges, weights, output, assets, hashes = source_fit(tmp_path)
    changed = code_identity(); changed['code_sha256']['synthetic_scientific_math'] = 'modified'
    with pytest.raises(ValueError, match='implementation code identity mismatch'):
        module.adopt_prior('biobert', output, assets, tmp_path / 'newresults/biobert', tmp_path / 'newassets/biobert',
            genes, edges, weights, s, 'five-arm', lambda *a, **k: None, scientific_code_sha256=changed)


def test_random_and_constant_remove_semantics_with_different_gene_identity(tmp_path):
    s = settings(); genes = tuple(f'g{index}' for index in range(12))
    np.random.seed(71); global_before = np.random.get_state()
    random = module.control_features('no_text_random', genes, tmp_path / 'random', s, 'five-arm')
    global_after = np.random.get_state()
    assert global_before[0] == global_after[0] and np.array_equal(global_before[1], global_after[1])
    np.testing.assert_allclose(np.linalg.norm(random, axis=1), 1, atol=2e-7)
    assert len(np.unique(random, axis=0)) == len(genes)
    repeated = module.control_features('no_text_random', genes, tmp_path / 'random-again', s, 'five-arm')
    np.testing.assert_array_equal(random, repeated)
    constant = module.control_features('no_text_constant', genes, tmp_path / 'constant', s, 'five-arm')
    np.testing.assert_allclose(constant, 1 / np.sqrt(768), atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(constant, axis=1), 1, atol=2e-7)
    assert len(np.unique(constant, axis=0)) == 1
    manifest = json.loads((tmp_path / 'constant/harmonized_features_manifest.json').read_text())
    assert manifest['original_graph_retained'] and not manifest['semantic_text_used']
    assert not manifest['feature_gene_identity_available'] and not manifest['fully_information_free']


def test_five_arm_training_enumerates_fifteen_identity_bound_fits(tmp_path, monkeypatch):
    s = settings(); s.update(output=str(tmp_path / 'results/text_encoder_controls_20261130'),
        same_all_master_cells=4, export_primary_seed_embeddings_all_cells=False)
    output = Path(s['output'])
    genes = ('g0', 'g1'); priors = {name: np.zeros((2, 128), np.float32) for name in module.ARMS}
    for name in module.ARMS:
        folder = output / name; folder.mkdir(parents=True)
        for filename, value in [('readouts.npy', np.zeros((4, 128), np.float32)),
                                ('train_mean.npy', np.zeros(128, np.float32)), ('train_std.npy', np.ones(128, np.float32))]:
            np.save(folder / filename, value)
    seen = []
    def completed(path, expected, supplied_genes, **kwargs):
        seen.append((expected['variant'], expected['seed']))
        assert supplied_genes == genes and expected['training_settings']['max_updates'] == 2580
        assert expected['training_settings']['validation_every'] == 258 and expected['training_settings']['patience'] == 11
        return {'complete': True, 'variant': expected['variant'], 'seed': expected['seed']}
    monkeypatch.setattr(module.base, 'cached_run_valid', completed)
    result = module.train_all(tmp_path, s, {'canonical_gene_order_sha256': 'genes',
        'prepared_assets': {'metadata.tsv.gz': {'fixture': True}}}, genes, 'five-arm', priors, None, 'cpu', lambda *a, **k: None)
    assert len(result) == len(set(seen)) == 15
    assert set(seen) == {(name, seed) for name in module.ARMS for seed in s['seeds']}
    manifest = json.loads((output / 'training_manifest.json').read_text())
    assert manifest['complete'] and manifest['runs_completed'] == 15 and manifest['arms'] == list(module.ARMS)


def test_real_config_keeps_exact_five_arm_design():
    s = module.load_config(ROOT / 'configs/text_encoder_controls_20261130.json')
    assert tuple(s['arms']) == module.ARMS
    assert len(module.ARMS) == 5 and s['stop_early'] is False
