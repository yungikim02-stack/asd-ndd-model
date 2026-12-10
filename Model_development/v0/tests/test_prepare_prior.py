import importlib.util
import json
from pathlib import Path
import sys

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/prepare_prior.py'
spec = importlib.util.spec_from_file_location('v0_prepare_prior', SCRIPT)
prior = importlib.util.module_from_spec(spec); sys.modules[spec.name] = prior; spec.loader.exec_module(prior)


def test_all_nodes_retained_exact_order_ambiguous_symbols_get_no_functional_text():
    genes = ['ENSG00000000001', 'SYMBOL::DUP', 'ENSG00000000002', 'ENSG00000000003',
        'ENSG00000000004', 'SYMBOL::UNKNOWN', 'ENSG00000000005']
    var = pd.DataFrame({'symbol': ['A', 'DUP', 'DUP', 'B', 'C', 'UNKNOWN', 'D']}, index=genes)
    summaries = {'A': 'Function A.', 'DUP': 'Ambiguous function.', 'B': 'Wrong gene function.',
        'C': 'Gene Symbol C', 'D': 'Functional D.'}
    mapping = {'A': [genes[0]], 'DUP': [genes[2]], 'B': [genes[3], 'ENSG00000009999'],
        'C': [genes[4]], 'D': [genes[6]]}
    table, report = prior.node_table(var, summaries, symbol_to_ids=mapping)
    assert table.gene_id.tolist() == genes
    assert table.description_available.tolist() == [True, False, False, False, False, False, True]
    assert table.loc[1, 'description_source'] == 'unresolved_gene_identifier'
    assert table.loc[2, 'description_source'] == 'ambiguous_symbol_in_master'
    assert table.loc[3, 'description_source'] == 'symbol_not_uniquely_matched_to_this_ensembl'
    assert 'Ambiguous function.' not in table.description.tolist()
    assert 'Wrong gene function.' not in table.description.tolist()
    assert report['all_master_genes_retained'] and report['identifier_only_genes'] == 5
    assert report['generated_functional_descriptions'] is False


def test_duplicate_genes_and_invalid_summary_source_rejected():
    with pytest.raises(ValueError, match='unique'):
        prior.node_table(pd.DataFrame(index=['same', 'same']), {})
    with pytest.raises(ValueError, match='symbol-to-text'):
        prior.node_table(pd.DataFrame(index=['one']), {'one': 3})


def test_incomplete_master_stops_before_assets_or_gpu(tmp_path, monkeypatch):
    master = tmp_path / 'missing.h5ad'; final = tmp_path / 'final.json'
    final.write_text(json.dumps({'complete': False}))
    config = tmp_path / 'run.json'; config.write_text(json.dumps({'master_h5ad': str(master), 'master_manifest': str(final)}))
    monkeypatch.setattr(prior, 'guard_device', lambda _: pytest.fail('must not touch GPU before final integration'))
    with pytest.raises(ValueError, match='manifest.complete'):
        prior.prepare_prior(config, tmp_path / 'prior')
    assert not (tmp_path / 'prior').exists()


def test_gpu_guard_excludes_other_physical_devices(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1')
    with pytest.raises(ValueError, match='physical GPU0'):
        prior.guard_device('cuda:0')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(ValueError, match='physical GPU0'):
        prior.guard_device('cuda:1')
    prior.guard_device('cpu')


def test_gpu_guard_accepts_only_verified_physical_gpu0_uuid(monkeypatch):
    identity = 'GPU-00000000-0000-4000-8000-000000000003'
    monkeypatch.setattr(prior, 'physical_gpu0_uuid', lambda: identity)
    monkeypatch.setattr(prior.torch.cuda, 'is_available', lambda: True)
    selected = []; monkeypatch.setattr(prior.torch.cuda, 'set_device', selected.append)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', identity)
    prior.guard_device('cuda:0')
    assert selected == [0]
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', 'GPU-00000000-0000-4000-8000-000000000004')
    with pytest.raises(ValueError, match='physical GPU0'):
        prior.guard_device('cuda:0')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', identity + ',1')
    with pytest.raises(ValueError, match='physical GPU0'):
        prior.guard_device('cuda:0')


def test_biobert_asset_manifest_cannot_replace_official_weight_hash(tmp_path):
    files = [{'file': name, 'bytes': 1, 'sha256': 'fabricated'}
        for name in ['config.json', 'vocab.txt', 'pytorch_model.bin']]
    (tmp_path / 'asset_manifest.json').write_text(json.dumps({
        'model': prior.BIOBERT_MODEL, 'revision': prior.BIOBERT_REVISION, 'files': files}))
    with pytest.raises(ValueError, match='weight SHA256'):
        prior.verify_biobert_assets(tmp_path)


def fixture_run(tmp_path, monkeypatch):
    genes = [f'ENSG{i:011d}' for i in range(1, 7)] + ['SYMBOL::UNRESOLVED']
    var = pd.DataFrame({'symbol': ['A', 'B', 'C', 'D', 'E', 'F', 'UNRESOLVED']}, index=genes)
    master = tmp_path / 'master.h5ad'
    ad.AnnData(sparse.csr_matrix(np.ones((3, len(genes)), dtype=np.int32)), var=var).write_h5ad(master)
    final = tmp_path / 'integration.json'
    final.write_text(json.dumps({'complete': True, 'merge': {'complete': True,
        'output': str(master), 'shape': [3, len(genes)], 'counts_location': 'X',
        'normalization': 'none', 'var_order_sha256': prior.order_sha(genes)}}))
    summaries = tmp_path / 'summaries.json'; summaries.write_text(json.dumps({'A': 'Function A'}))
    reference = tmp_path / 'reference.json'
    reference.write_text(json.dumps({'symbol_to_ids': {s: [g] for g, s in zip(genes, var.symbol)}}))
    source = tmp_path / 'mapkg.csv'
    source.write_text('Gene stable ID 1,Gene stable ID 2,relation\n' +
        f'{genes[0]},{genes[1]},directly interacts with (with confidence: 0.8)\n' +
        f'{genes[1]},{genes[2]},colocalizes with (with confidence: 0.5)\n' +
        f'{genes[2]},{genes[3]},directly interacts with (with confidence: 0.9)\n')
    helpers = prior.source_helpers()
    monkeypatch.setattr(helpers, 'pinned_sources', lambda *_a, **_k: (source, {'revision': prior.MAPKG_REVISION}))
    monkeypatch.setattr(prior, 'source_helpers', lambda: helpers)
    monkeypatch.setattr(prior, 'verify_biobert_assets', lambda _: {'fixture_only': True})
    calls = []
    def fake_encode(ids, texts, path, **kwargs):
        calls.append(kwargs)
        return np.random.default_rng(71).normal(size=(len(ids), 768)).astype(np.float32), {
            'frozen': True, 'do_lower_case': kwargs['do_lower_case'], 'fixture_only': True}
    monkeypatch.setattr(prior, 'encode_descriptions', fake_encode)
    config = tmp_path / 'run.json'
    config.write_text(json.dumps({'master_h5ad': str(master), 'master_manifest': str(final),
        'gene_summaries': str(summaries), 'gene_reference': str(reference),
        'first_encoder_updates': 2, 'first_encoder_hidden_dim': 8, 'first_encoder_layers': 2,
        'primary_seed': 71}))
    return config, genes, calls


def test_cpu_fixture_trains_graph_exports_every_gene_and_verifies_resume(tmp_path, monkeypatch):
    config, genes, calls = fixture_run(tmp_path, monkeypatch)
    output = tmp_path / 'prior'; progress = []
    report = prior.prepare_prior(config, output, device='cpu', progress=progress.append)
    assert report['complete'] and report['pretraining_updates'] == 2
    assert report['diagnosis_labels_used'] is False and report['patient_expression_used'] is False
    assert report['all_master_genes_retained'] and report['graph']['isolated_genes'] == 3
    assert calls[0]['do_lower_case'] is False and calls[0]['local_files_only'] is True
    with np.load(output / 'frozen_gene_prior.npz', allow_pickle=False) as archive:
        assert archive['gene_ids'].tolist() == genes
        assert archive['embeddings'].shape == (len(genes), 8)
        assert np.isfinite(archive['embeddings']).all()
    table = pd.read_csv(output / 'first_encoder/training.tsv', sep='\t')
    assert len(table) == 2 and table['loss'].notna().all()
    assert {p['status'] for p in progress} >= {'encoding_BioBERT', 'pretraining_GNN', 'complete'}
    assert prior.prepare_prior(config, output, device='cpu') == report
    # Exact output integrity must still be checked when resuming a completed run.
    (output / 'nodes.tsv').write_text('tampered')
    with pytest.raises(ValueError, match='output changed'):
        prior.prepare_prior(config, output, device='cpu')


def test_final_gene_order_hash_mismatch_is_not_silently_reordered(tmp_path, monkeypatch):
    config, _, _ = fixture_run(tmp_path, monkeypatch)
    cfg = json.loads(config.read_text()); path = Path(cfg['master_manifest'])
    final = json.loads(path.read_text()); final['merge']['var_order_sha256'] = 'wrong'; path.write_text(json.dumps(final))
    with pytest.raises(ValueError, match='gene order'):
        prior.prepare_prior(config, tmp_path / 'prior', device='cpu')
    assert json.loads((tmp_path / 'prior/prior_status.json').read_text())['status'] == 'failed'
