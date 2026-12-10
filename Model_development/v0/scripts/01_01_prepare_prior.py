#!/usr/bin/env python3
"""Build v0's diagnosis-free, full-master BioBERT / gene-graph prior on GPU0.

The completed integrated master is a hard input gate. Only its var table is
read: expression, diagnoses and donor partitions do not enter this stage.
Existing pinned source assets are reused read-only, with their hashes checked.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
from anndata._io.specs import read_elem

HERE = Path(__file__).resolve().parents[1]
PROJECT = HERE.parents[1]
ARCHIVE = HERE / 'archive/initial_prototype_20261126'
sys.path.insert(0, str(HERE / 'src'))
sys.path.insert(0, str(HERE / 'scripts'))
from biobert_graph_contrastive.pipeline import pretrain_prior, load_prior
from biobert_graph_contrastive.priors import encode_descriptions, save_feature_cache, load_feature_cache
from data_preparation import require_final_master

BIOBERT_MODEL = 'dmis-lab/biobert-base-cased-v1.2'
BIOBERT_REVISION = '67c9c25b46986521ca33df05d8540da1210b3256'
BIOBERT_WEIGHT_SHA256 = '70681f9fcd099d9d3c17680e6b885d986b2684a07eba84673b8fbc2431b0bd25'
MAPKG_REVISION = '2a9af1bd2645fef86fab495b85a1b08a52356e26'
ENSEMBL = re.compile(r'ENSG[0-9]{11}\Z')


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 << 20), b''): value.update(block)
    return value.hexdigest()


def order_sha(genes):
    return hashlib.sha256('\n'.join(map(str, genes)).encode()).hexdigest()


def fingerprint(path):
    value = Path(path).stat()
    return {'path': str(Path(path).resolve()), 'size_bytes': value.st_size,
        'mtime_ns': value.st_mtime_ns, 'inode': value.st_ino}


def source_helpers():
    """Use the audited original relation parser without importing its CLI."""
    path = ARCHIVE / 'scripts/prepare_mapkg_assets.py'
    spec = importlib.util.spec_from_file_location('v0_audited_mapkg_source', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def node_table(var, summaries, *, symbol_to_ids=None):
    """Keep exact master order, withholding functional text on ambiguous IDs.

    Every SYMBOL:: node remains present with literal identifier text. For ENSG
    nodes, a functional summary requires an exact, unambiguous symbol-to-ID
    mapping, not case folding, alias completion, or generated descriptions.
    """
    genes = var.index.astype(str).tolist()
    if not genes or len(set(genes)) != len(genes) or any(not g.strip() for g in genes):
        raise ValueError('master var must contain unique nonempty gene IDs')
    if not isinstance(summaries, dict) or any(not isinstance(v, str) for v in summaries.values()):
        raise ValueError('summary source must be a symbol-to-text dictionary')
    symbols = var['symbol'].astype(object).fillna('').astype(str).tolist() if 'symbol' in var else [''] * len(genes)
    known_symbols = Counter(symbol for symbol in symbols if symbol)
    rows = []; categories = Counter()
    for gene, symbol in zip(genes, symbols):
        if not ENSEMBL.fullmatch(gene): reason = 'unresolved_gene_identifier'
        elif not symbol: reason = 'missing_symbol'
        elif known_symbols[symbol] != 1: reason = 'ambiguous_symbol_in_master'
        elif symbol_to_ids is not None and list(symbol_to_ids.get(symbol, ())) != [gene]:
            reason = 'symbol_not_uniquely_matched_to_this_ensembl'
        else: reason = ''
        value = summaries.get(symbol)
        functional = not reason and value is not None and bool(value.strip()) and value.strip() != f'Gene Symbol {symbol}'
        if functional:
            description = value.strip(); reason = 'functional_summary_exact_unambiguous_symbol'
        else:
            reason = reason or ('missing_exact_symbol_summary' if value is None or not value.strip() else 'source_symbol_only')
            description = f'Gene ID {gene}' + (f' Gene Symbol {symbol}' if symbol else '') + ' [functional description unavailable]'
        categories[reason] += 1
        rows.append({'gene_id': gene, 'description': description, 'symbol': symbol,
            'description_available': bool(functional), 'description_source': reason})
    table = pd.DataFrame(rows)
    profile = {'genes': len(genes), 'all_master_genes_retained': True,
        'gene_order_sha256_newline': order_sha(genes), 'description_categories': dict(categories),
        'functional_description_genes': int(table.description_available.sum()),
        'identifier_only_genes': int((~table.description_available).sum()),
        'generated_functional_descriptions': False,
        'SYMBOL_nodes_functional_text_policy': 'literal names/IDs only; no ambiguous functional assignment',
        'lookup': 'exact unique symbol-to-stable-ENSG correspondence; no aliases/case folding'}
    return table, profile


def verify_biobert_assets(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'asset_manifest.json').read_text())
    if manifest.get('model') != BIOBERT_MODEL or manifest.get('revision') != BIOBERT_REVISION:
        raise ValueError('BioBERT manifest differs from the pinned official checkpoint')
    required = {'config.json', 'vocab.txt', 'pytorch_model.bin'}
    files = {entry['file']: entry for entry in manifest.get('files', [])}
    if not required <= set(files): raise ValueError('BioBERT asset manifest is incomplete')
    if files['pytorch_model.bin'].get('sha256') != BIOBERT_WEIGHT_SHA256:
        raise ValueError('BioBERT weight SHA256 differs from the pinned official revision')
    for name in required:
        path = directory / name; entry = files[name]
        if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
            raise ValueError(f'BioBERT source asset hash mismatch: {name}')
    return {'model': BIOBERT_MODEL, 'revision': BIOBERT_REVISION,
        'manifest_path': str(directory / 'asset_manifest.json'),
        'manifest_sha256': sha(directory / 'asset_manifest.json'),
        'files': [files[name] for name in sorted(required)], 'do_lower_case': False}


def physical_gpu0_uuid():
    result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=uuid', '--format=csv,noheader'],
        check=True, capture_output=True, text=True, timeout=10)
    identity = result.stdout.strip()
    if not re.fullmatch(r'GPU-[0-9a-fA-F-]+', identity):
        raise RuntimeError('could not verify physical GPU0 UUID')
    return identity


def guard_device(device):
    if str(device) == 'cpu': return
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if str(device) != 'cuda:0' or not (visible == '0' or
            (visible.startswith('GPU-') and visible == physical_gpu0_uuid())):
        raise ValueError('GPU execution requires cuda:0 with CUDA_VISIBLE_DEVICES=0 or the verified physical GPU0 UUID')
    if not torch.cuda.is_available(): raise RuntimeError('physical GPU0 requested but CUDA is unavailable')
    torch.cuda.set_device(0)


def validate_completed(output, config, master_identity):
    manifest_path = Path(output) / 'prior_manifest.json'
    if not manifest_path.exists(): return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('complete') is not True: raise ValueError('prior manifest exists but is incomplete')
    if manifest.get('master_identity') != master_identity or manifest.get('config_sha256') != sha(config):
        raise ValueError('existing prior does not match this final master/configuration')
    for name, expected in manifest['outputs_sha256'].items():
        if sha(Path(output) / name) != expected: raise ValueError(f'completed prior output changed: {name}')
    return manifest


def prepare_prior(config_path, output_dir, *, device='cuda:0', progress=None):
    config_path = Path(config_path).resolve(); config = json.loads(config_path.read_text())
    master = Path(config['master_h5ad']).resolve()
    final, merge = require_final_master(master, config['master_manifest'])
    before = fingerprint(master); config_sha256 = sha(config_path)
    master_manifest_sha256 = sha(config['master_manifest'])
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    complete = validate_completed(output, config_path, before)
    if complete is not None:
        if complete.get('master_manifest_sha256') != master_manifest_sha256:
            raise ValueError('final integration manifest changed after prior preparation')
        return complete
    guard_device(device); torch.set_num_threads(2)
    status_path = output / 'prior_status.json'; started = time.monotonic()
    state = {'model_name': 'v0', 'stage': 'gene_prior', 'status': 'initializing',
        'pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat(),
        'physical_gpu': 0 if str(device).startswith('cuda') else None, 'device': str(device),
        'diagnosis_labels_used': False, 'patient_expression_used': False, 'BioBERT_updated': False}
    def status(**updates):
        state.update(updates); state['elapsed_seconds'] = time.monotonic() - started
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(status_path, state)
        if progress is not None: progress(dict(state))
    status()
    try:
        with h5py.File(master, 'r') as handle:
            var = read_elem(handle['var'])
            if tuple(map(int, handle['X'].attrs['shape'])) != tuple(merge['shape']):
                raise ValueError('master shape differs from the completed integration manifest')
        if merge.get('var_order_sha256') and order_sha(var.index.astype(str)) != merge['var_order_sha256']:
            raise ValueError('master gene order differs from final manifest')
        summaries_path = Path(config.get('gene_summaries', PROJECT / 'LLM_pilot/assets/GenePT/official/NCBI_UniProt_summary_of_genes.json'))
        reference_path = Path(config.get('gene_reference', PROJECT / 'Data/metadata/frozen_gene_reference_20261126.json'))
        reference = json.loads(reference_path.read_text())
        nodes, node_profile = node_table(var, json.loads(summaries_path.read_text()), symbol_to_ids=reference['symbol_to_ids'])
        nodes.to_csv(output / 'nodes.tsv', sep='\t', index=False)
        genes = nodes.gene_id.tolist()
        source = source_helpers()
        graph_dir = Path(config.get('mapkg_assets', ARCHIVE / 'assets/mapkg_20261126'))
        csv_path, graph_provenance = source.pinned_sources(graph_dir, MAPKG_REVISION, check=True)
        edges, raw_profile = source.profile_source(csv_path)
        if not raw_profile['conversion_allowed']: raise ValueError('unrecognized MAP-KG relation; conversion stopped')
        graph, evidence, graph_profile = source.graph_tables(edges, genes, nodes.description_available.tolist(), graph_provenance)
        # The audited helper originated on HJL; outputs now describe the full
        # integrated master, including sources absent from that initial cohort.
        evidence = evidence.replace(b'both_endpoints_in_HJL', b'both_endpoints_in_master').replace(b'outside_HJL_gene_universe', b'outside_master_gene_universe')
        graph_profile['source_row_status_counts'] = {name.replace('HJL', 'master'): value
            for name, value in graph_profile['source_row_status_counts'].items()}
        graph_profile['edge_policy'] = 'audited undirected MAP-KG relations; both endpoints exact master stable IDs; all master nodes retained'
        graph_profile['canonical_order'] = 'u < v by unchanged final-master var order'
        (output / 'edges.tsv').write_bytes(graph); (output / 'edge_evidence.tsv').write_bytes(evidence)
        write_json(output / 'graph_profile.json', {'source': graph_provenance, 'raw': raw_profile, 'graph': graph_profile})
        if graph_profile['canonical_undirected_edges'] < 2: raise ValueError('fewer than two curated gene relations; cannot pretrain')
        del edges, graph, evidence, var
        biobert_dir = Path(config.get('biobert_assets', ARCHIVE / 'assets/biobert_base_cased_v1_2'))
        biobert_provenance = verify_biobert_assets(biobert_dir)
        feature_path = output / 'biobert_gene_features.npz'
        status(status='encoding_BioBERT', gene_count=len(genes), encoded_genes=0)
        node_hash = sha(output / 'nodes.tsv')
        if feature_path.exists():
            cached_genes, text, cached_metadata = load_feature_cache(feature_path)
            if cached_genes != genes or cached_metadata.get('node_table_sha256') != node_hash or cached_metadata.get('do_lower_case') is not False:
                raise ValueError('existing BioBERT cache differs from current ordered descriptions')
            if cached_metadata.get('verified_official_assets') != biobert_provenance:
                raise ValueError('BioBERT cache was produced from different source assets')
            del text
        else:
            def encoding_progress(done, total):
                if done == total or done % 256 == 0: status(encoded_genes=done, gene_count=total)
            text, metadata = encode_descriptions(genes, nodes.description.tolist(), biobert_dir,
                batch_size=int(config.get('biobert_batch_size', 16)), max_length=256,
                device=device, local_files_only=True, do_lower_case=False, progress=encoding_progress)
            metadata.update(node_table_sha256=node_hash, verified_official_assets=biobert_provenance)
            save_feature_cache(feature_path, genes, text, metadata); del text
        if str(device).startswith('cuda'): torch.cuda.empty_cache()
        updates = int(config.get('first_encoder_updates', 1000))
        status(status='pretraining_GNN', target_updates=updates, completed_updates=0)
        encoder_dir = output / 'first_encoder'
        checkpoint = encoder_dir / 'first_encoder.pt'
        encoder_outputs = ['first_encoder.pt', 'gene_embeddings.npy', 'genes.tsv', 'training.tsv', 'manifest.json', 'graph_evidence.json']
        if all((encoder_dir / name).exists() for name in encoder_outputs):
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            if saved['updates'] != updates or saved['gene_ids'] != genes or saved['feature_cache_sha256'] != sha(feature_path) or saved['edges_sha256'] != sha(output / 'edges.tsv'):
                raise ValueError('existing first-encoder checkpoint differs from this run')
            requested = {'hidden_dim': int(config.get('first_encoder_hidden_dim', 128)),
                'layers': int(config.get('first_encoder_layers', 2)), 'dropout': .1}
            if saved['model_kwargs'] != requested:
                raise ValueError('existing first-encoder architecture differs from this run')
            del saved
        else:
            if encoder_dir.exists():
                # Interrupted pretraining has no resumable optimizer checkpoint.
                # Preserve it explicitly and redo this diagnosis-free stage.
                archived = output / ('first_encoder.interrupted.' + str(time.time_ns()))
                encoder_dir.rename(archived)
            def training_progress(step, record):
                if step == 1 or step % 10 == 0 or step == updates:
                    status(completed_updates=step, latest_losses=record)
            checkpoint = pretrain_prior(feature_path, output / 'edges.tsv', encoder_dir,
                steps=updates, hidden_dim=int(config.get('first_encoder_hidden_dim', 128)),
                layers=int(config.get('first_encoder_layers', 2)), seed=int(config.get('primary_seed', 20261126)),
                device=device, progress=training_progress)
        prior, restored_genes, checkpoint_data = load_prior(checkpoint)
        vectors = prior().cpu().numpy()
        if restored_genes != genes or vectors.shape != (len(genes), int(config.get('first_encoder_hidden_dim', 128))):
            raise ValueError('frozen prior export gene order/dimension mismatch')
        if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
            raise ValueError('frozen prior contains nonfinite or zero gene vectors')
        if any(p.requires_grad for p in prior.parameters()): raise ValueError('first encoder export is not frozen')
        prior_path = output / 'frozen_gene_prior.npz'
        temporary = output / 'frozen_gene_prior.npz.partial'
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, gene_ids=np.asarray(genes, dtype=str), embeddings=vectors.astype(np.float32))
        temporary.replace(prior_path)
        if fingerprint(master) != before: raise RuntimeError('master changed while preparing prior')
        if sha(config_path) != config_sha256 or sha(config['master_manifest']) != master_manifest_sha256:
            raise RuntimeError('configuration or final integration manifest changed during prior preparation')
        filenames = ['frozen_gene_prior.npz', 'nodes.tsv', 'edges.tsv', 'edge_evidence.tsv',
            'graph_profile.json', 'biobert_gene_features.npz', 'biobert_gene_features.json',
            'first_encoder/first_encoder.pt', 'first_encoder/gene_embeddings.npy', 'first_encoder/training.tsv']
        manifest = {'schema_version': 1, 'model_name': 'v0', 'complete': True,
            'master_identity': before, 'master_manifest_sha256': master_manifest_sha256,
            'config_sha256': config_sha256, 'gene_count': len(genes), 'embedding_shape': list(vectors.shape),
            'gene_order_sha256_newline': order_sha(genes), 'all_master_genes_retained': True,
            'nodes': node_profile, 'graph': graph_profile, 'MAPKG_source': graph_provenance,
            'BioBERT_source': biobert_provenance, 'summaries_sha256': sha(summaries_path),
            'gene_reference_sha256': sha(reference_path), 'pretraining_updates': checkpoint_data['updates'],
            'first_encoder_frozen_export_verified': True, 'diagnosis_labels_used': False,
            'patient_expression_used': False, 'BioBERT_updated': False,
            'losses': 'masked relation BCE + cosine description reconstruction; equal weights',
            'sampling_note': 'unobserved pairs are not proven biological negatives',
            'code_sha256': {'prepare_prior.py': sha(__file__),
                'audited_mapkg_source.py': sha(ARCHIVE / 'scripts/prepare_mapkg_assets.py'),
                **{name: sha(HERE / 'src/biobert_graph_contrastive' / name)
                    for name in ['graph.py', 'model.py', 'pipeline.py', 'priors.py']}},
            'outputs_sha256': {name: sha(output / name) for name in filenames},
            'prior_path': str(prior_path), 'elapsed_seconds': time.monotonic() - started}
        write_json(output / 'prior_manifest.json', manifest)
        status(status='complete', completed_updates=updates, prior_path=str(prior_path))
        return manifest
    except BaseException as error:
        status(status='failed', error=repr(error)); raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    manifest = prepare_prior(args.config, args.output, device=args.device)
    print(json.dumps({'model_name': 'v0', 'complete': manifest['complete'], 'prior': manifest['prior_path']}), flush=True)


if __name__ == '__main__': main()
