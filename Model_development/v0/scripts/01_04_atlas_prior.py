#!/usr/bin/env python3
"""Prepare v0's frozen prior from an explicitly gene-only atlas universe.

API: prepare_atlas_prior(gene_universe_manifest, config_path, output_dir,
                        device='cuda:0', progress=None)
CLI: atlas_prior.py --gene-universe MANIFEST --config CONFIG --output DIRECTORY

The manifest is NOT a clinical/counts master. It must contain schema_version=1,
complete=true, gene_universe_only=true, genes_path, var_tsv_sha256, gene_count,
gene_orderhash (SHA256 of newline-joined gene IDs), and source_var_hashes (a
dataset-name -> original var SHA256 object). The TSV requires gene_id and may
provide symbol. Counts, labels, cells, and clinical-master completion gates are
never read or fabricated. All genes, identifier-only nodes and isolates remain.

BioBERT and MAP-KG verification/graph interpretation are the original v0 helpers;
only the standalone gene-universe input contract is new. No asset downloads.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'scripts'))
sys.path.insert(0, str(HERE / 'src'))
from prepare_prior import (ARCHIVE, PROJECT, MAPKG_REVISION, fingerprint, guard_device,
    node_table, order_sha, sha, source_helpers, verify_biobert_assets, write_json)
from biobert_graph_contrastive.pipeline import load_prior, pretrain_prior
from biobert_graph_contrastive.priors import encode_descriptions, load_feature_cache, save_feature_cache

SHA256 = re.compile(r'[0-9a-f]{64}\Z')
OUTPUTS = ['frozen_gene_prior.npz', 'nodes.tsv', 'edges.tsv', 'edge_evidence.tsv',
    'graph_profile.json', 'biobert_gene_features.npz', 'biobert_gene_features.json',
    'first_encoder/first_encoder.pt', 'first_encoder/gene_embeddings.npy',
    'first_encoder/genes.tsv', 'first_encoder/training.tsv',
    'first_encoder/manifest.json', 'first_encoder/graph_evidence.json']


def load_gene_universe(manifest_path):
    """Validate a gene metadata contract without requiring or opening counts."""
    path = Path(manifest_path).resolve()
    manifest_hash = sha(path)
    manifest = json.loads(path.read_text())
    if manifest.get('schema_version') != 1 or manifest.get('complete') is not True:
        raise ValueError('gene-universe manifest requires schema_version=1 and complete=true')
    if manifest.get('gene_universe_only') is not True or manifest.get('clinical_master') is True:
        raise ValueError('require explicit gene_universe_only=true; a clinical master is not this input contract')
    for key in ['genes_path', 'var_tsv_sha256', 'gene_count', 'gene_orderhash', 'source_var_hashes']:
        if key not in manifest:
            raise ValueError(f'gene-universe manifest missing {key}')
    hashes = manifest['source_var_hashes']
    if not isinstance(hashes, dict) or not hashes or any(
            not isinstance(key, str) or not key.strip() or not isinstance(value, str)
            or not SHA256.fullmatch(value) for key, value in hashes.items()):
        raise ValueError('source_var_hashes must map dataset names to original var SHA256 strings')
    for key in ('var_tsv_sha256', 'gene_orderhash'):
        if not isinstance(manifest[key], str) or not SHA256.fullmatch(manifest[key]):
            raise ValueError(f'invalid {key} SHA256')
    genes_path = Path(manifest['genes_path'])
    if not genes_path.is_absolute():
        genes_path = path.parent / genes_path
    genes_path = genes_path.resolve()
    if genes_path.suffix != '.tsv':
        raise ValueError('genes_path must be a gene-only TSV, not a counts/H5AD input')
    if sha(genes_path) != manifest['var_tsv_sha256']:
        raise ValueError('gene-universe var TSV SHA256 mismatch')
    table = pd.read_csv(genes_path, sep='\t', dtype=str, keep_default_na=False)
    if 'gene_id' not in table or table.columns.duplicated().any():
        raise ValueError('gene TSV requires a unique gene_id column')
    # Only metadata used by v0's audited node_table is allowed into encoding.
    genes = table.gene_id.tolist()
    if not genes or len(set(genes)) != len(genes) or any(not gene or gene != gene.strip() for gene in genes):
        raise ValueError('gene TSV requires unique nonempty gene IDs without surrounding whitespace')
    if type(manifest['gene_count']) is not int or manifest['gene_count'] != len(genes):
        raise ValueError('gene_count differs from the complete supplied gene universe')
    if order_sha(genes) != manifest['gene_orderhash']:
        raise ValueError('gene order hash mismatch; silent reordering or dropping genes is forbidden')
    var = pd.DataFrame(index=pd.Index(genes, name='gene_id'))
    if 'symbol' in table:
        var['symbol'] = table.symbol.to_numpy()
    identity = dict(manifest_path=str(path), manifest_sha256=manifest_hash,
        genes_path=str(genes_path), var_tsv_sha256=manifest['var_tsv_sha256'],
        gene_count=len(genes), gene_orderhash=manifest['gene_orderhash'],
        source_var_hashes=hashes, gene_universe_only=True, clinical_master=False)
    if sha(path) != manifest_hash or sha(genes_path) != manifest['var_tsv_sha256']:
        raise ValueError('gene-universe inputs changed while validating')
    return var, identity


def settings_from_config(config):
    globals_ = config.get('globals', {})
    if not isinstance(globals_, dict):
        raise ValueError('config globals must be an object')
    required = dict(first_encoder_updates=1000, first_encoder_hidden_dim=128,
                    first_encoder_layers=2, primary_seed=20261126)
    for key, default in required.items():
        values = [scope[key] for scope in (config, globals_) if key in scope]
        if len(set(map(str, values))) > 1:
            raise ValueError(f'conflicting global/top-level config: {key}')
        value = values[0] if values else default
        if type(value) is not int or value != default:
            raise ValueError(f'v0 atlas prior requires {key}={default}')
    batch_values = [scope['biobert_batch_size'] for scope in (config, globals_) if 'biobert_batch_size' in scope]
    if len(set(map(str, batch_values))) > 1:
        raise ValueError('conflicting BioBERT batch sizes')
    batch_size = batch_values[0] if batch_values else 16
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('biobert_batch_size must be a positive integer')
    return dict(**required, biobert_batch_size=batch_size, dropout=.1,
                biobert_max_length=256, learning_rate=.001, mask_fraction=.2,
                relation_weight=1., description_weight=1.)


def source_inputs(config, config_path):
    assets = config.get('assets', {})
    if not isinstance(assets, dict):
        raise ValueError('config assets must be an object')
    defaults = dict(biobert_assets=ARCHIVE / 'assets/biobert_base_cased_v1_2',
        mapkg_assets=ARCHIVE / 'assets/mapkg_20261126',
        gene_summaries=PROJECT / 'LLM_pilot/assets/GenePT/official/NCBI_UniProt_summary_of_genes.json',
        gene_reference=PROJECT / 'Data/metadata/frozen_gene_reference_20261126.json')
    paths = {}
    for key, default in defaults.items():
        def resolve(value):
            value = Path(value)
            return (value if value.is_absolute() else config_path.parent / value).resolve()
        choices = [resolve(scope[key]) for scope in (config, assets) if key in scope]
        if len(set(choices)) > 1:
            raise ValueError(f'conflicting global/assets source paths: {key}')
        paths[key] = choices[0] if choices else Path(default).resolve()
    source = source_helpers()
    csv_path, graph_source = source.pinned_sources(paths['mapkg_assets'], MAPKG_REVISION, check=True)
    biobert_source = verify_biobert_assets(paths['biobert_assets'])
    hashes = dict(mapkg_csv=sha(csv_path), gene_summaries=sha(paths['gene_summaries']),
                  gene_reference=sha(paths['gene_reference']))
    if graph_source.get('source_sha256') and hashes['mapkg_csv'] != graph_source['source_sha256']:
        raise ValueError('MAP-KG source hash differs from pinned source provenance')
    code = {'atlas_prior.py': Path(__file__), 'prepare_prior.py': HERE / 'scripts/prepare_prior.py',
            'audited_mapkg_source.py': ARCHIVE / 'scripts/prepare_mapkg_assets.py',
            **{name: HERE / 'src/biobert_graph_contrastive' / name
               for name in ['graph.py', 'model.py', 'pipeline.py', 'priors.py']}}
    return paths, source, csv_path, graph_source, biobert_source, hashes, {name: sha(path) for name, path in code.items()}


def validate_completed(output, run_identity):
    path = output / 'prior_manifest.json'
    if not path.exists():
        return None
    manifest = json.loads(path.read_text())
    if manifest.get('complete') is not True:
        raise ValueError('existing prior manifest is incomplete; preserve and inspect it before retrying')
    if manifest.get('run_identity') != run_identity:
        raise ValueError('existing atlas prior identity mismatch: gene order/config/source hashes changed')
    if set(manifest.get('outputs_sha256', {})) != set(OUTPUTS):
        raise ValueError('completed atlas prior output inventory is incomplete')
    for name, expected in manifest['outputs_sha256'].items():
        if sha(output / name) != expected:
            raise ValueError(f'completed atlas prior output changed: {name}')
    return manifest


def prepare_atlas_prior(gene_universe_manifest, config_path, output_dir, device='cuda:0', progress=None):
    var, universe = load_gene_universe(gene_universe_manifest)
    config_path = Path(config_path).resolve()
    config_hash = sha(config_path)
    config = json.loads(config_path.read_text())
    settings = settings_from_config(config)
    paths, source, csv_path, graph_source, biobert_source, source_hashes, code_hashes = source_inputs(config, config_path)
    run_identity = dict(gene_universe=universe, config_path=str(config_path), config_sha256=config_hash,
        settings=settings, source_hashes=source_hashes, MAPKG_source=graph_source,
        BioBERT_source=biobert_source, code_sha256=code_hashes)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'atlas_prior.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = validate_completed(output, run_identity)
        if complete is not None:
            return complete
        identity_path = output / 'prior_run_identity.json'
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != run_identity:
                raise ValueError('partial atlas prior identity mismatch; existing artifacts preserved')
        elif any(path.name != 'atlas_prior.lock' for path in output.iterdir()):
            raise ValueError('existing atlas prior files lack run provenance; preserved without overwrite')
        else:
            write_json(identity_path, run_identity)
        guard_device(device)
        started = time.monotonic()
        state = dict(model_name='v0', stage='atlas_gene_prior', pid=os.getpid(),
            device=str(device), gene_universe_only=True, clinical_master=False,
            diagnosis_labels_used=False, patient_expression_used=False, BioBERT_updated=False)

        def status(**updates):
            state.update(updates, updated_utc=datetime.now(timezone.utc).isoformat(),
                         elapsed_seconds=time.monotonic() - started)
            write_json(output / 'prior_status.json', state)
            if progress is not None:
                progress(dict(state))

        try:
            status(status='preparing_graph', gene_count=len(var))
            reference = json.loads(paths['gene_reference'].read_text())
            nodes, node_profile = node_table(var, json.loads(paths['gene_summaries'].read_text()),
                                           symbol_to_ids=reference['symbol_to_ids'])
            genes = nodes.gene_id.tolist()
            nodes.to_csv(output / 'nodes.tsv', sep='\t', index=False)
            edges, raw_profile = source.profile_source(csv_path)
            if not raw_profile['conversion_allowed']:
                raise ValueError('unrecognized MAP-KG relation; graph conversion stopped')
            graph, evidence, graph_profile = source.graph_tables(edges, genes,
                nodes.description_available.tolist(), graph_source)
            evidence = evidence.replace(b'both_endpoints_in_HJL', b'both_endpoints_in_gene_universe').replace(
                b'outside_HJL_gene_universe', b'outside_atlas_gene_universe')
            graph_profile['source_row_status_counts'] = {name.replace('HJL', 'atlas'): value
                for name, value in graph_profile['source_row_status_counts'].items()}
            graph_profile.update(edge_policy='audited undirected MAP-KG; exact supplied stable IDs; all gene-universe nodes retained',
                                 canonical_order='u < v in unchanged supplied gene-universe order')
            (output / 'edges.tsv').write_bytes(graph)
            (output / 'edge_evidence.tsv').write_bytes(evidence)
            write_json(output / 'graph_profile.json', dict(source=graph_source, raw=raw_profile, graph=graph_profile))
            if graph_profile['canonical_undirected_edges'] < 2:
                raise ValueError('fewer than two curated relations; cannot pretrain the v0 gene GNN')
            del edges, graph, evidence, var
            feature_path = output / 'biobert_gene_features.npz'
            node_hash = sha(output / 'nodes.tsv')
            status(status='encoding_BioBERT', encoded_genes=0)
            if feature_path.exists():
                cached_genes, text, metadata = load_feature_cache(feature_path)
                if cached_genes != genes or metadata.get('node_table_sha256') != node_hash or metadata.get('do_lower_case') is not False:
                    raise ValueError('existing BioBERT cache gene order/descriptions differ')
                if metadata.get('verified_official_assets') != biobert_source:
                    raise ValueError('existing BioBERT cache source assets differ')
                del text
            else:
                def encoding_progress(done, total):
                    if done == total or done % 256 == 0:
                        status(encoded_genes=done, gene_count=total)
                text, metadata = encode_descriptions(genes, nodes.description.tolist(), paths['biobert_assets'],
                    batch_size=settings['biobert_batch_size'], max_length=256, device=device,
                    local_files_only=True, do_lower_case=False, progress=encoding_progress)
                metadata.update(node_table_sha256=node_hash, verified_official_assets=biobert_source)
                save_feature_cache(feature_path, genes, text, metadata)
                del text
            if str(device).startswith('cuda'):
                torch.cuda.empty_cache()
            updates = settings['first_encoder_updates']
            encoder = output / 'first_encoder'
            checkpoint = encoder / 'first_encoder.pt'
            required = [Path(name).name for name in OUTPUTS if name.startswith('first_encoder/')]
            status(status='pretraining_GNN', target_updates=updates, completed_updates=0)
            if all((encoder / name).exists() for name in required):
                saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                expected_kwargs = dict(hidden_dim=settings['first_encoder_hidden_dim'], layers=settings['first_encoder_layers'], dropout=.1)
                if saved['updates'] != updates or saved['gene_ids'] != genes or saved['model_kwargs'] != expected_kwargs:
                    raise ValueError('existing first-encoder gene order/updates/architecture differ')
                if saved['feature_cache_sha256'] != sha(feature_path) or saved['edges_sha256'] != sha(output / 'edges.tsv') or saved['training_settings']['seed'] != settings['primary_seed']:
                    raise ValueError('existing first-encoder input hashes/seed differ')
                del saved
            else:
                if encoder.exists():
                    # The original pretrainer has no optimizer-resume checkpoint.
                    encoder.rename(output / f'first_encoder.interrupted.{time.time_ns()}')
                def training_progress(step, record):
                    if step == 1 or step % 10 == 0 or step == updates:
                        status(completed_updates=step, latest_losses=record)
                checkpoint = pretrain_prior(feature_path, output / 'edges.tsv', encoder,
                    steps=updates, hidden_dim=settings['first_encoder_hidden_dim'],
                    layers=settings['first_encoder_layers'], seed=settings['primary_seed'],
                    device=device, progress=training_progress)
            prior, restored_genes, checkpoint_data = load_prior(checkpoint)
            vectors = prior().cpu().numpy()
            if restored_genes != genes or vectors.shape != (len(genes), settings['first_encoder_hidden_dim']):
                raise ValueError('frozen prior gene order/dimensions differ from complete gene universe')
            if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any() or any(p.requires_grad for p in prior.parameters()):
                raise ValueError('exported gene prior must be frozen, finite and nonzero for every node')
            target = output / 'frozen_gene_prior.npz'
            temporary = target.with_name(target.name + '.partial')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, gene_ids=np.asarray(genes, dtype=str), embeddings=vectors.astype(np.float32))
            temporary.replace(target)
            _, after = load_gene_universe(gene_universe_manifest)
            if after != universe or sha(config_path) != config_hash:
                raise RuntimeError('gene universe or config changed during prior preparation')
            _, _, _, graph_after, biobert_after, hashes_after, code_after = source_inputs(config, config_path)
            if (graph_after, biobert_after, hashes_after, code_after) != (graph_source, biobert_source, source_hashes, code_hashes):
                raise RuntimeError('source assets or prior code changed during preparation')
            manifest = dict(schema_version=1, model_name='v0', complete=True,
                gene_universe_only=True, clinical_master=False, counts_qc_completion_claimed=False,
                run_identity=run_identity, gene_count=len(genes), embedding_shape=list(vectors.shape),
                gene_orderhash=order_sha(genes), gene_order_sha256_newline=order_sha(genes),
                all_gene_universe_genes_retained=True, source_var_hashes=universe['source_var_hashes'],
                nodes=node_profile, graph=graph_profile, MAPKG_source=graph_source,
                BioBERT_source=biobert_source, source_hashes=source_hashes, code_sha256=code_hashes,
                pretraining_updates=checkpoint_data['updates'], first_encoder_frozen_export_verified=True,
                diagnosis_labels_used=False, patient_expression_used=False, BioBERT_updated=False,
                losses='masked relation BCE + cosine description reconstruction; equal weights',
                sampling_note='unobserved pairs are not proven biological negatives',
                outputs_sha256={name: sha(output / name) for name in OUTPUTS},
                prior_path=str(target), elapsed_seconds=time.monotonic() - started)
            write_json(output / 'prior_manifest.json', manifest)
            status(status='complete', completed_updates=updates, prior_path=str(target))
            return manifest
        except BaseException as error:
            status(status='failed', error=repr(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gene-universe', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    manifest = prepare_atlas_prior(args.gene_universe, args.config, args.output, device=args.device)
    print(json.dumps(dict(complete=manifest['complete'], gene_count=manifest['gene_count'],
                          prior_path=manifest['prior_path']), ensure_ascii=False))


if __name__ == '__main__':
    main()
