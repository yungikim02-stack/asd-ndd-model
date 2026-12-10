#!/usr/bin/env python3
"""Five-arm frozen-text comparison with audited, unchanged three-arm E1 adoption.

Original text encoders: BioBERT, LangCell and Word2Vec. New graph-retaining
controls: independent seeded random node features, and identical constant node
features. Both remove semantic descriptions. Random features retain arbitrary
node identity; constant features remove feature gene identity. Neither removes
the original graph. One bounded count pass computes all five readout matrices.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

import run_text_encoder_ablation as original
import run_full_master_ablations as base
import train_model as training
from all_brain_model import AllBrainDiseaseModel
from data_preparation import require_final_master

ROOT = Path(__file__).resolve().parents[1]
TEXT_ARMS = ('biobert', 'langcell', 'word2vec')
CONTROL_ARMS = ('no_text_random', 'no_text_constant')
ARMS = TEXT_ARMS + CONTROL_ARMS


def load_config(path, root=ROOT):
    settings = json.loads(Path(path).read_text())
    fixed = {'same_all_master_genes': 78414, 'same_all_master_cells': 20610023,
        'same_canonical_undirected_edges': 183441, 'common_text_dim': 768, 'physical_gpu': 0,
        'first_encoder_seed': 20261126, 'first_encoder_updates': 1000, 'first_encoder_hidden_dim': 128,
        'first_encoder_layers': 2, 'disease_encoder_updates': 2580, 'validation_every': 258,
        'stop_early': False, 'textless_random_seed': 20261126, 'adopt_original_three_E1': True,
        'same_original_donor_split': True, 'frozen_text_encoders': True}
    if any(settings.get(key) != value for key, value in fixed.items()):
        raise ValueError('five-arm scope or fixed scientific budgets differ from authorization')
    if tuple(settings.get('arms', ())) != ARMS or settings.get('seeds') != [20261126, 20261127, 20261128]:
        raise ValueError('all five authorized arms and exactly three fixed E2 seeds are required')
    for key in ('assets', 'output', 'report', 'logs'):
        if 'text_encoder_controls_20261130' not in original.resolve(root, settings[key]).resolve().parts:
            raise ValueError('control experiment writes must stay in its new named folders')
    return settings


def prior_identity(name, features, genes, edges, weights, settings, execution_binding):
    return {'execution_binding': execution_binding, 'variant': name,
        'features_array_sha256': base.array_sha(features), 'edges_sha256': base.array_sha(edges.numpy()),
        'weights_sha256': base.array_sha(weights.numpy()),
        'genes_sha256': hashlib.sha256('\n'.join(genes).encode()).hexdigest(),
        'settings': {key: value for key, value in settings.items() if key.startswith('first_encoder_')}}


def copy_unchanged(source, destination, digest):
    source = Path(source); destination = Path(destination)
    if base.sha(source) != digest:
        raise ValueError('adoption source bytes differ from the completed source manifest')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if base.sha(destination) != digest:
            raise ValueError('existing adopted destination bytes changed')
    else:
        temporary = destination.with_name(destination.name + '.partial')
        shutil.copyfile(source, temporary)
        if base.sha(temporary) != digest:
            raise ValueError('adoption copy failed its source checksum')
        temporary.replace(destination)
    if base.sha(source) != digest:
        raise ValueError('source changed during unchanged-byte adoption')


def adopt_prior(name, source_output, source_assets, destination, assets, genes, edges, weights,
                settings, execution_binding, progress, *, scientific_code_sha256):
    """Adopt audited completed E1 outputs without running or claiming updates.

    Only the execution binding changes. Feature array, graph, canonical gene
    order and every first_encoder_* setting must match exactly. Copied tensor
    checkpoints retain their original internal binding and are never rewritten.
    The new manifest records that binding as provenance of the adopted fit.
    """
    if name not in TEXT_ARMS:
        raise ValueError('only the three completed semantic-text priors can be adopted')
    source_output = Path(source_output); source_assets = Path(source_assets)
    destination = Path(destination); assets = Path(assets)
    source = source_output / name; feature_folder = source_assets / name
    source_manifest_path = source / 'prior_manifest.json'
    source_manifest = json.loads(source_manifest_path.read_text())
    source_identity_path = source / 'prior_identity.json'
    source_identity = json.loads(source_identity_path.read_text())
    protocol_path = source_output / 'protocol_identity.json'
    source_protocol = json.loads(protocol_path.read_text())
    for namespace in ('code_sha256', 'text_encoder_code_sha256'):
        if (not scientific_code_sha256.get(namespace)
                or source_protocol.get(namespace) != scientific_code_sha256[namespace]):
            raise ValueError('adoption shared scientific implementation code identity mismatch')
    old_binding = base.digest_json(source_protocol)
    feature_manifest_path = feature_folder / 'harmonized_features_manifest.json'
    feature_manifest = json.loads(feature_manifest_path.read_text())
    feature_file = feature_folder / 'harmonized_features.npy'
    provenance_file = feature_folder / 'encoder_provenance.json'
    if (source_manifest.get('complete') is not True or source_manifest.get('updates') != 1000
            or source_manifest.get('variant') != name or source_manifest.get('execution_binding') != old_binding
            or source_identity.get('execution_binding') != old_binding
            or source_manifest.get('prior_identity_sha256') != base.digest_json(source_identity)
            or feature_manifest.get('complete') is not True or feature_manifest.get('execution_binding') != old_binding
            or base.sha(feature_file) != feature_manifest.get('features_sha256')
            or base.sha(provenance_file) != feature_manifest.get('encoder_provenance_sha256')):
        raise ValueError('source prior/features lack completed, checksum-verified original execution provenance')
    original.validate_encoder_sources(json.loads(provenance_file.read_text()))
    features = np.load(feature_file, mmap_mode='r', allow_pickle=False)
    if (features.shape != (len(genes), 768) or features.dtype != np.float32
            or not np.isfinite(features).all() or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=2e-6)):
        raise ValueError('adopted source features must preserve all genes, dimensions and row L2 scale')
    expected = prior_identity(name, features, genes, edges, weights, settings, old_binding)
    if source_identity != expected:
        raise ValueError('adoption scientific identity mismatch: feature, graph, weights, genes or E1 settings')
    tracked = ('first_encoder.pt', 'gene_embeddings.npy', 'training.tsv')
    if set(source_manifest.get('outputs_sha256', {})) != set(tracked):
        raise ValueError('adoption requires verified checkpoint, gene embedding and complete E1 history')
    source_hashes = {key: base.sha(source / key) for key in tracked}
    if source_hashes != source_manifest['outputs_sha256']:
        raise ValueError('source prior outputs changed since their completed fit')
    checkpoint = torch.load(source / 'first_encoder.pt', map_location='cpu', weights_only=False)
    state = checkpoint['model_state_dict']
    if (checkpoint.get('updates') != 1000 or checkpoint.get('variant') != name
            or tuple(checkpoint.get('gene_ids', ())) != tuple(genes)
            or checkpoint.get('prior_identity_sha256') != base.digest_json(source_identity)
            or base.array_sha(state['text_features'].numpy()) != expected['features_array_sha256']
            or not torch.equal(state['edge_index'], edges) or not torch.equal(state['edge_weight'], weights)):
        raise ValueError('source checkpoint does not contain the exact recorded feature/graph/gene identity')
    history = pd.read_csv(source / 'training.tsv', sep='\t')
    if len(history) != 1000 or not np.array_equal(history['update'], np.arange(1, 1001)):
        raise ValueError('adopted source must contain all 1000 actual E1 update records')
    values = np.load(source / 'gene_embeddings.npy', allow_pickle=False)
    if values.shape != (len(genes), 128) or not np.isfinite(values).all():
        raise ValueError('adopted E1 export does not preserve the complete canonical gene set')
    destination.mkdir(parents=True, exist_ok=True); assets.mkdir(parents=True, exist_ok=True)
    new_identity = {**expected, 'execution_binding': execution_binding}
    new_binding = original.bind(destination / 'prior_identity.json', new_identity)
    feature_destination = assets / 'harmonized_features.npy'
    copy_unchanged(feature_file, feature_destination, feature_manifest['features_sha256'])
    copy_unchanged(provenance_file, assets / 'encoder_provenance.json', feature_manifest['encoder_provenance_sha256'])
    for filename, digest in source_hashes.items():
        copy_unchanged(source / filename, destination / filename, digest)
    adoption = {'source_execution_binding': old_binding, 'new_execution_binding': execution_binding,
        'source_prior_identity_sha256': base.digest_json(source_identity),
        'source_prior_manifest_sha256': base.sha(source_manifest_path),
        'source_protocol_identity_sha256': base.sha(protocol_path),
        'source_features_manifest_sha256': base.sha(feature_manifest_path),
        'source_outputs': {str((source / filename).resolve()): digest for filename, digest in source_hashes.items()},
        'scientific_settings_exactly_equal': True, 'tensor_bytes_rewritten': False,
        'shared_scientific_implementation_code_unchanged': True,
        'original_E1_updates_completed': 1000, 'new_E1_updates_performed_for_adoption': 0,
        'checkpoint_retains_original_internal_binding': True}
    original.durable_json(assets / 'harmonized_features_manifest.json', {**feature_manifest,
        'execution_binding': execution_binding, 'adoption': adoption})
    original.durable_json(destination / 'prior_manifest.json', {'complete': True, 'variant': name,
        'updates': 1000, 'genes': len(genes), 'canonical_edges': edges.shape[1], 'diagnosis_used': False,
        'prior_identity_sha256': new_binding, 'execution_binding': execution_binding,
        'outputs_sha256': source_hashes, 'adopted_completed_fit': True, 'adoption': adoption})
    progress('adopted_completed_E1', variant=name, source_updates=1000, new_updates=0)
    del features, checkpoint
    return values


def control_features(name, genes, folder, settings, execution_binding):
    if name not in CONTROL_ARMS:
        raise ValueError('unknown graph-retaining textless control')
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    identity = {'execution_binding': execution_binding, 'variant': name, 'gene_count': len(genes),
        'gene_order_sha256': hashlib.sha256('\n'.join(genes).encode()).hexdigest(),
        'random_seed': settings['textless_random_seed'], 'dimension': 768,
        'policy': settings[name]['feature_policy'], 'original_graph_retained': True}
    original.bind(folder / 'feature_identity.json', identity)
    marker = folder / 'harmonized_features_manifest.json'; path = folder / 'harmonized_features.npy'
    if marker.exists() and json.loads(marker.read_text()).get('complete'):
        manifest = json.loads(marker.read_text())
        if manifest.get('execution_binding') != execution_binding or base.sha(path) != manifest['features_sha256']:
            raise ValueError('textless control feature cache identity/checksum changed')
        return np.load(path, mmap_mode='r', allow_pickle=False)
    if name == 'no_text_random':
        # Independent Generator leaves E1's fixed Torch/NumPy RNG untouched.
        values = np.random.default_rng(settings['textless_random_seed']).normal(size=(len(genes), 768)).astype(np.float32)
    else:
        values = np.ones((len(genes), 768), dtype=np.float32)
    values = original.harmonize_features(values, native_dim=768)
    original.atomic_npy(path, values)
    original.durable_json(marker, {'complete': True, **identity, 'features_sha256': base.sha(path),
        'genes': len(genes), 'native_dim': 768, 'common_dim': 768,
        'canonical_gene_order_sha256': identity['gene_order_sha256'],
        'row_L2_normalization': True, 'semantic_text_used': False,
        'feature_gene_identity_available': name == 'no_text_random', 'fully_information_free': False})
    return values


def training_settings(settings):
    return training.TrainingSettings(max_updates=2580, validation_every=258, patience=11,
        learning_rate=settings['disease_learning_rate'], contrastive_weight=settings['contrastive_weight'],
        temperature=settings['temperature'])


def train_all(root, settings, identity, genes, execution_binding, priors, view, device, progress):
    output = original.resolve(root, settings['output']); completed = []
    for name in ARMS:
        folder = output / name
        readouts = np.load(folder / 'readouts.npy', mmap_mode='r', allow_pickle=False)
        if readouts.shape != (settings['same_all_master_cells'], 128):
            raise ValueError('all five arms must retain all master cells in exact original order')
        train_settings = training_settings(settings)
        for seed in settings['seeds']:
            destination = folder / f'seed_{seed}'; destination.mkdir(parents=True, exist_ok=True)
            run_identity = {'schema_version': 3, 'protocol_execution_identity_sha256': execution_binding,
                'variant': name, 'seed': seed, 'canonical_gene_order_sha256': identity['canonical_gene_order_sha256'],
                'prior_array_sha256': base.array_sha(priors[name]), 'readout_identity': base.file_identity(folder / 'readouts.npy'),
                'scaler_files': {key: base.file_identity(folder / key, hash_contents=True) for key in ('train_mean.npy', 'train_std.npy')},
                'original_metadata_identity': identity['prepared_assets']['metadata.tsv.gz'],
                'training_settings': vars(train_settings), 'cells': len(readouts), 'genes': len(genes)}
            if not (destination / 'run_identity.json').exists() and any((destination / key).exists()
                    for key in ('best_model.pt', 'last_state.pt', 'run_manifest.json')):
                raise ValueError('unbound E2 checkpoints cannot be adopted')
            original.bind(destination / 'run_identity.json', run_identity)
            export = seed == settings['primary_seed'] and settings['export_primary_seed_embeddings_all_cells']
            previous = base.cached_run_valid(destination / 'run_manifest.json', run_identity, genes,
                embedding_shape=(len(readouts), 128) if export else None)
            if previous:
                completed.append(previous); continue
            training.set_seed(seed); torch.set_num_threads(settings['torch_threads'])
            model = AllBrainDiseaseModel(priors[name], np.load(folder / 'train_mean.npy'),
                np.load(folder / 'train_std.npy'), num_classes=14).to(device)
            base.assign_gene_ids(model, genes)
            sampler = training.DonorBagSampler(readouts, view, num_classes=14, seed=seed,
                cells_per_bag=32, classification_min_cells=3, contrastive_min_cells=20, donors_per_class=2)
            progress('E2_training', variant=name, seed=seed, update=0, target_updates=2580)
            result = training.optimize_model(model, readouts, view, destination, device=device,
                seed=seed, settings=train_settings, sampler=sampler,
                progress=lambda value: progress('E2_training', variant=name,
                    source_stage=value.get('stage'), **{key: item for key, item in value.items() if key != 'stage'}))
            if result['updates_completed'] != 2580:
                raise ValueError('every one of the fifteen E2 fits requires exactly 2580 updates')
            result.update(complete=True, variant=name, execution_identity_sha256=base.digest_json(run_identity),
                canonical_gene_order_sha256=identity['canonical_gene_order_sha256'], same_original_donor_split=True,
                all_master_cells_in_readout=len(readouts), source_count_file_modified=False,
                text_features_frozen=True, graph_retained=True, semantic_text_used=name in TEXT_ARMS,
                new_confirmatory_test_cohort=False)
            tracked = ['best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json',
                'test_donor_predictions.tsv', 'test_group_predictions.tsv', 'val_donor_predictions.tsv', 'val_group_predictions.tsv']
            if export:
                path = destination / 'cell_embeddings.npy'
                if path.exists():
                    base.check_npy(path, (len(readouts), 128))
                else:
                    training.export_cell_embeddings(model, readouts, path, device=device,
                        progress=lambda value: progress('primary_embedding_export', variant=name, seed=seed,
                            **{key: item for key, item in value.items() if key != 'stage'}))
                result['all_cell_embeddings'] = str(path); tracked.append('cell_embeddings.npy')
            result['output_files'] = {key: base.file_identity(destination / key, hash_contents=key != 'cell_embeddings.npy') for key in tracked}
            original.durable_json(destination / 'evaluation.json', result)
            original.durable_json(destination / 'run_manifest.json', result)
            completed.append(result)
            del model, sampler
            torch.cuda.empty_cache()
    if len(completed) != 15 or {(item['variant'], item['seed']) for item in completed} != {
            (name, seed) for name in ARMS for seed in settings['seeds']}:
        raise ValueError('the five-arm training completion grid must contain all fifteen fits')
    original.durable_json(output / 'training_manifest.json', {'complete': True, 'arms': list(ARMS),
        'seeds': settings['seeds'], 'runs_completed': len(completed), 'execution_binding': execution_binding,
        'new_confirmatory_test_cohort': False, 'completed_KST': base.now()})
    return completed


def basic_report(root, settings, execution_binding, genes):
    from text_encoder_ablation_report import align_donors, disease_control_auc
    output = original.resolve(root, settings['output']); report = original.resolve(root, settings['report'])
    manifest = json.loads((output / 'training_manifest.json').read_text())
    if (manifest.get('complete') is not True or manifest.get('runs_completed') != 15
            or tuple(manifest.get('arms', ())) != ARMS or manifest.get('execution_binding') != execution_binding):
        raise ValueError('metrics require all fifteen completed identity-matched five-arm runs')
    prepared = json.loads((original.resolve(root, settings['original_prepared']) / 'preparation_manifest.json').read_text())
    reference = pd.read_csv(root / 'results/disease_20261126/seed_20261126/test_donor_predictions.tsv', sep='\t', keep_default_na=False)
    rows = []; pairwise = []; hashes = {}
    for name in ARMS:
        for seed in settings['seeds']:
            folder = output / name / f'seed_{seed}'
            identity = json.loads((folder / 'run_identity.json').read_text())
            run = base.cached_run_valid(folder / 'run_manifest.json', identity, genes)
            if run is None:
                raise ValueError('an expected disease fit is incomplete')
            table = align_donors(reference, pd.read_csv(folder / 'test_donor_predictions.tsv', sep='\t', keep_default_na=False))
            metric = training.classification_metrics(table, 14)
            for key in ('balanced_accuracy', 'macro_f1', 'auroc_ovr_macro'):
                if not np.isclose(metric[key], run['splits']['test'][key], rtol=1e-10, atol=1e-12):
                    raise ValueError('five-arm saved test metrics disagree with exact donor predictions')
            matrix = metric['confusion_matrix']
            rows.append({'variant': name, 'seed': seed, 'updates': run['updates_completed'],
                'selected_update': run['best_update'], 'balanced_accuracy': metric['balanced_accuracy'],
                'macro_f1': metric['macro_f1'], 'macro_OVR_AUROC': metric['auroc_ovr_macro'],
                'control_recall': matrix[0][0] / sum(matrix[0]), 'test_donors': len(table)})
            pairwise.extend({'variant': name, 'seed': seed, **item} for item in disease_control_auc(table, prepared['class_to_index']))
            hashes[f'{name}/seed_{seed}'] = base.sha(folder / 'run_manifest.json')
    pd.DataFrame(rows).to_csv(report / 'text_encoder_metrics.tsv', sep='\t', index=False)
    pd.DataFrame(pairwise).to_csv(report / 'disease_vs_control_auc.tsv', sep='\t', index=False)
    summary = pd.DataFrame(rows).groupby('variant')[['balanced_accuracy', 'macro_f1', 'macro_OVR_AUROC', 'control_recall']].agg(['mean', 'std'])
    summary.columns = [f'{metric}_seed_{stat}' for metric, stat in summary.columns]
    summary.to_csv(report / 'text_encoder_seed_summary.tsv', sep='\t')
    result = {'complete': True, 'arms': list(ARMS), 'seeds': settings['seeds'], 'runs_completed': 15,
        'execution_binding': execution_binding, 'run_manifest_sha256': hashes,
        'all_five_arms_row_L2_normalized': True, 'same_original_graph_all_arms': True,
        'original_three_E1_adopted_unchanged': True, 'new_E1_control_fits': list(CONTROL_ARMS),
        'original_test_previously_inspected': True, 'new_confirmatory_test_cohort': False,
        'textless_is_not_graphless_or_information_free': True,
        'identical_original_test_donor_ids_and_targets_verified': True,
        'seed_standard_deviation_is_not_independent_donor_uncertainty': True,
        'tables_sha256': {key: base.sha(report / key) for key in ('text_encoder_metrics.tsv', 'disease_vs_control_auc.tsv', 'text_encoder_seed_summary.tsv')},
        'completed_KST': base.now()}
    original.durable_json(report / 'metrics_manifest.json', result)
    return result


def run(config_path, *, root=ROOT, stage='all'):
    root = Path(root).resolve(); config_path = Path(config_path).resolve()
    settings = load_config(config_path, root)
    report = original.resolve(root, settings['report']); report.mkdir(parents=True, exist_ok=True)
    output = original.resolve(root, settings['output']); output.mkdir(parents=True, exist_ok=True)
    state = {'status': 'starting', 'complete': False, 'pid': os.getpid(), 'started_KST': base.now(),
             'physical_gpu': 0, 'requested_stage': stage, 'arms': list(ARMS)}
    def progress(current, **fields):
        state.update(stage=current, detail=fields, updated_KST=base.now())
        original.durable_json(report / 'status.json', state)
        print(json.dumps({'stage': current, **fields, 'time_KST': base.now()}, ensure_ascii=False), flush=True)
    lock = (report / 'workflow.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close(); raise RuntimeError('five-arm text control workflow already owns its execution lock')
    try:
        progress('validating_original_identity')
        identity, genes = original.execution_identity(root, settings, config_path)
        identity['text_encoder_controls_protocol_sha256'] = base.sha(config_path)
        identity['text_controls_code_sha256'] = base.sha(Path(__file__))
        identity['adopt_source_config_sha256'] = base.sha(original.resolve(root, settings['adopt_source_config']))
        execution_binding = original.bind(output / 'protocol_identity.json', identity)
        original.durable_json(report / 'design.json', settings)
        config = json.loads(original.resolve(root, settings['original_config']).read_text())
        _, merge = require_final_master(config['master_h5ad'], config['master_manifest'])
        if list(merge['shape']) != [settings['same_all_master_cells'], settings['same_all_master_genes']]:
            raise ValueError('five-arm workflow requires the complete unchanged master')
        source = original.resolve(root, settings['source_prior'])
        graph = torch.load(source / 'first_encoder/first_encoder.pt', map_location='cpu', weights_only=True)
        if tuple(graph['gene_ids']) != tuple(genes):
            raise ValueError('original graph gene order differs from the canonical master')
        edges = graph['state_dict']['edge_index'].cpu(); weights = graph['state_dict']['edge_weight'].cpu(); del graph
        if edges.shape != (2, 183441):
            raise ValueError('all five arms retain the same 183441 original graph edges')
        state['status'] = 'running'
        if stage != 'report':
            with original.physical_gpu0(progress) as device:
                priors = {}
                assets = original.resolve(root, settings['assets'])
                for name in TEXT_ARMS:
                    priors[name] = adopt_prior(name, original.resolve(root, settings['adopt_source_output']),
                        original.resolve(root, settings['adopt_source_assets']), output / name, assets / name,
                        genes, edges, weights, settings, execution_binding, progress, scientific_code_sha256=identity)
                for name in CONTROL_ARMS:
                    features = control_features(name, genes, assets / name, settings, execution_binding)
                    priors[name] = original.prepare_prior(name, features, genes, edges, weights, output / name,
                        settings, execution_binding, device, progress)
                    del features
                prepared = original.resolve(root, settings['original_prepared'])
                view = base.read_metadata(prepared / 'metadata.tsv.gz', merge['shape'][0], progress)
                train_weights = base.train_weights(view, merge['shape'][0])
                original.joint_readouts(config['master_h5ad'], priors, output, train_weights, merge, device, progress,
                    execution_binding=execution_binding, canonical_genes=genes, max_rows=settings['readout_max_rows'],
                    max_nnz=settings['readout_max_nnz'], checkpoint_seconds=settings['readout_checkpoint_seconds'])
                del train_weights
                original.durable_json(output / 'preparation_manifest.json', {'complete': True, 'execution_binding': execution_binding,
                    'cells': merge['shape'][0], 'genes': len(genes), 'arms': list(ARMS), 'source_data_modified': False,
                    'raw_count_passes': 1, 'original_three_E1_adopted': True})
                if stage in ('all', 'train'):
                    train_all(root, settings, identity, genes, execution_binding, priors, view, device, progress)
                del view
        if stage in ('all', 'report'):
            progress('reporting_fifteen_runs')
            basic_report(root, settings, execution_binding, genes)
        current = base.file_identity(config['master_h5ad'])
        if {key: current[key] for key in ('bytes', 'mtime_ns', 'inode')} != identity['original_master_identity']:
            raise ValueError('original master changed during the five-arm experiment')
        state.update(status='complete', complete=True, completed_KST=base.now()); progress('complete')
        return state
    except BaseException as error:
        state.update(status='failed', complete=False, error=repr(error)); progress('failed'); raise
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/text_encoder_controls_20261130.json')
    parser.add_argument('--stage', choices=('prepare', 'train', 'report', 'all'), default='all')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args(argv)
    if args.detach:
        settings = load_config(args.config, args.root)
        logs = original.resolve(args.root, settings['logs']); logs.mkdir(parents=True, exist_ok=True)
        path = logs / f'{args.stage}_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}.log'
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root.resolve()),
            '--config', str(args.config.resolve()), '--stage', args.stage]
        with path.open('ab', buffering=0) as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True, cwd=args.root,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'PYTHONUNBUFFERED': '1',
                    'OMP_NUM_THREADS': str(settings['torch_threads']), 'MKL_NUM_THREADS': str(settings['torch_threads'])})
        record = {'pid': child.pid, 'session_detached': True, 'command': command, 'log': str(path),
            'status': str(original.resolve(args.root, settings['report']) / 'status.json'), 'launched_KST': base.now()}
        original.durable_json(logs / 'launch.json', record)
        print(json.dumps(record, ensure_ascii=False), flush=True); return record
    return run(args.config, root=args.root, stage=args.stage)


if __name__ == '__main__':
    main()
