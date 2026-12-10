#!/usr/bin/env python3
"""One-change v1 ablation: remove E1 message passing, preserve every loss and E2.

Only v3 is writable. The detached supervisor waits for tested readiness. E1
optimization is the original v1 function with a projection-only Prior class;
E2 uses the literal v1 classifier and original v0 sampler/optimizer/evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = 'no_gnn_prior_20261201'
ARM = 'no_gnn'


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''): digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def config(path, root=ROOT):
    value = read(path)
    fixed = {'same_all_master_cells': 20610023, 'same_all_master_genes': 78414,
        'same_canonical_undirected_edges': 183441, 'same_original_donor_split': True,
        'num_classes': 14, 'physical_gpu': 0, 'first_encoder_updates': 1000,
        'first_encoder_hidden_dim': 128, 'first_encoder_layers': 2,
        'message_passing_layers': 0, 'removed_message_passing_layers': 2, 'reference_first_encoder_layers': 2,
        'disease_encoder_updates': 2580, 'validation_every': 258, 'stop_early': False,
        'external_disease_prior_only': True, 'E1_uses_patient_labels': False,
        'E1_uses_patient_expression': False, 'E2_prior_frozen': True,
        'only_message_passing_removed': True, 'graph_edges_retained_for_losses': True,
        'checkpoint_validation_uses_all_groups_and_cells': True}
    if any(value.get(key) != expected for key, expected in fixed.items()):
        raise ValueError('single-change no-GNN protocol, complete data or learning budget changed')
    if value.get('arms') != [ARM] or value.get('seeds') != [20261126, 20261127, 20261128]:
        raise ValueError('exactly one no-GNN arm and three original E2 seeds are required')
    for key in ('assets', 'output', 'report', 'logs'):
        target = resolve(root, value[key]).resolve()
        if not target.is_relative_to(Path(root).resolve()) or NAME not in target.parts:
            raise ValueError('all writes must stay in named v3 experiment folders')
    reference = read(Path(value['v1_root']) / 'configs/disease_prior_20261201.json')
    scientific = [key for key in reference if key.startswith('first_encoder_')] + [
        'v0_root', 'gene_feature_source', 'disease_nodes_file', 'disease_gene_edges_file',
        'disease_features_file', 'relation_features_file', 'same_all_master_cells',
        'same_all_master_genes', 'same_canonical_undirected_edges', 'same_original_donor_split',
        'num_classes', 'primary_seed', 'seeds', 'disease_encoder_updates', 'validation_every',
        'stop_early', 'checkpoint_selection', 'disease_learning_rate', 'contrastive_weight',
        'temperature', 'cells_per_bag', 'classification_min_cells', 'contrastive_min_cells',
        'donors_per_class', 'readout_max_rows', 'readout_max_nnz', 'readout_checkpoint_seconds',
        'export_primary_seed_embeddings_all_cells', 'external_disease_prior_only',
        'E1_uses_patient_labels', 'E1_uses_patient_expression', 'E2_prior_frozen', 'control_prototype']
    if any(value.get(key) != reference[key] for key in scientific):
        raise ValueError('all v1 scientific settings except E1 message passing must remain identical')
    return value


def dependencies(settings, root=ROOT):
    v0, v1 = Path(settings['v0_root']), Path(settings['v1_root'])
    for path in (v0 / 'scripts', v0 / 'src', v1 / 'src', Path(root) / 'src'):
        if str(path) not in sys.path: sys.path.insert(0, str(path))
    import numpy as np
    import pandas as pd
    import torch
    import run_full_master_ablations as base
    import run_text_encoder_ablation as stream
    import train_model as training
    from no_gnn_prior.model import NoGNNPriorPretrainer, DiseasePriorClassifier
    name = 'v3_readonly_v1_runner'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, v1 / 'scripts/run_disease_prior.py')
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return (np, pd, torch, base, stream, training, NoGNNPriorPretrainer,
            DiseasePriorClassifier), sys.modules[name]


def build_identity(root, settings, config_path, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    v0, v1 = Path(settings['v0_root']), Path(settings['v1_root'])
    identity, genes = base.execution_identity(v0, {**settings, 'original_config': str(v0 / 'configs/run_20261126.json')})
    assets = Path(settings['external_assets']); reference = Path(settings['baseline_reference'])
    names = [settings[key] for key in ('disease_nodes_file', 'disease_gene_edges_file',
        'disease_features_file', 'relation_features_file')] + ['manifest.json', 'text_features_manifest.json']
    for name in ('manifest.json', 'text_features_manifest.json'):
        if read(assets / name).get('complete') is not True: raise ValueError('external assets are incomplete')
    for name, record in read(assets / 'manifest.json')['files'].items():
        if sha(assets / name) != record['sha256']: raise ValueError('external asset snapshot changed')
    source = v0 / settings['gene_feature_source']
    feature_identity = base.file_identity(source, hash_contents=True)
    feature_manifest = read(source.with_name('harmonized_features_manifest.json'))
    if not feature_manifest.get('complete') or feature_manifest['features_sha256'] != feature_identity['sha256']:
        raise ValueError('original gene feature bytes changed')
    code = ['scripts/02_01_run_no_gnn_prior.py', 'src/no_gnn_prior/model.py']
    reused = [v1 / 'scripts/run_disease_prior.py', v1 / 'src/disease_prior/model.py',
        v1 / 'src/disease_prior/objectives.py', v0 / 'scripts/run_text_encoder_ablation.py']
    runs = {}
    for seed in settings['seeds']:
        path = reference / f'seed_{seed}/run_manifest.json'
        record = read(path)
        if not record.get('complete') or record.get('updates_completed') != 2580:
            raise ValueError('v1 real-DG reference must contain three completed original fits')
        runs[str(seed)] = base.file_identity(path, hash_contents=True)
    identity.update(schema_version=1, config_sha256=sha(config_path),
        v3_code_sha256={name: sha(Path(root) / name) for name in code},
        reused_source_sha256={str(path): sha(path) for path in reused},
        external_assets={name: base.file_identity(assets / name, hash_contents=True) for name in names},
        gene_feature_source=feature_identity, readonly_v1_reference=runs,
        only_message_passing_removed=True, original_v1_E1_losses_unchanged=True,
        original_v1_E2_classifier_loss_sampler_and_selection_unchanged=True,
        graph_edges_retained_for_losses=True, E1_patient_labels_or_expression_used=False)
    return identity, genes


def train_all(root, settings, identity, binding, genes, gene_vectors, disease_vectors, view, device, progress, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    output = resolve(root, settings['output']); folder = output / ARM
    readouts = np.load(folder / 'readouts.npy', mmap_mode='r', allow_pickle=False)
    if readouts.shape != (settings['same_all_master_cells'], 128):
        raise ValueError('all original cells and 128 readout features must be retained')
    train_settings = training.TrainingSettings(max_updates=2580, validation_every=258, patience=11,
        learning_rate=settings['disease_learning_rate'], contrastive_weight=settings['contrastive_weight'],
        temperature=settings['temperature'])
    completed = []
    for seed in settings['seeds']:
        destination = folder / f'seed_{seed}'; destination.mkdir(parents=True, exist_ok=True)
        run_identity = {'schema_version': 1, 'protocol_execution_identity_sha256': binding,
            'variant': ARM, 'seed': seed, 'canonical_gene_order_sha256': identity['canonical_gene_order_sha256'],
            'prior_array_sha256': base.array_sha(gene_vectors),
            'disease_prior_array_sha256': base.array_sha(disease_vectors),
            'readout_identity': base.file_identity(folder / 'readouts.npy'),
            'scaler_files': {name: base.file_identity(folder / name, hash_contents=True)
                for name in ('train_mean.npy', 'train_std.npy')},
            'original_metadata_identity': identity['prepared_assets']['metadata.tsv.gz'],
            'training_settings': vars(train_settings), 'cells': len(readouts), 'genes': len(genes),
            'only_message_passing_removed': True}
        stream.bind(destination / 'run_identity.json', run_identity)
        export = seed == settings['primary_seed']
        previous = base.cached_run_valid(destination / 'run_manifest.json', run_identity, genes,
            embedding_shape=(len(readouts), 128) if export else None)
        if previous: completed.append(previous); continue
        training.set_seed(seed); torch.set_num_threads(settings['torch_threads'])
        model = Classifier(gene_vectors, disease_vectors, np.load(folder / 'train_mean.npy'),
            np.load(folder / 'train_std.npy'), num_classes=14).to(device)
        base.assign_gene_ids(model, genes)
        sampler = training.DonorBagSampler(readouts, view, num_classes=14, seed=seed,
            cells_per_bag=32, classification_min_cells=3, contrastive_min_cells=20, donors_per_class=2)
        baseline = read(Path(settings['baseline_reference']) / f'seed_{seed}/run_manifest.json')
        if sampler.manifest != baseline['sampling'] or vars(train_settings) != baseline['settings']:
            raise ValueError('original v1 sampling strata, donor coverage or E2 settings changed')
        initial_sampler_sha256 = base.digest_json(sampler.state_dict())
        result = training.optimize_model(model, readouts, view, destination, device=device, seed=seed,
            settings=train_settings, sampler=sampler, progress=lambda value: progress('E2_training', variant=ARM,
                source_stage=value.get('stage'), **{key: val for key, val in value.items() if key != 'stage'}))
        if result['updates_completed'] != 2580: raise ValueError('each original E2 fit must finish2580updates')
        reference_last = torch.load(Path(settings['baseline_reference']) / f'seed_{seed}/last_state.pt',
            map_location='cpu', weights_only=False)
        final_sampler_sha256 = base.digest_json(sampler.state_dict())
        if final_sampler_sha256 != base.digest_json(reference_last['sampler']):
            raise ValueError('same-seed E2 sampling trajectory differs from original v1')
        del reference_last
        save(destination / 'sampling_match_audit.json', {'complete': True, 'seed': seed,
            'same_original_sampler_class': True, 'same_original_training_settings': True,
            'same_original_sampling_manifest': True, 'initial_sampler_sha256': initial_sampler_sha256,
            'final_sampler_sha256': final_sampler_sha256, 'final_sampler_state_matches_v1': True,
            'classification_and_contrastive_batches_drawn_in_original_order': True})
        for filename in ('best_model.pt', 'last_state.pt'):
            path = destination / filename; checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            checkpoint.update(model_name='v3_no_gnn_prior', model_class='disease_prior.model.DiseasePriorClassifier',
                execution_binding=binding, only_message_passing_removed=True)
            if filename == 'best_model.pt':
                restored = Classifier.from_checkpoint(checkpoint).to(device).eval(); model.eval()
                with torch.no_grad():
                    probe = torch.from_numpy(np.array(readouts[:4], dtype=np.float32, copy=True)).to(device)
                    left = model.forward_readout_cells(probe)['cell_embedding']
                    right = restored.forward_readout_cells(probe)['cell_embedding']
                    if not torch.equal(left, right) or not torch.equal(model.diagnosis_decoder(left), restored.diagnosis_decoder(right)):
                        raise ValueError('v3 selected classifier checkpoint failed exact prediction roundtrip')
                del restored
            stream.durable_torch(path, checkpoint); del checkpoint
        result.update(complete=True, model_name='v3_no_gnn_prior', variant=ARM,
            execution_identity_sha256=base.digest_json(run_identity), execution_binding=binding,
            canonical_gene_order_sha256=identity['canonical_gene_order_sha256'],
            all_master_cells_in_readout=len(readouts), same_original_donor_split=True,
            source_data_modified=False, new_confirmatory_test_cohort=False,
            E1_gene_and_disease_prior_frozen=True, true_diagnosis_is_not_forward_input=True,
            only_message_passing_removed=True, message_passing_layers=0, removed_message_passing_layers=2,
            reference_first_encoder_layers=2, final_sampler_state_matches_v1=True,
            graph_edges_retained_for_losses=True, original_v1_E1_losses_unchanged=True,
            original_v1_E2_classifier_loss_sampler_and_selection_unchanged=True,
            checkpoint_validation_uses_all_groups_and_cells=True,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        tracked = ['best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json', 'sampling_match_audit.json',
            'test_donor_predictions.tsv', 'test_group_predictions.tsv', 'val_donor_predictions.tsv', 'val_group_predictions.tsv']
        if export:
            path = destination / 'cell_embeddings.npy'
            if path.exists(): base.check_npy(path, (len(readouts), 128))
            else: training.export_cell_embeddings(model, readouts, path, device=device,
                progress=lambda value: progress('primary_embedding_export', variant=ARM, seed=seed,
                    **{key: val for key, val in value.items() if key != 'stage'}))
            result['all_cell_embeddings'] = str(path); tracked.append('cell_embeddings.npy')
        result['output_files'] = {name: base.file_identity(destination / name, hash_contents=name != 'cell_embeddings.npy') for name in tracked}
        save(destination / 'evaluation.json', result); save(destination / 'run_manifest.json', result)
        completed.append(result); del model, sampler; torch.cuda.empty_cache()
    if len(completed) != 3: raise RuntimeError('incomplete no-GNN three-seed grid')
    save(output / 'training_manifest.json', {'complete': True, 'arms': [ARM], 'seeds': settings['seeds'],
        'runs_completed': 3, 'execution_binding': binding, 'all_master_cells': len(readouts),
        'all_master_genes': len(genes), 'only_message_passing_removed': True, 'completed_KST': now()})


def worker(root, config_path):
    root = Path(root).resolve(); settings = config(config_path, root)
    output, reports = resolve(root, settings['output']), resolve(root, settings['report'])
    output.mkdir(parents=True, exist_ok=True); reports.mkdir(parents=True, exist_ok=True)
    state = {'complete': False, 'status': 'running', 'pid': os.getpid(), 'started_KST': now()}
    def progress(stage, **detail):
        state.update(stage=stage, detail=detail, updated_KST=now()); save(reports / 'status.json', state)
        print(json.dumps({'stage': stage, **detail, 'time_KST': now()}, ensure_ascii=False), flush=True)
    lock = (reports / 'worker.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        deps, legacy = dependencies(settings, root)
        np, pd, torch, base, stream, training, Prior, Classifier = deps
        progress('validating_protocol'); identity, genes = build_identity(root, settings, config_path, deps)
        binding = stream.bind(output / 'protocol_identity.json', identity); save(reports / 'design.json', settings)
        v0 = Path(settings['v0_root']); original = read(v0 / 'configs/run_20261126.json')
        from data_preparation import require_final_master
        _, merge = require_final_master(original['master_h5ad'], original['master_manifest'])
        if list(merge['shape']) != [20610023, 78414]: raise ValueError('canonical master shape changed')
        inputs = legacy.load_assets(root, {**settings, 'assets': settings['external_assets']}, genes, np, pd, torch)
        reference, alias = Path(settings['baseline_reference']), output / 'v1_reference'
        if alias.is_symlink():
            if alias.resolve() != reference.resolve(): raise ValueError('read-only v1 reference changed')
        elif alias.exists(): raise ValueError('v1 reference must remain a read-only symlink')
        else: alias.symlink_to(reference, target_is_directory=True)
        save(output / 'legacy_reference.json', {'path': str(reference), 'symlink': str(alias),
            'role': 'same v1 real-DG losses/E2, original two-layer E1 GNN',
            'only_message_passing_differs': True, 'original_outputs_modified': False})
        with stream.physical_gpu0(progress) as device:
            gene_vectors, disease_vectors = legacy.pretrain(ARM, output / ARM, inputs, settings, binding, device, progress, deps)
            prior = read(output / ARM / 'prior_manifest.json')
            prior_path = output / ARM / 'first_encoder.pt'
            prior_checkpoint = torch.load(prior_path, map_location='cpu', weights_only=False)
            if prior_checkpoint.get('model_class') != 'no_gnn_prior.model.NoGNNPriorPretrainer':
                prior_checkpoint.update(model_class='no_gnn_prior.model.NoGNNPriorPretrainer',
                    architecture={'hidden_dim': 128, 'dropout': settings['first_encoder_dropout'],
                        'message_passing_layers': 0, 'reference_first_encoder_layers': 2},
                    only_message_passing_removed=True, graph_edges_retained_for_losses=True)
                stream.durable_torch(prior_path, prior_checkpoint)
                prior['outputs_sha256']['first_encoder.pt'] = sha(prior_path)
            del prior_checkpoint
            prior.update(model_class='no_gnn_prior.model.NoGNNPriorPretrainer', only_message_passing_removed=True,
                message_passing_layers=0, removed_message_passing_layers=2, reference_first_encoder_layers=2,
                graph_edges_retained_for_losses=True, original_v1_E1_losses_unchanged=True)
            save(output / ARM / 'prior_manifest.json', prior); del inputs
            view = base.read_metadata(v0 / 'results/prepared_20261126/metadata.tsv.gz', 20610023, progress)
            weights = base.train_weights(view, 20610023)
            stream.joint_readouts(original['master_h5ad'], {ARM: gene_vectors}, output, weights, merge,
                device, progress, execution_binding=binding, canonical_genes=genes,
                max_rows=settings['readout_max_rows'], max_nnz=settings['readout_max_nnz'],
                checkpoint_seconds=settings['readout_checkpoint_seconds'])
            del weights
            save(output / 'preparation_manifest.json', {'complete': True, 'execution_binding': binding,
                'cells': 20610023, 'genes': 78414, 'arms': [ARM], 'source_data_modified': False,
                'raw_count_passes': 1, 'same_original_donor_split': True, 'only_message_passing_removed': True})
            train_all(root, settings, identity, binding, genes, gene_vectors, disease_vectors, view, device, progress, deps)
        progress('reporting')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', **{key: '2' for key in
            ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS')}}
        subprocess.run([sys.executable, '-u', str(root / settings['report_script']), '--root', str(root)],
            cwd=root, env=env, check=True)
        current = base.file_identity(original['master_h5ad'])
        if {key: current[key] for key in ('bytes', 'mtime_ns', 'inode')} != identity['original_master_identity']:
            raise ValueError('original canonical master changed')
        state.update(complete=True, status='complete', completed_KST=now()); progress('complete')
    except BaseException as error:
        state.update(status='failed', complete=False, error=repr(error)); progress('failed'); raise
    finally: lock.close()


def supervise(root, config_path):
    root = Path(root).resolve(); settings = config(config_path, root)
    report, logs = resolve(root, settings['report']), resolve(root, settings['logs'])
    report.mkdir(parents=True, exist_ok=True); logs.mkdir(parents=True, exist_ok=True)
    lock = (report / 'supervisor.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempt = 0
    def emit(stage, **facts):
        value = {'stage': stage, 'pid': os.getpid(), 'session_detached': True, 'attempt': attempt,
            'updated_KST': now(), 'complete': stage == 'complete', **facts}
        save(report / 'supervisor_status.json', value); print(json.dumps(value, ensure_ascii=False), flush=True)
    try:
        ready = report / 'ready_to_run.json'
        while not ready.exists() or read(ready).get('complete') is not True:
            emit('waiting_for_tested_code_and_inputs', readiness_marker=str(ready)); time.sleep(30)
        marker = read(ready)
        if marker.get('tests_passed') is not True or marker.get('config_sha256') not in (None, sha(config_path)):
            raise ValueError('tested readiness marker/config binding invalid')
        while True:
            attempt += 1
            log = logs / f'worker_attempt_{attempt:03d}_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
            with log.open('ab', buffering=0) as handle:
                child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(root),
                    '--config', str(Path(config_path).resolve()), '--worker'], stdin=subprocess.DEVNULL,
                    stdout=handle, stderr=subprocess.STDOUT, cwd=root, close_fds=True,
                    env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'PYTHONUNBUFFERED': '1',
                        'OMP_NUM_THREADS': str(settings['torch_threads']), 'MKL_NUM_THREADS': str(settings['torch_threads'])})
                emit('worker_running', child_pid=child.pid, log=str(log)); code = child.wait()
            if code == 0 and (report / 'status.json').exists() and read(report / 'status.json').get('complete'):
                emit('complete', log=str(log)); return
            emit('retry_wait', exit_code=code, log=str(log), retry_in_seconds=min(300, 30 * attempt))
            time.sleep(min(300, 30 * attempt))
    except BaseException as error: emit('supervisor_failed', error=repr(error)); raise
    finally: lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / f'configs/{NAME}.json')
    parser.add_argument('--detach', action='store_true'); parser.add_argument('--worker', action='store_true')
    args = parser.parse_args(argv)
    if args.detach:
        settings = config(args.config, args.root); logs = resolve(args.root, settings['logs']); logs.mkdir(parents=True, exist_ok=True)
        log = logs / f'supervisor_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root.resolve()),
            '--config', str(args.config.resolve())]
        with log.open('ab', buffering=0) as handle:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                cwd=args.root, start_new_session=True, close_fds=True, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        value = {'pid': child.pid, 'session_detached': True, 'log': str(log), 'launched_KST': now(), 'command': command}
        save(logs / 'launch.json', value); print(json.dumps(value), flush=True)
    elif args.worker: worker(args.root, args.config)
    else: supervise(args.root, args.config)


if __name__ == '__main__': main()
