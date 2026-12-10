#!/usr/bin/env python3
"""Cross E1 seeds and degree-preserving disease-gene graph draws on full RNA.

Original v1 inputs/results are read only. Three original priors/nine E2 fits may
be adopted after exact binding/output validation; every new fit has its own
identity and durable checkpoint. --detach survives terminal/SSH disconnects.
The GPU0 advisory lease is shared with the other model workflows.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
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
NAME = 'disease_prior_reproducibility_20261201'
ARMS = ('disease_text', 'disease_gene', 'shuffled_disease_gene')


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def local(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def load_settings(path, root=ROOT):
    value = read(path)
    required = {'same_all_master_cells': 20610023, 'same_all_master_genes': 78414,
        'same_original_donor_split': True, 'num_classes': 14, 'physical_gpu': 0,
        'first_encoder_updates': 1000, 'disease_encoder_updates': 2580,
        'validation_every': 258, 'export_new_full_cell_embeddings': False,
        'full_cell_readouts': True, 'independent_data_validation': False,
        'retain_full_cell_readouts': True}
    if any(value.get(key) != wanted for key, wanted in required.items()):
        raise ValueError('full-data scope, budgets, fixed evaluation or export policy changed')
    for name in ('e1_seeds', 'graph_seeds', 'e2_seeds'):
        if not isinstance(value.get(name), list) or len(value[name]) != 3 or len(set(value[name])) != 3:
            raise ValueError('three distinct seeds are required on every crossed axis')
        if any(not isinstance(seed, int) or seed < 0 for seed in value[name]):
            raise ValueError('all seeds must be nonnegative integers')
    if value['e2_seeds'] != [20261126, 20261127, 20261128]:
        raise ValueError('original paired E2 seeds must be retained')
    root = Path(root).resolve()
    for name in ('output', 'report', 'logs'):
        destination = local(root, value[name]).resolve()
        if not destination.is_relative_to(root) or 'disease_prior_20261201' not in destination.parts:
            raise ValueError('repeat outputs must remain in v1/disease_prior_20261201 folders')
        if name == 'output' and destination.name != 'reproducibility':
            raise ValueError('new outputs must have a separate reproducibility directory')
    return value


def cell_plan(settings, original):
    cells = []
    for arm in ARMS:
        graphs = settings['graph_seeds'] if arm == 'shuffled_disease_gene' else [None]
        for graph_seed in graphs:
            for e1_seed in settings['e1_seeds']:
                suffix = f'e1_{e1_seed}' + (f'_graph_{graph_seed}' if graph_seed is not None else '')
                reuse = e1_seed == original['first_encoder_seed'] and (
                    graph_seed is None or graph_seed == original['shuffle_seed'])
                cells.append({'id': f'{arm}/{suffix}', 'arm': arm,
                    'e1_seed': e1_seed, 'graph_seed': graph_seed, 'adopt_original': reuse})
    return cells


def execution_plan(settings, original):
    cells = cell_plan(settings, original)
    original_cells = sum(cell['adopt_original'] for cell in cells)
    return {'E1_total': len(cells), 'E1_adopted_original': original_cells,
        'E1_new': len(cells) - original_cells, 'E1_updates_per_new_fit': 1000,
        'E2_total': len(cells) * len(settings['e2_seeds']),
        'E2_adopted_original': original_cells * len(settings['e2_seeds']),
        'E2_new': (len(cells) - original_cells) * len(settings['e2_seeds']),
        'E2_updates_per_new_fit': 2580, 'raw_count_passes_for_new_priors': 1,
        'new_full_cell_E2_embedding_exports': 0,
        'full_cells_per_readout': 20610023, 'genes': 78414,
        'new_readout_array_bytes_excluding_headers': (len(cells) - original_cells) * 20610023 * 128 * 4,
        'cell_plan': cells}


def original_driver(root):
    path = Path(root) / 'scripts/run_disease_prior.py'
    spec = importlib.util.spec_from_file_location('repeat_original_v1_driver', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def validate_original_binding(root, config_path, driver, base):
    settings = driver.config(config_path, root)
    identity, genes = driver.build_identity(root, settings, config_path, base)
    output = driver.resolve(root, settings['output'])
    saved = read(output / 'protocol_identity.json')
    if identity != saved:
        raise ValueError('original completed v1 source/input binding changed')
    manifest = read(output / 'training_manifest.json')
    binding = digest(saved)
    if not manifest.get('complete') or manifest.get('runs_completed') != 9 or manifest.get('execution_binding') != binding:
        raise ValueError('only a fully completed bound original nine-run experiment can be adopted')
    return settings, identity, genes, binding


def validate_original_adoption(cell, source, original, original_binding, edges, weights, driver, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    if not cell['adopt_original'] or cell['e1_seed'] != original['first_encoder_seed']:
        raise ValueError('an unmatched E1 fit cannot be adopted')
    if cell['arm'] == 'shuffled_disease_gene' and cell['graph_seed'] != original['shuffle_seed']:
        raise ValueError('an unmatched shuffled graph cannot be adopted')
    manifest = read(source / 'prior_manifest.json')
    expected = {'execution_binding': original_binding, 'variant': cell['arm'],
        'dg_edges_sha256': driver.graph_array_sha(edges), 'dg_weights_sha256': driver.graph_array_sha(weights)}
    if not manifest.get('complete') or manifest.get('updates') != 1000 or any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('original prior does not match its exact seed/graph/binding')
    if read(source / 'prior_identity.json') != expected:
        raise ValueError('original prior identity differs from completed metadata')
    files = {}
    for name, expected_sha in manifest['outputs_sha256'].items():
        path = source / name
        if sha(path) != expected_sha:
            raise ValueError('original prior output checksum changed')
        files[str(path)] = {'sha256': expected_sha, 'bytes': path.stat().st_size}
    if manifest.get('genes') != 78414 or manifest.get('diseases') != 13:
        raise ValueError('original prior scope differs from full genes/diseases')
    if np.load(source / 'readouts.npy', mmap_mode='r', allow_pickle=False).shape != (20610023, 128):
        raise ValueError('adopted readout must include every original cell')
    runs = []
    for seed in original['seeds']:
        folder = source / f'seed_{seed}'; run = read(folder / 'run_manifest.json')
        run_identity = read(folder / 'run_identity.json')
        if (run.get('execution_binding') != original_binding or run.get('updates_completed') != 2580
                or run.get('all_master_cells_in_readout') != 20610023
                or run_identity.get('protocol_execution_identity_sha256') != original_binding
                or run_identity.get('variant') != cell['arm'] or run_identity.get('seed') != seed):
            raise ValueError('adopted original E2 seed/budget/data binding differs')
        gene_ids = tuple(torch.load(folder / 'best_model.pt', map_location='cpu', weights_only=False)['gene_ids'])
        if len(gene_ids) != 78414:
            raise ValueError('adopted original checkpoint gene scope changed')
        checked = base.cached_run_valid(folder / 'run_manifest.json', run_identity, gene_ids,
            embedding_shape=(20610023, 128) if seed == original['primary_seed'] else None)
        if checked is None:
            raise ValueError('only completed checked original E2 outputs can be adopted')
        runs.append({'seed': seed, 'source': str(folder), 'run_manifest_sha256': sha(folder / 'run_manifest.json'),
            'test_predictions_sha256': sha(folder / 'test_donor_predictions.tsv'),
            'run_identity_sha256': sha(folder / 'run_identity.json'), 'complete': True,
            'updates_completed': run['updates_completed'], 'metrics': run['splits']['test']})
    return {'complete': True, 'adopted_read_only': True, 'new_fit_performed': False,
        'cell': cell, 'original_execution_binding': original_binding, 'source_prior': str(source),
        'prior_manifest_sha256': sha(source / 'prior_manifest.json'), 'files': files,
        'full_cell_readout_identity': base.file_identity(source / 'readouts.npy'),
        'runs': runs, 'checked_KST': now()}


@contextmanager
def gpu0(progress):
    import gpu0_lease
    from run_workflow import gpu0_available
    import train_model as training
    lease = None
    try:
        while lease is None:
            lease = gpu0_lease.try_acquire(NAME)
            if lease is not None:
                available, detail = gpu0_available()
                if not available:
                    lease.release(); lease = None
            else:
                detail = {'reason': 'shared_GPU0_lease_held_by_another_workflow'}
            if lease is None:
                progress('waiting_for_GPU0', GPU_wait=detail,
                    ETA={'available': False, 'reason': 'another model workflow owns GPU0; no overlapping training'})
                time.sleep(30)
        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
        training.require_gpu0('cuda:0')
        yield 'cuda:0'
    finally:
        if lease is not None:
            lease.release()


def run_one_E2(cell, seed, folder, gene_vectors, disease_vectors, view, genes,
               source_identity, cell_binding, original, device, progress, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    readouts = np.load(folder / 'readouts.npy', mmap_mode='r', allow_pickle=False)
    if readouts.shape != (20610023, 128):
        raise ValueError('new E2 requires all original cells, never a pilot subset')
    settings = training.TrainingSettings(max_updates=2580, validation_every=258, patience=11,
        learning_rate=original['disease_learning_rate'], contrastive_weight=original['contrastive_weight'],
        temperature=original['temperature'])
    destination = folder / f'seed_{seed}'; destination.mkdir(parents=True, exist_ok=True)
    identity = {'schema_version': 1, 'protocol_execution_identity_sha256': cell_binding,
        'variant': cell['arm'], 'seed': seed, 'e1_seed': cell['e1_seed'], 'graph_seed': cell['graph_seed'],
        'canonical_gene_order_sha256': source_identity['canonical_gene_order_sha256'],
        'prior_array_sha256': base.array_sha(gene_vectors),
        'disease_prior_array_sha256': base.array_sha(disease_vectors),
        'readout_identity': base.file_identity(folder / 'readouts.npy'),
        'scaler_files': {key: base.file_identity(folder / key, hash_contents=True)
            for key in ('train_mean.npy', 'train_std.npy')},
        'original_metadata_identity': source_identity['prepared_assets']['metadata.tsv.gz'],
        'training_settings': vars(settings), 'cells': len(readouts), 'genes': len(genes),
        'new_full_cell_E2_embedding_export': False}
    if not (destination / 'run_identity.json').exists() and any((destination / name).exists()
            for name in ('last_state.pt', 'best_model.pt', 'run_manifest.json')):
        raise ValueError('unbound checkpoints cannot be silently resumed/adopted')
    stream.bind(destination / 'run_identity.json', identity)
    cached = base.cached_run_valid(destination / 'run_manifest.json', identity, genes)
    if cached:
        return cached
    training.set_seed(seed); torch.set_num_threads(original['torch_threads'])
    model = Classifier(gene_vectors, disease_vectors, np.load(folder / 'train_mean.npy'),
        np.load(folder / 'train_std.npy'), num_classes=14).to(device)
    base.assign_gene_ids(model, genes)
    sampler = training.DonorBagSampler(readouts, view, num_classes=14, seed=seed,
        cells_per_bag=32, classification_min_cells=3, contrastive_min_cells=20, donors_per_class=2)
    progress('E2_training', cell_id=cell['id'], arm=cell['arm'], e1_seed=cell['e1_seed'],
        graph_seed=cell['graph_seed'], seed=seed, update=0, target_updates=2580)
    result = training.optimize_model(model, readouts, view, destination, device=device,
        seed=seed, settings=settings, sampler=sampler,
        progress=lambda value: progress('E2_training', cell_id=cell['id'],
            arm=cell['arm'], e1_seed=cell['e1_seed'], graph_seed=cell['graph_seed'],
            source_stage=value.get('stage'), **{k: v for k, v in value.items() if k != 'stage'}))
    if result['updates_completed'] != 2580:
        raise ValueError('every new E2 fit must complete exactly 2580 updates')
    for name in ('best_model.pt', 'last_state.pt'):
        path = destination / name; checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        checkpoint.update(model_name='v1_disease_prior', model_class='disease_prior.model.DiseasePriorClassifier',
            execution_binding=cell_binding, e1_seed=cell['e1_seed'], graph_seed=cell['graph_seed'])
        if name == 'best_model.pt':
            restored = Classifier.from_checkpoint(checkpoint).to(device).eval(); model.eval()
            with torch.no_grad():
                probe = torch.from_numpy(np.array(readouts[:4], dtype=np.float32, copy=True)).to(device)
                expected_h = model.forward_readout_cells(probe)['cell_embedding']
                actual_h = restored.forward_readout_cells(probe)['cell_embedding']
                if (not torch.equal(expected_h, actual_h)
                        or not torch.equal(model.diagnosis_decoder(expected_h), restored.diagnosis_decoder(actual_h))):
                    raise ValueError('repeated v1 checkpoint failed exact prediction roundtrip')
            del restored
        stream.durable_torch(path, checkpoint); del checkpoint
    result.update(complete=True, model_name='v1_disease_prior', variant=cell['arm'],
        e1_seed=cell['e1_seed'], graph_seed=cell['graph_seed'],
        execution_identity_sha256=base.digest_json(identity), execution_binding=cell_binding,
        canonical_gene_order_sha256=source_identity['canonical_gene_order_sha256'],
        all_master_cells_in_readout=len(readouts), same_original_donor_split=True,
        E1_gene_and_disease_prior_frozen=True, true_diagnosis_is_not_forward_input=True,
        source_data_modified=False, new_confirmatory_test_cohort=False,
        new_full_cell_E2_embedding_export=False)
    tracked = ('best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json',
        'test_donor_predictions.tsv', 'test_group_predictions.tsv', 'val_donor_predictions.tsv', 'val_group_predictions.tsv')
    result['output_files'] = {name: base.file_identity(destination / name, hash_contents=True) for name in tracked}
    save(destination / 'evaluation.json', result); save(destination / 'run_manifest.json', result)
    del model, sampler, readouts
    torch.cuda.empty_cache()
    return result


def metric_row(cell, seed, folder, result, *, adopted):
    metric = result['splits']['test']; matrix = metric['confusion_matrix']
    return {'cell_id': cell['id'], 'arm': cell['arm'], 'e1_seed': cell['e1_seed'],
        'graph_seed': cell['graph_seed'], 'e2_seed': seed, 'adopted_original': adopted,
        'run_dir': str(folder), 'test_predictions': str(folder / 'test_donor_predictions.tsv'),
        'updates_completed': result['updates_completed'], 'selected_update': result['best_update'],
        'macro_OVR_AUROC': metric['auroc_ovr_macro'], 'balanced_accuracy': metric['balanced_accuracy'],
        'macro_f1': metric['macro_f1'], 'control_recall': matrix[0][0] / sum(matrix[0]),
        'test_donors': sum(sum(row) for row in matrix)}


def write_progress_tables(output, rows, pd):
    if rows:
        frame = pd.DataFrame(rows); target = output / 'run_metrics.tsv'; temporary = target.with_suffix('.tsv.partial')
        frame.to_csv(temporary, sep='\t', index=False); temporary.replace(target)


def prepare_protocol(root, config_path, progress):
    """Validate/freeze sources and audited adoption without acquiring a GPU."""
    root = Path(root).resolve(); settings = load_settings(config_path, root)
    output, report = (local(root, settings[name]) for name in ('output', 'report'))
    output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    driver = original_driver(root); original_config = local(root, settings['base_config'])
    original = driver.config(original_config, root); deps = driver.dependencies(original)
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    progress('validating_original_completed_protocol')
    original, original_identity, genes, original_binding = validate_original_binding(root, original_config, driver, base)
    if original['first_encoder_seed'] not in settings['e1_seeds'] or original['shuffle_seed'] not in settings['graph_seeds']:
        raise ValueError('original paired E1 and shuffled-graph conditions must remain in the crossed design')
    if original['seeds'] != settings['e2_seeds']:
        raise ValueError('all repeated E1/graph conditions must share original E2 seeds')
    base_plan = execution_plan(settings, original); cells = base_plan['cell_plan']
    if (base_plan['E1_total'], base_plan['E1_new'], base_plan['E2_total'], base_plan['E2_new']) != (15, 12, 45, 36):
        raise ValueError('the fixed fully crossed original-plus-new grid changed')
    identity = {'schema_version': 1, 'source_original_v1_identity_sha256': original_binding,
        'source_original_v1_protocol_sha256': sha(local(root, original['output']) / 'protocol_identity.json'),
        'repeat_config_sha256': sha(config_path), 'repeat_runner_sha256': sha(__file__),
        'source_original_config_sha256': sha(original_config), 'design': base_plan,
        'full_cell_readouts_retained': True, 'new_full_cell_E2_embedding_export': False,
        'independent_data_validation': False}
    binding = stream.bind(output / 'protocol_identity.json', identity)
    design = {**settings, 'plan': base_plan}
    design_path = report / 'design.json'
    if design_path.exists():
        saved_design = read(design_path); saved_design.pop('frozen_KST', None)
        if saved_design != design: raise ValueError('frozen repeat design changed')
    else: save(design_path, {**design, 'frozen_KST': now()})
    original_output = local(root, original['output'])
    from data_preparation import require_final_master
    master_settings = read(Path(original['v0_root']) / 'configs/run_20261126.json')
    _, merge = require_final_master(master_settings['master_h5ad'], master_settings['master_manifest'])
    if merge['shape'] != [20610023, 78414]:
        raise ValueError('full integrated master scope changed')
    inputs = driver.load_assets(root, original, genes, np, pd, torch)
    features, disease_features, relations, gg, gg_weights, actual_edges, actual_weights = inputs
    graphs = {None: (actual_edges, actual_weights)}
    for seed in settings['graph_seeds']:
        edges, weights, audit = driver.bipartite_shuffle(actual_edges, actual_weights,
            13, len(genes), seed, original['shuffle_swaps_per_edge'])
        graphs[seed] = (edges, weights)
        save(output / 'graphs' / f'shuffle_{seed}.json', audit)
        stream.atomic_npy(output / 'graphs' / f'shuffle_{seed}_edges.npy', edges)
        stream.atomic_npy(output / 'graphs' / f'shuffle_{seed}_weights.npy', weights)
    if not np.array_equal(graphs[original['shuffle_seed']][0], np.load(original_output / 'shuffled_disease_gene_edges.npy')):
        raise ValueError('original shuffled graph cannot be exactly reproduced')
    def cell_graph(cell):
        if cell['arm'] == 'disease_text':return np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float32)
        return graphs[cell['graph_seed']] if cell['arm'] == 'shuffled_disease_gene' else graphs[None]
    rows = []; cell_bindings = {}
    for cell in cells:
        edges, weights = cell_graph(cell)
        cell_identity = {'experiment_binding': binding, 'cell': cell,
            'E1_seed': cell['e1_seed'], 'E1_updates': 1000,
            'graph_edges_sha256': driver.graph_array_sha(edges),
            'graph_weights_sha256': driver.graph_array_sha(weights)}
        destination = output / cell['id']; cell_bindings[cell['id']] = stream.bind(destination / 'cell_identity.json', cell_identity)
        if cell['adopt_original']:
            source = original_output / cell['arm']
            receipt = validate_original_adoption(cell, source, original, original_binding, edges, weights, driver, deps)
            save(destination / 'adoption_receipt.json', receipt)
            for seed in settings['e2_seeds']:
                folder = source / f'seed_{seed}'; run = read(folder / 'run_manifest.json')
                rows.append(metric_row(cell, seed, folder, run, adopted=True))
    write_progress_tables(output, rows, pd)
    progress('original_runs_adopted', original_priors=3, original_E2_runs=len(rows), new_priors=12, new_E2_runs=36)
    return dict(settings=settings, output=output, report=report, driver=driver, original=original,
        deps=deps, original_identity=original_identity, genes=genes, original_binding=original_binding,
        base_plan=base_plan, cells=cells, binding=binding, original_output=original_output,
        master_settings=master_settings, merge=merge, inputs=inputs, graphs=graphs,
        rows=rows, cell_bindings=cell_bindings)


def preflight(root, config_path):
    root = Path(root).resolve(); settings = load_settings(config_path, root)
    report = local(root, settings['report'])
    def progress(stage, **detail):
        save(report / 'status.json', {'complete': False, 'status': 'preflight', 'stage': stage,
            'detail': detail, 'pid': os.getpid(), 'updated_KST': now(), 'training_started': False})
        print(json.dumps({'stage': stage, **detail, 'time_KST': now()}, ensure_ascii=False), flush=True)
    values = prepare_protocol(root, config_path, progress)
    record = {'complete': True, 'tests_required_before_launch': True, 'GPU_acquired': False,
        'training_started': False, 'original_priors_verified': 3, 'original_E2_runs_verified': 9,
        'crossed_E1_fits': 15, 'crossed_E2_runs': 45, 'experiment_binding': values['binding'],
        'config_sha256': sha(config_path), 'runner_sha256': sha(__file__), 'completed_KST': now()}
    save(report / 'preflight_verification.json', record)
    progress('preflight_complete_not_launched', **record)
    publish(root, force=True)
    return record


def publish(root, *, force=False):
    """Refresh only the existing report appendix; a publishing error never mutates models."""
    path = Path(root) / 'scripts/04_01_publish_additional_validation.py'
    if not path.is_file(): return
    result = subprocess.run([sys.executable, str(path), '--root', str(root)],
        cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        print(json.dumps({'stage': 'report_publish_warning', 'returncode': result.returncode,
            'message': result.stdout[-2000:], 'time_KST': now()}, ensure_ascii=False), flush=True)


def worker(root, config_path):
    root = Path(root).resolve(); settings = load_settings(config_path, root)
    output, report, logs = (local(root, settings[name]) for name in ('output', 'report', 'logs'))
    for path in (output, report, logs): path.mkdir(parents=True, exist_ok=True)
    lock = (report / 'worker.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = {'status': 'running', 'complete': False, 'pid': os.getpid(), 'started_KST': now()}
    origin = time.monotonic(); durations = {'E1': [], 'E2': []}; phase_start = {}; base_plan = None
    last_publish = [0.0, None]
    def progress(stage, **detail):
        if stage not in phase_start: phase_start[stage] = time.monotonic()
        eta = detail.pop('ETA', None)
        if stage == 'complete':
            eta = {'available': True, 'remaining_seconds': 0, 'estimated_finish_KST': now(), 'basis': 'completed'}
        if eta is None:
            eta = {'available': False, 'reason': 'stage throughput not yet observed; original-run estimate 2–4 h after GPU0 becomes available'}
            if stage == 'joint_full_cell_readouts' and detail.get('processed_cells', 0):
                elapsed = time.monotonic() - phase_start[stage]
                completed = detail['processed_cells']; remaining = detail['total_cells'] - completed
                if elapsed > 1 and completed > 0:
                    seconds = remaining * elapsed / completed
                    training = (sum(durations['E2']) / len(durations['E2'])) if durations['E2'] else 140
                    seconds += training * (base_plan['E2_new'] if base_plan else 36)
                    eta = {'available': True, 'estimated_finish_KST': (datetime.now(ZoneInfo('Asia/Seoul')) + timedelta(seconds=seconds)).isoformat(timespec='seconds'),
                        'remaining_seconds': seconds, 'basis': 'observed joint-readout throughput plus observed/default 140s per remaining E2 fit; approximate'}
            elif stage == 'E2_training' and durations['E2']:
                average = sum(durations['E2']) / len(durations['E2']); remaining = (base_plan['E2_new'] if base_plan else 36) - state.get('completed_new_E2_runs', len(durations['E2']))
                seconds = average * remaining
                eta = {'available': True, 'estimated_finish_KST': (datetime.now(ZoneInfo('Asia/Seoul')) + timedelta(seconds=seconds)).isoformat(timespec='seconds'),
                    'remaining_seconds': seconds, 'basis': 'observed complete E2 wall time; excludes interruptions'}
        state.update(stage=stage, detail=detail, ETA=eta, updated_KST=now())
        save(report / 'status.json', state)
        print(json.dumps({'stage': stage, **detail, 'ETA': eta, 'time_KST': now()}, ensure_ascii=False), flush=True)
        if stage != last_publish[1] or time.monotonic() - last_publish[0] >= 300:
            publish(root); last_publish[:] = [time.monotonic(), stage]
    try:
        values = prepare_protocol(root, config_path, progress)
        driver, original, deps = (values[key] for key in ('driver', 'original', 'deps'))
        np, pd, torch, base, stream, training, Prior, Classifier = deps
        original_identity, genes, original_binding = (values[key] for key in ('original_identity', 'genes', 'original_binding'))
        base_plan, cells, binding = (values[key] for key in ('base_plan', 'cells', 'binding'))
        master_settings, merge, inputs, graphs = (values[key] for key in ('master_settings', 'merge', 'inputs', 'graphs'))
        rows, cell_bindings = values['rows'], values['cell_bindings']; priors = {}
        features, disease_features, relations, gg, gg_weights, actual_edges, actual_weights = inputs
        def cell_graph(cell):
            if cell['arm'] == 'disease_text':return np.empty((2, 0), dtype=np.int64), np.empty(0, dtype=np.float32)
            return graphs[cell['graph_seed']] if cell['arm'] == 'shuffled_disease_gene' else graphs[None]
        with gpu0(progress) as device:
            for cell in cells:
                if cell['adopt_original']:continue
                edges, weights = cell_graph(cell); modified = {**original, 'first_encoder_seed': cell['e1_seed']}
                start = time.monotonic()
                priors[cell['id']] = driver.pretrain(cell['arm'], output / cell['id'],
                    (features, disease_features, relations, gg, gg_weights, edges, weights), modified,
                    cell_bindings[cell['id']], device,
                    lambda stage, cell=cell, **detail: progress(stage, cell_id=cell['id'], e1_seed=cell['e1_seed'], graph_seed=cell['graph_seed'], **detail), deps)
                durations['E1'].append(time.monotonic() - start)
                progress('E1_fit_complete', cell_id=cell['id'], completed_new_priors=len(priors), target_new_priors=12,
                    elapsed_seconds=durations['E1'][-1])
            del inputs, features, disease_features, relations
            progress('loading_full_metadata')
            view = base.read_metadata(Path(original['v0_root']) / 'results/prepared_20261126/metadata.tsv.gz', 20610023, progress)
            weights = base.train_weights(view, 20610023)
            progress('preparing_joint_full_cell_readouts', priors=len(priors), output_dimensions=len(priors) * 128,
                estimated_output_bytes=base_plan['new_readout_array_bytes_excluding_headers'])
            stream.joint_readouts(master_settings['master_h5ad'], {key: pair[0] for key, pair in priors.items()},
                output, weights, merge, device, progress, execution_binding=binding, canonical_genes=genes,
                max_rows=original['readout_max_rows'], max_nnz=original['readout_max_nnz'],
                checkpoint_seconds=original['readout_checkpoint_seconds'])
            del weights
            save(output / 'preparation_manifest.json', {'complete': True, 'execution_binding': binding,
                'cells': 20610023, 'genes': 78414, 'new_prior_count': 12,
                'raw_count_passes': 1, 'same_original_donor_split': True, 'source_data_modified': False})
            for cell in cells:
                if cell['adopt_original']:continue
                gene_vectors, disease_vectors = priors[cell['id']]
                for seed in settings['e2_seeds']:
                    start = time.monotonic(); folder = output / cell['id']
                    result = run_one_E2(cell, seed, folder, gene_vectors, disease_vectors, view, genes,
                        original_identity, cell_bindings[cell['id']], original, device, progress, deps)
                    elapsed = time.monotonic() - start
                    if elapsed > 1: durations['E2'].append(elapsed)
                    state['completed_new_E2_runs'] = sum(not row['adopted_original'] for row in rows) + 1
                    rows.append(metric_row(cell, seed, folder / f'seed_{seed}', result, adopted=False))
                    write_progress_tables(output, rows, pd)
                    progress('E2_fit_complete', cell_id=cell['id'], seed=seed,
                        completed_E2_runs=len(rows), total_E2_runs=45, new_E2_fits=state['completed_new_E2_runs'],
                        elapsed_seconds=elapsed)
        if len(rows) != 45 or sum(row['adopted_original'] for row in rows) != 9:
            raise ValueError('the complete 15-prior/45-E2 crossed grid is required')
        current = base.file_identity(master_settings['master_h5ad'])
        if {key: current[key] for key in ('bytes', 'mtime_ns', 'inode')} != original_identity['original_master_identity']:
            raise ValueError('original master changed during graph reproducibility experiment')
        save(output / 'training_manifest.json', {'complete': True, 'execution_binding': binding,
            **{key: value for key, value in base_plan.items() if key != 'cell_plan'},
            'runs_completed': 45, 'new_E1_fits': 12, 'new_E2_fits': 36, 'adopted_original_E2_fits': 9,
            'same_test_donors': 185, 'original_source_data_modified': False,
            'full_cell_readouts_retained': True, 'new_full_cell_E2_embedding_exports': 0,
            'elapsed_seconds_this_attempt': time.monotonic() - origin, 'completed_KST': now()})
        runs = []
        for row in rows:
            run_dir = Path(row['run_dir']); predictions = run_dir / 'test_donor_predictions.tsv'; marker = run_dir / 'run_manifest.json'
            runs.append({'arm': row['arm'], 'e1_seed': row['e1_seed'], 'graph_seed': row['graph_seed'],
                'e2_seed': row['e2_seed'], 'predictions': str(predictions), 'run_manifest': str(marker),
                'predictions_sha256': sha(predictions), 'run_manifest_sha256': sha(marker),
                'adopted': row['adopted_original']})
        save(output / 'aggregation_inputs.json', {'complete': True, 'expected_runs': 45,
            'config_sha256': sha(config_path), 'execution_binding': binding, 'runs': runs,
            'all_training_complete_before_aggregation': True, 'completed_KST': now()})
        progress('aggregating_reproducibility', E2_runs=45)
        summary = root / 'scripts/03_03_summarize_graph_reproducibility.py'
        subprocess.run([sys.executable, '-u', str(summary), '--root', str(root)], cwd=root, check=True)
        state.update(status='complete', complete=True, completed_KST=now()); progress('complete', E2_runs=45)
        publish(root, force=True)
    except BaseException as error:
        state.update(status='failed', error=repr(error)); progress('failed'); raise
    finally:
        lock.close()


def supervise(root, config_path):
    root = Path(root).resolve(); settings = load_settings(config_path, root)
    report, logs = (local(root, settings[name]) for name in ('report', 'logs'))
    report.mkdir(parents=True, exist_ok=True); logs.mkdir(parents=True, exist_ok=True)
    lock = (report / 'supervisor.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = report / 'supervisor_status.json'; attempt = 0
    def event(stage, **fields):
        record = {'stage': stage, 'supervisor_pid': os.getpid(), 'updated_KST': now(), **fields}
        save(status, record); print(json.dumps(record, ensure_ascii=False), flush=True)
    try:
        ready = read(report / 'ready_to_run.json')
        if ready.get('tests_passed') is not True or ready.get('config_sha256') != sha(config_path) or ready.get('runner_sha256') != sha(__file__):
            raise ValueError('tested readiness must bind exact repeat code and configuration')
        existing = read(report / 'status.json') if (report / 'status.json').exists() else {}
        if existing.get('complete') is True:
            event('complete', already_complete=True); return
        while True:
            attempt += 1; log = logs / f'worker_attempt_{attempt:03d}_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
            command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(root),
                '--config', str(Path(config_path).resolve()), '--worker']
            with log.open('ab', buffering=0) as handle:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                    cwd=root, close_fds=True, env={**os.environ, 'PYTHONUNBUFFERED': '1', 'CUDA_VISIBLE_DEVICES': '0',
                        'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'})
                event('worker_running', child_pid=child.pid, log=str(log), attempt=attempt)
                code = child.wait()
            if code == 0 and read(report / 'status.json').get('complete'):
                event('complete', log=str(log)); return
            if attempt >= settings.get('maximum_worker_attempts', 12):
                event('failed', exit_code=code, log=str(log), retry_limit_reached=True)
                raise RuntimeError('repeated worker failures; inspect bound status/log without changing sources')
            event('retry_wait', exit_code=code, log=str(log), retry_seconds=min(300, 30 * attempt))
            time.sleep(min(300, 30 * attempt))
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / f'configs/{NAME}.json')
    parser.add_argument('--plan', action='store_true', help='Print fixed crossed plan without importing models or launching work')
    parser.add_argument('--preflight', action='store_true', help='Verify original binding and all 3 prior/9 E2 adoptions without GPU or training')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args(argv); settings = load_settings(args.config, args.root)
    if args.plan:
        print(json.dumps(execution_plan(settings, read(local(args.root, settings['base_config']))), ensure_ascii=False, indent=2)); return
    if args.preflight:
        preflight(args.root, args.config); return
    if args.detach:
        report = local(args.root, settings['report'])
        if not (report / 'status.json').exists():
            save(report / 'status.json', {'complete': False, 'status': 'configured', 'stage': 'detached_launch_pending',
                'updated_KST': now(), 'training_started': False})
        logs = local(args.root, settings['logs']); logs.mkdir(parents=True, exist_ok=True)
        path = logs / f'supervisor_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root.resolve()), '--config', str(args.config.resolve())]
        with path.open('ab', buffering=0) as handle:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                cwd=args.root, close_fds=True, start_new_session=True, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        record = {'pid': child.pid, 'session_detached': True, 'command': command, 'log': str(path), 'launched_KST': now()}
        save(logs / 'launch.json', record); print(json.dumps(record, ensure_ascii=False), flush=True)
    elif args.worker:
        worker(args.root, args.config)
    else:
        supervise(args.root, args.config)


if __name__ == '__main__':
    main()
