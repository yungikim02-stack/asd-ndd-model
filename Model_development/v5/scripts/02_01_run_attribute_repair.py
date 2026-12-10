#!/usr/bin/env python3
"""Correct v3 E1 attribute supervision, retain the original full-master E2.

This is an E1 design revision, not a single-component ablation. Real names and
attributes are separate inputs, missing attributes never become positives,
canonical prior vectors come from names, and the custom reconstruction loss is
removed. Frozen BioBERT, projector architecture, GG/DG, all RNA genes, original
donor split, E2 optimization, and validation selection remain unchanged.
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
NAME = 'attribute_repair_20261202'
ARM = 'attribute_repair'
GPU_UUID = 'GPU-00000000-0000-4000-8000-000000000002'
FEATURE_FILES = ('gene_name_features.npy', 'gene_attribute_features.npy',
    'gene_attribute_mask.npy', 'disease_name_features.npy',
    'disease_attribute_features.npy', 'disease_attribute_mask.npy')
SEMANTICS = dict(true_name_attribute_pairs=True, invalid_attributes_excluded=True,
    canonical_prior_from_name=True, reconstruction_loss_removed=True,
    E1_patient_labels_or_expression_used=False, message_passing_layers=0)


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='seconds')


def resolve(root, value):
    value = Path(value)
    return value if value.is_absolute() else Path(root) / value


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    temporary.replace(path)


def module_from_file(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module; spec.loader.exec_module(module)
    return sys.modules[name]


def config(path, root=ROOT):
    value = read(path)
    required = dict(name=NAME, arms=[ARM], same_all_master_cells=20610023,
        same_all_master_genes=78414, same_canonical_undirected_edges=183441,
        same_disease_gene_edges=8660, same_original_donor_split=True,
        num_classes=14, physical_gpu=1, physical_gpu_uuid=GPU_UUID,
        first_encoder_updates=1000, first_encoder_hidden_dim=128,
        first_encoder_feature_weight=0., first_encoder_attribute_weight=.1,
        first_encoder_relation_weight=1., disease_encoder_updates=2580,
        validation_every=258, stop_early=False, external_disease_prior_only=True,
        E1_uses_patient_labels=False, E1_uses_patient_expression=False,
        E2_prior_frozen=True, checkpoint_validation_uses_all_groups_and_cells=True,
        all_genes_retained_in_RNA_readout=True, BioBERT_frozen=True,
        BioBERT_pooling='attention_mask_mean_including_special_tokens',
        projector_changed=False, **SEMANTICS)
    if any(value.get(key) != expected for key, expected in required.items()):
        raise ValueError('v5 full-master E1 repair protocol or fixed comparison settings changed')
    if value.get('seeds') != [20261126, 20261127, 20261128]:
        raise ValueError('all three original E2 seeds are required')
    for key in ('assets', 'output', 'report', 'logs'):
        target = resolve(root, value[key]).resolve()
        if not target.is_relative_to(Path(root).resolve()) or NAME not in target.parts:
            raise ValueError('v5 writes must remain in the named experiment folders')
    reference = read(Path(value['v3_root']) / 'configs/no_gnn_prior_20261201.json')
    preserved = ('primary_seed', 'seeds', 'disease_encoder_updates', 'validation_every',
        'stop_early', 'checkpoint_selection', 'disease_learning_rate', 'contrastive_weight',
        'temperature', 'cells_per_bag', 'classification_min_cells', 'contrastive_min_cells',
        'donors_per_class', 'first_encoder_seed', 'first_encoder_learning_rate',
        'first_encoder_attribute_sample_size', 'first_encoder_relation_sample_size',
        'first_encoder_temperature', 'first_encoder_checkpoint_every',
        'export_primary_seed_embeddings_all_cells')
    if any(value.get(key) != reference.get(key) for key in preserved):
        raise ValueError('original v3 E2 or matched E1 training budget changed')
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
    from attribute_repair.model import AttributeRepairPriorPretrainer
    from disease_prior.model import DiseasePriorClassifier
    return np, pd, torch, base, stream, training, AttributeRepairPriorPretrainer, DiseasePriorClassifier


def gpu_helpers(settings):
    return module_from_file('v5_readonly_selected_gpu', Path(settings['v4_root']) /
        'src/disease_text_views/selected_gpu.py')


def code_snapshot(root, settings):
    paths = [Path(root) / 'scripts/02_01_run_attribute_repair.py',
        Path(root) / 'scripts/01_01_prepare_attributes.py',
        Path(root) / 'src/attribute_repair/model.py',
        Path(settings['v3_root']) / 'src/no_gnn_prior/model.py',
        Path(settings['v1_root']) / 'src/disease_prior/model.py',
        Path(settings['v1_root']) / 'src/disease_prior/objectives.py',
        Path(settings['v0_root']) / 'scripts/run_full_master_ablations.py',
        Path(settings['v0_root']) / 'scripts/run_text_encoder_ablation.py',
        Path(settings['v0_root']) / 'scripts/train_model.py',
        Path(settings['v4_root']) / 'src/disease_text_views/selected_gpu.py']
    return {str(path.resolve()): sha(path) for path in paths}


def build_identity(root, settings, config_path, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    v0 = Path(settings['v0_root']); assets = resolve(root, settings['assets'])
    identity, genes = base.execution_identity(v0, {**settings,
        'original_config': str(v0 / 'configs/run_20261126.json')})
    manifest = read(assets / 'asset_manifest.json')
    if manifest.get('complete') is not True:
        raise ValueError('separate-name/attribute assets are incomplete')
    if manifest.get('canonical_gene_order_sha256') != identity['canonical_gene_order_sha256']:
        raise ValueError('attribute feature rows differ from the original canonical gene order')
    if (manifest.get('canonical_export') != 'shared projection of NAME features'
            or manifest.get('patient_data_used') is not False
            or manifest.get('graphs_changed') is not False):
        raise ValueError('attribute asset semantics or external-only provenance changed')
    for filename, record in manifest.get('files', {}).items():
        if sha(assets / filename) != record['sha256']:
            raise ValueError('completed name/attribute asset snapshot changed')
    records = {name: base.file_identity(assets / name, hash_contents=True)
        for name in (*FEATURE_FILES, 'asset_manifest.json')}
    reference = Path(settings['baseline_reference'])
    runs = {}
    for seed in settings['seeds']:
        path = reference / f'seed_{seed}/run_manifest.json'; record = read(path)
        if record.get('complete') is not True or record.get('updates_completed') != 2580:
            raise ValueError('v3 reference needs three completed original fits')
        runs[str(seed)] = base.file_identity(path, hash_contents=True)
    external = Path(settings['external_assets'])
    graph_files = ('disease_gene_edges.tsv', 'relation_text_features.npy', 'manifest.json')
    identity.update(schema_version=1, config_sha256=sha(config_path),
        v5_code_sha256=code_snapshot(root, settings), attribute_assets=records,
        external_assets={name: base.file_identity(external / name, hash_contents=True)
            for name in graph_files}, readonly_v3_reference=runs,
        E1_change_bundle=True, E2_unchanged=True, **SEMANTICS)
    return identity, genes


def load_inputs(root, settings, genes, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    assets = resolve(root, settings['assets']); external = Path(settings['external_assets'])
    values = {name.removesuffix('.npy'): np.load(assets / name, allow_pickle=False)
        for name in FEATURE_FILES}
    for prefix, n in (('gene', len(genes)), ('disease', 13)):
        names, attributes, mask = (values[prefix + suffix] for suffix in
            ('_name_features', '_attribute_features', '_attribute_mask'))
        if (names.shape != (n, 768) or attributes.shape != names.shape or
                mask.shape != (n,) or mask.dtype != np.bool_):
            raise ValueError('name, attribute and validity mask dimensions changed')
        if not np.isfinite(names).all() or not np.isfinite(attributes).all():
            raise ValueError('nonfinite fixed name/attribute features')
        if not np.allclose(np.linalg.norm(names, axis=1), 1, atol=2e-6):
            raise ValueError('name features need the original row-L2 scale')
        if not np.allclose(np.linalg.norm(attributes[mask], axis=1), 1, atol=2e-6):
            raise ValueError('valid attribute features need row-L2 scale')
        if np.any(attributes[~mask] != 0):
            raise ValueError('invalid attribute slots must be zero and never sampled')
    checkpoint = torch.load(Path(settings['v0_root']) /
        'assets/full_master_prior_20261126/first_encoder/first_encoder.pt',
        map_location='cpu', weights_only=True)
    if tuple(checkpoint['gene_ids']) != tuple(genes):
        raise ValueError('original GG graph gene order changed')
    gg = checkpoint['state_dict']['edge_index'].cpu()
    gg_weight = checkpoint['state_dict']['edge_weight'].cpu()
    if gg.shape != (2, 183441): raise ValueError('original GG budget changed')
    frame = pd.read_csv(external / 'disease_gene_edges.tsv', sep='\t', keep_default_na=False)
    lookup = {gene: i for i, gene in enumerate(genes)}
    if len(frame) != 8660 or not frame.gene_id.isin(lookup).all():
        raise ValueError('original disease-gene associations changed')
    dg = np.stack((frame.class_index.to_numpy(dtype=np.int64) - 1,
        frame.gene_id.map(lookup).to_numpy(dtype=np.int64)))
    return dict(**values, gg_edge_index=gg, gg_edge_weight=gg_weight,
        dg_edge_index=dg, dg_edge_weight=frame.weight.to_numpy(dtype=np.float32),
        relation_features=np.load(external / 'relation_text_features.npy', allow_pickle=False))


def pretrain(folder, inputs, settings, binding, device, progress, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'prior_manifest.json'
    expected = dict(execution_binding=binding, variant=ARM, **SEMANTICS)
    stream.bind(folder / 'prior_identity.json', expected)
    if marker.exists() and read(marker).get('complete'):
        manifest = read(marker)
        if manifest.get('execution_binding') != binding:
            raise ValueError('completed E1 belongs to another protocol')
        for filename, digest in manifest['outputs_sha256'].items():
            if sha(folder / filename) != digest: raise ValueError('completed prior bytes changed')
        return np.load(folder / 'gene_embeddings.npy'), np.load(folder / 'disease_embeddings.npy')
    training.set_seed(settings['first_encoder_seed']); torch.set_num_threads(settings['torch_threads'])
    model = Prior(inputs['gene_name_features'], inputs['disease_name_features'],
        inputs['gg_edge_index'], inputs['gg_edge_weight'], inputs['dg_edge_index'],
        inputs['dg_edge_weight'], relation_features=inputs['relation_features'],
        gene_attribute_features=inputs['gene_attribute_features'],
        disease_attribute_features=inputs['disease_attribute_features'],
        gene_attribute_mask=inputs['gene_attribute_mask'],
        disease_attribute_mask=inputs['disease_attribute_mask'], hidden_dim=128,
        layers=2, dropout=settings['first_encoder_dropout']).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=settings['first_encoder_learning_rate'], weight_decay=.01)
    generator = torch.Generator().manual_seed(settings['first_encoder_seed'])
    history = []; start = 1; last = folder / 'prior_last_state.pt'
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        if state.get('identity') != expected: raise ValueError('E1 resume binding mismatch')
        model.load_state_dict(state['state_dict']); optimizer.load_state_dict(state['optimizer'])
        generator.set_state(state['generator'].cpu()); torch.set_rng_state(state['torch_rng'].cpu())
        if torch.device(device).type == 'cuda':
            torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng']])
        history = state['history']; start = state['update'] + 1
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for update in range(start, settings['first_encoder_updates'] + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        losses = model.pretraining_loss(generator=generator,
            attribute_sample_size=settings['first_encoder_attribute_sample_size'],
            relation_sample_size=settings['first_encoder_relation_sample_size'],
            temperature=settings['first_encoder_temperature'], feature_weight=0.,
            attribute_weight=settings['first_encoder_attribute_weight'],
            relation_weight=settings['first_encoder_relation_weight'])
        if not torch.isfinite(losses['loss']): raise RuntimeError('nonfinite corrected E1 loss')
        for key in ('attribute_valid_anchors', 'gg_valid_anchors', 'dg_valid_anchors'):
            if losses[key] <= 0: raise RuntimeError(f'E1 performed no actual {key}')
        losses['loss'].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        record = {'update': update, **{k: float(v.detach()) if isinstance(v, torch.Tensor) else v
            for k, v in losses.items() if (isinstance(v, torch.Tensor) and v.ndim == 0)
            or isinstance(v, (int, float))}}
        history.append(record)
        if update % 25 == 0 or update == settings['first_encoder_updates']:
            progress('E1_training', variant=ARM, update=update,
                target_updates=settings['first_encoder_updates'],
                **{k: v for k, v in record.items() if k != 'update'})
        if update % settings['first_encoder_checkpoint_every'] == 0 or update == settings['first_encoder_updates']:
            stream.durable_torch(last, dict(identity=expected, update=update,
                state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                generator=generator.get_state(), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.device(device).type == 'cuda' else [],
                history=history))
            pd.DataFrame(history).to_csv(folder / 'prior_training.tsv', sep='\t', index=False)
    model.eval(); prior = model.export_frozen_prior()
    genes = prior.gene_embeddings.cpu().numpy(); diseases = prior.disease_embeddings.cpu().numpy()
    if genes.shape != (len(inputs['gene_name_features']), 128) or diseases.shape != (13, 128):
        raise ValueError('E1 export lost original gene/disease rows')
    if not np.isfinite(genes).all() or not np.isfinite(diseases).all():
        raise ValueError('nonfinite E1 exported vectors')
    stream.atomic_npy(folder / 'gene_embeddings.npy', genes)
    stream.atomic_npy(folder / 'disease_embeddings.npy', diseases)
    stream.durable_torch(folder / 'first_encoder.pt', dict(state_dict=model.cpu().state_dict(),
        variant=ARM, execution_binding=binding, updates=settings['first_encoder_updates'],
        model_class='attribute_repair.model.AttributeRepairPriorPretrainer', **SEMANTICS))
    outputs = ['gene_embeddings.npy', 'disease_embeddings.npy', 'first_encoder.pt', 'prior_training.tsv']
    save(marker, dict(complete=True, **expected, updates=settings['first_encoder_updates'],
        genes=len(genes), diseases=len(diseases), patient_diagnoses_used=False,
        patient_expression_used=False, trainable_parameters=parameter_count,
        valid_gene_attributes=int(inputs['gene_attribute_mask'].sum()),
        valid_disease_attributes=int(inputs['disease_attribute_mask'].sum()),
        outputs_sha256={filename: sha(folder / filename) for filename in outputs}))
    del model, optimizer, prior
    if torch.device(device).type == 'cuda': torch.cuda.empty_cache()
    return genes, diseases


def train_all(root, settings, identity, binding, genes, gene_vectors, disease_vectors, view, device, progress, deps):
    np, pd, torch, base, stream, training, Prior, Classifier = deps
    output = resolve(root, settings['output']); folder = output / ARM
    readouts = np.load(folder / 'readouts.npy', mmap_mode='r', allow_pickle=False)
    if readouts.shape != (20610023, 128): raise ValueError('all original cells must be encoded')
    train_settings = training.TrainingSettings(max_updates=2580, validation_every=258,
        patience=11, learning_rate=settings['disease_learning_rate'],
        contrastive_weight=settings['contrastive_weight'], temperature=settings['temperature'])
    completed = []
    for seed in settings['seeds']:
        destination = folder / f'seed_{seed}'; destination.mkdir(parents=True, exist_ok=True)
        run_identity = dict(schema_version=1, protocol_execution_identity_sha256=binding,
            variant=ARM, seed=seed, canonical_gene_order_sha256=identity['canonical_gene_order_sha256'],
            prior_array_sha256=base.array_sha(gene_vectors),
            disease_prior_array_sha256=base.array_sha(disease_vectors),
            readout_identity=base.file_identity(folder / 'readouts.npy'),
            scaler_files={name: base.file_identity(folder / name, hash_contents=True)
                for name in ('train_mean.npy', 'train_std.npy')},
            original_metadata_identity=identity['prepared_assets']['metadata.tsv.gz'],
            training_settings=vars(train_settings), cells=len(readouts), genes=len(genes), **SEMANTICS)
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
        reference = Path(settings['baseline_reference']) / f'seed_{seed}'
        baseline = read(reference / 'run_manifest.json')
        if sampler.manifest != baseline['sampling'] or vars(train_settings) != baseline['settings']:
            raise ValueError('v3 E2 sampler/settings changed')
        initial_sampler_sha256 = base.digest_json(sampler.state_dict())
        result = training.optimize_model(model, readouts, view, destination, device=device, seed=seed,
            settings=train_settings, sampler=sampler, progress=lambda value: progress('E2_training',
                variant=ARM, seed=seed, source_stage=value.get('stage'),
                **{key: val for key, val in value.items() if key not in ('stage', 'seed', 'variant')}))
        if result['updates_completed'] != 2580: raise ValueError('incomplete E2 training budget')
        reference_last = torch.load(reference / 'last_state.pt', map_location='cpu', weights_only=False)
        final_sampler_sha256 = base.digest_json(sampler.state_dict())
        if final_sampler_sha256 != base.digest_json(reference_last['sampler']):
            raise ValueError('same-seed E2 sampling trajectory differs from v3')
        del reference_last
        save(destination / 'sampling_match_audit.json', dict(complete=True, seed=seed,
            same_original_sampler_class=True, same_original_training_settings=True,
            same_original_sampling_manifest=True, initial_sampler_sha256=initial_sampler_sha256,
            final_sampler_sha256=final_sampler_sha256, final_sampler_state_matches_v3=True,
            classification_and_contrastive_batches_drawn_in_original_order=True))
        for filename in ('best_model.pt', 'last_state.pt'):
            path = destination / filename
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            checkpoint.update(model_name='v5_attribute_repair',
                model_class='disease_prior.model.DiseasePriorClassifier', execution_binding=binding, **SEMANTICS)
            if filename == 'best_model.pt':
                restored = Classifier.from_checkpoint(checkpoint).to(device).eval(); model.eval()
                with torch.no_grad():
                    probe = torch.from_numpy(np.array(readouts[:4], dtype=np.float32, copy=True)).to(device)
                    left = model.forward_readout_cells(probe)['cell_embedding']
                    right = restored.forward_readout_cells(probe)['cell_embedding']
                    if not torch.equal(left, right) or not torch.equal(model.diagnosis_decoder(left), restored.diagnosis_decoder(right)):
                        raise ValueError('selected v5 E2 checkpoint roundtrip failed')
                del restored
            stream.durable_torch(path, checkpoint); del checkpoint
        result.update(complete=True, model_name='v5_attribute_repair', variant=ARM,
            execution_identity_sha256=base.digest_json(run_identity), execution_binding=binding,
            canonical_gene_order_sha256=identity['canonical_gene_order_sha256'],
            all_master_cells_in_readout=len(readouts), same_original_donor_split=True,
            source_data_modified=False, new_confirmatory_test_cohort=False,
            E1_gene_and_disease_prior_frozen=True, true_diagnosis_is_not_forward_input=True,
            final_sampler_state_matches_v3=True, graph_edges_retained_for_losses=True,
            original_v3_E2_classifier_loss_sampler_and_selection_unchanged=True,
            checkpoint_validation_uses_all_groups_and_cells=True,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), **SEMANTICS)
        tracked = ['best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json',
            'sampling_match_audit.json', 'test_donor_predictions.tsv', 'test_group_predictions.tsv',
            'val_donor_predictions.tsv', 'val_group_predictions.tsv']
        if export:
            path = destination / 'cell_embeddings.npy'
            if path.exists(): base.check_npy(path, (len(readouts), 128))
            else:
                training.export_cell_embeddings(model, readouts, path, device=device,
                    progress=lambda value: progress('primary_embedding_export', variant=ARM, seed=seed,
                        **{key: val for key, val in value.items() if key not in ('stage', 'seed', 'variant')}))
            result['all_cell_embeddings'] = str(path); tracked.append('cell_embeddings.npy')
        result['output_files'] = {name: base.file_identity(destination / name,
            hash_contents=name != 'cell_embeddings.npy') for name in tracked}
        save(destination / 'evaluation.json', result); save(destination / 'run_manifest.json', result)
        completed.append(result); del model, sampler; torch.cuda.empty_cache()
    save(output / 'training_manifest.json', dict(complete=True, arms=[ARM], seeds=settings['seeds'],
        runs_completed=3, execution_binding=binding, all_master_cells=len(readouts),
        all_master_genes=len(genes), completed_KST=now(), **SEMANTICS))


def worker(root, config_path, *, prepare_only=False):
    root = Path(root).resolve(); settings = config(config_path, root)
    # This must precede torch import or any CUDA query by a Python library.
    os.environ['CUDA_VISIBLE_DEVICES'] = settings['physical_gpu_uuid']
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    output, reports = resolve(root, settings['output']), resolve(root, settings['report'])
    output.mkdir(parents=True, exist_ok=True); reports.mkdir(parents=True, exist_ok=True)
    state = dict(complete=False, status='running', pid=os.getpid(), started_KST=now(),
        physical_gpu=1, physical_gpu_uuid=GPU_UUID)
    def progress(stage, **detail):
        state.update(stage=stage, detail=detail, updated_KST=now())
        save(reports / 'status.json', state)
        print(json.dumps(dict(stage=stage, time_KST=now(), **detail), ensure_ascii=False), flush=True)
    lock = (reports / 'worker.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        helpers = gpu_helpers(settings)
        # Share the physical GPU1 advisory lock with existing v4 GPU1 workers.
        with helpers.acquire_selected_gpu(Path(settings['v4_root']), 1, GPU_UUID, progress,
                poll_seconds=15, confirm_seconds=2, owner='v5_' + NAME):
            deps = dependencies(settings, root)
            np, pd, torch, base, stream, training, Prior, Classifier = deps
            gpu = helpers.verify_selected_gpu(1, GPU_UUID, torch_module=torch)
            save(reports / 'gpu_identity.json', gpu); progress('verified_physical_gpu1', gpu_identity=gpu)
            prep = module_from_file('v5_prepare_attributes', root / 'scripts/01_01_prepare_attributes.py')
            definition = resolve(root, settings['ms_definition_path']) if settings.get('ms_definition_path') else None
            prep.prepare(root=root, device='cuda:0', progress=progress, ms_definition_path=definition)
            if prepare_only:
                state.update(complete=True, status='assets_ready', completed_KST=now(), training_started=False)
                progress('attribute_assets_complete')
                return
            progress('validating_protocol')
            identity, genes = build_identity(root, settings, config_path, deps)
            binding = stream.bind(output / 'protocol_identity.json', identity)
            save(reports / 'design.json', settings)
            v0 = Path(settings['v0_root']); original = read(v0 / 'configs/run_20261126.json')
            from data_preparation import require_final_master
            _, merge = require_final_master(original['master_h5ad'], original['master_manifest'])
            if list(merge['shape']) != [20610023, 78414]: raise ValueError('canonical master shape changed')
            reference = Path(settings['baseline_reference']); alias = output / 'v3_reference'
            if alias.is_symlink():
                if alias.resolve() != reference.resolve(): raise ValueError('v3 reference changed')
            elif alias.exists(): raise ValueError('v3 reference must be a read-only symlink')
            else: alias.symlink_to(reference, target_is_directory=True)
            save(output / 'legacy_reference.json', dict(path=str(reference), symlink=str(alias),
                role='original full-master v3 E1 and three completed E2 seeds',
                E1_design_revision_not_single_factor=True, original_outputs_modified=False))
            inputs = load_inputs(root, settings, genes, deps)
            gene_vectors, disease_vectors = pretrain(output / ARM, inputs, settings, binding,
                'cuda:0', progress, deps)
            del inputs
            view = base.read_metadata(v0 / 'results/prepared_20261126/metadata.tsv.gz', 20610023, progress)
            weights = base.train_weights(view, 20610023)
            stream.joint_readouts(original['master_h5ad'], {ARM: gene_vectors}, output, weights,
                merge, 'cuda:0', progress, execution_binding=binding, canonical_genes=genes,
                max_rows=settings['readout_max_rows'], max_nnz=settings['readout_max_nnz'],
                checkpoint_seconds=settings['readout_checkpoint_seconds'])
            del weights
            save(output / 'preparation_manifest.json', dict(complete=True, execution_binding=binding,
                cells=20610023, genes=78414, arms=[ARM], source_data_modified=False,
                raw_count_passes=1, same_original_donor_split=True,
                all_genes_retained_in_RNA_readout=True, **SEMANTICS))
            train_all(root, settings, identity, binding, genes, gene_vectors, disease_vectors,
                view, 'cuda:0', progress, deps)
            current = base.file_identity(original['master_h5ad'])
            if {key: current[key] for key in ('bytes', 'mtime_ns', 'inode')} != identity['original_master_identity']:
                raise ValueError('original canonical master changed')
            if code_snapshot(root, settings) != identity['v5_code_sha256']:
                raise ValueError('scientific implementation changed while worker was running')
        progress('reporting')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', **{key: '2' for key in
            ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS')}}
        subprocess.run([sys.executable, '-u', str(root / settings['report_script']),
            '--root', str(root), '--config', str(Path(config_path).resolve())], cwd=root, env=env, check=True)
        state.update(complete=True, status='complete', completed_KST=now()); progress('complete')
    except BaseException as error:
        state.update(status='failed', complete=False, error=repr(error)); progress('failed'); raise
    finally:
        lock.close()


def supervise(root, config_path):
    root = Path(root).resolve(); settings = config(config_path, root)
    report, logs = resolve(root, settings['report']), resolve(root, settings['logs'])
    report.mkdir(parents=True, exist_ok=True); logs.mkdir(parents=True, exist_ok=True)
    lock = (report / 'supervisor.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    attempt = 0
    def emit(stage, **facts):
        value = dict(stage=stage, pid=os.getpid(), session_detached=True, attempt=attempt,
            updated_KST=now(), complete=stage == 'complete', physical_gpu=1, **facts)
        save(report / 'supervisor_status.json', value)
        print(json.dumps(value, ensure_ascii=False), flush=True)
    try:
        ready = report / 'ready_to_run.json'
        while not ready.exists() or read(ready).get('complete') is not True:
            emit('waiting_for_tested_code_and_inputs', readiness_marker=str(ready)); time.sleep(30)
        marker = read(ready)
        if marker.get('tests_passed') is not True or marker.get('config_sha256') != sha(config_path):
            raise ValueError('tested readiness marker/config binding invalid')
        if marker.get('code_sha256') is not None and marker['code_sha256'] != code_snapshot(root, settings):
            raise ValueError('tested readiness code hashes changed')
        while True:
            attempt += 1
            log = logs / f'worker_attempt_{attempt:03d}_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
            with log.open('ab', buffering=0) as handle:
                child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                    '--root', str(root), '--config', str(Path(config_path).resolve()), '--worker'],
                    stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                    cwd=root, close_fds=True, env={**os.environ, 'CUDA_VISIBLE_DEVICES': GPU_UUID,
                        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'PYTHONUNBUFFERED': '1',
                        'OMP_NUM_THREADS': str(settings['torch_threads']),
                        'MKL_NUM_THREADS': str(settings['torch_threads'])})
                emit('worker_running', child_pid=child.pid, log=str(log)); code = child.wait()
            if code == 0 and (report / 'status.json').exists() and read(report / 'status.json').get('complete'):
                emit('complete', log=str(log)); return
            # Retry transient interruptions, but never silently accept changed scientific code.
            if marker.get('code_sha256') is not None and marker['code_sha256'] != code_snapshot(root, settings):
                raise ValueError('scientific code changed; rerun readiness verification before resume')
            emit('retry_wait', exit_code=code, log=str(log), retry_in_seconds=30)
            time.sleep(30)
    except BaseException as error:
        emit('supervisor_failed', error=repr(error)); raise
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, default=ROOT / f'configs/{NAME}.json')
    parser.add_argument('--detach', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--prepare-only', action='store_true', help='prepare fixed attribute assets under GPU1 lease; no E1/E2 training')
    args = parser.parse_args(argv)
    settings = config(args.config, args.root)
    if args.preflight:
        print(json.dumps(dict(complete=True, config_valid=True, training_started=False,
            physical_gpu=1, physical_gpu_uuid=GPU_UUID, **SEMANTICS))); return
    if args.detach:
        logs = resolve(args.root, settings['logs']); logs.mkdir(parents=True, exist_ok=True)
        log = logs / f'supervisor_{datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S")}.log'
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root',
            str(args.root.resolve()), '--config', str(args.config.resolve())]
        with log.open('ab', buffering=0) as handle:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle,
                stderr=subprocess.STDOUT, cwd=args.root, start_new_session=True, close_fds=True,
                env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        value = dict(pid=child.pid, session_detached=True, log=str(log), launched_KST=now(),
            command=command, physical_gpu=1, physical_gpu_uuid=GPU_UUID)
        save(logs / 'launch.json', value); print(json.dumps(value), flush=True)
    elif args.prepare_only:
        worker(args.root, args.config, prepare_only=True)
    elif args.worker:
        worker(args.root, args.config)
    else:
        supervise(args.root, args.config)


if __name__ == '__main__':
    main()
