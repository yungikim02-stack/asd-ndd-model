#!/usr/bin/env python3
"""Detached full-cohort Transformer experiment with disease in every new NCE.

The worker owns only v2 artifacts. Fixed external prior, schedules, train-only
scalers and scientific sources are bound before optimization. Supervision is
never a forward input. Every arm uses real disease anchors in its NCE loss.
"""
from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
NAME = 'disease_transformer_20261201'
ARMS = ('mlp_fusion', 'transformer_real', 'transformer_random_memory')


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


def array_sha(values):
    return hashlib.sha256(values.tobytes(order='C')).hexdigest()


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
        'disease_encoder_updates': 2580, 'validation_every': 258, 'stop_early': False,
        'every_new_contrastive_objective_uses_disease': True,
        'E1_gene_only_contrastive_loss': False, 'E1_uses_patient_labels': False,
        'E1_uses_patient_expression': False, 'E2_prior_frozen': True,
        'evidence_readout_dim': 1792, 'final_heldout_evaluation_all_eligible_cells': True,
        'validation_panel_max_cells_per_group': 128}
    if any(value.get(key) != expected for key, expected in fixed.items()):
        raise ValueError('fixed full-data, disease-contrastive or learning-budget protocol changed')
    if tuple(value.get('arms', ())) != ARMS or value.get('seeds') != [20261126, 20261127, 20261128]:
        raise ValueError('three matched arms and three fixed E2 seeds are required')
    if any(not math.isfinite(value.get(key, float('nan'))) or value[key] <= 0 for key in
            ('contrastive_weight', 'first_encoder_attribute_weight', 'first_encoder_relation_weight')):
        raise ValueError('mandatory disease contrastive objectives require positive finite weights')
    for key in ('assets', 'output', 'report', 'logs'):
        target = resolve(root, value[key]).resolve()
        if not target.is_relative_to(Path(root).resolve()) or NAME not in target.parts:
            raise ValueError('all writes must stay in the new v2 experiment folders')
    return value


def dependencies(settings, root=ROOT):
    v0, v1 = Path(settings['v0_root']), Path(settings['v1_root'])
    for path in (v0 / 'scripts', v0 / 'src', Path(root) / 'src', Path(root) / 'scripts'):
        if str(path) not in sys.path: sys.path.insert(0, str(path))
    import numpy as np
    import pandas as pd
    import torch
    import run_full_master_ablations as base
    import run_text_encoder_ablation as stream
    import train_model as training
    from disease_transformer.model import DiseaseOnlyPriorPretrainer, DiseaseTransformerClassifier
    from disease_transformer.objectives import disease_prototype_nce_from_logits
    from prepare_expression_evidence import prepare_evidence_cache
    name = 'v2_reused_external_asset_loader'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, v1 / 'scripts/run_disease_prior.py')
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return dict(np=np, pd=pd, torch=torch, base=base, stream=stream, training=training,
        Prior=DiseaseOnlyPriorPretrainer, Classifier=DiseaseTransformerClassifier,
        nce=disease_prototype_nce_from_logits, prepare_cache=prepare_evidence_cache,
        external_loader=sys.modules[name])


def build_identity(root, settings, config_path, deps):
    root, v0, v1 = Path(root), Path(settings['v0_root']), Path(settings['v1_root'])
    base = deps['base']; external = Path(settings['external_assets'])
    identity, genes = base.execution_identity(v0, {**settings, 'original_config': str(v0 / 'configs/run_20261126.json')})
    required = ['disease_nodes.tsv', 'disease_gene_edges.tsv', 'disease_text_features.npy',
                'relation_text_features.npy', 'manifest.json', 'text_features_manifest.json']
    for name in ('manifest.json', 'text_features_manifest.json'):
        if not read(external / name).get('complete'): raise ValueError('external prior must be complete')
    external_manifest = read(external / 'manifest.json')
    for name, record in external_manifest['files'].items():
        if sha(external / name) != record['sha256']: raise ValueError('external snapshot output changed')
    source_names = ['scripts/run_disease_transformer.py', 'scripts/prepare_expression_evidence.py',
                    'src/disease_transformer/model.py', 'src/disease_transformer/objectives.py']
    identity.update(schema_version=1, config_sha256=sha(config_path),
        v2_code_sha256={name: sha(root / name) for name in source_names},
        reused_source_sha256={str(path): sha(path) for path in [v1 / 'scripts/run_disease_prior.py',
            v1 / 'src/disease_prior/model.py', v1 / 'src/disease_prior/objectives.py',
            v0 / 'scripts/run_text_encoder_ablation.py']},
        external_assets={name: base.file_identity(external / name, hash_contents=True) for name in required},
        gene_feature_source=base.file_identity(v0 / settings['gene_feature_source'], hash_contents=True),
        all_new_contrastive_learning_uses_disease=True,
        E1_patient_labels_or_expression_used=False)
    manifest = read((v0 / settings['gene_feature_source']).with_name('harmonized_features_manifest.json'))
    if not manifest.get('complete') or manifest['features_sha256'] != identity['gene_feature_source']['sha256']:
        raise ValueError('frozen gene features changed')
    return identity, genes


def pretrain_prior(folder, inputs, settings, binding, device, progress, deps):
    np, torch, Prior = deps['np'], deps['torch'], deps['Prior']
    stream, training = deps['stream'], deps['training']
    features, disease, relations, gg, gg_weights, dg, dg_weights = inputs
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    identity = {'execution_binding': binding, 'dg_edges_sha256': array_sha(dg),
        'dg_weights_sha256': array_sha(dg_weights), 'all_contrastive_anchors_are_disease': True}
    stream.bind(folder / 'prior_identity.json', identity)
    marker = folder / 'prior_manifest.json'
    if marker.exists() and read(marker).get('complete'):
        result = read(marker)
        if result.get('execution_binding') != binding: raise ValueError('completed prior binding changed')
        for name, digest in result['outputs_sha256'].items():
            if sha(folder / name) != digest: raise ValueError('completed prior bytes changed')
        return np.load(folder / 'gene_embeddings.npy'), np.load(folder / 'disease_embeddings.npy')
    training.set_seed(settings['first_encoder_seed']); torch.set_num_threads(settings['torch_threads'])
    model = Prior(features, disease, gg, gg_weights, torch.as_tensor(dg), torch.as_tensor(dg_weights),
        relation_features=relations, hidden_dim=settings['first_encoder_hidden_dim'],
        layers=settings['first_encoder_layers'], dropout=settings['first_encoder_dropout']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['first_encoder_learning_rate'], weight_decay=.01)
    generator = torch.Generator().manual_seed(settings['first_encoder_seed'])
    last, history, start = folder / 'prior_last_state.pt', [], 1
    if last.exists():
        checkpoint = torch.load(last, map_location=device, weights_only=False)
        if checkpoint['identity'] != identity: raise ValueError('E1 resume identity changed')
        model.load_state_dict(checkpoint['state_dict']); optimizer.load_state_dict(checkpoint['optimizer'])
        generator.set_state(checkpoint['generator'].cpu()); torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if torch.device(device).type == 'cuda': torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint['cuda_rng']])
        history, start = checkpoint['history'], checkpoint['update'] + 1
    for update in range(start, settings['first_encoder_updates'] + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        losses = model.pretraining_loss(generator=generator,
            relation_sample_size=settings['first_encoder_relation_sample_size'],
            temperature=settings['first_encoder_temperature'],
            feature_weight=settings['first_encoder_feature_weight'],
            attribute_weight=settings['first_encoder_attribute_weight'],
            relation_weight=settings['first_encoder_relation_weight'])
        if (not torch.isfinite(losses['loss']) or losses['disease_attribute_valid_anchors'] <= 0
                or losses['dg_valid_anchors'] <= 0):
            raise RuntimeError('E1 requires finite disease-text and disease-gene contrastive learning every update')
        losses['loss'].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5); optimizer.step()
        record = {'update': update, **{key: float(value.detach()) if isinstance(value, torch.Tensor) else value
            for key, value in losses.items() if (isinstance(value, torch.Tensor) and value.ndim == 0)
            or isinstance(value, (int, float))}}
        history.append(record)
        if update % 25 == 0: progress('E1_training', **record, target_updates=settings['first_encoder_updates'])
        if update % settings['first_encoder_checkpoint_every'] == 0 or update == settings['first_encoder_updates']:
            stream.durable_torch(last, {'identity': identity, 'update': update, 'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'generator': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.device(device).type == 'cuda' else [], 'history': history})
            deps['pd'].DataFrame(history).to_csv(folder / 'prior_training.tsv', sep='\t', index=False)
    frozen = model.export_frozen_prior()
    genes, diseases = frozen.gene_embeddings.cpu().numpy(), frozen.disease_embeddings.cpu().numpy()
    dimension = settings['first_encoder_hidden_dim']
    if genes.shape != (len(features), dimension) or diseases.shape != (len(disease), dimension):
        raise ValueError('E1 must retain every canonical gene and disease')
    stream.atomic_npy(folder / 'gene_embeddings.npy', genes); stream.atomic_npy(folder / 'disease_embeddings.npy', diseases)
    stream.durable_torch(folder / 'first_encoder.pt', {'state_dict': model.cpu().state_dict(),
        'execution_binding': binding, 'updates': settings['first_encoder_updates'], 'model_name': 'v2_disease_only_E1'})
    save(marker, {'complete': True, **identity, 'updates': settings['first_encoder_updates'],
        'genes': len(genes), 'diseases': len(diseases), 'patient_diagnoses_used': False,
        'patient_expression_used': False, 'gene_only_contrastive_objectives': False,
        'outputs_sha256': {name: sha(folder / name) for name in
            ['gene_embeddings.npy', 'disease_embeddings.npy', 'first_encoder.pt', 'prior_training.tsv']}})
    del model, optimizer, frozen
    if torch.device(device).type == 'cuda': torch.cuda.empty_cache()
    return genes, diseases


class DiseaseBagPlan:
    """Deterministic train-only bags, fully planned before any model sees them."""
    def __init__(self, metadata, *, num_classes, seed, updates, cells_per_bag=32,
                 classification_min_cells=3, donors_per_class=2):
        import numpy as np
        train = metadata.loc[metadata.model_split.eq('train')]
        groups, donor_groups = {}, {}
        donor_labels = train.groupby('donor_id', observed=True).class_index.first().to_dict()
        for key, frame in train.groupby(['donor_id', 'broad_cell_type', 'coarse_region'], observed=True, sort=True):
            if len(frame) < classification_min_cells: continue
            key = tuple(map(str, key)); groups[key] = frame.master_row.to_numpy(dtype=np.int64)
            donor_groups.setdefault(key[0], []).append(key)
        if set(donor_groups) != set(donor_labels): raise ValueError('training plan would omit donor groups')
        classes = {label: sorted(d for d, value in donor_labels.items() if value == label) for label in range(num_classes)}
        if any(len(ds) < donors_per_class for ds in classes.values()): raise ValueError('each class needs distinct donors')
        rng = np.random.default_rng(seed); queues = {label: deque() for label in classes}
        rows, keys = [], []
        for _ in range(updates):
            selected = []
            for label in range(num_classes):
                chosen = []
                while len(chosen) < donors_per_class:
                    if not queues[label]: queues[label].extend(rng.permutation(classes[label]).tolist())
                    donor = queues[label].popleft()
                    if donor not in chosen: chosen.append(donor)
                selected.extend(chosen)
            batch_keys = [donor_groups[d][int(rng.integers(len(donor_groups[d])))] for d in selected]
            batch_rows = np.full((num_classes * donors_per_class, cells_per_bag), -1, dtype=np.int64)
            for index, key in enumerate(batch_keys):
                source = groups[key]
                sampled = rng.choice(source, size=min(len(source), cells_per_bag), replace=False)
                batch_rows[index, :len(sampled)] = sampled
            rows.append(batch_rows); keys.append(batch_keys)
        self.rows = np.stack(rows)
        self.keys = keys
        self.labels = np.repeat(np.arange(num_classes, dtype=np.int64), donors_per_class)
        self.identity = {'seed': seed, 'updates': updates, 'rows_sha256': array_sha(self.rows),
            'labels_sha256': array_sha(self.labels), 'keys_sha256': hashlib.sha256(json.dumps(keys).encode()).hexdigest()}
        self.manifest = {'train_donors': len(donor_labels), 'train_groups': len(groups),
            'num_classes': num_classes, 'donors_per_class': donors_per_class, 'cells_per_bag': cells_per_bag,
            'all_requested_train_donors_represented': True, 'same_exact_rows_across_arms': True,
            'all_contrastive_anchors_are_real_disease_candidates': True, **self.identity}


class PlannedSampler:
    def __init__(self, plan, readouts):
        self.plan, self.readouts, self.cursor = plan, readouts, 0
        self.manifest = plan.manifest

    def classification_batch(self):
        import numpy as np
        import torch
        rows = self.plan.rows[self.cursor]; keys = self.plan.keys[self.cursor]; self.cursor += 1
        mask = rows >= 0
        values = np.zeros((*rows.shape, self.readouts.shape[1]), dtype=np.float32)
        values[mask] = self.readouts[rows[mask]]
        return {'readouts': torch.from_numpy(values), 'cell_mask': torch.from_numpy(mask),
            'labels': torch.from_numpy(self.plan.labels.copy()), 'donor_ids': [key[0] for key in keys],
            'cell_types': [key[1] for key in keys], 'contexts': [key[2] for key in keys],
            'sampled_master_rows_sha256': array_sha(rows)}

    def state_dict(self):
        return {'cursor': self.cursor, 'plan_identity': self.plan.identity}

    def load_state_dict(self, value):
        if value['plan_identity'] != self.plan.identity or not 0 <= value['cursor'] <= len(self.plan.rows):
            raise ValueError('resume sampling schedule changed')
        self.cursor = value['cursor']


class CachedRows:
    def __init__(self, source, rows, values):
        self.source, self.rows, self.values = source, rows, values
        self.shape, self.dtype, self.ndim = source.shape, source.dtype, source.ndim

    def __len__(self): return self.shape[0]

    def __getitem__(self, indices):
        import numpy as np
        if isinstance(indices, slice): return self.source[indices]
        requested = np.asarray(indices)
        positions = np.searchsorted(self.rows, requested)
        present = positions < len(self.rows)
        if np.all(present) and np.array_equal(self.rows[positions], requested): return self.values[positions]
        return self.source[indices]


def gather_sorted_rows(source, rows, folder, binding, deps, progress):
    """Gather scheduled rows once in ascending disk order, then read into RAM."""
    np, base, stream = deps['np'], deps['base'], deps['stream']
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    identity = {'execution_binding': binding, 'source': base.file_identity(Path(source.filename)),
        'rows_sha256': array_sha(rows), 'shape': [len(rows), source.shape[1]], 'dtype': 'float32'}
    stream.bind(folder / 'identity.json', identity)
    marker, path = folder / 'manifest.json', folder / 'features.npy'
    if marker.exists() and read(marker).get('complete'):
        if read(marker)['identity'] != identity or base.file_identity(path) != read(marker)['file_identity']:
            raise ValueError('scheduled-row cache changed')
    else:
        temporary = path.with_name(path.name + '.partial')
        if temporary.exists(): temporary.unlink()
        values = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32,
            shape=(len(rows), source.shape[1]))
        last = time.monotonic()
        for start in range(0, len(rows), 4096):
            stop = min(len(rows), start + 4096); values[start:stop] = source[rows[start:stop]]
            if time.monotonic() - last > 20 or stop == len(rows):
                progress('gathering_scheduled_rows', processed_rows=stop, total_rows=len(rows), folder=str(folder)); last = time.monotonic()
        values.flush(); del values
        with temporary.open('rb') as handle: os.fsync(handle.fileno())
        temporary.replace(path); stream.atomic_npy(folder / 'master_rows.npy', rows)
        save(marker, {'complete': True, 'identity': identity, 'file_identity': base.file_identity(path)})
    # Free OS cache pages under pressure automatically; the planned values are
    # the only dense all-training arrays loaded into process RAM.
    values = np.load(path, allow_pickle=False)
    for start in range(0, len(values), 16384):
        if not np.isfinite(values[start:start + 16384]).all(): raise ValueError('nonfinite scheduled-row features')
    return values


def validation_panel(metadata, readouts, output, settings, binding, deps, progress):
    np, training = deps['np'], deps['training']
    original = training.evaluation_groups(metadata, 'val')
    rng = np.random.default_rng(settings['validation_panel_seed']); rows, groups = [], []
    offset = 0
    for key, candidates, label in original:
        chosen = rng.choice(candidates, size=min(len(candidates), settings['validation_panel_max_cells_per_group']), replace=False)
        rows.extend(chosen.tolist()); groups.append((key, np.arange(offset, offset + len(chosen)), label)); offset += len(chosen)
    selected = np.asarray(rows, dtype=np.int64)
    # The row cache is physically gathered in sorted source order. Group rows
    # refer to that sorted compact array, never to a guessed donor index.
    order = np.argsort(selected, kind='stable'); sorted_rows = selected[order]
    inverse = np.empty_like(order); inverse[order] = np.arange(len(order))
    groups = [(key, inverse[index], label) for key, index, label in groups]
    values = gather_sorted_rows(readouts, sorted_rows, output / 'validation_panel', binding, deps, progress)
    save(output / 'validation_panel.json', {'complete': True, 'seed': settings['validation_panel_seed'],
        'maximum_cells_per_group': settings['validation_panel_max_cells_per_group'],
        'sampled_rows': len(sorted_rows), 'full_validation_rows': sum(len(r) for _, r, _ in original),
        'selection_uses_diagnosis_labels': False, 'selected_rows_sha256': array_sha(sorted_rows),
        'all_validation_donor_groups_retained': True, 'all_arms_and_seeds_same_panel': True,
        'final_val_test_use_all_eligible_cells': True})
    return values, groups


def disease_update(model, sampler, optimizer, device, settings, deps):
    torch, training = deps['torch'], deps['training']
    model.train(); optimizer.zero_grad(set_to_none=True)
    batch = sampler.classification_batch()
    outputs = model.forward_readout_bags(batch['readouts'].to(device), batch['cell_mask'].to(device))
    labels = batch['labels'].to(device)
    ce = training.objectives.balanced_classification_loss(outputs['logits'], labels)
    nce = deps['nce'](outputs['disease_nce_logits'], labels)
    if nce['valid_anchors'] != len(labels) or nce['disease_candidates'] != model.num_classes:
        raise RuntimeError('every E2 NCE bag must compare against all real disease/Control candidates')
    loss = ce + settings['contrastive_weight'] * nce['loss']
    if not torch.isfinite(loss): raise RuntimeError('nonfinite disease-conditioned Transformer loss')
    loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.)
    optimizer.step()
    return {'loss': float(loss.detach()), 'classification_loss': float(ce.detach()),
        'contrastive_loss': float(nce['loss'].detach()), 'valid_contrastive_anchors': nce['valid_anchors'],
        'disease_candidates': nce['disease_candidates'], 'sampled_master_rows_sha256': batch['sampled_master_rows_sha256']}


def aggregate_probability_table(table, num_classes, deps):
    """The unchanged equal-group probability mean per canonical donor."""
    columns = [f'probability_{index}' for index in range(num_classes)]
    donors = table.groupby('donor_id', observed=True, sort=True)[columns].mean()
    donors['class_index'] = table.groupby('donor_id', observed=True).class_index.first()
    donors['evaluated_groups'] = table.groupby('donor_id', observed=True).size()
    donors['evaluated_cells'] = table.groupby('donor_id', observed=True).cells.sum()
    donors = donors.reset_index()
    return deps['training'].classification_metrics(donors, num_classes), donors


def stream_evaluate_groups(model, readouts, groups, *, device, deps, cell_chunk=1024, progress=None):
    """Full groups in ascending master order, with float64 group sums.

    The cell encoder receives only expression evidence. Labels are attached
    after every cell has been encoded and never select an input disease token.
    Unlike donor-first gathering, this makes one forward disk sweep.
    """
    np, pd, torch = deps['np'], deps['pd'], deps['torch']
    if not groups: raise ValueError('full held-out evaluation needs supported groups')
    indices = np.concatenate([np.asarray(rows, dtype=np.int64) for _, rows, _ in groups])
    group_ids = np.concatenate([np.full(len(rows), index, dtype=np.int32)
                               for index, (_, rows, _) in enumerate(groups)])
    order = np.argsort(indices, kind='stable'); indices, group_ids = indices[order], group_ids[order]
    if len(indices) != len(np.unique(indices)) or indices.min() < 0 or indices.max() >= len(readouts):
        raise ValueError('each held-out cell must belong to exactly one valid group')
    sums = np.zeros((len(groups), model.disease_dim), dtype=np.float64)
    counts = np.zeros(len(groups), dtype=np.int64)
    was_training = model.training; model.eval(); last = time.monotonic()
    try:
        with torch.no_grad():
            for start in range(0, len(indices), cell_chunk):
                stop = min(len(indices), start + cell_chunk)
                batch = torch.from_numpy(np.array(readouts[indices[start:stop]], dtype=np.float32, copy=True)).to(device)
                values = model.forward_readout_cells(batch)['cell_embedding'].cpu().numpy().astype(np.float64)
                np.add.at(sums, group_ids[start:stop], values)
                counts += np.bincount(group_ids[start:stop], minlength=len(groups))
                if progress and (time.monotonic() - last > 20 or stop == len(indices)):
                    progress(processed_cells=stop, total_cells=len(indices)); last = time.monotonic()
            expected = np.asarray([len(rows) for _, rows, _ in groups], dtype=np.int64)
            if not np.array_equal(counts, expected): raise ValueError('full held-out group accounting mismatch')
            means = (sums / counts[:, None]).astype(np.float32)
            probabilities = []
            for start in range(0, len(groups), 1024):
                logits = model.diagnosis_decoder(torch.from_numpy(means[start:start + 1024]).to(device))
                probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
            probabilities = np.concatenate(probabilities)
    finally:
        model.train(was_training)
    records = []
    for index, (key, _, label) in enumerate(groups):
        records.append({'donor_id': key[0], 'broad_cell_type': key[1], 'coarse_region': key[2],
            'class_index': label, 'cells': int(counts[index]),
            **{f'probability_{c}': float(probabilities[index, c]) for c in range(model.num_classes)}})
    table = pd.DataFrame(records)
    metrics, donors = aggregate_probability_table(table, model.num_classes, deps)
    return metrics, donors, table


def optimize(model, readouts, view, panel_readouts, panel_groups, sampler, folder,
             *, settings, binding, seed, variant, device, progress, deps):
    torch, np, pd = deps['torch'], deps['np'], deps['pd']
    training, stream = deps['training'], deps['stream']
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=settings['disease_learning_rate'], weight_decay=.01)
    if any(p.requires_grad for p in model.prior.parameters()): raise RuntimeError('E1 prior must remain frozen')
    frozen_gene, frozen_disease = model.prior.gene_embeddings.clone(), model.prior.disease_embeddings.clone()
    last, best_path = folder / 'last_state.pt', folder / 'best_model.pt'
    history, validations, best, best_update, start = [], [], float('inf'), 0, 1
    if last.exists():
        checkpoint = torch.load(last, map_location=device, weights_only=False)
        if checkpoint['execution_binding'] != binding or checkpoint['seed'] != seed or checkpoint['variant'] != variant:
            raise ValueError('E2 resume binding/seed/variant changed')
        model.load_state_dict(checkpoint['state_dict']); optimizer.load_state_dict(checkpoint['optimizer'])
        sampler.load_state_dict(checkpoint['sampler']); torch.set_rng_state(checkpoint['torch_rng'].cpu())
        if torch.device(device).type == 'cuda': torch.cuda.set_rng_state_all([v.cpu() for v in checkpoint['cuda_rng']])
        history, validations = checkpoint['history'], checkpoint['validations']
        best, best_update, start = checkpoint['best_validation_ce'], checkpoint['best_update'], checkpoint['update'] + 1
        if sampler.cursor != start - 1: raise ValueError('optimizer and schedule resume cursors disagree')
    started = time.monotonic()
    for update in range(start, settings['disease_encoder_updates'] + 1):
        history.append({'update': update, **disease_update(model, sampler, optimizer, device, settings, deps)})
        if update % settings['validation_every'] == 0 or update == settings['disease_encoder_updates']:
            metric, donors, groups = training.evaluate_groups(model, panel_readouts, panel_groups,
                device=device, cell_chunk=settings['evaluation_cell_chunk'])
            selected = metric['macro_donor_class_ce']; improved = selected < best - 1e-8
            validations.append({'update': update, 'selected': improved, **metric})
            if improved:
                best, best_update = selected, update
                stream.durable_torch(best_path, {'model_name': 'v2_disease_transformer',
                    'model_class': 'disease_transformer.model.DiseaseTransformerClassifier',
                    'execution_binding': binding, 'seed': seed, 'variant': variant, 'update': update,
                    'state_dict': model.state_dict(), 'architecture': model.architecture,
                    'gene_ids': getattr(model, 'gene_ids', None), 'validation': metric,
                    'checkpoint_validation_uses_fixed_panel': True, 'test_used_for_selection': False})
                donors.to_csv(folder / 'best_validation_donor_predictions.tsv', sep='\t', index=False)
                groups.to_csv(folder / 'best_validation_group_predictions.tsv', sep='\t', index=False)
            stream.durable_torch(last, {'model_name': 'v2_disease_transformer', 'execution_binding': binding,
                'seed': seed, 'variant': variant, 'update': update, 'state_dict': model.state_dict(),
                'architecture': model.architecture, 'optimizer': optimizer.state_dict(), 'sampler': sampler.state_dict(),
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()
                if torch.device(device).type == 'cuda' else [], 'history': history, 'validations': validations,
                'best_validation_ce': best, 'best_update': best_update})
            pd.DataFrame(history).to_csv(folder / 'training.tsv', sep='\t', index=False)
            save(folder / 'validation_history.json', validations)
            status = {'stage': 'disease_training', 'seed': seed, 'variant': variant, 'update': update,
                'target_updates': settings['disease_encoder_updates'], 'best_update': best_update,
                'best_validation_ce': best, 'elapsed_seconds': time.monotonic() - started}
            save(folder / 'status.json', status); progress('E2_training', **{k: v for k, v in status.items() if k != 'stage'})
        elif update % 25 == 0: progress('E2_training', variant=variant, seed=seed, **history[-1])
    if not best_path.exists() or not history: raise RuntimeError('E2 did not produce a selected checkpoint')
    if not torch.equal(frozen_gene, model.prior.gene_embeddings) or not torch.equal(frozen_disease, model.prior.disease_embeddings):
        raise RuntimeError('a frozen E1 prior changed during supervised training')
    selected = torch.load(best_path, map_location=device, weights_only=False); model.load_state_dict(selected['state_dict'])
    result = {'complete': True, 'model_name': 'v2_disease_transformer', 'variant': variant, 'seed': seed,
        'updates_completed': history[-1]['update'], 'best_update': best_update, 'execution_binding': binding,
        'all_new_contrastive_objectives_use_disease': True,
        'disease_prototypes_used_in_every_E2_update': True,
        'updates_with_valid_contrastive_anchors': sum(row['valid_contrastive_anchors'] > 0 for row in history),
        'E2_allupdates_disease_NCE_valid': all(row['valid_contrastive_anchors'] > 0
            and row['disease_candidates'] == model.num_classes for row in history),
        'everycontrastive_includes_disease': True, 'disease_candidates': model.num_classes,
        'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'fusion_parameters': sum(p.numel() for p in model.fusion.parameters() if p.requires_grad),
        'prior_gene_vectors_unchanged': True, 'prior_disease_vectors_unchanged': True,
        'test_used_for_selection': False, 'checkpoint_validation_fixed_panel': True,
        'final_evaluation_all_eligible_heldout_cells': True, 'settings': settings,
        'sampling': sampler.manifest, 'splits': {}}
    all_groups, spans = [], {}
    for split in ('val', 'test'):
        selected_groups = training.evaluation_groups(view, split)
        spans[split] = (len(all_groups), len(all_groups) + len(selected_groups)); all_groups.extend(selected_groups)
    _, _, combined = stream_evaluate_groups(model, readouts, all_groups, device=device, deps=deps,
        cell_chunk=settings['evaluation_cell_chunk'], progress=lambda **facts:
        progress('E2_full_heldout_inference', variant=variant, seed=seed, **facts))
    for split in ('val', 'test'):
        left, right = spans[split]; table = combined.iloc[left:right].copy()
        metric, donors = aggregate_probability_table(table, model.num_classes, deps)
        donors.to_csv(folder / f'{split}_donor_predictions.tsv', sep='\t', index=False)
        table.to_csv(folder / f'{split}_group_predictions.tsv', sep='\t', index=False)
        result['splits'][split] = metric
    return result


def train_all(root, settings, identity, binding, genes, gene_vectors, disease_vectors, view, device, progress, deps):
    np, torch, base, training, Classifier = (deps[k] for k in ('np', 'torch', 'base', 'training', 'Classifier'))
    output = resolve(root, settings['output'])
    readouts = np.load(output / 'evidence/readouts.npy', mmap_mode='r', allow_pickle=False)
    if readouts.shape != (settings['same_all_master_cells'], settings['evidence_readout_dim']):
        raise ValueError('all canonical cells and evidence features must be retained')
    panel_values, panel_groups = validation_panel(view, readouts, output, settings, binding, deps, progress)
    mean, std = (np.load(output / f'evidence/train_{name}.npy') for name in ('mean', 'std'))
    completed = []
    # Seed-outer ordering reuses one RAM row union for all matched architectures.
    for seed in settings['seeds']:
        previous_seed = []
        for variant in ARMS:
            folder = output / variant / f'seed_{seed}'; marker = folder / 'run_manifest.json'
            if not marker.exists() or not read(marker).get('complete'): break
            previous = read(marker)
            if (previous.get('execution_binding') != binding or previous.get('updates_completed') != settings['disease_encoder_updates']
                    or previous.get('run_identity_sha256') != base.digest_json(read(folder / 'run_identity.json'))):
                raise ValueError('completed seed has a changed input or learning budget')
            for name, info in previous['output_files'].items():
                if base.file_identity(folder / name, hash_contents='sha256' in info) != info:
                    raise ValueError('completed seed artifact changed')
            previous_seed.append(previous)
        if len(previous_seed) == len(ARMS):
            completed.extend(previous_seed); progress('reused_completed_seed', seed=seed, fits=len(previous_seed)); continue
        plan = DiseaseBagPlan(view, num_classes=14, seed=seed, updates=settings['disease_encoder_updates'],
            cells_per_bag=settings['cells_per_bag'], classification_min_cells=settings['classification_min_cells'],
            donors_per_class=settings['donors_per_class'])
        selected = np.unique(plan.rows[plan.rows >= 0])
        values = gather_sorted_rows(readouts, selected, output / f'train_cache/seed_{seed}', binding, deps, progress)
        proxy = CachedRows(readouts, selected, values)
        save(output / f'train_cache/seed_{seed}/schedule.json', plan.manifest)
        deps['stream'].atomic_npy(output / f'train_cache/seed_{seed}/batch_master_rows.npy', plan.rows)
        for variant in ARMS:
            folder = output / variant / f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
            run_identity = {'execution_binding': binding, 'variant': variant, 'seed': seed,
                'sampling_schedule': plan.identity, 'evidence_cache': base.file_identity(output / 'evidence/readouts.npy'),
                'scaler_sha256': {name: sha(output / f'evidence/train_{name}.npy') for name in ('mean', 'std')}}
            deps['stream'].bind(folder / 'run_identity.json', run_identity)
            marker = folder / 'run_manifest.json'
            if marker.exists() and read(marker).get('complete'):
                previous = read(marker)
                if previous.get('execution_binding') != binding or previous.get('run_identity_sha256') != base.digest_json(run_identity):
                    raise ValueError('completed E2 run identity changed')
                for name, info in previous['output_files'].items():
                    if base.file_identity(folder / name, hash_contents='sha256' in info) != info:
                        raise ValueError('completed E2 artifact changed')
                completed.append(previous); continue
            training.set_seed(seed); torch.set_num_threads(settings['torch_threads'])
            model = Classifier(gene_vectors, disease_vectors, mean, std, variant=variant,
                num_classes=14, disease_dim=128, projection_dim=128,
                dropout=settings['transformer_dropout'], transformer_layers=settings['transformer_layers'],
                transformer_heads=settings['transformer_heads'], initial_temperature=settings['temperature'],
                random_memory_seed=settings['random_memory_seed']).to(device)
            base.assign_gene_ids(model, genes)
            sampler = PlannedSampler(plan, proxy)
            result = optimize(model, readouts, view, panel_values, panel_groups, sampler, folder,
                settings=settings, binding=binding, seed=seed, variant=variant, device=device, progress=progress, deps=deps)
            if result['updates_completed'] != settings['disease_encoder_updates']:
                raise ValueError('each arm/seed must finish the fixed update budget')
            checkpoint = torch.load(folder / 'best_model.pt', map_location='cpu', weights_only=False)
            restored = Classifier.from_checkpoint(checkpoint).to(device).eval(); model.eval()
            with torch.no_grad():
                probe = torch.from_numpy(np.array(values[:4], copy=True)).to(device)
                left = model.forward_readout_cells(probe)['cell_embedding']; right = restored.forward_readout_cells(probe)['cell_embedding']
                if not torch.equal(left, right) or not torch.equal(model.diagnosis_decoder(left), restored.diagnosis_decoder(right)):
                    raise ValueError('selected Transformer checkpoint failed exact prediction roundtrip')
            del restored, checkpoint
            if seed == settings['primary_seed']:
                path = folder / 'cell_embeddings.npy'
                if path.exists(): base.check_npy(path, (len(readouts), 128))
                else: training.export_cell_embeddings(model, readouts, path, device=device,
                    chunk_rows=settings['export_cell_chunk'], progress=lambda item: progress('primary_embedding_export',
                        variant=variant, seed=seed, **{k: v for k, v in item.items() if k != 'stage'}))
                result['all_cell_embeddings'] = str(path)
            result.update(all_master_cells_in_readout=len(readouts), canonical_gene_count=len(genes),
                run_identity_sha256=base.digest_json(run_identity), same_original_donor_split=True,
                new_confirmatory_test_cohort=False, source_data_modified=False,
                validation_panel_sha256=sha(output / 'validation_panel.json'),
                training_schedule_sha256=base.digest_json(plan.identity))
            tracked = ['best_model.pt', 'last_state.pt', 'training.tsv', 'validation_history.json',
                'test_donor_predictions.tsv', 'test_group_predictions.tsv', 'val_donor_predictions.tsv', 'val_group_predictions.tsv']
            if seed == settings['primary_seed']: tracked.append('cell_embeddings.npy')
            result['output_files'] = {name: base.file_identity(folder / name, hash_contents=name != 'cell_embeddings.npy') for name in tracked}
            save(folder / 'evaluation.json', result); save(marker, result); completed.append(result)
            del model, sampler; torch.cuda.empty_cache()
        del proxy, values, plan
    if len(completed) != len(ARMS) * len(settings['seeds']): raise RuntimeError('incomplete E2 grid')
    # Actual sampled cell rows must match across models, not merely seed names.
    for seed in settings['seeds']:
        signatures = [deps['pd'].read_csv(output / variant / f'seed_{seed}/training.tsv', sep='\t').sampled_master_rows_sha256.tolist() for variant in ARMS]
        if any(signature != signatures[0] for signature in signatures[1:]): raise ValueError('arm-specific cell exposure drift')
    save(output / 'training_manifest.json', {'complete': True, 'arms': list(ARMS), 'seeds': settings['seeds'],
        'runs_completed': len(completed), 'execution_binding': binding, 'all_master_cells': len(readouts),
        'all_master_genes': len(genes), 'exact_training_cell_schedules_matched': True, 'completed_KST': now()})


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
        deps = dependencies(settings, root); base, stream = deps['base'], deps['stream']
        progress('validating_protocol'); identity, genes = build_identity(root, settings, config_path, deps)
        binding = stream.bind(output / 'protocol_identity.json', identity); save(reports / 'design.json', settings)
        v0 = Path(settings['v0_root']); original = read(v0 / 'configs/run_20261126.json')
        from data_preparation import require_final_master
        _, merge = require_final_master(original['master_h5ad'], original['master_manifest'])
        if list(merge['shape']) != [20610023, 78414]: raise ValueError('canonical full master shape changed')
        load_settings = {**settings, 'assets': settings['external_assets']}
        inputs = deps['external_loader'].load_assets(root, load_settings, genes, deps['np'], deps['pd'], deps['torch'])
        reference = Path(settings['legacy_reference']); alias = output / 'v1_reference'
        if alias.is_symlink():
            if alias.resolve() != reference.resolve(): raise ValueError('reference symlink changed')
        elif alias.exists(): raise ValueError('reference output must be a read-only symlink')
        else: alias.symlink_to(reference, target_is_directory=True)
        save(output / 'legacy_reference.json', {'path': str(reference), 'role': 'v1 architecture/objective reference only',
            'same_E1_or_selection_policy': False, 'original_outputs_modified': False})
        with stream.physical_gpu0(progress) as device:
            gene_vectors, disease_vectors = pretrain_prior(output / 'prior', inputs, settings, binding, device, progress, deps)
            del inputs
            view = base.read_metadata(v0 / 'results/prepared_20261126/metadata.tsv.gz', 20610023, progress)
            weights = base.train_weights(view, 20610023)
            deps['prepare_cache'](original['master_h5ad'], gene_vectors, disease_vectors, output / 'evidence',
                weights, merge, device, progress, execution_binding=binding, canonical_genes=genes,
                temperature=settings['pooling_temperature'], max_rows=settings['readout_max_rows'],
                max_nnz=settings['readout_max_nnz'], checkpoint_seconds=settings['readout_checkpoint_seconds'],
                metadata_identity=identity['prepared_assets']['metadata.tsv.gz'])
            del weights
            save(output / 'preparation_manifest.json', {'complete': True, 'cells': 20610023, 'genes': 78414,
                'evidence_dim': 1792, 'execution_binding': binding, 'same_original_donor_split': True})
            train_all(root, settings, identity, binding, genes, gene_vectors, disease_vectors, view, device, progress, deps)
        progress('reporting')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', **{key: '2' for key in
            ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS']}}
        subprocess.run([sys.executable, '-u', str(root / settings['report_script']), '--root', str(root)], cwd=root, env=env, check=True)
        current = base.file_identity(original['master_h5ad'])
        if {k: current[k] for k in ('bytes', 'mtime_ns', 'inode')} != identity['original_master_identity']:
            raise ValueError('canonical master changed during execution')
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
        while not ready.exists() or not read(ready).get('complete'):
            emit('waiting_for_tested_code_and_inputs', readiness_marker=str(ready)); time.sleep(30)
        marker = read(ready)
        if marker.get('tests_passed') is not True or marker.get('config_sha256') not in (None, sha(config_path)):
            raise ValueError('tested readiness marker/config binding is invalid')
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
        command = [sys.executable, '-u', str(Path(__file__).resolve()), '--root', str(args.root.resolve()), '--config', str(args.config.resolve())]
        with log.open('ab', buffering=0) as handle:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                cwd=args.root, start_new_session=True, close_fds=True, env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        value = {'pid': child.pid, 'session_detached': True, 'log': str(log), 'launched_KST': now(), 'command': command}
        save(logs / 'launch.json', value); print(json.dumps(value), flush=True)
    elif args.worker: worker(args.root, args.config)
    else: supervise(args.root, args.config)


if __name__ == '__main__': main()
