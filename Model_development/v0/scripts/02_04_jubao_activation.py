"""Use the unchanged v0 model for donor/pool-paired KCl activation learning.

The target is measured stimulation (0h versus 6h), not a clinical diagnosis.
Biological units keep one split across all conditions. A culture pool is never
reported as an individual donor. Only the input/task adapter differs from the
existing clinical runner; BioBERT/GNN/E2/projection/classifier modules do not.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src'))
from all_brain_model import AllBrainDiseaseModel, load_core
from data_preparation import load_gene_prior
from train_model import (export_cell_embeddings, file_sha, require_gpu0,
    set_seed, validate_readouts_once, write_json, _save_checkpoint)

objectives = load_core('objectives')
CONDITIONS = {'0h': 0, '6h': 1}
UNKNOWN_TYPES = {'', 'unknown', 'unidentified', 'unassigned', 'na', 'nan', 'none'}


def _unknown(value):
    return str(value).strip().casefold() in UNKNOWN_TYPES


def validate_metadata(metadata, *, unit_type, minimum_cells=3, minimum_split_groups=(3, 1, 1)):
    """Preserve source fields and identify paired unit/type groups for learning."""
    required = {'master_row', 'cell_id', 'unit_id', 'pool_id', 'split_group_id',
        'condition', 'cell_type', 'model_split', 'sample_id'}
    if not required <= set(metadata):
        raise ValueError(f'activation metadata lacks {sorted(required - set(metadata))}')
    if unit_type not in {'donor', 'co_culture_pool'}:
        raise ValueError('unit_type must explicitly be donor or co_culture_pool')
    if minimum_cells < 1:
        raise ValueError('minimum_cells must be positive')
    frame = metadata.copy()
    if not np.array_equal(frame.master_row.to_numpy(), np.arange(len(frame))):
        raise ValueError('metadata must retain exact contiguous readout row order')
    for column in required - {'master_row'}:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq('').any():
            raise ValueError(f'{column} must contain nonempty explicit values')
    if not frame.cell_id.is_unique:
        raise ValueError('cell IDs must be unique')
    if not frame.condition.isin(['0h', '1h', '6h']).all():
        raise ValueError('condition must be 0h, 1h or 6h; labels are not diagnoses')
    if not frame.model_split.isin(['train', 'val', 'test', 'readout_only']).all():
        raise ValueError('unknown model split')
    if frame.loc[frame.condition.eq('1h'), 'model_split'].ne('readout_only').any():
        raise ValueError('1h cells are readout-only in this prespecified experiment')
    if unit_type == 'donor':
        if 'donor_id' not in frame or not frame.unit_id.astype(str).eq(frame.donor_id.astype(str)).all():
            raise ValueError('donor units require verified original donor_id == unit_id')
    elif not frame.unit_id.astype(str).eq(frame.pool_id.astype(str)).all():
        raise ValueError('pool units must preserve the original pool ID, not condition-specific pseudo-donors')
    if frame.groupby('unit_id', observed=True).split_group_id.nunique().gt(1).any():
        raise ValueError('one biological unit has multiple independence components')
    if frame.groupby('pool_id', observed=True).split_group_id.nunique().gt(1).any():
        raise ValueError('one culture pool has multiple independence components')
    if frame.groupby('sample_id', observed=True).condition.nunique().gt(1).any():
        raise ValueError('one physical sample has conflicting stimulation labels')
    selected = frame.condition.isin(CONDITIONS) & frame.model_split.ne('readout_only')
    candidates = frame.loc[selected]
    for key in ['unit_id', 'pool_id', 'split_group_id']:
        if candidates.groupby(key, observed=True).model_split.nunique().gt(1).any():
            raise ValueError(f'{key} leakage between train/validation/test splits')
    counts = candidates.groupby(['unit_id', 'cell_type', 'condition'], observed=True).size()
    complete = counts.unstack('condition', fill_value=0).reindex(columns=['0h', '6h'], fill_value=0)
    paired = complete.loc[complete.min(axis=1) >= minimum_cells]
    pair_keys = set(paired.index)
    frame['activation_eligible'] = selected & pd.Series(
        [(u, t) in pair_keys for u, t in zip(frame.unit_id, frame.cell_type)], index=frame.index)
    frame['activation_label'] = frame.condition.map(CONDITIONS).fillna(-1).astype(np.int64)
    view = frame.loc[frame.activation_eligible]
    paired_units = set(view.unit_id)
    unpaired_units = sorted(set(candidates.unit_id) - paired_units)
    split_counts = {role: int(view.loc[view.model_split.eq(role), 'split_group_id'].nunique())
        for role in ['train', 'val', 'test']}
    minima = dict(zip(['train', 'val', 'test'], minimum_split_groups))
    if any(split_counts[role] < minima[role] for role in minima):
        raise ValueError(f'insufficient independent paired groups: {split_counts}; required {minima}')
    for role in minima:
        if set(view.loc[view.model_split.eq(role), 'activation_label']) != {0, 1}:
            raise ValueError(f'{role} lacks both stimulation conditions')
    report = {'unit_type': unit_type, 'target': 'measured KCl stimulation 0h versus 6h',
        'clinical_diagnosis_target': False, 'cells': len(frame), 'supervised_cells': len(view),
        'paired_units': len(paired_units), 'paired_unit_type_groups': len(pair_keys),
        'independent_split_groups': split_counts, 'unpaired_units_excluded_from_supervision': unpaired_units,
        'all_input_cells_retained_for_embedding': True, 'same_unit_across_conditions_allowed': True,
        'unit_and_pool_split_leakage': False,
        'small_sample_interpretation': 'Exploratory when validation/test contain fewer than five independent groups.'}
    return frame, report


def fit_standardizer(readouts, metadata, *, floor=1e-3, chunk_rows=8192):
    """Equal unit -> equal condition -> equal type -> equal cells; train only."""
    selected = metadata.activation_eligible & metadata.model_split.eq('train')
    part = metadata.loc[selected, ['unit_id', 'condition', 'cell_type']]
    if part.empty:
        raise ValueError('no eligible training cells for standardization')
    group_size = part.groupby(['unit_id', 'condition', 'cell_type'], observed=True).unit_id.transform('size')
    type_count = part.drop_duplicates().groupby(['unit_id', 'condition'], observed=True).size()
    condition_count = part[['unit_id', 'condition']].drop_duplicates().groupby('unit_id', observed=True).size()
    units = part.unit_id.nunique()
    type_weights = np.array([type_count.loc[(u, c)] for u, c in zip(part.unit_id, part.condition)], dtype=float)
    weights = np.zeros(len(metadata), dtype=np.float64)
    weights[np.flatnonzero(selected.to_numpy())] = 1. / (
        units * part.unit_id.map(condition_count).to_numpy(dtype=float) * type_weights * group_size.to_numpy(dtype=float))
    mean = np.zeros(readouts.shape[1], dtype=np.float64); mass = 0.
    for start in range(0, len(metadata), chunk_rows):
        stop = min(len(metadata), start + chunk_rows); w = weights[start:stop]; keep = w > 0
        if keep.any():
            values = np.asarray(readouts[start:stop][keep], dtype=np.float64)
            if not np.isfinite(values).all(): raise ValueError('nonfinite training readouts')
            mean += (values * w[keep, None]).sum(0); mass += w.sum()
    mean /= mass
    variance = np.zeros_like(mean)
    for start in range(0, len(metadata), chunk_rows):
        stop = min(len(metadata), start + chunk_rows); w = weights[start:stop]; keep = w > 0
        if keep.any():
            delta = np.asarray(readouts[start:stop][keep], dtype=np.float64) - mean
            variance += (delta * delta * w[keep, None]).sum(0)
    std = np.maximum(np.sqrt(variance / mass), floor)
    return mean.astype(np.float32), std.astype(np.float32), {
        'fit_split': 'train', 'fitted_cells': int(selected.sum()), 'fitted_units': int(units),
        'weighting': 'equal unit / condition / eligible cell type / cell', 'weight_sum': float(mass),
        'std_floor': floor, 'validation_or_test_used': False}


def activation_contrastive_masks(labels, unit_ids, cell_types, split_group_ids=None):
    """Condition labels may vary within a unit; all same-unit/component pairs are excluded."""
    labels = torch.as_tensor(labels)
    if labels.ndim != 1 or not torch.isfinite(labels).all() or not ((labels == 0) | (labels == 1)).all():
        raise ValueError('activation labels must be binary class indices')
    size = len(labels)
    def codes(values):
        values = list(values)
        if len(values) != size or any(v is None or not str(v).strip() for v in values):
            raise ValueError('one nonempty unit/type/component is required per bag')
        lookup = {value: i for i, value in enumerate(dict.fromkeys(values))}
        return torch.tensor([lookup[value] for value in values], device=labels.device)
    units = codes(unit_ids); types = codes(cell_types)
    components = codes(unit_ids if split_group_ids is None else split_group_ids)
    candidates = ((units[:, None] != units[None, :]) & (components[:, None] != components[None, :])
        & (types[:, None] == types[None, :]))
    positives = candidates & (labels[:, None] == labels[None, :])
    negatives = candidates & (labels[:, None] != labels[None, :])
    return {'candidates': candidates, 'positives': positives, 'negatives': negatives,
        'valid_anchors': positives.any(1) & negatives.any(1)}


def activation_supcon_loss(embeddings, labels, unit_ids, cell_types, *, split_group_ids=None, temperature=.1):
    if temperature <= 0 or not math.isfinite(temperature): raise ValueError('positive temperature required')
    if embeddings.ndim != 2 or not torch.isfinite(embeddings).all() or embeddings.norm(dim=1).eq(0).any():
        raise ValueError('contrastive embeddings must be finite and nonzero')
    labels = torch.as_tensor(labels, device=embeddings.device)
    if len(labels) != len(embeddings): raise ValueError('one label per embedding is required')
    masks = activation_contrastive_masks(labels, unit_ids, cell_types, split_group_ids)
    valid = masks['valid_anchors']
    if not valid.any(): raise ValueError('no independent positive/negative stimulation contrastive anchors')
    vectors = F.normalize(embeddings, dim=1)
    logits = vectors[valid] @ vectors.T / temperature
    denominator = torch.logsumexp(logits.masked_fill(~masks['candidates'][valid], -torch.inf), dim=1, keepdim=True)
    positive = masks['positives'][valid]
    losses = -(logits - denominator).masked_fill(~positive, 0.).sum(1) / positive.sum(1)
    return {'loss': losses.mean(), 'valid_anchors': int(valid.sum()), 'excluded_anchors': int((~valid).sum())}


class ActivationBagSampler:
    def __init__(self, readouts, metadata, *, seed, cells_per_bag=32,
                 minimum_cells=3, contrastive_min_cells=20, units_per_class=2):
        self.readouts = readouts; self.rng = np.random.default_rng(seed)
        self.cells_per_bag = cells_per_bag; self.units_per_class = units_per_class
        train = metadata.loc[metadata.activation_eligible & metadata.model_split.eq('train')]
        self.groups = {}; self.unit_types = {}; self.components = train.groupby('unit_id', observed=True).split_group_id.first().to_dict()
        for (unit, label, kind), frame in train.groupby(['unit_id', 'activation_label', 'cell_type'], observed=True, sort=True):
            if len(frame) >= minimum_cells:
                key = (str(unit), int(label), str(kind)); self.groups[key] = frame.master_row.to_numpy(dtype=np.int64)
                self.unit_types.setdefault((str(unit), int(label)), []).append(str(kind))
        self.units = sorted(str(value) for value in train.unit_id.unique())
        if len(self.units) < units_per_class:
            raise ValueError('not enough distinct training units')
        if any((unit, label) not in self.unit_types for unit in self.units for label in [0, 1]):
            raise ValueError('every training unit must support both 0h and 6h')
        self.queues = {0: deque(), 1: deque()}
        kinds = sorted({key[2] for key in self.groups if not _unknown(key[2])})
        self.contrastive = {}
        for kind in kinds:
            eligible = [unit for unit in self.units if all(
                len(self.groups.get((unit, label, kind), [])) >= contrastive_min_cells for label in [0, 1])]
            components = {}
            for unit in eligible: components.setdefault(str(self.components[unit]), []).append(unit)
            if len(components) >= units_per_class: self.contrastive[kind] = components
        self.strata = sorted(self.contrastive)
        self.cycle_updates = math.ceil(len(self.units) / units_per_class)
        self.manifest = {'classification_train_units': len(self.units),
            'classification_train_independent_components': len(set(self.components.values())),
            'unit_has_both_conditions': True, 'supported_contrastive_strata': len(self.strata),
            'contrastive_independence': 'all same unit or shared-participant/pool component pairs excluded',
            'contrastive_strata': {kind: {'components': len(self.contrastive[kind]),
                'units': sum(map(len, self.contrastive[kind].values()))} for kind in self.strata}}

    def _draw_units(self, label):
        chosen = []
        while len(chosen) < self.units_per_class:
            if not self.queues[label]:
                units = self.rng.permutation(self.units).tolist()
                self.queues[label].extend([v for v in units if v not in chosen] + [v for v in units if v in chosen])
            value = self.queues[label].popleft()
            if value in chosen: raise RuntimeError('repeated unit inside one classification class batch')
            chosen.append(value)
        return chosen

    def _pack(self, keys):
        bags = np.zeros((len(keys), self.cells_per_bag, self.readouts.shape[1]), dtype=np.float32)
        mask = np.zeros(bags.shape[:2], dtype=bool)
        for i, key in enumerate(keys):
            rows = self.groups[key]
            selected = self.rng.choice(rows, size=min(len(rows), self.cells_per_bag), replace=False)
            bags[i, :len(selected)] = self.readouts[selected]; mask[i, :len(selected)] = True
        return {'readouts': torch.from_numpy(bags), 'cell_mask': torch.from_numpy(mask),
            'labels': torch.tensor([key[1] for key in keys], dtype=torch.long),
            'unit_ids': [key[0] for key in keys], 'cell_types': [key[2] for key in keys],
            'split_group_ids': [str(self.components[key[0]]) for key in keys]}

    def classification_batch(self):
        keys = []
        for label in [0, 1]:
            for unit in self._draw_units(label):
                kinds = self.unit_types[(unit, label)]
                keys.append((unit, label, kinds[int(self.rng.integers(len(kinds)))]))
        return self._pack(keys)

    def contrastive_batch(self):
        if not self.strata: raise ValueError('no supported independent contrastive cell-type strata')
        kind = self.strata[int(self.rng.integers(len(self.strata)))]; groups = self.contrastive[kind]
        keys = []
        for label in [0, 1]:
            for group in self.rng.choice(sorted(groups), size=self.units_per_class, replace=False):
                unit = str(self.rng.choice(groups[group])); keys.append((unit, label, kind))
        return self._pack(keys)

    def state_dict(self):
        return {'rng': self.rng.bit_generator.state, 'queues': {str(k): list(v) for k, v in self.queues.items()}}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state['rng']; self.queues = {int(k): deque(v) for k, v in state['queues'].items()}


@dataclass
class ActivationSettings:
    max_updates: int = 2000
    validation_every: int = 100
    patience: int = 5
    learning_rate: float = 1e-4
    contrastive_weight: float = .1
    temperature: float = .1
    require_valid_contrastive_learning: bool = True


def activation_metrics(samples):
    truth = samples.activation_label.to_numpy(dtype=int)
    probability = samples.probability_1.to_numpy(dtype=float)
    probabilities = samples[['probability_0', 'probability_1']].to_numpy(dtype=float)
    if set(truth) != {0, 1} or not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-5):
        raise ValueError('both stimulation conditions and normalized finite probabilities required')
    predicted = probabilities.argmax(1)
    nll = -np.log(np.clip(probabilities[np.arange(len(truth)), truth], 1e-12, 1))
    paired = samples.pivot(index='unit_id', columns='activation_label', values='probability_1').dropna()
    components = samples.split_group_id.nunique()
    return {'target': '0h versus 6h KCl stimulation', 'clinical_diagnosis_target': False,
        'unit_condition_samples': len(samples), 'biological_units': int(samples.unit_id.nunique()),
        'independent_components': int(components),
        'macro_unit_condition_ce': float(np.mean([nll[truth == label].mean() for label in [0, 1]])),
        'auroc_0h_vs_6h': float(roc_auc_score(truth, probability)),
        'balanced_accuracy': float(balanced_accuracy_score(truth, predicted)),
        'macro_f1': float(f1_score(truth, predicted, average='macro', zero_division=0)),
        'confusion_matrix_0h_6h': confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
        'paired_probability_ranking_accuracy': float((paired[1] > paired[0]).mean()),
        'paired_probability_delta_mean': float((paired[1] - paired[0]).mean()),
        'uncertainty': 'Paired conditions are correlated; sample count is not an independent replicate count.',
        'exploratory_small_group_count': bool(components < 5)}


def evaluate_activation(model, readouts, metadata, split, *, device, cell_chunk=4096):
    frame = metadata.loc[metadata.activation_eligible & metadata.model_split.eq(split)]
    was_training = model.training; model.eval(); records = []; means = {}
    try:
        with torch.no_grad():
            for (unit, label, kind), part in frame.groupby(['unit_id', 'activation_label', 'cell_type'], observed=True, sort=True):
                rows = part.master_row.to_numpy(dtype=np.int64)
                total = torch.zeros(model.disease_dim, device=device)
                for start in range(0, len(rows), cell_chunk):
                    x = torch.from_numpy(np.array(readouts[rows[start:start + cell_chunk]], dtype=np.float32, copy=True)).to(device)
                    total += model.forward_readout_cells(x)['cell_embedding'].sum(0)
                mean = total / len(rows)
                probability = torch.softmax(model.diagnosis_decoder(mean[None]), dim=-1)[0].cpu().numpy()
                key = (str(unit), int(label), str(kind)); means[key] = mean.cpu().numpy()
                records.append({'unit_id': str(unit), 'condition': '0h' if label == 0 else '6h',
                    'activation_label': int(label), 'cell_type': str(kind), 'cells': len(rows),
                    'split_group_id': str(part.split_group_id.iloc[0]),
                    'probability_0': float(probability[0]), 'probability_1': float(probability[1])})
    finally:
        model.train(was_training)
    groups = pd.DataFrame(records)
    if groups.empty: raise ValueError(f'{split} has no paired eligible groups')
    samples = groups.groupby(['unit_id', 'activation_label'], observed=True, sort=True)[['probability_0', 'probability_1']].mean().reset_index()
    identity = groups.groupby('unit_id', observed=True).split_group_id.first()
    samples['split_group_id'] = samples.unit_id.map(identity)
    return activation_metrics(samples), samples, groups, means


def paired_shifts(means, metadata, *, train_axes=None):
    """Train axes are equal component-averaged within-unit activation differences."""
    identity = metadata.groupby('unit_id', observed=True).agg(
        split_group_id=('split_group_id', 'first'), model_split=('model_split', 'first'))
    delta_rows = []
    for unit, label, kind in sorted(means):
        if label != 0 or (unit, 1, kind) not in means: continue
        delta = means[(unit, 1, kind)] - means[(unit, 0, kind)]
        delta_rows.append((unit, kind, str(identity.loc[unit, 'split_group_id']), delta))
    axes = {} if train_axes is None else train_axes
    if train_axes is None:
        for kind in sorted({row[1] for row in delta_rows}):
            components = {}
            for unit, typ, component, delta in delta_rows:
                if typ == kind and identity.loc[unit, 'model_split'] == 'train': components.setdefault(component, []).append(delta)
            if components:
                axis = np.mean([np.mean(values, axis=0) for values in components.values()], axis=0)
                norm = float(np.linalg.norm(axis))
                if norm > 1e-12: axes[kind] = axis / norm
    records = []
    for unit, kind, component, delta in delta_rows:
        axis = axes.get(kind)
        records.append({'unit_id': unit, 'cell_type': kind, 'split_group_id': component,
            'model_split': str(identity.loc[unit, 'model_split']), 'euclidean_shift': float(np.linalg.norm(delta)),
            'signed_projection_delta': None if axis is None else float(np.dot(delta, axis)),
            'axis_fitted_from': 'training paired units only', 'axis_available': axis is not None})
    return pd.DataFrame(records), axes


def optimize_activation(model, readouts, metadata, output_dir, *, seed, device, settings,
                        sampler, progress=None):
    """Lower-level synthetic-testable optimizer; real-data guards are in train_activation."""
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if any(p.requires_grad for p in model.prior.parameters()): raise RuntimeError('first encoder must stay frozen')
    if settings.require_valid_contrastive_learning and not sampler.strata:
        raise ValueError('full v0 run requires valid independent contrastive strata; cannot silently train CE only')
    optimizer = torch.optim.AdamW(parameters, lr=settings.learning_rate, weight_decay=.01)
    prior_snapshot = model.prior.gene_embeddings.detach().clone()
    best_path = output / 'best_model.pt'; last_path = output / 'last_state.pt'
    history = []; validations = []; best = math.inf; best_update = 0; stale = 0; start_update = 1
    if last_path.exists():
        saved = torch.load(last_path, map_location=device)
        if saved['seed'] != seed or saved['settings'] != asdict(settings):
            raise ValueError('resume settings/seed differ from this activation run')
        model.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler']); torch.set_rng_state(saved['torch_rng'].cpu())
        if torch.device(device).type == 'cuda': torch.cuda.set_rng_state_all([s.cpu() for s in saved['cuda_rng']])
        history = saved['history']; validations = saved['validations']; best = saved['best_validation_ce']
        best_update = saved['best_update']; stale = saved['stale_validations']; start_update = saved['update'] + 1
    started = time.monotonic()
    updates = range(start_update, settings.max_updates + 1) if stale < settings.patience else []
    for update in updates:
        model.train(); optimizer.zero_grad(set_to_none=True)
        ce_batch = sampler.classification_batch()
        ce_output = model.forward_readout_bags(ce_batch['readouts'].to(device), ce_batch['cell_mask'].to(device))
        ce = objectives.balanced_classification_loss(ce_output['logits'], ce_batch['labels'].to(device))
        cl = ce * 0.; anchors = 0
        if sampler.strata:
            cl_batch = sampler.contrastive_batch()
            cl_output = model.forward_readout_bags(cl_batch['readouts'].to(device), cl_batch['cell_mask'].to(device))
            result = activation_supcon_loss(cl_output['contrastive_embedding'], cl_batch['labels'].to(device),
                cl_batch['unit_ids'], cl_batch['cell_types'], split_group_ids=cl_batch['split_group_ids'], temperature=settings.temperature)
            cl = result['loss']; anchors = result['valid_anchors']
        loss = ce + settings.contrastive_weight * cl
        if not torch.isfinite(loss): raise RuntimeError('nonfinite activation loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(parameters, 5.); optimizer.step()
        history.append({'update': update, 'loss': float(loss.detach()), 'classification_loss': float(ce.detach()),
            'contrastive_loss': float(cl.detach()), 'valid_contrastive_anchors': anchors})
        if update % settings.validation_every == 0 or update == settings.max_updates:
            metrics, _, _, _ = evaluate_activation(model, readouts, metadata, 'val', device=device)
            score = metrics['macro_unit_condition_ce']; improved = score < best - 1e-8
            validations.append({'update': update, 'selected': improved, **metrics})
            if improved:
                best = score; best_update = update; stale = 0
                _save_checkpoint(best_path, {'schema_version': 1, 'model_name': 'v0', 'task': 'KCl_activation_0h_vs_6h',
                    'seed': seed, 'update': update, 'state_dict': model.state_dict(), 'architecture': model.architecture,
                    'gene_ids': getattr(model, 'gene_ids', None), 'class_to_index': CONDITIONS,
                    'validation': metrics, 'test_used_for_selection': False})
            else:
                stale += 1
            _save_checkpoint(last_path, {'schema_version': 1, 'seed': seed, 'settings': asdict(settings),
                'update': update, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'sampler': sampler.state_dict(), 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.device(device).type == 'cuda' else [],
                'history': history, 'validations': validations, 'best_validation_ce': best,
                'best_update': best_update, 'stale_validations': stale})
            pd.DataFrame(history).to_csv(output / 'training.tsv', sep='\t', index=False)
            write_json(output / 'validation_history.json', validations)
            status = {'model_name': 'v0', 'task': 'KCl_activation_0h_vs_6h', 'stage': 'training',
                'seed': seed, 'update': update, 'max_updates': settings.max_updates,
                'selected_update': best_update, 'best_validation_ce': best,
                'elapsed_seconds': time.monotonic() - started,
                'updated_UTC': datetime.now(timezone.utc).isoformat()}
            write_json(output / 'status.json', status)
            if progress: progress(status)
            if stale >= settings.patience: break
        elif progress and update % 25 == 0:
            progress({'stage': 'training', 'seed': seed, **history[-1]})
    if not best_path.exists(): raise RuntimeError('no validation-selected activation checkpoint')
    if not torch.equal(prior_snapshot, model.prior.gene_embeddings): raise RuntimeError('frozen first encoder changed')
    performed = any(row['valid_contrastive_anchors'] > 0 for row in history)
    if settings.require_valid_contrastive_learning and not performed:
        raise RuntimeError('contrastive learning never occurred; not a completed full v0 model')
    selected = torch.load(best_path, map_location=device); model.load_state_dict(selected['state_dict'])
    report = {'model_name': 'v0', 'task': 'KCl_activation_0h_vs_6h', 'clinical_diagnosis_target': False,
        'seed': seed, 'updates_completed': history[-1]['update'], 'best_update': best_update,
        'selection': 'lowest validation macro unit/condition CE', 'test_used_for_selection': False,
        'settings': asdict(settings), 'sampling': sampler.manifest, 'prior_gene_vectors_unchanged': True,
        'contrastive_learning_performed': performed,
        'updates_with_valid_contrastive_anchors': sum(row['valid_contrastive_anchors'] > 0 for row in history),
        'splits': {}}
    # Test groups are evaluated only after validation selection has finished.
    means = {}
    for split in ['train', 'val', 'test']:
        metrics, samples, groups, group_means = evaluate_activation(model, readouts, metadata, split, device=device)
        samples.to_csv(output / f'{split}_unit_condition_predictions.tsv', sep='\t', index=False)
        groups.to_csv(output / f'{split}_unit_condition_type_predictions.tsv', sep='\t', index=False)
        report['splits'][split] = metrics; means.update(group_means)
    shifts, axes = paired_shifts(means, metadata.loc[metadata.activation_eligible])
    shifts.to_csv(output / 'paired_shift.tsv', sep='\t', index=False)
    np.savez(output / 'train_activation_axes.npz', **axes)
    write_json(output / 'evaluation.json', report)
    return report


def _prepared_path(prepared, base, key, filename):
    value = prepared.get(key)
    if value is None:
        value = prepared.get('files', {}).get(filename, {}).get('path', base / filename)
    value = Path(value)
    return value if value.is_absolute() else base / value


def read_prepared(config_path, prepared_path):
    config_path = Path(config_path).resolve(); prepared_path = Path(prepared_path).resolve()
    config = json.loads(config_path.read_text()); prepared = json.loads(prepared_path.read_text())
    if config.get('model_name') != 'v0' or config.get('task') != 'KCl_activation_0h_vs_6h' or config.get('physical_gpu') != 0:
        raise ValueError('expected v0 KCl activation configuration on physical GPU0')
    if config.get('target_authorized') is not True:
        raise ValueError('activation target is a draft; wait for the user to choose the analysis target')
    if prepared.get('complete') is not True or prepared.get('synthetic') is True:
        raise ValueError('real-data readout preparation must be complete')
    if prepared.get('task') != config['task']:
        raise ValueError('prepared readouts belong to a different target task')
    policy = prepared.get('metadata_policy', {})
    if policy.get('config_sha256') != file_sha(config_path):
        raise ValueError('prepared split/metadata policy uses a different run configuration')
    if policy.get('donor_pool_overlap_verified') is not True:
        raise ValueError('participant/culture-pool overlap must be checked before split validation')
    source = prepared.get('source_dataset_manifest', {})
    if not source.get('path') or not source.get('sha256') or file_sha(source['path']) != source['sha256']:
        raise ValueError('source dataset validation manifest is missing or changed')
    dataset = json.loads(Path(source['path']).read_text())
    if dataset.get('complete') is not True or dataset.get('synthetic') is True:
        raise ValueError('source atlas subset is not a completed real validated dataset')
    base = prepared_path.parent
    for name, entry in prepared.get('files', {}).items():
        path = Path(entry.get('path', base / name)); path = path if path.is_absolute() else base / path
        if file_sha(path) != entry['sha256']: raise ValueError(f'prepared file changed: {name}')
    readouts_path = _prepared_path(prepared, base, 'readouts_path', 'readouts.npy')
    metadata_path = _prepared_path(prepared, base, 'metadata_path', 'metadata.tsv.gz')
    readouts = np.load(readouts_path, mmap_mode='r', allow_pickle=False); validate_readouts_once(readouts)
    if readouts.shape != (prepared['cells'], prepared['readout_dim']):
        raise ValueError('prepared readout shape differs from its validation manifest')
    metadata = pd.read_csv(metadata_path, sep='\t', keep_default_na=False, low_memory=False)
    if len(metadata) != len(readouts): raise ValueError('metadata/readout row mismatch')
    metadata, support = validate_metadata(metadata, unit_type=prepared['unit_type'],
        minimum_cells=config['classification_min_cells'], minimum_split_groups=(
            config['minimum_train_groups'], config['minimum_validation_groups'], config['minimum_test_groups']))
    prior_path = prepared.get('prior_path', prepared.get('prior', {}).get('path'))
    if not prior_path: raise ValueError('frozen gene prior path missing')
    genes, prior, provenance = load_gene_prior(prior_path)
    if provenance['sha256'] != prepared.get('prior', {}).get('sha256'):
        raise ValueError('frozen prior changed since readout generation')
    if prior.shape[1] != readouts.shape[1]: raise ValueError('prior/readout dimensions differ')
    if prepared.get('gene_order_sha256'):
        digest = hashlib.sha256('\n'.join(map(str, genes)).encode()).hexdigest()
        if digest != prepared['gene_order_sha256']: raise ValueError('gene order differs from prepared readouts')
    return config, prepared, readouts, metadata, genes, prior, support


def train_activation(config_path, prepared_manifest, output_dir, seed, device='cuda:0', progress=None):
    config_path = Path(config_path).resolve(); prepared_path = Path(prepared_manifest).resolve()
    config, prepared, readouts, metadata, genes, prior, support = read_prepared(config_path, prepared_path)
    if seed not in config['seeds']: raise ValueError('seed is not prespecified')
    set_seed(seed)
    sampler = ActivationBagSampler(readouts, metadata, seed=seed, cells_per_bag=config['cells_per_bag'],
        minimum_cells=config['classification_min_cells'], contrastive_min_cells=config['contrastive_min_cells'],
        units_per_class=config['units_per_class'])
    if config.get('require_valid_contrastive_learning', True) and not sampler.strata:
        raise ValueError('no valid SupCon strata; full existing v0 model cannot be run as CE only')
    gpu = require_gpu0(device)
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    identity = {'config_sha256': file_sha(config_path), 'prepared_sha256': file_sha(prepared_path), 'seed': seed}
    identity_path = output / 'run_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('existing activation output belongs to different inputs/configuration/seed')
    write_json(identity_path, identity)
    if (output / 'run_manifest.json').exists():
        previous = json.loads((output / 'run_manifest.json').read_text())
        if previous.get('complete') is True: return previous
    mean, std, scaling = fit_standardizer(readouts, metadata, floor=config.get('standardizer_minimum_std', 1e-3))
    np.save(output / 'train_mean.npy', mean); np.save(output / 'train_std.npy', std)
    write_json(output / 'standardization.json', scaling)
    model = AllBrainDiseaseModel(prior, mean, std, num_classes=2).to(device)
    model.gene_ids = tuple(map(str, genes))
    settings = ActivationSettings(max_updates=config['max_updates'], validation_every=config['validation_every'],
        patience=config['patience'], learning_rate=config['learning_rate'], contrastive_weight=config['contrastive_weight'],
        temperature=config['temperature'], require_valid_contrastive_learning=config.get('require_valid_contrastive_learning', True))
    report = optimize_activation(model, readouts, metadata, output, seed=seed, device=device,
        settings=settings, sampler=sampler, progress=progress)
    embeddings = output / 'cell_embeddings.npy'
    if not embeddings.exists():
        exported = export_cell_embeddings(model, readouts, embeddings, device=device, progress=progress)
    else:
        values = np.load(embeddings, mmap_mode='r', allow_pickle=False)
        if values.shape != (len(metadata), 128) or values.dtype != np.float32:
            raise ValueError('existing activation embeddings have an invalid shape/dtype')
        exported = {'path': str(embeddings), 'shape': list(values.shape), 'row_order': 'exact prepared metadata order'}
    report.update({'schema_version': 1, 'complete': True, 'unit_type': prepared['unit_type'],
        'gpu': gpu, 'support': support, 'standardization': scaling, 'all_cell_embeddings': exported,
        'config_path': str(config_path), 'prepared_manifest': str(prepared_path), 'identity': identity,
        'same_core_architecture_as_v0': True, 'class_to_index': CONDITIONS,
        'cell_type_annotation': prepared.get('cell_type_annotation', 'see source dataset manifest'),
        'complete_UTC': datetime.now(timezone.utc).isoformat()})
    write_json(output / 'run_manifest.json', report)
    write_json(output / 'status.json', {'status': 'complete', 'complete': True, 'task': config['task'], 'seed': seed})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--seed', type=int); choice.add_argument('--all-seeds', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text()); seeds = config['seeds'] if args.all_seeds else [args.seed]
    records = []
    for seed in seeds:
        destination = args.output / f'seed_{seed}' if args.all_seeds else args.output
        result = train_activation(args.config, args.prepared, destination, seed, args.device,
            progress=lambda value: print(json.dumps(value), flush=True))
        records.append({'seed': seed, 'output': str(destination), 'test': result['splits']['test']})
    if args.all_seeds:
        write_json(args.output / 'seed_summary.json', {'model_name': 'v0', 'task': config['task'],
            'complete': True, 'primary_seed': config['primary_seed'], 'test_selects_seed': False, 'runs': records})
    print(json.dumps({'complete': True, 'task': config['task'], 'seeds': seeds}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
