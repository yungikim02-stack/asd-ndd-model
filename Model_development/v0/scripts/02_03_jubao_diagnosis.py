"""Unchanged v0 clinical model; matched same-time / pooled-time SupCon runs.

The main target is donor SCZ/control at all 0h/1h/6h times. Stimulation probes
are fitted to frozen E2 outputs after model selection, never to the encoder.
Real execution requires verified barcode-to-person and author cell-type data.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src'))
from all_brain_model import AllBrainDiseaseModel, load_core
from data_preparation import load_gene_prior
from train_model import (export_cell_embeddings, file_sha, require_gpu0, set_seed,
    validate_readouts_once, write_json, _save_checkpoint)

objectives = load_core('objectives')
CLASS_TO_INDEX = {'Control': 0, 'SCZ': 1}
TIMES = ('0h', '1h', '6h')
MODES = ('same_time', 'pooled_time')
UNKNOWN = {'', 'unknown', 'unidentified', 'unassigned', 'na', 'nan', 'none'}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def _tensor_digest(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode()); result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def validate_metadata(metadata, *, minimum_cells=3, minimum_split_groups=(3, 1, 1),
                      minimum_donors_per_class=2):
    frame = metadata.copy()
    for old, new in [('broad_cell_type', 'cell_type'), ('context', 'condition')]:
        if new not in frame and old in frame: frame[new] = frame[old]
    required = {'master_row', 'cell_id', 'donor_id', 'diagnosis', 'pool_id', 'split_group_id',
        'condition', 'cell_type', 'model_split', 'sample_id'}
    if not required <= set(frame): raise ValueError(f'clinical metadata lacks {sorted(required - set(frame))}')
    if not np.array_equal(frame.master_row.to_numpy(), np.arange(len(frame))):
        raise ValueError('master_row must preserve contiguous exact readout order')
    if not frame.cell_id.is_unique: raise ValueError('cell_id must be unique')
    for column in ['donor_id', 'diagnosis', 'pool_id', 'split_group_id', 'condition', 'cell_type', 'model_split', 'sample_id']:
        frame[column] = frame[column].fillna('').astype(str)
    if not frame.condition.isin(TIMES).all(): raise ValueError('condition must be 0h/1h/6h')
    if set(frame.condition) != set(TIMES): raise ValueError('all three capture times must be present')
    if not frame.model_split.isin(['train', 'val', 'test', 'readout_only']).all():
        raise ValueError('invalid model split')
    selected = frame.model_split.ne('readout_only')
    for column in required - {'master_row'}:
        if frame.loc[selected, column].isna().any() or frame.loc[selected, column].astype(str).str.strip().eq('').any():
            raise ValueError(f'mapped learning rows require nonempty {column}')
    if not frame.loc[selected, 'diagnosis'].isin(CLASS_TO_INDEX).all():
        raise ValueError('diagnosis must be verified SCZ or Control, never pool diagnosis')
    if frame.loc[selected, 'cell_type'].astype(str).str.casefold().isin(UNKNOWN).any():
        raise ValueError('unknown cell types must remain readout_only')
    if 'donor_assignment_verified' in frame:
        verified = frame.donor_assignment_verified.astype(str).str.casefold().isin(['true', '1'])
        if not verified.loc[selected].all(): raise ValueError('per-cell donor assignment is not verified')
    candidates = frame.loc[selected]
    if candidates.groupby('donor_id', observed=True).diagnosis.nunique().gt(1).any():
        raise ValueError('a donor cannot have conflicting clinical diagnoses')
    for key in ['donor_id', 'pool_id', 'split_group_id']:
        if candidates.groupby(key, observed=True).model_split.nunique().gt(1).any():
            raise ValueError(f'{key} leakage across train/val/test')
    for key in ['donor_id', 'pool_id']:
        if candidates.groupby(key, observed=True).split_group_id.nunique().gt(1).any():
            raise ValueError(f'{key} maps to more than one overlap component')
    if candidates.groupby('sample_id', observed=True).condition.nunique().gt(1).any():
        raise ValueError('one capture sample has conflicting time labels')
    frame['class_index'] = frame.diagnosis.map(CLASS_TO_INDEX).fillna(-1).astype(np.int64)
    counts = candidates.groupby(['donor_id', 'condition', 'cell_type'], observed=True).size()
    supported = set(counts[counts >= minimum_cells].index)
    frame['diagnosis_eligible'] = selected & pd.Series([
        (d, t, c) in supported for d, t, c in zip(frame.donor_id, frame.condition, frame.cell_type)], index=frame.index)
    view = frame.loc[frame.diagnosis_eligible]
    lost = set(candidates.donor_id) - set(view.donor_id)
    if lost: raise ValueError(f'donors have no supported cell-type/time group: {sorted(lost)}')
    split_counts = {}; donor_counts = {}
    for split, minimum in zip(['train', 'val', 'test'], minimum_split_groups):
        part = view.loc[view.model_split.eq(split)]
        split_counts[split] = int(part.split_group_id.nunique())
        donors = part[['donor_id', 'class_index']].drop_duplicates()
        donor_counts[split] = {str(k): int((donors.class_index == k).sum()) for k in [0, 1]}
        if split_counts[split] < minimum: raise ValueError(f'insufficient independent {split} overlap components')
        if min(donor_counts[split].values()) < minimum_donors_per_class:
            raise ValueError(f'insufficient independent donors per diagnosis in {split}')
    coverage = view[['donor_id', 'condition']].drop_duplicates().groupby('donor_id', observed=True).condition.agg(list)
    return frame, {'target': 'SCZ versus Control across all three stimulation times',
        'cells': len(frame), 'supervised_cells': int(frame.diagnosis_eligible.sum()),
        'donors_per_split_class': donor_counts, 'independent_components': split_counts,
        'missing_time_donors': {str(d): [t for t in TIMES if t not in ts] for d, ts in coverage.items() if len(ts) < 3},
        'all_input_cells_retained_for_embedding': True, 'pool_or_donor_split_leakage': False,
        'type_annotation_requirement': 'verified author-provided cell types; no marker fallback'}


def hierarchical_weights(frame, *, class_balance=False, binary_treatment=False):
    """Equal donor, time, type and cell; optional class and treatment balancing."""
    keys = ['donor_id', 'condition', 'cell_type']
    groups = frame.groupby(keys, observed=True).size()
    kinds = frame[keys].drop_duplicates().groupby(keys[:2], observed=True).size()
    times = frame[keys[:2]].drop_duplicates().groupby('donor_id', observed=True).size()
    donors = frame[['donor_id', 'class_index']].drop_duplicates()
    donor_mass = {d: 1. / len(donors) for d in donors.donor_id}
    if class_balance:
        for label, part in donors.groupby('class_index', observed=True):
            for donor in part.donor_id: donor_mass[donor] = 1. / donors.class_index.nunique() / len(part)
    treatment_times = {}; treatments = {}
    if binary_treatment:
        time_view = frame[['donor_id', 'condition']].drop_duplicates().copy()
        time_view['treated'] = time_view.condition.ne('0h').astype(int)
        treatment_times = time_view.groupby(['donor_id', 'treated'], observed=True).size().to_dict()
        treatments = time_view.groupby('donor_id', observed=True).treated.nunique().to_dict()
    result = []
    for d, t, c in frame[keys].itertuples(index=False, name=None):
        time_mass = 1. / times.loc[d]
        if binary_treatment:
            time_mass = 1. / treatments[d] / treatment_times[(d, int(t != '0h'))]
        result.append(donor_mass[d] * time_mass / kinds.loc[(d, t)] / groups.loc[(d, t, c)])
    return np.asarray(result, dtype=np.float64)


def fit_standardizer(readouts, metadata, *, floor=1e-3, chunk_rows=8192):
    selected = metadata.diagnosis_eligible & metadata.model_split.eq('train')
    indices = np.flatnonzero(selected.to_numpy()); part = metadata.loc[selected]
    if not len(indices): raise ValueError('no eligible training readouts')
    weights = hierarchical_weights(part, class_balance=True)
    mean = np.zeros(readouts.shape[1], dtype=np.float64)
    for start in range(0, len(indices), chunk_rows):
        rows = indices[start:start + chunk_rows]; values = np.asarray(readouts[rows], dtype=np.float64)
        if not np.isfinite(values).all(): raise ValueError('nonfinite training readout')
        mean += (values * weights[start:start + len(rows), None]).sum(0)
    mean /= weights.sum(); variance = np.zeros_like(mean)
    for start in range(0, len(indices), chunk_rows):
        rows = indices[start:start + chunk_rows]; delta = np.asarray(readouts[rows], dtype=np.float64) - mean
        variance += (delta * delta * weights[start:start + len(rows), None]).sum(0)
    std = np.maximum(np.sqrt(variance / weights.sum()), floor)
    return mean.astype(np.float32), std.astype(np.float32), {'fit_split': 'train',
        'fitted_cells': len(indices), 'fitted_donors': int(part.donor_id.nunique()),
        'weighting': 'equal diagnosis / donor / available time / available type / cell',
        'weight_sum': float(weights.sum()), 'std_floor': floor, 'validation_or_test_used': False,
        'scaler_sha256': hashlib.sha256(mean.astype(np.float32).tobytes() + std.astype(np.float32).tobytes()).hexdigest()}


class DiagnosisBagSampler:
    """CE schedule and CL donor/type draws are mode-independent RNG streams."""
    def __init__(self, readouts, metadata, *, seed, mode, cells_per_bag=32,
                 contrastive_min_cells=20, donors_per_class=2):
        if mode not in MODES: raise ValueError('unknown contrastive mode')
        self.readouts = readouts; self.mode = mode; self.cells_per_bag = cells_per_bag
        self.donors_per_class = donors_per_class
        self.rngs = {name: np.random.default_rng(seed + offset) for name, offset in
            [('ce', 1001), ('cl_type', 2001), ('cl_donor', 3001), ('cl_time', 4001), ('cl_cells', 5001)]}
        train = metadata.loc[metadata.diagnosis_eligible & metadata.model_split.eq('train')]
        self.groups = {tuple(map(str, key)): group.master_row.to_numpy(dtype=np.int64)
            for key, group in train.groupby(['donor_id', 'condition', 'cell_type'], observed=True, sort=True)}
        self.labels = train.groupby('donor_id', observed=True).class_index.first().astype(int).to_dict()
        self.donors = {label: sorted(d for d, y in self.labels.items() if y == label) for label in [0, 1]}
        if any(len(v) < donors_per_class for v in self.donors.values()):
            raise ValueError('CE requires enough distinct training donors per clinical class')
        self.available = {}
        for d, t, c in self.groups: self.available.setdefault(d, {}).setdefault(t, []).append(c)
        self.strata = {}
        for kind in sorted(set(key[2] for key in self.groups)):
            eligible = {label: [d for d in self.donors[label] if all(
                len(self.groups.get((d, t, kind), [])) >= contrastive_min_cells for t in TIMES)] for label in [0, 1]}
            if all(len(v) >= donors_per_class for v in eligible.values()): self.strata[kind] = eligible
        if not self.strata: raise ValueError('no common author-type/all-three-time clinical SupCon population')
        self.ce_hashes = []; self.cl_schedule_hashes = []
        self.manifest = {'CE_training_donors': len(self.labels), 'common_CL_types': list(self.strata),
            'CL_donors_by_type_class': self.strata, 'CL_population': 'same donor/type supports all0h1h6h',
            'same_donor_CL_excluded': True, 'CE_RNG_independent_of_CL': True,
            'CE_weighting': 'equal diagnosis / donor / available time / type',
            'mode': mode, 'all_three_times_used_by_CE': True}

    def _batch(self, keys, rng, *, contexts=None):
        selected = []
        for key in keys:
            available = self.groups[key]
            selected.append(rng.choice(available, size=min(self.cells_per_bag, len(available)), replace=False))
        values = np.zeros((len(keys), self.cells_per_bag, self.readouts.shape[1]), dtype=np.float32)
        mask = np.zeros((len(keys), self.cells_per_bag), dtype=bool)
        for i, rows in enumerate(selected): values[i, :len(rows)] = self.readouts[rows]; mask[i, :len(rows)] = True
        return {'readouts': torch.from_numpy(values), 'cell_mask': torch.from_numpy(mask),
            'labels': torch.tensor([self.labels[d] for d, _, _ in keys]),
            'donor_ids': [k[0] for k in keys], 'conditions': [k[1] for k in keys],
            'cell_types': [k[2] for k in keys], 'contexts': contexts or [k[1] for k in keys],
            'row_indices': [rows.tolist() for rows in selected]}

    def classification_batch(self):
        rng = self.rngs['ce']; keys = []
        for label in [0, 1]:
            for donor in rng.choice(self.donors[label], size=self.donors_per_class, replace=False):
                donor = str(donor); timepoint = str(rng.choice(sorted(self.available[donor])))
                kind = str(rng.choice(sorted(self.available[donor][timepoint])))
                keys.append((donor, timepoint, kind))
        batch = self._batch(keys, rng)
        self.ce_hashes.append(_digest({'keys': keys, 'rows': batch['row_indices']}))
        return batch

    def contrastive_batch(self):
        kind = str(self.rngs['cl_type'].choice(sorted(self.strata))); donors = []
        for label in [0, 1]:
            donors += list(map(str, self.rngs['cl_donor'].choice(self.strata[kind][label], size=self.donors_per_class, replace=False)))
        self.cl_schedule_hashes.append(_digest({'type': kind, 'donors': donors}))
        rng = self.rngs['cl_time']
        if self.mode == 'same_time': times = [str(rng.choice(TIMES))] * len(donors)
        else: times = list(map(str, rng.choice(TIMES, size=len(donors))))
        contexts = times if self.mode == 'same_time' else ['pooled_0h_1h_6h'] * len(donors)
        return self._batch([(d, t, kind) for d, t in zip(donors, times)], self.rngs['cl_cells'], contexts=contexts)

    def state_dict(self):
        return {'mode': self.mode, 'rngs': {k: v.bit_generator.state for k, v in self.rngs.items()},
            'ce_hashes': self.ce_hashes.copy(), 'cl_schedule_hashes': self.cl_schedule_hashes.copy()}

    def load_state_dict(self, state):
        if state['mode'] != self.mode: raise ValueError('resume contrastive mode differs')
        for k, v in state['rngs'].items(): self.rngs[k].bit_generator.state = v
        self.ce_hashes = state['ce_hashes'].copy(); self.cl_schedule_hashes = state['cl_schedule_hashes'].copy()


def classification_metrics(labels, probabilities, *, classes=2):
    labels = np.asarray(labels, dtype=int); probabilities = np.asarray(probabilities, dtype=float)
    if not len(labels): return {'evaluable': False, 'reason': 'no supported groups', 'n': 0}
    prediction = probabilities.argmax(1)
    result = {'evaluable': len(np.unique(labels)) == classes, 'n': len(labels),
        'balanced_accuracy': float(balanced_accuracy_score(labels, prediction)),
        'macro_F1': float(f1_score(labels, prediction, labels=np.arange(classes), average='macro', zero_division=0)),
        'confusion_matrix': confusion_matrix(labels, prediction, labels=np.arange(classes)).tolist(),
        'macro_class_CE': float(np.mean([(-np.log(np.clip(probabilities[labels == k, k], 1e-12, 1.))).mean() for k in np.unique(labels)]))}
    if result['evaluable']:
        result['AUROC' if classes == 2 else 'macro_OVR_AUROC'] = float(roc_auc_score(labels,
            probabilities[:, 1] if classes == 2 else probabilities, **({} if classes == 2 else {'multi_class': 'ovr', 'average': 'macro', 'labels': np.arange(classes)})))
    else: result['reason'] = 'not all target classes represented'
    return result


def aggregate_diagnosis(groups):
    probability_cols = ['prob_Control', 'prob_SCZ']
    keys = ['donor_id', 'class_index', 'split_group_id', 'model_split']
    # Equal types within each donor/time, then equal times for each donor.
    time_means = groups.groupby(keys + ['condition'], observed=True, as_index=False)[probability_cols].mean()
    donor_means = time_means.groupby(keys, observed=True, as_index=False)[probability_cols].mean()
    return donor_means, time_means


def evaluate_diagnosis(model, readouts, metadata, split, *, device, cell_chunk=4096):
    part = metadata.loc[metadata.diagnosis_eligible & metadata.model_split.eq(split)]
    records = []; model.eval()
    with torch.no_grad():
        for (donor, condition, kind), group in part.groupby(['donor_id', 'condition', 'cell_type'], observed=True, sort=True):
            rows = group.master_row.to_numpy(dtype=np.int64); total = None
            for start in range(0, len(rows), cell_chunk):
                values = torch.from_numpy(np.asarray(readouts[rows[start:start + cell_chunk]], dtype=np.float32).copy()).to(device)
                encoded = model.forward_readout_cells(values)['cell_embedding'].sum(0)
                total = encoded if total is None else total + encoded
            mean = total / len(rows); probability = model.diagnosis_decoder(mean[None]).softmax(-1)[0].cpu().numpy()
            record = {'donor_id': donor, 'condition': condition, 'cell_type': kind,
                'class_index': int(group.class_index.iloc[0]), 'diagnosis': group.diagnosis.iloc[0],
                'split_group_id': group.split_group_id.iloc[0], 'model_split': split, 'cells': len(rows),
                'prob_Control': float(probability[0]), 'prob_SCZ': float(probability[1])}
            record.update({f'embedding_{i:03d}': float(x) for i, x in enumerate(mean.cpu().numpy())})
            records.append(record)
    groups = pd.DataFrame(records)
    if groups.empty: raise ValueError(f'no supported {split} diagnosis groups')
    donors, times = aggregate_diagnosis(groups)
    metrics = classification_metrics(donors.class_index, donors[['prob_Control', 'prob_SCZ']])
    metrics.update({'unit': 'donor; equal cell-type mean then equal available time mean',
        'independent_components': int(donors.split_group_id.nunique()), 'cell_type_time_groups': len(groups),
        'per_time': {t: classification_metrics(g.class_index, g[['prob_Control', 'prob_SCZ']]) for t, g in times.groupby('condition', observed=True)},
        'test_not_used_for_checkpoint_selection': True})
    return metrics, donors, times, groups


def cluster_bootstrap_auc(predictions, *, seed, replicates=500):
    units = sorted(predictions.split_group_id.unique())
    if len(units) < 2: return {'available': False, 'reason': 'fewer than two held-out independent culture components'}
    rng = np.random.default_rng(seed); values = []
    for _ in range(replicates):
        sample = pd.concat([predictions.loc[predictions.split_group_id.eq(unit)] for unit in rng.choice(units, size=len(units), replace=True)], ignore_index=True)
        if sample.class_index.nunique() == 2: values.append(roc_auc_score(sample.class_index, sample.prob_SCZ))
    if len(values) < 20: return {'available': False, 'reason': 'too few class-valid cluster resamples', 'valid_resamples': len(values)}
    return {'available': True, 'unit': 'shared-participant/co-culture connected component',
        'AUROC_95_percentile_interval': np.quantile(values, [.025, .975]).tolist(),
        'valid_resamples': len(values), 'conditional_on_fixed_trained_model': True}


@dataclass
class DiagnosisSettings:
    max_updates: int = 2000
    validation_every: int = 100
    learning_rate: float = 1e-4
    contrastive_weight: float = .1
    temperature: float = .1
    bootstrap_replicates: int = 500


def optimize_diagnosis(model, readouts, metadata, output_dir, *, seed, mode, device, settings,
                       sampler, progress=None):
    """CPU-testable training; real-data and physical-GPU gates live in train_diagnosis."""
    if mode != sampler.mode or settings.max_updates < 1 or settings.validation_every < 1:
        raise ValueError('invalid run mode/update budget')
    if any(p.requires_grad for p in model.prior.parameters()): raise RuntimeError('first encoder must be frozen')
    if not sampler.strata: raise ValueError('full model requires valid clinical contrastive learning')
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=settings.learning_rate, weight_decay=.01)
    initial_hash = _tensor_digest(model.state_dict()); prior = model.prior.gene_embeddings.detach().clone()
    best = math.inf; best_update = 0; history = []; validations = []; start = 1
    best_path = output / 'best_model.pt'; last_path = output / 'last_state.pt'
    if last_path.exists():
        saved = torch.load(last_path, map_location=device, weights_only=False)
        if saved['seed'] != seed or saved['mode'] != mode or saved['settings'] != asdict(settings):
            raise ValueError('resume mode/seed/settings differ')
        model.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler']); torch.set_rng_state(saved['torch_rng'].cpu())
        if torch.device(device).type == 'cuda': torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        initial_hash = saved['initial_model_sha256']; history = saved['history']; validations = saved['validations']
        best = saved['best_validation_ce']; best_update = saved['best_update']; start = saved['update'] + 1
    started = time.monotonic()
    for update in range(start, settings.max_updates + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        ce_batch = sampler.classification_batch(); cl_batch = sampler.contrastive_batch()
        ce_output = model.forward_readout_bags(ce_batch['readouts'].to(device), ce_batch['cell_mask'].to(device))
        cl_output = model.forward_readout_bags(cl_batch['readouts'].to(device), cl_batch['cell_mask'].to(device))
        cl = objectives.donor_supcon_loss(cl_output['contrastive_embedding'], cl_batch['labels'].to(device),
            cl_batch['donor_ids'], cl_batch['cell_types'], cl_batch['contexts'], temperature=settings.temperature, num_classes=2)
        ce = objectives.balanced_classification_loss(ce_output['logits'], ce_batch['labels'].to(device))
        loss = ce + settings.contrastive_weight * cl['loss']
        if not torch.isfinite(loss) or cl['valid_anchors'] == 0: raise RuntimeError('nonfinite loss or missing actual SupCon anchors')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
        history.append({'update': update, 'loss': float(loss.detach()), 'classification_loss': float(ce.detach()),
            'contrastive_loss': float(cl['loss'].detach()), 'valid_contrastive_anchors': cl['valid_anchors']})
        if update % settings.validation_every == 0 or update == settings.max_updates:
            validation, _, _, _ = evaluate_diagnosis(model, readouts, metadata, 'val', device=device)
            score = validation['macro_class_CE']; improved = score < best - 1e-8
            validations.append({'update': update, 'selected': improved, **validation})
            if improved:
                best = score; best_update = update
                _save_checkpoint(best_path, {'model_name': 'v0', 'task': 'SCZ_vs_control_all_times', 'mode': mode,
                    'seed': seed, 'update': update, 'state_dict': model.state_dict(), 'architecture': model.architecture,
                    'gene_ids': getattr(model, 'gene_ids', None), 'class_to_index': CLASS_TO_INDEX,
                    'validation': validation, 'test_used_for_selection': False})
            _save_checkpoint(last_path, {'seed': seed, 'mode': mode, 'settings': asdict(settings), 'update': update,
                'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'sampler': sampler.state_dict(),
                'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all() if torch.device(device).type == 'cuda' else [],
                'initial_model_sha256': initial_hash, 'history': history, 'validations': validations,
                'best_validation_ce': best, 'best_update': best_update})
            pd.DataFrame(history).to_csv(output / 'training.tsv', sep='\t', index=False)
            write_json(output / 'validation_history.json', validations)
            status = {'stage': 'diagnosis_training', 'mode': mode, 'seed': seed, 'update': update,
                'max_updates': settings.max_updates, 'selected_update': best_update,
                'best_validation_ce': best, 'elapsed_seconds': time.monotonic() - started,
                'updated_UTC': datetime.now(timezone.utc).isoformat(), 'early_stopping': False}
            write_json(output / 'status.json', status)
            if progress: progress(status)
        elif progress and update % 25 == 0: progress({'stage': 'diagnosis_training', 'mode': mode, 'seed': seed, **history[-1]})
    if not torch.equal(prior, model.prior.gene_embeddings): raise RuntimeError('frozen first encoder changed')
    if not best_path.exists() or len(history) != settings.max_updates: raise RuntimeError('fixed full update budget incomplete')
    selected = torch.load(best_path, map_location=device, weights_only=False); model.load_state_dict(selected['state_dict'])
    report = {'model_name': 'v0', 'task': 'SCZ_vs_control_all_times', 'mode': mode, 'seed': seed,
        'updates_completed': history[-1]['update'], 'best_selected_update': best_update,
        'selection': 'lowest validation donor macro-class diagnosis CE; fixed full budget, no early stopping',
        'test_used_for_selection': False, 'settings': asdict(settings), 'sampling': sampler.manifest,
        'prior_gene_vectors_unchanged': True, 'contrastive_learning_performed': True,
        'updates_with_valid_contrastive_anchors': sum(x['valid_contrastive_anchors'] > 0 for x in history),
        'initial_model_sha256': initial_hash, 'CE_schedule_sha256': _digest(sampler.ce_hashes),
        'CL_type_donor_schedule_sha256': _digest(sampler.cl_schedule_hashes), 'splits': {}}
    write_json(output / 'batch_schedule.json', {'CE_batch_sha256': sampler.ce_hashes,
        'CL_type_donor_sha256': sampler.cl_schedule_hashes, 'CE_schedule_sha256': report['CE_schedule_sha256'],
        'CL_type_donor_schedule_sha256': report['CL_type_donor_schedule_sha256']})
    all_groups = []
    for split in ['train', 'val', 'test']:
        metrics, donors, times, groups = evaluate_diagnosis(model, readouts, metadata, split, device=device)
        metrics['cluster_bootstrap'] = cluster_bootstrap_auc(donors, seed=seed, replicates=settings.bootstrap_replicates)
        donors.to_csv(output / f'{split}_donor_predictions.tsv', sep='\t', index=False)
        times.to_csv(output / f'{split}_donor_time_predictions.tsv', sep='\t', index=False)
        groups.to_csv(output / f'{split}_donor_time_type_embeddings.tsv.gz', sep='\t', index=False)
        report['splits'][split] = metrics; all_groups.append(groups)
    all_groups = pd.concat(all_groups, ignore_index=True)
    write_json(output / 'evaluation.json', report)
    return report, all_groups


def frozen_probes(group_embeddings, output_dir, *, seed, C=1., max_iter=2000):
    """Only NumPy group means enter these estimators; no encoder can update."""
    import joblib
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    features = sorted(c for c in group_embeddings if c.startswith('embedding_'))
    frame = group_embeddings.copy(); frame['probe_time'] = frame.condition.map(dict(zip(TIMES, range(3)))).astype(int)
    frame['probe_treatment'] = frame.condition.ne('0h').astype(int)
    training = frame.model_split.eq('train').to_numpy()
    if not len(features) or not training.any(): raise ValueError('frozen probes need train group embeddings')
    reports = {}
    for name, label_key, classes in [('time_0h_1h_6h', 'probe_time', 3), ('untreated_vs_treated', 'probe_treatment', 2)]:
        train = frame.loc[training]
        if train[label_key].nunique() != classes: raise ValueError(f'training data lack a {name} probe class')
        weights = hierarchical_weights(train, binary_treatment=classes == 2)
        # Normalize the full train weight to N so the fixed C has a stable scale.
        weights *= len(weights) / weights.sum()
        scaler = StandardScaler().fit(train[features].to_numpy(), sample_weight=weights)
        classifier = LogisticRegression(C=C, max_iter=max_iter, random_state=seed, solver='lbfgs')
        classifier.fit(scaler.transform(train[features].to_numpy()), train[label_key], sample_weight=weights)
        joblib.dump({'scaler': scaler, 'classifier': classifier, 'features': features,
            'target': name, 'train_donor_ids': sorted(train.donor_id.unique()), 'encoder_frozen': True}, output / f'{name}.joblib')
        report = {'target': name, 'encoder_frozen': True, 'main_encoder_receives_auxiliary_loss': False,
            'fit_split': 'train', 'fixed_C': C, 'features': 'E2 donor/time/type mean; no decoder logits',
            'weighting': 'equal donor / treatment / time within treatment / type' if classes == 2 else 'equal donor / available time / type',
            'train_scaler_mean_sha256': hashlib.sha256(scaler.mean_.tobytes()).hexdigest(),
            'classifier_coefficients_sha256': hashlib.sha256(classifier.coef_.tobytes() + classifier.intercept_.tobytes()).hexdigest(), 'splits': {}}
        for split in ['train', 'val', 'test']:
            part = frame.loc[frame.model_split.eq(split)].copy()
            probabilities = classifier.predict_proba(scaler.transform(part[features].to_numpy()))
            probability_cols = [f'probability_{i}' for i in range(classes)]
            ordered = np.zeros((len(part), classes)); ordered[:, classifier.classes_.astype(int)] = probabilities
            for i, column in enumerate(probability_cols): part[column] = ordered[:, i]
            keys = ['donor_id', 'split_group_id', 'condition', label_key]
            # Types are equally averaged within donor/time; times1/6 are then
            # equally averaged for the binary treated representative.
            representative = part.groupby(keys, observed=True, as_index=False)[probability_cols].mean()
            if classes == 2:
                representative = representative.groupby(['donor_id', 'split_group_id', label_key], observed=True, as_index=False)[probability_cols].mean()
            metrics = classification_metrics(representative[label_key], representative[probability_cols], classes=classes)
            metrics.update({'n_donors': int(representative.donor_id.nunique()),
                'n_independent_components': int(representative.split_group_id.nunique()),
                'row_unit': 'donor/time' if classes == 3 else 'donor/treatment',
                'repeated_measures_within_donor': True, 'not_independent_cells': True})
            representative.to_csv(output / f'{name}_{split}_predictions.tsv', sep='\t', index=False)
            report['splits'][split] = metrics
        reports[name] = report
    write_json(output / 'evaluation.json', reports)
    return reports


def source_pool_baseline(metadata, *, seed):
    """Train-observed source proportions; unseen held-out pools are explicit."""
    frame = metadata.loc[metadata.diagnosis_eligible]
    donors = frame[['donor_id', 'class_index', 'model_split', 'split_group_id']].drop_duplicates().set_index('donor_id').sort_index()
    parts = []; policies = {}
    for key in ['pool_id', 'sequencing_batch', 'seq_batch', 'dataset']:
        if key not in frame: continue
        matrix = pd.crosstab(frame.donor_id, frame[key]).reindex(donors.index, fill_value=0)
        matrix = matrix.div(matrix.sum(1), axis=0)
        train = donors.model_split.eq('train').to_numpy()
        observed = matrix.columns[matrix.iloc[np.flatnonzero(train)].sum(0).gt(0)]
        policies[key] = {'train_categories': list(map(str, observed)), 'unseen_heldout_donors': int(matrix.loc[~train, matrix.columns.difference(observed)].sum(1).gt(0).sum())}
        matrix = matrix.loc[:, observed]; matrix.columns = [f'{key}:{c}' for c in matrix.columns]; parts.append(matrix)
    if not parts: return {'available': False, 'reason': 'no source fields'}
    features = pd.concat(parts, axis=1); train = donors.model_split.eq('train').to_numpy()
    classifier = LogisticRegression(C=1., class_weight='balanced', max_iter=2000, random_state=seed)
    classifier.fit(features.to_numpy()[train], donors.class_index.to_numpy()[train])
    result = {'available': True, 'features': list(features.columns), 'source_support': policies,
        'fit_split': 'train', 'limitation': 'Unseen held-out pools have zero fitted pool features; low baseline performance does not rule out confounding.', 'splits': {}}
    for split in ['val', 'test']:
        selected = donors.model_split.eq(split).to_numpy()
        probabilities = classifier.predict_proba(features.to_numpy()[selected])
        result['splits'][split] = classification_metrics(donors.class_index.to_numpy()[selected], probabilities)
    return result


def _prepared_path(prepared, base, key, filename):
    value = Path(prepared.get(key) or prepared.get('files', {}).get(filename, {}).get('path', filename))
    return value if value.is_absolute() else base / value


def read_prepared(config_path, prepared_path):
    config_path = Path(config_path).resolve(); prepared_path = Path(prepared_path).resolve()
    config = json.loads(config_path.read_text())
    if config.get('target_authorized') is not True or config.get('task') != 'SCZ_vs_control_all_times':
        raise ValueError('a user-authorized clinical SCZ/control all-times target is required')
    if config.get('model_name') != 'v0' or config.get('physical_gpu') != 0:
        raise ValueError('expected unchanged v0 model on physical GPU0')
    if config.get('stop_early') is not False or config.get('main_encoder_receives_time_loss') is not False:
        raise ValueError('fixed training budget and frozen time probes are required')
    prepared = json.loads(prepared_path.read_text())
    if prepared.get('complete') is not True or prepared.get('synthetic') is True:
        raise ValueError('complete verified real-data preparation required')
    if prepared.get('task') != config['task'] or prepared.get('unit_type') != 'donor':
        raise ValueError('prepared target/unit mismatch; culture pools cannot stand in for people')
    if prepared.get('donor_assignment_verified') is not True:
        raise ValueError('genuine verified barcode-to-donor assignments required; no pool diagnosis fallback')
    policy = prepared.get('metadata_policy', {})
    if policy.get('config_sha256') != file_sha(config_path): raise ValueError('prepared metadata config changed')
    if policy.get('donor_pool_overlap_verified') is not True: raise ValueError('donor/culture overlap audit required')
    source = prepared.get('source_dataset_manifest', {})
    if not source.get('path') or not source.get('sha256') or file_sha(source['path']) != source['sha256']:
        raise ValueError('source dataset manifest missing or changed')
    dataset = json.loads(Path(source['path']).read_text())
    if dataset.get('complete') is not True or dataset.get('synthetic') is True:
        raise ValueError('source dataset is not a complete verified real atlas')
    requested = dataset.get('requested_capture_ids', [])
    if not requested or len(requested) != len(set(requested)):
        raise ValueError('full requested capture list must be explicitly recorded')
    if config.get('expected_capture_ids') and set(requested) != set(config['expected_capture_ids']):
        raise ValueError('dataset does not contain the complete configured capture scope')
    # Adapter verifies every requested capture before preparing readouts. This
    # additionally checks its immutable policy evidence, not cell markers.
    annotation_policy = dataset.get('annotation_policy', '')
    if 'marker' in str(annotation_policy).casefold(): raise ValueError('clinical run requires author cell types, not marker-derived replacements')
    sources = dataset.get('sources', [])
    if not sources or any(row.get('cell_metadata_author_annotation_verified') is not True or
        row.get('cell_metadata_donor_assignment_verified') is not True or row.get('annotation_policy') != 'author_only' for row in sources):
        raise ValueError('every capture needs verified author cell types and donor metadata')
    base = prepared_path.parent
    for name, entry in prepared.get('files', {}).items():
        path = Path(entry.get('path', name)); path = path if path.is_absolute() else base / path
        if file_sha(path) != entry['sha256']: raise ValueError(f'prepared file changed: {name}')
    readouts = np.load(_prepared_path(prepared, base, 'readouts_path', 'readouts.npy'), mmap_mode='r', allow_pickle=False)
    validate_readouts_once(readouts)
    if readouts.shape != (prepared['cells'], prepared['readout_dim']): raise ValueError('readout manifest shape differs')
    metadata = pd.read_csv(_prepared_path(prepared, base, 'metadata_path', 'metadata.tsv.gz'), sep='\t', keep_default_na=False, low_memory=False)
    if len(metadata) != len(readouts): raise ValueError('metadata/readout row mismatch')
    metadata, support = validate_metadata(metadata, minimum_cells=config['classification_min_cells'],
        minimum_split_groups=(config['minimum_train_groups'], config['minimum_validation_groups'], config['minimum_test_groups']),
        minimum_donors_per_class=config['minimum_donors_per_class_per_split'])
    prior_path = prepared.get('prior_path') or prepared.get('prior', {}).get('path')
    if not prior_path: raise ValueError('frozen v0 graph prior missing')
    genes, prior, provenance = load_gene_prior(prior_path)
    if provenance['sha256'] != prepared.get('prior', {}).get('sha256'): raise ValueError('frozen graph prior changed')
    if prior.shape[1] != readouts.shape[1]: raise ValueError('prior/readout dimensions differ')
    if prepared.get('gene_order_sha256') != hashlib.sha256('\n'.join(map(str, genes)).encode()).hexdigest():
        raise ValueError('full-gene prior axes differ from prepared readouts')
    return config, prepared, readouts, metadata, genes, prior, support


def create_run_report(output, report, probes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output); figures = output / 'figures'; figures.mkdir(exist_ok=True)
    history = pd.read_csv(output / 'training.tsv', sep='\t')
    fig, ax = plt.subplots(figsize=(7, 4))
    for key, label in [('classification_loss', 'Diagnosis CE'), ('contrastive_loss', 'Diagnosis SupCon')]:
        ax.plot(history['update'], history[key], label=label, alpha=.8)
    ax.axvline(report['best_selected_update'], color='black', ls='--', lw=1, label='Validation-selected update')
    ax.set(xlabel='Optimizer updates', ylabel='Loss'); ax.legend(); fig.tight_layout(); fig.savefig(figures / 'training.png', dpi=160); plt.close(fig)
    tasks = [('SCZ / Control', report['splits']['test'], ['Control', 'SCZ']),
        ('Frozen time probe', probes['time_0h_1h_6h']['splits']['test'], list(TIMES)),
        ('Frozen treatment probe', probes['untreated_vs_treated']['splits']['test'], ['0h', '1h/6h'])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (title, metric, labels) in zip(axes, tasks):
        matrix = np.asarray(metric['confusion_matrix']); ax.imshow(matrix, cmap='Blues')
        for (y, x), value in np.ndenumerate(matrix): ax.text(x, y, str(value), ha='center', va='center')
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels,
            xlabel='Predicted', ylabel='Observed', title=title)
    fig.tight_layout(); fig.savefig(figures / 'heldout_confusions.png', dpi=160); plt.close(fig)
    test = report['splits']['test']
    text = f'''# v0 · Jubao 아틀라스 진단 분류 · {report['mode']} · seed {report['seed']}

기존 v0 구조를 유지하고 **0h·1h·6h의 모든 시점에서 SCZ 환자와 대조군을 구분**한다. BioBERT/MAP-KG 기반 첫 번째 인코더는 고정하며, E2·projection head·진단 decoder를 진단 CE + 0.1 × 진단 donor SupCon으로 학습한다. 진단은 실제 세포별로 확인된 donor에 부여하며, 여러 사람이 섞인 배양 pool을 환자 한 명으로 취급하지 않는다.

SupCon 조건은 `{report['mode']}`이다. same_time은 한 batch의 서로 다른 donor가 같은 시점을 사용한다. pooled_time은 donor·유형별 bag마다 0h·1h·6h 중 하나를 같은 확률로 독립 추출하므로, 다른 시점의 다른 donor끼리도 비교한다. 한 bag에 세 시점을 평균해서 넣는 방식은 아니다. 같은 donor는 서로 다른 시점이어도 대조쌍에서 제외한다.

예정된 optimizer update **{report['updates_completed']}회 전부**를 완료했다. 최종 checkpoint는 validation donor의 진단 CE로 고른 **{report['best_selected_update']}회 시점**이다. checkpoint를 선택한 뒤에도 공통 학습 횟수까지 계속 학습했다. test 결과로 checkpoint·seed·비교안을 고르지 않았으며, E1 유전자 벡터는 바뀌지 않았다.

![학습 곡선](figures/training.png)

점선은 선택된 checkpoint다. 두 안의 CE batch와 SupCon의 유형·donor 추출 순서는 각각 hash로 기록하여 동일성을 확인한다.

## 새 donor의 진단 분류

AUROC **{test.get('AUROC', '평가 불가')}**, balanced accuracy **{test['balanced_accuracy']:.3f}**, macro-F1 **{test['macro_F1']:.3f}**다. 평가 단위는 **donor {test['n']}명**, 서로 연결되지 않은 배양 component **{test['independent_components']}개**다. donor·시점 안에서 유형별 확률을 같은 비중으로 평균한 뒤, donor 안에서 각 시점을 같은 비중으로 평균한다. 세포 수를 독립 반복 수로 세지 않는다.

![평가 혼동행렬](figures/heldout_confusions.png)

첫 행렬은 SCZ 진단 결과다. 두 번째와 세 번째는 최종 E2를 고정한 뒤 별도로 학습한 linear probe다. 각각 0h·1h·6h와 비처리 0h·처리 1h/6h를 구분한다. probe의 scaler·분류기는 train donor만 사용하며, 이 loss로 E2나 진단 decoder를 업데이트하지 않는다. 시점·처리 평가에는 같은 donor가 여러 조건으로 등장하므로 행 수를 독립 사람 수로 해석할 수 없다.

시점별 진단 성능, 연결된 배양 component 단위 bootstrap, donor·시점·유형별 지원 수는 [평가 결과](evaluation.json)에 기록했다. 독립 test component가 부족하면 신뢰구간은 평가 불가로 표시한다. [Probe 결과](probes/evaluation.json)와 [pool/source 구성 기준선](source_pool_baseline.json)도 함께 제공한다. test에서 처음 등장한 pool은 학습한 pool 특징이 없으므로, 이 기준선이 낮아도 batch 교란이 없다고 단정할 수 없다.

이 결과는 한 관찰 아틀라스 안에서의 진단 분류와 표현 평가다. 자극을 잘 구분한다는 것만으로 질환 기전이나 실제 임상 성능을 입증하지 않는다. 저자 주석과 실제 세포별 donor 정보가 확인된 자료만 학습하며, 누락된 정보를 배양 pool의 진단이나 자극 라벨로 대신하지 않는다.
'''
    (output / 'report.md').write_text(text)


def validate_completed_artifacts(output, report):
    output = Path(output)
    if report.get('complete') is not True or not report.get('artifacts'):
        raise ValueError('complete run is missing its immutable output inventory')
    for name, record in report['artifacts'].items():
        path = output / name
        if not path.is_file() or file_sha(path) != record['sha256']:
            raise ValueError(f'completed run artifact missing or modified: {name}')
    for required in ['report.md', 'best_model.pt', 'last_state.pt', 'cell_embeddings.npy',
                     'evaluation.json', 'batch_schedule.json', 'probes/evaluation.json']:
        if required not in report['artifacts']: raise ValueError(f'completed run inventory lacks {required}')
    return True


def train_diagnosis(config_path, prepared_manifest, output_dir, seed, mode, device='cuda:0', progress=None):
    config_path = Path(config_path).resolve(); prepared_path = Path(prepared_manifest).resolve()
    config, prepared, readouts, metadata, genes, prior, support = read_prepared(config_path, prepared_path)
    if seed not in config['seeds'] or mode not in config['contrastive_modes']: raise ValueError('run seed/mode is not prespecified')
    set_seed(seed)
    sampler = DiagnosisBagSampler(readouts, metadata, seed=seed, mode=mode, cells_per_bag=config['cells_per_bag'],
        contrastive_min_cells=config['contrastive_min_cells'], donors_per_class=config['donors_per_class'])
    gpu = require_gpu0(device)
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    identity = {'config_sha256': file_sha(config_path), 'prepared_manifest_sha256': file_sha(prepared_path),
        'runner_sha256': file_sha(__file__), 'seed': seed, 'mode': mode,
        'core_source_sha256': {name: file_sha(HERE / name) for name in ['src/all_brain_model/model.py',
            'src/biobert_graph_contrastive/model.py', 'src/biobert_graph_contrastive/objectives.py',
            'scripts/train_model.py', 'scripts/data_preparation.py']}}
    identity_path = output / 'run_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity: raise ValueError('output identity changed; refusing mixed runs')
    write_json(identity_path, identity)
    completed_path = output / 'run_manifest.json'
    if completed_path.exists():
        previous = json.loads(completed_path.read_text())
        if previous.get('complete') is True:
            if previous.get('identity') != identity: raise ValueError('cached completed run identity differs')
            validate_completed_artifacts(output, previous)
            return previous
    mean, std, scaling = fit_standardizer(readouts, metadata, floor=config.get('standardizer_minimum_std', 1e-3))
    np.save(output / 'train_mean.npy', mean); np.save(output / 'train_std.npy', std)
    write_json(output / 'standardization.json', scaling)
    model = AllBrainDiseaseModel(prior, mean, std, num_classes=2).to(device); model.gene_ids = tuple(map(str, genes))
    settings = DiagnosisSettings(**{key: config[key] for key in asdict(DiagnosisSettings())})
    report, groups = optimize_diagnosis(model, readouts, metadata, output, seed=seed, mode=mode,
        device=device, settings=settings, sampler=sampler, progress=progress)
    before_probe = _tensor_digest(model.state_dict())
    probes = frozen_probes(groups, output / 'probes', seed=seed, C=config['probe_C'], max_iter=config['probe_max_iter'])
    if before_probe != _tensor_digest(model.state_dict()): raise RuntimeError('frozen probe changed main model')
    baseline = source_pool_baseline(metadata, seed=seed); write_json(output / 'source_pool_baseline.json', baseline)
    embeddings = output / 'cell_embeddings.npy'
    # A complete cache was hash-validated above. An interrupted export has no
    # trusted inventory, so deterministically recreate it from the selected E2.
    if embeddings.exists(): embeddings.unlink()
    exported = export_cell_embeddings(model, readouts, embeddings, device=device, progress=progress)
    report.update({'schema_version': 1, 'complete': False, 'unit_type': 'donor', 'identity': identity,
        'support': support, 'gpu': gpu, 'standardization': scaling, 'all_cell_embeddings': exported,
        'auxiliary_probes': probes, 'probe_main_model_unchanged': True, 'prepared_manifest': str(prepared_path),
        'frozen_prior_sha256': prepared['prior']['sha256'], 'config_path': str(config_path),
        'same_core_architecture_as_existing_v0': True, 'class_to_index': CLASS_TO_INDEX,
        'all_times_used_for_diagnosis': list(TIMES), 'test_selects_mode_or_seed': False})
    create_run_report(output, report, probes)
    report['complete'] = True; report['completed_UTC'] = datetime.now(timezone.utc).isoformat()
    write_json(output / 'evaluation.json', report)
    report['artifacts'] = {str(path.relative_to(output)): {'sha256': file_sha(path), 'bytes': path.stat().st_size}
        for path in sorted(output.rglob('*')) if path.is_file() and
        path.name not in {'run_manifest.json', 'status.json'} and not path.name.endswith('.partial')}
    write_json(completed_path, report)
    write_json(output / 'status.json', {'stage': 'complete', 'complete': True, 'task': config['task'], 'mode': mode, 'seed': seed})
    return report


def comparison_summary(output, config):
    output = Path(output); records = []; matched = {}; reports = {}
    for mode in config['contrastive_modes']:
        for seed in config['seeds']:
            path = output / mode / f'seed_{seed}' / 'run_manifest.json'
            if not path.exists(): continue
            report = json.loads(path.read_text()); reports[(mode, seed)] = report
            records.append({'mode': mode, 'seed': seed, 'complete': report.get('complete', False),
                'updates_completed': report['updates_completed'], 'best_selected_update': report['best_selected_update'],
                'test_diagnosis_AUROC': report['splits']['test'].get('AUROC'),
                'test_diagnosis_balanced_accuracy': report['splits']['test']['balanced_accuracy'],
                'test_time_macro_AUROC': report['auxiliary_probes']['time_0h_1h_6h']['splits']['test'].get('macro_OVR_AUROC'),
                'test_treatment_AUROC': report['auxiliary_probes']['untreated_vs_treated']['splits']['test'].get('AUROC')})
    for seed in config['seeds']:
        pair = [reports.get((mode, seed)) for mode in MODES]
        if any(x is None for x in pair): continue
        a, b = pair
        checks = {'CE_schedule_identical': a['CE_schedule_sha256'] == b['CE_schedule_sha256'],
            'CL_type_donor_schedule_identical': a['CL_type_donor_schedule_sha256'] == b['CL_type_donor_schedule_sha256'],
            'initial_model_identical': a['initial_model_sha256'] == b['initial_model_sha256'],
            'prior_identical': a['frozen_prior_sha256'] == b['frozen_prior_sha256'],
            'scaler_identical': a['standardization']['scaler_sha256'] == b['standardization']['scaler_sha256'],
            'same_input_and_split': a['identity']['prepared_manifest_sha256'] == b['identity']['prepared_manifest_sha256'],
            'same_runner_and_model_code': a['identity']['runner_sha256'] == b['identity']['runner_sha256'] and
                a['identity']['core_source_sha256'] == b['identity']['core_source_sha256'],
            'same_full_update_budget': a['updates_completed'] == b['updates_completed'] == config['max_updates']}
        matched[str(seed)] = checks
        if not all(checks.values()): raise RuntimeError(f'matched comparison failed for seed{seed}: {checks}')
    complete = len(records) == len(config['seeds']) * len(config['contrastive_modes']) and all(x['complete'] for x in records)
    if complete:
        if len(matched) != len(config['seeds']): raise RuntimeError('complete comparison lacks paired mode checks')
        for (mode, seed), report in reports.items():
            if report['identity']['seed'] != seed or report['identity']['mode'] != mode:
                raise ValueError('comparison run identity differs from its folder')
            if report['identity']['config_sha256'] != file_sha(report['config_path']):
                raise ValueError('completed comparison configuration changed')
            if report['identity']['prepared_manifest_sha256'] != file_sha(report['prepared_manifest']):
                raise ValueError('completed comparison input manifest changed')
            if report['identity']['runner_sha256'] != file_sha(__file__) or any(
                file_sha(HERE / name) != digest for name, digest in report['identity']['core_source_sha256'].items()):
                raise ValueError('completed comparison model/runner source changed')
            validate_completed_artifacts(output / mode / f'seed_{seed}', report)
    result = {'complete': complete, 'task': config['task'], 'runs': records, 'paired_run_checks': matched,
        'test_selects_mode_or_seed': False, 'expected_runs': len(config['seeds']) * len(config['contrastive_modes'])}
    comparison = output; comparison.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(comparison / 'metrics.tsv', sep='\t', index=False)
    if records:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure_dir = comparison / 'figures'; figure_dir.mkdir(exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
        for ax, metric, title in zip(axes, ['test_diagnosis_AUROC', 'test_time_macro_AUROC', 'test_treatment_AUROC'],
            ['Diagnosis AUROC', 'Frozen time macro-AUROC', 'Frozen treatment AUROC']):
            for index, mode in enumerate(MODES):
                values = [row[metric] for row in records if row['mode'] == mode and row[metric] is not None]
                if values: ax.scatter([index] * len(values), values, alpha=.8); ax.plot([index - .15, index + .15], [np.mean(values)] * 2, color='black')
            ax.axhline(.5, color='grey', ls='--', lw=1); ax.set(xticks=[0, 1], xticklabels=['same time', 'pooled time'], ylim=(0, 1), title=title)
        fig.tight_layout(); fig.savefig(figure_dir / 'matched_modes.png', dpi=160); plt.close(fig)
        rows = '\n'.join(f"|{r['mode']}|{r['seed']}|{r['updates_completed']}|{r['best_selected_update']}|{r['test_diagnosis_AUROC']}|{r['test_time_macro_AUROC']}|{r['test_treatment_AUROC']}|" for r in records)
        (comparison / 'report.md').write_text(f'''# v0 · Jubao 아틀라스 진단 분류 · 두 SupCon 조건 비교

최종 decoder는 **0h·1h·6h의 모든 시점에서 SCZ 환자와 대조군을 구분**한다. 진단 CE와 진단 donor SupCon을 사용하며, 비교하는 차이는 대조쌍을 같은 세포 유형 안에서 **같은 시점으로 제한하는가(same_time)**, **시점을 섞는가(pooled_time)**다.

same_time은 batch 전체가 같은 확률로 뽑은 시점 하나를 공유한다. pooled_time은 donor·유형별 bag마다 시점을 같은 확률로 독립 추출하여 서로 다른 시점의 다른 donor도 비교한다. 한 bag에서 시점을 평균하지 않으며, 같은 donor의 여러 시점을 양성쌍으로 만들지 않는다. 두 안에서 데이터·유전자·분할·첫 인코더·seed별 초기값·CE batch 순서·SupCon 유형과 donor 추출 순서·실제 총 update 횟수를 맞추고 검사한다. 두 안 모두 2,000회씩 끝까지 학습하고 validation으로 선택한 checkpoint를 사용한다.

완료 여부: **{complete}**, 총 {result['expected_runs']}개 중 {len(records)}개 실행 결과가 있다. seed 3개는 학습 변동을 확인하며, 독립된 코호트 3개를 뜻하지 않는다. test 결과로 비교안이나 seed를 선택하지 않는다.

|SupCon 조건|Seed|실제 총 update|선택 update|진단 AUROC|시점 macro-AUROC|처리 AUROC|
|---|---:|---:|---:|---:|---:|---:|
{rows}

![두 조건의 평가 지표](figures/matched_modes.png)

각 점은 미리 정한 seed 한 개, 막대는 seed 평균이다. 진단 지표는 donor 대표값으로 평가한다. 시점·처리 지표는 최종 E2 embedding을 고정한 뒤 train에서만 학습한 linear probe 결과다. 이 평가용 loss는 E2나 진단 decoder로 전파되지 않는다. 시점·처리 지표에는 같은 donor가 여러 조건에 나타난다.

동일 donor 및 서로 사람을 공유하는 배양 pool은 하나의 component로 묶어 train·validation·test 중 한 곳에만 배정한다. 세포 수가 많아도 독립 평가 donor·배양 component 수의 한계를 없애지는 못한다. 그림은 기술적 비교이며 사후 유의성 검정을 수행하지 않는다. 각 실행의 시점별 진단, 혼동행렬, cluster bootstrap 가능 여부, source 기준선과 실제 지원 수는 아래 보고서에 정리했다.

''' + '\n'.join(f"- [{mode}, seed{seed}]({mode}/seed_{seed}/report.md)" for mode, seed in reports))
    write_json(output / 'comparison_summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True); parser.add_argument('--prepared'); parser.add_argument('--output')
    parser.add_argument('--mode', choices=[*MODES, 'both'], default='both')
    parser.add_argument('--seed', type=int); parser.add_argument('--all-seeds', action='store_true')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(); config = json.loads(Path(args.config).read_text())
    prepared = args.prepared or config.get('prepared_manifest') or (str(Path(config['prepared_dir']) / 'preparation_manifest.json') if config.get('prepared_dir') else None)
    output = args.output or config.get('output') or config.get('results_dir')
    if not prepared or not output: parser.error('--prepared and --output (or config equivalents) are required')
    if args.seed is not None and args.all_seeds: parser.error('--seed and --all-seeds are mutually exclusive')
    seeds = config['seeds'] if args.all_seeds else [args.seed if args.seed is not None else config['primary_seed']]
    modes = config['contrastive_modes'] if args.mode == 'both' else [args.mode]
    for seed in seeds:
        for mode in modes:
            train_diagnosis(args.config, prepared, Path(output) / mode / f'seed_{seed}', seed, mode,
                device=args.device, progress=lambda item: print(json.dumps(item, default=str), flush=True))
            comparison_summary(output, config)
    print(json.dumps(comparison_summary(output, config), default=str), flush=True)


if __name__ == '__main__': main()
