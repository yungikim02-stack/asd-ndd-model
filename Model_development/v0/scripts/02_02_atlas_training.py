"""Fixed-step v0 training on independent-identity or explicit time holdouts.

The architecture is unchanged. Task labels may vary within a real identity;
contrastive candidates always exclude that identity, including other labels.
No validation/test score chooses a checkpoint: every run uses its final step.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / 'src'))
from all_brain_model import AllBrainDiseaseModel
from data_preparation import load_gene_prior

REQUIRED = ('cell_id', 'dataset_id', 'library_id', 'identity_id', 'identity_kind',
    'donor_id', 'split_group_id', 'target_label', 'cell_type', 'cell_type_source',
    'time_point', 'treatment', 'unit_id', 'supervision_eligible', 'context_id')
UNKNOWN = {'', 'unknown', 'unassigned', 'ambiguous', 'na', 'nan', 'none', '<na>'}
_HASH_CACHE = {}


def _jsonable(value):
    if isinstance(value, dict): return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray): return _jsonable(value.tolist())
    if isinstance(value, np.generic): return _jsonable(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_jsonable(value), sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(_jsonable(value), ensure_ascii=False, indent=2,
        allow_nan=False) + '\n')
    temporary.replace(path)


def _identity(path):
    value = Path(path).stat()
    return {'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns, 'inode': value.st_ino}


def _file_sha(path):
    path = Path(path).resolve(); before = _identity(path)
    key = (str(path), *before.values())
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(4 << 20), b''): h.update(block)
        if _identity(path) != before: raise RuntimeError(f'input changed while hashing: {path}')
        _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


def _code_fingerprints():
    return {name: _file_sha(HERE / name) for name in (
        'scripts/atlas_training.py', 'src/all_brain_model/model.py',
        'src/biobert_graph_contrastive/model.py')}


def _bool(values):
    result = values.map({True: True, False: False, 1: True, 0: False,
        'True': True, 'False': False, 'true': True, 'false': False, '1': True, '0': False})
    if result.isna().any(): raise ValueError('supervision_eligible must be explicit booleans')
    return result.astype(bool)


def _setting(config, name, default, *aliases):
    for key in (name,) + aliases:
        if key in config: return config[key]
    return default


def read_metadata(path, cells):
    header = pd.read_csv(path, sep='\t', nrows=0)
    if not set(REQUIRED) <= set(header):
        raise ValueError(f'canonical metadata lacks {sorted(set(REQUIRED)-set(header))}')
    frame = pd.read_csv(path, sep='\t', usecols=list(REQUIRED),
        dtype={name: str for name in REQUIRED}, keep_default_na=False)
    if len(frame) != cells or frame.cell_id.duplicated().any() or frame.cell_id.eq('').any():
        raise ValueError('metadata must have one unique cell ID per readout in exact prepared order')
    frame['supervision_eligible'] = _bool(frame.supervision_eligible)
    frame['row_index'] = np.arange(cells, dtype=np.int64)
    eligible = frame.loc[frame.supervision_eligible]
    for name in ['identity_id', 'identity_kind', 'split_group_id', 'target_label', 'unit_id']:
        if eligible[name].str.strip().eq('').any(): raise ValueError(f'eligible {name} is missing')
    for name in ['identity_id', 'target_label']:
        if eligible.groupby('unit_id', observed=True)[name].nunique().gt(1).any():
            raise ValueError('each unit_id must identify one actual identity and target label')
    if eligible.groupby('identity_id', observed=True).identity_kind.nunique().gt(1).any():
        raise ValueError('one identity cannot change identity_kind')
    return frame


def select_fold(metadata, fold):
    """Keep all linked identities/captures intact, except authorized time holdout."""
    eligible = metadata.supervision_eligible.to_numpy(dtype=bool)
    temporal = 'train_time_points' in fold or 'test_time_points' in fold
    if temporal:
        train_times = set(map(str, fold.get('train_time_points', [])))
        test_times = set(map(str, fold.get('test_time_points', [])))
        if not train_times or not test_times or train_times & test_times:
            raise ValueError('time holdout needs nonempty disjoint train/test time points')
        available = set(metadata.loc[eligible, 'time_point'])
        if not (train_times | test_times) <= available: raise ValueError('requested time point is absent')
        train = eligible & metadata.time_point.isin(train_times).to_numpy()
        test = eligible & metadata.time_point.isin(test_times).to_numpy()
        for role, mask in [('train', train), ('test', test)]:
            identities = fold.get(role + '_identity_ids')
            if identities is not None: mask &= metadata.identity_id.isin(set(map(str, identities))).to_numpy()
        policy = 'time_holdout_in_observed_line_backgrounds'
    else:
        train_ids = set(map(str, fold.get('train_identity_ids', [])))
        test_ids = set(map(str, fold.get('test_identity_ids', [])))
        if not train_ids or not test_ids or train_ids & test_ids:
            raise ValueError('identity holdout requires nonempty disjoint identity IDs')
        available = set(metadata.loc[eligible, 'identity_id'])
        if not (train_ids | test_ids) <= available: raise ValueError('fold requests an absent eligible identity')
        train = eligible & metadata.identity_id.isin(train_ids).to_numpy()
        test = eligible & metadata.identity_id.isin(test_ids).to_numpy()
        shared = set(metadata.loc[train, 'split_group_id']) & set(metadata.loc[test, 'split_group_id'])
        if shared: raise ValueError('linked capture/participant split groups leak across train and test')
        policy = 'independent_identity_and_linked_capture_holdout'
    if not train.any() or not test.any() or (train & test).any():
        raise ValueError('fold has empty or overlapping train/test cell rows')
    if not temporal and set(metadata.loc[train, 'identity_id']) & set(metadata.loc[test, 'identity_id']):
        raise ValueError('actual identity leakage')
    return train, test, {'policy': policy, 'train_cells': int(train.sum()), 'test_cells': int(test.sum()),
        'train_identity_ids': sorted(set(metadata.loc[train, 'identity_id'])),
        'test_identity_ids': sorted(set(metadata.loc[test, 'identity_id'])),
        'shared_identity_ids': sorted(set(metadata.loc[train, 'identity_id']) & set(metadata.loc[test, 'identity_id'])),
        'identity_kinds': sorted(set(metadata.loc[train | test, 'identity_kind'])),
        'train_time_points': sorted(set(metadata.loc[train, 'time_point'])),
        'test_time_points': sorted(set(metadata.loc[test, 'time_point'])), 'validation_used': False}


def fit_standardizer(readouts, metadata, train_mask, *, minimum_std=1e-3, chunk_rows=8192):
    """Equal identities, equal available target-context groups, equal cells."""
    if minimum_std < 1e-3: raise ValueError('v0 standardizer floor must be >=1e-3')
    part = metadata.loc[train_mask, ['identity_id', 'target_label', 'context_id']].copy()
    if part.empty: raise ValueError('no train cells for standardizer')
    keys = ['identity_id', 'target_label', 'context_id']
    sizes = part.groupby(keys, observed=True, dropna=False).identity_id.transform('size').to_numpy(dtype=float)
    groups = part.drop_duplicates(keys).groupby('identity_id', observed=True).size()
    n_identity = len(groups)
    weights = np.zeros(len(metadata), dtype=np.float64)
    weights[np.flatnonzero(train_mask)] = 1. / (n_identity * part.identity_id.map(groups).to_numpy(dtype=float) * sizes)
    mean = np.zeros(readouts.shape[1], dtype=np.float64); mass = 0.
    for start in range(0, len(readouts), chunk_rows):
        stop = min(len(readouts), start + chunk_rows); w = weights[start:stop]; keep = w > 0
        if keep.any():
            x = np.asarray(readouts[start:stop][keep], dtype=np.float64)
            if not np.isfinite(x).all(): raise ValueError('nonfinite train readouts')
            mean += (x * w[keep, None]).sum(0); mass += w.sum()
    mean /= mass; variance = np.zeros_like(mean)
    for start in range(0, len(readouts), chunk_rows):
        stop = min(len(readouts), start + chunk_rows); w = weights[start:stop]; keep = w > 0
        if keep.any():
            delta = np.asarray(readouts[start:stop][keep], dtype=np.float64) - mean
            variance += (delta * delta * w[keep, None]).sum(0)
    raw_std = np.sqrt(variance / mass); std = np.maximum(raw_std, minimum_std)
    return mean.astype(np.float32), std.astype(np.float32), {
        'fitted_split': 'train', 'fitted_cells': int(train_mask.sum()), 'fitted_identities': n_identity,
        'weighting': 'equal actual identity; equal available target x context group; equal cells',
        'weight_sum': float(mass), 'minimum_std': minimum_std,
        'clamped_dimensions': int((raw_std < minimum_std).sum()), 'test_or_validation_fitted': False,
        'training_identity_ids': sorted(groups.index.astype(str))}


def contrastive_masks(labels, identity_ids, cell_types, contexts):
    labels = torch.as_tensor(labels)
    n = len(labels)
    if labels.ndim != 1 or not torch.isfinite(labels).all() or (labels < 0).any() or not labels.eq(labels.long()).all():
        raise ValueError('contrastive labels must be finite integer class indices')
    def codes(values):
        values = list(map(str, values))
        if len(values) != n or any(not v.strip() for v in values): raise ValueError('missing contrastive identity/context')
        mapping = {v: i for i, v in enumerate(dict.fromkeys(values))}
        return torch.tensor([mapping[v] for v in values], device=labels.device)
    ids, kinds, context = codes(identity_ids), codes(cell_types), codes(contexts)
    candidate = ids[:, None].ne(ids[None, :]) & kinds[:, None].eq(kinds[None, :]) & context[:, None].eq(context[None, :])
    positive = candidate & labels[:, None].eq(labels[None, :])
    negative = candidate & labels[:, None].ne(labels[None, :])
    return {'candidates': candidate, 'positives': positive, 'negatives': negative,
        'valid_anchors': positive.any(1) & negative.any(1)}


def task_supcon_loss(embeddings, labels, identity_ids, cell_types, contexts, *, temperature=.1):
    if temperature <= 0 or not math.isfinite(temperature): raise ValueError('invalid temperature')
    if embeddings.ndim != 2 or not torch.isfinite(embeddings).all() or embeddings.norm(dim=1).eq(0).any():
        raise ValueError('contrastive embeddings must be finite nonzero vectors')
    labels = torch.as_tensor(labels, device=embeddings.device)
    masks = contrastive_masks(labels, identity_ids, cell_types, contexts)
    valid = masks['valid_anchors']
    if len(labels) != len(embeddings) or not valid.any():
        raise ValueError('no valid cross-identity positive and negative contrastive anchors')
    z = F.normalize(embeddings, dim=1); logits = (z[valid] @ z.T) / temperature
    logp = logits - torch.logsumexp(logits.masked_fill(~masks['candidates'][valid], -torch.inf), 1, keepdim=True)
    positives = masks['positives'][valid]
    loss = -(logp.masked_fill(~positives, 0).sum(1) / positives.sum(1)).mean()
    return loss, int(valid.sum().item())


class TaskBagSampler:
    """Class -> real identity -> context, with no fake per-condition donors."""
    def __init__(self, readouts, metadata, train_mask, class_to_index, *, seed,
                 cells_per_bag=32, classification_min_cells=3, contrastive_min_cells=20,
                 donors_per_class=2):
        if min(cells_per_bag, classification_min_cells, contrastive_min_cells, donors_per_class) < 1 or donors_per_class < 2:
            raise ValueError('positive sampling settings and >=2 identities per class required')
        self.readouts = readouts; self.cells_per_bag = int(cells_per_bag)
        self.donors_per_class = int(donors_per_class); self.rng = np.random.default_rng(seed)
        self.groups = {}; self.by_class_identity = {}; self.contrastive = {}
        train = metadata.loc[train_mask].copy(); self.train_identities = set(train.identity_id)
        expected_units = set(zip(train.identity_id, train.target_label)); represented = set()
        for key, group in train.groupby(['identity_id', 'target_label', 'cell_type', 'context_id'], observed=True, sort=True):
            identity, label, kind, context = map(str, key); label_id = class_to_index[label]
            rows = group.row_index.to_numpy(dtype=np.int64)
            if len(rows) >= classification_min_cells:
                self.groups[key] = rows; represented.add((identity, label))
                self.by_class_identity.setdefault(label_id, {}).setdefault(identity, []).append(key)
            if len(rows) >= contrastive_min_cells and kind.lower() not in UNKNOWN and context.lower() not in UNKNOWN:
                self.contrastive.setdefault((kind, context), {}).setdefault(label_id, {})[identity] = rows
        if expected_units - represented: raise ValueError('classification would omit an identity/target without enough group cells')
        if set(self.by_class_identity) != set(class_to_index.values()): raise ValueError('a declared class is absent from training')
        if any(len(v) < self.donors_per_class for v in self.by_class_identity.values()):
            raise ValueError('every training class needs at least two distinct actual identities')
        # A class with one identity still supplies valid negatives to another
        # class with cross-identity positives. Keep it in the denominator;
        # task_supcon_loss excludes only anchors lacking their own positives.
        self.contrastive = {key: labels for key, labels in self.contrastive.items()
            if len(labels) >= 2 and any(len(ids) >= 2 for ids in labels.values())}
        self.strata = sorted(self.contrastive)
        if not self.strata: raise ValueError('no supported contrastive stratum; refusing silent CE-only training')
        self.queues = {label: deque() for label in self.by_class_identity}
        self.seen_identities = set(); self.ce_seen_rows = np.zeros(len(metadata), dtype=bool)
        self.cl_seen_rows = np.zeros(len(metadata), dtype=bool)
        self.manifest = {'sampling': 'equal target -> actual identity -> available context -> sampled cells',
            'train_identities': len(self.train_identities), 'classification_groups': len(self.groups),
            'training_identities_per_class': {str(k): len(v) for k, v in self.by_class_identity.items()},
            'supported_contrastive_strata': len(self.strata), 'same_identity_pairs_excluded_including_different_targets': True,
            'contrastive_support_rule': 'at least two nonempty target classes and one class with >=2 actual identities; unsupported anchors supply negatives but not anchor losses',
            'unknown_cell_types': 'classification only',
            'contrastive_strata': [{'cell_type': key[0], 'context_id': key[1],
                'identities_per_class': {str(k): len(v) for k, v in labels.items()}}
                for key, labels in sorted(self.contrastive.items())]}

    def _draw(self, label):
        selected = []
        while len(selected) < self.donors_per_class:
            if not self.queues[label]:
                self.queues[label].extend(map(str, self.rng.permutation(sorted(self.by_class_identity[label]))))
            identity = self.queues[label].popleft()
            if identity not in selected: selected.append(identity)
        return selected

    def _pack(self, specifications, *, contrastive):
        bags = np.zeros((len(specifications), self.cells_per_bag, self.readouts.shape[1]), dtype=np.float32)
        mask = np.zeros(bags.shape[:2], dtype=bool); labels = []; ids = []; types = []; contexts = []
        for i, (identity, label, kind, context, rows) in enumerate(specifications):
            chosen = self.rng.choice(rows, size=min(len(rows), self.cells_per_bag), replace=False)
            bags[i, :len(chosen)] = self.readouts[chosen]; mask[i, :len(chosen)] = True
            labels.append(label); ids.append(identity); types.append(kind); contexts.append(context)
            (self.cl_seen_rows if contrastive else self.ce_seen_rows)[chosen] = True
        if not contrastive: self.seen_identities.update(ids)
        return {'readouts': torch.from_numpy(bags), 'cell_mask': torch.from_numpy(mask),
            'labels': torch.tensor(labels, dtype=torch.long), 'identity_ids': ids,
            'cell_types': types, 'contexts': contexts}

    def classification_batch(self):
        specs = []
        for label in sorted(self.by_class_identity):
            for identity in self._draw(label):
                keys = self.by_class_identity[label][identity]; key = keys[int(self.rng.integers(len(keys)))]
                specs.append((identity, label, key[2], key[3], self.groups[key]))
        return self._pack(specs, contrastive=False)

    def contrastive_batch(self):
        kind, context = self.strata[int(self.rng.integers(len(self.strata)))]; specs = []
        for label, identities in sorted(self.contrastive[(kind, context)].items()):
            for identity in self.rng.choice(sorted(identities), size=min(self.donors_per_class, len(identities)), replace=False):
                specs.append((str(identity), label, kind, context, identities[identity]))
        return self._pack(specs, contrastive=True)

    def state_dict(self):
        return {'rng': self.rng.bit_generator.state, 'queues': {k: list(v) for k, v in self.queues.items()},
            'seen_identities': sorted(self.seen_identities), 'ce_seen_rows': self.ce_seen_rows,
            'cl_seen_rows': self.cl_seen_rows}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state['rng']; self.queues = {int(k): deque(v) for k, v in state['queues'].items()}
        self.seen_identities = set(state['seen_identities']); self.ce_seen_rows = state['ce_seen_rows']
        self.cl_seen_rows = state['cl_seen_rows']


def _classification_loss(logits, labels):
    values = F.cross_entropy(logits, labels, reduction='none')
    return torch.stack([values[labels.eq(label)].mean() for label in labels.unique()]).mean()


def classification_metrics(predictions, classes):
    if predictions.empty: raise ValueError('empty held-out unit predictions')
    k = len(classes); y = predictions.class_index.to_numpy(dtype=int)
    probs = predictions[[f'probability_{i}' for i in range(k)]].to_numpy(dtype=float)
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(1), 1., atol=1e-5):
        raise ValueError('invalid held-out probabilities')
    weights = 1. / predictions.groupby('identity_id', observed=True).unit_id.transform('size').to_numpy(dtype=float)
    predicted = probs.argmax(1); per_class_auc = {}
    for label, index in classes.items():
        truth = y == index
        per_class_auc[label] = float(roc_auc_score(truth, probs[:, index], sample_weight=weights)) if truth.any() and (~truth).any() else None
    complete = len(np.unique(y)) == k
    auc = per_class_auc[next(label for label, value in classes.items() if value == 1)] if k == 2 else (
        float(np.mean(list(per_class_auc.values()))) if complete and all(v is not None for v in per_class_auc.values()) else None)
    ce_values = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1.))
    class_ce = [np.average(ce_values[y == label], weights=weights[y == label]) for label in np.unique(y)]
    return {'units': len(y), 'identities': int(predictions.identity_id.nunique()),
        'identity_kinds': sorted(set(predictions.identity_kind)), 'unit_definition': 'actual identity x target label',
        'class_to_index': classes, 'class_counts': {label: int((y == index).sum()) for label, index in classes.items()},
        'all_classes_represented': complete, 'AUROC': auc, 'identity_balanced_AUROC': auc,
        'AUROC_definition': 'positive class index1' if k == 2 else 'macro one-vs-rest across every declared class',
        'per_class_identity_balanced_AUROC': per_class_auc,
        'balanced_accuracy': float(balanced_accuracy_score(y, predicted, sample_weight=weights)),
        'macro_F1': float(f1_score(y, predicted, labels=list(range(k)), average='macro', sample_weight=weights, zero_division=0)),
        'macro_class_CE': float(np.mean(class_ce)),
        'confusion_matrix': confusion_matrix(y, predicted, labels=list(range(k))).tolist(),
        'identity_balanced_confusion_matrix': confusion_matrix(y, predicted, labels=list(range(k)), sample_weight=weights).tolist(),
        'metric_weighting': 'equal actual identity, equal target units within identity; not independent cells',
        'AUROC_unavailable_reason': None if auc is not None else 'a required positive or negative target class is absent'}


def _unit_predictions(groups, classes):
    keys = ['unit_id', 'identity_id', 'identity_kind', 'donor_id', 'target_label', 'class_index']
    columns = [f'probability_{i}' for i in range(len(classes))]
    result = groups.groupby(keys, observed=True, dropna=False, sort=True)[columns].mean().reset_index()
    counts = groups.groupby(keys, observed=True, dropna=False, sort=True).agg(cells=('cells', 'sum'), groups=('cells', 'size')).reset_index()
    return result.merge(counts, on=keys, validate='one_to_one')


def evaluate(model, readouts, metadata, test_mask, classes, *, device, cell_chunk=4096):
    frame = metadata.loc[test_mask]; model.eval(); records = []
    keys = ['unit_id', 'identity_id', 'identity_kind', 'donor_id', 'target_label', 'cell_type', 'time_point', 'context_id']
    with torch.no_grad():
        for key, part in frame.groupby(keys, observed=True, dropna=False, sort=True):
            total = torch.zeros(model.disease_dim, device=device); rows = part.row_index.to_numpy(dtype=np.int64)
            for start in range(0, len(rows), cell_chunk):
                x = torch.from_numpy(np.asarray(readouts[rows[start:start+cell_chunk]], dtype=np.float32)).to(device)
                total += model.forward_readout_cells(x)['cell_embedding'].sum(0)
            mean = total / len(rows); probs = torch.softmax(model.diagnosis_decoder(mean.unsqueeze(0)), -1)[0].cpu().numpy()
            record = dict(zip(keys, key)); record.update(class_index=classes[key[4]], cells=len(rows))
            record.update({f'probability_{i}': float(v) for i, v in enumerate(probs)})
            record.update({f'embedding_{i}': float(v) for i, v in enumerate(mean.cpu().numpy())}); records.append(record)
    groups = pd.DataFrame(records)
    if groups.empty: raise ValueError('no test cell groups')
    predictions = _unit_predictions(groups, classes)
    metrics = classification_metrics(predictions, classes)
    metrics['cell_type_metrics'] = {str(kind): classification_metrics(_unit_predictions(part, classes), classes)
        for kind, part in groups.groupby('cell_type', observed=True, sort=True)}
    return predictions, groups, metrics


def _parameter_hash(model, prefix=None):
    h = hashlib.sha256()
    for name, value in sorted(model.named_parameters()):
        if prefix is None or name.startswith(prefix):
            h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _guard_device(device, config):
    if str(device) == 'cpu': return
    if str(device) != 'cuda:0' or int(config.get('physical_gpu', 0)) != 0:
        raise ValueError('atlas training requires physical GPU0')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible != '0':
        result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=uuid', '--format=csv,noheader'],
            check=True, capture_output=True, text=True, timeout=10)
        if visible != result.stdout.strip(): raise ValueError('CUDA_VISIBLE_DEVICES must select physical GPU0')
    if not torch.cuda.is_available(): raise RuntimeError('requested GPU0 unavailable')
    torch.cuda.set_device(0)


def _save_checkpoint(path, value):
    temporary = path.with_name(path.name + '.partial'); torch.save(value, temporary); temporary.replace(path)


def _load_inputs(prepared_manifest, prior_path):
    if isinstance(prepared_manifest, (str, Path)):
        manifest_path = Path(prepared_manifest).resolve(); prepared = json.loads(manifest_path.read_text()); base = manifest_path.parent
    else:
        prepared = dict(prepared_manifest); base = Path(prepared.get('base_path', '.')).resolve()
    if prepared.get('complete') is not True: raise ValueError('prepared manifest is incomplete')
    def resolve(value):
        path = Path(value); return (base / path).resolve() if not path.is_absolute() else path.resolve()
    paths = {'readouts': resolve(prepared['readouts_path']), 'metadata': resolve(prepared['metadata_path']),
        'prior': Path(prior_path).resolve()}
    signatures = {}
    for kind, path in paths.items():
        digest = _file_sha(path); signatures[kind] = {'path': str(path), **_identity(path), 'sha256': digest}
        records = prepared.get('files', {}); expected = None
        for name in [kind, path.name, str(path), str(prepared.get(kind + '_path', ''))]:
            if name in records:
                entry = records[name]; expected = entry.get('sha256') if isinstance(entry, dict) else entry; break
        if expected is not None and expected != digest: raise ValueError(f'prepared {kind} hash mismatch')
    if prepared.get('gene_prior_path') and _file_sha(resolve(prepared['gene_prior_path'])) != signatures['prior']['sha256']:
        raise ValueError('provided frozen prior differs from prepared readout prior')
    readouts = np.load(paths['readouts'], mmap_mode='r', allow_pickle=False)
    if readouts.dtype != np.float32 or readouts.ndim != 2 or readouts.shape != (int(prepared['cells']), int(prepared['readout_dim'])):
        raise ValueError('prepared readout shape/dtype mismatch')
    for start in range(0, len(readouts), 65536):
        if not np.isfinite(readouts[start:start+65536]).all(): raise ValueError('nonfinite readouts')
    metadata = read_metadata(paths['metadata'], len(readouts))
    genes, prior, provenance = load_gene_prior(paths['prior'])
    if prior.shape[1] != readouts.shape[1]: raise ValueError('prior/readout feature dimensions differ')
    return prepared, readouts, metadata, genes, prior, {'prepared_manifest_sha256': _digest(prepared), 'files': signatures}


def _export_embeddings(model, readouts, output, *, device):
    path = output / 'cell_embeddings.npy'; partial = path.with_name(path.name + '.partial')
    values = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=(len(readouts), model.disease_dim))
    model.eval()
    with torch.no_grad():
        for start in range(0, len(readouts), 16384):
            x = torch.from_numpy(np.array(readouts[start:start+16384], dtype=np.float32, copy=True)).to(device)
            values[start:start+len(x)] = model.forward_readout_cells(x)['cell_embedding'].cpu().numpy()
    values.flush(); del values; partial.replace(path)
    return {'path': str(path), 'shape': [len(readouts), model.disease_dim], 'dtype': 'float32',
        'row_order': 'exact prepared metadata/readout order', 'scope': 'one fold-specific E2 coordinate system; do not concatenate different folds'}


def _train_fold(prepared_manifest, prior_path, config, fold, seed, output_dir, device='cuda:0'):
    """Train exactly the fixed budget and evaluate only its final checkpoint."""
    config = dict(config); fold = dict(fold); seed = int(seed); output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    if config.get('target_authorized') is False: raise ValueError('target has not been authorized')
    if config.get('stop_early', False): raise ValueError('atlas CV uses fixed steps without early stopping')
    if 'seeds' in config and seed not in config['seeds']: raise ValueError('seed is not prespecified')
    _guard_device(device, config)
    prepared, readouts, metadata, genes, prior, inputs = _load_inputs(prepared_manifest, prior_path)
    classes = config.get('class_to_index', prepared.get('class_to_index'))
    if classes is None: classes = {label: i for i, label in enumerate(sorted(metadata.loc[metadata.supervision_eligible, 'target_label'].unique()))}
    classes = {str(k): int(v) for k, v in classes.items()}
    if len(classes) < 2 or set(classes.values()) != set(range(len(classes))): raise ValueError('class indices must be contiguous from zero')
    if not set(metadata.loc[metadata.supervision_eligible, 'target_label']) <= set(classes): raise ValueError('eligible target outside declared classes')
    train_mask, test_mask, split_report = select_fold(metadata, fold)
    identity = {'model_name': 'v0', 'code_sha256': _code_fingerprints(),
        'config_sha256': _digest(config), 'fold_sha256': _digest(fold),
        'seed': seed, 'inputs': inputs, 'class_to_index': classes}
    identity_path = output / 'run_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('existing run differs in code/config/fold/seed/input signature')
    _write_json(identity_path, identity)
    complete_path = output / 'run_manifest.json'
    if complete_path.exists():
        completed = json.loads(complete_path.read_text())
        if completed.get('complete') is True:
            for name, expected in completed['outputs_sha256'].items():
                if _file_sha(output / name) != expected: raise ValueError(f'completed output changed: {name}')
            return completed
    max_updates = int(config.get('max_updates', 2000)); checkpoint_every = int(config.get('checkpoint_every', 100))
    if min(max_updates, checkpoint_every) < 1: raise ValueError('positive update/checkpoint budgets required')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(2)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    mean, std, scaling = fit_standardizer(readouts, metadata, train_mask,
        minimum_std=float(config.get('standardizer_minimum_std', 1e-3)))
    model = AllBrainDiseaseModel(prior, mean, std, num_classes=len(classes),
        disease_dim=int(config.get('disease_dim', 128)), projection_dim=int(config.get('projection_dim', 64)),
        dropout=float(config.get('dropout', .1))).to(device); model.gene_ids = tuple(map(str, genes))
    if any(p.requires_grad for p in model.prior.parameters()): raise RuntimeError('E1 is not frozen')
    prior_snapshot = model.prior.gene_embeddings.detach().clone()
    sampler = TaskBagSampler(readouts, metadata, train_mask, classes, seed=seed,
        cells_per_bag=int(config.get('cells_per_bag', 32)),
        classification_min_cells=int(config.get('classification_min_cells', 3)),
        contrastive_min_cells=int(config.get('contrastive_min_cells', 20)),
        donors_per_class=int(config.get('donors_per_class', 2)))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=float(config.get('learning_rate', 1e-4)), weight_decay=.01)
    cl_weight = float(config.get('contrastive_weight', .1)); temperature = float(config.get('temperature', .1))
    if cl_weight <= 0: raise ValueError('the requested full model needs a positive SupCon weight')
    initial_hashes = {prefix: _parameter_hash(model, prefix) for prefix in ['disease_encoder', 'projection', 'diagnosis_decoder']}
    history = []; start_update = 1; checkpoint_path = output / 'checkpoint_last.pt'
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if saved['run_identity'] != identity: raise ValueError('checkpoint input/config/fold signature mismatch')
        model.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer']); sampler.load_state_dict(saved['sampler'])
        torch.set_rng_state(saved['torch_rng'].cpu()); np.random.set_state(saved['numpy_rng']); random.setstate(saved['python_rng'])
        if str(device).startswith('cuda'): torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
        history = saved['history']; initial_hashes = saved['initial_parameter_hashes']; start_update = saved['update'] + 1
        if start_update > max_updates + 1: raise ValueError('checkpoint exceeds fixed update budget')
    if not torch.equal(prior_snapshot, model.prior.gene_embeddings): raise ValueError('checkpoint changed frozen gene prior')
    started = time.monotonic()
    def status(**values):
        _write_json(output / 'status.json', {'model_name': 'v0', 'fold_id': fold.get('id'), 'seed': seed,
            'pid': os.getpid(), 'updated_UTC': datetime.now(timezone.utc).isoformat(),
            'elapsed_seconds': time.monotonic() - started, 'max_updates': max_updates, **values})
    status(stage='task_training', update=start_update-1, complete=False)
    for update in range(start_update, max_updates + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        ce = sampler.classification_batch(); cl = sampler.contrastive_batch()
        ce_out = model.forward_readout_bags(ce['readouts'].to(device), ce['cell_mask'].to(device))
        cl_out = model.forward_readout_bags(cl['readouts'].to(device), cl['cell_mask'].to(device))
        ce_loss = _classification_loss(ce_out['logits'], ce['labels'].to(device))
        cl_loss, anchors = task_supcon_loss(cl_out['contrastive_embedding'], cl['labels'].to(device),
            cl['identity_ids'], cl['cell_types'], cl['contexts'], temperature=temperature)
        loss = ce_loss + cl_weight * cl_loss
        if anchors < 1 or not torch.isfinite(loss): raise RuntimeError('invalid task loss or no actual SupCon anchors')
        loss.backward(); torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.); optimizer.step()
        history.append({'update': update, 'loss': float(loss.detach()), 'classification_loss': float(ce_loss.detach()),
            'contrastive_loss': float(cl_loss.detach()), 'valid_contrastive_anchors': anchors})
        if update % checkpoint_every == 0 or update == max_updates:
            _save_checkpoint(checkpoint_path, {'schema_version': 1, 'run_identity': identity, 'update': update,
                'state_dict': model.state_dict(), 'architecture': model.architecture, 'gene_ids': list(genes),
                'optimizer': optimizer.state_dict(), 'sampler': sampler.state_dict(), 'history': history,
                'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
                'cuda_rng': torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [],
                'initial_parameter_hashes': initial_hashes, 'checkpoint_selection': 'last_fixed_update_no_validation'})
            pd.DataFrame(history).to_csv(output / 'loss_history.tsv', sep='\t', index=False)
            status(stage='task_training', update=update, complete=False, latest_losses=history[-1])
    if len(history) != max_updates or history[-1]['update'] != max_updates: raise RuntimeError('fixed update budget incomplete')
    if not torch.equal(prior_snapshot, model.prior.gene_embeddings): raise RuntimeError('frozen E1 gene vectors changed')
    status(stage='held_out_evaluation', update=max_updates, complete=False)
    predictions, groups, metrics = evaluate(model, readouts, metadata, test_mask, classes, device=device)
    predictions.to_csv(output / 'predictions.tsv', sep='\t', index=False)
    groups.to_csv(output / 'group_predictions.tsv.gz', sep='\t', index=False, compression='gzip')
    metrics.update({'fold': fold, 'split': split_report, 'standardizer': scaling,
        'checkpoint_selection': 'last_fixed_update_no_validation', 'test_used_for_selection': False})
    _write_json(output / 'metrics.json', metrics)
    embeddings = None
    export = config.get('save_all_cell_embeddings_primary_seed_only', False) and seed == int(config.get('primary_seed', seed))
    if export:
        status(stage='cell_embedding_export', update=max_updates, complete=False)
        embeddings = _export_embeddings(model, readouts, output, device=device)
    report = {'schema_version': 1, 'model_name': 'v0', 'complete': True, 'fold_id': fold.get('id'), 'seed': seed,
        'class_to_index': classes, 'updates_completed': max_updates, 'checkpoint_selection': 'last_fixed_update_no_validation',
        'test_used_for_selection': False, 'validation_used': False, 'training_loss': f'class-balanced CE + {cl_weight} cross-identity SupCon',
        'contrastive_weight': cl_weight, 'temperature': temperature,
        'updates_with_valid_contrastive_anchors': sum(v['valid_contrastive_anchors'] > 0 for v in history),
        'updates_with_nonzero_contrastive_loss': sum(abs(v['contrastive_loss']) > 1e-12 for v in history),
        'frozen_E1_unchanged': True, 'parameter_groups_updated': {prefix: _parameter_hash(model, prefix) != digest for prefix, digest in initial_hashes.items()},
        'sampling': sampler.manifest, 'classification_train_identities_all_seen': sampler.seen_identities == sampler.train_identities,
        'classification_identities_seen': sorted(sampler.seen_identities),
        'unique_training_cells_sampled_CE': int(sampler.ce_seen_rows.sum()), 'unique_training_cells_sampled_SupCon': int(sampler.cl_seen_rows.sum()),
        'cell_sampling_note': 'All prepared cells have fixed readouts; fixed-step bag training samples eligible train cells stochastically, not a guarantee every cell is drawn.',
        'split': split_report, 'standardizer': scaling, 'metrics': metrics, 'all_cell_embeddings': embeddings,
        'run_identity': identity, 'completed_UTC': datetime.now(timezone.utc).isoformat()}
    names = ['checkpoint_last.pt', 'loss_history.tsv', 'predictions.tsv', 'group_predictions.tsv.gz', 'metrics.json']
    if embeddings is not None: names.append('cell_embeddings.npy')
    report['outputs_sha256'] = {name: _file_sha(output / name) for name in names}
    _write_json(complete_path, report); status(stage='complete', update=max_updates, complete=True)
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    return report


def train_fold(prepared_manifest, prior_path, config, fold, seed, output_dir, device='cuda:0'):
    """Public guarded entry point; a failure never publishes a complete run."""
    try:
        return _train_fold(prepared_manifest, prior_path, config, fold, seed, output_dir, device)
    except Exception as error:
        path = Path(output_dir) / 'status.json'
        try:
            previous = json.loads(path.read_text()) if path.exists() else {}
            previous.update(stage='failed', complete=False, pid=os.getpid(),
                updated_UTC=datetime.now(timezone.utc).isoformat(), error=f'{type(error).__name__}: {error}')
            _write_json(path, previous)
        except OSError:
            pass
        raise
