#!/usr/bin/env python3
"""Audit fixed-step atlas runs and write separate task reports and figures.

No training, network access, GPU work, or source-file mutations occur here.
Held-out predictions are scored at identity x target level. Repeated KO units
are averaged across held-out times, never counted as extra independent lines.
Only one primary-seed fold supplies each dataset's E2 UMAP coordinates.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import heapq
import importlib.metadata
import json
from pathlib import Path
import pickle
import socket
import sys
import textwrap
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
import torch

METRICS = ('AUROC', 'balanced_accuracy', 'macro_F1', 'macro_class_CE')
REQUIRED_OUTPUTS = {'checkpoint_last.pt', 'loss_history.tsv', 'predictions.tsv',
                    'group_predictions.tsv.gz', 'metrics.json'}
_HASH_CACHE = {}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path):
    path = Path(path).resolve()
    before = path.stat()
    key = (str(path), before.st_size, before.st_mtime_ns, before.st_ino)
    if key not in _HASH_CACHE:
        value = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4 << 20), b''):
                value.update(block)
        after = path.stat()
        if (after.st_size, after.st_mtime_ns, after.st_ino) != key[1:]:
            raise ValueError(f'file changed during report audit: {path}')
        _HASH_CACHE[key] = value.hexdigest()
    return _HASH_CACHE[key]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_table(path):
    return pd.read_csv(path, sep='\t', keep_default_na=False,
        dtype={key: str for key in ['unit_id', 'identity_id', 'identity_kind', 'donor_id',
            'target_label', 'cell_type', 'context_id', 'time_point', 'cell_id']})


def score_predictions(frame, classes):
    """Same identity-balanced metric definition as the task trainer."""
    k = len(classes)
    if frame.empty or frame.unit_id.duplicated().any():
        raise ValueError('score one unique row per identity x target unit')
    y = frame.class_index.to_numpy(dtype=int)
    if not np.isin(y, list(range(k))).all():
        raise ValueError('prediction class index lies outside declared classes')
    probs = frame[[f'probability_{i}' for i in range(k)]].to_numpy(dtype=float)
    if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(1), 1, atol=1e-5):
        raise ValueError('invalid prediction probabilities')
    expected = frame.target_label.map(classes)
    if expected.isna().any() or not np.array_equal(expected.to_numpy(), y):
        raise ValueError('recorded target label and class_index disagree')
    weights = 1 / frame.groupby('identity_id', observed=True).unit_id.transform('size').to_numpy(dtype=float)
    pred = probs.argmax(1)
    per_class = {}
    for label, index in classes.items():
        truth = y == index
        per_class[label] = float(roc_auc_score(truth, probs[:, index], sample_weight=weights)) if truth.any() and (~truth).any() else None
    auc = per_class[next(label for label, i in classes.items() if i == 1)] if k == 2 else (
        float(np.mean(list(per_class.values()))) if all(value is not None for value in per_class.values()) else None)
    ce = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1))
    class_ce = [float(np.average(ce[y == i], weights=weights[y == i])) for i in np.unique(y)]
    return dict(units=len(frame), identities=int(frame.identity_id.nunique()),
        class_counts={label: int((y == index).sum()) for label, index in classes.items()},
        class_to_index=classes, AUROC=auc, per_class_AUROC=per_class,
        balanced_accuracy=float(balanced_accuracy_score(y, pred, sample_weight=weights)),
        macro_F1=float(f1_score(y, pred, labels=list(range(k)), average='macro', sample_weight=weights, zero_division=0)),
        macro_class_CE=float(np.mean(class_ce)),
        identity_balanced_confusion_matrix=confusion_matrix(y, pred, labels=list(range(k)), sample_weight=weights).tolist(),
        confusion_matrix=confusion_matrix(y, pred, labels=list(range(k))).tolist(),
        weighting='equal actual identity; equal target units within identity',
        AUROC_unavailable_reason=None if auc is not None else 'at least one required positive/negative class is absent')


def collapse_oof_predictions(frame, *, temporal=False):
    """Reject accidental OOF duplication; average authorized repeated-time units."""
    if frame.empty:
        raise ValueError('no held-out predictions')
    if frame.duplicated(['fold_id', 'unit_id']).any():
        raise ValueError('duplicate unit within a held-out fold')
    for key in ('identity_id', 'target_label', 'class_index'):
        if frame.groupby('unit_id', observed=True)[key].nunique().gt(1).any():
            raise ValueError('one unit has conflicting identity/target across folds')
    if not temporal and frame.unit_id.duplicated().any():
        raise ValueError('identity OOF unit occurs in multiple folds')
    keys = ['unit_id', 'identity_id', 'identity_kind', 'donor_id', 'target_label', 'class_index']
    probs = [column for column in frame if column.startswith('probability_')]
    result = frame.groupby(keys, observed=True, dropna=False, sort=True)[probs].mean().reset_index()
    counts = frame.groupby('unit_id', observed=True).agg(held_out_folds=('fold_id', 'nunique'))
    return result.merge(counts, left_on='unit_id', right_index=True, validate='one_to_one')


def audit_prior(config):
    folder = Path(config['results_root']) / 'shared_prior'
    manifest = read_json(folder / 'prior_manifest.json')
    if not (manifest.get('complete') is True and manifest.get('pretraining_updates') == 1000
            and manifest.get('first_encoder_frozen_export_verified') is True
            and manifest.get('BioBERT_updated') is False
            and manifest.get('diagnosis_labels_used') is False
            and manifest.get('patient_expression_used') is False):
        raise ValueError('shared BioBERT/MAP-KG prior lacks completed 1000-step diagnosis-free frozen evidence')
    for name, expected in manifest.get('outputs_sha256', {}).items():
        if file_sha(folder / name) != expected:
            raise ValueError(f'shared prior output hash mismatch: {name}')
    if 'frozen_gene_prior.npz' not in manifest.get('outputs_sha256', {}):
        raise ValueError('shared prior does not hash its frozen gene export')
    with np.load(folder / 'frozen_gene_prior.npz', allow_pickle=False) as data:
        vectors = np.asarray(data['embeddings'], dtype=np.float32)
        genes = data['gene_ids'].astype(str).tolist()
    if vectors.shape[0] != len(genes) or not np.isfinite(vectors).all():
        raise ValueError('invalid shared frozen prior')
    return manifest, vectors, file_sha(folder / 'frozen_gene_prior.npz')


def audit_run(folder, config, ds, fold, seed, prior_vectors, prior_hash, prepared):
    manifest = read_json(folder / 'run_manifest.json')
    classes = ds['class_to_index']
    if manifest.get('complete') is not True or manifest.get('fold_id') != fold['id'] or manifest.get('seed') != seed:
        raise ValueError('run is incomplete or fold/seed identity mismatches')
    if manifest.get('class_to_index') != classes or manifest.get('updates_completed') != 2000:
        raise ValueError('run class mapping or actual 2000-update evidence mismatches')
    if manifest.get('frozen_E1_unchanged') is not True or manifest.get('test_used_for_selection') is not False or manifest.get('validation_used') is not False:
        raise ValueError('frozen E1 / held-out evaluation evidence is invalid')
    if manifest.get('checkpoint_selection') != 'last_fixed_update_no_validation':
        raise ValueError('checkpoint was not the fixed final update')
    if not all(manifest.get('parameter_groups_updated', {}).get(key) is True for key in ['disease_encoder', 'projection', 'diagnosis_decoder']):
        raise ValueError('a requested trainable module did not update')
    if manifest.get('classification_train_identities_all_seen') is not True:
        raise ValueError('some training identities were never sampled for CE')
    effective = {**config['globals'], **ds, 'assets': config.get('assets', {})}
    identity = manifest['run_identity']
    if identity.get('config_sha256') != digest(effective) or identity.get('fold_sha256') != digest(fold) or identity.get('seed') != seed:
        raise ValueError('run signature does not match current config/fold/seed')
    if identity['inputs']['files']['prior']['sha256'] != prior_hash or identity['inputs']['prepared_manifest_sha256'] != digest(prepared):
        raise ValueError('run source signatures do not match the current prior/readout manifest')
    hashes = manifest.get('outputs_sha256', {})
    if not REQUIRED_OUTPUTS <= set(hashes):
        raise ValueError('required run output hashes are missing')
    exported = manifest.get('all_cell_embeddings')
    if exported and ('cell_embeddings.npy' not in hashes or
            Path(exported['path']).resolve() != (folder / 'cell_embeddings.npy').resolve()):
        raise ValueError('all-cell embedding export is not this fold/hash-verified output')
    for name, expected in hashes.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or file_sha(folder / name) != expected:
            raise ValueError(f'run output hash mismatch: {name}')
    history = read_table(folder / 'loss_history.tsv')
    if history['update'].tolist() != list(range(1, 2001)) or not np.isfinite(history[['loss', 'classification_loss', 'contrastive_loss']].to_numpy(dtype=float)).all():
        raise ValueError('actual loss history does not contain 2000 finite optimizer updates')
    anchors = int((history.valid_contrastive_anchors > 0).sum())
    nonzero = int((history.contrastive_loss.abs() > 1e-12).sum())
    if anchors != 2000 or manifest.get('updates_with_valid_contrastive_anchors') != anchors or nonzero < 1 or manifest.get('updates_with_nonzero_contrastive_loss') != nonzero:
        raise ValueError('actual supervised-contrastive learning evidence is incomplete')
    weight = float(config['globals'].get('contrastive_weight', .1))
    if not np.allclose(history.loss, history.classification_loss + weight * history.contrastive_loss, atol=2e-6, rtol=1e-5):
        raise ValueError('recorded total loss differs from CE + configured SupCon')
    saved = torch.load(folder / 'checkpoint_last.pt', map_location='cpu', weights_only=False)
    if saved.get('update') != 2000 or saved.get('run_identity') != identity:
        raise ValueError('checkpoint actual update/source signature mismatches the run manifest')
    if [item['update'] for item in saved.get('history', [])] != list(range(1, 2001)):
        raise ValueError('checkpoint optimizer history does not contain every actual update')
    frozen = saved['state_dict']['prior.gene_embeddings'].detach().cpu().numpy()
    if not np.array_equal(frozen, prior_vectors):
        raise ValueError('checkpoint E1 gene vectors differ from the shared frozen prior')
    del saved, frozen
    predictions = read_table(folder / 'predictions.tsv')
    if predictions.unit_id.duplicated().any():
        raise ValueError('run has duplicated evaluation units')
    predictions['fold_id'] = fold['id']
    metrics = score_predictions(predictions, classes)
    declared = read_json(folder / 'metrics.json')
    for key in METRICS:
        a, b = metrics[key], declared.get(key)
        if (a is None) != (b is None) or a is not None and not np.isclose(a, b, atol=1e-8, rtol=1e-7):
            raise ValueError(f'predictions and stored metrics disagree: {key}')
    return dict(folder=folder, manifest=manifest, history=history, predictions=predictions, metrics=metrics)


def collect_dataset(config, ds, prior_vectors, prior_hash):
    result = dict(key=ds['key'], task=ds['task'], complete=False, failures=[], runs=[], seed_metrics={},
                  cell_type_metrics=[], folds=[], expected_runs=None, preparation={}, prepared={})
    try:
        result['preparation'] = read_json(Path(ds['prepared_data_dir']) / 'dataset_manifest.json')
        if result['preparation'].get('complete') is not True:
            raise ValueError('dataset common-QC preparation is incomplete')
        prepared = read_json(Path(ds['results_dir']) / 'prepared/preparation_manifest.json')
        result['prepared'] = prepared
        if prepared.get('complete') is not True:
            raise ValueError('cell readouts are incomplete')
        for item in prepared.get('files', {}).values():
            if file_sha(item['path']) != item['sha256']:
                raise ValueError('prepared cell readout/metadata hash mismatch')
        folded = read_json(Path(ds['results_dir']) / 'folds.json')
        if folded.get('complete') is not True or folded.get('class_names') != ds['class_names']:
            raise ValueError('prespecified folds/class mapping are incomplete or changed')
        if folded.get('metadata_sha256') != file_sha(prepared['metadata_path']):
            raise ValueError('fold assignment belongs to different cell metadata')
        result['folds'] = folded['folds']
        if not result['folds'] or len({fold['id'] for fold in result['folds']}) != len(result['folds']):
            raise ValueError('missing or duplicated fold IDs')
        result['expected_runs'] = len(result['folds']) * len(config['globals']['seeds'])
    except (OSError, ValueError, KeyError, TypeError) as error:
        result['failures'].append(f'입력/QC/fold 확인 실패: {error}')
        return result
    for seed in config['globals']['seeds']:
        seed_runs = []
        for fold in result['folds']:
            folder = Path(ds['results_dir']) / fold['id'] / f'seed_{seed}'
            try:
                if prior_vectors is None:
                    raise ValueError('shared prior could not be validated')
                run = audit_run(folder, config, ds, fold, int(seed), prior_vectors, prior_hash, prepared)
                result['runs'].append(run); seed_runs.append(run)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
                result['failures'].append(f"{fold['id']}/seed_{seed}: {error}")
        if len(seed_runs) != len(result['folds']):
            continue
        try:
            temporal = ds['split_method'] == 'leave_one_time_out'
            combined = pd.concat([run['predictions'] for run in seed_runs], ignore_index=True)
            units = collapse_oof_predictions(combined, temporal=temporal)
            summary = score_predictions(units, ds['class_to_index'])
            summary.update(seed=int(seed), fold_count=len(seed_runs),
                           held_out_unit_rows=len(combined), OOF_unit_averaging='mean held-out-time probabilities' if temporal else 'each unit held out once')
            result['seed_metrics'][str(seed)] = summary
            if int(seed) == int(config['globals']['primary_seed']):
                result['primary_units'] = units
                groups = []
                for run in seed_runs:
                    frame = read_table(run['folder'] / 'group_predictions.tsv.gz')
                    frame['fold_id'] = run['manifest']['fold_id']; groups.append(frame)
                group_frame = pd.concat(groups, ignore_index=True)
                for kind, part in group_frame.groupby('cell_type', observed=True, sort=True):
                    keys = ['fold_id', 'unit_id', 'identity_id', 'identity_kind', 'donor_id', 'target_label', 'class_index']
                    columns = [f'probability_{i}' for i in range(len(ds['class_names']))]
                    collapsed = part.groupby(keys, observed=True, dropna=False)[columns].mean().reset_index()
                    values = score_predictions(collapse_oof_predictions(collapsed, temporal=temporal), ds['class_to_index'])
                    result['cell_type_metrics'].append(dict(cell_type=str(kind), **values))
        except (OSError, ValueError, KeyError, TypeError) as error:
            result['failures'].append(f'seed_{seed} OOF 집계 실패: {error}')
    result['complete'] = not result['failures'] and len(result['seed_metrics']) == len(config['globals']['seeds'])
    return result


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def summary_figures(config, results, figures):
    n = len(results)
    primary = str(config['globals']['primary_seed'])
    paths = []
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.3), squeeze=False)
    for ax, ds, result in zip(axes[0], config['datasets'], results):
        metric = result['seed_metrics'].get(primary)
        ax.set_title(ds['key'])
        if metric is None:
            ax.text(.5, .5, 'Incomplete held-out predictions', transform=ax.transAxes, ha='center'); ax.axis('off'); continue
        matrix = np.asarray(metric['identity_balanced_confusion_matrix'])
        ax.imshow(matrix, cmap='Blues', vmin=0)
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=8)
        labels = ds['class_names']
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
               yticklabels=labels, xlabel='Predicted target', ylabel='Recorded target')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
        plt.setp(ax.get_yticklabels(), fontsize=8)
    paths.append(figures / 'fig01_identity_balanced_confusion.png'); save_figure(fig, paths[-1])
    fig, axes = plt.subplots(n, 2, figsize=(12, max(3, 2.8 * n)), squeeze=False)
    colors = plt.get_cmap('tab10')
    for row, (ds, result) in enumerate(zip(config['datasets'], results)):
        for run in result['runs']:
            seed = run['manifest']['seed']; color = colors(config['globals']['seeds'].index(seed))
            for col, metric in enumerate(['classification_loss', 'contrastive_loss']):
                history = run['history']
                axes[row, col].plot(history['update'], history[metric], color=color,
                    alpha=.65 if str(seed) == primary else .3, lw=.7)
        for col, name in enumerate(['CE (unweighted)', 'SupCon (before loss weight)']):
            axes[row, col].set(title=f"{ds['key']} | {name}", xlabel='Actual optimizer update', ylabel='Training loss')
            if not result['runs']:
                axes[row, col].text(.5, .5, 'No verified completed runs', transform=axes[row, col].transAxes, ha='center')
    paths.append(figures / 'fig02_actual_CE_SupCon_losses.png'); save_figure(fig, paths[-1])
    fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.7), squeeze=False)
    for ax, ds, result in zip(axes[0], config['datasets'], results):
        for index, seed in enumerate(config['globals']['seeds']):
            value = result['seed_metrics'].get(str(seed), {}).get('AUROC')
            if value is not None:
                ax.scatter(index, value, marker='D' if str(seed) == primary else 'o', color=colors(index), s=55)
        ax.axhline(.5, color='grey', ls='--', lw=.7)
        ax.set(title=ds['key'], xticks=range(len(config['globals']['seeds'])),
               xticklabels=config['globals']['seeds'], ylim=(0, 1.02), ylabel='Held-out identity-balanced AUROC')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    paths.append(figures / 'fig03_OOF_AUROC_prespecified_seeds.png'); save_figure(fig, paths[-1])
    return paths


def balanced_sample(metadata_path, seed, maximum=3000):
    """Two streaming passes; balanced target x type quotas, <=maximum rows in RAM."""
    counts = Counter()
    columns = pd.read_csv(metadata_path, sep='\t', nrows=0).columns.tolist()
    wanted = [key for key in ['cell_id', 'identity_id', 'target_label', 'cell_type', 'time_point',
              'supervision_eligible'] if key in columns]
    for chunk in pd.read_csv(metadata_path, sep='\t', usecols=['target_label', 'cell_type'], dtype=str,
                             keep_default_na=False, chunksize=100000):
        counts.update(zip(chunk.target_label, chunk.cell_type))
    quotas = {key: 0 for key in sorted(counts)}
    left = min(maximum, sum(counts.values()))
    while left:
        for key in quotas:
            if quotas[key] < counts[key]:
                quotas[key] += 1; left -= 1
                if not left: break
    heaps = {key: [] for key in quotas}; offset = 0
    for chunk in pd.read_csv(metadata_path, sep='\t', usecols=wanted, dtype=str,
                             keep_default_na=False, chunksize=100000):
        for local, record in enumerate(chunk.to_dict('records')):
            key = (record['target_label'], record['cell_type']); quota = quotas[key]
            if not quota: continue
            index = offset + local
            priority = int.from_bytes(hashlib.sha256(f"{seed}\0{record.get('cell_id', index)}".encode()).digest()[:8], 'big')
            entry = (-priority, index, record)
            if len(heaps[key]) < quota:
                heapq.heappush(heaps[key], entry)
            elif priority < -heaps[key][0][0]:
                heapq.heapreplace(heaps[key], entry)
        offset += len(chunk)
    rows = [dict(row_index=index, **record) for heap in heaps.values() for _, index, record in heap]
    return pd.DataFrame(rows).sort_values('row_index').reset_index(drop=True), offset


def umap_coordinates(values, seed):
    import umap
    if len(values) < 4 or not np.isfinite(values).all():
        raise ValueError('UMAP requires at least four finite sampled cell vectors')
    return umap.UMAP(n_neighbors=min(15, len(values) - 1), min_dist=.3, metric='cosine',
                     n_components=2, random_state=int(seed), n_jobs=1, init='random').fit_transform(values)


def _embedding_panel_figure(sample, coords, dataset_key):
    """Plot unchanged coordinates with one shared legend per annotation.

    Legends have a dedicated column, not an anchor outside each scatter axis.
    Their height accounts for wrapped text and every category, so long cell
    type lists do not cover plots or duplicate across the E1/E2 rows.
    """
    columns = ['target_label', 'cell_type']
    labels = {column: sorted(sample[column].unique()) for column in columns}
    cell_columns = 1 if len(labels['cell_type']) <= 22 else 2 if len(labels['cell_type']) <= 90 else 3
    legend_columns = {'target_label': 1, 'cell_type': cell_columns}
    font_size = 7.5 if len(labels['cell_type']) > 40 else 8.
    wrapped = {column: [textwrap.fill(str(label), width=30, break_long_words=False,
        break_on_hyphens=False) for label in labels[column]] for column in columns}

    def legend_size(column):
        groups = np.array_split(np.arange(len(wrapped[column])), legend_columns[column])
        heights = [sum(1.2 * (wrapped[column][i].count('\n') + 1) + .45 for i in group)
                   for group in groups]
        width = sum(max((len(line) for i in group for line in wrapped[column][i].split('\n')),
                        default=1) * font_size * .6 / 72 + .6 for group in groups)
        return (max(heights, default=1) + 3) * font_size / 72, width

    target_height, target_width = legend_size('target_label')
    cell_height, cell_width = legend_size('cell_type')
    legend_width = max(target_width, cell_width) * 1.15 + .4
    fig = plt.figure(figsize=(11.5 + legend_width, max(9.5, target_height + cell_height + 1.3)))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, legend_width / 4.8])
    axes = [[fig.add_subplot(grid[row, col]) for col in range(2)] for row in range(2)]
    handles = {}
    for row, (name, coordinate) in enumerate(zip(['Frozen E1 cell readout', 'Task-trained E2'], coords)):
        for col, column in enumerate(columns):
            ax = axes[row][col]
            for j, label in enumerate(labels[column]):
                mask = sample[column].eq(label)
                ax.scatter(coordinate[mask, 0], coordinate[mask, 1], s=5, alpha=.6,
                           label=str(label), color=plt.get_cmap('tab20')(j % 20), rasterized=True)
            ax.set(title=f"{dataset_key} | {name}\n{column.replace('_', ' ')}",
                   xlabel='UMAP1', ylabel='UMAP2')
            ax.title.set_fontsize(11)
            ax.set_gid(f'UMAP_panel_{row}_{col}')
            if row == 0:
                handles[column] = ax.get_legend_handles_labels()[0]
    legend_grid = grid[:, 2].subgridspec(2, 1,
        height_ratios=[max(.7, target_height), max(1., cell_height)], hspace=.08)
    for row, column in enumerate(columns):
        area = fig.add_subplot(legend_grid[row, 0]); area.set_axis_off()
        area.set_gid(f'{column}_legend_area')
        legend = area.legend(handles[column], wrapped[column], loc='upper left',
            title=f"{column.replace('_', ' ').title()} (both rows)",
            ncol=legend_columns[column], fontsize=font_size, title_fontsize=9,
            markerscale=2, borderaxespad=0, frameon=False,
            labelspacing=.45, columnspacing=1.1, handletextpad=.5)
        legend.set_gid(f'{column}_shared_legend')
        legend.set_clip_on(False)
    return fig


def embedding_figure(config, ds, result, figures, tables):
    primary = int(config['globals']['primary_seed'])
    first_fold = result['folds'][0]['id']
    run = next((run for run in result['runs'] if run['manifest']['seed'] == primary and run['manifest']['fold_id'] == first_fold), None)
    if run is None or not run['manifest'].get('all_cell_embeddings'):
        raise ValueError('primary-seed first-fold all-cell embedding export is unavailable')
    prepared = result['prepared']
    sample, cells = balanced_sample(prepared['metadata_path'], primary)
    if cells != int(prepared['cells']):
        raise ValueError('UMAP metadata row count does not match prepared readouts')
    e1 = np.load(prepared['readouts_path'], mmap_mode='r', allow_pickle=False)
    e2 = np.load(run['manifest']['all_cell_embeddings']['path'], mmap_mode='r', allow_pickle=False)
    if e1.shape[0] != cells or e2.shape[0] != cells:
        raise ValueError('UMAP E1/E2 row alignment differs from metadata')
    index = sample.row_index.to_numpy(dtype=np.int64)
    coords = [umap_coordinates(np.asarray(values[index], dtype=np.float32), primary) for values in (e1, e2)]
    fold = result['folds'][0]
    eligible = sample.supervision_eligible.astype(str).str.lower().isin(['true', '1']) if 'supervision_eligible' in sample else np.ones(len(sample), bool)
    test = sample.time_point.isin(fold['test_time_points']) if 'test_time_points' in fold else sample.identity_id.isin(fold['test_identity_ids'])
    sample['fold_role'] = np.where(eligible, np.where(test, 'held_out', 'train'), 'not_supervised')
    for name, coordinate in zip(('E1', 'E2'), coords):
        sample[f'{name}_UMAP1'] = coordinate[:, 0]; sample[f'{name}_UMAP2'] = coordinate[:, 1]
    sample.to_csv(tables / f"{ds['key']}_fold0_UMAP_sample.tsv.gz", sep='\t', index=False, compression='gzip')
    fig = _embedding_panel_figure(sample, coords, ds['key'])
    target = figures / f"fig04_{ds['key']}_fold0_E1_E2_UMAP.png"
    save_figure(fig, target)
    return dict(path=str(target), fold=first_fold, seed=primary, displayed_cells=len(sample),
                input_cells=cells, sampling='deterministic balanced target x cell_type, max3000',
                different_folds_combined=False, axes_fitted_separately=True)


def value(value):
    return 'NA' if value is None else f'{value:.3f}' if isinstance(value, (float, np.floating)) else str(value)


def preparation_counts(result):
    record = result['preparation']
    raw = record.get('source_input_cells', record.get('input_cells', record.get('raw_cells')))
    kept = record.get('QC_pass_cells', record.get('cells', record.get('kept_cells', record.get('shape', [None])[0])))
    captures = record.get('captures', [])
    if isinstance(captures, list) and captures and isinstance(captures[0], dict):
        summaries = [item.get('QC_summary', {}) for item in captures]
        if raw is None and all('input_cells' in item for item in summaries):
            raw = sum(item['input_cells'] for item in summaries)
        if kept is None and all('kept_cells' in item for item in summaries):
            kept = sum(item['kept_cells'] for item in summaries)
    return raw, kept


def prior_coverage_rows(manifest):
    """Render only measured coverage keys present in this prior's manifest."""
    nodes, graph = manifest.get('nodes', {}), manifest.get('graph', {})
    rows = [
        ('gene_nodes', '전체 유전자 노드', manifest.get('gene_count', nodes.get('genes', graph.get('node_count')))),
        ('functional_description_nodes', '기능·문헌 설명이 있는 노드', nodes.get('functional_description_genes')),
        ('identifier_only_nodes', '이름/ID만 인코딩한 노드', nodes.get('identifier_only_genes')),
        ('connected_nodes', '다른 유전자와 연결된 노드', graph.get('connected_genes')),
        ('isolated_nodes', '고립 노드', graph.get('isolated_genes')),
        ('undirected_edges', '고유 무방향 edge', graph.get('canonical_undirected_edges')),
        ('functional_connected_nodes', '기능 설명 있음 · 연결 있음', graph.get('functional_description_and_connected_genes')),
        ('identifier_connected_nodes', '이름/ID만 있음 · 연결 있음', graph.get('identifier_only_and_connected_genes')),
        ('functional_isolated_nodes', '기능 설명 있음 · 고립', graph.get('functional_description_and_isolated_genes')),
        ('identifier_isolated_nodes', '이름/ID만 있음 · 고립', graph.get('identifier_only_and_isolated_genes')),
    ]
    return [dict(metric=key, label=label, count=count) for key, label, count in rows
            if type(count) is int and count >= 0]


def write_report(config_path):
    config_path = Path(config_path).resolve(); config = read_json(config_path)
    output = Path(config['report_root']); output.mkdir(parents=True, exist_ok=True)
    figures = output / 'figures'; figures.mkdir(exist_ok=True)
    tables = output / 'tables'; tables.mkdir(exist_ok=True)
    failures = []
    try:
        prior_manifest, prior_vectors, prior_hash = audit_prior(config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        prior_manifest, prior_vectors, prior_hash = {}, None, None
        failures.append(f'공유 prior 확인 실패: {error}')
    coverage = prior_coverage_rows(prior_manifest)
    if int(config['globals'].get('max_updates', 2000)) != 2000:
        failures.append('설정의 학습 횟수가 사전 고정한 2000 updates와 다름')
    results = [collect_dataset(config, ds, prior_vectors, prior_hash) for ds in config['datasets']]
    paths = summary_figures(config, results, figures)
    umaps = {}
    seed_rows, fold_rows, cell_rows, audit_rows, qc_rows = [], [], [], [], []
    for ds, result in zip(config['datasets'], results):
        for seed in config['globals']['seeds']:
            metric = result['seed_metrics'].get(str(seed), {})
            seed_rows.append(dict(dataset=ds['key'], task=ds['task'], seed=seed,
                primary=seed == config['globals']['primary_seed'], seed_complete=bool(metric),
                units=metric.get('units'), identities=metric.get('identities'),
                **{key: metric.get(key) for key in METRICS}))
        for run in result['runs']:
            manifest = run['manifest']
            fold_rows.append(dict(dataset=ds['key'], fold=manifest['fold_id'], seed=manifest['seed'], **run['metrics']))
            audit_rows.append(dict(dataset=ds['key'], fold=manifest['fold_id'], seed=manifest['seed'],
                updates=manifest['updates_completed'], frozen_E1_unchanged=True,
                CE_train_cells_seen=manifest.get('unique_training_cells_sampled_CE'),
                SupCon_train_cells_seen=manifest.get('unique_training_cells_sampled_SupCon'),
                actual_SupCon_updates=manifest['updates_with_valid_contrastive_anchors']))
        cell_rows.extend(dict(dataset=ds['key'], **item) for item in result['cell_type_metrics'])
        for capture in result['preparation'].get('captures', []):
            if isinstance(capture, dict):
                qc_rows.append({**capture.get('QC_summary', {}), 'dataset': ds['key'],
                                'library_id': capture.get('library_id')})
        if 'primary_units' in result:
            result['primary_units'].to_csv(tables / f"{ds['key']}_primary_OOF_units.tsv", sep='\t', index=False)
        if result['runs']:
            try:
                umaps[ds['key']] = embedding_figure(config, ds, result, figures, tables)
                paths.append(Path(umaps[ds['key']]['path']))
            except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
                result['failures'].append(f'필수 E1/E2 UMAP 생성 실패: {error}')
                result['complete'] = False
        if result['failures']:
            failures.extend(f"{ds['key']}: {message}" for message in result['failures'])
    pd.DataFrame(seed_rows).to_csv(tables / 'OOF_seed_metrics.tsv', sep='\t', index=False)
    pd.DataFrame(fold_rows).to_csv(tables / 'held_out_fold_metrics.tsv', sep='\t', index=False)
    pd.DataFrame(cell_rows).to_csv(tables / 'primary_cell_type_metrics.tsv', sep='\t', index=False)
    pd.DataFrame(audit_rows).to_csv(tables / 'actual_training_audit.tsv', sep='\t', index=False)
    pd.DataFrame(qc_rows).to_csv(tables / 'capture_QC_summary.tsv', sep='\t', index=False)
    complete = not failures and all(result['complete'] for result in results)
    lines = ['# v0 · 5개 RNA 아틀라스 결과 보고서', '',
        f"작성: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='minutes')} (KST) · 학습 서버", '',
        f"**상태: {'완료' if complete else '미완료 또는 확인 실패'}**. 검증된 학습 {sum(len(r['runs']) for r in results)}개. "
        '미완료 실행은 최종 성능 표에서 제외하고 아래에 이유를 표시했다.', '',
        '## 1. 분석 목적과 파이프라인', '',
        '같은 v0 구조를 다섯 자료의 사전 지정 과제에 각각 학습했다. SCZ 두 자료는 진단, NDD는 정상과 NDD 4종의 5분류, '
        'Jerber는 D52 처리 여부, Duan KO는 WT와 3개 KO를 분류한다. 과제·분할·표본 수가 다르므로 자료 사이의 점수를 모델 순위로 해석하지 않는다.', '',
        '유전자 설명 → 고정 BioBERT → MAP-KG 유전자 GNN 1,000 updates → E1 고정 → '
        '전체 유전자의 log1p(CP10K) 발현 가중 세포 readout → train에서만 표준화 → E2·projection·분류기 → CE + 0.1×SupCon, 2,000 updates.', '',
        'E2는 정답 라벨을 사용해 분류와 대조학습을 수행했다. 관찰된 축은 supervised task axis이며 자발적인 질환 검출이나 원인 기전을 입증하지 않는다. '
        '이번 실행에는 텍스트 제거·그래프 제거·연결 순열 대조가 포함되지 않아, 성능만으로 word vector나 GNN 각각의 기여를 분리해 주장할 수 없다. '
        '모든 QC 통과 세포를 readout·전체 세포 추론 대상으로 사용한다. 고정 횟수의 bag 학습은 적격 train 세포를 확률적으로 뽑으며 모든 train 세포가 실제 배치에 등장한다는 보장은 없다. '
        'UMAP의 최대 3,000세포 제한은 표시용이며 학습 입력을 줄인 것이 아니다.', '',
        '### 유전자 prior의 설명·그래프 범위', '',
        '| 항목 | 실제 수 |', '| --- | ---: |',
        *[f"| {item['label']} | {item['count']:,} |" for item in coverage], '',
        '수치는 완료된 `shared_prior/prior_manifest.json`의 `nodes`·`graph`에서 읽었다. 모든 노드에 기능·문헌 설명이 있는 것은 아니다. '
        '설명이 없는 유전자는 이름/ID를 인코딩하며 기능 설명을 새로 만들어 넣지 않는다. '
        '확인된 edge가 없는 고립 노드도 제거하지 않고, 확보된 설명(없으면 이름/ID) 벡터와 GNN의 자기변환으로 유지한다.', '',
        f"사전 지정 primary seed는 **{config['globals']['primary_seed']}**다. 나머지 seed는 학습 변동성을 보여주며 test 점수로 최선 seed를 고르지 않는다. "
        '마지막 2,000번째 checkpoint만 평가하며 검증·평가 성능으로 checkpoint를 선택하지 않는다.', '',
        '## 2. 입력과 공통 QC', '',
        '| 자료 | 과제 | 원 입력 세포 | QC 후 세포 | fold | 검증 완료 학습 / 예정 |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for ds, result in zip(config['datasets'], results):
        raw, kept = preparation_counts(result)
        lines.append(f"| {ds['key']} | {ds['task']} | {value(raw)} | {value(kept)} | {len(result['folds']) or '미확정'} | {len(result['runs'])} / {result['expected_runs'] or '미확정'} |")
    lines += ['', '| 자료 | Capture | 전체 identity | QC 직후 지도학습 후보 identity | QC 직후 지도학습 후보 unit | 미토 QC 미적용 capture |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for ds, result in zip(config['datasets'], results):
        prepared_record = result['preparation']
        captures = prepared_record.get('captures', [])
        not_applied = sum(item.get('QC_summary', {}).get('mito_qc_applied') is False for item in captures if isinstance(item, dict))
        lines.append(f"| {ds['key']} | {value(prepared_record.get('capture_count'))} | {value(prepared_record.get('identity_count'))} | "
            f"{value(prepared_record.get('supervised_identity_count'))} | {value(prepared_record.get('unit_count'))} | {not_applied if captures else 'NA'} |")
    qc = config['globals'].get('qc', {})
    lines += ['', f"기존 HJL QC를 변경 없이 적용했다: 검출 유전자≥{qc.get('minimum_genes', 500)}, UMI≥{qc.get('minimum_umi', 800)}, "
        f"미토 비율≤{qc.get('maximum_mito_percent', 5)}%, library별 log10(UMI) 중앙값+4×보정 MAD 상한, "
        f"Scrublet score>{qc.get('doublet_threshold', .3)} 제거, 최종 {qc.get('minimum_cells_per_library', 300)}세포 미만 capture 제외. "
        '미토 유전자가 충분하지 않은 자료는 미평가로 기록하며 0% 또는 통과로 바꾸지 않는다. Scrublet 실패는 검증된 singlet으로 처리하지 않는다. '
        '원래 공개 자료에 이미 적용된 필터는 되돌릴 수 없으므로 여기의 원 입력은 제공된 RNA count의 입력 수다.', '',
        f"분류 학습에는 기존 고정 기준인 context별 최소 {config['globals'].get('classification_min_cells', 3)}세포를 적용했다. "
        '어느 context에서도 이 기준을 만족하지 못하는 identity×target unit은 readout-only로 전환했다. '
        '위 표는 이 기준 적용 전 QC 직후 후보 수이며, 실제 평가 identity·unit 수는 아래 OOF 표를 따른다. '
        '이 기준으로 전환된 세포도 전체 readout·추론에서 제거하지 않았다.', '',
        *[f"- {ds['key']}: 최소 context 세포 수 미달로 지도학습에서 제외한 후보 unit "
          f"{len(result['prepared'].get('small_classification_units_not_supervised', []))}개."
          for ds, result in zip(config['datasets'], results)], '',
        '각 capture의 실제 입력·보존·doublet·탈락 사유와 미토 평가 여부는 `tables/capture_QC_summary.tsv`에 원 QC summary를 보존했다. '
        '세부 세포별 판정은 입력 준비 폴더의 `captures/<library_id>/all_cell_qc.tsv.gz`에서 확인한다.', '',
        '## 3. 평가 단위와 지표', '',
        '세포별 예측을 독립 반복으로 세지 않는다. 같은 identity×target 안에서 cell type·context별 예측 확률을 평균한 unit 예측을 사용한다. '
        '지표 가중치는 identity마다 같고, 한 identity 안의 여러 target unit도 균등하다. Binary AUROC는 class index 1, 다중 분류 AUROC는 사전 지정 모든 class의 one-vs-rest 평균이다. '
        '함께 보고하는 balanced accuracy, macro F1, macro class CE도 같은 identity 가중치를 사용한다. 필요한 양성·음성 class가 없으면 AUROC는 NA다.', '',
        '**KO:** 같은 두 line의 identity×target unit이 held-out time별로 반복된다. 각 fold의 평가는 별도로 저장하고, 주 OOF 표는 같은 unit의 시간별 확률을 평균한 뒤 계산한다. '
        '세 시간을 서로 다른 donor로 세지 않으며 새 line 일반화로 주장하지 않는다. '
        '**Jerber:** 함께 배양된 line들의 연결 component를 통째로 hold out한다. 실제 component 수와 fold 수를 따른다. '
        '**NDD:** sample ID가 서로 독립인 사람이라는 근거는 확인되지 않았다. '
        '**SCZ:** 세포 유형은 허용된 RNA marker 기반의 넓은 주석이며 저자 주석과 다르다. '
        '독립 identity나 component가 적은 자료에서는 높은 점수도 표본 불확실성을 해소하지 못하며, 여러 세포가 이를 대체하지 않는다.', '',
        '## 4. Primary seed의 held-out 결과', '',
        '![Identity-balanced confusion matrices](figures/fig01_identity_balanced_confusion.png)', '',
        '행은 기록된 표적, 열은 예측 표적이다. 값은 identity 가중 confusion이며 세포 수가 아니다. KO는 시간별 평균 후 unique unit을 사용했다. '
        '미완료 자료의 패널은 비워 둔다.', '',
        '![Actual CE and SupCon learning curves](figures/fig02_actual_CE_SupCon_losses.png)', '',
        '각 선은 실제 loss_history의 한 fold·seed 학습이다. 왼쪽은 CE, 오른쪽은 0.1 가중치를 곱하기 전 SupCon이다. '
        '진한 선은 primary seed이며 loss 감소 자체가 held-out 일반화를 보장하지 않는다.', '',
        '![OOF AUROC across prespecified seeds](figures/fig03_OOF_AUROC_prespecified_seeds.png)', '',
        '마름모는 사전 지정 primary seed, 원은 다른 seed다. 점들의 범위는 학습 변동성이며 신뢰구간이 아니다. 0.5 점선은 AUROC의 기준값이다. '
        '자료마다 과제가 달라 패널 사이의 높이를 모델 순위로 비교하지 않는다.', '',
        '| 자료 | Seed | Primary | Unique units | Identities | AUROC | Balanced accuracy | Macro F1 | Macro class CE |',
        '| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in seed_rows:
        lines.append(f"| {row['dataset']} | {row['seed']} | {'✓' if row['primary'] else ''} | {value(row['units'])} | {value(row['identities'])} | " +
                     ' | '.join(value(row[key]) for key in METRICS) + ' |')
    lines += ['', 'Cell type별 결과는 `tables/primary_cell_type_metrics.tsv`, 각 held-out fold 결과는 `tables/held_out_fold_metrics.tsv`, '
        '실제 update·학습에 등장한 세포 수·고정 E1 감사는 `tables/actual_training_audit.tsv`에 저장했다.', '',
        '## 5. 같은 fold에서 본 E1과 E2', '',
        '각 자료의 primary seed·첫 번째 fold에서 같은 세포를 고정 추출했다. E1은 고정 readout, E2는 해당 fold의 task-trained 세포 표현이다. '
        '두 UMAP은 각각 적합하므로 축과 좌표를 직접 빼거나 회전 방향을 비교하지 않는다. 다른 fold의 E2를 섞지 않았다. '
        '그림에는 train·held-out·비지도 대상 세포가 포함될 수 있어 시각적 분리가 held-out 성능은 아니다. 표시한 cell ID·행 번호·fold 역할은 sample TSV에 남겼다.', '']
    for ds in config['datasets']:
        item = umaps.get(ds['key'])
        if item:
            lines += [f"### {ds['key']} · {item['fold']} · {item['displayed_cells']:,}/{item['input_cells']:,}세포 표시", '',
                      f"![{ds['key']} E1/E2 UMAP](figures/{Path(item['path']).name})", '']
        else:
            lines += [f"- {ds['key']}: 검증된 UMAP이 아직 없음."]
    lines += ['', '## 6. 결론과 해석 범위', '']
    for result in results:
        metric = result['seed_metrics'].get(str(config['globals']['primary_seed']))
        if metric:
            lines.append(f"- {result['key']}: primary OOF AUROC {value(metric['AUROC'])}, balanced accuracy {value(metric['balanced_accuracy'])}, "
                f"macro F1 {value(metric['macro_F1'])}; {metric['units']} unit·{metric['identities']} identity. "
                + ('계획된 학습·필수 그림 확인 완료.' if result['complete'] else '일부 확인이 남아 최종 완료로 표시하지 않음.'))
        else:
            lines.append(f"- {result['key']}: 전체 primary OOF가 없어 성능 결론 보류.")
    lines += ['', '이 실험만으로 word vector나 실제 그래프 연결의 독립적인 기여를 분리할 수 없다. '
        '그 효과를 주장하려면 같은 분할·학습 조건에서 설명 제거/대응 섞기와 그래프 제거/연결 섞기 등 사전 지정 대조실험이 추가로 필요하다. '
        '현재 결과는 기존 v0가 각 승인 과제에 적용되는지와 고정 예산에서의 held-out 예측 성능을 보여준다.', '',
        '## 7. 미완료·오류', '']
    lines += [f'- {message}' for message in failures] or ['없음.']
    for result in results:
        recovery = result['preparation'].get('technical_recovery')
        if recovery:
            lines += ['', f"### {result['key']} · 해결한 CSR 저장 오류", '',
                '전체 count를 병합할 때 누적 저장 항목 수가 2³¹을 넘는 구간에서 int32 row pointer의 덧셈이 overflow했다. '
                '실패한 파일과 중간 embedding을 보존하고, QC capture별 원 pointer를 int64로 합쳐 병합 pointer만 복구한 뒤 해당 자료의 readout을 다시 만들고 계획한 학습을 실행했다. '
                'Count 값과 유전자 index는 압축 chunk hash로 변경되지 않았음을 확인했다. QC·라벨·분할 규칙·학습 횟수는 유지했다. '
                f"[복구 증거·실행 기록]({recovery['event_path']})", '']
    lines += ['', '## 8. 실행 환경과 절대경로', '',
        f'- 서버: d6 (보고서 프로세스 hostname: `{socket.gethostname()}`)',
        f'- 보고서 Python: `{sys.executable}`; 학습 장치: 설정상 물리 GPU0. 보고서 생성은 CPU.',
        f'- 설정: `{config_path}`', f"- 결과: `{config['results_root']}`", f'- 보고서: `{output}`',
        f"- 공유 prior: `{Path(config['results_root']) / 'shared_prior'}`", '']
    versions = {}
    for package in ['numpy', 'pandas', 'scikit-learn', 'matplotlib', 'torch', 'umap-learn']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'not installed in report environment'
    lines.append('- 보고서 환경: ' + ', '.join(f'{key} {number}' for key, number in versions.items()))
    for ds in config['datasets']:
        lines += [f"- {ds['key']} 입력/QC: `{ds['prepared_data_dir']}`; 학습: `{ds['results_dir']}`; "
                  f"[원 자료·근거 README]({Path(ds['source_root']) / 'README.md'})"]
    lines += ['', '상세 출처와 다운로드 검증 근거는 각 자료 README의 GEO·논문·저자 metadata 링크를 따른다. '
        '준비 manifest와 학습 manifest의 hash를 대조했으며 원본 RNA·metadata는 수정하지 않았다.', '']
    report_path = output / 'report.md'; report_path.write_text('\n'.join(lines))
    input_manifests = [Path(config['results_root']) / 'shared_prior/prior_manifest.json']
    for ds, result in zip(config['datasets'], results):
        input_manifests.extend([Path(ds['prepared_data_dir']) / 'dataset_manifest.json',
            Path(ds['results_dir']) / 'prepared/preparation_manifest.json', Path(ds['results_dir']) / 'folds.json'])
        input_manifests.extend(run['folder'] / 'run_manifest.json' for run in result['runs'])
    record = dict(schema_version=1, complete=complete, model_name='v0', report_path=str(report_path),
        config_path=str(config_path), config_sha256=file_sha(config_path),
        primary_seed=config['globals']['primary_seed'], failures=failures,
        environment=dict(hostname=socket.gethostname(), python=sys.executable, packages=versions),
        prior_coverage=coverage,
        input_manifest_sha256={str(path): file_sha(path) for path in input_manifests if path.is_file()},
        verified_runs=sum(len(result['runs']) for result in results),
        datasets=[dict(key=result['key'], complete=result['complete'], verified_runs=len(result['runs']),
            expected_runs=result['expected_runs'], seed_metrics=result['seed_metrics'], failures=result['failures']) for result in results],
        figures=[str(path) for path in paths], UMAP=umaps,
        outputs_sha256={str(path.relative_to(output)): file_sha(path) for path in [report_path, *paths, *tables.glob('*')]})
    write_json(output / 'report_manifest.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(write_report(args.config), ensure_ascii=False))


if __name__ == '__main__':
    main()
