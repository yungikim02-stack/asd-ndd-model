#!/usr/bin/env python3
"""Evaluate fresh v3/v5 fits on the unchanged v4 reduced cohort.

This report-only command never starts training or writes in older versions.
Seed-wise donor metrics, their paired intervals, and fixed-cell geometry are
kept separate. Cached geometry is content-bound and safe to reuse for redraws.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_key, '4')

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT.parent / 'v4'
_spec = importlib.util.spec_from_file_location('v5_subset_readonly_v4_metrics',
    V4 / 'src/disease_text_views/reporting.py')
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

NAME = 'v3_v5_v4_subset_20261202'
ARMS = ('v3_original', 'v5_repaired')
SEEDS = (20261126, 20261127, 20261128)
CLASSES = ('Control', 'ASD', 'Dup15q')
LABELS = {'v3_original': 'v3 original E1', 'v5_repaired': 'v5 corrected E1'}
KOREAN = {'v3_original': 'v3 기존 E1', 'v5_repaired': 'v5 수정 E1'}
COLORS = {'v3_original': '#087f8c', 'v5_repaired': '#d58b36'}
METRICS = (*base.METRICS, 'accuracy')
TITLES = {'auroc_ovr_macro': 'Macro OVR AUROC', 'balanced_accuracy': 'Balanced accuracy',
          'macro_f1': 'Macro F1', 'control_recall': 'Control recall', 'accuracy': 'Accuracy'}


def progress(stage, **detail):
    print(json.dumps({'stage': stage, **detail}, ensure_ascii=False), flush=True)


def save_table(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    value.to_csv(tmp, sep='\t', index=False)
    tmp.replace(path)


def load_settings(root, config_path):
    value = base.read_json(config_path)
    base.require(value['name'] == NAME and tuple(value['arms']) == ARMS,
                 'Only the two prespecified reduced-cohort arms may be reported')
    base.require(tuple(value['seeds']) == SEEDS, 'All three paired seeds are required')
    for key in ('output', 'report'):
        p = base.resolve(root, value[key]).resolve()
        base.require(p.is_relative_to(root.resolve()) and NAME in p.parts,
                     'All report/results writes must stay in this named v5 workflow')
    return value


def verify_metadata(metadata):
    required = {'cell_id', 'donor_id', 'model_split', 'class_index', 'broad_cell_type', 'coarse_region'}
    base.require(required <= set(metadata), 'Incomplete shared metadata')
    base.require(len(metadata) == 69740 and metadata.cell_id.is_unique,
                 'Exactly 69,740 unique retained cells are required')
    for column in ('model_split', 'class_index'):
        base.require(metadata.groupby('donor_id')[column].nunique().max() == 1,
                     'A donor crosses diagnosis labels or train/validation/test splits')
    donors = metadata[['donor_id', 'model_split', 'class_index']].drop_duplicates()
    base.require(len(donors) == 93, 'Exactly 93 donor groups are required')
    base.require(donors.model_split.value_counts().to_dict() == {'train': 55, 'val': 19, 'test': 19},
                 'Original retained donor split changed')
    base.require(metadata.model_split.value_counts().to_dict() == {'train': 41638, 'test': 14976, 'val': 13126},
                 'Original retained cell split changed')
    expected = {'train': [27, 24, 4], 'val': [9, 8, 2], 'test': [8, 9, 2]}
    for split, counts in expected.items():
        observed = donors.loc[donors.model_split.eq(split), 'class_index'].value_counts().reindex(range(3), fill_value=0)
        base.require(observed.tolist() == counts, f'Donor diagnosis counts changed in {split}')
    base.require(not metadata.donor_id.isin(['D_EXAMPLE001', 'D_EXAMPLE002', 'D_EXAMPLE003']).any(),
                 'Predeclared mixed-diagnosis donor exclusions changed')
    return donors


def verify_runs(root, settings):
    output = base.resolve(root, settings['output'])
    metadata_path = output / 'metadata.tsv'
    metadata = pd.read_csv(metadata_path, sep='\t', dtype={'cell_id': str, 'donor_id': str})
    verify_metadata(metadata)
    inputs = {str(metadata_path): base.sha(metadata_path)}
    source_metadata = Path(settings['reference_prepared'])/'metadata.tsv'
    base.require(base.sha(source_metadata) == inputs[str(metadata_path)],
                 'Cell order or annotations differ from the original v4 retained cohort')
    inputs[str(source_metadata)] = base.sha(source_metadata)
    run_paths, records = {}, {}
    binding = None
    for arm in ARMS:
        for seed in SEEDS:
            folder = output / arm / f'seed_{seed}'
            manifest_path = folder / 'run_manifest.json'
            record = base.read_json(manifest_path)
            base.require(record.get('complete') is True and record.get('updates_completed') == 2580,
                         f'Completed 2,580-update E2 required: {arm}/{seed}')
            base.require(record.get('seed') == seed and record.get('cells') == 69740 and record.get('genes') == 30031,
                         'Wrong seed or reduced-cohort shape')
            base.require(record.get('E1_newly_trained') is True and record.get('source_data_modified') is False,
                         'Both arms must be fresh fits of unchanged source data')
            base.require(record.get('paired_sampler_final_state_match') is True,
                         'The completed model lacks a verified matched donor/cell sampling stream')
            run_identity_path = folder / 'run_identity.json'
            run_identity = base.read_json(run_identity_path)
            base.require(base.digest(run_identity) == record['execution_binding'],
                         'Completed run does not match its per-run identity')
            current = run_identity['protocol']
            if binding is None: binding = current
            base.require(current == binding, 'Runs do not share the same fixed protocol binding')
            prior_path = folder / 'prior/prior_manifest.json'
            prior = base.read_json(prior_path)
            base.require(prior.get('complete') is True and prior.get('updates') == 1000 and
                         prior.get('genes') == 30031 and prior.get('diseases') == 2,
                         'Fresh complete 1,000-update E1 is required')
            for name, expected in prior.get('outputs_sha256', {}).items():
                path = folder / 'prior' / name
                base.require(base.sha(path) == expected, f'Completed E1 output changed: {path}')
            for name, identity in record.get('output_files', {}).items():
                if isinstance(identity, dict) and identity.get('sha256'):
                    base.require(base.sha(folder / name) == identity['sha256'], f'Completed E2 output changed: {name}')
            for path in (manifest_path, prior_path, run_identity_path, folder/'test_donor_predictions.tsv',
                         folder/'val_donor_predictions.tsv', folder/'best_model.pt'):
                inputs[str(path)] = base.sha(path)
            records[(arm, seed)], run_paths[(arm, seed)] = record, folder
    for seed in SEEDS:
        for field in ('sampler_trajectory_sha256', 'sampler_final_state_sha256'):
            a, b = records[(ARMS[0],seed)].get(field), records[(ARMS[1],seed)].get(field)
            base.require(bool(a) and a == b, 'Paired arms did not consume the same patient sampling stream')
    protocol_path = output/'protocol_identity.json'
    base.require(base.digest(base.read_json(protocol_path)) == binding, 'Shared protocol identity changed')
    inputs[str(protocol_path)] = base.sha(protocol_path)
    training_path = output/'training_runs.json'
    complete = base.read_json(training_path)
    base.require(complete.get('complete') is True and len(complete.get('runs',[])) == 6 and
                 complete.get('execution_binding') == binding, 'All six fresh pipelines must finish before comparison')
    inputs[str(training_path)] = base.sha(training_path)
    return metadata, run_paths, records, inputs, binding


def metric_arrays(probabilities, labels, counts):
    result = base.bootstrap_metrics(probabilities, labels, counts)
    correct = (np.asarray(probabilities).argmax(2) == np.asarray(labels)[None]).astype(float)
    result['accuracy'] = (np.asarray(counts, dtype=float) @ correct.T / np.asarray(counts).sum(1)[:, None]).mean(1)
    return result


def paired_intervals(candidate, baseline, labels, counts):
    a, b = metric_arrays(candidate, labels, counts), metric_arrays(baseline, labels, counts)
    ones = np.ones((1, len(labels)))
    ap, bp = metric_arrays(candidate, labels, ones), metric_arrays(baseline, labels, ones)
    rows = []
    for key in METRICS:
        lo, hi = np.quantile(a[key] - b[key], [.025, .975])
        rows.append({'candidate': ARMS[1], 'baseline': ARMS[0], 'metric': key,
            'difference': float(ap[key][0] - bp[key][0]), 'ci_lower_95': float(lo), 'ci_upper_95': float(hi),
            'replicates': len(counts), 'estimand': 'mean of seed-wise donor metrics',
            'sampling_unit': 'paired diagnosis-stratified donor groups; same counts across arms/seeds',
            'simultaneous_interval': False})
    return pd.DataFrame(rows)


def score_tables(metadata, run_paths, records, report, settings):
    rows, binary, perclass, matrices = [], [], [], []
    predictions, ids_by_split, y_by_split = {}, {}, {}
    for split in ('val', 'test'):
        desired = metadata.loc[metadata.model_split.eq(split), ['donor_id', 'class_index']].drop_duplicates().sort_values('donor_id')
        ids, labels = desired.donor_id.tolist(), desired.class_index.to_numpy(dtype=int)
        ids_by_split[split], y_by_split[split] = ids, labels
        for arm in ARMS:
            frames = [base.donor_frame(run_paths[(arm, seed)] / f'{split}_donor_predictions.tsv') for seed in SEEDS]
            arrays, _, _ = base.align_predictions(frames, reference_ids=ids, reference_labels=labels)
            predictions[(arm, split)] = arrays
            for seed, p in zip(SEEDS, arrays):
                value = base.classification_metrics(labels, p)
                value['accuracy'] = float(np.mean(p.argmax(1) == labels))
                recorded = records[(arm, seed)]['splits'][split]
                for metric in ('auroc_ovr_macro', 'balanced_accuracy', 'macro_f1'):
                    base.require(np.isclose(value[metric], recorded[metric], atol=1e-12, rtol=1e-9),
                                 f'Saved donor scores disagree with {metric}')
                rows.append({'arm': arm, 'seed': seed, 'split': split,
                    'selected_update': records[(arm, seed)]['best_update'],
                    'E1_updates': 1000, 'E2_updates': 2580, 'donors': len(labels),
                    **{key: value[key] for key in METRICS}, 'macro_donor_class_ce': value['macro_donor_class_ce']})
                if split != 'test': continue
                for disease, auc in value['disease_vs_control_auc'].items():
                    binary.append({'arm': arm, 'seed': seed, 'disease': disease,
                        'auroc_conditional': auc, 'control_donors': int((labels == 0).sum()),
                        'disease_donors': int((labels == CLASSES.index(disease)).sum())})
                precision, recall, f1, support = precision_recall_fscore_support(labels, p.argmax(1), labels=range(3), zero_division=0)
                for c in range(3):
                    perclass.append({'arm': arm, 'seed': seed, 'diagnosis': CLASSES[c], 'class_index': c,
                        'precision': precision[c], 'recall': recall[c], 'f1': f1[c], 'support': support[c],
                        'OVR_AUROC': value['auroc_ovr_by_class'][str(c)]})
                if seed == settings['primary_seed']:
                    matrices.extend({'arm': arm, 'true_diagnosis': CLASSES[a], 'predicted_diagnosis': CLASSES[b],
                        'count': int(value['confusion_matrix'][a][b])} for a in range(3) for b in range(3))
    metrics = pd.DataFrame(rows)
    summary = metrics.groupby(['arm', 'split'], sort=False)[list(METRICS)].agg(['mean', 'std'])
    summary.columns = ['_'.join(x) for x in summary.columns]
    summary = summary.reset_index()
    count = base.stratified_bootstrap_counts(y_by_split['test'], int(settings.get('bootstrap_replicates', 1999)), 20261202)
    intervals = paired_intervals(predictions[(ARMS[1], 'test')], predictions[(ARMS[0], 'test')], y_by_split['test'], count)
    si = SEEDS.index(int(settings['primary_seed']))
    correctness = base.exact_mcnemar(y_by_split['test'], predictions[(ARMS[1], 'test')][si], predictions[(ARMS[0], 'test')][si])
    correctness.update(candidate=ARMS[1], baseline=ARMS[0], seed=int(settings['primary_seed']),
        q_BH_one_predefined_contrast=correctness['p_exact_mcnemar'])
    tables = {'metrics': metrics, 'seed_summary': summary, 'disease_vs_control_auc': pd.DataFrame(binary),
        'per_class_metrics': pd.DataFrame(perclass), 'primary_confusion_matrices': pd.DataFrame(matrices),
        'paired_donor_bootstrap': intervals, 'paired_correctness_test': pd.DataFrame([correctness])}
    for name, frame in tables.items(): save_table(report / 'tables' / f'{name}.tsv', frame)
    np.save(report / 'tables/bootstrap_donor_counts.npy', count, allow_pickle=False)
    base.atomic_json(report / 'tables/bootstrap_donor_order.json', {'donor_ids': ids_by_split['test'],
        'class_indices': y_by_split['test'].tolist(), 'seed': 20261202, 'replicates': len(count)})
    return tables, predictions, y_by_split['test']


def aggregate_purity(frame):
    """Equal donors within each annotated type, then equal annotated types."""
    by = frame.groupby(['cell_type', 'donor_id'], observed=True).purity.mean()
    return float(by.groupby(level='cell_type').mean().mean())


def query_reference_purity(x_query, query_meta, x_reference, reference_meta, ks=(10, 30, 50), threads=4):
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import normalize
    query = np.asarray(x_query, dtype=np.float32)
    reference = np.asarray(x_reference, dtype=np.float32)
    base.require(query.ndim == reference.ndim == 2 and query.shape[1] == reference.shape[1], 'Mismatched neighbor dimensions')
    base.require(len(query) == len(query_meta) and len(reference) == len(reference_meta), 'Embedding/metadata alignment mismatch')
    base.require(np.isfinite(query).all() and np.isfinite(reference).all(), 'Nonfinite embedding')
    base.require((np.linalg.norm(query, axis=1) > 0).all() and (np.linalg.norm(reference, axis=1) > 0).all(), 'Cosine geometry requires nonzero embeddings')
    qdonor, rdonor = query_meta.donor_id.astype(str).to_numpy(), reference_meta.donor_id.astype(str).to_numpy()
    qtype, rtype = query_meta.broad_cell_type.astype(str).to_numpy(), reference_meta.broad_cell_type.astype(str).to_numpy()
    maximum_same = int(reference_meta.groupby('donor_id').size().max()) if set(qdonor) & set(rdonor) else 0
    take = min(len(reference), max(ks) + maximum_same)
    base.require(len(reference) - maximum_same >= max(ks), 'Insufficient other-donor reference cells')
    query, reference = normalize(query), normalize(reference)
    values = {k: np.empty(len(query)) for k in ks}
    with threadpool_limits(limits=threads):
        index = NearestNeighbors(metric='euclidean', algorithm='brute', n_jobs=threads, n_neighbors=take).fit(reference)
        for start in range(0, len(query), 256):
            neighbors = index.kneighbors(query[start:start+256], return_distance=False)
            for local, candidates in enumerate(neighbors):
                i = start + local
                eligible = candidates[rdonor[candidates] != qdonor[i]][:max(ks)]
                base.require(len(eligible) == max(ks), 'Cross-donor reference shortage')
                same = rtype[eligible] == qtype[i]
                for k in ks: values[k][i] = float(same[:k].mean())
    return pd.concat([pd.DataFrame({'cell_id': query_meta.cell_id.astype(str).to_numpy(),
        'donor_id': qdonor, 'cell_type': qtype, 'k': k, 'purity': values[k]}) for k in ks], ignore_index=True)


def geometry(metadata, run_paths, report, settings):
    tables = report / 'tables'
    test_rows = np.flatnonzero(metadata.model_split.eq('test'))
    train_rows = np.flatnonzero(metadata.model_split.eq('train'))
    panel = base.balanced_panel(metadata, maximum=int(settings.get('umap_max_cells', 12000)), seed=20261202)
    save_table(tables / 'shared_umap_panel.tsv', metadata.iloc[panel].reset_index(drop=True))
    summary, coordinates, input_hashes = [], {}, {}
    for arm in ARMS:
        progress('subset_geometry', arm=arm)
        path = run_paths[(arm, int(settings['primary_seed']))] / 'cell_embeddings.npy'
        values = np.load(path, mmap_mode='r', allow_pickle=False)
        base.require(values.shape == (69740, 128) and values.dtype == np.float32, 'Full reduced-cohort embedding required')
        input_hashes[str(path)] = base.sha(path)
        binding = {'embeddings_sha256': input_hashes[str(path)], 'metadata_cell_order': base.digest(metadata.cell_id.tolist()),
            'query_cell_ids': base.digest(metadata.iloc[test_rows].cell_id.tolist()),
            'reference_cell_ids': base.digest(metadata.iloc[train_rows].cell_id.tolist()),
            'umap_cell_ids': base.digest(metadata.iloc[panel].cell_id.tolist()), 'k': [10, 30, 50],
            'query_reference': 'all test cells / all train cells; same donor excluded',
            'aggregation': 'within-type donor mean then equal type mean', 'geometry_implementation': 'subset-geometry-v1'}
        marker = tables / f'geometry_{arm}.json'
        purity_path, xy_path = tables / f'knn_purity_{arm}.tsv.gz', tables / f'umap_{arm}.tsv.gz'
        cached = base.read_json(marker) if marker.exists() else {}
        if cached.get('complete') and cached.get('binding') == binding and all(p.exists() for p in (purity_path, xy_path)):
            for p in (purity_path, xy_path):
                base.require(base.sha(p) == cached['output_hashes'][p.name], 'Cached geometry was modified')
            purity, frame = pd.read_csv(purity_path, sep='\t'), pd.read_csv(xy_path, sep='\t')
            base.require(frame.cell_id.astype(str).tolist() == metadata.iloc[panel].cell_id.astype(str).tolist(), 'UMAP row order changed')
            xy = frame[['UMAP1', 'UMAP2']].to_numpy()
        else:
            import umap
            purity = query_reference_purity(values[test_rows], metadata.iloc[test_rows], values[train_rows], metadata.iloc[train_rows], threads=int(settings.get('torch_threads', 4)))
            purity['arm'] = arm
            purity.to_csv(purity_path, sep='\t', index=False)
            progress('subset_umap', arm=arm, cells=len(panel))
            with threadpool_limits(limits=int(settings.get('torch_threads', 4))):
                xy = umap.UMAP(n_neighbors=30, min_dist=.3, metric='cosine', random_state=0,
                    n_jobs=1, low_memory=True).fit_transform(np.asarray(values[panel]))
            base.require(np.isfinite(xy).all(), 'Nonfinite UMAP')
            frame = metadata.iloc[panel].copy()
            frame['UMAP1'], frame['UMAP2'] = xy.T
            frame.to_csv(xy_path, sep='\t', index=False)
            base.atomic_json(marker, {'complete': True, 'binding': binding,
                'computed_KST': base.now(), 'code_sha256_at_computation': base.sha(__file__),
                'output_hashes': {p.name: base.sha(p) for p in (purity_path, xy_path)}})
        coordinates[arm] = xy
        for k in (10, 30, 50):
            selected = purity.loc[purity.k.eq(k)]
            base.require(len(selected) == len(test_rows) and selected.cell_id.is_unique, 'Incomplete fixed query purity table')
            summary.append({'arm': arm, 'seed': settings['primary_seed'], 'k': k,
                'query_cells': len(test_rows), 'reference_cells': len(train_rows), 'query_donors': 19,
                'reference_donors': 55, 'same_donor_excluded': True,
                'macro_type_donor_purity': aggregate_purity(selected),
                'donor_mean_purity': float(selected.groupby('donor_id').purity.mean().mean()),
                'cell_mean_purity': float(selected.purity.mean()), 'scope': 'test query / train reference'})
    result = pd.DataFrame(summary)
    save_table(tables / 'knn_summary.tsv', result)
    return result, coordinates, metadata.iloc[panel].reset_index(drop=True), input_hashes


def coverage_table(output, settings, report):
    genes = pd.read_csv(output / 'genes.tsv', sep='\t').gene_id.astype(str).tolist()
    source = Path(settings.get('repaired_assets', ROOT / 'assets/attribute_repair_20261202'))
    nodes = pd.read_csv(source / 'nodes.tsv', sep='\t', keep_default_na=False).set_index('gene_id').loc[genes].reset_index()
    attrs = nodes.attribute_available.astype(str).str.lower().eq('true').to_numpy()
    old_attrs = nodes.description_available.astype(str).str.lower().eq('true').to_numpy()
    recovered = nodes.attribute_recovered.astype(str).str.lower().eq('true').to_numpy()
    encoded = Path(settings.get('reference_encoded', V4 / 'assets/encoded_text_20261202'))
    gg, dg = np.load(encoded / 'gg_index.npy'), np.load(encoded / 'dg_index.npy')
    base.require(gg.shape == (2, 151194) and dg.shape == (2, 918), 'Original reduced-cohort GG/DG budget changed')
    related = np.zeros(len(genes), dtype=bool)
    related[np.unique(np.concatenate((gg.ravel(), dg[1])))] = True
    categories = [('Real functional attribute', attrs), ('Relation only, no attribute', ~attrs & related),
                  ('No attribute and no GG/DG', ~attrs & ~related)]
    rows = [{'category': name, 'genes': int(mask.sum()), 'fraction': float(mask.mean())} for name, mask in categories]
    frame = pd.DataFrame(rows)
    save_table(report/'tables/attribute_coverage.tsv', frame)
    audit = pd.DataFrame({'gene_id': genes, 'v3_real_description_available': old_attrs,
        'v5_real_attribute_available': attrs, 'attribute_recovered': recovered, 'has_GG_or_DG': related})
    save_table(report/'tables/selected_gene_attribute_audit.tsv', audit)
    info = {'genes': len(genes), 'v3_real_description_genes': int(old_attrs.sum()),
        'v5_real_attribute_genes': int(attrs.sum()), 'recovered_genes': int(recovered.sum()),
        'v3_attribute_loss_eligible_gene_nodes': len(genes), 'v5_attribute_loss_eligible_gene_nodes': int(attrs.sum()),
        'diseases': 2, 'v5_real_disease_attributes': 2, 'gg_edges': gg.shape[1], 'dg_edges': dg.shape[1],
        'dg_by_disease': {'ASD': int((dg[0] == 0).sum()), 'Dup15q': int((dg[0] == 1).sum())},
        'all_RNA_genes_retained': True, 'E1_changes_are_a_bundle': True,
        'inputs_sha256': {str(source/'nodes.tsv'): base.sha(source/'nodes.tsv'),
            str(encoded/'gg_index.npy'): base.sha(encoded/'gg_index.npy'), str(encoded/'dg_index.npy'): base.sha(encoded/'dg_index.npy')}}
    base.atomic_json(report/'tables/coverage_manifest.json', info)
    return frame, info


def e1_alignment_table(output, run_paths, settings, report):
    """Describe learned name/attribute separation on E1's own training pool.

    This is deliberately not an evaluation score, held-out retrieval test, or
    evidence of clinical generalization. The same deterministic nodes and
    mismatched partners are used across all three fresh E1 seeds.
    """
    import torch
    from torch.nn import functional as F
    genes = pd.read_csv(output/'genes.tsv', sep='\t').gene_id.astype(str).tolist()
    source = Path(settings['repaired_assets'])
    nodes = pd.read_csv(source/'nodes.tsv', sep='\t', keep_default_na=False)
    positions = pd.Series(np.arange(len(nodes)), index=nodes.gene_id).loc[genes].to_numpy()
    masks = np.load(source/'gene_attribute_mask.npy', mmap_mode='r')[positions]
    eligible = np.flatnonzero(masks)
    selected = np.sort(np.random.default_rng(20261202).choice(eligible, min(1000,len(eligible)), replace=False))
    disease_nodes = pd.read_csv(source/'disease_nodes.tsv',sep='\t',keep_default_na=False)
    disease_positions = [int(disease_nodes.loc[disease_nodes.class_label.eq(c),'class_index'].iloc[0])-1 for c in CLASSES[1:]]
    gene_attrs = np.asarray(np.load(source/'gene_attribute_features.npy',mmap_mode='r')[positions[selected]])
    disease_attrs = np.asarray(np.load(source/'disease_attribute_features.npy',mmap_mode='r')[disease_positions])
    rows = []
    for seed in SEEDS:
        folder = run_paths[(ARMS[1],seed)]/'prior'
        state = torch.load(folder/'first_encoder.pt',map_location='cpu',weights_only=False)['state_dict']
        def project(values):
            x = F.linear(torch.as_tensor(values),state['encoder.project.0.weight'],state['encoder.project.0.bias'])
            x = F.layer_norm(x,(128,),state['encoder.project.1.weight'],state['encoder.project.1.bias'])
            return F.normalize(F.gelu(x),dim=1).numpy()
        with torch.no_grad(), threadpool_limits(limits=int(settings.get('torch_threads',4))):
            for kind, name_values, attrs in (
                ('gene',np.load(folder/'gene_embeddings.npy')[selected],gene_attrs),
                ('disease',np.load(folder/'disease_embeddings.npy'),disease_attrs)):
                names = name_values / np.linalg.norm(name_values,axis=1,keepdims=True)
                attributes = project(attrs)
                same = (names*attributes).sum(1)
                mismatched = (names*np.roll(attributes,1,axis=0)).sum(1)
                rows.append({'arm':ARMS[1],'seed':seed,'node_type':kind,'nodes':len(names),
                    'same_pair_cosine':float(same.mean()),'mismatched_pair_cosine':float(mismatched.mean()),
                    'same_minus_mismatched':float((same-mismatched).mean()),
                    'scope':'training-pool diagnostic only; not classification accuracy or held-out retrieval'})
    result = pd.DataFrame(rows)
    save_table(report/'tables/e1_name_attribute_alignment.tsv',result)
    base.atomic_json(report/'tables/e1_alignment_panel.json',{'gene_row_indices':selected.tolist(),
        'gene_ids':[genes[i] for i in selected],'disease_labels':list(CLASSES[1:]),
        'mismatched_reference':'one-position circular rotation, same for all seeds',
        'scope':'E1 training pool; not independent validation'})
    return result


def save_figure(fig, report, name):
    folder = report / 'figures'; folder.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf'):
        path = folder / f'{name}.{extension}'
        tmp = folder / f'{name}.{extension}.partial'
        fig.savefig(tmp, format=extension, dpi=180, bbox_inches='tight', facecolor='white')
        tmp.replace(path)
    plt.close(fig)
    return f'figures/{name}.png'


def make_figures(report, tables, predictions, labels, knn, coordinates, panel, coverage, run_paths, settings):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    result = {}
    fig, ax = plt.subplots(figsize=(13, 5.2)); ax.axis('off')
    boxes = [(.01, .73, 'External gene / disease text\n151,194 weighted GG + 918 DG pairs\nE1 sees no patient RNA or diagnosis'),
        (.37, .73, 'Fresh E1 in both conditions\nv3: reconstruction + same-input alignment\nv5: real name-attribute alignment'),
        (.73, .73, 'Freeze gene / disease knowledge\n1,000 E1 updates per arm and seed\nNo GNN / no Transformer'),
        (.01, .16, 'Same 69,740 cells / 30,031 genes\n93 donors: 55 train / 19 val / 19 test\nRaw RNA + same frozen SysVI30'),
        (.37, .16, 'logCP10K weighted gene mean128\nTrain-only scaling + projected SysVI\nSame E2 / CE + 0.1 donor SupCon'),
        (.73, .16, '2,580 E2 updates / same 3 seeds\nValidation CE selects checkpoint\nDonor diagnosis + cell-type kNN')]
    for x, y, text in boxes:
        ax.text(x, y, text, va='center', transform=ax.transAxes, fontsize=9.3,
            bbox={'boxstyle': 'round,pad=.7', 'facecolor': '#eef5f7', 'edgecolor': '#397580'})
    for y in (.73, .16):
        for x in (.315, .675): ax.annotate('', (x+.035, y), (x-.02, y), xycoords='axes fraction', arrowprops={'arrowstyle': '->'})
    ax.annotate('Frozen knowledge for RNA readout and diagnosis prototypes',
        xy=(.55,.30), xytext=(.88,.58), xycoords='axes fraction', textcoords='axes fraction',
        ha='right', va='center', fontsize=8.5,
        arrowprops={'arrowstyle':'->','connectionstyle':'arc3,rad=.15','color':'#397580'})
    ax.set_title('Matched v3 / v5 comparison on the v4 reduced cohort', pad=15)
    result['pipeline'] = save_figure(fig, report, 'pipeline')
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.barh(coverage.category, coverage.genes, color=['#087f8c', '#d58b36', '#9da9b4'])
    ax.invert_yaxis(); ax.set(xlabel='Genes retained in RNA input', title='Actual external supervision in corrected v5 E1')
    for i, value in enumerate(coverage.genes): ax.text(value+max(coverage.genes)*.015, i, f'{value:,}', va='center')
    ax.set_xlim(0, max(coverage.genes)*1.18)
    result['coverage'] = save_figure(fig, report, 'attribute_coverage')
    test = tables['metrics'].loc[lambda x: x.split.eq('test')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), constrained_layout=True)
    for ax, key in zip(axes.ravel(), METRICS):
        for i, arm in enumerate(ARMS):
            values = test.loc[test.arm.eq(arm), key].to_numpy()
            ax.bar(i, values.mean(), color=COLORS[arm], alpha=.75, yerr=values.std(ddof=1), capsize=4)
            ax.scatter(i+np.linspace(-.09, .09, len(values)), values, c='black', s=20, zorder=5)
        ax.set(ylim=(0, 1.04), xticks=[0, 1], xticklabels=['v3', 'v5'], ylabel=TITLES[key])
        if key == 'auroc_ovr_macro': ax.axhline(.5, color='gray', ls='--', lw=1)
    axes.ravel()[-1].axis('off')
    axes.ravel()[-1].text(.05, .5, 'Bars: 3-seed mean\nError bars: seed SD\nBlack points: individual seeds\nTest: same 19 donor groups', va='center')
    result['metrics'] = save_figure(fig, report, 'seed_metrics')
    intervals = tables['paired_donor_bootstrap']
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, row in intervals.iterrows():
        ax.plot([row.ci_lower_95, row.ci_upper_95], [i, i], color=COLORS[ARMS[1]], lw=2)
        ax.scatter(row.difference, i, c='#173f50', s=30, zorder=3)
    ax.axvline(0, color='gray', ls='--'); ax.invert_yaxis()
    ax.set(yticks=range(len(intervals)), yticklabels=[TITLES[x] for x in intervals.metric],
        xlabel='v5 - v3: mean seed-wise metric difference; paired donor 95% interval')
    result['paired'] = save_figure(fig, report, 'paired_metric_intervals')
    primary_i = SEEDS.index(int(settings['primary_seed']))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    for ax, arm in zip(axes, ARMS):
        pred = predictions[(arm, 'test')][primary_i].argmax(1)
        cm = np.array([[np.sum((labels == a) & (pred == b)) for b in range(3)] for a in range(3)], dtype=int)
        fraction = cm / cm.sum(1, keepdims=True)
        ax.imshow(fraction, cmap='Blues', vmin=0, vmax=1)
        for a in range(3):
            for b in range(3): ax.text(b, a, f'{cm[a,b]}\n{fraction[a,b]:.0%}', ha='center', va='center', color='white' if fraction[a,b]>.6 else 'black')
        ax.set(title=LABELS[arm], xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES, xlabel='Predicted', ylabel='Donor diagnosis')
    result['confusion'] = save_figure(fig, report, 'primary_confusion_matrices')
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for j, arm in enumerate(ARMS):
        grouped = tables['per_class_metrics'].loc[lambda x: x.arm.eq(arm)].groupby('diagnosis').recall
        means = grouped.mean().reindex(CLASSES); errors = grouped.std().reindex(CLASSES)
        ax.bar(np.arange(3)+(j-.5)*.32, means, width=.32, color=COLORS[arm], yerr=errors, capsize=3, label=LABELS[arm])
    ax.set(xticks=range(3), xticklabels=CLASSES, ylim=(0, 1.05), ylabel='Test donor recall, mean +/- seed SD')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.2), ncol=2)
    result['recall'] = save_figure(fig, report, 'per_class_recall')
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    for j, arm in enumerate(ARMS):
        grouped = tables['disease_vs_control_auc'].loc[lambda x:x.arm.eq(arm)].groupby('disease').auroc_conditional
        ax.bar(np.arange(2)+(j-.5)*.32, grouped.mean().reindex(CLASSES[1:]), width=.32,
            color=COLORS[arm], yerr=grouped.std().reindex(CLASSES[1:]), capsize=3, label=LABELS[arm])
    ax.axhline(.5, color='gray', ls='--'); ax.set(xticks=range(2), xticklabels=['ASD vs Control', 'Dup15q vs Control'], ylim=(0, 1.05), ylabel='Conditional AUROC, mean +/- seed SD')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.2), ncol=2)
    result['binary'] = save_figure(fig, report, 'disease_vs_control_auc')
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for arm in ARMS:
        sub = knn.loc[knn.arm.eq(arm)].sort_values('k')
        ax.plot(sub.k, sub.macro_type_donor_purity, marker='o', color=COLORS[arm], label=LABELS[arm])
        for row in sub.itertuples(): ax.annotate(f'{row.macro_type_donor_purity:.3f}', (row.k, row.macro_type_donor_purity), xytext=(0, 8 if arm==ARMS[0] else -15), textcoords='offset points', ha='center', color=COLORS[arm])
    ax.set(xticks=[10, 30, 50], ylim=(0, 1), xlabel='Number of neighbors, k', ylabel='Macro type / donor kNN purity', title='All test cells query the same train-cell reference')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=2)
    result['knn'] = save_figure(fig, report, 'knn_cell_type_purity')
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    order = np.random.default_rng(20261202).permutation(len(panel))
    for row, key in enumerate(('broad_cell_type', 'diagnosis')):
        categories = sorted(panel[key].astype(str).unique())
        for ax, arm in zip(axes[row], ARMS):
            xy = coordinates[arm]
            for i, category in enumerate(categories):
                pick = order[panel[key].astype(str).to_numpy()[order] == category]
                ax.scatter(xy[pick,0], xy[pick,1], s=2, alpha=.55, linewidths=0,
                    color=plt.get_cmap('tab10')(i % 10), label=category, rasterized=True)
            ax.set(title=f'{"v3" if arm==ARMS[0] else "v5"} | E2 cell embedding | {"cell type" if row==0 else "diagnosis"}', xticks=[], yticks=[])
            ax.legend(loc='upper right', fontsize=8, markerscale=4, framealpha=.9)
    result['umap'] = save_figure(fig, report, 'umap_same_cells')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for arm in ARMS:
        folder = run_paths[(arm, int(settings['primary_seed']))]
        for ax, path, col, title in ((axes[0], folder/'prior/training.tsv', 'loss', 'E1 loss (different objectives)'),
            (axes[1], folder/'training.tsv', 'loss', 'E2 CE + 0.1 SupCon')):
            frame = pd.read_csv(path, sep='\t')
            ax.plot(frame['update'], frame[col].rolling(50, min_periods=1).mean(), color=COLORS[arm], label=LABELS[arm])
            ax.set(xlabel='Update', ylabel=title)
        val = pd.DataFrame(base.read_json(folder/'validation_history.json'))
        axes[2].plot(val['update'], val.macro_donor_class_ce, marker='.', color=COLORS[arm], label=LABELS[arm])
    axes[2].set(xlabel='E2 update', ylabel='Full validation macro donor/class CE'); axes[2].legend()
    result['training'] = save_figure(fig, report, 'training_validation_curves')
    return result


def markdown(frame):
    integer_columns = {'seed','selected_update','nodes','k','baseline_only_correct','candidate_only_correct',
        'query_cells','reference_cells','query_donors','reference_donors','Control','ASD','Dup15q'}
    formatters = {key:lambda value:str(int(value)) for key in frame.columns if key in integer_columns}
    return base._markdown_table(frame, frame.columns.tolist(),formatters)


def render_report(root, settings, metadata, tables, knn, figures, coverage, run_paths, records, report, alignment):
    test = tables['seed_summary'].loc[lambda x: x.split.eq('test')].set_index('arm')
    val = tables['seed_summary'].loc[lambda x: x.split.eq('val')].set_index('arm')
    auc = tables['paired_donor_bootstrap'].set_index('metric').loc['auroc_ovr_macro']
    delta, lo, hi = (float(auc[x]) for x in ('difference', 'ci_lower_95', 'ci_upper_95'))
    interpretation = '대응 donor 구간이 0을 포함하므로 이번 자료에서 두 모델의 AUROC 우위를 확정하기 어렵다.' if lo <= 0 <= hi else (
        '현재 코호트에 조건부인 구간은 0보다 높아 v5의 AUROC가 높은 방향이다.' if lo > 0 else '현재 코호트에 조건부인 구간은 0보다 낮아 v5의 AUROC가 낮은 방향이다.')
    summary = []
    for arm in ARMS:
        summary.append({'조건': KOREAN[arm], **{TITLES[k]: f'{test.loc[arm,k+"_mean"]:.4f} ± {test.loc[arm,k+"_std"]:.4f}' for k in METRICS},
            'kNN k=30': float(knn.loc[knn.arm.eq(arm) & knn.k.eq(30), 'macro_type_donor_purity'].iloc[0])})
    seed_display = tables['metrics'].pivot(index=['arm','seed'],columns='split',values='auroc_ovr_macro').reset_index()
    seed_display['selected_update'] = [records[(r.arm,int(r.seed))]['best_update'] for r in seed_display.itertuples()]
    seed_display['arm'] = seed_display.arm.map(KOREAN)
    seed_display = seed_display.rename(columns={'arm':'조건','val':'Validation Macro AUROC','test':'Test Macro AUROC'})
    donor_counts = pd.crosstab(metadata[['donor_id', 'model_split', 'class_index']].drop_duplicates().model_split,
        metadata[['donor_id', 'model_split', 'class_index']].drop_duplicates().class_index).reindex(index=['train','val','test'], columns=range(3), fill_value=0)
    donor_counts.columns = CLASSES; donor_counts = donor_counts.reset_index().rename(columns={'model_split':'split'})
    source = records[(ARMS[0], SEEDS[0])].get('source_only_baseline', {}).get('splits', {}).get('test')
    source_text = (f"같은 cohort의 출처 비율만 사용한 분류기는 test Macro AUROC **{source['auroc_ovr_macro']:.4f}**, BA **{source['balanced_accuracy']:.4f}**였다. RNA 없이도 출처·진단의 연관으로 분류할 수 있으므로 높은 AUROC 전체를 질환 생물학으로 해석하지 않는다." if source else '출처와 진단의 연관이 남아 있을 수 있으며, 높은 AUROC 전체를 질환 생물학의 보존으로 해석하지 않는다.')
    purity = {arm:float(knn.loc[knn.arm.eq(arm) & knn.k.eq(30),'macro_type_donor_purity'].iloc[0]) for arm in ARMS}
    binary_means = tables['disease_vs_control_auc'].groupby(['arm','disease']).auroc_conditional.mean()
    lines = ['# v4 축소자료에서의 v3–v5 비교', '', f'완료: {base.now()} · 학습 서버 · 물리 GPU0', '',
        f'**같은 축소자료에서 v3와 v5를 각각 새로 학습했다. 세 seed 평균 Macro AUROC 차이는 v5 − v3 = {delta:+.4f}, 대응 donor 95% 구간은 [{lo:+.4f}, {hi:+.4f}]다.** {interpretation}', '',
        '## 1. 비교 질문과 달라진 부분', '',
        '이름·ID밖에 없는 노드에도 같은 입력의 두 projection을 정렬하던 v3 E1을, 실제 이름–속성 설명을 정렬하는 v5 E1으로 바꿨을 때 질환 분류와 세포 유형 표현이 달라지는지 비교했다. 이전 전체자료의 모델을 가져와 평가한 결과가 아니라, **두 조건 모두 각 seed에서 E1과 E2를 새로 학습한 6회 파이프라인**이다.', '',
        '| 항목 | v3 기존 E1 | v5 수정 E1 |', '|---|---|---|',
        '| 속성 양성 쌍 | 같은 텍스트 특징의 두 projection | 이름 ↔ 실제 기능·질환 설명 |',
        '| 추가 속성이 없는 노드 | 기존 속성 loss에 참여 | 속성 loss에서 제외; 관계가 있으면 관계 loss에 참여 |',
        '| canonical 유전자·질환 벡터 | 기존 설명·fallback 입력 경로 | 이름 경로 |',
        '| 텍스트 복원 loss | 사용 | 제거 |',
        '| 별도 속성 projector | 사용 | 제거; 주 projector 공유 |',
        '| 주 projector | Linear 768→128 → LayerNorm → GELU | 동일 구조 |',
        '| BioBERT | 전체 고정; padding 제외 token 평균 | 동일 |',
        '| GG·DG / SysVI / E2 | 아래 공통 조건 | 동일 |', '',
        '**여러 E1 수정을 함께 적용한 비교**다. 이름 경로 선택, 속성 쌍·유효성, 정보 보완, 복원 항 제거의 효과를 하나씩 분리한 ablation은 아니다. 새 GNN·Transformer·gated projector나 BioBERT 미세조정은 추가하지 않았다.', '',
        f'![그림 1. 두 모델의 공통 파이프라인]({figures["pipeline"]})', '',
        'E1은 외부 텍스트·관계만 학습한다. 환자 발현이나 개인 진단 정답을 E1에 넣지 않는다. E1 고정 후 전체 RNA의 logCP10K 가중 평균128과 동일한 고정 SysVI30을 사용하고, E2에서 SysVI를128차원으로 투영해 두 경로를 √2로 나눈 합으로 결합한다. E2는 훈련 donor의 진단 CE + 0.1 donor SupCon으로 학습한다. Forward는 ASD·Dup15q와 학습 가능한 Control 대표 벡터를 모두 채점하며, 정답 질환 노드를 골라 입력하지 않는다.', '',
        '## 2. 데이터·분할·학습량', '',
        '**69,740 singlet 세포·93 donor·30,031유전자**를 사용했다. Velmeshev2019·Wamsley2024·Perez2025의 사후 뇌 통합본이며, 여기의 Perez2025는 이전 LLM 파일럿의 피질 오가노이드 자료와 다르다. 이 축소자료의 30,031개 유전자 축을 모두 유지했다.', '',
        '원래 축소자료는 **L2/3 IT·L4-5 IT·Pvalb의 세 신경세포 유형**을 대상으로 donor×세포 유형당 최대 400세포를 사용해 구성했다. 전체 2,061만 세포에서 무작위로 뽑은 표본이 아니다. 기존 SysVI 모델은 선택된 **3,000개 유전자**로 통합 표현을 학습했고, 이번 E1과 RNA readout은 축소자료의 **30,031개 전체 유전자**를 사용한다. 이 두 유전자 범위를 구분한다.', '',
        markdown(donor_counts), '',
        '훈련 41,638세포, validation 13,126세포, test 14,976세포다. 원래 73,340세포·96 donor에서 사전에 정한 혼합 진단 donor `D_EXAMPLE001`, `D_EXAMPLE002`, `D_EXAMPLE003`만 제외했다. 같은 donor의 모든 세포 유형·뇌 영역은 같은 분할에 둔다. 표준화 통계는 훈련 donor에서만 계산하고, validation의 모든 적격 세포로 계산한 macro donor/class CE가 가장 낮은 checkpoint를 선택했다. Test는 checkpoint 선택에 사용하지 않았다.', '',
        '각 조건·seed에서 E1 **1,000 update**, E2 **2,580 update**를 동일하게 수행했다. Seed는 `20261126`, `20261127`, `20261128`이며, 같은 seed의 환자 bag 추출 순서를 맞췄다. 세 seed는 같은 19 test donor를 재사용하므로 세 독립 cohort가 아니다.', '',
        '**SysVI30은 원래 96 donor 전체에서 학습한 고정 표현**이다. 따라서 이 비교는 같은 통합 표현에서 E1의 차이를 보는 탐색 실험이며, 통합 학습부터 test donor를 완전히 배제한 검증은 아니다. 이미 여러 분석에 사용한 cohort이므로 새 확증 검증이라고 부르지 않는다.', '',
        '## 3. E1에 실제로 있는 정보', '',
        f'두 조건은 동일한 가중 GG **{coverage["gg_edges"]:,}쌍**, DG **{coverage["dg_edges"]:,}쌍**을 사용한다. DG는 ASD {coverage["dg_by_disease"]["ASD"]:,}쌍·Dup15q {coverage["dg_by_disease"]["Dup15q"]:,}쌍이다. 뒤의 edge-screen에서 사용한 50,000개 unit-weight 그래프로 바꾸지 않았다. 관계는 대조학습의 양성 쌍으로 사용하며 GNN 이웃 메시지 전달은 없다.', '',
        f'실제 유전자 설명은 v3 스냅샷 {coverage["v3_real_description_genes"]:,}개에서 v5 {coverage["v5_real_attribute_genes"]:,}개로 보완됐다. 정확한 ID 근거로 복구한 유전자는 {coverage["recovered_genes"]:,}개이며, 질환 ASD·Dup15q는 모두 실제 속성을 가진다. 모든 유전자에 풍부한 문헌 설명이 있는 것은 아니다.', '',
        f'![그림 2. v5 유전자 속성·관계 coverage]({figures["coverage"]})', '',
        '실제 속성이나 GG·DG 관계가 없는 유전자도 RNA 집계에는 유지한다. 이 노드는 공유 projector의 이름·ID 표현을 사용하며 개별적인 외부 생물학 지식을 학습했다고 해석하지 않는다. 동일한 RNA 유전자 축을 썼다는 것과 모든 유전자에 같은 수준의 지식이 있다는 것은 다르다.', '',
        markdown(alignment[['seed','node_type','nodes','same_pair_cosine','mismatched_pair_cosine','same_minus_mismatched']]), '',
        '위 표는 v5 E1 학습에 사용한 풀에서 같은 유전자의 이름–속성 cosine과 다른 유전자의 속성으로 바꾼 기준을 비교한 진단이다. 같은 1,000개 유전자와 두 질환을 모든 seed에 사용했다. 두 질환의 잘못된 쌍은 ASD·Dup15q를 서로 바꾼 것이다. **학습 풀의 정렬 정도이며, 독립적인 검색 정확도나 질환 분류 성능이 아니다.**', '',
        '## 4. 질환 분류 결과', '', markdown(pd.DataFrame(summary)), '',
        '분류 지표는 **세 seed 평균 ± seed 표준편차**, kNN은 대표 seed `20261126`이다. Macro OVR AUROC는 Control·ASD·Dup15q 각각을 나머지 두 진단과 구분하는 AUROC의 동일 가중 평균이다. BA는 진단별 recall 평균, Macro F1은 진단별 F1 평균, Accuracy는 전체 donor 정답 비율이다. Donor 확률은 donor×세포 유형×영역 그룹 확률의 동일 가중 평균이다.', '',
        markdown(seed_display[['조건','seed','selected_update','Validation Macro AUROC','Test Macro AUROC']]), '',
        '위 표는 seed별 validation·test 결과와 선택된 E2 update다. 선택 기준은 validation AUROC가 아니라 **validation macro donor/class CE 최솟값**이며, 각 모델을 2,580 update까지 끝까지 학습한 뒤 해당 checkpoint를 평가했다. 전체 지표의 seed별 값은 [분류 원표](tables/metrics.tsv)에 있다.', '',
        f'![그림 3. 세 seed의 질환 분류 지표]({figures["metrics"]})', '',
        '막대는 평균, 오차막대는 seed 표준편차, 점은 각 seed다. AUROC의 0.5 선은 무작위 순위 기준이며, 다중분류 Accuracy의 기준과 다르다. AUROC와 함께 Control recall·BA·F1을 확인한다.', '',
        f'![그림 4. 대표 seed의 혼동행렬]({figures["confusion"]})', '',
        '행은 실제 진단, 열은 예측 진단이다. 숫자는 donor 수, 색과 백분율은 실제 진단별 비율이다. 특정 진단으로 예측이 몰리는지 확인한다.', '',
        f'![그림 5. 진단별 recall]({figures["recall"]})', '',
        '각 실제 진단을 맞힌 비율의 세 seed 평균과 표준편차다. Test Dup15q는 2명뿐이므로 한 명의 정답 여부가 recall을 0.5 바꾸며, 점추정이 높아도 안정적인 일반화라고 확정하기 어렵다.', '',
        f'![그림 6. 질환별 Control 대비 AUROC]({figures["binary"]})', '',
        '기존 3분류 확률의 `P(질환)/(P(질환)+P(Control))`를 사용했다. 별도 이진 분류기를 다시 학습하지 않았다. ASD 비교는 Control8·ASD9 donor, Dup15q 비교는 Control8·Dup15q2 donor다.', '',
        '## 5. 같은 donor에서의 대응 비교', '',
        markdown(tables['paired_donor_bootstrap'][['metric','difference','ci_lower_95','ci_upper_95']]), '',
        f'![그림 7. v5 − v3의 대응 차이]({figures["paired"]})', '',
        '차이는 **seed별 지표 차이의 평균**이다. 진단별 donor 수를 유지하는 1,999회 대응 부트스트랩에서 같은 donor 재추출을 두 조건과 모든 seed에 적용했다. 확률을 먼저 seed 평균한 ensemble의 성능이 아니다. 개별 95% 구간은 현재 학습된 모델과 현재 cohort에 조건부이며, 새 학습·새 cohort 불확실성이나 동시 구간 보정을 포함하지 않는다.', '',
        markdown(tables['paired_correctness_test'][['seed','baseline_only_correct','candidate_only_correct','p_exact_mcnemar','q_BH_one_predefined_contrast']]), '',
        'Exact McNemar는 대표 seed에서 donor별 정답/오답 차이를 검정한다. AUROC 동등성 검정이 아니다. 사전 지정한 v5 대 v3 비교가 한 개이므로 이 정확도 검정군의 BH q값은 p값과 같다. 질환별 AUROC·recall·kNN은 탐색적으로 제시하며 별도의 유의성 검정을 하지 않았다.', '',
        '## 6. 세포 유형 kNN 순도와 embedding', '',
        markdown(knn[['arm','k','macro_type_donor_purity','donor_mean_purity','cell_mean_purity']]), '',
        f'![그림 8. kNN 순도]({figures["knn"]})', '',
        '대표 seed의 **모든 test 14,976세포를 query, 같은 train 41,638세포를 reference**로 사용했다. Cosine 거리에서 k=10·30·50을 평가한다. 같은 donor의 세포는 이웃 후보에서 제외하며, donor 분할이 분리되어 두 집합의 donor가 겹치지 않는다. 주 수치는 유형 안의 donor 평균을 낸 뒤 유형을 동일 가중 평균한다. 세포 평균과 donor 평균도 원표에 보존했다. 세포 유형의 국소 구조를 평가하는 지표이며 질환 분류 성능과 동일하지 않다.', '',
        '이전 v4 보고서의 kNN은 test↔test 이웃과 donor 평균을 사용했다. 이번 값은 test→train·유형/donor 균형 평균이므로 이전 보고서의 순도 수치와 그대로 비교하지 않는다. 이번 v3·v5끼리는 정확히 같은 query·reference·집계 방식을 사용했다.', '',
        f'![그림 9. 같은 세포의 UMAP]({figures["umap"]})', '',
        '같은 12,000개 세포를 split·donor·세포 유형에 따라 균형 추출해 두 모델에서 UMAP을 각각 적합했다. 위는 세포 유형, 아래는 진단이다. 패널 간 축·방향·거리 수치를 직접 비교하지 않는다. 모든 분할을 포함한 기술적 그림이며 donor 일반화의 근거는 위의 test 분류 결과다.', '',
        f'![그림 10. 학습·검증 경로]({figures["training"]})', '',
        '대표 seed의 E1·E2 학습 loss와 전체 validation CE다. E1은 복원 항 유무 등 목적 자체가 다르므로 두 E1의 loss 절댓값을 성능 순위로 사용하지 않는다. 학습량은 고정하고 최종 E2 checkpoint만 validation CE로 선택했다.', '',
        '## 7. 결론과 해석 범위', '',
        f'v3의 test 평균 Macro AUROC는 **{test.loc[ARMS[0],"auroc_ovr_macro_mean"]:.4f}**, v5는 **{test.loc[ARMS[1],"auroc_ovr_macro_mean"]:.4f}**다. {interpretation}', '',
        f'평균 BA 차이는 {test.loc[ARMS[1],"balanced_accuracy_mean"]-test.loc[ARMS[0],"balanced_accuracy_mean"]:+.4f}, Macro F1 차이는 {test.loc[ARMS[1],"macro_f1_mean"]-test.loc[ARMS[0],"macro_f1_mean"]:+.4f}, Control recall 차이는 {test.loc[ARMS[1],"control_recall_mean"]-test.loc[ARMS[0],"control_recall_mean"]:+.4f}다. AUROC 하나로 모델을 선정하지 않고 분류 정답·진단별 recall·세포 유형 구조를 함께 본다.', '',
        f'**대표 seed의 kNN 순도(k=30)는 v3 {purity[ARMS[0]]:.4f} → v5 {purity[ARMS[1]]:.4f}로 낮아졌다.** k=10·50에서도 v5의 순도가 낮았다. 현재 결과는 3분류 AUROC 점추정은 높아졌지만 세포 유형의 국소 이웃 순도는 낮아진 모습이다. 순도 저하만으로 세포 유형 정보가 완전히 소실됐다고 단정하지는 않는다.', '',
        f'ASD 대 Control의 조건부 AUROC는 v3 **{binary_means.loc[(ARMS[0],"ASD")]:.4f}**, v5 **{binary_means.loc[(ARMS[1],"ASD")]:.4f}**로 모두 0.5 부근이었다. 3분류 Macro AUROC의 상승을 ASD 대 정상 구분이 개선된 결과로 해석하지 않는다. Dup15q 대 Control 비교는 test Dup15q가 2명뿐이라는 제한이 있다.', '',
        source_text, '',
        '앞선 전체자료 비교는 20,610,023세포·78,414유전자·14개 진단, E1 한 번과 E2 세 seed였고 이번 비교는 69,740세포·30,031유전자·3개 진단, E1과 E2 모두 seed마다 새로 학습했다. **전체자료 E2는 RNA만 입력한 `DiseasePriorClassifier`, 이번 E2는 RNA와 고정 SysVI를 결합한 `SysVIPriorClassifier`다.** 이번 두 조건은 같은 SysVI 결합 E2를 공유하므로 이 자료 안의 E1 비교 조건은 맞췄다. 두 보고서의 AUROC 절댓값 차이는 자료 규모만의 효과도 E1 수정 하나의 효과도 아니다.', '',
        '추가 원인 분석은 이름 경로 선택, 실제 속성 대조학습, 복원 loss 제거를 각각 분리하고, SysVI 학습부터 donor를 분리한 새 평가로 확인해야 한다. 현재 결과만으로 속성 정보 자체가 좋거나 나쁘다고 확정하지 않는다.', '',
        '## 8. 실행 환경·파일 위치', '',
        '- 서버: **d6**, 요청한 물리 **GPU0 RTX3090 24GiB**. CUDA UUID로 고정했으며 프로세스 내부에서는 `cuda:0`으로 표시된다.',
        '- Python: `/workspace/asd-ndd-model/.envs/gnn/bin/python`',
        f'- 설정: `{root / "configs/v4_subset_comparison_20261202.json"}`',
        f'- 학습 결과: `{base.resolve(root,settings["output"])}`',
        f'- 보고서·그림·원표: `{report}`',
        f'- 로그: `{base.resolve(root,settings["logs"])}`', '',
        '기존 GPU0 SysVI 작업을 중단하지 않고 메모리 사용량을 제한한 별도 서버 프로세스에서 수행했다. SSH·VS Code 연결 종료와 독립적으로 동작하고 E1·E2 checkpoint에서 재개한다. 기존 전체자료 결과와 원본 데이터는 보존했다.', '',
        f'[앞선 전체자료 v3–v5 보고서](../attribute_repair_20261202/report.md) · [분류 원표](tables/metrics.tsv) · [seed 요약](tables/seed_summary.tsv) · [대응 구간 원표](tables/paired_donor_bootstrap.tsv) · [최종 검증](final_verification.json)', '']
    (report/'report.md').write_text('\n'.join(lines))


def evaluate(root=ROOT, config_path=None):
    root = Path(root).resolve(); config_path = Path(config_path or root/'configs/v4_subset_comparison_20261202.json')
    settings = load_settings(root, config_path)
    report, output = (base.resolve(root, settings[k]) for k in ('report','output'))
    for directory in (report, report/'tables', report/'figures'): directory.mkdir(parents=True, exist_ok=True)
    metadata, run_paths, records, inputs, binding = verify_runs(root, settings)
    inputs[str(config_path)] = base.sha(config_path)
    progress('subset_score_tables')
    tables, predictions, labels = score_tables(metadata, run_paths, records, report, settings)
    coverage_frame, coverage = coverage_table(output, settings, report)
    alignment = e1_alignment_table(output, run_paths, settings, report)
    knn, coordinates, panel, geometry_inputs = geometry(metadata, run_paths, report, settings)
    inputs.update(geometry_inputs)
    progress('subset_figures')
    figures = make_figures(report, tables, predictions, labels, knn, coordinates, panel, coverage_frame, run_paths, settings)
    render_report(root, settings, metadata, tables, knn, figures, coverage, run_paths, records, report, alignment)
    import re
    report_text = (report/'report.md').read_text()
    relative = re.findall(r'\]\(([^)]+)\)', report_text)
    # final_verification is atomically created below; all other targets exist now.
    missing = [x for x in relative if x != 'final_verification.json' and not (report/x).exists()]
    base.require(not missing, f'Broken report links: {missing}')
    artifacts = base.report_artifact_hashes(report)
    record = {'complete': True, 'completed_KST': base.now(), 'execution_binding': binding,
        'name': NAME, 'fresh_E1_runs': 6, 'fresh_E2_runs': 6, 'seeds': list(SEEDS), 'arms': list(ARMS),
        'cells': 69740, 'genes': 30031, 'donors': 93, 'test_donors': 19,
        'all_runs_updates': {'E1': 1000, 'E2': 2580}, 'physical_gpu': 0,
        'metrics_recomputed_from_aligned_saved_donor_probabilities': True,
        'same_donor_cell_sampling_trajectory_and_final_state_both_arms': True,
        'paired_bootstrap_estimand': 'mean seed-wise donor metric difference, not ensemble or primary seed',
        'bootstrap_replicates': 1999, 'test_only_query_train_only_reference_kNN': True,
        'knn_k': [10,30,50], 'knn_aggregation': 'equal donors within type then equal types',
        'same_UMAP_cell_panel_both_models': True, 'all_report_links_valid': True,
        'SysVI_scope': 'all original96 donors; fixed transductive expression reused',
        'new_confirmatory_test_cohort': False, 'E1_changes_are_a_bundle': True,
        'inputs_sha256': inputs, 'report_code_sha256': base.sha(__file__),
        'readonly_metrics_code_sha256': base.sha(V4/'src/disease_text_views/reporting.py'),
        'artifacts_sha256': artifacts}
    base.atomic_json(report/'final_verification.json', record)
    progress('subset_report_complete', report=str(report/'report.md'), figures=len(figures))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    result = evaluate(args.root, args.config)
    print(json.dumps({'complete': result['complete'], 'name': result['name'], 'fresh_E1_runs': result['fresh_E1_runs'],
        'fresh_E2_runs': result['fresh_E2_runs']}, ensure_ascii=False), flush=True)


if __name__ == '__main__': main()
