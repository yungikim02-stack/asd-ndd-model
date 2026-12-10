#!/usr/bin/env python3
"""Frozen v0 transfer to two independent-source SCZ organoid cohorts.

No external fitting, checkpoint selection, fine-tuning, or new graph inference.
Study/library/identifier non-overlap is audited; genotype independence is not
asserted. All external raw RNA contributes to the library-size denominator.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from zoneinfo import ZoneInfo

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             balanced_accuracy_score, f1_score, confusion_matrix)
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from all_brain_model import AllBrainDiseaseModel
from data_preparation import load_gene_prior, iter_csr_chunks


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def identity(path):
    stat = Path(path).stat()
    return {'path': str(Path(path).resolve()), 'bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


def make_gene_projection(source_genes, master_genes):
    """Exact canonical IDs; duplicate source IDs are summed before log1p."""
    source = list(map(str, source_genes)); master = list(map(str, master_genes))
    if len(set(master)) != len(master):
        raise ValueError('master prior gene IDs must be unique')
    if any(not gene.strip() for gene in source + master):
        raise ValueError('empty gene IDs are not allowed')
    lookup = {gene: i for i, gene in enumerate(master)}
    ordered = sorted({lookup[gene] for gene in source if gene in lookup})
    if not ordered:
        raise ValueError('external cohort has no exact canonical gene overlap')
    compact = {master_index: i for i, master_index in enumerate(ordered)}
    rows = [i for i, gene in enumerate(source) if gene in lookup]
    cols = [compact[lookup[source[i]]] for i in rows]
    projection = sparse.csr_matrix((np.ones(len(rows), np.int64), (rows, cols)),
                                  shape=(len(source), len(ordered)))
    mapping = pd.DataFrame({'source_feature': np.arange(len(source)), 'source_gene_id': source,
                            'master_index': [lookup.get(gene, -1) for gene in source]})
    mapping['exact_canonical_match'] = mapping.master_index.ge(0)
    return projection, np.asarray(ordered, dtype=np.int64), mapping


def mapped_expression_readout(counts, projection, compact_gene_vectors):
    """Use full RNA totals and only measured, matched canonical gene features."""
    counts = sparse.csr_matrix(counts, copy=True); counts.sum_duplicates(); counts.eliminate_zeros()
    if counts.shape[1] != projection.shape[0]:
        raise ValueError('source feature dimension/order does not match its mapping')
    if counts.data.size and (not np.isfinite(counts.data).all() or
                             (counts.data < 0).any() or (counts.data != np.rint(counts.data)).any()):
        raise ValueError('external expression must be finite nonnegative integer raw RNA')
    totals = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    if (totals <= 0).any():
        raise ValueError('external cells require positive full RNA totals')
    mapped = (counts @ projection).tocsr(); mapped.sum_duplicates(); mapped.eliminate_zeros()
    matched_counts = np.asarray(mapped.sum(axis=1, dtype=np.float64)).ravel()
    weights = mapped.astype(np.float32)
    weights.data = np.log1p(weights.data * np.repeat(10000. / totals, np.diff(weights.indptr))).astype(np.float32)
    denominators = np.asarray(weights.sum(axis=1)).ravel()
    if (denominators <= 0).any():
        raise ValueError('a cell has no positive RNA among exact matched genes')
    vectors = np.asarray(compact_gene_vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != projection.shape[1] or not np.isfinite(vectors).all():
        raise ValueError('compact gene vectors do not match the exact mapping')
    values = np.asarray(weights @ vectors) / denominators[:, None]
    if not np.isfinite(values).all():
        raise ValueError('nonfinite external readouts')
    return values.astype(np.float32), totals, matched_counts


def iter_clinical_csr_chunks(node, clinical_mask, *, max_nnz=5_000_000, max_rows=8192):
    """Bounded exact clinical row runs; never fetch excluded reference RNA."""
    if node.attrs.get('encoding-type') != 'csr_matrix':
        raise ValueError('external counts must be stored as CSR')
    shape = tuple(map(int, node.attrs['shape']))
    mask = np.asarray(clinical_mask, dtype=bool)
    if mask.shape != (shape[0],) or max_nnz < 1 or max_rows < 1:
        raise ValueError('clinical row mask or chunk limits are invalid')
    pointers = np.asarray(node['indptr'], dtype=np.int64)
    if len(pointers) != shape[0] + 1 or pointers[0] != 0 or (np.diff(pointers) < 0).any() or \
            pointers[-1] != len(node['data']) or len(node['data']) != len(node['indices']):
        raise ValueError('external source CSR pointer accounting is invalid')
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    for first, final in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        start = int(first)
        while start < final:
            stop = min(start + max_rows, int(final))
            local = pointers[start:stop + 1]
            fit = int(np.searchsorted(local - local[0], max_nnz, side='right') - 1)
            if fit < 1:
                raise ValueError('one clinical cell exceeds the external NNZ chunk bound')
            stop = start + fit; local = pointers[start:stop + 1]
            a, b = int(local[0]), int(local[-1])
            block = sparse.csr_matrix((np.asarray(node['data'][a:b]),
                                       np.asarray(node['indices'][a:b], dtype=np.int64),
                                       local - a), shape=(fit, shape[1]))
            yield start, stop, block
            start = stop


def clinical_metadata(frame):
    """Retain verified clinical donor lines; do not turn engineered hESC into patients."""
    required = {'cell_id', 'identity_id', 'identity_kind', 'donor_id', 'target_label',
                'supervision_eligible', 'cell_type', 'cell_type_source', 'time_point', 'library_id'}
    if not required <= set(frame):
        raise ValueError('external metadata lacks ' + str(sorted(required - set(frame))))
    mask = frame.identity_kind.eq('human_donor') & frame.supervision_eligible.eq('True') & \
        frame.target_label.isin(['Control', 'SCZ']) & frame.donor_id.ne('')
    selected = frame.loc[mask].copy()
    if selected.empty or selected.groupby('donor_id').target_label.nunique().gt(1).any():
        raise ValueError('external cohort must have consistent donor-level clinical diagnoses')
    if selected.cell_id.duplicated().any():
        raise ValueError('duplicate external cell identifiers')
    aliases = {'Glut_neuron': 'Excitatory_neuron', 'GABA_neuron': 'Inhibitory_neuron',
               'Neuron': 'Neuron_marker_unspecified', 'Astroglia': 'Astroglia_marker_unspecified',
               'Neural_progenitor': 'Neural_progenitor_marker',
               'Oligodendroglial_lineage': 'Oligodendroglial_lineage_marker', 'Unknown': 'Unknown'}
    selected['broad_cell_type'] = selected.cell_type.map(aliases).fillna('Unknown')
    selected['coarse_region'] = 'Cortical_organoid'
    selected['clinical_binary_label'] = selected.target_label.eq('SCZ').astype(int)
    return mask.to_numpy(), selected.reset_index().rename(columns={'index': 'source_row'})


def validate_source_axes(data, genes, metadata):
    for field, values in [('gene_order_sha256', genes), ('cell_order_sha256', metadata.cell_id)]:
        actual = hashlib.sha256('\n'.join(map(str, values)).encode()).hexdigest()
        if actual != data[field]:
            raise ValueError(f'external {field} differs from the completed QC manifest')
    return {'gene_and_cell_order_match_QC_manifest': True}


def write_clinical_design_audit(metadata, key, folder):
    """Report measured capture/sex/time and author-reported genetic background."""
    rows = []
    for person, part in metadata.groupby('donor_id', sort=True):
        target = part.target_label.iloc[0]
        rows.append({'donor_id': person, 'target_label': target, 'cells': len(part),
                     'capture_count': part.library_id.nunique(),
                     'capture_ids': '|'.join(sorted(part.library_id.unique())),
                     'time_points': '|'.join(sorted(part.time_point.unique())),
                     'sex': '|'.join(sorted(part.sex.unique())) if 'sex' in part else 'not_reported',
                     'marker_unknown_fraction': float(part.cell_type.eq('Unknown').mean()),
                     'genotype_description': ('author-reported NRXN1 heterozygous deletion' if target == 'SCZ' else 'author control background') if key == 'nrxn1' else 'not_verified_in_available_metadata',
                     'genotype_verified_from_individual_data': False})
    table = pd.DataFrame(rows)
    table.to_csv(folder / 'clinical_design_donors.tsv', sep='\t', index=False)
    captures = metadata.groupby(['library_id', 'donor_id', 'target_label', 'time_point'], sort=True).size().rename('cells').reset_index()
    captures.to_csv(folder / 'clinical_design_captures.tsv', sep='\t', index=False)
    record = {'cohort': key, 'donors': len(table), 'captures': int(metadata.library_id.nunique()),
              'capture_is_not_a_new_donor': True,
              'all_times_of_each_donor_pooled_for_primary_test': True,
              'same_capture_has_multiple_donors': bool(metadata.groupby('library_id').donor_id.nunique().gt(1).any()),
              'sex_by_diagnosis': {f'{label}|{sex}': int(n) for (label, sex), n in table.groupby(['target_label', 'sex']).size().items()},
              'time_capture_counts_by_diagnosis': {f'{label}|{point}': int(n) for (label, point), n in captures.groupby(['target_label', 'time_point']).size().items()},
              'batch_information': 'capture/library IDs and reported collection times; a fully independent sequencing-batch design is not available',
              'clinical_and_genetic_background_fully_separable': False if key == 'nrxn1' else None,
              'NRXN1_genetic_scope': 'SCZ group has author-reported NRXN1 deletions, controls lack the same disease background; these factors cannot be separated by this clinical cohort' if key == 'nrxn1' else 'not_applicable',
              'individual_genotypes_accessed': False,
              'primary_author_source': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10290702/' if key == 'nrxn1' else 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184878',
              'tables': [str(folder / 'clinical_design_donors.tsv'), str(folder / 'clinical_design_captures.tsv')]}
    save(folder / 'clinical_design_audit.json', record)
    return record


def audit_nonoverlap(dataset, metadata, integration, master_donors, selected_manifests):
    accession = re.search(r'GSE\d+', dataset['id']).group(0)
    libraries = sorted(metadata.library_id.unique())
    people = sorted(metadata.donor_id.unique())
    master_ids = master_donors.donor_id.astype(str).tolist()
    bare_ids = {value.casefold() for value in master_ids}
    bare_ids.update(value.rsplit(':', 1)[-1].casefold() for value in master_ids)
    donor_matches = [person for person in people if person.casefold() in bare_ids]
    source_matches = [key for key in integration['metadata_audit']['datasets']
                      if accession.casefold() in key.casefold()]
    text_hits = {}
    for name, text in selected_manifests.items():
        hits = [token for token in [accession] + libraries if token in text]
        if hits:
            text_hits[name] = hits
    detected = bool(donor_matches or source_matches or text_hits)
    return {'accession': accession, 'library_ids_checked': libraries, 'clinical_donor_ids_checked': people,
            'master_source_ids': integration['metadata_audit']['datasets'],
            'source_id_matches': source_matches, 'library_or_GEO_manifest_matches': text_hits,
            'exact_or_namespace_stripped_donor_matches': donor_matches,
            'detected_overlap': detected,
            'eligible_new_source_test': not detected,
            'independence_scope': 'new GEO/study/library identifiers with no detected donor-ID overlap; not genotype-verified independent people',
            'gene_vocabulary_note': 'master gene-union prior may contain the same human gene vocabulary; external patient RNA/labels were not used to fit this frozen model'}


def binary_metrics(truth, scores, seed=20261130):
    truth = np.asarray(truth, dtype=int); scores = np.asarray(scores, dtype=float)
    if not np.isin(truth, [0, 1]).all() or set(truth) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError('finite binary donor-level scores with both classes are required')
    prediction = scores >= .5
    observed = float(roc_auc_score(truth, scores))
    positives = int(truth.sum()); auc_null = []
    for chosen in itertools.combinations(range(len(truth)), positives):
        labels = np.zeros(len(truth), dtype=int); labels[list(chosen)] = 1
        auc_null.append(float(roc_auc_score(labels, scores)))
    pvalue = float(np.mean(np.asarray(auc_null) >= observed - 1e-12))
    rng = np.random.default_rng(seed); classes = [np.flatnonzero(truth == label) for label in [0, 1]]
    bootstrap = []
    for _ in range(2000):
        ix = np.concatenate([rng.choice(group, len(group), replace=True) for group in classes])
        bootstrap.append(float(roc_auc_score(truth[ix], scores[ix])))
    return {'donor_groups': len(truth), 'Control_groups': int((truth == 0).sum()), 'SCZ_groups': positives,
            'SCZ_positive_AUROC': observed, 'SCZ_average_precision': float(average_precision_score(truth, scores)),
            'fixed_threshold': .5, 'balanced_accuracy': float(balanced_accuracy_score(truth, prediction)),
            'macro_F1': float(f1_score(truth, prediction, average='macro', zero_division=0)),
            'Brier_score': float(np.mean((truth - scores) ** 2)),
            'confusion_Control_SCZ': confusion_matrix(truth, prediction, labels=[0, 1]).tolist(),
            'AUROC_stratified_donor_bootstrap95': np.quantile(bootstrap, [.025, .975]).tolist(),
            'bootstrap_replicates': 2000, 'bootstrap_seed': seed,
            'exact_donor_label_permutation_p_one_sided_AUROC_greater': pvalue,
            'exact_assignments': len(auc_null),
            'permutation_scope': 'unrestricted diagnostic-label exchangeability across independent source donor IDs; clinical design confounding is not removed'}


def bh(values):
    values = np.asarray(values, dtype=float); order = np.argsort(values)
    adjusted = np.minimum.accumulate((values[order] * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    result = np.empty(len(values)); result[order] = np.minimum(adjusted, 1)
    return result.tolist()


def evaluate_frozen(model, readouts, metadata, class_to_index):
    """No fit: same donor/type/region embedding then probability aggregation."""
    snapshot = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model.eval(); embeddings = np.empty((len(readouts), model.disease_dim), np.float32)
    with torch.no_grad():
        for start in range(0, len(readouts), 4096):
            stop = min(start + 4096, len(readouts))
            tensor = torch.from_numpy(np.array(readouts[start:stop], np.float32, copy=True))
            embeddings[start:stop] = model.forward_readout_cells(tensor)['cell_embedding'].numpy()
        records = []
        for key, selected in metadata.groupby(['donor_id', 'broad_cell_type', 'coarse_region'], sort=True):
            if len(selected) < 3:
                continue
            value = torch.from_numpy(embeddings[selected.index].mean(axis=0, dtype=np.float64).astype(np.float32))[None]
            probability = torch.softmax(model.diagnosis_decoder(value), dim=-1)[0].numpy()
            records.append({'donor_id': key[0], 'broad_cell_type': key[1], 'coarse_region': key[2],
                            'target_label': selected.target_label.iloc[0], 'cells': len(selected),
                            **{f'probability_{i}': float(p) for i, p in enumerate(probability)}})
    groups = pd.DataFrame(records)
    if groups.empty:
        raise ValueError('no external donor/type/region group has three cells')
    cols = [f'probability_{i}' for i in range(model.num_classes)]
    donors = groups.groupby('donor_id')[cols].mean().reset_index()
    donors = donors.merge(groups.groupby('donor_id').agg(target_label=('target_label', 'first'),
                           evaluated_groups=('cells', 'size'), evaluated_cells=('cells', 'sum')).reset_index(), on='donor_id')
    if set(donors.donor_id) != set(metadata.donor_id):
        raise ValueError('a clinical donor has no supported evaluation group')
    control, scz = class_to_index['Control'], class_to_index['SCZ']
    p0 = donors[f'probability_{control}'].to_numpy(float)
    p1 = donors[f'probability_{scz}'].to_numpy(float)
    if (p0 + p1 <= 0).any():
        raise ValueError('zero combined Control/SCZ probability')
    donors['conditional_SCZ_probability'] = p1 / (p0 + p1)
    donors['raw_SCZ_probability'] = p1
    donors['Control_SCZ_probability_mass'] = p0 + p1
    labels = [name for name, i in sorted(class_to_index.items(), key=lambda x: x[1])]
    probabilities = donors[cols].to_numpy(float)
    donors['prediction_14way'] = [labels[i] for i in probabilities.argmax(axis=1)]
    truth = donors.target_label.eq('SCZ').to_numpy(int)
    metrics = {'conditional_Control_SCZ': binary_metrics(truth, donors.conditional_SCZ_probability),
               'raw_SCZ_score': binary_metrics(truth, p1),
               'original_14way': {
                   'class_order': labels,
                   'accuracy_on_external_Control_SCZ': float(donors.prediction_14way.eq(donors.target_label).mean()),
                   'Control_recall': float(donors.loc[donors.target_label.eq('Control'), 'prediction_14way'].eq('Control').mean()),
                   'SCZ_recall': float(donors.loc[donors.target_label.eq('SCZ'), 'prediction_14way'].eq('SCZ').mean()),
                   'confusion_matrix': confusion_matrix(donors.target_label, donors.prediction_14way, labels=labels).tolist(),
                   'predicted_label_counts': donors.prediction_14way.value_counts().to_dict()},
               'all_model_state_unchanged': all(torch.equal(value, snapshot[name]) for name, value in model.state_dict().items()),
               'external_fitting_performed': False,
               'aggregation': 'per-cell E2 -> mean embedding within donor x broad type x cortical-organoid region -> decoder softmax -> equal mean of group probabilities per donor; all times of a donor stay pooled'}
    if not metrics['all_model_state_unchanged']:
        raise RuntimeError('frozen model state changed during external inference')
    return metrics, donors, groups, embeddings


def summary_row(key, metrics, coverage):
    return {'cohort': key, 'cells': coverage['clinical_cells'],
            'donor_groups': metrics['conditional_Control_SCZ']['donor_groups'],
            'conditional_SCZ_AUROC': metrics['conditional_Control_SCZ']['SCZ_positive_AUROC'],
            'conditional_balanced_accuracy': metrics['conditional_Control_SCZ']['balanced_accuracy'],
            'conditional_macro_F1': metrics['conditional_Control_SCZ']['macro_F1'],
            'raw_SCZ_AUROC': metrics['raw_SCZ_score']['SCZ_positive_AUROC'],
            'conditional_exact_p': metrics['conditional_Control_SCZ']['exact_donor_label_permutation_p_one_sided_AUROC_greater'],
            'raw_SCZ_exact_p': metrics['raw_SCZ_score']['exact_donor_label_permutation_p_one_sided_AUROC_greater'],
            'original_14way_accuracy': metrics['original_14way']['accuracy_on_external_Control_SCZ'],
            'original_Control_recall': metrics['original_14way']['Control_recall'],
            'original_SCZ_recall': metrics['original_14way']['SCZ_recall']}


def load_validated_cohort_cache(folder, design_path):
    path = folder / 'validated_cache.json'
    if not path.exists():
        return None
    cache = json.loads(path.read_text())
    if cache.get('complete') is not True or cache['frozen_design_sha256'] != sha(design_path):
        raise ValueError('external cache is not bound to this frozen clinical design/model')
    for name, expected in cache['output_sha256'].items():
        if sha(folder / name) != expected:
            raise ValueError(f'validated external cache output changed: {name}')
    if sha(cache['source_QC_manifest']) != cache['source_QC_manifest_sha256']:
        raise ValueError('source QC manifest changed since validation of the external cache')
    current = identity(cache['source_count_identity']['path'])
    if current != cache['source_count_identity']:
        raise ValueError('source counts changed since validation of the external cache')
    metrics = json.loads((folder / 'evaluation.json').read_text())
    coverage = json.loads((folder / 'gene_coverage.json').read_text())
    audit = json.loads((folder / 'source_independence_audit.json').read_text())
    if not metrics.get('all_model_state_unchanged') or metrics.get('external_fitting_performed') is not False or audit.get('detected_overlap'):
        raise ValueError('cached result is not a valid frozen new-source clinical evaluation')
    return {'status': 'complete', 'metrics': metrics, 'coverage': coverage,
            'source_QC_manifest_sha256': cache['source_QC_manifest_sha256'],
            'result_folder': str(folder), 'reused_validated_complete_cache': True,
            'cache_validation': cache['validation_checks']}


def augment_reports(root=ROOT):
    """Reproducible local-output-only protocol audit and richer publication."""
    root = Path(root).resolve()
    result = root / 'results/additional_validation_20261130/external'
    report = root / 'reports/additional_validation_20261130/external'
    manifest = json.loads((result / 'manifest.json').read_text())
    if manifest.get('complete') is not True:
        raise ValueError('external inference must complete before report augmentation')
    section_path = report / 'component_section.json'
    section = json.loads(section_path.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), squeeze=False)
    additions = ['', '### 외부 검증의 입력 대응과 세부 검정', '',
                 '| 자료 | 측정 gene / 대응 gene | Master gene 대비 측정 비율 | 입력 RNA 보존 | 임상 donor / capture |',
                 '|---|---:|---:|---:|---:|']
    details = []
    for ax, key in zip(axes[0], ['notaras', 'nrxn1']):
        folder = result / key
        metadata = pd.read_csv(folder / 'clinical_cell_metadata.tsv.gz', sep='\t', dtype=str, keep_default_na=False)
        protocol = []
        for library, part in metadata.groupby('library_id', sort=True):
            sample = '|'.join(sorted(part.sample_label.unique()))
            fixation = 'reported_methanol' if 'methanol' in sample.lower() else 'reported_live' if 'live' in sample.lower() else 'not_explicit_in_sample_label'
            protocol.append({'capture_id': library, 'donor_id': '|'.join(sorted(part.donor_id.unique())),
                'diagnosis': '|'.join(sorted(part.target_label.unique())),
                'sex': '|'.join(sorted(part.sex.unique())), 'time_point': '|'.join(sorted(part.time_point.unique())),
                'sample_label': sample, 'material': '|'.join(sorted(part.material.unique())),
                'reported_fixation': fixation, 'cells': len(part)})
        table = pd.DataFrame(protocol)
        table.to_csv(folder / 'clinical_protocol_captures.tsv', sep='\t', index=False)
        audit = {'clinical_cells': len(metadata), 'donor_groups': int(metadata.donor_id.nunique()),
                 'capture_count': len(table),
                 'captures_by_diagnosis_and_reported_fixation': {'|'.join(k): int(v) for k, v in table.groupby(['diagnosis', 'reported_fixation']).size().items()},
                 'fixation_inference': 'explicit Methanol/Live text only; absence is unknown, not proof of live processing',
                 'capture_donor_confounding': 'each clinical capture contains one donor; captures are not independent people',
                 'genotype_individual_files_available': False,
                 'genotype_author_reported': 'SCZ lines carry author-reported NRXN1 deletions; controls are author-reported controls' if key == 'nrxn1' else 'not_verified_in_available_metadata',
                 'author_source': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10290702/' if key == 'nrxn1' else 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184878',
                 'protocol_table': str(folder / 'clinical_protocol_captures.tsv')}
        save(folder / 'clinical_protocol_audit.json', audit)
        coverage = manifest['cohorts'][key]['coverage']; metrics = manifest['cohorts'][key]['metrics']
        additions.append(f"| {key} | {coverage['source_genes']:,} / {coverage['exact_matched_master_genes']:,} | {coverage['master_gene_fraction_measured']:.2%} | {coverage['matched_clinical_RNA_fraction']:.2%} | {audit['donor_groups']} / {audit['capture_count']} |")
        donors = pd.read_csv(folder / 'donor_predictions.tsv', sep='\t')
        labels = metrics['original_14way']['class_order']
        probabilities = donors[[f'probability_{i}' for i in range(len(labels))]].to_numpy(float)
        image = ax.imshow(probabilities, cmap='viridis', vmin=0, vmax=1, aspect='auto')
        ax.set(xticks=np.arange(len(labels)), xticklabels=labels,
               yticks=np.arange(len(donors)),
               yticklabels=[f'{row.donor_id}: {row.target_label} → {row.prediction_14way}' for row in donors.itertuples()],
               xlabel='Original 14-class decoder probability', title=f'Frozen v0 external: {key}')
        plt.setp(ax.get_xticklabels(), rotation=65, ha='right', fontsize=8)
        plt.setp(ax.get_yticklabels(), fontsize=7)
        fig.colorbar(image, ax=ax, fraction=.035, pad=.02)
        interval = metrics['conditional_Control_SCZ']['AUROC_stratified_donor_bootstrap95']
        summary = next(row for row in manifest['summary_metrics'] if row['cohort'] == key)
        details.append(f"| {key} | {metrics['conditional_Control_SCZ']['SCZ_positive_AUROC']:.3f} | {interval[0]:.3f}–{interval[1]:.3f} | {summary['conditional_exact_p']:.4f} | {summary['conditional_BH_FDR']:.4f} | {metrics['conditional_Control_SCZ']['exact_assignments']} |")
    fig.tight_layout()
    destination = report / 'external_frozen_14way_probabilities.png'
    fig.savefig(destination, dpi=180)
    fig.savefig(report / 'external_frozen_14way_probabilities.pdf')
    plt.close(fig)
    additions += ['', '입력에서 측정된 gene은 모두 기존 master prior에 정확히 대응했다. Master의 나머지 gene은 미측정 상태이며 발현이나 gene vector를 추정하지 않았다. 따라서 외부 성능을 단순한 미대응 gene 손실로 설명할 근거는 없다.', '',
                  '| 자료 | 조건부 SCZ AUROC | Donor bootstrap95% | Exact p | BH-FDR | 가능한 donor 라벨 배정 |',
                  '|---|---:|---:|---:|---:|---:|'] + details + ['',
                  '![외부 donor의 원래14분류 확률](external_frozen_14way_probabilities.png)', '',
                  '각 행은 실제 진단과 예측 진단을 붙인 donor다. 조건부 SCZ 점수의 순위가 좋아도, 원래 Decoder가 다른 질환에 가장 큰 확률을 주거나 cutoff0.5에서 SCZ를 검출하지 못하면 실제 질환 분류 성공으로 볼 수 없다.', '',
                  'NRXN1은8명에게서16개 임상 capture를 얻었으며 반복 시간은 같은 donor로 합쳤다. Capture 이름에 methanol이 명시된 표본은 각 진단에2개씩이다. 나머지는 이름에 고정법이 명시되지 않아 live라고 추정하지 않았다. Sex·시간·capture·고정법은 각 자료의 `clinical_protocol_captures.tsv`와 `clinical_protocol_audit.json`에 보존했다. Notaras의 sex와 세부 배양일은 현재 확보한 공개 metadata만으로 세밀하게 통제할 수 없다.', '',
                  'NRXN1 임상군은 SCZ와 NRXN1 deletion이 함께 달라지는 설계다. 두 효과를 분리한 SCZ 일반화 검증으로 해석하지 않는다. [Sebastian 등 원논문](https://pmc.ncbi.nlm.nih.gov/articles/PMC10290702/).', '',
                  'Notaras는 검증 완료된 첫 계산을 재사용했다. 원 모델·prior·scaler 해시, 원 count 파일 identity와 QC manifest, gene·cell 순서, 새로 읽은 metadata 일치, 저장된 readout에서 재계산한 E2 embedding·donor 확률 일치를 확인했다. 기술적 재시도·부분 결과는 `technical_recovery_20261130`에 보존했다. 모델을 다시 학습하거나 외부 점수로 checkpoint를 선택하지 않았다.', '']
    marker = '### 외부 검증의 입력 대응과 세부 검정'
    base_text = section['markdown'].split(marker)[0].rstrip()
    base_text = base_text.replace('원래14분류 정확도 |', '14개 선택지 정답률(SCZ/Control 표본) |')
    base_text = base_text.replace('표본 수가7·8명으로 작고', '표본 수가7·8개 donor 그룹으로 작고')
    scope_note = '이번 외부 자료의 실제 진단은 SCZ와 Control 두 종류다. 위 정답률은 이 표본을 기존14개 선택지로 분류한 결과이며, 조건부 AUROC는 SCZ와 Control만 남긴 확률 순위다. 두 값은 서로 다른 질문을 평가한다. 기존 전체 자료 보고서의14분류 macro OVR AUROC와도 직접 같은 지표로 비교하지 않는다.'
    base_text = base_text.replace(scope_note, '').rstrip() + '\n\n' + scope_note + '\n'
    section['markdown'] = base_text + '\n' + '\n'.join(additions)
    save(section_path, section)
    manifest['component_section_sha256'] = sha(section_path)
    manifest['augmentation_complete'] = True
    manifest['figures'] = list(dict.fromkeys(manifest['figures'] + [str(destination)]))
    manifest['clinical_protocol_audits'] = [str(result / key / 'clinical_protocol_audit.json') for key in ['notaras', 'nrxn1']]
    save(result / 'manifest.json', manifest); save(report / 'manifest.json', manifest)
    for status_path in [result / 'status.json', report / 'status.json']:
        state = json.loads(status_path.read_text())
        if state.get('complete') is True:
            state.update(augmentation_complete=True,
                         component_section_sha256=manifest['component_section_sha256'],
                         figures=manifest['figures'])
            save(status_path, state)
    return manifest


def run(root=ROOT):
    root = Path(root).resolve(); project = root.parents[1]
    result = root / 'results/additional_validation_20261130/external'
    report = root / 'reports/additional_validation_20261130/external'
    result.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    lock = (result / 'execution.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = json.loads((root / 'configs/five_atlases_20261129.json').read_text())
    full_config = json.loads((root / 'configs/run_20261126.json').read_text())
    prepared = root / 'results/prepared_20261126'
    prior_path = root / 'assets/full_master_prior_20261126/frozen_gene_prior.npz'
    checkpoint_path = root / f"results/disease_20261126/seed_{full_config['primary_seed']}/best_model.pt"
    integration_path = project / 'Data/reports/integration_manifest.json'
    integration = json.loads(integration_path.read_text())
    audit_path = Path(integration['metadata_audit']['sidecars']['donor_audit'])
    selected_paths = sorted((project / 'Data/manifests').glob('*sources_20261126.json'))
    selected_manifests = {str(p): p.read_text() for p in selected_paths}
    master_donors = pd.read_csv(audit_path, sep='\t', keep_default_na=False)
    chosen = [ds for ds in config['datasets'] if ds['key'] in ['notaras', 'nrxn1']]
    signature = {'checkpoint': sha(checkpoint_path), 'prior': sha(prior_path),
                 'train_mean': sha(prepared / 'train_mean.npy'), 'train_std': sha(prepared / 'train_std.npy'),
                 'integration_manifest': sha(integration_path), 'donor_audit': sha(audit_path),
                 'source_manifests': {str(p): sha(p) for p in selected_paths}}
    design = {'schema_version': 1, 'primary_seed': full_config['primary_seed'],
              'datasets': [ds['id'] for ds in chosen], 'frozen_input_sha256': signature,
              'primary_hypotheses': 'one-sided donor AUROC > .5 for conditional SCZ/(SCZ+Control), one test per two prespecified cohorts; BH-FDR across two cohorts',
              'secondary_hypotheses': 'one-sided donor raw SCZ-score AUROC > .5; separate BH family across two cohorts',
              'frozen_threshold': .5, 'external_fit': False, 'checkpoint_selection': 'original prespecified primary seed validation-selected checkpoint; no new selection',
              'gene_mapping': 'exact canonical IDs; sum duplicate IDs before log1p; full original RNA totals; matched measured genes only in weighted mean; no gene-vector/biology imputation',
              'missing_master_genes': 'unmeasured features absent, not estimated; missingness and retained count mass reported',
              'aggregation': 'same donor/type/region grouping as full master, >=3 cells; all repeated times/captures of donor remain one donor',
              'annotation': 'existing approved broad RNA-marker annotations; uncertain groups retained and labeled; not author labels',
              'nonoverlap_required': 'no matching master GEO/library/exact donor ID; genetic individual independence remains unverified',
              'class_scope': 'Control/SCZ clinical donors only; engineered hESC excluded',
              'other_atlases_not_clinical_tests': {'ndd': 'five NDD targets are outside the frozen 14-class decoder',
                  'jerber': 'healthy-line differentiation/rotenone has no SCZ diagnosis contrast',
                  'ko': 'two engineered-line KO conditions are not verified clinical diagnoses'},
              'fit_first_encoder': False, 'fit_standardizer': False, 'fit_second_encoder': False,
              'fit_decoder': False, 'device': 'cpu', 'threads': 2,
              'NRXN1_scope': 'SCZ versus control is also confounded with NRXN1 deletion in this clinical cohort; not SCZ mechanism isolation',
              'uncertainty': '2000 within-diagnosis donor bootstrap samples; exact unrestricted donor-label permutations; no cell-level tests'}
    design_path = result / 'frozen_design.json'
    if design_path.exists() and json.loads(design_path.read_text()) != design:
        raise ValueError('existing frozen external design differs; refusing silent revision')
    if not design_path.exists():
        save(design_path, design)
    final_path = result / 'manifest.json'
    if final_path.exists() and json.loads(final_path.read_text()).get('complete') is True:
        return json.loads(final_path.read_text())
    status_path = result / 'status.json'; started = time.monotonic()
    def status(stage, **extra):
        state = {'status': 'running', 'stage': stage, 'pid': os.getpid(),
                 'updated_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                 'elapsed_seconds': time.monotonic() - started, **extra}
        save(status_path, state); print(json.dumps(state, ensure_ascii=False), flush=True)
        save(report / 'status.json', state)
    status('loading_frozen_model')
    torch.set_num_threads(2)
    genes, prior, provenance = load_gene_prior(prior_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = AllBrainDiseaseModel.from_checkpoint(checkpoint).eval(); model.requires_grad_(False)
    if list(model.gene_ids) != genes.tolist() or not np.array_equal(model.prior().numpy(), prior):
        raise ValueError('checkpoint and frozen full-master prior differ')
    if not np.array_equal(model.train_mean.numpy(), np.load(prepared / 'train_mean.npy')) or not np.array_equal(model.train_std.numpy(), np.load(prepared / 'train_std.npy')):
        raise ValueError('checkpoint standardizer differs from saved full-master train-only statistics')
    classes = json.loads((prepared / 'preparation_manifest.json').read_text())['class_to_index']
    rows = []; cohorts = {}; audits = {}
    for ds in chosen:
        key = ds['key']; status('preparing_external_metadata', dataset=key)
        cached = load_validated_cohort_cache(result / key, design_path)
        if cached is not None:
            cohorts[key] = cached
            audits[key] = json.loads((result / key / 'source_independence_audit.json').read_text())
            rows.append(summary_row(key, cached['metrics'], cached['coverage']))
            status('reused_validated_complete_cohort', dataset=key, clinical_cells=cached['coverage']['clinical_cells'])
            continue
        # Read-only alias accesses the same NAS originals without creating new assets.
        source = Path(ds['prepared_data_dir'])
        source_alias = Path(str(source).replace('/inputs/research-storage', '/inputs/research-storage', 1))
        source = source_alias if source_alias.exists() else source
        manifest_path = source / 'dataset_manifest.json'
        data = json.loads(manifest_path.read_text())
        if data.get('complete') is not True or data.get('normalization') != 'none' or data.get('counts_location') != 'X':
            raise ValueError('external cohort needs completed common-QC integer raw counts')
        full_metadata = pd.read_csv(source / 'cell_metadata.tsv.gz', sep='\t', dtype=str, keep_default_na=False)
        mask, metadata = clinical_metadata(full_metadata)
        audit = audit_nonoverlap(ds, metadata, integration, master_donors, selected_manifests)
        audits[key] = audit; save(result / key / 'source_independence_audit.json', audit)
        if audit['eligible_new_source_test'] is not True:
            cohorts[key] = {'status': 'excluded_overlap', 'audit': audit}; continue
        folder = result / key; folder.mkdir(parents=True, exist_ok=True)
        metadata.to_csv(folder / 'clinical_cell_metadata.tsv.gz', sep='\t', index=False)
        var = pd.read_csv(source / 'genes.tsv', sep='\t', keep_default_na=False)
        validate_source_axes(data, var.gene_id, full_metadata)
        write_clinical_design_audit(metadata, key, folder)
        projection, selected_genes, mapping = make_gene_projection(var.gene_id, genes)
        mapping.to_csv(folder / 'gene_mapping.tsv', sep='\t', index=False)
        count_path = source / 'counts.h5ad'; before = identity(count_path)
        if before['bytes'] != data['output_identity']['bytes'] or before['mtime_ns'] != data['output_identity']['mtime_ns']:
            raise ValueError('external raw count identity differs from its verified QC manifest')
        readouts = np.lib.format.open_memmap(folder / 'readouts.npy', mode='w+', dtype=np.float32,
                                            shape=(len(metadata), prior.shape[1]))
        cell_coverage = []; cursor = 0; raw_sum = 0.; matched_sum = 0.; observed_nnz = 0; observed_sum = 0.
        status('external_raw_readout', dataset=key, clinical_cells=len(metadata))
        with h5py.File(count_path, 'r') as handle:
            if list(handle['X'].attrs['shape']) != data['shape'] or len(mask) != data['shape'][0]:
                raise ValueError('external count, manifest and metadata shape differ')
            if len(handle['X/data']) != data['nnz']:
                raise ValueError('external CSR NNZ structure differs from its completed QC manifest')
            for start, stop, block in iter_clinical_csr_chunks(handle['X'], mask, max_nnz=5_000_000):
                observed_nnz += block.nnz; observed_sum += float(block.sum(dtype=np.float64))
                choose = mask[start:stop]
                if not choose.any():
                    continue
                values, totals, retained = mapped_expression_readout(block[choose], projection, prior[selected_genes])
                readouts[cursor:cursor + len(values)] = values
                original_rows = np.arange(start, stop)[choose]
                np.testing.assert_array_equal(metadata.source_row.iloc[cursor:cursor + len(values)].to_numpy(), original_rows)
                cell_coverage.append(pd.DataFrame({'cell_id': metadata.cell_id.iloc[cursor:cursor + len(values)].to_numpy(),
                    'full_RNA_count': totals, 'matched_RNA_count': retained, 'matched_RNA_fraction': retained / totals}))
                cursor += len(values); raw_sum += float(totals.sum()); matched_sum += float(retained.sum())
                status('external_raw_readout', dataset=key, processed_clinical_cells=cursor, clinical_cells=len(metadata))
        expected_clinical_nnz = int(pd.to_numeric(metadata.qc_n_genes, errors='raise').sum())
        expected_clinical_sum = float(pd.to_numeric(metadata.qc_n_umi, errors='raise').sum())
        if cursor != len(metadata) or observed_nnz != expected_clinical_nnz or observed_sum != expected_clinical_sum:
            raise ValueError('external clinical count pass disagrees with per-cell completed QC counts')
        if len(metadata) == len(full_metadata) and (observed_nnz != data['nnz'] or observed_sum != float(data['raw_count_sum'])):
            raise ValueError('all-clinical external source disagrees with completed QC manifest')
        if identity(count_path) != before:
            raise ValueError('external raw counts changed during frozen validation')
        readouts.flush(); coverage_table = pd.concat(cell_coverage, ignore_index=True)
        coverage_table.to_csv(folder / 'cell_gene_coverage.tsv.gz', sep='\t', index=False)
        coverage = {'clinical_cells': len(metadata), 'all_QC_cells_in_source': len(full_metadata),
                    'excluded_nonclinical_cells': len(full_metadata) - len(metadata),
                    'clinical_donor_groups': int(metadata.donor_id.nunique()),
                    'target_cells': metadata.target_label.value_counts().to_dict(),
                    'target_donors': metadata.groupby('target_label').donor_id.nunique().to_dict(),
                    'marker_cell_types': metadata.cell_type.value_counts().to_dict(),
                    'timepoints': metadata.time_point.value_counts().to_dict(),
                    'clinical_libraries': int(metadata.library_id.nunique()),
                    'source_genes': len(var), 'exact_matched_master_genes': len(selected_genes),
                    'master_genes': len(genes), 'source_gene_fraction_matched': len(selected_genes) / len(var),
                    'master_gene_fraction_measured': len(selected_genes) / len(genes),
                    'full_clinical_RNA_count': raw_sum, 'matched_clinical_RNA_count': matched_sum,
                    'matched_clinical_RNA_fraction': matched_sum / raw_sum,
                    'per_cell_matched_RNA_fraction_quantiles': {str(q): float(coverage_table.matched_RNA_fraction.quantile(q)) for q in [0, .05, .5, .95, 1]},
                    'raw_count_full_pass_manifest_matched': len(metadata) == len(full_metadata),
                    'clinical_raw_count_and_nnz_match_completed_QC_metadata': True,
                    'clinical_observed_nnz': observed_nnz, 'clinical_observed_raw_count_sum': observed_sum,
                    'source_CSR_structure_matches_QC_manifest': True,
                    'nonclinical_reference_RNA_reread': False,
                    'RNA_annotation_limit': 'fixed broad marker labels, not author annotations; no external fitting',
                    'normalization': design['gene_mapping']}
        save(folder / 'gene_coverage.json', coverage)
        status('frozen_external_inference', dataset=key)
        metrics, donors, groups, embeddings = evaluate_frozen(model, readouts, metadata, classes)
        np.save(folder / 'cell_embeddings.npy', embeddings, allow_pickle=False)
        donors.to_csv(folder / 'donor_predictions.tsv', sep='\t', index=False)
        groups.to_csv(folder / 'group_predictions.tsv', sep='\t', index=False)
        save(folder / 'evaluation.json', metrics)
        cohorts[key] = {'status': 'complete', 'metrics': metrics, 'coverage': coverage,
                        'source_QC_manifest_sha256': sha(manifest_path), 'result_folder': str(folder)}
        row = summary_row(key, metrics, coverage)
        rows.append(row); del embeddings, readouts
    table = pd.DataFrame(rows)
    if len(table):
        table['conditional_BH_FDR'] = bh(table.conditional_exact_p)
        table['raw_SCZ_BH_FDR'] = bh(table.raw_SCZ_exact_p)
    table.to_csv(result / 'cohort_metrics.tsv', sep='\t', index=False)
    save(result / 'source_independence_audit.json', audits)
    fig, axes = plt.subplots(1, max(1, len(rows)), figsize=(6 * max(1, len(rows)), 4), squeeze=False)
    for ax, row in zip(axes[0], rows):
        donors = pd.read_csv(result / row['cohort'] / 'donor_predictions.tsv', sep='\t')
        for i, label in enumerate(['Control', 'SCZ']):
            part = donors.loc[donors.target_label.eq(label)]
            jitter = np.linspace(-.1, .1, len(part))
            ax.scatter(i + jitter, part.conditional_SCZ_probability, label=label, s=45)
            for x, (_, value) in zip(i + jitter, part.iterrows()):
                ax.annotate(value.donor_id, (x, value.conditional_SCZ_probability), xytext=(2, 3), textcoords='offset points', fontsize=6, rotation=25)
        ax.axhline(.5, ls='--', color='grey'); ax.set(xticks=[0, 1], xticklabels=['Control', 'SCZ'],
            ylabel='Conditional P(SCZ | Control or SCZ)', ylim=(-.03, 1.08),
            title=f"Frozen full-master v0 → {row['cohort']}\nDonor AUROC={row['conditional_SCZ_AUROC']:.3f}; n={row['donor_groups']}")
    fig.tight_layout(); fig.savefig(report / 'external_frozen_donor_scores.png', dpi=180); plt.close(fig)
    lines = ['# v0 고정 모델의 외부 SCZ 아틀라스 검증', '',
             f"작성: {datetime.now(ZoneInfo('Asia/Seoul')).isoformat(timespec='minutes')} · CPU, 모델 재학습 없음", '',
             '전체 뇌질환 통합본으로 학습한 primary seed의 E1·표준화·E2·14분류 Decoder를 모두 고정하고, 별도 연구의 공통 QC 통과 raw RNA를 입력했다. 이전 5개 아틀라스별 학습 모델이나 fold별 표준화는 사용하지 않았다.', '',
             '## 사전 고정한 범위와 중복 확인', '',
             '주 분석은 Notaras GSE184878과 Sebastian NRXN1 GSE228315의 임상 SCZ/Control donor다. Master의75개 자료 ID, 원 입력 명세의 GEO·capture ID, canonical/source donor ID와 namespace 제거 ID를 대조했다. 일치가 발견되지 않은 새 연구 자료에서만 예측했다. **유전자형으로 동일인 여부를 검증한 독립 donor라는 뜻은 아니다.**', '',
             'NRXN1의 engineered hESC는 임상 비교에서 제외했다. 같은 donor의 모든 시간·capture는 한 donor로 합쳤다. NDD·Jerber·KO의 기존 목표는 고정14분류 Decoder의 진단과 같지 않아 임상 외부 검증에 넣지 않았다.', '',
             '## 결과', '',
             '| 자료 | 세포 | Donor 그룹 | 조건부 SCZ AUROC | Raw SCZ AUROC | 조건부 BA | 조건부 Macro F1 | 원래14분류 정확도 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['cohort']} | {row['cells']:,} | {row['donor_groups']} | {row['conditional_SCZ_AUROC']:.3f} | {row['raw_SCZ_AUROC']:.3f} | {row['conditional_balanced_accuracy']:.3f} | {row['conditional_macro_F1']:.3f} | {row['original_14way_accuracy']:.3f} |")
    lines += ['', '![고정 모델의 외부 donor 점수](external_frozen_donor_scores.png)', '',
              '조건부 점수는 donor별14개 진단 확률 중 `P(SCZ)/(P(SCZ)+P(Control))`다. SCZ/Control 두 진단으로 선택지를 제한한 점수이므로 원래14분류의 성능과 구분한다. Raw SCZ AUROC는 같은 임상 donor에서 원래 SCZ 확률의 순위를 평가한다. 양성은 SCZ, cutoff는 사전 고정0.5이며 외부 자료로 조정하지 않았다.', '',
              '각 cohort의 `evaluation.json`에 원래14분류 confusion matrix, donor bootstrap95% 구간, 전체 가능한 donor 라벨 순열 검정을 남겼다. 주 검정군은 두 cohort의 조건부 AUROC이며 BH-FDR을 적용했다. Raw SCZ 점수는 별도 보조 검정군이다. 표본 수가7·8명으로 작고, 순열 검정은 donor 간 라벨 교환 가능성을 가정한다.', '',
              '## 입력 대응과 한계', '',
              'Canonical gene ID를 정확히 대응하고 중복 ID의 count를 먼저 합쳤다. 입력의 모든 RNA를 library-size 분모에 포함하되, prior와 대응되는 측정 gene으로만 발현 가중 평균을 냈다. 미측정 gene이나 새 gene vector를 추정하지 않았다. 각 자료의 `gene_coverage.json`과 세포별 count 보존 비율을 함께 제공한다.', '',
              'Broad cell type은 기존에 허용한 RNA marker 주석이다. GABA/Glut 뉴런만 대응하는 broad type으로 표시하고, 미성숙·계통 단위·Unknown은 별도 유형으로 남겼다. 저자 주석으로 검증됐다고 표시하지 않는다. Pooled 시간 비교는 donor 반복 수를 늘리지 않는다.', '',
              '**해석 범위:** 사후 뇌 중심의 학습 자료에서 배양 오가노이드로 옮기는 domain shift가 크다. NRXN1 자료는 질환과 deletion 상태가 함께 달라 SCZ 효과와 유전형 효과를 분리하지 못한다. 성능이 낮아도 graph/text 중 어느 부분이 원인인지는 이 검증만으로 결정할 수 없다. 높은 결과가 나와도 source·발달 상태·유전형 교란을 제거했다는 증거는 아니다.', '',
              f"설계·입력 해시: `{design_path}`", f"전체 외부 결과: `{result}`", '']
    section_path = report / 'component_section.json'
    save(section_path, {'title': '고정 모델의 외부 SCZ 아틀라스 검증',
                        'markdown': '\n'.join(lines), 'source_base': str(report)})
    if sha(checkpoint_path) != signature['checkpoint'] or sha(prior_path) != signature['prior'] or sha(prepared / 'train_mean.npy') != signature['train_mean'] or sha(prepared / 'train_std.npy') != signature['train_std']:
        raise RuntimeError('frozen full-master inputs changed during validation')
    final = {'complete': len(rows) == 2, 'status': 'complete' if len(rows) == 2 else 'partial_overlap_exclusion',
             'cohorts': cohorts, 'summary_metrics': table.to_dict('records'),
             'design_sha256': sha(design_path), 'frozen_inputs_unchanged': True,
             'no_external_fitting': True, 'report': str(root / 'reports/full_master_20261126/report.md'),
             'component_section': str(section_path),
             'figures': [str(report / 'external_frozen_donor_scores.png')],
             'completed_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
             'elapsed_seconds': time.monotonic() - started}
    save(final_path, final); save(status_path, {**final, 'pid': os.getpid()})
    save(report / 'manifest.json', final); save(report / 'status.json', {**final, 'pid': os.getpid()})
    print(json.dumps({'complete': final['complete'], 'report': final['report'], 'summary': final['summary_metrics']}, ensure_ascii=False), flush=True)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--augment-only', action='store_true', help='update figures/publication from complete local external results only')
    args = parser.parse_args()
    try:
        if not args.augment_only:
            run(args.root)
        augment_reports(args.root)
    except Exception as error:
        save(args.root / 'results/additional_validation_20261130/external/status.json',
             {'status': 'failed', 'complete': False, 'pid': os.getpid(), 'error': repr(error),
              'updated_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat()})
        save(args.root / 'reports/additional_validation_20261130/external/status.json',
             {'status': 'failed', 'complete': False, 'pid': os.getpid(), 'error': repr(error),
              'updated_KST': datetime.now(ZoneInfo('Asia/Seoul')).isoformat()})
        raise
