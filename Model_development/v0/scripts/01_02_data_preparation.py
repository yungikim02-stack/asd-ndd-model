"""Final-master-only metadata, donor splitting and bounded frozen-prior readouts.

This module never changes the master, its labels, or archived results. Row i of readouts.npy
is master row i, including cells excluded from diagnosis supervision. BioBERT /
GNN prior vectors are fixed and no diagnosis enters expression weighting.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Callable

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from anndata._io.specs import read_elem

HERE = Path(__file__).resolve().parents[1]
CORE_SOURCE = HERE / 'src'
MISSING = {'', 'na', 'nan', 'none', 'unknown', 'not available', 'not reported', '<na>'}
AMBIGUOUS_LABELS = MISSING | {'yes', 'no', '0', '1', 'case', 'patient', 'disease', 'affected'}
ALIASES = {
    'control': 'Control', 'normal': 'Control', 'ctl': 'Control', 'healthy control': 'Control',
    'asd': 'ASD', 'autism': 'ASD', 'autism spectrum disorder': 'ASD',
    'dup15q': 'Dup15q', '15q duplication syndrome': 'Dup15q',
    'ad': 'AD', 'alzheimer disease': 'AD', "alzheimer's disease": 'AD',
    'pd': 'PD', 'parkinson disease': 'PD', "parkinson's disease": 'PD',
    'als': 'ALS', 'amyotrophic lateral sclerosis': 'ALS',
    'ftd': 'FTD', 'frontotemporal dementia': 'FTD',
    'scz': 'SCZ', 'schizophrenia': 'SCZ', 'bd': 'BD', 'bipolar disorder': 'BD',
    'mdd': 'MDD', 'major depressive disorder': 'MDD', 'ptsd': 'PTSD',
    'post-traumatic stress disorder': 'PTSD', 'ms': 'MS', 'multiple sclerosis': 'MS',
    'dementia': 'Dementia', 'psp': 'PSP', 'progressive supranuclear palsy': 'PSP',
    'pick disease': 'Pick', "pick's disease": 'Pick', 'pick': 'Pick',
    'c9-als': 'ALS', 'c9 als': 'ALS', 'c9als': 'ALS',
    'c9-ftd': 'FTD', 'c9 ftd': 'FTD', 'c9ftd': 'FTD',
    'msa': 'MSA', 'multiple system atrophy': 'MSA',
    'hd': 'HD', 'huntington disease': 'HD', "huntington's disease": 'HD',
    'epilepsy': 'Epilepsy', 'aud': 'AUD', 'alcohol use disorder': 'AUD',
    'dlb': 'DLB', 'dementia with lewy bodies': 'DLB', 'lewy body dementia': 'DLB',
    'pdd': 'PDD', 'parkinson disease dementia': 'PDD', "parkinson's disease dementia": 'PDD',
}

# Only exact source strings (case-insensitive, whitespace stripped) are mapped.
# No cluster number, generic "neuron", or marker substring implies a subtype.
CELL_TYPE_ALIASES = {
    'Excitatory_neuron': ['Excitatory', 'Excitatory neuron', 'Excitatory neurons',
        'Excitatory_neuron', 'Excitatory_neurons', 'Exc', 'Ex', 'ExN', 'ExNeu',
        'Glutamatergic', 'Glutamatergic neuron', 'Glutamatergic neurons', 'GLU',
        'L2/3', 'L4', 'L5/6', 'L5/6-CC', 'L5/6-CThal', 'L2/3 IT', 'L4 IT',
        'L4/5 IT', 'L5 IT', 'L5 ET', 'L5/6 NP', 'L6 IT', 'L6 IT Car3', 'L6 CT', 'L6b'],
    'Inhibitory_neuron': ['Inhibitory', 'Inhibitory neuron', 'Inhibitory neurons',
        'Inhibitory_neuron', 'Inhibitory_neurons', 'Inh', 'In', 'InN', 'InNeu',
        'GABAergic', 'GABAergic neuron', 'GABAergic neurons', 'GABA',
        'IN-VIP', 'IN-SST', 'IN-PV', 'IN-SV2C', 'Pvalb', 'Sst', 'Vip', 'Lamp5',
        'Pax6', 'Sncg', 'Sst Chodl', 'Lamp5 Lhx6'],
    'Astrocyte': ['Astrocyte', 'Astrocytes', 'Ast', 'Astro', 'AST', 'AST-PP', 'AST-FB'],
    'Oligodendrocyte': ['Oligodendrocyte', 'Oligodendrocytes', 'Oligo', 'Oli', 'OL'],
    'OPC': ['OPC', 'Oligodendrocyte precursor cell', 'Oligodendrocyte precursor cells',
        'Oligodendrocyte progenitor cell', 'Oligodendrocyte progenitor cells', 'OPCs'],
    'Microglia': ['Microglia', 'Microglial', 'Microglial cell', 'Microglial cells', 'Mic', 'MG'],
    'CNS_macrophage': ['Central nervous system macrophage'],
    'Endothelial': ['Endothelial', 'Endothelial cell', 'Endothelial cells', 'Endo', 'End'],
    'Pericyte': ['Pericyte', 'Pericytes', 'Per'],
    'Vascular_smooth_muscle': ['Vascular smooth muscle cell', 'Vascular smooth muscle cells', 'VLMC/SMC', 'SMC'],
    'VLMC': ['VLMC', 'Vascular leptomeningeal cell', 'Vascular leptomeningeal cells'],
    'Immune': ['T cell', 'T cells', 'B cell', 'B cells', 'Lymphocyte', 'Lymphocytes', 'Leukocyte'],
    'Vascular_mural': ['Mural cell'],
    'Ependymal': ['Ependymal', 'Ependymal cell', 'Ependymal cells'],
}
REGION_ALIASES = {
    'Cerebral_cortex': ['Cortex', 'Cerebral cortex', 'cerebral cortical region',
        'PFC', 'Prefrontal cortex', 'DLPFC', 'Dorsolateral prefrontal cortex',
        'dlPFC', 'ACC', 'Anterior cingulate cortex', 'MTG', 'Middle temporal gyrus',
        'M1', 'Primary motor cortex', 'Motor cortex', 'Frontal cortex', 'FC',
        'Temporal cortex', 'Parietal cortex', 'Occipital cortex', 'BA9', 'BA10', 'BA46',
        'Primary visual cortex', 'Entorhinal cortex', 'Superior frontal gyrus'],
    'Hippocampus': ['Hippocampus', 'Hippocampal formation', 'HPC', 'CA1', 'CA3', 'Dentate gyrus'],
    'Striatum': ['Striatum', 'Putamen', 'Caudate', 'Caudate nucleus', 'Nucleus accumbens'],
    'Globus_pallidus': ['Globus pallidus', 'Globus pallidus interna', 'Globus pallidus internus', 'Medial globus pallidus', 'GPi', 'GPe'],
    'Substantia_nigra': ['Substantia nigra', 'Substantia nigra pars compacta', 'SN', 'SNpc'],
    'Brainstem': ['Brainstem', 'Medulla', 'Pons', 'Dorsal motor nucleus of vagus', 'Dorsal motor nucleus of vagus nerve', 'DMV'],
    'Thalamus': ['Thalamus'], 'Hypothalamus': ['Hypothalamus'],
    'Cerebellum': ['Cerebellum', 'Cerebellar cortex'],
    'Spinal_cord': ['Spinal cord', 'Cervical spinal cord', 'Lumbar spinal cord'],
    'Cortical_organoid': ['Cortical organoid', 'Cortical organoids', 'Forebrain organoid'],
}


def _json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''): digest.update(block)
    return digest.hexdigest()


def _order_sha(values):
    return hashlib.sha256('\n'.join(map(str, values)).encode()).hexdigest()


def _text(value):
    return '' if pd.isna(value) else str(value).strip()


def _bool(values, name):
    mapping = {True: True, False: False, 1: True, 0: False,
        'True': True, 'False': False, 'true': True, 'false': False, '1': True, '0': False}
    answer = values.map(mapping)
    if answer.isna().any(): raise ValueError(f'{name} must contain explicit true/false values')
    return answer.astype(bool)


def clinical_label(value, basis=''):
    """Return (canonical atomic label, semantic status), without guessing labels."""
    text = _text(value); domain = _text(basis).lower()
    if text.lower() in AMBIGUOUS_LABELS: return '', 'unknown_or_ambiguous'
    if any(token in (text + ' ' + domain).lower() for token in ('patholog', 'braak', 'cerad', 'amyloid positive')):
        return '', 'pathology_only'
    parts = [p.strip() for p in re.split(r'\|\|?|;|\s+and\s+|\s*\+\s*|/', text, flags=re.I) if p.strip()]
    labels = sorted(set(ALIASES.get(p.lower(), p) for p in parts))
    if len(labels) != 1: return '', 'multiple_diagnoses'
    if labels[0] not in set(ALIASES.values()): return '', 'unresolved_clinical_semantics'
    return labels[0], 'single_clinical_label'


def _exact_mapping(values, aliases):
    lookup = {raw.strip().casefold(): broad for broad, names in aliases.items() for raw in names}
    return values.map(lambda v: lookup.get(_text(v).casefold(), 'Unknown'))


def _split_counts(n, ratios, exploratory=False, minimum_split_donors=(2, 2, 2)):
    raw = n * np.asarray(ratios, dtype=float); counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts), kind='stable')[:n - int(counts.sum())]: counts[i] += 1
    minima = np.asarray(minimum_split_donors, dtype=int)
    if minima.shape != (3,) or (minima < 1).any(): raise ValueError('three positive split donor minima required')
    if n < int(minima.sum()): raise ValueError('insufficient donors for nonempty train/validation/test')
    for i in range(3):
        while counts[i] < minima[i]:
            donors = np.where(counts > minima)[0]
            j = int(donors[np.argmax(counts[donors] - raw[donors])])
            counts[j] -= 1; counts[i] += 1
    return tuple(map(int, counts))


def prepare_metadata(obs, *, seed=20261126, ratios=(.7, .2, .1), min_class_donors=10,
                     dup15q_min_donors=6, minimum_split_donors=(2, 2, 2),
                     classification_min_cells=None):
    """Copy original fields, add model-only labels/flags and source-donor splits.

    Every known canonical/source donor receives at most one split across all
    assays, areas and annotations. Unmapped/multimorbid/pathology-only/rare cells
    remain in the returned table with explicit exclusion reasons.
    """
    required = {'donor_id', 'diagnosis', 'label_known', 'cell_type_original', 'region',
        'donor_id_available', 'donor_diagnosis_heterogeneous', 'single_diagnosis_donor_eligible'}
    if not required <= set(obs): raise ValueError(f'master metadata missing {sorted(required - set(obs))}')
    if len(ratios) != 3 or min(ratios) <= 0 or not np.isclose(sum(ratios), 1):
        raise ValueError('three positive split ratios must sum to one')
    if min_class_donors < 6 or dup15q_min_donors < 6: raise ValueError('class support minima are too small')
    minimum_split_donors = tuple(map(int, minimum_split_donors))
    if len(minimum_split_donors) != 3 or min(minimum_split_donors) < 1:
        raise ValueError('three positive split donor minima required')
    if classification_min_cells is not None and classification_min_cells < 1:
        raise ValueError('classification_min_cells must be positive')
    frame = obs.copy()
    reserved = {'master_row', 'class_label', 'class_index', 'broad_cell_type', 'coarse_region',
        'supervised_eligible', 'supcon_eligible', 'supervision_exclusion_reason', 'model_split',
        'clinical_label_status', 'source_person_identity_uncertain', 'exploratory_rare_class', 'class_support_status'}
    if reserved & set(frame): raise ValueError('model fields already exist; refusing to overwrite original metadata')
    frame['master_row'] = np.arange(len(frame), dtype=np.int64)
    if 'cell_id' not in frame: frame['cell_id'] = frame.index.astype(str)
    if frame.cell_id.isna().any() or frame.cell_id.astype(str).str.strip().eq('').any() or not frame.cell_id.astype(str).is_unique:
        raise ValueError('master cell IDs must be nonempty and unique')
    donor = frame.donor_id.map(_text)
    donor_available = _bool(frame.donor_id_available, 'donor_id_available') & ~donor.str.lower().isin(MISSING)
    heterogeneous = _bool(frame.donor_diagnosis_heterogeneous, 'donor_diagnosis_heterogeneous')
    allowed = _bool(frame.single_diagnosis_donor_eligible, 'single_diagnosis_donor_eligible')
    known = _bool(frame.label_known, 'label_known')
    # Avoid eagerly allocating a multi-million-row object default when the
    # original column already exists. Repeated clinical tuples share a cache.
    blank = None
    def empty_column():
        nonlocal blank
        if blank is None:
            blank = pd.Series(pd.Categorical.from_codes(np.zeros(len(frame), dtype=np.int8), ['']), index=frame.index)
        return blank
    basis = frame['diagnosis_basis'] if 'diagnosis_basis' in frame else empty_column()
    @lru_cache(maxsize=None)
    def semantics_for(label, kind): return clinical_label(label, kind)
    semantics = [semantics_for(_text(label), _text(kind)) for label, kind in zip(frame.diagnosis, basis)]
    frame['class_label'] = [v[0] for v in semantics]
    frame['clinical_label_status'] = [v[1] for v in semantics]
    del semantics
    frame['broad_cell_type'] = _exact_mapping(frame.cell_type_original, CELL_TYPE_ALIASES)
    frame['coarse_region'] = _exact_mapping(frame.region, REGION_ALIASES)
    status = (frame['donor_mapping_status'] if 'donor_mapping_status' in frame else empty_column()).map(_text)
    uncertain = status.str.lower().str.contains('unresolved|uncertain|ambiguous|unmapped|unknown|inferred_from_library', regex=True)
    if 'source_cross_assay_donor_link_unresolved' in frame:
        uncertain |= _bool(frame.source_cross_assay_donor_link_unresolved, 'source_cross_assay_donor_link_unresolved')
    frame['source_person_identity_uncertain'] = uncertain
    reasons = pd.Series('', index=frame.index, dtype=object)
    for mask, reason in [
        (~donor_available, 'unknown_donor'), (uncertain, 'unresolved_source_person_identity'),
        (~known, 'unknown_diagnosis'), (heterogeneous, 'heterogeneous_donor_diagnosis'),
        (~allowed, 'master_donor_ineligible'),
        (frame.clinical_label_status.ne('single_clinical_label'), 'non_single_clinical_label')]:
        reasons.loc[mask & reasons.eq('')] = reason
    # Recheck model-canonical labels: no majority label assignment is permitted.
    candidate = reasons.eq('')
    clinical_pairs = pd.DataFrame({'_donor': donor[candidate], 'class_label': frame.loc[candidate, 'class_label']})
    clinical_per_donor = clinical_pairs.groupby('_donor', observed=True).class_label.nunique()
    conflict_donors = clinical_per_donor[clinical_per_donor > 1].index
    reasons.loc[donor.isin(conflict_donors)] = 'heterogeneous_model_clinical_labels'
    candidate = reasons.eq('')
    if classification_min_cells is not None:
        group_frame = frame.loc[candidate, ['broad_cell_type', 'coarse_region']].copy()
        group_frame['_donor'] = donor[candidate]
        group_sizes = group_frame.groupby(['_donor', 'broad_cell_type', 'coarse_region'], observed=True, dropna=False)._donor.transform('size')
        reasons.loc[group_sizes.index[group_sizes.lt(classification_min_cells)]] = 'insufficient_classification_group_cells'
        del group_frame, group_sizes
        candidate = reasons.eq('')
    clinical_pairs = pd.DataFrame({'_donor': donor[candidate], 'class_label': frame.loc[candidate, 'class_label']})
    donor_labels = clinical_pairs.groupby('_donor', observed=True).class_label.first()
    del clinical_pairs
    support = donor_labels.value_counts().to_dict()
    retained = [label for label, n in support.items() if n >= max(min_class_donors, sum(minimum_split_donors)) or
        (label == 'Dup15q' and n >= max(dup15q_min_donors, sum(minimum_split_donors)))]
    priority = {'Control': 0, 'ASD': 1, 'Dup15q': 2}
    retained.sort(key=lambda v: (priority.get(v, 3), v))
    label_index = {label: i for i, label in enumerate(retained)}
    reasons.loc[candidate & ~frame.class_label.isin(retained)] = 'insufficient_class_donor_support'
    rng = np.random.default_rng(seed); rows = []; class_support = []
    for label in sorted(support, key=lambda v: (priority.get(v, 3), v)):
        donors = np.array(sorted(donor_labels[donor_labels.eq(label)].index), dtype=object)
        n = len(donors); exploratory = label == 'Dup15q' and n < min_class_donors
        counts = (0, 0, 0)
        if label in label_index:
            rng.shuffle(donors); counts = _split_counts(n, ratios, exploratory, minimum_split_donors)
            roles = np.repeat(['train', 'val', 'test'], counts)
            rows.extend({'donor_id': str(d), 'class_label': label, 'class_index': label_index[label],
                'split': str(role), 'exploratory_rare_class': exploratory} for d, role in zip(donors, roles))
        class_support.append({'class_label': label, 'eligible_donors_before_class_minimum': n,
            'included_in_supervision': label in label_index, 'exploratory_rare_class': exploratory,
            'train_donors': counts[0], 'val_donors': counts[1], 'test_donors': counts[2],
            'small_test_support': 0 < counts[2] < 5,
            'support_rule': f'>={dup15q_min_donors if exploratory else min_class_donors} donors; ratio={list(ratios)}; train/val/test minima={list(minimum_split_donors)}'})
    splits = pd.DataFrame(rows, columns=['donor_id', 'class_label', 'class_index', 'split', 'exploratory_rare_class'])
    split_map = dict(zip(splits.donor_id, splits.split))
    frame['model_split'] = donor.map(split_map).fillna('readout_only')
    frame['class_index'] = frame.class_label.map(label_index).fillna(-1).astype(np.int64)
    frame['exploratory_rare_class'] = frame.class_label.eq('Dup15q') & (support.get('Dup15q', 0) < min_class_donors) & frame.class_index.ge(0)
    frame['class_support_status'] = np.where(frame.class_index.lt(0), 'excluded_or_below_class_minimum',
        np.where(frame.exploratory_rare_class, 'exploratory_rare_Dup15q', 'main_class'))
    frame['supervision_exclusion_reason'] = reasons
    frame['supervised_eligible'] = reasons.eq('') & frame.model_split.ne('readout_only')
    frame['supcon_eligible'] = frame.supervised_eligible & frame.broad_cell_type.ne('Unknown') & frame.coarse_region.ne('Unknown')
    # Original columns/dtypes remain untouched. Only repetitive new model
    # annotations use categorical storage on the full multi-million-cell table.
    for name in ['class_label', 'clinical_label_status', 'broad_cell_type', 'coarse_region',
            'model_split', 'class_support_status', 'supervision_exclusion_reason']:
        frame[name] = pd.Categorical(frame[name])
    report = {'schema_version': 1, 'seed': seed, 'ratios': list(ratios),
        'minimum_class_donors': min_class_donors, 'dup15q_minimum_donors': dup15q_min_donors,
        'minimum_split_donors': list(minimum_split_donors), 'classification_min_cells': classification_min_cells,
        'class_to_index': label_index, 'num_classes': len(label_index), 'class_support': class_support,
        'master_cells': len(frame), 'encoded_cells': len(frame),
        'supervised_cells': int(frame.supervised_eligible.sum()), 'supcon_eligible_cells': int(frame.supcon_eligible.sum()),
        'exclusion_cell_counts': {str(k): int(v) for k, v in reasons[reasons.ne('')].value_counts().items()},
        'unknown_broad_cell_type_cells': int(frame.broad_cell_type.eq('Unknown').sum()),
        'unknown_coarse_region_cells': int(frame.coarse_region.eq('Unknown').sum()),
        'source_person_identity_uncertain_cells': int(uncertain.sum()),
        'crossstudy_identity_limitation': 'Source/canonical donor groups are split together. Cross-biobank independent-person identity is not genotype-verified; this is not resolved by a new namespace.',
        'metadata_original_values_preserved': True, 'no_donor_majority_label': True,
        'clinical_aliases': ALIASES, 'exact_broad_cell_type_aliases': CELL_TYPE_ALIASES,
        'exact_coarse_region_aliases': REGION_ALIASES,
        'class_cell_counts': {str(k): int(v) for k, v in frame.loc[frame.supervised_eligible].class_label.value_counts().items()}}
    return frame, splits, report


def import_base_models():
    """Load the model core from the current v0 source directory."""
    source = str(CORE_SOURCE.resolve())
    if source not in sys.path: sys.path.insert(0, source)
    module = importlib.import_module('biobert_graph_contrastive.model')
    if Path(module.__file__).resolve() != CORE_SOURCE / 'biobert_graph_contrastive/model.py':
        raise RuntimeError('model module resolved outside the v0 source path')
    return module


def load_gene_prior(path):
    """Read frozen npz(gene_ids,embeddings), npy+genes.tsv, or v1 first_encoder.pt."""
    path = Path(path).resolve()
    if path.is_dir(): path = path / 'gene_embeddings.npy'
    if path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as data:
            gene_key = 'gene_ids' if 'gene_ids' in data else 'genes'
            feature_key = 'embeddings' if 'embeddings' in data else 'gene_embeddings'
            genes = data[gene_key].astype(str); values = np.asarray(data[feature_key], dtype=np.float32)
        provenance = {'path': str(path), 'sha256': _sha(path), 'format': 'frozen_npz'}
    elif path.suffix == '.npy':
        axes = path.with_name('genes.tsv')
        table = pd.read_csv(axes, sep='\t', keep_default_na=False)
        if 'gene_id' not in table: raise ValueError('genes.tsv requires gene_id')
        genes = table.gene_id.to_numpy(dtype=str); values = np.load(path, allow_pickle=False)
        provenance = {'path': str(path), 'sha256': _sha(path), 'gene_axes': str(axes), 'gene_axes_sha256': _sha(axes), 'format': 'frozen_npy'}
    elif path.suffix == '.pt':
        import_base_models()
        load_prior = importlib.import_module('biobert_graph_contrastive.pipeline').load_prior
        prior, gene_ids, checkpoint = load_prior(path, device='cpu')
        genes = np.asarray(gene_ids, dtype=str); values = prior().cpu().numpy()
        provenance = {'path': str(path), 'sha256': _sha(path), 'format': 'v1_pretrained_checkpoint', 'pretraining_updates': checkpoint['updates']}
    else: raise ValueError('prior must be frozen npz, gene_embeddings.npy directory, or first_encoder.pt')
    if values.ndim != 2 or values.shape[0] != len(genes) or len(set(genes)) != len(genes):
        raise ValueError('prior genes must be unique and match the embedding rows')
    if not np.isfinite(values).all() or values.shape[1] < 1 or (np.linalg.norm(values, axis=1) == 0).any():
        raise ValueError('each prior gene needs a finite nonzero fixed vector')
    return genes, np.asarray(values, dtype=np.float32), provenance


def sparse_expression_readout(counts, gene_embeddings, *, device='cuda:0'):
    """Sparse equivalent of v1 expression_weighted_readout, full RNA denominator."""
    counts = sparse.csr_matrix(counts, copy=True); counts.sum_duplicates(); counts.eliminate_zeros()
    data = counts.data
    if data.size and (not np.isfinite(data).all() or (data < 0).any() or (data != np.rint(data)).any()):
        raise ValueError('readouts require finite nonnegative integer raw RNA counts')
    embeddings = torch.as_tensor(gene_embeddings, dtype=torch.float32, device=device)
    if counts.shape[1] != len(embeddings) or not torch.isfinite(embeddings).all():
        raise ValueError('count feature order/dimension must equal the frozen prior')
    totals = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    if (totals <= 0).any(): raise ValueError('every master cell must have positive full-gene RNA counts')
    with torch.no_grad():
        values = torch.as_tensor(counts.data.astype(np.float32), device=device)
        row_totals = torch.as_tensor(totals, dtype=torch.float32, device=device)
        row_lengths = torch.as_tensor(np.diff(counts.indptr), device=device, dtype=torch.long)
        weights = torch.log1p(values * torch.repeat_interleave(10000. / row_totals, row_lengths))
        matrix = torch.sparse_csr_tensor(torch.as_tensor(counts.indptr.astype(np.int64), device=device),
            torch.as_tensor(counts.indices.astype(np.int64), device=device), weights,
            size=counts.shape, device=device)
        weighted = torch.sparse.mm(matrix, embeddings)
        denominator = torch.zeros(len(totals), dtype=weights.dtype, device=device)
        denominator.scatter_add_(0, torch.repeat_interleave(torch.arange(len(totals), device=device), row_lengths), weights)
        result = weighted / denominator[:, None]
        if not torch.isfinite(result).all(): raise RuntimeError('nonfinite sparse readouts')
    return result.cpu().numpy(), totals


def iter_csr_chunks(node, *, max_nnz=8_000_000, max_rows=8192):
    """Yield start,stop,CSR using at most max_nnz stored entries per block."""
    if node.attrs.get('encoding-type') != 'csr_matrix': raise ValueError('final master X must be CSR')
    if max_nnz < 1 or max_nnz > 8_000_000 or max_rows < 1: raise ValueError('require 1..8M nnz and positive row chunk')
    shape = tuple(map(int, node.attrs['shape'])); start = 0
    while start < shape[0]:
        stop = min(shape[0], start + max_rows)
        pointers = np.asarray(node['indptr'][start:stop + 1], dtype=np.int64)
        fit = int(np.searchsorted(pointers - pointers[0], max_nnz, side='right') - 1)
        if fit < 1: raise ValueError('one RNA cell exceeds the approved nnz block bound')
        stop = start + fit; pointers = pointers[:fit + 1]; first, last = int(pointers[0]), int(pointers[-1])
        matrix = sparse.csr_matrix((np.asarray(node['data'][first:last]),
            np.asarray(node['indices'][first:last], dtype=np.int64), pointers - first), shape=(fit, shape[1]))
        yield start, stop, matrix
        start = stop


def fit_train_standardizer(readouts, metadata, *, chunk_rows=8192, minimum_std=1e-3):
    """Population mean/std: equal donors, equal donor/type/region groups, equal cells.

    Both passes touch only supervised training rows. Validation/test/readout-only
    rows never contribute to fitting, even when their donor has a known label.
    """
    if len(readouts) != len(metadata) or readouts.ndim != 2: raise ValueError('readout/metadata rows disagree')
    selected = metadata.supervised_eligible.astype(bool) & metadata.model_split.eq('train')
    subset = metadata.loc[selected, ['donor_id', 'broad_cell_type', 'coarse_region']].copy()
    if subset.empty: raise ValueError('no supervised training cells for train-only standardization')
    keys = ['donor_id', 'broad_cell_type', 'coarse_region']
    group_cells = subset.groupby(keys, observed=True, dropna=False).donor_id.transform('size').to_numpy(dtype=float)
    groups = subset.drop_duplicates(keys).groupby('donor_id', observed=True).size()
    n_donors = len(groups)
    weight = np.zeros(len(metadata), dtype=np.float64)
    weight[np.flatnonzero(selected.to_numpy())] = 1. / (n_donors * subset.donor_id.map(groups).to_numpy(dtype=float) * group_cells)
    mean = np.zeros(readouts.shape[1], dtype=np.float64); mass = 0.
    for start in range(0, len(readouts), chunk_rows):
        stop = min(len(readouts), start + chunk_rows); w = weight[start:stop]; keep = w > 0
        if not keep.any(): continue
        x = np.asarray(readouts[start:stop][keep], dtype=np.float64)
        if not np.isfinite(x).all(): raise ValueError('nonfinite train readouts')
        mean += (x * w[keep, None]).sum(axis=0); mass += float(w.sum())
    mean /= mass; variance = np.zeros_like(mean)
    for start in range(0, len(readouts), chunk_rows):
        stop = min(len(readouts), start + chunk_rows); w = weight[start:stop]; keep = w > 0
        if keep.any():
            delta = np.asarray(readouts[start:stop][keep], dtype=np.float64) - mean
            variance += (delta * delta * w[keep, None]).sum(axis=0)
    raw_std = np.sqrt(variance / mass); std = np.maximum(raw_std, minimum_std)
    report = {'fitted_split': 'train', 'fitted_cells': int(selected.sum()), 'fitted_donors': n_donors,
        'fitted_donor_type_region_groups': len(subset.drop_duplicates(keys)), 'weight_sum': mass,
        'weighting': 'equal donors; equal type x region groups within donor; equal cells within group',
        'minimum_std': minimum_std, 'clamped_dimensions': int((raw_std < minimum_std).sum()),
        'validation_or_test_fitted': False, 'training_donor_ids_sha256': _order_sha(sorted(groups.index))}
    return mean.astype(np.float32), std.astype(np.float32), report


def require_final_master(master_path, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get('complete') is not True or manifest.get('regression_test_bypass') is True:
        raise ValueError('final integration manifest.complete must be true before real readouts/training')
    merged = manifest.get('merge', manifest)
    if merged.get('complete') is not True: raise ValueError('count merge is not complete')
    declared = merged.get('output', manifest.get('output'))
    if not declared or Path(declared).resolve() != Path(master_path).resolve():
        raise ValueError('master path differs from the completed final integration manifest')
    if merged.get('counts_location') != 'X' or merged.get('normalization') != 'none':
        raise ValueError('master must have unnormalized raw counts in X')
    if manifest.get('status') in {'complete_regression_fixture', 'blocked', 'failed'}:
        raise ValueError('fixture/blocked/failed integrations are not final real masters')
    return manifest, merged


def guard_physical_gpu0(device):
    """A logical cuda:0 must be masked to physical GPU0, including UUID masks."""
    if str(device) == 'cpu': return
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if str(device) != 'cuda:0': raise ValueError('readouts require cuda:0 mapped to physical GPU0')
    if visible != '0':
        if not visible.startswith('GPU-'): raise ValueError('CUDA_VISIBLE_DEVICES must select physical GPU0 only')
        result = subprocess.run(['nvidia-smi', '--id=0', '--query-gpu=uuid', '--format=csv,noheader'],
            check=True, capture_output=True, text=True, timeout=10)
        if visible != result.stdout.strip(): raise ValueError('CUDA_VISIBLE_DEVICES UUID is not physical GPU0')
    if not torch.cuda.is_available(): raise RuntimeError('GPU 0 requested but CUDA unavailable')
    torch.cuda.set_device(0)


def metadata_policy(config_path, master_path, final_manifest_path, seed):
    """Resolve every donor-support/split choice once and record the exact source."""
    config = json.loads(Path(config_path).read_text()) if config_path is not None else {}
    if config:
        if config.get('model_name') != 'v0' or config.get('physical_gpu') != 0:
            raise ValueError('readout configuration must name v0 on physical GPU0')
        if Path(config['master_h5ad']).resolve() != Path(master_path).resolve() or Path(config['master_manifest']).resolve() != Path(final_manifest_path).resolve():
            raise ValueError('readout inputs differ from the configured master/manifest')
    resolved_seed = int(config.get('primary_seed', 20261126)) if seed is None else int(seed)
    if config and resolved_seed != int(config['primary_seed']):
        raise ValueError('prepared split seed must equal the prespecified primary_seed')
    policy = {'seed': resolved_seed, 'ratios': list(config.get('donor_split_ratio', [.7, .2, .1])),
        'min_class_donors': int(config.get('minimum_class_donors', 10)),
        'dup15q_min_donors': int(config.get('dup15q_exploratory_minimum_donors', 6)),
        'minimum_split_donors': [int(config.get(f'minimum_{role}_donors_per_class', 2)) for role in ['train', 'val', 'test']],
        'classification_min_cells': int(config.get('classification_min_cells', 3)) if config else None}
    source = {'config_path': str(Path(config_path).resolve()) if config_path is not None else None,
        'config_sha256': _sha(config_path) if config_path is not None else None,
        'effective_metadata_policy': policy}
    return policy, source


def prepare_readouts(master_path, final_manifest_path, gene_prior_path, output_dir, *,
                     device='cuda:0', max_nnz=8_000_000, metadata=None,
                     seed=None, progress: Callable | None = None, config_path=None):
    """Gate final completion, encode every master row, fit train-only scale, commit."""
    master_path = Path(master_path).resolve(); output = Path(output_dir).resolve()
    final, merge = require_final_master(master_path, final_manifest_path)
    before = master_path.stat()
    source_identity = {'bytes': before.st_size, 'mtime_ns': before.st_mtime_ns, 'inode': before.st_ino}
    final_manifest_sha256 = _sha(final_manifest_path)
    policy, policy_source = metadata_policy(config_path, master_path, final_manifest_path, seed)
    seed = policy['seed']
    if str(device).startswith('cuda'):
        if str(device) != 'cuda:0': raise ValueError('this authorized run uses GPU 0 only')
    genes, prior, provenance = load_gene_prior(gene_prior_path)
    output.mkdir(parents=True, exist_ok=True)
    completed_path = output / 'preparation_manifest.json'
    if completed_path.exists():
        completed = json.loads(completed_path.read_text())
        if (completed.get('complete') is not True or completed.get('master') != str(master_path)
                or completed.get('master_file_identity') != source_identity
                or completed.get('final_integration_manifest_sha256') != final_manifest_sha256
                or completed.get('prior') != provenance or completed.get('split_seed') != seed
                or completed.get('metadata_policy') != policy_source):
            raise ValueError('existing prepared outputs belong to another master/prior/split policy')
        for name, record in completed['files'].items():
            if _sha(output / name) != record['sha256']:
                raise ValueError(f'existing prepared output changed: {name}')
        return completed
    guard_physical_gpu0(device)
    if any((output / p).exists() for p in ['preparation_manifest.json', 'readouts.npy', 'readouts.npy.partial']):
        raise FileExistsError('readout output already exists; do not overwrite prepared data')
    with h5py.File(master_path, 'r') as handle:
        var = read_elem(handle['var']); master_genes = var.index.astype(str).to_numpy()
        if not np.array_equal(master_genes, genes):
            raise ValueError('frozen prior must cover the exact full master gene universe in identical order')
        node = handle['X']; shape = tuple(map(int, node.attrs['shape']))
        if list(shape) != list(merge.get('shape', [])): raise ValueError('master shape differs from final manifest')
        if merge.get('var_order_sha256') and _order_sha(master_genes) != merge['var_order_sha256']:
            raise ValueError('master gene order hash differs from manifest')
        if metadata is None:
            source_obs = read_elem(handle['obs'])
            metadata, splits, support = prepare_metadata(source_obs, **policy)
            del source_obs
        else:
            # Supplying metadata still requires the same frozen source-row order.
            source_index = read_elem(handle['obs'])[[]].index.astype(str)
            if len(metadata) != shape[0] or not np.array_equal(metadata.cell_id.astype(str), source_index):
                raise ValueError('supplied metadata does not match master row order')
            metadata, splits, support = prepare_metadata(metadata, **policy)
        if len(metadata) != shape[0]: raise ValueError('metadata row count differs from count matrix')
        if support['num_classes'] < 2: raise ValueError('fewer than two sufficiently supported clinical classes')
        if merge.get('obs_order_sha256') and _order_sha(metadata.cell_id) != merge['obs_order_sha256']:
            raise ValueError('master cell order hash differs from manifest')
        metadata.to_csv(output / 'metadata.tsv.gz', sep='\t', index=False, compression='gzip')
        splits.to_csv(output / 'donor_splits.tsv', sep='\t', index=False)
        _json(output / 'class_support.json', support)
        _json(output / 'splits.json', {f'{role}_donors': sorted(splits.loc[splits.split.eq(role), 'donor_id']) for role in ['train', 'val', 'test']})
        target = output / 'readouts.npy.partial'; sizes_target = output / 'library_sizes.npy.partial'
        readouts = np.lib.format.open_memmap(target, mode='w+', dtype=np.float32, shape=(shape[0], prior.shape[1]))
        sizes = np.lib.format.open_memmap(sizes_target, mode='w+', dtype=np.float64, shape=(shape[0],))
        embeddings = torch.as_tensor(prior, dtype=torch.float32, device=device)
        processed = 0; observed_max_nnz = 0; observed_nnz = 0; observed_count_sum = 0
        for start, stop, counts in iter_csr_chunks(node, max_nnz=max_nnz):
            values, totals = sparse_expression_readout(counts, embeddings, device=device)
            readouts[start:stop] = values; sizes[start:stop] = totals
            processed = stop; observed_max_nnz = max(observed_max_nnz, counts.nnz)
            observed_nnz += int(counts.nnz); observed_count_sum += int(totals.sum())
            if progress is not None: progress({'stage': 'readouts', 'processed_cells': stop, 'total_cells': shape[0], 'chunk_nnz': counts.nnz})
        if processed != shape[0]: raise RuntimeError('readout row accounting incomplete')
        if 'raw_count_sum' in merge and observed_count_sum != int(merge['raw_count_sum']):
            raise RuntimeError('observed full-gene raw RNA sum differs from final merge manifest')
        if 'nnz' in merge and observed_nnz != int(merge['nnz']):
            raise RuntimeError('observed count storage nnz differs from final merge manifest')
        readouts.flush(); sizes.flush()
    after = master_path.stat()
    if source_identity != {'bytes': after.st_size, 'mtime_ns': after.st_mtime_ns, 'inode': after.st_ino} or _sha(final_manifest_path) != final_manifest_sha256:
        raise RuntimeError('final master/manifest changed while readouts were being generated')
    if config_path is not None and _sha(config_path) != policy_source['config_sha256']:
        raise RuntimeError('readout configuration changed while preparing data')
    mean, std, scaling = fit_train_standardizer(readouts, metadata)
    np.save(output / 'train_mean.npy', mean, allow_pickle=False); np.save(output / 'train_std.npy', std, allow_pickle=False)
    _json(output / 'standardization.json', scaling)
    del readouts, sizes
    target.replace(output / 'readouts.npy'); sizes_target.replace(output / 'library_sizes.npy')
    report = {'schema_version': 1, 'model_name': 'v0', 'complete': True, 'master': str(master_path),
        'split_seed': seed,
        'metadata_policy': policy_source,
        'final_integration_manifest': str(Path(final_manifest_path).resolve()),
        'final_integration_manifest_sha256': final_manifest_sha256, 'prior': provenance,
        'master_file_identity': source_identity, 'observed_raw_count_sum': observed_count_sum,
        'observed_input_nnz': observed_nnz,
        'cells': shape[0], 'genes': shape[1], 'readout_dim': prior.shape[1],
        'all_master_cells_encoded': True, 'no_diagnosis_inputs_to_readout': True,
        'normalization': 'log1p(raw_RNA_counts * 10000 / full_gene_RNA_total); weighted mean of all fixed gene vectors',
        'device': str(device), 'max_chunk_nnz': max_nnz, 'observed_max_chunk_nnz': observed_max_nnz,
        'gene_order_sha256': _order_sha(genes), 'cell_order_sha256': _order_sha(metadata.cell_id),
        'class_to_index': support['class_to_index'], 'num_classes': support['num_classes'],
        'standardization': scaling, 'scaling_applied_to_readouts_file': False,
        'files': {name: {'path': str(output / name), 'sha256': _sha(output / name)} for name in
            ['readouts.npy', 'metadata.tsv.gz', 'donor_splits.tsv', 'class_support.json', 'splits.json', 'train_mean.npy', 'train_std.npy']}}
    _json(output / 'preparation_manifest.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--master', type=Path, required=True)
    parser.add_argument('--final-manifest', type=Path, required=True)
    parser.add_argument('--gene-prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, help='v0 run configuration; controls support, donor split and provenance')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-nnz', type=int, default=8_000_000)
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args(argv)
    result = prepare_readouts(args.master, args.final_manifest, args.gene_prior, args.output,
        device=args.device, max_nnz=args.max_nnz, seed=args.seed, config_path=args.config,
        progress=lambda value: print(json.dumps(value), flush=True))
    print(json.dumps({'complete': result['complete'], 'cells': result['cells'], 'classes': result['class_to_index']}), flush=True)
    return 0


if __name__ == '__main__': raise SystemExit(main())
