#!/usr/bin/env python3
"""Bounded, provenance-preserving Jubao atlas inputs for the existing v0.

Clinical preparation requires explicit target_authorized=true configuration
and verified per-cell donor identity. Neutral ARC axis / count inspection is
available without choosing an analysis target.
This adapter keeps stimulation condition separate from the independent unit.
It never invents donor assignments from pooled Cell Ranger count matrices.
Source counts, the broad brain integration and the v0 model are not modified.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from anndata._io.specs import read_elem, write_elem

HERE = Path(__file__).resolve().parents[1]
HUMAN_GENOMES = {'GRCh38', 'GRCh38.p14', 'hg38', 'GRCh37', 'hg19', 'Homo_sapiens'}
NONHUMAN_GENOMES = {'rn6','rn7','mRatBN7.2','Rattus_norvegicus','Rattus norvegicus',
    'mm9','mm10','mm39','GRCm38','GRCm39','Mus_musculus','Mus musculus'}
HUMAN_GENE = re.compile(r'^(?:(?:GRCh38(?:\.p14)?|hg38|GRCh37|hg19)_)?(ENSG\d{11})(?:\.\d+)?$')
AUTHOR_TYPE_ALIASES = {
    'GABA': 'GABA', 'GABAergic': 'GABA', 'GABAergic inhibitory': 'GABA',
    'npglut': 'NEFM_positive_Glut', 'NEFM+ Glut': 'NEFM_positive_Glut',
    'NEFM+ glutamatergic': 'NEFM_positive_Glut', 'NEFM+': 'NEFM_positive_Glut',
    'nmglut': 'NEFM_negative_Glut', 'NEFM- Glut': 'NEFM_negative_Glut',
    'NEFM- glutamatergic': 'NEFM_negative_Glut', 'NEFM-': 'NEFM_negative_Glut',
}
MARKER_POLICY = {
    'source': 'marker_derived_not_author_annotation',
    'GABA_genes': ['GAD1', 'GAD2'], 'glutamatergic_genes': ['SLC17A6', 'SLC17A7'],
    'minimum_lineage_marker_UMI': 2, 'opposing_lineage_marker_UMI': 0,
    'NEFM_detected_minimum_UMI': 1,
    'unknown_policy': 'mixed/no-marker cells are retained in the input but not supervised',
    'interpretation': 'NEFM not detected means observed zero, not verified biological absence; no independent cell-type accuracy claim',
    'frozen_before_model_training': True,
}
QC_POLICY = {
    'minimum_genes': 400, 'maximum_genes': 8000,
    'minimum_UMI': 500, 'maximum_UMI': 40000, 'maximum_mito_percent': 15.,
    'mitochondrial_symbol_prefix': 'MT-',
    'Scrublet_expected_doublet_rate': .1, 'Scrublet_fixed_maximum_score': .3,
    'Scrublet_seed': 0, 'Scrublet_equality_retained': True,
    'provenance': 'author-aligned RNA count cutoffs plus independently rerun Scrublet fallback; not the author genotype-and-multiome singlet intersection',
}


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''): digest.update(block)
    return digest.hexdigest()


def order_sha(values):
    return hashlib.sha256('\n'.join(map(str, values)).encode()).hexdigest()


def file_identity(path):
    path = Path(path).resolve(); stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'inode': stat.st_ino}


def capture_policy(libraries):
    """Hash scientific capture inputs, excluding extractor heartbeat fields."""
    records=[]
    for library in libraries:
        record={key:library.get(key) for key in ['library_id','pool_id','condition','batch','donor_members',
            'source_url','source_sha256','count_h5_sha256','capture_identity_verified',
            'time_assignment_verified','time_assignment_evidence',
            'cell_metadata_path','cell_metadata_sha256','donor_diagnoses','annotation_provenance']}
        record['count_identity']=file_identity(library['count_h5_path'])
        record['donor_assignments_verified']=annotation_verified(library,'donor')
        record['author_cell_types_verified']=annotation_verified(library,'cell_type')
        if library.get('cell_metadata_path'):
            record['actual_cell_metadata_sha256']=file_sha(library['cell_metadata_path'])
        records.append(record)
    digest=hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return {'sha256':digest,'captures':records,'volatile_heartbeat_fields_excluded':True}


def preserve_interrupted(directory,names,*,archive_root=None):
    """Move unacknowledged partial outputs without deleting or overwriting them."""
    directory=Path(directory);present=[directory/name for name in names if (directory/name).exists()]
    if not present:return None
    root=Path(archive_root) if archive_root else directory/'interrupted_runs'
    destination=root/('interrupted_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    destination.mkdir(parents=True,exist_ok=False)
    for path in present:shutil.move(str(path),str(destination/path.name))
    return str(destination)


def _strings(dataset):
    return np.asarray([value.decode() if isinstance(value, bytes) else str(value) for value in dataset[:]], dtype=object)


def _int_counts(values):
    values = np.asarray(values)
    if values.dtype.kind not in 'fiu' or not np.isfinite(values).all() or (values < 0).any() or (values != np.rint(values)).any():
        raise ValueError('RNA counts must be finite nonnegative integers')
    if values.size and values.max() > np.iinfo(np.int32).max:
        raise ValueError('a single RNA count exceeds int32 storage')
    return values.astype(np.int32, copy=False)


def inspect_arc(path):
    """Read small ARC axes and select all provable human Gene Expression genes.

    A human reference identifies *features*, not the species of every barcode.
    Unknown or rodent RNA features are never silently renamed into human genes.
    """
    with h5py.File(path, 'r') as handle:
        if 'matrix' not in handle: raise ValueError('expected Cell Ranger /matrix H5 storage')
        node = handle['matrix']; features = node['features']
        if not {'data','indices','indptr','shape','barcodes'}<=set(node):raise ValueError('incomplete ARC sparse matrix')
        ids = _strings(features['id']); symbols = _strings(features['name'])
        types = _strings(features['feature_type']) if 'feature_type' in features else None
        if types is None: raise ValueError('ARC features require explicit feature_type annotation')
        genomes = _strings(features['genome']) if 'genome' in features else np.full(len(ids), '', dtype=object)
        if not (len(ids) == len(symbols) == len(types) == len(genomes)):
            raise ValueError('ARC feature metadata lengths disagree')
        shape = tuple(map(int, node['shape'][:]))
        barcodes = _strings(node['barcodes'])
        if shape != (len(ids), len(barcodes)): raise ValueError('ARC count shape does not match its axes')
        if len(node['indices'])!=len(node['data']) or len(node['indptr'])!=len(barcodes)+1:
            raise ValueError('inconsistent ARC sparse storage lengths')
        if int(node['indptr'][0])!=0 or int(node['indptr'][-1])!=len(node['data']):
            raise ValueError('ARC indptr does not account for stored entries')
        if len(set(barcodes)) != len(barcodes): raise ValueError('duplicate Cell Ranger barcodes within a capture')
        is_rna = types == 'Gene Expression'
        human_by_genome = np.isin(genomes, sorted(HUMAN_GENOMES))
        human_by_id = np.asarray([bool(HUMAN_GENE.fullmatch(identifier)) for identifier in ids])
        conflict = is_rna & human_by_id & (genomes != '') & ~human_by_genome
        if conflict.any(): raise ValueError('human Ensembl IDs conflict with nonhuman feature genome metadata')
        keep = is_rna & (human_by_genome | ((genomes == '') & human_by_id))
        if not keep.any(): raise ValueError('no provable human Gene Expression features found')
        original = ids[keep]
        canonical = [HUMAN_GENE.fullmatch(value).group(1) if HUMAN_GENE.fullmatch(value)
                     else 'UNRESOLVED::' + value for value in original]
        selected_symbols = symbols[keep]
        codes, unique = pd.factorize(np.asarray(canonical,dtype=object), sort=False)
        grouped={identifier:[] for identifier in unique};feature_counts=Counter(canonical)
        for identifier,symbol in zip(canonical,selected_symbols):
            if str(symbol) and str(symbol) not in grouped[identifier]:grouped[identifier].append(str(symbol))
        rows = []
        for identifier in unique:
            names=grouped[identifier]
            rows.append({'gene_id': identifier, 'symbol': names[0] if len(names) == 1 else '|'.join(names),
                'source_symbol_ambiguous': len(names) > 1, 'source_feature_count': feature_counts[identifier]})
        var = pd.DataFrame(rows).set_index('gene_id')
        selected = np.flatnonzero(keep)
        feature_to_human = np.full(len(ids), -1, dtype=np.int64); feature_to_human[selected] = codes
        rna_feature = is_rna.astype(bool)
        proven_nonhuman_rna = is_rna & np.isin(genomes,sorted(NONHUMAN_GENOMES))
        report = {'source': str(Path(path).resolve()), 'input_shape_features_by_barcodes': list(shape),
            'input_stored_entries': int(len(node['data'])), 'human_RNA_source_features': int(keep.sum()),
            'human_RNA_canonical_genes': len(var), 'duplicate_human_features_summed': int(keep.sum())-len(var),
            'nonhuman_or_unresolved_RNA_features': int((is_rna & ~keep).sum()),
            'verified_nonhuman_reference_RNA_features':int(proven_nonhuman_rna.sum()),
            'non_RNA_features_excluded': int((~is_rna).sum()),
            'genomes': {str(k): int(v) for k,v in Counter(genomes[is_rna]).items()},
            'cell_species_verified_by_human_features': False,
            'gene_order_sha256': order_sha(var.index)}
    return {'barcodes': barcodes, 'var': var, 'feature_to_human': feature_to_human,
        'rna_feature': rna_feature,'proven_nonhuman_rna':proven_nonhuman_rna, 'report': report}


def iter_arc_rows(path, axes=None, *, max_rows=2048, max_nnz=8_000_000):
    """Transpose feature×barcode CSC to bounded barcode×human-gene CSR blocks."""
    if max_rows < 1 or not 1 <= max_nnz <= 8_000_000: raise ValueError('positive rows and 1..8M nnz bound required')
    axes = inspect_arc(path) if axes is None else axes
    mapping = axes['feature_to_human']; rna = axes['rna_feature']; n = len(axes['barcodes'])
    with h5py.File(path, 'r') as handle:
        node = handle['matrix']; start = 0
        while start < n:
            stop = min(n, start + max_rows)
            ptr = np.asarray(node['indptr'][start:stop+1], dtype=np.int64)
            if len(ptr)!=stop-start+1 or (np.diff(ptr)<0).any() or ptr[0]<0 or ptr[-1]>len(node['data']):
                raise ValueError('invalid ARC indptr')
            fit = int(np.searchsorted(ptr-ptr[0], max_nnz, side='right') - 1)
            if fit < 1: raise ValueError('one ARC barcode exceeds the nnz read limit')
            stop = start + fit; ptr = ptr[:fit+1]; begin,end = int(ptr[0]),int(ptr[-1])
            values = _int_counts(node['data'][begin:end]); feature = np.asarray(node['indices'][begin:end], dtype=np.int64)
            if feature.size and ((feature<0).any() or (feature>=len(mapping)).any()):
                raise ValueError('ARC feature index out of bounds')
            cell = np.repeat(np.arange(fit, dtype=np.int64), np.diff(ptr))
            all_rna = np.bincount(cell[rna[feature]], weights=values[rna[feature]], minlength=fit).astype(np.int64)
            human = mapping[feature] >= 0
            matrix = sparse.coo_matrix((values[human].astype(np.int64), (cell[human], mapping[feature[human]])),
                shape=(fit, len(axes['var']))).tocsr()
            matrix.sum_duplicates(); matrix.eliminate_zeros(); matrix.sort_indices()
            matrix.data = _int_counts(matrix.data)
            human_rna = np.asarray(matrix.sum(axis=1, dtype=np.int64)).ravel()
            nonhuman_mask=axes['proven_nonhuman_rna'][feature]
            nonhuman_rna=np.bincount(cell[nonhuman_mask],weights=values[nonhuman_mask],minlength=fit).astype(np.int64)
            yield start,stop,matrix,{'all_reference_RNA_UMI': all_rna, 'human_reference_RNA_UMI': human_rna,
                'verified_nonhuman_reference_RNA_UMI':nonhuman_rna}
            start = stop


def marker_labels(counts, var):
    """Frozen, conservative marker strata; never reported as author annotations."""
    symbols = var.symbol.astype(str).to_numpy()
    def total(names):
        columns = np.flatnonzero(np.isin(symbols, names))
        return np.asarray(counts[:,columns].sum(axis=1)).ravel() if len(columns) else np.zeros(counts.shape[0])
    gaba = total(MARKER_POLICY['GABA_genes']); glut = total(MARKER_POLICY['glutamatergic_genes']); nefm = total(['NEFM'])
    labels = np.full(counts.shape[0], 'Unknown', dtype=object)
    labels[(gaba>=2) & (glut==0)] = 'Marker_GABA'
    glut_only = (glut>=2) & (gaba==0)
    labels[glut_only & (nefm>=1)] = 'Marker_Glut_NEFM_detected'
    labels[glut_only & (nefm==0)] = 'Marker_Glut_NEFM_not_detected'
    return pd.DataFrame({'cell_type': labels, 'cell_type_source': MARKER_POLICY['source'],
        'GAD1_GAD2_UMI': gaba.astype(np.int64), 'SLC17A6_SLC17A7_UMI': glut.astype(np.int64),
        'NEFM_UMI': nefm.astype(np.int64)})


def _explicit_bool(series, name):
    values = series.map({True:True,False:False,1:True,0:False,'True':True,'False':False,'true':True,'false':False,'1':True,'0':False})
    if values.isna().any(): raise ValueError(f'{name} requires explicit boolean values')
    return values.astype(bool)


def annotation_verified(library,kind):
    keys={'donor':['donor_assignments_verified','cell_metadata_donor_assignment_verified'],
        'cell_type':['author_cell_types_verified','cell_metadata_author_annotation_verified']}[kind]
    present=[library[key] for key in keys if key in library]
    if present and any(value is True for value in present) and any(value is not True for value in present):
        raise ValueError('conflicting annotation verification flags')
    return bool(present) and all(value is True for value in present)


def read_cell_table(path,*,nrows=None):
    separator=',' if '.csv' in Path(path).suffixes else '\t'
    return pd.read_csv(path,sep=separator,keep_default_na=False,dtype=str,nrows=nrows)


def cell_metadata(library, barcodes, counts, var, *, annotation_policy='author_only'):
    """Attach exact optional annotations; genotype is never inferred from a pool."""
    if annotation_policy not in {'author_only','approved_marker_fallback'}:
        raise ValueError('unknown annotation policy')
    labels = marker_labels(counts,var)
    if annotation_policy=='author_only':
        labels['cell_type']='Unknown';labels['cell_type_source']='author_cell_annotation_unavailable'
    labels['barcode'] = list(map(str,barcodes)); labels['cell_type_original'] = ''
    labels['donor_id'] = '';labels['diagnosis']='';labels['donor_assignment_verified']=False
    labels['author_singlet_filter_pass'] = True;labels['author_singlet_assignment_available']=False
    labels['cell_species'] = 'unverified_human_reference_counts'
    path = library.get('cell_metadata_path')
    if path:
        if library.get('cell_metadata_sha256') and file_sha(path)!=library['cell_metadata_sha256']:
            raise ValueError('cell metadata differs from its verified SHA256')
        source = read_cell_table(path)
        if 'barcode' not in source or source.barcode.duplicated().any(): raise ValueError('cell annotations need unique barcode column')
        source = source.set_index('barcode').reindex(labels.barcode)
        present=source.notna().any(axis=1).to_numpy()
        if 'condition' in source:
            supplied=source.condition.fillna('').astype(str)
            if ((supplied!='') & (supplied!=str(library['condition']))).any():
                raise ValueError('author cell time conflicts with the verified capture condition')
        if 'time_hours' in source:
            supplied=source.time_hours.fillna('').astype(str);known=supplied.ne('')
            hours=pd.to_numeric(supplied.loc[known],errors='coerce')
            if hours.isna().any() or hours.ne(int(str(library['condition'])[:-1])).any():
                raise ValueError('author cell hours conflict with the verified capture condition')
        if 'cell_type' in source and annotation_verified(library,'cell_type'):
            original = source.cell_type.fillna('').astype(str).to_numpy()
            labels['cell_type_original'] = original
            labels['cell_type'] = [AUTHOR_TYPE_ALIASES.get(value,'Unknown') for value in original]
            labels['cell_type_source'] = np.where(present & (original!=''),'author_annotation','author_cell_annotation_unavailable')
        if 'donor_id' in source:
            labels['donor_id'] = source.donor_id.fillna('').astype(str).to_numpy()
            labels['donor_assignment_verified']=(labels.donor_id.ne('').to_numpy() & present
                & annotation_verified(library,'donor'))
        if 'diagnosis' in source:labels['diagnosis']=source.diagnosis.fillna('').astype(str).to_numpy()
        clinical=library.get('donor_diagnoses',{})
        for i,donor in enumerate(labels.donor_id):
            if donor not in clinical:continue
            if labels.at[i,'diagnosis'] and labels.at[i,'diagnosis']!=str(clinical[donor]):
                raise ValueError('cell diagnosis conflicts with verified donor clinical table')
            labels.at[i,'diagnosis']=str(clinical[donor])
        if 'is_singlet' in source:
            provided=source.is_singlet.notna().to_numpy()
            labels.loc[provided,'author_singlet_filter_pass']=_explicit_bool(source.is_singlet.loc[provided],'is_singlet').to_numpy()
            labels['author_singlet_assignment_available']=provided
        if 'species' in source: labels['cell_species'] = source.species.fillna('unverified').astype(str).to_numpy()
    return labels


def validate_libraries(manifest, *, required_conditions=('0h','6h'),require_verified_time=False):
    libraries = manifest.get('libraries')
    if not isinstance(libraries,list) or not libraries: raise ValueError('input manifest requires nonempty libraries list')
    rows=[];ids=set();count_paths=set();pool_members={};pool_conditions={}
    for raw in libraries:
        row=dict(raw); identifier=str(row.get('library_id',row.get('asset_id','')))
        if not identifier or identifier in ids: raise ValueError('library IDs must be nonempty and unique physical captures')
        ids.add(identifier);row['library_id']=identifier
        pool=str(row.get('pool_id',''));condition=str(row.get('condition',''))
        if condition not in {'0h','1h','6h'} or not pool: raise ValueError('verified pool_id and 0h/1h/6h condition are required')
        if not row.get('capture_identity_verified',False): raise ValueError('capture identity requires explicit verification')
        if require_verified_time and row.get('time_assignment_verified') is not True:
            raise ValueError(f'clinical capture {identifier} time assignment is not verified; conflicting time evidence cannot be guessed')
        if 'time_hours' in row and str(row['time_hours'])!=condition[:-1]:
            raise ValueError('capture time_hours conflicts with condition')
        members=tuple(sorted(set(map(str,row.get('donor_members',[])))))
        if not members or any(not value.strip() for value in members):
            raise ValueError('pool donor membership is required to rule out participant overlap')
        if pool in pool_members and pool_members[pool]!=members:
            raise ValueError('pool donor membership changes across stimulation conditions')
        pool_members[pool]=members;pool_conditions.setdefault(pool,set()).add(condition)
        path=Path(row['count_h5_path']).resolve()
        if not path.is_file(): raise FileNotFoundError(path)
        if path in count_paths:raise ValueError('one physical count file was listed as multiple libraries')
        count_paths.add(path)
        row['count_h5_path']=str(path);rows.append(row)
    missing={pool:sorted(set(required_conditions)-conditions) for pool,conditions in pool_conditions.items()
        if not set(required_conditions)<=conditions}
    if missing: raise ValueError(f'paired source conditions missing: {missing}')
    return rows,pool_members


def overlap_components(pool_members):
    """Connected pools sharing any participant are one indivisible split group."""
    parent={pool:pool for pool in pool_members}
    def find(value):
        while parent[value]!=value:
            parent[value]=parent[parent[value]];value=parent[value]
        return value
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b: parent[max(a,b)]=min(a,b)
    seen={}
    for pool,members in sorted(pool_members.items()):
        for member in members:
            if member in seen:union(pool,seen[member])
            else:seen[member]=pool
    clusters={}
    for pool in sorted(pool_members):clusters.setdefault(find(pool),[]).append(pool)
    result={}
    for pools in clusters.values():
        group='participant_component_'+order_sha(sorted(pools))[:16]
        result.update({pool:group for pool in pools})
    return result


def split_metadata(obs, pool_members, *, seed=20261127, ratios=(.7,.2,.1), minima=(3,1,1), unit_type='co_culture_pool',minimum_cells=3,target_authorized=False):
    """Split biological overlap components; retain time as the sample condition."""
    if target_authorized is not True:raise ValueError('analysis target has not been authorized by the user')
    if unit_type not in {'donor','co_culture_pool'}:raise ValueError('unit_type must be donor or co_culture_pool')
    if len(ratios)!=3 or min(ratios)<=0 or not np.isclose(sum(ratios),1):raise ValueError('positive train/val/test ratios must sum to one')
    if len(minima)!=3 or min(minima)<1:raise ValueError('positive split minima are required')
    frame=obs.copy();components=overlap_components(pool_members)
    if set(frame.pool_id)-set(components):raise ValueError('cell pool lacks verified participant membership')
    frame['split_group_id']=frame.pool_id.map(components)
    if unit_type=='donor':
        if frame.donor_id.fillna('').astype(str).str.strip().eq('').any():
            raise ValueError('donor-level analysis requires an actual barcode-to-donor assignment for every retained cell')
        for pool,donors in frame.groupby('pool_id',observed=True).donor_id:
            if set(donors)-set(pool_members[pool]):raise ValueError('cell donor assignment is outside the documented culture pool')
        frame['unit_id']=frame.donor_id.astype(str)
    else:frame['unit_id']=frame.pool_id.astype(str)
    frame['sample_id']=frame.unit_id.astype(str)+'::'+frame.condition.astype(str)
    frame['model_split']='readout_only'
    # Unknown strata are deliberately excluded from supervised marker fallback:
    # this avoids calling cross-mapped rat glia or ambiguous cells human neurons.
    candidate=frame.condition.isin(['0h','6h']) & frame.cell_type.ne('Unknown')
    groups=frame.loc[candidate].groupby(['unit_id','cell_type','condition'],observed=True).size().unstack('condition',fill_value=0)
    supported=groups.reindex(columns=['0h','6h'],fill_value=0).ge(minimum_cells).all(axis=1)
    paired=set(groups.index[supported])
    eligible=np.asarray([(str(unit),str(kind)) in paired for unit,kind in zip(frame.unit_id,frame.cell_type)]) & candidate.to_numpy()
    frame['supervised_eligible']=eligible
    supported_components=sorted(set(frame.loc[eligible,'split_group_id']))
    n=len(supported_components)
    if n<sum(minima):raise ValueError(f'only {n} independent participant components support paired neural cells; at least {sum(minima)} required')
    counts=np.floor(n*np.asarray(ratios)).astype(int)
    for i in np.argsort(-(n*np.asarray(ratios)-counts),kind='stable')[:n-int(counts.sum())]:counts[i]+=1
    for i in range(3):
        while counts[i]<minima[i]:
            movable=np.flatnonzero(counts>np.asarray(minima))
            j=int(movable[np.argmax(counts[movable]-n*np.asarray(ratios)[movable])]);counts[j]-=1;counts[i]+=1
    rng=np.random.default_rng(seed);shuffled=np.asarray(supported_components,dtype=object);rng.shuffle(shuffled)
    roles=np.repeat(['train','val','test'],counts);mapping=dict(zip(shuffled,roles))
    frame.loc[eligible,'model_split']=frame.loc[eligible,'split_group_id'].map(mapping)
    frame['master_row']=np.arange(len(frame),dtype=np.int64)
    if frame.groupby('unit_id',observed=True).split_group_id.nunique().gt(1).any():
        raise ValueError('an independent unit is split between participant components')
    report={'unit_type':unit_type,'split_seed':seed,'ratios_requested':list(ratios),'minimum_split_components':list(minima),
        'independent_components':n,'split_component_counts':dict(zip(['train','val','test'],map(int,counts))),
        'donor_pool_overlap_verified':True,'pool_memberships':{key:list(value) for key,value in sorted(pool_members.items())},
        'pool_components':components,'component_split':mapping,'source_cells':len(frame),
        'supervised_cells':int(eligible.sum()),'readout_only_cells':int((~eligible).sum()),
        'target':'KCl activation, not clinical diagnosis','same_unit_across_conditions_is_one_independent_unit':True,
        'cell_type_label_sources':{str(k):int(v) for k,v in frame.cell_type_source.value_counts().items()},
        'clinical_diagnosis_used_for_stimulation_target':False,'marker_policy':MARKER_POLICY}
    return frame,report


def clinical_metadata(obs,pool_members,*,seed=20261127,ratios=(.7,.2,.1),minimum_donors=(2,2,2),minimum_components=(3,1,1),split_trials=10000):
    """Clinical target: true cell donors, all times, no pool diagnosis proxy.

    Components join every culture pool sharing a participant. Split selection
    uses only clinical metadata to balance diagnostic strata, never embeddings
    or test outcomes. Unknown author cell types remain readout-only.
    """
    required={'cell_id','donor_id','donor_assignment_verified','diagnosis','condition','pool_id','cell_type'}
    if not required<=set(obs):raise ValueError(f'clinical metadata missing {sorted(required-set(obs))}')
    if len(ratios)!=3 or min(ratios)<=0 or not np.isclose(sum(ratios),1):raise ValueError('positive split ratios must sum to one')
    if len(minimum_donors)!=3 or min(minimum_donors)<1:raise ValueError('three positive per-diagnosis donor minima required')
    if len(minimum_components)!=3 or min(minimum_components)<1:raise ValueError('three positive component minima required')
    if split_trials<1:raise ValueError('positive metadata-only split trial budget required')
    frame=obs.copy();components=overlap_components(pool_members)
    # AnnData may categorical-encode string columns on disk. Convert only our
    # operational aliases before adding Unknown/empty values or new mappings.
    for name in ['cell_id','donor_id','diagnosis','condition','pool_id','cell_type']:
        frame[name]=frame[name].astype(object).fillna('').astype(str)
    if set(frame.pool_id)-set(components):raise ValueError('cell pool lacks verified participant membership')
    if frame.cell_id.isna().any() or not frame.cell_id.astype(str).is_unique:raise ValueError('clinical cells require unique IDs')
    frame['split_group_id']=frame.pool_id.map(components)
    frame['time_hours']=frame.condition.map({'0h':0,'1h':1,'6h':6}).fillna(-1).astype(np.int64)
    frame['context']=frame.condition.astype(str)
    frame['broad_cell_type']=frame.cell_type.map({'GABA':'Inhibitory_neuron',
        'NEFM_positive_Glut':'Excitatory_neuron','NEFM_negative_Glut':'Excitatory_neuron'}).fillna('Unknown')
    frame['model_split']='readout_only';frame['supervised_eligible']=False;frame['supcon_eligible']=False
    verified=_explicit_bool(frame.donor_assignment_verified,'donor_assignment_verified')
    canonical={'SCZ':'SCZ','Schizophrenia':'SCZ','schizophrenia':'SCZ','Control':'Control','control':'Control','Healthy control':'Control'}
    frame['diagnosis_original']=frame.diagnosis.fillna('').astype(str)
    frame['diagnosis']=frame.diagnosis_original.map(canonical).fillna('')
    actual=frame.donor_id.fillna('').astype(str).str.strip()
    author_types={'GABA','NEFM_positive_Glut','NEFM_negative_Glut'}
    candidate=(verified & actual.ne('') & frame.diagnosis.isin(['Control','SCZ'])
        & frame.condition.isin(['0h','1h','6h']) & frame.cell_type.isin(author_types))
    if not candidate.any():
        raise ValueError('clinical target blocked: no verified barcode-to-donor plus SCZ/control assignments; pooled library membership cannot replace cell identity')
    for pool,selected in frame.loc[candidate].groupby('pool_id',observed=True):
        if set(selected.donor_id)-set(pool_members[pool]):raise ValueError('cell donor assignment conflicts with culture pool membership')
    view=frame.loc[candidate]
    if view.groupby('donor_id',observed=True).diagnosis.nunique().gt(1).any():raise ValueError('one donor has conflicting clinical diagnosis')
    if view.groupby('donor_id',observed=True).split_group_id.nunique().gt(1).any():raise ValueError('participant linkage did not join overlapping pools')
    frame['unit_id']=actual
    frame['sample_id']=frame.donor_id.astype(str)+'::'+frame.pool_id.astype(str)+'::'+frame.condition.astype(str)
    donor=view.groupby('donor_id',observed=True).agg(diagnosis=('diagnosis','first'),split_group_id=('split_group_id','first'))
    labels=['Control','SCZ'];classes={label:donor.index[donor.diagnosis.eq(label)].tolist() for label in labels}
    if any(len(values)<sum(minimum_donors) for values in classes.values()):
        raise ValueError('too few verified donors in a clinical class for disjoint train/validation/test support')
    unique=sorted(donor.split_group_id.unique());n=len(unique)
    if n<sum(minimum_components):raise ValueError('too few independent participant/culture overlap components for 3/1/1 clinical holdout')
    raw=n*np.asarray(ratios);counts=np.floor(raw).astype(int)
    for i in np.argsort(-(raw-counts),kind='stable')[:n-int(counts.sum())]:counts[i]+=1
    for i in range(3):
        while counts[i]<minimum_components[i]:
            movable=np.flatnonzero(counts>np.asarray(minimum_components));j=int(movable[np.argmax(counts[movable]-raw[movable])]);counts[j]-=1;counts[i]+=1
    component_counts=pd.crosstab(donor.split_group_id,donor.diagnosis).reindex(index=unique,columns=labels,fill_value=0).to_numpy()
    rng=np.random.default_rng(seed);best=None;best_score=float('inf');roles=['train','val','test']
    for _ in range(split_trials):
        order=rng.permutation(n);cuts=np.cumsum(counts)
        assignments=[order[:cuts[0]],order[cuts[0]:cuts[1]],order[cuts[1]:]]
        observed=np.stack([component_counts[values].sum(axis=0) for values in assignments])
        if (observed<np.asarray(minimum_donors)[:,None]).any():continue
        score=float(np.abs(observed/observed.sum(axis=0)-np.asarray(ratios)[:,None]).sum())
        if score<best_score:
            best_score=score;best=(assignments,observed)
    if best is None:raise ValueError('clinical labels cannot meet split donor minima without splitting a shared culture/participant component')
    assignments,observed=best
    mapping={unique[int(i)]:role for role,indices in zip(roles,assignments) for i in indices}
    frame.loc[candidate,'model_split']=frame.loc[candidate,'split_group_id'].map(mapping)
    frame.loc[candidate,'supervised_eligible']=True
    frame.loc[candidate & frame.cell_type.ne('Unknown'),'supcon_eligible']=True
    frame['class_index']=frame.diagnosis.map({'Control':0,'SCZ':1}).fillna(-1).astype(np.int64)
    frame['master_row']=np.arange(len(frame),dtype=np.int64)
    frame['supervision_exclusion_reason']=np.where(candidate,'','unverified_donor_or_clinical_metadata')
    report={'unit_type':'donor','task':'SCZ_vs_control_all_times','split_seed':seed,'ratios_requested':list(ratios),
        'minimum_donors_per_class_per_split':list(minimum_donors),'split_trials':split_trials,
        'minimum_independent_components_per_split':list(minimum_components),
        'split_selection':'metadata-only class balance; no expression/embedding/test performance used',
        'split_balance_error':best_score,'independent_components':n,
        'split_component_counts':dict(zip(roles,map(int,counts))),
        'donor_counts_by_split_and_class':{role:{label:int(observed[i,j]) for j,label in enumerate(labels)} for i,role in enumerate(roles)},
        'donor_pool_overlap_verified':True,'donor_assignment_verified':True,
        'pool_memberships':{key:list(value) for key,value in sorted(pool_members.items())},
        'pool_components':components,'component_split':mapping,'source_cells':len(frame),
        'supervised_cells':int(candidate.sum()),'readout_only_cells':int((~candidate).sum()),
        'condition_counts':{str(k):int(v) for k,v in frame.condition.value_counts().items()},
        'donor_time_coverage':{str(key):sorted(set(value)) for key,value in view.groupby('donor_id',observed=True).condition},
        'all_stimulation_conditions_used_for_diagnosis':True,
        'cell_type_label_sources':{str(k):int(v) for k,v in frame.cell_type_source.value_counts().items()},
        'unknown_cell_types':'readout-only; no CE or SupCon; never inferred from gene expression',
        'clinical_target_not_stimulation_target':True}
    return frame,report


def _scrublet_scores(matrix):
    import scrublet as scr
    if matrix.shape[0]<50:raise ValueError('too few eligible capture cells for a reliable Scrublet fallback')
    model=scr.Scrublet(matrix,expected_doublet_rate=.1,random_state=0)
    scores,_=model.scrub_doublets(verbose=False)
    return np.asarray(scores,dtype=float)


def prepare_library(library, output, *, scorer=None,max_cells=100000,max_library_nnz=200_000_000,annotation_policy='author_only'):
    """QC one verified physical capture; no whole-atlas dense matrix is formed."""
    import anndata as ad
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    path=Path(library['count_h5_path']);identity=file_identity(path)
    if library.get('count_h5_sha256') and file_sha(path)!=library['count_h5_sha256']:
        raise ValueError('source ARC counts do not match the acquisition SHA256')
    axes=inspect_arc(path)
    if len(axes['barcodes'])>max_cells:raise ValueError('capture exceeds the approved bounded cell limit; use author-filtered matrix')
    if axes['report']['input_stored_entries']>max_library_nnz:raise ValueError('capture exceeds the approved bounded nnz limit')
    blocks=[];all_rna=[];nonhuman_rna=[]
    for _,_,matrix,stats in iter_arc_rows(path,axes):
        blocks.append(matrix);all_rna.append(stats['all_reference_RNA_UMI']);nonhuman_rna.append(stats['verified_nonhuman_reference_RNA_UMI'])
    counts=sparse.vstack(blocks,format='csr');del blocks
    full_rna=np.concatenate(all_rna);total=np.asarray(counts.sum(axis=1,dtype=np.int64)).ravel()
    genes=np.diff(counts.indptr);mito_mask=axes['var'].symbol.astype(str).str.startswith('MT-').to_numpy()
    mito=np.asarray(counts[:,mito_mask].sum(axis=1,dtype=np.int64)).ravel() if mito_mask.any() else np.zeros(len(total),dtype=np.int64)
    mito_percent=np.divide(100.*mito,total,out=np.full(len(total),np.nan),where=total>0)
    annotations=cell_metadata(library,axes['barcodes'],counts,axes['var'],annotation_policy=annotation_policy)
    basic=(genes>=400)&(genes<=8000)&(total>=500)&(total<=40000)
    if mito_mask.any():basic &= mito_percent<=15
    species_labels=annotations.cell_species.astype(str).str.casefold()
    explicit_nonhuman=species_labels.isin(['rat','rattus norvegicus','mouse','mus musculus','nonhuman'])
    basic &= ~explicit_nonhuman.to_numpy()
    # If both references are measured, use a conservative, predeclared human
    # fraction. On human-only references the cell species remains unverified.
    multi_reference=axes['report']['verified_nonhuman_reference_RNA_features']>0
    species_measured_rna=total+np.concatenate(nonhuman_rna)
    fraction=np.divide(total,species_measured_rna,out=np.zeros(len(total),dtype=float),where=species_measured_rna>0)
    if multi_reference:basic &= fraction>=.95
    basic &= annotations.author_singlet_filter_pass.to_numpy(dtype=bool)
    selected=np.flatnonzero(basic);score=np.full(len(total),np.nan)
    if len(selected):
        if scorer is not None and not os.environ.get('PYTEST_CURRENT_TEST'):
            raise ValueError('synthetic doublet scores are restricted to regression fixtures')
        values=(scorer or _scrublet_scores)(counts[selected])
        if values.shape!=(len(selected),) or not np.isfinite(values).all() or ((values<0)|(values>1)).any():
            raise ValueError('invalid Scrublet fallback scores')
        score[selected]=values
    keep=basic & np.isfinite(score) & (score<=.3)
    obs=annotations.copy();obs['library_id']=library['library_id'];obs['pool_id']=library['pool_id']
    obs['condition']=library['condition'];obs['sequencing_batch']=str(library.get('batch',''))
    obs['source_cell_id']=obs.barcode;obs['cell_id']=str(library['library_id'])+'::'+obs.barcode.astype(str)
    obs['source_row']=np.arange(len(obs),dtype=np.int64);obs['source_RNA_UMI']=total;obs['source_all_reference_RNA_UMI']=full_rna
    obs['human_reference_fraction']=fraction;obs['qc_n_genes']=genes;obs['qc_mito_percent']=mito_percent
    obs['qc_mito_evaluated']=bool(mito_mask.any());obs['qc_scrublet_score']=score;obs['qc_pass']=keep
    obs['cell_species_evidence']='reference_fraction_ge_0.95' if multi_reference else 'human_features_only_cell_origin_not_proven'
    obs.index=pd.Index(obs.cell_id.astype(str),name='cell_index')
    obs.to_csv(output/'all_cell_qc.tsv.gz',sep='\t',index=False)
    selected_obs=obs.loc[keep].copy();selected_obs['condition']=selected_obs.condition.astype(str)
    target=output/'rna_qc.h5ad'
    ad.AnnData(counts[keep],obs=selected_obs,var=axes['var']).write_h5ad(target,compression='gzip',compression_opts=1)
    if file_identity(path)!=identity:raise RuntimeError('source ARC count file changed during processing')
    report={'complete':True,'library_id':library['library_id'],'pool_id':library['pool_id'],'condition':library['condition'],
        'source_identity':identity,'source_sha256':file_sha(path),'output':str(target.resolve()),
        'input_cells':len(obs),'QC_pass_cells':int(keep.sum()),'input_human_RNA_sum':int(total.sum()),
        'retained_human_RNA_sum':int(counts[keep].sum(dtype=np.int64)),
        'QC_policy':QC_POLICY,'annotation_policy':annotation_policy,
        'cell_metadata_sha256':file_sha(library['cell_metadata_path']) if library.get('cell_metadata_path') else None,
        'cell_metadata_donor_assignment_verified':annotation_verified(library,'donor'),
        'cell_metadata_author_annotation_verified':annotation_verified(library,'cell_type'),
        'verified_donor_QC_cells':int(selected_obs.donor_assignment_verified.sum()),
        'author_type_QC_cells':int(selected_obs.cell_type_source.eq('author_annotation').sum()),
        'capture_provenance':{key:library.get(key) for key in ['source_url','source_archive','source_sha256',
            'geo_sample','series','batch','capture_identity_evidence','donor_members_source','annotation_provenance']},
        'human_fraction_threshold':.95 if multi_reference else None,
        'feature_report':axes['report'],'marker_policy':MARKER_POLICY,
        'cell_type_counts':{str(k):int(v) for k,v in selected_obs.cell_type.value_counts().items()},
        'cohort_interpretation':'putative neuronal strata in human-reference counts; not exact author-demultiplexed singlet cohort',
        'time_UTC':datetime.now(timezone.utc).isoformat()}
    write_json(output/'library_manifest.json',report)
    return report


def _writeable(frame):
    frame=frame.copy()
    for name in frame:
        if frame[name].dtype==object:frame[name]=frame[name].fillna('').astype(str)
    return frame


def merge_libraries(reports, output, pool_members, *, seed=20261127,unit_type='co_culture_pool',target_authorized=False,task='KCl_activation_0h_vs_6h',split_options=None,provenance=None):
    """Stream QC fragments into one honest, single-atlas subset count manifest."""
    if target_authorized is not True:raise ValueError('analysis target has not been authorized by the user')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError('refusing to overwrite an existing validated atlas input')
    all_obs=[];gene_order=[];gene_records={};source_vars=[]
    for report in reports:
        if not report.get('complete'):raise ValueError('cannot merge incomplete capture processing')
        with h5py.File(report['output'],'r') as handle:obs=read_elem(handle['obs']);var=read_elem(handle['var'])
        all_obs.append(obs);source_vars.append(var)
        for gene,row in var.iterrows():
            if gene not in gene_records:gene_order.append(str(gene));gene_records[str(gene)]=row.to_dict()
            elif str(gene_records[str(gene)]['symbol'])!=str(row['symbol']):
                raise ValueError('canonical gene has inconsistent symbols across source captures')
    obs=pd.concat(all_obs,axis=0)
    if not obs.index.is_unique:raise ValueError('duplicate globally prefixed cell IDs across source captures')
    if task=='SCZ_vs_control_all_times':
        if unit_type!='donor':raise ValueError('clinical targets require true per-cell donor IDs')
        obs,split=clinical_metadata(obs,pool_members,seed=seed,**(split_options or {}))
    elif task=='KCl_activation_0h_vs_6h':
        obs,split=split_metadata(obs,pool_members,seed=seed,unit_type=unit_type,target_authorized=target_authorized)
    else:raise ValueError('unsupported explicit analysis task')
    var=pd.DataFrame([gene_records[gene] for gene in gene_order],index=pd.Index(gene_order,name='gene_id'))
    gene_position={gene:index for index,gene in enumerate(gene_order)}
    temporary=output.with_name(output.name+'.partial');nnz=0;rows=0;mass=0
    with h5py.File(temporary,'w') as handle:
        handle.attrs['encoding-type']='anndata';handle.attrs['encoding-version']='0.1.0'
        write_elem(handle,'obs',_writeable(obs));write_elem(handle,'var',_writeable(var))
        for name in ['layers','obsm','varm','obsp','varp']:write_elem(handle,name,{})
        write_elem(handle,'uns',{'jubao_preparation':{'scope':'single_atlas_selected_subset_not_all_brain_master',
            'counts_location':'X','normalization':'none','unit_type':unit_type,'marker_policy':json.dumps(MARKER_POLICY)}})
        matrix=handle.create_group('X');matrix.attrs['encoding-type']='csr_matrix';matrix.attrs['encoding-version']='0.1.0';matrix.attrs['shape']=(len(obs),len(var))
        data=matrix.create_dataset('data',shape=(0,),maxshape=(None,),dtype='int32',chunks=(1_000_000,),compression='gzip',compression_opts=1)
        indices=matrix.create_dataset('indices',shape=(0,),maxshape=(None,),dtype='int64',chunks=(1_000_000,),compression='gzip',compression_opts=1)
        pointers=matrix.create_dataset('indptr',shape=(len(obs)+1,),dtype='int64',chunks=True);pointers[0]=0
        from data_preparation import iter_csr_chunks
        for report,source_var in zip(reports,source_vars):
            mapping=np.asarray([gene_position[str(gene)] for gene in source_var.index],dtype=np.int64)
            with h5py.File(report['output'],'r') as source:
                for _,_,block in iter_csr_chunks(source['X']):
                    block.indices=mapping[block.indices];block._shape=(block.shape[0],len(var));block.sort_indices()
                    stop=nnz+block.nnz;data.resize((stop,));indices.resize((stop,))
                    data[nnz:stop]=_int_counts(block.data);indices[nnz:stop]=block.indices.astype(np.int64)
                    pointers[rows+1:rows+block.shape[0]+1]=block.indptr[1:].astype(np.int64)+nnz
                    rows+=block.shape[0];nnz=stop;mass+=int(block.sum(dtype=np.int64))
    if rows!=len(obs):raise RuntimeError('single-atlas row accounting incomplete')
    temporary.replace(output)
    obs.to_csv(output.parent/'cell_metadata.tsv.gz',sep='\t',index=False)
    write_json(output.parent/'split_policy.json',split)
    report={'schema_version':1,'complete':True,'status':'complete_single_atlas_selected_subset',
        'scope':'Jubao atlas validated selected subset; not the all-brain integrated master',
        'output':str(output.resolve()),'shape':[len(obs),len(var)],'nnz':nnz,'raw_count_sum':mass,
        'counts_location':'X','normalization':'none','batch_correction':'none','all_selected_RNA_genes_retained':True,
        'var_order_sha256':order_sha(var.index),'obs_order_sha256':order_sha(obs.cell_id),
        'unit_type':unit_type,'task':task,'split_policy':split,'QC_policy':QC_POLICY,
        'cell_metadata_path':str((output.parent/'cell_metadata.tsv.gz').resolve()),
        'sources':reports,'master_file_identity':file_identity(output)}
    report.update(provenance or {})
    report['files']={name:{'path':str((output.parent/name).resolve()),'sha256':file_sha(output.parent/name)}
        for name in [output.name,'cell_metadata.tsv.gz','split_policy.json']}
    write_json(output.parent/'dataset_manifest.json',report)
    return report


def validated_dataset_cache(path,config_digest,capture_digest):
    path=Path(path)
    if not path.exists():return None
    report=json.loads(path.read_text())
    if report.get('complete') is not True:return None
    if report.get('analysis_config',{}).get('sha256')!=config_digest:
        raise ValueError('completed atlas dataset belongs to another frozen configuration')
    if report.get('capture_input_policy',{}).get('sha256')!=capture_digest:
        raise ValueError('completed atlas scientific capture inputs changed')
    master=Path(report['output'])
    if report.get('master_file_identity')!=file_identity(master):raise ValueError('completed atlas count fingerprint changed')
    if not report.get('files'):raise ValueError('completed atlas manifest lacks immutable output hashes')
    for record in report['files'].values():
        if file_sha(record['path'])!=record['sha256']:raise ValueError('completed atlas output hash changed')
    with h5py.File(master,'r') as handle:
        obs=read_elem(handle['obs']);var=read_elem(handle['var'])
        if list(map(int,handle['X'].attrs['shape']))!=report['shape']:raise ValueError('completed atlas count shape changed')
    if order_sha(obs.cell_id)!=report['obs_order_sha256'] or order_sha(var.index)!=report['var_order_sha256']:
        raise ValueError('completed atlas row/gene order changed')
    return report


def prepare_dataset(input_manifest,output_dir,*,config_path=None,seed=None,unit_type='co_culture_pool',scorer=None):
    if config_path is None:raise ValueError('an explicit user-authorized task configuration is required')
    config=json.loads(Path(config_path).read_text())
    if config.get('target_authorized') is not True:
        raise ValueError('analysis target has not been authorized by the user')
    task=config.get('task')
    if task not in {'KCl_activation_0h_vs_6h','SCZ_vs_control_all_times'}:
        raise ValueError('unsupported explicitly approved analysis task')
    if task=='SCZ_vs_control_all_times':unit_type='donor'
    configured_seed=int(config.get('split_seed',20261127))
    if seed is not None and int(seed)!=configured_seed:raise ValueError('CLI split seed differs from the frozen analysis configuration')
    seed=configured_seed
    donor_minimum=config.get('minimum_donors_per_class_per_split',2)
    donor_minima=tuple(donor_minimum) if isinstance(donor_minimum,list) else (int(donor_minimum),)*3
    split_options={'ratios':tuple(config.get('split_ratios',[.7,.2,.1])),
        'minimum_donors':donor_minima,
        'minimum_components':tuple(int(config.get(key,default)) for key,default in
            [('minimum_train_groups',3),('minimum_validation_groups',1),('minimum_test_groups',1)]),
        'split_trials':int(config.get('metadata_split_trials',10000))}
    annotation_policy='approved_marker_fallback' if config.get('marker_fallback_authorized') is True else 'author_only'
    input_manifest=Path(input_manifest).resolve();source=json.loads(input_manifest.read_text())
    requested=config.get('expected_capture_ids')
    if requested is not None:
        if not isinstance(requested,list) or not requested or len(set(requested))!=len(requested):
            raise ValueError('expected_capture_ids must explicitly list unique physical captures')
        available={str(row.get('library_id',row.get('asset_id',''))):row for row in source.get('libraries',[])}
        missing=set(requested)-set(available)
        if missing:raise ValueError(f'waiting for explicitly requested physical captures: {sorted(missing)}')
        source={**source,'libraries':[available[identifier] for identifier in requested]}
    elif source.get('complete') is not True:
        raise ValueError('capture acquisition is incomplete; an explicit expected_capture_ids subset or the complete source cohort is required')
    libraries,members=validate_libraries(source,required_conditions=('0h','1h','6h') if task=='SCZ_vs_control_all_times' else ('0h','6h'),
        require_verified_time=task=='SCZ_vs_control_all_times')
    if task=='SCZ_vs_control_all_times':
        missing=[]
        for row in libraries:
            metadata_path=row.get('cell_metadata_path')
            if not(metadata_path and Path(metadata_path).is_file()
                and annotation_verified(row,'donor') and annotation_verified(row,'cell_type')):
                missing.append(row['library_id']);continue
            columns=set(read_cell_table(metadata_path,nrows=0).columns)
            if not {'barcode','donor_id','cell_type'}<=columns or not ('diagnosis' in columns or row.get('donor_diagnoses')):
                missing.append(row['library_id'])
        if missing:
            raise ValueError(f'clinical target blocked before QC: all requested captures need verified barcode-to-donor, diagnosis and author cell-type metadata; missing {missing}')
    output=Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    scientific_inputs=capture_policy(libraries)
    provenance={'source_input_manifest':{'path':str(input_manifest),'sha256':file_sha(input_manifest)},
        'requested_capture_ids':requested or [row['library_id'] for row in libraries],
        'analysis_config':{'path':str(Path(config_path).resolve()),'sha256':file_sha(config_path)},
        'capture_input_policy':scientific_inputs,'annotation_policy':annotation_policy}
    cached_dataset=validated_dataset_cache(output/'dataset_manifest.json',provenance['analysis_config']['sha256'],scientific_inputs['sha256'])
    if cached_dataset:return cached_dataset
    preserve_interrupted(output,['jubao_counts.h5ad','jubao_counts.h5ad.partial','cell_metadata.tsv.gz',
        'split_policy.json','dataset_manifest.json','dataset_manifest.json.partial'])
    reports=[]
    for library in libraries:
        directory=output/'captures'/library['library_id']
        cached=directory/'library_manifest.json'
        if cached.exists():
            report=json.loads(cached.read_text())
            if report.get('source_identity')!=file_identity(library['count_h5_path']) or report.get('source_sha256')!=file_sha(library['count_h5_path']):
                raise ValueError('cached capture does not match its immutable source counts')
            if report.get('annotation_policy')!=annotation_policy or report.get('QC_policy')!=QC_POLICY:
                raise ValueError('cached capture uses another annotation or QC policy')
            metadata_sha=file_sha(library['cell_metadata_path']) if library.get('cell_metadata_path') else None
            if report.get('cell_metadata_sha256')!=metadata_sha:raise ValueError('cached cell metadata changed')
            for key,kind in [('cell_metadata_donor_assignment_verified','donor'),('cell_metadata_author_annotation_verified','cell_type')]:
                if report.get(key)!=annotation_verified(library,kind):raise ValueError('cached cell annotation verification policy changed')
        else:report=prepare_library(library,directory,scorer=scorer,annotation_policy=annotation_policy)
        if task=='SCZ_vs_control_all_times' and (not report.get('verified_donor_QC_cells') or not report.get('author_type_QC_cells')):
            raise ValueError(f"clinical capture {library['library_id']} has no QC-passing verified donor/author-type cells; refusing to silently drop a requested library")
        reports.append(report)
    final=merge_libraries(reports,output/'jubao_counts.h5ad',members,seed=seed,unit_type=unit_type,
        target_authorized=True,task=task,split_options=split_options,provenance=provenance)
    return final


def prepare_readouts(dataset_manifest,prior_path,config_path,output_dir,*,device='cuda:0',progress=None):
    """Read every selected raw-count cell with the existing v0 sparse readout."""
    from data_preparation import load_gene_prior,iter_csr_chunks,sparse_expression_readout,guard_physical_gpu0
    config_path=Path(config_path).resolve();dataset_manifest=Path(dataset_manifest).resolve()
    source=json.loads(dataset_manifest.read_text());config=json.loads(config_path.read_text())
    if config.get('target_authorized') is not True or config.get('task') not in {'KCl_activation_0h_vs_6h','SCZ_vs_control_all_times'}:
        raise ValueError('analysis target has not been authorized by the user')
    if source.get('task')!=config['task']:raise ValueError('prepared source target differs from the approved configuration')
    if source.get('complete') is not True or source.get('counts_location')!='X' or source.get('normalization')!='none':
        raise ValueError('a complete validated raw-count single-atlas subset is required')
    master=Path(source['output']);identity=file_identity(master)
    if identity!=source.get('master_file_identity'):raise ValueError('validated atlas count file changed')
    genes,prior,prior_record=load_gene_prior(prior_path)
    output=Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    completed=output/'preparation_manifest.json'
    if completed.exists() and json.loads(completed.read_text()).get('complete') is not True:
        preserve_interrupted(output,['readouts.npy','readouts.npy.partial','metadata.tsv.gz',
            'preparation_manifest.json','preparation_manifest.json.partial'],archive_root=HERE/'archive/interrupted_runs')
    if completed.exists():
        cached=json.loads(completed.read_text())
        if cached.get('complete') is not True:raise ValueError('existing readout completion manifest is incomplete')
        if cached.get('metadata_policy',{}).get('config_sha256')!=file_sha(config_path):raise ValueError('completed readout configuration changed')
        if cached.get('source_dataset_manifest',{}).get('sha256')!=file_sha(dataset_manifest):raise ValueError('completed readout dataset changed')
        if cached.get('prior',{}).get('sha256')!=prior_record['sha256']:raise ValueError('completed readout prior changed')
        if cached.get('gene_order_sha256')!=order_sha(genes):raise ValueError('completed readout gene order changed')
        for record in cached.get('files',{}).values():
            if file_sha(record['path'])!=record['sha256']:raise ValueError('completed readout artifact changed')
        values=np.load(cached['readouts_path'],mmap_mode='r',allow_pickle=False)
        metadata=pd.read_csv(cached['metadata_path'],sep='\t',keep_default_na=False)
        if values.shape!=(cached['cells'],cached['readout_dim']) or values.dtype!=np.float32:
            raise ValueError('completed readout shape/dtype changed')
        if len(metadata)!=len(values) or order_sha(metadata.cell_id)!=cached['cell_order_sha256']:
            raise ValueError('completed readout cell order changed')
        return cached
    preserve_interrupted(output,['readouts.npy','readouts.npy.partial','metadata.tsv.gz','preparation_manifest.json.partial'],
        archive_root=HERE/'archive/interrupted_runs')
    if str(device).startswith('cuda'):guard_physical_gpu0(device)
    with h5py.File(master,'r') as handle:
        obs=read_elem(handle['obs']);var=read_elem(handle['var'])
        if not np.array_equal(genes,var.index.astype(str).to_numpy()):raise ValueError('prior must match all atlas genes in exact order')
        if order_sha(obs.cell_id)!=source['obs_order_sha256'] or order_sha(var.index)!=source['var_order_sha256']:
            raise ValueError('validated count axes changed')
        values=np.lib.format.open_memmap(output/'readouts.npy.partial',mode='w+',dtype=np.float32,shape=(len(obs),prior.shape[1]))
        mass=0;observed_nnz=0
        for start,stop,matrix in iter_csr_chunks(handle['X']):
            readout,total=sparse_expression_readout(matrix,prior,device=device)
            values[start:stop]=readout;mass+=int(total.sum());observed_nnz+=matrix.nnz
            if progress:progress({'stage':'activation_readouts','completed_cells':stop,'total_cells':len(obs)})
        values.flush();del values
    if mass!=source['raw_count_sum'] or observed_nnz!=source['nnz'] or file_identity(master)!=identity:
        raise RuntimeError('full atlas count accounting changed during frozen readouts')
    (output/'readouts.npy.partial').replace(output/'readouts.npy')
    obs.to_csv(output/'metadata.tsv.gz',sep='\t',index=False)
    metadata_policy={'config_path':str(config_path),'config_sha256':file_sha(config_path),
        'split_seed':source['split_policy']['split_seed'],'unit_type':source['unit_type'],
        'donor_assignment_verified':source['split_policy'].get('donor_assignment_verified',False),
        'author_cell_types_only':source.get('annotation_policy')=='author_only',
        'donor_pool_overlap_verified':source['split_policy']['donor_pool_overlap_verified'],
        'pool_memberships':source['split_policy']['pool_memberships'],'split_policy':source['split_policy'],
        'scaling':'not fitted here; trainer fits moments only on eligible training unit/condition/type groups'}
    report={'schema_version':1,'complete':True,'model_name':'v0','task':source['task'],
        'unit_type':source['unit_type'],'cells':len(obs),'genes':len(var),'readout_dim':prior.shape[1],
        'donor_assignment_verified':source['split_policy'].get('donor_assignment_verified',False),
        'readouts_path':str(output/'readouts.npy'),'metadata_path':str(output/'metadata.tsv.gz'),
        'prior_path':str(Path(prior_path).resolve()),'prior':prior_record,
        'gene_order_sha256':order_sha(genes),'cell_order_sha256':order_sha(obs.cell_id),
        'source_dataset_manifest':{'path':str(dataset_manifest),'sha256':file_sha(dataset_manifest)},
        'files':{name:{'path':str(output/name),'sha256':file_sha(output/name)} for name in ['readouts.npy','metadata.tsv.gz']},
        'metadata_policy':metadata_policy,'normalization':'full-gene logCP10K weighted mean of fixed gene vectors',
        'device':str(device),'all_selected_cells_encoded':True,'no_stimulation_label_input_to_frozen_readout':True}
    write_json(output/'preparation_manifest.json',report)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='stage',required=True)
    inspect=sub.add_parser('inspect');inspect.add_argument('--input-h5',type=Path,required=True)
    counts=sub.add_parser('counts');counts.add_argument('--input-manifest',type=Path,required=True)
    counts.add_argument('--config',type=Path,required=True)
    counts.add_argument('--output',type=Path,required=True);counts.add_argument('--seed',type=int)
    counts.add_argument('--unit-type',choices=['donor','co_culture_pool'],default='co_culture_pool')
    readouts=sub.add_parser('readouts');readouts.add_argument('--dataset-manifest',type=Path,required=True)
    readouts.add_argument('--prior',type=Path,required=True);readouts.add_argument('--config',type=Path,required=True)
    readouts.add_argument('--output',type=Path,required=True);readouts.add_argument('--device',default='cuda:0')
    args=parser.parse_args(argv)
    if args.stage=='inspect':
        print(json.dumps(inspect_arc(args.input_h5)['report'],ensure_ascii=False,indent=2));return 0
    if args.stage=='counts':result=prepare_dataset(args.input_manifest,args.output,config_path=args.config,seed=args.seed,unit_type=args.unit_type)
    else:result=prepare_readouts(args.dataset_manifest,args.prior,args.config,args.output,device=args.device,
        progress=lambda value:print(json.dumps(value),flush=True))
    print(json.dumps({'complete':result['complete'],'stage':args.stage}),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
