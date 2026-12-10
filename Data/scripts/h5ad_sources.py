"""Metadata-only adapters for authoritative human brain H5AD count sources.

Expression values are never read here. ``source_row`` always addresses the
original matrix; unresolved capture identities are flagged rather than replaced
with donor IDs. Source diagnoses, including comorbidity strings, are preserved.
"""
from __future__ import annotations

from pathlib import Path
import json
import hashlib
import re

import h5py
import numpy as np
import pandas as pd
from anndata._io.specs import read_elem

HERE = Path(__file__).resolve().parents[1]
HJL = Path('/inputs/collaborator-rna')
ASD_DONOR_MAP = HJL / 'data/processed/donor_id_map_asd_core.tsv'
PD_CAPTURE_TABLE = HERE/'metadata/public_refs/pd_capture_pools_fig3a.csv'
PSYCHAD_CAPTURE_AUDIT = HERE/'metadata/psychad_capture_matching_audit_20261126.json'


def build_source_specs():
    inventory = json.loads((HERE / 'metadata/hjl_source_inventory_20261126.json').read_text())
    psychad_audit = json.loads(PSYCHAD_CAPTURE_AUDIT.read_text()) if PSYCHAD_CAPTURE_AUDIT.exists() else {}
    result = []
    for item in inventory['h5ad_files']:
        if item.get('role') != 'raw_source' or 'Aging_Cohort' in item['path']:
            continue
        path = Path(item['path'])
        family = path.parent.name
        if family == 'mathys2023_rosmap':
            source_id = 'mathys2023_rosmap'; study = source_id
            strategy = 'mathys_batch_mapping'; resolution = 'reconstructed_batch_and_gem_with_source_mapping'
        elif family == 'psychad':
            cohort = path.name.split('_Cohort')[0].lower()
            source_id = f'psychad_{cohort}'; study = 'psychad'
            strategy = 'psychad_donor_replicate'; resolution = 'donor_replicate_prefix_unverified_capture'
            if psychad_audit.get('all_source_capture_groups_resolved'):
                strategy = 'psychad_public_pool_map'
                resolution = 'public_author_pool_by_donor_count_and_validated_replicate'
        elif family == 'sea_ad':
            region = 'dlpfc' if 'DLPFC' in path.name else 'mtg'
            source_id = f'sea_ad_{region}'; study = 'sea_ad'
            strategy = 'seaad_exp_component'; resolution = 'source_experiment_suffix_after_barcode'
        elif family == 'c9_gittings2023':
            token = re.search(r'__([a-f0-9]+)\.h5ad$', path.name).group(1)
            source_id = f'c9_gittings2023_{token}'; study = family
            strategy = 'c9_chip'; resolution = 'source_chip_shared_across_diagnosis_subsets'
        elif family == 'rexach2024':
            source_id = family; study = family
            strategy = 'library_column'; resolution = 'source_library_id'
        elif family == 'pd_atlas_2024':
            source_id = family; study = family
            strategy = 'pd_public_pool'; resolution = 'author_public_pool_name_validated_prefix'
        elif family == 'als_motor_multiome':
            source_id = family; study = family
            strategy = 'als_author_project'; resolution = 'author_project_prefix_per_10x_matrix'
        else:
            source_id = family; study = family
            strategy = 'unresolved'; resolution = 'unresolved_capture'
        verified = strategy in {'mathys_batch_mapping', 'seaad_exp_component', 'c9_chip', 'library_column', 'als_author_project', 'psychad_public_pool_map'}
        if strategy == 'pd_public_pool': verified = PD_CAPTURE_TABLE.exists()
        result.append({'id': source_id, 'source_id': source_id, 'dataset': source_id,
            'study': study, 'path': str(path), 'format': 'h5ad',
            'matrix_key': item['reader_matrix_key'], 'gene_table_key': item['reader_gene_table'],
            'expected_cells': item['cells'], 'expected_genes': item['genes'],
            'library_strategy': strategy, 'library_resolution': resolution,
            'capture_identity_verified': verified,
            'status': 'metadata_adapter_available' if verified else 'capture_metadata_review_required',
            'count_values_verified': False})
        if strategy == 'pd_public_pool':
            result[-1]['capture_metadata_path'] = str(PD_CAPTURE_TABLE)
            result[-1]['capture_metadata_url'] = 'https://raw.githubusercontent.com/DiseaseNeuroGenomics/AMP-PD_SciData/e2782a5b20855d728f468a56437d22f58665eae9/dry_lab/SciData_fig3a.csv'
            result[-1]['capture_metadata_sha256'] = '7c3cdcd3b3084bb880f3cb6974280d8377cbd97f537eb919294049e3c4d636cb'
        if strategy == 'als_author_project':
            result[-1]['capture_evidence'] = {'repository_commit':'cf974726a451cea20e51dc0757837439ac281b38',
                'publication':'https://doi.org/10.1093/brain/awaf426',
                'matrix_loading_code':'https://github.com/ertakeuchi/ALS_project/blob/cf974726a451cea20e51dc0757837439ac281b38/code/preprocessing/01_createSeuratObject.R',
                'prefix_merge_code':'https://github.com/ertakeuchi/ALS_project/blob/cf974726a451cea20e51dc0757837439ac281b38/code/preprocessing/03_integrationHarmony.R',
                'rule':'one original 10x matrix creates one project object; merged cell IDs use project prefix'}
        if strategy == 'psychad_public_pool_map':
            result[-1]['capture_mapping_audit_path'] = str(PSYCHAD_CAPTURE_AUDIT)
            result[-1]['capture_mapping_audit_sha256'] = hashlib.sha256(PSYCHAD_CAPTURE_AUDIT.read_bytes()).hexdigest()
            result[-1]['capture_evidence'] = {'publication':'https://doi.org/10.1038/s41597-025-04687-5',
                'public_pool_table_url':psychad_audit['public_metadata_url'],
                'public_pool_table_sha256':psychad_audit['public_metadata_sha256'],
                'exact_donor_count_groups':2912, 'equal_count_ties_resolved_with_validated_replicate':12,
                'replicate_convention_independent_checks':2904, 'replicate_convention_mismatches':0,
                'source_and_deduplicated_public_cell_total':6320459}
    result.insert(0, {'id': 'velmeshev2019', 'source_id': 'velmeshev2019', 'dataset': 'velmeshev2019',
        'study': 'velmeshev2019', 'path': str(HERE.parent/'Common/data/processed/velmeshev2019_original_counts.h5ad'),
        'format': 'h5ad', 'matrix_key': 'X', 'gene_table_key': 'var',
        'expected_cells': 104559, 'expected_genes': 65217,
        'library_strategy': 'velmeshev_sample', 'library_resolution': 'source_sample_loading_library',
        'capture_identity_verified': True, 'status': 'metadata_adapter_available',
        'count_values_verified': False, 'donor_map': str(ASD_DONOR_MAP)})
    return result


def _text(values, length=None):
    if values is None:
        return pd.Series([''] * length, dtype='string')
    return pd.Series(values).astype('string').fillna('').reset_index(drop=True)


def _pick(columns, names, length):
    for name in names:
        if name in columns:
            return _text(columns[name]), name
    return _text(None, length), None


def _diagnosis(raw):
    names = {'normal':'Control', 'control':'Control', 'ctl':'Control',
        'autism':'ASD', 'autism spectrum disorder':'ASD', 'asd':'ASD',
        'dup15q':'Dup15q', 'alzheimer disease':'AD', "alzheimer's disease":'AD',
        'parkinson disease':'PD', "parkinson's disease":'PD',
        'amyotrophic lateral sclerosis':'ALS', 'frontotemporal dementia':'FTD',
        'amyotrophic lateral sclerosis 26 with or without frontotemporal dementia':'C9_ALS_with_or_without_FTD',
        'schizophrenia':'SCZ', 'bipolar disorder':'BD', 'major depressive disorder':'MDD',
        'post-traumatic stress disorder':'PTSD', 'multiple sclerosis':'MS',
        'progressive supranuclear palsy':'PSP', 'pick disease':'Pick_disease', 'dementia':'Dementia'}
    unique = raw.drop_duplicates().tolist()
    mapping = {value: '|'.join(names.get(part.strip().lower(), part.strip())
        for part in str(value).split('||')) for value in unique}
    return raw.map(mapping).astype('string')


def _mathys_metadata(columns, ids, spec):
    base = Path(spec['path']).parent
    mapping = pd.read_csv(base/'batch_mapping_deidentified.tsv', sep='\t', dtype=str)
    individuals = pd.read_csv(base/'individual_metadata_deidentified.tsv', sep='\t', dtype=str)
    if mapping.dataset.duplicated().any() or individuals.subject.duplicated().any():
        raise ValueError('Mathys sidecar has ambiguous dataset or subject keys')
    # The final -N belongs to the 10x GEM channel, not the numeric obs.batch.
    extracted = ids.str.extract(r'^(?P<batch>.+)_[ACGTN]+-(?P<gem>\d+)$')
    datasets = extracted['batch'].fillna('') + '-' + extracted['gem'].fillna('')
    datasets = datasets.where(extracted['batch'].notna() & extracted['gem'].notna(), '')
    subjects = datasets.map(mapping.set_index('dataset').subject).fillna('')
    subjects = subjects.astype('string')
    info = individuals.set_index('subject')
    # Recover original author cell type by row-name matching in bounded sidecar chunks.
    cell_types = pd.Series(['']*len(ids), dtype='string')
    donor_conflict = np.zeros(len(ids), dtype=bool)
    meta_path = base/'ucsc/meta.tsv'
    if meta_path.exists():
        lookup = pd.Index(ids)
        for chunk in pd.read_csv(meta_path, sep='\t', dtype=str,
                usecols=['cellName','Cell_Type','Individual','Dataset'], chunksize=100000):
            positions = lookup.get_indexer(chunk.cellName)
            found = positions >= 0
            if found.any():
                cell_types.iloc[positions[found]] = chunk.loc[found, 'Cell_Type'].fillna('').to_numpy()
                destination = positions[found]
                author_subjects = chunk.loc[found,'Individual'].fillna('').to_numpy()
                known_subjects = subjects.iloc[destination].to_numpy()
                contradiction = (known_subjects!='') & (author_subjects!='') & (known_subjects!=author_subjects)
                donor_conflict[destination[contradiction]] = True
                missing = (known_subjects=='') & (author_subjects!='')
                subjects.iloc[destination[missing]] = author_subjects[missing]
                unknown_capture = datasets.iloc[destination].eq('').to_numpy()
                if unknown_capture.any():
                    datasets.iloc[destination[unknown_capture]] = chunk.loc[found,'Dataset'].fillna('').to_numpy()[unknown_capture]
    columns['cell_type'] = cell_types
    diagnosis = subjects.map(info.Pathologic_diagnosis_of_AD).fillna('')
    sex = subjects.map(info.msex).fillna('')
    columns.update({'donor_id': subjects, 'diagnosis': diagnosis, 'sex': sex,
        'library_source': datasets, 'mathys_donor_mapping_conflict':donor_conflict,
        'tissue': pd.Series(['prefrontal cortex']*len(ids), dtype='string')})
    return datasets.astype('string')


def load_source_metadata(spec):
    """Return ``(standardized_obs, var)`` while reading no expression values.

    ``obs.source_row`` indexes the raw count matrix. Reliable equivalence keys
    require source capture identity plus a real barcode; a numeric exported
    row name is not certified as a biological barcode.
    """
    spec = dict(spec)
    source_id = spec.get('source_id', spec.get('id'))
    study = spec.get('study', source_id)
    wanted = {'donor_id','individual','individual_ID','disease','diagnosis','Diagnosis',
        'cell_type','cluster','annotation','tissue','region','brain_region','sex','Sex',
        'age','Age','Age at death','age_death','PMI','pmi_hours','rin','RIN',
        'sample','sample_id','sampleID','chip','barcode','barcodekey','library_id',
        'exp_component_name','Source','SubID_export_synapse','is_primary_data',
        'AD','ADHD','ALS','BD_ALL','Control','DLBD','FTD','MDD','MS','PD','PTSD','SCZ',
        'Aging','TD_ALL','Tauopathy','Vascular','ASHCVD','ADNC','Cognitive status',
        'Specimen ID','obsnames','batch','bc'}
    with h5py.File(spec['path'], 'r') as handle:
        group = handle['obs']
        index_key = group.attrs.get('_index', '_index')
        if isinstance(index_key, bytes): index_key = index_key.decode()
        ids = _text(read_elem(group[index_key]))
        columns = {name: read_elem(group[name]) for name in wanted if name in group and name != index_key}
        if index_key in wanted:
            columns[index_key] = ids
        gene_key = 'raw/var' if spec['matrix_key']=='raw/X' else 'var'
        var = read_elem(handle[gene_key]).copy()
        node = handle[spec['matrix_key']]
        shape = tuple(map(int, node.shape if isinstance(node, h5py.Dataset) else node.attrs['shape']))
        if shape != (len(ids), len(var)):
            raise ValueError('count shape and chosen metadata disagree')
        citation = {}
        for key in ['title','citation','doi','dataset_id','publication_doi','batch_condition']:
            if key in handle.get('uns', {}):
                value = read_elem(handle['uns'][key])
                if isinstance(value, (str, bytes, int, float)):
                    citation[key] = value.decode() if isinstance(value,bytes) else value
    length = len(ids)
    strategy = spec.get('library_strategy', 'unresolved')
    mathys_library = _mathys_metadata(columns, ids, spec) if strategy=='mathys_batch_mapping' else None
    donor, donor_column = _pick(columns, ['donor_id','individual','individual_ID'], length)
    diagnosis, diagnosis_column = _pick(columns, ['disease','Diagnosis','diagnosis'], length)
    cell_type, _ = _pick(columns, ['cell_type','cluster','annotation'], length)
    region, _ = _pick(columns, ['tissue','region','brain_region'], length)
    sex, _ = _pick(columns, ['sex','Sex'], length)
    resolution = spec.get('library_resolution', 'unresolved_capture')
    verified = bool(spec.get('capture_identity_verified', False))
    library = _text(None, length)
    barcode = _text(None, length)
    equivalence_resolution = 'unavailable_original_barcode'
    if strategy=='velmeshev_sample':
        library, _ = _pick(columns, ['sample','sample_id'], length)
        barcode = ids.str.extract(r'^([ACGTN]+-\d+)', expand=False).fillna('')
        equivalence_resolution = 'source_sample_and_original_barcode'
    elif strategy=='c9_chip':
        library, _ = _pick(columns, ['chip'], length)
        if 'barcode' in columns:
            barcode = _text(columns['barcode'])
            equivalence_resolution = 'source_chip_and_original_barcode'
        # Numeric occipital export indices do not establish barcode identity.
    elif strategy=='library_column':
        library, _ = _pick(columns, ['library_id'], length)
        barcode = ids
        equivalence_resolution = 'source_library_and_original_barcode'
    elif strategy=='seaad_exp_component':
        components = _text(columns.get('exp_component_name', ids))
        match = components.str.extract(r'^(?P<barcode>[ACGTN]+)-(?P<capture>.+)$')
        library = match['capture'].fillna('').astype('string')
        barcode = match['barcode'].fillna('').astype('string')
        equivalence_resolution = 'source_experiment_suffix_and_barcode'
    elif strategy=='mathys_batch_mapping':
        library = mathys_library
        barcode = ids.str.extract(r'_([ACGTN]+-\d+)$', expand=False).fillna('')
        equivalence_resolution = 'source_batch_gem_and_original_barcode'
    elif strategy in {'psychad_donor_replicate','psychad_public_pool_map'}:
        # Preserve candidate labels but never certify donor-replicate as capture.
        library = ids.str.extract(r'^(Donor_\d+-\d+)-[ACGTN]+-\d+$', expand=False).fillna('')
        if strategy=='psychad_public_pool_map':
            audit_path = Path(spec['capture_mapping_audit_path'])
            if hashlib.sha256(audit_path.read_bytes()).hexdigest()!=spec['capture_mapping_audit_sha256']:
                raise ValueError('PsychAD capture mapping audit hash changed')
            audit = json.loads(audit_path.read_text())
            entry = next((s for s in audit['sources'] if Path(s['source']).resolve()==Path(spec['path']).resolve()), None)
            if entry is None: raise ValueError('PsychAD source absent from capture mapping audit')
            actual_counts = library.value_counts().to_dict()
            expected_counts = {group['label']:group['cells'] for group in entry['cell_groups']}
            if actual_counts!=expected_counts:
                raise ValueError('PsychAD source cell identities changed since capture audit')
            mapping = {group['label']:group['resolved_pool'] for group in entry['cell_groups']}
            columns['capture_fragment_id'] = library.copy()
            library = library.map(mapping).fillna('').astype('string')
            barcode = ids.str.extract(r'^Donor_\d+-\d+-([ACGTN]+)-\d+$', expand=False).fillna('')
            equivalence_resolution = 'public_author_pool_and_10x_nucleotide_barcode'
    elif strategy in {'barcode_prefix','pd_public_pool','als_author_project'}:
        library = ids.str.extract(r'^(.*?)[_-][ACGTN]{12,}(?:[-_].*)?$', expand=False).fillna('')
        if strategy=='als_author_project':
            barcode = ids.str.extract(r'^[^_]+_([ACGTN]+-\d+)$', expand=False).fillna('')
            equivalence_resolution = 'author_10x_project_and_original_barcode'
    global_library = library.map(lambda value: f'{study}:{value}' if value else '').astype('string')
    capture_valid = verified & library.ne('')
    if strategy=='pd_public_pool':
        table_path = Path(spec.get('capture_metadata_path', PD_CAPTURE_TABLE))
        if hashlib.sha256(table_path.read_bytes()).hexdigest()!=spec['capture_metadata_sha256']:
            raise ValueError('public PD capture table hash changed')
        normalize = lambda value: re.sub(r'[_-][ce]?([12])$', r'_\1',
            str(value).lower().replace('pd-', '').replace('-', '_'))
        documented = set(pd.read_csv(table_path).Pool_name.map(normalize))
        capture_valid = capture_valid & library.map(normalize).isin(documented)
        barcode = ids.str.extract(r'[\-_]([ACGTN]{12,}(?:-\d+)?)$', expand=False).fillna('')
        equivalence_resolution = 'author_public_capture_pool_and_original_barcode'
    equivalence = pd.Series(['']*length, dtype='string')
    if verified:
        identifiable = capture_valid & barcode.ne('')
        equivalence.loc[identifiable] = global_library.loc[identifiable] + '|' + barcode.loc[identifiable]
    missing_donor = donor.str.lower().isin(['','unknown','not provided','na','nan','n/a'])
    canonical = donor.map(lambda value: f'{study}:{value}' if value else '').astype('string').where(~missing_donor, '')
    link = pd.Series(['source_participant_id' if value else 'missing_source_donor' for value in donor], dtype='string')
    if source_id=='velmeshev2019':
        mapping = pd.read_csv(ASD_DONOR_MAP, sep='\t', dtype=str, keep_default_na=False)
        mapping = mapping[mapping.dataset.eq('velmeshev2019')].set_index('donor_id')
        matched = donor.map(mapping.donor_uid)
        canonical = matched.fillna(canonical).astype('string')
        link = donor.map(mapping.link).fillna('unmapped_source_donor').replace('', 'source_id_verified').astype('string')
    standardized = pd.DataFrame({'source_row': np.arange(length, dtype=np.int64),
        'source_cell_id': ids, 'source_id': source_id, 'dataset': spec.get('dataset', source_id),
        'study': study, 'source_donor_id': donor, 'donor_id': canonical,
        'canonical_donor_id': canonical, 'donor_link_status': link,
        'diagnosis_original': diagnosis, 'diagnosis_source': diagnosis,
        'diagnosis': _diagnosis(diagnosis), 'cell_type': cell_type,
        'region': region, 'region_raw': region, 'sex': sex,
        'library_id': global_library.where(capture_valid, ''), 'library_source_id': library,
        'candidate_library_id': global_library,
        'library_resolution': resolution, 'capture_identity_verified': capture_valid,
        'cell_equivalence_key': equivalence,
        'cell_equivalence_resolution': equivalence_resolution,
        'species': 'Homo sapiens', 'tissue_context': 'postmortem brain',
        'donor_diagnosis_conflict': canonical.isin(['D_EXAMPLE001','D_EXAMPLE002','D_EXAMPLE003']),
        'diagnosis_missing': diagnosis.str.lower().isin(['','unknown','not provided','na','nan','n/a']),
        'donor_missing': missing_donor})
    if strategy=='mathys_batch_mapping':
        standardized['diagnosis_basis'] = 'Pathologic_diagnosis_of_AD; negative is not certified clinically healthy'
        standardized['diagnosis'] = diagnosis.map({'yes':'AD_pathology_positive','no':'AD_pathology_negative'}).fillna(diagnosis)
        standardized['sex_encoding'] = 'source_msex_numeric_preserved'
    for name in ['Age','age','Age at death','age_death','PMI','pmi_hours','RIN','rin',
            'sample','sample_id','sampleID','Source','SubID_export_synapse','is_primary_data',
            'AD','ADHD','ALS','BD_ALL','Control','DLBD','FTD','MDD','MS','PD','PTSD','SCZ',
            'Aging','TD_ALL','Tauopathy','Vascular','ASHCVD','ADNC','Cognitive status','Specimen ID']:
        if name in columns:
            standardized['source_'+name] = _text(columns[name])
    if 'capture_fragment_id' in columns:
        standardized['source_capture_fragment_id'] = _text(columns['capture_fragment_id'])
    standardized['training_label_eligible'] = ~(standardized.diagnosis_missing | standardized.donor_missing | standardized.donor_diagnosis_conflict)
    if 'mathys_donor_mapping_conflict' in columns:
        standardized['source_donor_mapping_conflict'] = columns['mathys_donor_mapping_conflict']
        standardized.loc[standardized.source_donor_mapping_conflict, 'training_label_eligible'] = False
    standardized.attrs['source_audit'] = {'path': spec['path'], 'matrix_key': spec['matrix_key'],
        'gene_table_key': gene_key, 'shape': list(shape), 'donor_column': donor_column,
        'diagnosis_column': diagnosis_column, 'capture_identity_verified': verified,
        'library_resolution': resolution, 'citation_metadata': citation,
        'expression_values_read': False, 'count_values_verified': False}
    # Older AnnData versions cannot write pandas StringArray; preserve values
    # using ordinary object strings rather than requiring experimental options.
    for name in standardized.select_dtypes(include=['string']).columns:
        standardized[name] = standardized[name].astype(object)
    for name in standardized.select_dtypes(include=['boolean']).columns:
        standardized[name] = standardized[name].fillna(False).astype(bool)
    var['source_feature_row'] = np.arange(len(var), dtype=np.int64)
    var['source_gene_id'] = var.index.astype(str)
    names = next((name for name in ['gene_symbol','feature_name','gene_name'] if name in var), None)
    var['gene_symbol'] = var[names].astype(str).to_numpy() if names else var.index.astype(str)
    identifiers = pd.Series(var.index.astype(str), dtype='string')
    for name in ['ensembl_id','gene_ids','feature_id','gene_id']:
        if name in var and not identifiers.str.match(r'^ENSG\d+(?:\.\d+)?$').all():
            candidate = _text(var[name].to_numpy())
            match = candidate.str.match(r'^ENSG\d+(?:\.\d+)?$')
            identifiers = identifiers.where(~match, candidate)
    var['ensembl_id'] = identifiers.where(identifiers.str.match(r'^ENSG\d+(?:\.\d+)?$'), '').str.replace(r'\.\d+$', '', regex=True).to_numpy()
    var['is_mito'] = var.gene_symbol.str.upper().str.startswith('MT-').to_numpy()
    return standardized, var


def write_manifest(path=None):
    path = HERE/'manifests/h5ad_sources_20261126.json' if path is None else Path(path)
    sources = build_source_specs()
    value = {'schema_version':1, 'created_date_KST':'2026-11-26', 'expression_values_read':False,
        'sources':sources, 'excluded_sources':[{'pattern':'Aging_Cohort__4442d412.h5ad',
            'reason':'PsychAD Aging reuses donors in MSSM/HBCC; do not concatenate as a new cohort'},
            {'pattern':'*_qc.h5ad, annotation/_tmp, integrated/v0a_neurons.h5ad',
             'reason':'QC/annotation/subset derivatives; use authoritative raw sources once'}],
        'capture_policy':'Unverified donor-replicate or barcode-prefix units are explicit metadata-review cases, not certified physical captures.',
        'source_identity_policy':'Same study library IDs join across diagnosis-conditioned files; donor IDs never silently substitute for capture IDs.'}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    return path


if __name__=='__main__':
    print(write_manifest())
