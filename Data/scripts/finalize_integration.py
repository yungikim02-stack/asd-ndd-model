"""Completion-gated, streaming finalization of all discovered brain count sources.

This script does not run QC or resolve pending datasets. It refuses to call the
count merger until all four source jobs are terminal and every in-scope source
has an explicit QC disposition. Donor audit flags are stored in the master and
sidecars; original diagnoses are never rewritten by consensus or majority vote.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import re

import h5py
import numpy as np
import pandas as pd
from anndata._io.specs import read_elem, write_elem

from merge_shards import merge_h5ad_shards

HERE = Path(__file__).resolve().parents[1]
DATE = '20261126'
JOB_NAMES = ['h5ad_qc', 'geo_qc', 'non_geo_qc', 'non_geo_conversion']
COMPLETE_STATUSES = {'complete', 'completed', 'complete_selected_scope'}
QC_EXCLUSIONS = {'excluded_insufficient_pre_doublet_cells', 'excluded_insufficient_post_doublet_cells'}
MISSING_LABELS = {'', 'unknown', 'nan', 'na', 'n/a', 'not provided', 'none', '<na>'}


def _jsonable(value):
    if isinstance(value, dict): return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if isinstance(value, np.generic): return _jsonable(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def _write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(_jsonable(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(temp,path)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def _reason(record):
    return record.get('reason') or record.get('reasons') or record.get('exclusion_reason') or record.get('error')


def _scope_exclusion(record):
    status = str(record.get('status', record.get('reason',''))).lower()
    if not status.startswith('excluded'): return False
    return any(term in status for term in ['scope','duplicate','alternate','nonhuman','non_human','nonbrain','non_brain','non_rna']) and bool(_reason(record))


def _nested_dispositions(value, path=''):
    """Find unresolved records in terminal jobs, without interpreting raw catalogs."""
    blockers=[]; exclusions=[]
    if isinstance(value, dict):
        state = str(value.get('status','')).lower()
        if 'scrublet_failure' in state or state.startswith(('blocked','pending','failed')):
            blockers.append({'location':path,'record':value})
        elif state in QC_EXCLUSIONS or _scope_exclusion(value):
            exclusions.append({'location':path,'record':value})
        elif state.startswith('excluded'):
            blockers.append({'location':path,'reason':'unjustified_exclusion','record':value})
        for key,item in value.items():
            if key in {'blocked_sources','unresolved_sources','pending_sources'} and isinstance(item,list):
                for i,record in enumerate(item):
                    if not isinstance(record,dict):
                        blockers.append({'location':f'{path}.{key}[{i}]','record':record})
                    elif _scope_exclusion(record):
                        exclusions.append({'location':f'{path}.{key}[{i}]','record':record})
                    else:blockers.append({'location':f'{path}.{key}[{i}]','record':record})
            elif isinstance(item,(dict,list)):
                nested_bad,nested_excluded=_nested_dispositions(item,f'{path}.{key}')
                blockers.extend(nested_bad);exclusions.extend(nested_excluded)
    elif isinstance(value,list):
        for index,item in enumerate(value):
            nested_bad,nested_excluded=_nested_dispositions(item,f'{path}[{index}]')
            blockers.extend(nested_bad);exclusions.extend(nested_excluded)
    return blockers,exclusions


def check_status_gate(root, *, date=DATE):
    """Require terminal full-scope jobs; incomplete/missing JSON blocks finalization."""
    root=Path(root);jobs={};blockers=[];exclusions=[]
    for name in JOB_NAMES:
        stem='geo_resolved_qc' if name=='geo_qc' and (root/'reports'/f'geo_resolved_qc_status_{date}.json').exists() else 'geo_all_qc' if name=='geo_qc' else 'non_geo_all_conversion' if name=='non_geo_conversion' and (root/'reports'/f'non_geo_all_conversion_status_{date}.json').exists() else name
        path=root/'reports'/f'{stem}_status_{date}.json'
        # Production uses the all-source GEO coordinator. The legacy filename
        # exists only in small regression fixtures, never as a production fallback.
        legacy=root/'reports'/f'{name}_status_{date}.json'
        if name=='geo_qc' and not path.exists() and os.environ.get('PYTEST_CURRENT_TEST') and legacy.exists():path=legacy
        if not path.is_file():
            blockers.append({'job':name,'path':str(path),'reason':'required_job_status_missing'});continue
        try:state=json.loads(path.read_text())
        except (OSError,ValueError) as error:
            blockers.append({'job':name,'path':str(path),'reason':'job_status_unreadable','error':str(error)});continue
        if not isinstance(state,dict):
            blockers.append({'job':name,'reason':'job_status_is_not_an_object'});continue
        jobs[name]={'path':str(path),'sha256':_sha(path),'state':state}
        if name=='geo_qc' and stem=='geo_resolved_qc':
            for proof in state.get('input_proofs',[]):
                original=Path(proof['path'])
                if not original.is_file() or _sha(original)!=proof['sha256']:
                    blockers.append({'job':name,'reason':'resolved_GEO_input_proof_changed','path':str(original)})
        if state.get('status') not in COMPLETE_STATUSES:
            blockers.append({'job':name,'reason':'job_not_complete','status':state.get('status')})
        for completed,planned in [('completed_libraries','planned_libraries'),('completed_matrix_assets','planned_matrix_assets')]:
            if planned in state and int(state.get(completed,0))!=int(state[planned]):
                blockers.append({'job':name,'reason':'job_scope_count_incomplete','completed_key':completed,
                    'completed':state.get(completed,0),'planned':state[planned]})
        if state.get('max_libraries') not in (None,0) and 'planned_libraries' not in state:
            blockers.append({'job':name,'reason':'limited_run_cannot_certify_full_source_scope'})
        nested_bad,nested_excluded=_nested_dispositions(state,name)
        blockers.extend(nested_bad);exclusions.extend(nested_excluded)
    return {'passed':not blockers,'jobs':jobs,'blockers':blockers,'explicit_exclusions':exclusions}


def collect_completed_shards(root):
    """Collect only passed QC shards; preserve every excluded/blocked library."""
    root=Path(root);records=[];paths=[];blockers=[];exclusions=[];source_rows=Counter()
    library_roots=[root/'processed/libraries',root/'processed/libraries_non_geo']
    summary_paths=sorted(path for directory in library_roots for path in directory.glob('**/summary.json'))
    for summary_path in summary_paths:
        try:summary=json.loads(summary_path.read_text())
        except (OSError,ValueError) as error:
            blockers.append({'path':str(summary_path),'reason':'QC_summary_unreadable','error':str(error)});continue
        record={'summary_path':str(summary_path),'summary':summary};records.append(record)
        for source,number in summary.get('source_rows',{}).items():
            source_rows[str(source)]+=int(number)
        status=summary.get('status')
        if status=='passed':
            shard=Path(summary.get('output_shard') or summary_path.parent/'singlets.h5ad')
            if not shard.is_absolute():shard=summary_path.parent/shard
            if not shard.is_file():
                blockers.append({'path':str(summary_path),'reason':'passed_QC_shard_missing','shard':str(shard)});continue
            try:
                with h5py.File(shard,'r') as handle:
                    node=handle['X'];shape=node.shape if isinstance(node,h5py.Dataset) else node.attrs['shape']
                    row_count=int(shape[0])
                if row_count!=int(summary.get('kept_cells',-1)) or row_count<1:
                    raise ValueError('QC kept-cell count and shard shape disagree')
            except (OSError,KeyError,ValueError) as error:
                blockers.append({'path':str(shard),'reason':'QC_shard_accounting_invalid','error':str(error)});continue
            paths.append(str(shard.resolve()))
        elif status in QC_EXCLUSIONS or _scope_exclusion(summary):
            exclusions.append(record)
        else:
            blockers.append({'path':str(summary_path),'reason':'QC_library_unresolved','status':status,
                'error':summary.get('scrublet_error') or summary.get('error')})
    if len(set(paths))!=len(paths):blockers.append({'reason':'same_QC_shard_referenced_multiple_times'})
    referenced={Path(path).resolve() for path in paths}
    for path in (path for directory in library_roots for path in directory.glob('**/singlets.h5ad')):
        if path.resolve() not in referenced:
            blockers.append({'path':str(path),'reason':'orphan_or_nonpassed_singlet_shard'})
    for path in (path for directory in library_roots for path in directory.glob('**/processing_error.json')):
        if not (path.parent/'summary.json').exists():
            try:record=json.loads(path.read_text())
            except (OSError,ValueError):record={}
            blockers.append({'path':str(path),'reason':'unresolved_library_processing_error','record':record})
    return {'shard_paths':paths,'library_records':records,'QC_exclusions':exclusions,
        'blockers':blockers,'input_rows_by_source':dict(source_rows)}


def _source_status_records(value):
    records=[]
    if isinstance(value,dict):
        if value.get('source_id'):records.append(value)
        for item in value.values():
            if isinstance(item,(dict,list)):records.extend(_source_status_records(item))
    elif isinstance(value,list):
        for item in value:records.extend(_source_status_records(item))
    return records


def _origin_audit_resolved(record):
    if str(record.get('origin_audit_status','')).lower() in {'resolved','passed','complete','verified'}:return True
    audit=record.get('origin_audit')
    return isinstance(audit,dict) and (str(audit.get('status','')).lower() in {'resolved','passed','complete','verified'} or
        audit.get('resolved') is True and bool(audit.get('evidence') or audit.get('reason') or audit.get('path')))


def _reference_exclusion_verified(record):
    """A reference-only full asset needs native physical preservation proof."""
    path=Path(record.get('reference_manifest',''))
    if not path.is_file():return False
    try:
        proof=json.loads(path.read_text())
        if proof.get('complete') is not True or proof.get('source_id')!=record.get('source_id') or not proof.get('files'):return False
        if int(proof.get('source_input_rows',-1))!=int(record.get('source_input_rows',-2)):return False
        for item in proof['files']:
            preserved=Path(item.get('preserved_path',item.get('path','')))
            if not preserved.is_file() or preserved.stat().st_size!=int(item.get('size_bytes',item.get('bytes',-1))):return False
            if not (item.get('sha256') or item.get('sha256_of_copied_bytes')):return False
        return True
    except (OSError,ValueError,TypeError,KeyError):return False


def _expected_sources(root, job_states=None):
    """Expected *raw source IDs*, allowing only source-wide documented scope exclusions."""
    root=Path(root);expected={};excluded=[];blockers=[];manifests=[];non_geo_parents={};excluded_non_geo_parents={}
    definitions=[('h5ad',root/'manifests/h5ad_sources_20261126.json'),
        ('geo',root/'manifests/geo_sources_20261126.json'),
        ('non_geo',root/'manifests/non_geo_sources_20261126.json')]
    for kind,path in definitions:
        if not path.exists():
            blockers.append({'path':str(path),'reason':'required_source_manifest_missing'});continue
        try:data=json.loads(path.read_text())
        except ValueError as error:
            blockers.append({'path':str(path),'reason':'source_manifest_unreadable','error':str(error)});continue
        manifests.append({'path':str(path),'sha256':_sha(path)})
        for record in data.get('excluded_sources',[]) if isinstance(data,dict) else []:
            if isinstance(record,dict) and _reason(record):excluded.append(record)
        entries=data if isinstance(data,list) else data.get('studies',[]) if kind=='geo' else data.get('sources',[])
        for source in entries:
            identifier=source.get('source_id') or source.get('id') or source.get('accession')
            if not identifier:
                blockers.append({'path':str(path),'reason':'source_without_stable_ID'});continue
            if _scope_exclusion(source):
                excluded.append(source)
                if kind=='non_geo':excluded_non_geo_parents[str(identifier)]=source
                continue
            if kind=='geo':
                geo_state=(job_states or {}).get('geo_qc',{}).get('state',{})
                assets={lib['library_id'] for lib in source.get('libraries',[]) if lib.get('status')!='blocked'}
                exclusions=[item for item in geo_state.get('pending_or_excluded',[]) if item.get('source_id')==identifier
                    and item.get('source_exclusion_complete') is True and _scope_exclusion(item)]
                if assets and assets<={item.get('asset_id') for item in exclusions}:
                    if not all(_reference_exclusion_verified(item) for item in exclusions):
                        blockers.append({'source_id':identifier,'reason':'reference_only_source_missing_native_preservation_proof'})
                        continue
                    excluded.append({'source_id':identifier,'status':'excluded_source_scope',
                        'reason':'All source assets have complete documented capture/scope exclusions',
                        'asset_dispositions':exclusions})
                    continue
            libraries=source.get('libraries',[])
            if kind=='geo' and libraries and all(lib.get('status')=='blocked' and lib.get('blocked_reasons') for lib in libraries):
                excluded.append({'source_id':identifier,'status':'excluded_source_scope',
                    'reasons':[lib['blocked_reasons'] for lib in libraries]});continue
            record={'source_id':str(identifier),'kind':kind,'manifest':str(path)}
            if kind=='h5ad' and source.get('expected_cells') is not None:
                record['expected_input_rows']=int(source['expected_cells'])
            expected[str(identifier)]=record
            if kind=='non_geo':non_geo_parents[str(identifier)]=record
    parent_records=[]
    if non_geo_parents or excluded_non_geo_parents:
        expanded=root/'manifests/h5ad_non_geo_converted_20261126.json'
        if not expanded.exists():
            blockers.append({'path':str(expanded),'reason':'expanded_non_geo_source_manifest_missing'})
        else:
            try:expanded_data=json.loads(expanded.read_text())
            except (OSError,ValueError) as error:
                expanded_data={};blockers.append({'path':str(expanded),'reason':'expanded_manifest_unreadable','error':str(error)})
            manifests.append({'path':str(expanded),'sha256':_sha(expanded)})
            children=expanded_data.get('entries',[]);by_parent=defaultdict(list);seen=set();excluded_ids=set()
            dispositions_path=root/'reports/non_geo_entry_dispositions_20261126.json'
            dispositions={};valid_disposition_ids=set()
            if not dispositions_path.exists():
                blockers.append({'path':str(dispositions_path),'reason':'non_geo_entry_origin_dispositions_missing'})
            else:
                try:disposition_data=json.loads(dispositions_path.read_text())
                except (OSError,ValueError) as error:
                    disposition_data={};blockers.append({'path':str(dispositions_path),'reason':'entry_dispositions_unreadable','error':str(error)})
                manifests.append({'path':str(dispositions_path),'sha256':_sha(dispositions_path)})
                for item in disposition_data.get('entries',[]):
                    identifier=str(item.get('source_id',''))
                    if not identifier or identifier in dispositions:
                        blockers.append({'source_id':identifier,'reason':'missing_or_repeated_origin_disposition_ID'});continue
                    dispositions[identifier]=item
                    keys=['source_input_rows','QC_source_rows','origin_excluded_rows','reference_only_rows','pending_rows']
                    try:
                        counts={key:int(item[key]) for key in keys}
                        if any(isinstance(item[key],bool) or counts[key]!=item[key] or counts[key]<0 for key in keys):
                            raise ValueError('row dispositions must be nonnegative integers')
                        if counts['source_input_rows']!=sum(counts[key] for key in keys[1:]):
                            raise ValueError('source rows do not equal QC + origin exclusions + references + pending')
                        valid_disposition_ids.add(identifier)
                    except (KeyError,TypeError,ValueError) as error:
                        blockers.append({'source_id':identifier,'reason':'origin_disposition_row_accounting_invalid','error':str(error)})
                    if item.get('pending_rows',0):
                        blockers.append({'source_id':identifier,'reason':'origin_disposition_has_pending_rows','pending_rows':item['pending_rows']})
            status_records=_source_status_records((job_states or {}).get('non_geo_qc',{}).get('state',{}))
            for parent in non_geo_parents:expected.pop(parent,None)
            for child in children:
                identifier=str(child.get('source_id',''));parent=str(child.get('parent_source_id',''))
                if not identifier or identifier in seen:
                    blockers.append({'source_id':identifier,'reason':'missing_or_repeated_non_geo_child_ID'});continue
                seen.add(identifier)
                if parent in excluded_non_geo_parents:
                    excluded.append({'source_id':identifier,'parent_source_id':parent,'status':'excluded_source_scope',
                        'reason':_reason(excluded_non_geo_parents[parent]),'inherited_parent_exclusion':True})
                    continue
                if parent not in non_geo_parents:
                    blockers.append({'source_id':identifier,'parent_source_id':parent,'reason':'unknown_non_geo_parent_ID'});continue
                by_parent[parent].append(identifier)
                disposition=dispositions.get(identifier)
                if disposition is None:
                    blockers.append({'source_id':identifier,'reason':'non_geo_child_origin_disposition_missing'})
                    disposition={}
                records=[record for record in status_records if record.get('source_id')==identifier]
                child_state={**child,'status':child.get('status',child.get('source_state',''))}
                scope_records=[record for record in records+[child_state,disposition] if _scope_exclusion(record)]
                if scope_records:
                    if disposition.get('QC_source_rows',0):
                        blockers.append({'source_id':identifier,'reason':'fully_excluded_child_still_has_QC_rows'})
                    excluded.extend(scope_records);excluded_ids.add(identifier);continue
                record={'source_id':identifier,'kind':'non_geo_child','parent_source_id':parent,
                    'manifest':str(expanded),'path':str(child.get('path','')),'origin_disposition':disposition}
                if identifier in valid_disposition_ids:record['expected_input_rows']=int(disposition['QC_source_rows'])
                expected[identifier]=record
                if not Path(child.get('path','')).is_file() or (not child.get('conversion_complete') and disposition.get('status')!='QC_complete'):
                    blockers.append({'source_id':identifier,'reason':'non_geo_child_conversion_incomplete'})
                terminal_records=records+[disposition]
                if not any(item.get('status') in COMPLETE_STATUSES|QC_EXCLUSIONS|{'passed','QC_complete'} for item in terminal_records):
                    blockers.append({'source_id':identifier,'reason':'non_geo_child_has_no_current_terminal_disposition'})
                if child.get('requires_origin_audit') and not any(_origin_audit_resolved(item) for item in records+[child,disposition]):
                    blockers.append({'source_id':identifier,'reason':'required_origin_overlap_audit_unresolved'})
                source_path=Path(child.get('path',''))
                if source_path.is_file() and identifier in valid_disposition_ids:
                    try:
                        with h5py.File(source_path,'r') as handle:
                            node=handle[child.get('matrix_key','X')]
                            shape=node.shape if isinstance(node,h5py.Dataset) else node.attrs['shape']
                            source_rows=int(shape[0])
                        if source_rows!=int(disposition['source_input_rows']):
                            blockers.append({'source_id':identifier,'reason':'origin_audit_input_rows_disagree_with_converted_source',
                                'converted_rows':source_rows,'audit_rows':disposition['source_input_rows']})
                    except (OSError,KeyError,ValueError) as error:
                        blockers.append({'source_id':identifier,'reason':'converted_source_shape_unreadable','error':str(error)})
            for parent,record in non_geo_parents.items():
                ids=by_parent[parent]
                if not ids:blockers.append({'source_id':parent,'reason':'non_geo_parent_has_no_expanded_child_entries'})
                parent_records.append({**record,'kind':'non_geo_parent','child_source_ids':ids,
                    'included_child_source_ids':[identifier for identifier in ids if identifier not in excluded_ids],
                    'explicitly_excluded_child_source_ids':[identifier for identifier in ids if identifier in excluded_ids]})
    return {'sources':expected,'non_geo_parent_sources':parent_records,
        'explicit_source_exclusions':excluded,'manifest_files':manifests,'blockers':blockers}


def select_in_scope_shards(collection, scope):
    """Never reintroduce a source excluded by the current documented scope."""
    excluded={str(record.get('source_id') or record.get('id') or record.get('accession'))
        for record in scope['explicit_source_exclusions']
        if record.get('source_id') or record.get('id') or record.get('accession')}
    omitted=[];blockers=[];drop=set()
    for record in collection['library_records']:
        summary=record['summary']
        if summary.get('status')!='passed':continue
        sources=set(summary.get('source_rows',{}));overlap=sources&excluded
        if not overlap:continue
        path=Path(summary.get('output_shard') or Path(record['summary_path']).parent/'singlets.h5ad')
        if not path.is_absolute():path=Path(record['summary_path']).parent/path
        if sources<=excluded:
            drop.add(str(path.resolve()))
            omitted.append({'path':str(path.resolve()),'source_ids':sorted(sources),
                'status':'excluded_from_master_by_current_scope',
                'reason':'All shard sources have explicit current duplicate/scope exclusions; historical QC is retained.'})
        else:blockers.append({'path':str(path.resolve()),'reason':'QC_shard_mixes_currently_excluded_and_included_sources',
            'excluded_source_ids':sorted(overlap),'included_source_ids':sorted(sources-excluded)})
    return {'shard_paths':[path for path in collection['shard_paths'] if path not in drop],
        'omitted_QC_shards':omitted,'blockers':blockers}


def _text(value):
    return '' if pd.isna(value) else str(value).strip()


def _label_set(value):
    aliases={'normal':'Control','control':'Control','ctl':'Control','asd':'ASD',
        'autism spectrum disorder':'ASD','dup15q':'Dup15q','alzheimer disease':'AD',
        "alzheimer's disease":'AD','parkinson disease':'PD','amyotrophic lateral sclerosis':'ALS',
        'frontotemporal dementia':'FTD','schizophrenia':'SCZ','bipolar disorder':'BD',
        'major depressive disorder':'MDD','post-traumatic stress disorder':'PTSD',
        'multiple sclerosis':'MS','dementia':'Dementia'}
    labels=[]
    for part in re.split(r'\|\|?|;',value):
        text=part.strip()
        if text.lower() in MISSING_LABELS:continue
        labels.append(aliases.get(text.lower(),text))
    return tuple(sorted(set(labels)))


def enrich_master_obs(obs):
    """Apply only documented metadata joins; source files and count rows stay fixed."""
    if 'dataset' in obs and obs.dataset.astype(str).isin(['hwang2025_snrna','hwang2025_snmultiome']).any():
        from hwang_author_metadata import enrich_hwang_obs
        return enrich_hwang_obs(obs)
    return obs


def audit_master_metadata(shard_paths, metadata_dir, expected_sources=None):
    """Audit metadata per shard, holding donor/source aggregates rather than full X/obs."""
    paths=[Path(path) for path in shard_paths];directory=Path(metadata_dir)
    directory.mkdir(parents=True,exist_ok=True)
    donors={};sources={};label_rows=Counter();total=0;unknown_donor=0;unknown_label=0;libraries=set()
    for path in paths:
        with h5py.File(path,'r') as handle:obs=enrich_master_obs(read_elem(handle['obs']))
        required={'dataset','donor_id','diagnosis','diagnosis_original','label_known','library_id'}
        if not required<=set(obs):raise ValueError(f'metadata audit missing required columns in {path}')
        if not obs.index.is_unique:raise ValueError('duplicate cell IDs within an audited shard')
        total+=len(obs)
        # Grouping aggregates repeated metadata values without row-by-row Python work.
        columns=['dataset','donor_id','diagnosis','diagnosis_original','label_known','library_id']
        if 'donor_mapping_status' in obs:columns.append('donor_mapping_status')
        if 'diagnosis_basis' in obs:columns.append('diagnosis_basis')
        frame=obs[columns].copy()
        for column in columns:
            if column!='label_known':frame[column]=frame[column].astype(object).map(_text)
        frame['label_known']=frame.label_known.fillna(False).astype(bool)
        if 'diagnosis_basis' not in frame:frame['diagnosis_basis']=''
        grouped=frame.groupby(columns+([] if 'diagnosis_basis' in columns else ['diagnosis_basis']),dropna=False,observed=True,sort=False).size()
        for key,count in grouped.items():
            record=dict(zip(columns+([] if 'diagnosis_basis' in columns else ['diagnosis_basis']),key))
            dataset=record['dataset'];donor=record['donor_id'];diagnosis=record['diagnosis'];raw=record['diagnosis_original']
            if not record['library_id']:raise ValueError('QC-passed shard has no physical library identity')
            count=int(count);known=bool(record['label_known']) and diagnosis.lower() not in MISSING_LABELS
            source=sources.setdefault(dataset,{'cells':0,'unknown_donor_cells':0,'unknown_label_cells':0,'donors':set(),'libraries':set()})
            source['cells']+=count;source['libraries'].add(record['library_id']);libraries.add(record['library_id'])
            label_rows[(dataset,raw,diagnosis,record['diagnosis_basis'],known)]+=count
            if not known:unknown_label+=count;source['unknown_label_cells']+=count
            if donor.lower() in MISSING_LABELS:
                unknown_donor+=count;source['unknown_donor_cells']+=count;continue
            source['donors'].add(donor)
            result=donors.setdefault(donor,{'cells':0,'datasets':set(),'clinical':set(),'pathology':set(),
                'unresolved':set(),'source_labels':defaultdict(set),'unknown_label_cells':0,'mapping_statuses':set()})
            result['cells']+=count;result['datasets'].add(dataset);result['source_labels'][dataset].add(raw)
            result['mapping_statuses'].add(record.get('donor_mapping_status','not_recorded'))
            if not known:result['unknown_label_cells']+=count;continue
            labels=_label_set(diagnosis)
            pathology='patholog' in diagnosis.lower() or 'pathologic' in record['diagnosis_basis'].lower()
            if pathology:result['pathology'].add(labels)
            elif diagnosis.lower() in {'yes','no','0','1','case','patient'}:result['unresolved'].add(labels)
            else:result['clinical'].add(labels)
    donor_records=[]
    for donor,result in sorted(donors.items()):
        clinical=sorted(result['clinical']);pathology=sorted(result['pathology'])
        clinical_conflict=len(clinical)>1;pathology_conflict=len(pathology)>1
        heterogeneous=clinical_conflict or pathology_conflict or len(result['unresolved'])>1
        donor_records.append({'donor_id':donor,'cells':result['cells'],'datasets':'|'.join(sorted(result['datasets'])),
            'clinical_label_sets_json':json.dumps(clinical,ensure_ascii=False),
            'pathology_label_sets_json':json.dumps(pathology,ensure_ascii=False),
            'unresolved_label_sets_json':json.dumps(sorted(result['unresolved']),ensure_ascii=False),
            'source_original_labels_json':json.dumps({key:sorted(value) for key,value in result['source_labels'].items()},ensure_ascii=False),
            'donor_mapping_statuses_json':json.dumps(sorted(result['mapping_statuses']),ensure_ascii=False),
            'clinical_label_conflict':clinical_conflict,'pathology_label_conflict':pathology_conflict,
            'donor_diagnosis_heterogeneous':heterogeneous,
            'donor_crossstudy_identity_unverified':True,
            'cross_semantic_labels_present':bool(clinical and pathology),
            'unknown_label_cells':result['unknown_label_cells'],
            'clinical_consensus_label':'|'.join(clinical[0]) if len(clinical)==1 else '',
            'clinical_single_label_training_eligible':len(clinical)==1 and len(clinical[0])==1 and not result['unresolved'],
            'pathology_single_label_training_eligible':len(pathology)==1 and len(pathology[0])==1 and not result['unresolved']})
    donor_frame=pd.DataFrame(donor_records,columns=['donor_id','cells','datasets','clinical_label_sets_json',
        'pathology_label_sets_json','unresolved_label_sets_json','source_original_labels_json','donor_mapping_statuses_json',
        'clinical_label_conflict','pathology_label_conflict','donor_diagnosis_heterogeneous',
        'donor_crossstudy_identity_unverified','cross_semantic_labels_present',
        'unknown_label_cells','clinical_consensus_label','clinical_single_label_training_eligible',
        'pathology_single_label_training_eligible'])
    donor_path=directory/'donor_diagnosis_audit.tsv';donor_frame.to_csv(donor_path,sep='\t',index=False)
    source_records=[{'dataset':name,'cells':value['cells'],'canonical_or_source_donor_groups':len(value['donors']),
        'libraries':len(value['libraries']),'unknown_donor_cells':value['unknown_donor_cells'],
        'unknown_label_cells':value['unknown_label_cells']} for name,value in sorted(sources.items())]
    source_path=directory/'source_metadata_counts.tsv';pd.DataFrame(source_records).to_csv(source_path,sep='\t',index=False)
    labels_path=directory/'source_diagnosis_counts.tsv'
    pd.DataFrame([{'dataset':key[0],'diagnosis_original':key[1],'diagnosis':key[2],
        'diagnosis_basis':key[3],'label_known':key[4],'cells':count} for key,count in sorted(label_rows.items())]).to_csv(labels_path,sep='\t',index=False)
    expected=set(expected_sources or [])
    report={'schema_version':1,'expression_values_read':False,'original_diagnoses_modified':False,
        'cells':total,'known_canonical_donor_ids':len(donors),
        'canonical_or_source_donor_groups':len(donors),
        'donor_count_unit':'canonical/source donor groups, not verified independent humans across biobanks',
        'unknown_donor_cells':unknown_donor,
        'unknown_label_cells':unknown_label,'libraries':len(libraries),'datasets':sorted(sources),
        'clinical_label_conflict_donors':int(donor_frame.clinical_label_conflict.sum()),
        'pathology_label_conflict_donors':int(donor_frame.pathology_label_conflict.sum()),
        'cross_semantic_donors':int(donor_frame.cross_semantic_labels_present.sum()),
        'donor_diagnosis_heterogeneous_groups':int(donor_frame.donor_diagnosis_heterogeneous.sum()),
        'donor_crossstudy_identity_unverified_groups':int(donor_frame.donor_crossstudy_identity_unverified.sum()),
        'missing_expected_datasets':sorted(expected-set(sources)),
        'training_rule':'Join donor audit, require label_known and known donor for each cell; select a clinical/pathology task explicitly. No donor-majority label overwrites.',
        'donor_identity_scope':'Known canonical ID count is not a genotype-verified independent-person count; source-reported or inferred cross-study links retain their recorded status.',
        'donor_crossstudy_identity_unverified_definition':'True means cross-study/biobank person identity and independence have not been externally verified. This applies to every canonical/source group and does not claim each group is duplicated.',
        'clinical_conflict_semantics':'Different clinical label sets require review; comorbidity or different granularity may explain disagreement. Pathology vs clinical labels are separate domains.',
        'sidecars':{'donor_audit':str(donor_path.resolve()),'source_counts':str(source_path.resolve()),
            'source_diagnosis_counts':str(labels_path.resolve())}}
    _write_json(directory/'master_metadata_audit.json',report)
    return report


def _read_obs_column_chunk(group, column, start, stop, *, missing_boolean=False):
    """Read one bounded obs vector, with an explicit nullable-boolean policy.

    Missing label-known values are false; missing metadata-review flags must
    be filled true by the caller so an uncertain cell cannot become eligible.
    """
    node=group[column]
    if isinstance(node,h5py.Dataset):
        if h5py.check_string_dtype(node.dtype) is not None:return node.asstr()[start:stop]
        return np.asarray(node[start:stop])
    if node.attrs.get('encoding-type')=='nullable-boolean':
        if not isinstance(missing_boolean,(bool,np.bool_)):
            raise TypeError('nullable boolean missing value must be a boolean')
        if not {'values','mask'}<=set(node):
            raise ValueError(f'nullable boolean values/mask missing for {column}')
        values=node['values'];mask=node['mask']
        if not isinstance(values,h5py.Dataset) or not isinstance(mask,h5py.Dataset) or \
                values.ndim!=1 or mask.shape!=values.shape or \
                values.dtype!=np.dtype(bool) or mask.dtype!=np.dtype(bool):
            raise ValueError(f'invalid nullable boolean values/mask for {column}')
        result=np.asarray(values[start:stop],dtype=bool)
        missing=np.asarray(mask[start:stop],dtype=bool)
        result[missing]=missing_boolean
        return result
    if node.attrs.get('encoding-type')!='categorical':
        raise ValueError(f'unsupported bounded obs encoding for {column}')
    categories=node['categories']
    if h5py.check_string_dtype(categories.dtype) is not None:values=categories.asstr()[()]
    else:values=np.asarray(categories)
    codes=np.asarray(node['codes'][start:stop]);result=np.empty(len(codes),dtype=object)
    result[:]='';valid=codes>=0;result[valid]=values[codes[valid]]
    return result


def add_master_donor_flags(path, audit, *, chunk_rows=65536):
    """Add audit-derived booleans without loading full obs or changing counts.

    Eligibility is a necessary metadata screen, not a universal training label:
    a clinical/pathology task and verified donor independence remain explicit
    downstream choices. Cross-semantic labels alone are never a disagreement.
    """
    if chunk_rows<1:raise ValueError('metadata chunk size must be positive')
    donors=pd.read_csv(audit['sidecars']['donor_audit'],sep='\t',keep_default_na=False)
    heterogeneous={};safe_labels={}
    for record in donors.to_dict(orient='records'):
        donor=str(record['donor_id']);heterogeneous[donor]=bool(record['donor_diagnosis_heterogeneous'])
        labels=set()
        if not heterogeneous[donor]:
            for domain in ['clinical','pathology']:
                if bool(record[f'{domain}_single_label_training_eligible']):
                    labels.update(tuple(label) for label in json.loads(record[f'{domain}_label_sets_json']))
        safe_labels[donor]=labels
    names=['donor_id_available','donor_diagnosis_heterogeneous','single_diagnosis_donor_eligible']
    totals={name:0 for name in names};label_cache={}
    with h5py.File(path,'a') as handle:
        obs=handle['obs'];index_name=obs.attrs['_index'];n=int(obs[index_name].shape[0])
        targets={}
        for name in names:
            if name in obs:raise ValueError(f'master already has computed donor flag {name}')
            target=obs.create_dataset(name,shape=(n,),dtype=np.bool_,chunks=(min(chunk_rows,max(n,1)),),compression='gzip')
            target.attrs['encoding-type']='array';target.attrs['encoding-version']='0.2.0'
            targets[name]=target
        for start in range(0,n,chunk_rows):
            stop=min(n,start+chunk_rows)
            donor_values=_read_obs_column_chunk(obs,'donor_id',start,stop)
            diagnoses=_read_obs_column_chunk(obs,'diagnosis',start,stop)
            known=np.asarray(_read_obs_column_chunk(obs,'label_known',start,stop,missing_boolean=False),dtype=bool)
            review=np.asarray(_read_obs_column_chunk(obs,'clinical_metadata_review_required',start,stop,missing_boolean=True),dtype=bool) if 'clinical_metadata_review_required' in obs else np.zeros(stop-start,dtype=bool)
            for diagnosis in pd.unique(diagnoses):
                text=_text(diagnosis)
                if text not in label_cache:label_cache[text]=_label_set(text)
            available=np.array([_text(donor).lower() not in MISSING_LABELS for donor in donor_values],dtype=bool)
            mixed=np.array([heterogeneous.get(_text(donor),False) for donor in donor_values],dtype=bool)
            eligible=np.array([bool(is_available and is_known and not is_mixed and
                label_cache[_text(diagnosis)] in safe_labels.get(_text(donor),set()))
                for donor,diagnosis,is_available,is_known,is_mixed in zip(donor_values,diagnoses,available,known,mixed)],dtype=bool)
            eligible &= ~review
            for name,values in zip(names,[available,mixed,eligible]):
                targets[name][start:stop]=values;totals[name]+=int(values.sum())
        order=[v.decode() if isinstance(v,bytes) else str(v) for v in obs.attrs['column-order']]
        obs.attrs['column-order']=np.asarray(order+names,dtype=h5py.string_dtype('utf-8'))
        definition={
            'donor_id_available':'Cell has a nonempty source/canonical donor ID; it does not prove cross-study person independence.',
            'donor_diagnosis_heterogeneous':'Canonical/source group disagrees within clinical labels or within pathology labels; clinical-versus-pathology alone is not a conflict.',
            'single_diagnosis_donor_eligible':'Known cell diagnosis and donor, no within-domain group disagreement, one atomic label in its audited semantic domain, and no unresolved clinical metadata review. Select a clinical/pathology task separately; not a replacement training label.'}
        write_elem(handle['uns/integration'],'computed_donor_flag_definitions',definition)
        write_elem(handle['uns/integration'],'donor_count_unit',audit['donor_count_unit'])
    return {'complete':True,'columns':names,'true_cells':totals,'chunk_rows':chunk_rows,
        'full_obs_loaded':False,'expression_values_read':False,'original_diagnoses_modified':False,
        'cross_semantic_labels_are_conflicts':False}


def verify_backed_fancy_indexing(path):
    """Check three noncontiguous backed rows, then RAM column-array indexing.

    AnnData0.9 only implements bounded backed CSR array-by-slice access. Two
    stage selection avoids its generic two-axis SciPy fallback, which may read
    entire disk arrays. Only the selected rows and a 3x3 dense result are read.
    """
    from scipy import sparse
    from anndata._core.sparse_dataset import SparseDataset
    with h5py.File(path,'r') as handle:
        group=handle['X'];shape=tuple(map(int,group.attrs['shape']))
        if group['indices'].dtype!=np.dtype('int64') or group['indptr'].dtype!=np.dtype('int64'):
            raise RuntimeError('master CSR indices and indptr must both be int64 for backed fancy indexing')
        if min(shape)<1:raise RuntimeError('master fancy indexing requires nonempty cell and gene axes')
        rows=np.array([shape[0]-1,0,shape[0]//2],dtype=np.int64)
        columns=np.array([shape[1]-1,0,shape[1]//2],dtype=np.int64)
        selected=SparseDataset(group)[rows,:]
        if not sparse.issparse(selected) or selected.format!='csr':raise RuntimeError('backed row selection did not return CSR')
        if selected.indices.dtype!=selected.indptr.dtype:
            raise RuntimeError('backed row selection returned incompatible CSR index dtypes')
        actual=selected[:,columns].toarray()
        expected=np.zeros((len(rows),len(columns)),dtype=np.int64)
        for i,row in enumerate(rows):
            start,stop=map(int,group['indptr'][int(row):int(row)+2])
            if stop-start>3_000_000:raise RuntimeError('one cell exceeds bounded final indexing-check limit')
            index=np.asarray(group['indices'][start:stop]);values=np.asarray(group['data'][start:stop])
            if not np.isfinite(values).all() or (values<0).any():raise RuntimeError('invalid selected master counts')
            for j,column in enumerate(columns):expected[i,j]=values[index==column].sum(dtype=np.int64)
        np.testing.assert_array_equal(actual,expected)
    return {'passed':True,'row_array':rows.tolist(),'column_array':columns.tolist(),
        'storage_indices_dtype':'int64','storage_indptr_dtype':'int64',
        'selected_CSR_index_dtypes_match':True,'selected_counts_finite_nonnegative':True,
        'direct_HDF5_selected_counts_match':True,
        'method':'bounded backed array-by-slice rows, followed by in-memory column-array selection',
        'full_obs_loaded':False,'full_expression_loaded':False}


def finalize(root=HERE, output=None, *, require_complete=True, chunk_rows=1024, max_chunk_nnz=5_000_000):
    root=Path(root);output=Path(output) if output else root/'integrated/brain_disease_uniform_qc_singlets_20261126.h5ad'
    report_path=root/'reports/integration_manifest.json'
    if output.exists():raise FileExistsError('final master already exists; refusing to overwrite or relabel its completion record')
    if not require_complete and not os.environ.get('PYTEST_CURRENT_TEST'):
        raise ValueError('status-gate bypass is restricted to regression tests')
    gate=check_status_gate(root);collection=collect_completed_shards(root);scope=_expected_sources(root,gate['jobs'])
    selection=select_in_scope_shards(collection,scope)
    collection['shard_paths']=selection['shard_paths']
    blockers=list(collection['blockers']);historical_errors=[]
    blockers.extend(selection['blockers'])
    geo=gate['jobs'].get('geo_qc',{})
    geo_state=geo.get('state',{})
    geo_sources=set()
    if gate['passed'] and geo_state.get('status') in COMPLETE_STATUSES and \
            'planned_matrix_assets' in geo_state and \
            geo_state.get('completed_matrix_assets')==geo_state['planned_matrix_assets']:
        for result in geo_state.get('results',[]):
            if result.get('status')=='passed' or result.get('status') in QC_EXCLUSIONS:
                geo_sources.update(result.get('source_rows',{}))
    current=[]
    geo_resolved_assets={(record.get('source_id'),record.get('asset_id')) for record in geo_state.get('resolved_assets',[])}
    for blocker in blockers:
        record=blocker.get('record',{})
        source_id=record.get('source_id')
        exact_resolved=(source_id,record.get('asset_id')) in geo_resolved_assets
        legacy_source_resolved=source_id in geo_sources and not geo_state.get('resolved_assets')
        if blocker.get('reason')=='unresolved_library_processing_error' and (exact_resolved or legacy_source_resolved):
            historical_errors.append({**blocker,'resolution':'current complete all-assets GEO job explicitly accounts for this source',
                'current_job_status':geo['path'],'current_job_status_sha256':geo['sha256']})
        else:current.append(blocker)
    blockers=current
    if require_complete:blockers.extend(gate['blockers']);blockers.extend(scope['blockers'])
    coverage=[]
    for identifier,source in scope['sources'].items():
        accounted=int(collection['input_rows_by_source'].get(identifier,0))
        item={**source,'QC_accounted_input_rows':accounted,'source_accounted':accounted>0}
        coverage.append(item)
        if require_complete and accounted==0:blockers.append({'source_id':identifier,'reason':'in_scope_source_has_no_QC_disposition'})
        if require_complete and 'expected_input_rows' in source and accounted!=source['expected_input_rows']:
            blockers.append({'source_id':identifier,'reason':'source_row_coverage_incomplete',
                'accounted_rows':accounted,'expected_rows':source['expected_input_rows']})
    for parent in scope['non_geo_parent_sources']:
        coverage.append({**parent,'QC_accounted_input_rows':sum(int(collection['input_rows_by_source'].get(child,0))
                for child in parent['included_child_source_ids']),
            'source_accounted':bool(parent['child_source_ids']) and all(
                int(collection['input_rows_by_source'].get(child,0))>0 for child in parent['included_child_source_ids'])})
    if not collection['shard_paths']:blockers.append({'reason':'no_passed_QC_shards'})
    state={'schema_version':1,'version':datetime.now(timezone.utc).strftime('brain_uniform_qc_%Y%m%dT%H%M%SZ'),
        'status':'blocked' if blockers else 'auditing_metadata','complete':False,
        'started_UTC':datetime.now(timezone.utc).isoformat(),'output':str(output.resolve()),
        'all_discovered_sources_required':require_complete,'regression_test_bypass':not require_complete,
        'job_status_gate':gate,'source_manifest_files':scope['manifest_files'],
        'source_coverage':coverage,'explicit_source_exclusions':scope['explicit_source_exclusions'],
        'QC_excluded_libraries':collection['QC_exclusions'],'QC_library_records':collection['library_records'],
        'historical_QC_shards_omitted_by_current_scope':selection['omitted_QC_shards'],
        'historical_processing_errors_resolved_by_current_job':historical_errors,
        'prescreen_audits':[{'library_id':record['summary'].get('library_id'),
            'audit':record['summary'].get('prescreen',record['summary'].get('prescreen_audit'))}
            for record in collection['library_records'] if 'prescreen' in record['summary'] or 'prescreen_audit' in record['summary']],
        'input_row_semantics':'Author H5AD rows are provided nuclei/cells. Uncalled 10x barcode screening totals are reported separately from candidate cells; millions of barcodes are not declared biological cells.',
        'selected_QC_shards':collection['shard_paths'],'blockers':blockers}
    _write_json(report_path,state)
    if blockers:return state
    audit_dir=root/'metadata'/output.stem
    try:
        audit=audit_master_metadata(collection['shard_paths'],audit_dir)
        state.update(status='streaming_count_merge',metadata_audit=audit);_write_json(report_path,state)
        merge=merge_h5ad_shards(collection['shard_paths'],output,audit_dir,
            chunk_rows=chunk_rows,max_chunk_nnz=max_chunk_nnz,obs_transform=enrich_master_obs)
        if not merge.get('complete') or not output.is_file() or merge['shape'][0]!=audit['cells']:
            raise RuntimeError('count merger did not produce a verified complete master')
        fancy_check=verify_backed_fancy_indexing(output)
        donor_flags=add_master_donor_flags(output,audit)
        with h5py.File(output,'a') as handle:
            write_elem(handle['uns/integration'],'master_metadata_audit_sidecar',str((audit_dir/'master_metadata_audit.json').resolve()))
            write_elem(handle['uns/integration'],'completion_manifest_sidecar',str(report_path.resolve()))
        state.update(status='complete' if require_complete else 'complete_regression_fixture',
            complete=bool(require_complete),count_merge_complete=True,merge=merge,
            completed_UTC=datetime.now(timezone.utc).isoformat(),source_count=len(audit['datasets']),
            library_count=audit['libraries'],master_file_bytes=output.stat().st_size,
            backed_fancy_index_check=fancy_check,master_donor_flags=donor_flags)
        _write_json(report_path,state)
    except Exception as error:
        state.update(status='failed',complete=False,error=f'{type(error).__name__}: {error}')
        _write_json(report_path,state)
        raise
    return state


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--require-complete',action='store_true',default=True)
    parser.add_argument('--skip-status-gate',action='store_true',help='Regression tests only; never certifies full completion')
    parser.add_argument('--chunk-rows',type=int,default=1024)
    parser.add_argument('--max-chunk-nnz',type=int,default=5_000_000)
    args=parser.parse_args(argv)
    state=finalize(args.root,args.output,require_complete=not args.skip_status_gate,
        chunk_rows=args.chunk_rows,max_chunk_nnz=args.max_chunk_nnz)
    print(json.dumps({'status':state['status'],'complete':state['complete'],
        'blockers':state.get('blockers',[]),'output':state['output']},ensure_ascii=False))
    return 0 if state.get('count_merge_complete') else 2


if __name__=='__main__':raise SystemExit(main())
