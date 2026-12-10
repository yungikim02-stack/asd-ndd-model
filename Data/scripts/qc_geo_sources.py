#!/usr/bin/env python3
"""Restartable GEO adapters: original RNA counts -> per-capture common QC.

Unknown clinical labels are retained. A GSM identifies a source sample, never an
independent person. Combined matrices require a recorded capture grouping rule.
"""
from __future__ import annotations
import argparse
import csv
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))


class PendingSourceError(RuntimeError):
    """Readable source needing a bounded reader or reliable capture mapping."""


def open_text(path):
    return gzip.open(path,'rt',encoding='utf-8-sig',newline='')if str(path).endswith('.gz')else open(path,encoding='utf-8-sig',newline='')


def normalized_diagnosis(value):
    value=''if value is None else str(value).strip()
    if value.lower()in ('','na','nan','none','unknown','not available'):return ''
    aliases={'control':'Control','controls':'Control','ctl':'Control','ctrl':'Control','normal':'Control',
        'unaffected':'Control','healthy control':'Control','neurotypical':'Control','asd':'ASD',
        'autism spectrum disorder':'ASD','dup15q':'Dup15q','ad':'AD','alzheimer disease':'AD',
        "alzheimer's disease":'AD','pd':'PD','parkinson disease':'PD','mdd':'MDD',
        'major depressive disorder':'MDD','major depressive disorder (mdd)':'MDD'}
    # Unrecognized author labels stay literal, never coerced into a clinical class.
    return aliases.get(value.lower(),value)


def _table_axis(path):
    import pandas as pd
    name=Path(path).name.lower()
    if name.endswith(('.csv','.csv.gz')):
        frame=pd.read_csv(path,dtype=str,keep_default_na=False)
        column='x'if'x'in frame else frame.columns[-1]
        return frame[column].astype(str).tolist()
    with open_text(path)as stream:return [line.rstrip('\r\n').split('\t')[0].strip('"')for line in stream if line.strip()]


def read_table_axis_mtx(paths,*,max_nnz,max_cells):
    import numpy as np
    import pandas as pd
    from scipy import io,sparse
    from source_readers import validate_count_values,aggregate_duplicate_genes
    with open_text(paths['matrix'])as f:
        header=f.readline().lower().split()
        if header[:3]!=['%%matrixmarket','matrix','coordinate']:raise ValueError('Unsupported MatrixMarket storage')
        line=f.readline()
        while line.startswith('%')or not line.strip():line=f.readline()
        genes,cells,nnz=map(int,line.split())
    if nnz>max_nnz or cells>max_cells:raise PendingSourceError('combined_MTX_exceeds_bounded_reader; stream into capture libraries first')
    with open_text(paths['matrix'])as f:matrix=io.mmread(f)
    matrix.data=validate_count_values(matrix.data)
    row_names=_table_axis(paths['features']);cell_names=_table_axis(paths['barcodes'])
    if matrix.shape!=(len(row_names),len(cell_names)):raise ValueError('MTX and CSV axis lengths disagree')
    counts=matrix.T.tocsr();var=pd.DataFrame({'gene_symbol':row_names},index=pd.Index(row_names,name='gene_id'))
    counts,var=aggregate_duplicate_genes(counts,var)
    obs=pd.DataFrame(index=pd.Index(cell_names,name='source_cell_id'))
    return counts,obs,var


def read_dense_gene_csv(path,*,max_nnz=100_000_000,max_cells=1_000_000,rows_per_chunk=64):
    """Stream gene rows into sparse blocks, then transpose; never form dense cohort X."""
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from source_readers import validate_count_values,aggregate_duplicate_genes
    from stream_gene_csv import _cell_header
    from itertools import chain
    chunks=[];gene_ids=[];block=[];nnz=0
    with open_text(path)as stream:
        sample=stream.read(8192);stream.seek(0)
        delimiter='\t'if'\t'in sample.splitlines()[0]else','
        reader=csv.reader(stream,delimiter=delimiter);header=next(reader)
        numbered=((reader.line_num,row) for row in reader)
        first_data=next(((number,row) for number,row in numbered if row),None)
        cells,_layout=_cell_header(header,None if first_data is None else first_data[1])
        if len(cells)>max_cells:raise PendingSourceError('dense_CSV_cell_axis_exceeds_bounded_reader')
        def flush():
            if block:chunks.append(sparse.vstack(block,format='csr'));block.clear()
        for row_number,row in chain([first_data],numbered):
            if not row:continue
            if len(row)!=len(cells)+1:raise ValueError(f'CSV row {row_number} has the wrong number of cells')
            if not row[0].strip():raise ValueError('Missing gene ID in expression CSV')
            try:values=np.asarray(row[1:],dtype=np.float64)
            except ValueError as e:raise ValueError('Nonnumeric CSV expression values')from e
            values=validate_count_values(values)
            where=np.flatnonzero(values);nnz+=len(where)
            if nnz>max_nnz:raise PendingSourceError('dense_CSV_exceeds_bounded_nnz; partition by capture before conversion')
            block.append(sparse.csr_matrix((values[where],where,np.array([0,len(where)])),shape=(1,len(cells))))
            gene_ids.append(row[0])
            if len(block)>=rows_per_chunk:flush()
        flush()
    if not chunks:raise ValueError('Expression CSV contains no gene rows')
    counts=sparse.vstack(chunks,format='csr').T.tocsr()
    var=pd.DataFrame({'gene_symbol':gene_ids},index=pd.Index(gene_ids,name='gene_id'))
    counts,var=aggregate_duplicate_genes(counts,var)
    return counts,pd.DataFrame(index=pd.Index(cells,name='source_cell_id')),var


def _read_metadata(path):
    import pandas as pd
    with open_text(path)as f:line=f.readline()
    return pd.read_csv(path,sep='\t'if'\t'in line else',',dtype=str,keep_default_na=False)


def attach_cell_metadata(library,raw_obs):
    """Exact cell-ID join. Missing/duplicate matches fail rather than reorder counts."""
    from geo_sources import materialize_resource
    import pandas as pd
    if library.get('source_id')=='GSE281069':
        from geo_capture_metadata import attach_gse281069_metadata
        return attach_gse281069_metadata(library,raw_obs)
    rule=library.get('cell_metadata_join',{});needle=rule.get('metadata_filename_contains')
    if not needle:return raw_obs.copy()
    candidates=[r for r in library.get('metadata_resources',[])if needle.lower()in Path(r.get('path',r.get('member',''))).name.lower()]
    if len(candidates)!=1:raise PendingSourceError('cell_metadata_sidecar_missing_or_ambiguous')
    table=_read_metadata(materialize_resource(candidates[0]));key=rule.get('cell_join_key','first column')
    if key not in table.columns:key=table.columns[0]
    ids=table[key].astype(str)
    if ids.duplicated().any():raise ValueError('Duplicate IDs in cell metadata sidecar')
    table=table.set_index(key,drop=False)
    missing=pd.Index(raw_obs.index.astype(str)).difference(table.index)
    allowed_unannotated=library.get('source_id')=='GSE174367' and not table.index.difference(raw_obs.index.astype(str)).size
    if len(missing) and not allowed_unannotated:raise PendingSourceError(f'cell_metadata_ID_join_unresolved:{len(missing)}cells')
    aligned=table.reindex(raw_obs.index.astype(str)).copy();aligned.index=raw_obs.index
    if len(missing):
        aligned=aligned.fillna('')
        aligned['cell_metadata_alignment_status']=['source_cell_absent_from_author_annotation' if value in missing else 'exact_cell_ID_join' for value in raw_obs.index.astype(str)]
    for col in raw_obs:
        if col not in aligned:aligned[col]=raw_obs[col].to_numpy()
    return aligned


def _column(frame,candidates):
    import pandas as pd
    for col in candidates:
        if col in frame:
            values=frame[col].fillna('').astype(str)
            if values.str.strip().ne('').any():return values.to_numpy(),str(col)
    return pd.Series('',index=range(len(frame))).to_numpy(),''


def apply_version_selection(library,raw_obs):
    """Keep one documented processing version; never use diagnosis for cell QC."""
    import numpy as np
    obs=raw_obs.copy()
    obs['_source_asset_row']=obs['source_original_row'].to_numpy(dtype=np.int64)if'source_original_row'in obs else np.arange(len(obs),dtype=np.int64)
    obs['_source_count_row']=np.arange(len(obs),dtype=np.int64)
    if library['source_id']!='GSE213982':return obs,[]
    policy=library.get('version_selection',{})
    keep=obs.index.astype(str).str.match(policy.get('keep_cell_regex',r'^F[0-9]+\.'))
    alternate=obs.index.astype(str).str.match(policy.get('exclude_cell_regex',r'^M[0-9]+(?:_2)?\.'))
    if (~(keep|alternate)).any():raise ValueError('Unrecognized Maitra cell ID; refusing an incomplete version filter')
    audit=[{'status':'excluded_alternate_processing_version','source_id':'GSE213982',
        'cells':int(alternate.sum()),'preferred_source':'GSE144136',
        'reason':'Maitra M* cells reprocess the Nagy male cohort; retain original male source and Maitra F* only'}]
    return obs.loc[keep].copy(),audit


def standardize_obs(library,raw_obs,study):
    """Construct consistent metadata without converting GSM/capture IDs into people."""
    import numpy as np
    import pandas as pd
    if library['source_id']in ('GSE254205','GSE254569'):
        from geo_h5ad_metadata import enrich_h5ad_source
        raw_obs=enrich_h5ad_source(library,raw_obs,study)
    sid=library['source_id'];asset=library['library_id'];ids=raw_obs.index.astype(str)
    clinical=library.get('clinical_metadata',{});rule=library.get('cell_metadata_join',{})
    donor,donor_field=_column(raw_obs,[rule.get('donor_column',''),'donor_id','Donor','donor','patient_id','Patient'])
    dx,dx_field=_column(raw_obs,[rule.get('diagnosis_column',''),'diagnosis','Diagnosis','disease','group','condition','Status'])
    region,_=_column(raw_obs,[rule.get('region_column',''),'region','tissue','brain_region','BrainRegion','structure'])
    sex,_=_column(raw_obs,['sex','Sex','SEX','gender'])
    celltype,_=_column(raw_obs,[rule.get('cell_type_column',''),'cell_type','Cell.Type','Cell_type','annotation','predicted.id'])
    for values,key in [(donor,'donor'),(dx,'diagnosis'),(region,'region')]:
        supplied=clinical.get(key)
        if supplied:values[values=='']=supplied['value']
    if not np.any(sex!=''):
        supplied=clinical.get('characteristics',{}).get('sex',[])
        if supplied:sex[:]=supplied[0]
    captures=np.full(len(ids),'',dtype=object);resolution=np.full(len(ids),'unresolved',dtype=object)
    if library.get('GSM'):
        captures[:]=library['GSM'];resolution[:]='GEO_sample_matrix'
    elif sid in ('GSE254205','GSE254569'):
        captures=raw_obs['capture_library'].astype(str).to_numpy()
        resolution=raw_obs['_verified_capture_resolution'].astype(str).to_numpy()
    elif sid=='GSE213982':
        captures=np.array([x.split('.')[0]for x in ids],dtype=object);resolution[:]='author_cell_ID_library_prefix'
        aliases={v.get('Sample_title',[''])[0]:(k,v)for k,v in study.get('GEO_samples',{}).items()}
        from geo_sources import sample_fields
        for capture in set(captures):
            if capture in aliases:
                fields=sample_fields(aliases[capture][1]);mask=captures==capture
                if fields.get('diagnosis'):dx[mask]=fields['diagnosis']['value']
                if fields.get('donor'):donor[mask]=fields['donor']['value']
    elif sid=='GSE144136':
        # The .N token identifies the numbered GEO sample. B1..B6 are shared
        # batches and never form one capture by themselves. Author study/GEO
        # report 34 independently prepared 10x libraries from 34 subjects.
        numbered={}
        from geo_sources import sample_fields
        for gsm,sample in study.get('GEO_samples',{}).items():
            title=sample.get('Sample_title',[''])[0]
            match=re.match(r'([0-9]+):',title)
            if match:
                number=match.group(1)
                if number in numbered:raise ValueError('ambiguous GSE144136 numbered GEO sample')
                numbered[number]=(gsm,sample_fields(sample))
        for i,x in enumerate(ids):
            match=re.search(r'\.([0-9]+)_(Control|Suicide)_(B[0-9]+)_[ACGT]{16}$',x,re.I)
            if match and match.group(1) in numbered:
                gsm,fields=numbered[match.group(1)];original=match.group(2)
                actual=normalized_diagnosis(fields.get('diagnosis',{}).get('value',''))
                if actual!=('Control' if original.casefold()=='control' else 'MDD'):
                    raise ValueError('GSE144136 cell condition disagrees with numbered GEO sample')
                captures[i]=gsm;dx[i]=actual;donor[i]='subject_'+match.group(1)
                resolution[i]='author_numbered_10x_library_joined_to_GEO_sample'
                region[i]='DLPFC';sex[i]='Male';celltype[i]=x[:match.start()]
    elif sid in ('GSE174367','GSE214979','GSE288106'):
        for i,x in enumerate(ids):
            match=re.search(r'-([0-9]+)$',x)
            if match:captures[i]='GEM_'+match.group(1);resolution[i]='10x_aggregated_GEM_suffix'
    elif sid=='GSE222494':
        captures,col=_column(raw_obs,['orig.ident']);resolution[:]='author_'+col if col else'unresolved'
    elif sid=='GSE311334':
        for i,x in enumerate(ids):
            match=re.match(r'(.+?)_[ACGT]{12,}',x)
            if match:captures[i]=match.group(1);resolution[i]='author_cell_ID_capture_prefix'
    else:
        captures,col=_column(raw_obs,['library_id','Library_ID','capture_library','sample_id','SampleID','sample'])
        if col:resolution[:]='author_'+col
        if not col:
            for i,x in enumerate(ids):
                match=re.match(r'(.+?)[_:-][ACGT]{12,}',x)
                if match:captures[i]=match.group(1);resolution[i]='author_cell_ID_capture_prefix'
    if sid=='GSE259298':
        # Companion sample-list lists pooled A1-A2 wells; SampleID is not enough.
        captures[:] = '';resolution[:]='pooled_well_assignment_unresolved'
    original_dx=np.array(dx,dtype=str);canonical=np.array([normalized_diagnosis(x)for x in original_dx],dtype=object)
    if sid=='GSE144136':
        original_dx=np.array([re.search(r'\.([0-9]+)_(Control|Suicide)_(B[0-9]+)_[ACGT]{16}$',x,re.I).group(2)
            if re.search(r'\.([0-9]+)_(Control|Suicide)_(B[0-9]+)_[ACGT]{16}$',x,re.I) else str(value)
            for x,value in zip(ids,dx)],dtype=str)
    donor=np.array([str(x).strip()if str(x).strip().lower()not in ('na','nan','none','unknown')else''for x in donor],dtype=object)
    sample_organisms=set(clinical.get('organism',[]))
    if not sample_organisms:
        sample_organisms={v for sample in study.get('GEO_samples',{}).values()for v in sample.get('Sample_organism_ch1',[])}
    species='Homo sapiens'if sample_organisms=={'Homo sapiens'}else'unknown'
    result=pd.DataFrame({'dataset':sid,'study_id':sid,'source_asset_id':asset,'source_cell_id':ids,
        'source_original_row':raw_obs['_source_asset_row'].to_numpy(dtype=np.int64)if'_source_asset_row'in raw_obs else np.arange(len(ids),dtype=np.int64),
        'source_row':np.arange(len(ids),dtype=np.int64),
        'cell_id':[sid+'::'+asset+'::'+x for x in ids],
        'library_id':[sid+'::'+str(x)if str(x)else''for x in captures],
        'library_resolution':resolution,'donor_original_id':donor,
        'donor_id':[sid+'::'+x if x else''for x in donor],
        'donor_mapping_status':['explicit_source_metadata'if x else'unknown'for x in donor],
        'diagnosis_original':original_dx,'diagnosis':canonical,'label_known':canonical!='',
        'clinical_label_source':dx_field or('GEO_SOFT'if clinical.get('diagnosis')else'unknown'),
        'cell_type_original':celltype,'region':region,'sex':sex,
        'species':species,'species_resolution':'public_GEO_metadata'if species!='unknown'else'unknown',
        'diagnosis_label_scope':'author_study_group; unresolved aliases retained literally',
        'assay':'snRNA/scRNA Gene Expression',
        'GSM':library.get('GSM')or'',
        'train_eligible':(canonical!='')&(donor!=''),
        'source_qc_status':'uniform_QC_pending'})
    count_rows=raw_obs['_source_count_row'].to_numpy(dtype=np.int64)if'_source_count_row'in raw_obs else np.arange(len(ids),dtype=np.int64)
    if not np.array_equal(count_rows,result.source_original_row.to_numpy(dtype=np.int64)):
        result['source_count_row']=count_rows
    if not result.cell_id.is_unique:raise ValueError('Duplicate source cell IDs; cannot construct master IDs')
    if sid=='GSE281069':
        from geo_capture_metadata import enrich_geo_obs
        result=enrich_geo_obs(result,raw_obs,library,study)
    return result


def load_asset(library,*,max_nnz,max_cells):
    """Return counts or lazy H5AD spec, with original ordered obs and var."""
    import numpy as np
    from scipy import sparse
    from geo_sources import resolve_library_resources
    from source_readers import read_10x_h5,read_mtx_directory,inspect_h5ad
    resolved=resolve_library_resources(library);paths=resolved['resolved_resources'];fmt=resolved['format']
    source_stats={key:{'path':str(Path(value).resolve()),'bytes':Path(value).stat().st_size,
        'mtime_ns':Path(value).stat().st_mtime_ns}for key,value in paths.items()}
    if fmt in ('10x_mtx','mtx_with_table_axes'):
        try:
            if fmt=='10x_mtx':
                counts,obs,var=read_mtx_directory(Path(paths['matrix']).parent,matrix_path=paths['matrix'],features_path=paths['features'],barcodes_path=paths['barcodes'],max_nnz=max_nnz,max_cells=max_cells)
            else:counts,obs,var=read_table_axis_mtx(paths,max_nnz=max_nnz,max_cells=max_cells)
        except (PendingSourceError,NotImplementedError):
            from stream_mtx_prescreen import build_prescreen_cache
            proof=build_prescreen_cache(paths,library['source_id']+'::'+library['library_id'],table_axes=fmt=='mtx_with_table_axes')
            meta=inspect_h5ad(proof['candidate_h5ad'],'X')
            return None,meta['obs'],meta['var'],{'path':proof['candidate_h5ad'],'matrix_key':'X',
                'kind':'lower_prescreen_candidate_h5ad','source_stats':source_stats,'lower_prescreen':proof}
    elif fmt=='10x_h5':
        try:counts,obs,var=read_10x_h5(paths['matrix'],max_nnz=max_nnz,max_cells=max_cells)
        except NotImplementedError:
            from stream_10x_h5 import build_10x_h5_cache
            proof=build_10x_h5_cache(paths['matrix'],ROOT/'staging/streamed_10x_h5')
            meta=inspect_h5ad(proof['output'],'X')
            return None,meta['obs'],meta['var'],{'path':proof['output'],'matrix_key':'X',
                'kind':'streamed_10x_h5','source_stats':source_stats,'streaming_proof':proof}
    elif fmt=='dense_gene_by_cell_csv':
        try:counts,obs,var=read_dense_gene_csv(paths['matrix'],max_nnz=max_nnz,max_cells=max_cells)
        except PendingSourceError:
            from stream_gene_csv import build_gene_csv_cache
            proof=build_gene_csv_cache(paths['matrix'],ROOT/'staging/streamed_gene_csv')
            meta=inspect_h5ad(proof['output'],'X')
            return None,meta['obs'],meta['var'],{'path':proof['output'],'matrix_key':'X',
                'kind':'streamed_gene_CSV','source_stats':source_stats,'streaming_proof':proof}
    elif fmt in ('h5ad','h5ad_gzip'):
        import h5py
        expression=paths['matrix']
        if fmt=='h5ad_gzip':
            from stream_10x_h5 import decompress_h5ad
            expression=decompress_h5ad(expression,ROOT/'staging/decompressed_h5ad')
        with h5py.File(expression,'r')as f:
            key='layers/counts'if'layers/counts'in f else'raw/X'if'raw/X'in f else'X'
        meta=inspect_h5ad(expression,key)
        return None,meta['obs'],meta['var'],{'path':str(expression),'matrix_key':key,'kind':'lazy_h5ad','source_stats':source_stats}
    else:raise PendingSourceError('unsupported_count_reader:'+fmt)
    counts=sparse.csr_matrix(counts)
    return counts,obs,var,{'kind':'in_memory_sparse','resources':paths,'source_stats':source_stats}


def normalize_library_cache(library_id,source_asset_id,counts,obs,var,origin,*,staging_root=None):
    """Store a count-preserving CSR cache before delegating common QC."""
    import anndata as ad
    import numpy as np
    from scipy import sparse
    from qc_h5ad_sources import safe_key,write_json
    from source_readers import validate_count_values,read_h5ad_rows
    root=Path(staging_root)if staging_root else ROOT/'staging/normalized_geo'
    root.mkdir(parents=True,exist_ok=True);path=root/(safe_key(library_id)+'.h5ad');proof=path.with_suffix('.source.json')
    selected=obs.copy().reset_index(drop=True)
    identity={'library_id':library_id,'source_asset_id':source_asset_id,'origin':origin,
        'source_rows':selected.source_original_row.astype(int).tolist(),
        'cell_ids_sha256':hashlib.sha256('\n'.join(selected.cell_id).encode()).hexdigest(),
        'gene_ids_sha256':hashlib.sha256('\n'.join(var.index.astype(str)).encode()).hexdigest(),
        'metadata_sha256':hashlib.sha256(selected.to_csv(index=False).encode()).hexdigest()}
    if path.exists()or proof.exists():
        if not path.exists()or not proof.exists()or json.loads(proof.read_text())!=identity:raise ValueError('Normalized cache identity changed or incomplete; refusing to reuse')
        selected['source_row']=np.arange(len(selected),dtype=np.int64)
        return {'path':str(path),'matrix_key':'X'},selected,var
    rows=selected['source_count_row'if'source_count_row'in selected else'source_original_row'].to_numpy(dtype=np.int64)
    if counts is None:
        blocks=[read_h5ad_rows(origin['path'],origin['matrix_key'],rows[a:a+4096])for a in range(0,len(rows),4096)]
        matrix=sparse.vstack(blocks,format='csr')
    else:matrix=counts[rows].tocsr()
    validate_count_values(matrix.data)
    selected['source_row']=np.arange(len(selected),dtype=np.int64)
    for col in selected:
        if selected[col].dtype==object:selected[col]=selected[col].fillna('').astype(str)
    normalized=ad.AnnData(matrix,obs=selected,var=var.copy())
    normalized.uns['source_normalization']={'counts_normalized':False,'source_asset_id':str(source_asset_id),'library_id':str(library_id),'origin_json':json.dumps(origin)}
    temp=path.with_suffix('.partial.h5ad');normalized.write_h5ad(temp,compression='lzf');os.replace(temp,path);write_json(proof,identity)
    return {'path':str(path),'matrix_key':'X'},selected,var


def process_asset(library,study,reference,config,*,output_root=None,staging_root=None,max_nnz=100_000_000,max_cells=5_000_000,max_libraries=None,scorer=None,progress=None):
    import numpy as np
    from qc_h5ad_sources import safe_key,process_library
    if library.get('source_id')=='GSE259298':
        from geo_capture_metadata import source_reference_disposition
        decision=source_reference_disposition(library,study)
        return [],[decision]
    if library.get('source_id')=='GSE222494':
        from gse222494_reference import source_reference_disposition
        decision=source_reference_disposition(library,study)
        return [],[decision]
    counts,raw_obs,var,origin=load_asset(library,max_nnz=max_nnz,max_cells=max_cells)
    raw_obs,version_audit=apply_version_selection(library,raw_obs)
    raw_obs=attach_cell_metadata(library,raw_obs)
    obs=standardize_obs(library,raw_obs,study)
    available=obs.library_id.ne('')
    pending=list(version_audit)
    if (~available).any():pending.append({'status':'pending_capture_library_mapping','source_id':library['source_id'],'asset_id':library['library_id'],'cells':int((~available).sum())})
    results=[];root=Path(output_root)if output_root else ROOT/'processed/libraries'
    for number,(library_id,group)in enumerate(obs.loc[available].groupby('library_id',sort=False),1):
        if max_libraries is not None and number>max_libraries:break
        spec,unit,var_unit=normalize_library_cache(str(library_id),library['source_id']+'::'+library['library_id'],counts,group,var,origin,staging_root=staging_root)
        sid=library['source_id'];cache={sid:(spec,unit,var_unit)}
        result=process_library(str(library_id),[(sid,np.arange(len(unit),dtype=np.int64))],cache,reference,root/safe_key(library_id),config,scorer=scorer)
        results.append(result)
        if progress is not None:progress(result)
    return results,pending


def main():
    from common_qc import QCConfig
    from frozen_gene_reference import load_frozen_reference
    from qc_h5ad_sources import write_json,safe_key
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/'manifests/geo_sources_20261126.json')
    p.add_argument('--source-ids',nargs='*');p.add_argument('--library-ids',nargs='*')
    p.add_argument('--max-libraries',type=int);p.add_argument('--include-combined',action='store_true')
    p.add_argument('--max-nnz',type=int,default=100_000_000);p.add_argument('--max-cells',type=int,default=5_000_000)
    p.add_argument('--output-root',type=Path,default=ROOT/'processed/libraries')
    p.add_argument('--status',type=Path,default=ROOT/'reports/geo_qc_status_20261126.json')
    args=p.parse_args();manifest=json.loads(args.manifest.read_text());config=QCConfig();reference=load_frozen_reference()
    started=time.perf_counter();selected=[];pending=[]
    for study in manifest['studies']:
        if args.source_ids and study['accession']not in args.source_ids:continue
        for library in study['libraries']:
            if args.library_ids and library['library_id']not in args.library_ids:continue
            if library['status']=='blocked':pending.append({'source_id':study['accession'],'asset_id':library['library_id'],'status':'excluded_source_scope','reasons':library['blocked_reasons']});continue
            if library['status']=='needs_cell_library_mapping'and not args.include_combined:
                pending.append({'source_id':study['accession'],'asset_id':library['library_id'],'status':'pending_combined_capture_reader'});continue
            selected.append((study,library))
    state={'status':'running','pid':os.getpid(),'started_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'planned_matrix_assets':len(selected),'completed_matrix_assets':0,'completed_libraries':0,
        'input_cells':0,'kept_cells':0,'pending_or_excluded':pending,'results':[],'max_libraries':args.max_libraries}
    write_json(args.status,state);limit=False
    def completed_library(result):
        state['results'].append(result);state['completed_libraries']+=1
        state['input_cells']+=int(result.get('input_cells',0));state['kept_cells']+=int(result.get('kept_cells',0))
        state['last_library']=result;state['elapsed_seconds']=time.perf_counter()-started
        write_json(args.status,state)
        print(json.dumps({'library':result['library_id'],'status':result['status'],
            'completed_libraries':state['completed_libraries'],'kept_cells':state['kept_cells']}),flush=True)
    for study,library in selected:
        if args.max_libraries and state['completed_libraries']>=args.max_libraries:limit=True;break
        state['current_asset']=library['source_id']+'::'+library['library_id'];write_json(args.status,state)
        try:
            remaining=None if not args.max_libraries else args.max_libraries-state['completed_libraries']
            results,new_pending=process_asset(library,study,reference,config,output_root=args.output_root,
                max_nnz=args.max_nnz,max_cells=args.max_cells,max_libraries=remaining,progress=completed_library)
            state['pending_or_excluded'].extend(new_pending)
        except Exception as error:
            failure={'source_id':library['source_id'],'asset_id':library['library_id'],
                'status':'pending_source_reader'if isinstance(error,(PendingSourceError,NotImplementedError))else'blocked_processing_error',
                'error':f'{type(error).__name__}: {error}'}
            state['pending_or_excluded'].append(failure)
            write_json(args.output_root/safe_key(library['source_id']+'::'+library['library_id'])/'processing_error.json',{**failure,'traceback':traceback.format_exc()})
        state['completed_matrix_assets']+=1;state['elapsed_seconds']=time.perf_counter()-started
        write_json(args.status,state);print(json.dumps({'asset':state['current_asset'],'completed_libraries':state['completed_libraries'],'kept_cells':state['kept_cells']}),flush=True)
    unresolved=any(x['status'].startswith(('pending','blocked'))for x in state['pending_or_excluded'])or any('scrublet_failure'in x.get('status','')for x in state['results'])
    state['status']='pilot_limit_completed'if limit or(args.max_libraries and state['completed_libraries']>=args.max_libraries)else'finished_with_unresolved_sources'if unresolved else'complete_selected_scope'
    state['elapsed_seconds']=time.perf_counter()-started;write_json(args.status,state)


if __name__=='__main__':main()
