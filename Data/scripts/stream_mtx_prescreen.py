"""Bounded column-sorted MTX conversion and conservative approved lower QC.

The original barcode axis may contain millions of empty droplets. Only the
approved >=500 positive-feature-entry and >=800 RNA-UMI lower screens occur
here. Duplicate source genes/coordinates can overcount the first statistic;
the canonical-gene common QC corrects that later, so this screen cannot falsely
exclude a cell passing canonical gene QC. No mito, MAD, doublet or cohort/cell
type selection occurs here. Original and compact count-row IDs stay separate.
"""
from __future__ import annotations
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path


def _open(path):
    return gzip.open(path,'rt',encoding='utf-8-sig',newline='')if str(path).endswith('.gz')else open(path,encoding='utf-8-sig',newline='')


def _atomic_json(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(temp,path)


def _feature_frame(path,table_axes=False):
    import numpy as np
    import pandas as pd
    if table_axes:
        frame=pd.read_csv(path,dtype=str,keep_default_na=False)
        values=frame['x'if'x'in frame else frame.columns[-1]].astype(str).tolist()
        result=pd.DataFrame({'gene_symbol':values,'feature_type':'Gene Expression'},index=pd.Index(values,name='gene_id'))
    else:
        frame=pd.read_csv(path,sep='\t',header=None,dtype=str,keep_default_na=False)
        values=frame.iloc[:,0].astype(str).tolist()
        result=pd.DataFrame({'gene_symbol':frame.iloc[:,1].to_numpy()if len(frame.columns)>1 else values,
            'feature_type':frame.iloc[:,2].to_numpy()if len(frame.columns)>2 else'Gene Expression'},index=pd.Index(values,name='gene_id'))
    if any(not x.strip()for x in result.index):raise ValueError('Missing source gene ID')
    keep=result.feature_type.eq('Gene Expression').to_numpy()
    if not keep.any():raise ValueError('MTX has no Gene Expression features')
    projection=np.full(len(result),-1,dtype=np.int64);projection[keep]=np.arange(int(keep.sum()))
    return result.loc[keep].copy(),projection


def _axis(path,table_axes=False):
    with _open(path)as f:
        reader=csv.reader(f,delimiter=','if table_axes else'\t')
        column=0
        if table_axes:
            header=next(reader);column=header.index('x')if'x'in header else len(header)-1
        for row in reader:
            if not row or len(row)<=column or not row[column]:raise ValueError('Empty barcode or missing cell-axis field')
            yield row[column]


def _append(dataset,values):
    start=len(dataset);dataset.resize((start+len(values),));dataset[start:]=values


def _csr_group(handle,name,rows,genes,coordinate_chunk):
    import numpy as np
    group=handle.create_group(name)
    group.attrs.update({'encoding-type':'csr_matrix','encoding-version':'0.1.0','shape':np.array([rows,genes],dtype=np.int64)})
    group.create_dataset('data',shape=(0,),maxshape=(None,),chunks=(coordinate_chunk,),dtype=np.int64)
    # SciPy requires indices and indptr to share a dtype for fancy row access.
    group.create_dataset('indices',shape=(0,),maxshape=(None,),chunks=(coordinate_chunk,),dtype=np.int64)
    group.create_dataset('indptr',shape=(rows+1,),chunks=(min(rows+1,65536),),dtype=np.int64,fillvalue=0)
    return group


def _upgrade_candidate_index_storage(path,coordinate_chunk=1_000_000):
    """Count-preserving compatibility repair for an early cached intermediate."""
    import h5py
    import numpy as np
    with h5py.File(path,'r+')as handle:
        group=handle['X']
        if group['indices'].dtype==group['indptr'].dtype:return False
        if group['indptr'].dtype!=np.dtype('int64'):raise ValueError('Unsupported cached CSR pointer dtype')
        temporary='_indices_consistent_int64'
        if temporary in group:del group[temporary]
        old=group['indices'];new=group.create_dataset(temporary,shape=old.shape,maxshape=(None,),chunks=(coordinate_chunk,),dtype=np.int64)
        for start in range(0,len(old),coordinate_chunk):
            stop=min(len(old),start+coordinate_chunk);new[start:stop]=old[start:stop]
            np.testing.assert_array_equal(new[start:stop],old[start:stop])
        del group['indices'];group.move(temporary,'indices')
    return True


def _stream_raw(matrix_path,target,feature_projection,*,rows,genes,coordinate_chunk=1_000_000,stats_chunk=65536):
    """No observation strings or full cell-stat arrays are resident in memory."""
    import h5py
    import numpy as np
    from prepare_non_geo_sources import iter_mtx_coordinates
    positive_stored=0;last_started=-1;total_entries=0;total_rna_counts=0
    with h5py.File(target,'w')as out:
        csr=_csr_group(out,'X',rows,genes,coordinate_chunk)
        # A var group suffices for bounded source_readers row access; full obs is
        # deliberately absent in this temporary non-AnnData CSR intermediate.
        out.create_group('var')
        sums=out.create_dataset('rna_umi',shape=(rows,),chunks=(min(rows,stats_chunk),),dtype=np.int64,fillvalue=0)
        detected=out.create_dataset('positive_RNA_entries_upper_bound',shape=(rows,),chunks=(min(rows,stats_chunk),),dtype=np.int64,fillvalue=0)
        for gene,cell,value in iter_mtx_coordinates(matrix_path,chunk_entries=coordinate_chunk):
            total_entries+=len(value)
            mapped=feature_projection[gene];rna=(mapped>=0)&(value>0)
            gene=mapped[rna];cell=cell[rna];value=value[rna]
            if not len(value):continue
            # Guard a possible int64 accumulation overflow before reduceat/add.
            if int(value.max())*len(value)>np.iinfo(np.int64).max-total_rna_counts:
                raise OverflowError('RNA-count mass could exceed safe int64 accumulation')
            starts=np.r_[0,np.flatnonzero(cell[1:]!=cell[:-1])+1]
            unique=cell[starts];group_sums=np.add.reduceat(value,starts);group_entries=np.diff(np.r_[starts,len(cell)])
            block_ids=unique//stats_chunk
            boundaries=np.r_[0,np.flatnonzero(block_ids[1:]!=block_ids[:-1])+1,len(unique)]
            for a,b in zip(boundaries[:-1],boundaries[1:]):
                begin=int(block_ids[a])*stats_chunk;end=min(rows,begin+stats_chunk);pos=unique[a:b]-begin
                old=sums[begin:end];delta=np.zeros(end-begin,dtype=np.int64);delta[pos]=group_sums[a:b]
                if (old>np.iinfo(np.int64).max-delta).any():raise OverflowError('Per-barcode UMI exceeds int64')
                sums[begin:end]=old+delta
                old_detected=detected[begin:end];old_detected[pos]+=group_entries[a:b];detected[begin:end]=old_detected
            maximum=int(cell[-1])
            for begin in range(last_started+1,maximum+1,stats_chunk):
                end=min(maximum+1,begin+stats_chunk)
                csr['indptr'][begin:end]=positive_stored+np.searchsorted(cell,np.arange(begin,end,dtype=np.int64),side='left')
            _append(csr['data'],value);_append(csr['indices'],gene.astype(np.int32))
            positive_stored+=len(value);last_started=maximum
            total_rna_counts+=sum(map(int,group_sums))
        for begin in range(last_started+1,rows+1,stats_chunk):csr['indptr'][begin:min(rows+1,begin+stats_chunk)]=positive_stored
        out.attrs['temporary_format']='CSR counts + numeric barcode statistics; no full obs strings'
    return {'source_coordinate_entries':total_entries,'stored_positive_RNA_entries':positive_stored,
        'positive_RNA_count_mass':total_rna_counts}


def _copy_candidate_counts(raw_path,candidate_path,selected,obs,var,*,coordinate_chunk):
    import h5py
    import numpy as np
    from anndata._io.specs import write_elem
    with h5py.File(raw_path,'r')as source,h5py.File(candidate_path,'w')as out:
        out.attrs.update({'encoding-type':'anndata','encoding-version':'0.1.0'})
        write_elem(out,'obs',obs);write_elem(out,'var',var)
        for key in ['obsm','varm','obsp','varp','layers']:write_elem(out,key,{})
        write_elem(out,'uns',{'lower_prescreen':{'only_minimum_genes_and_UMI_applied':True,
            'gene_statistic':'positive source RNA entries upper bound; canonical common QC follows',
            'original_source_row_column':'source_original_row','count_row':'compact candidate file row'}})
        target=_csr_group(out,'X',len(selected),len(var),coordinate_chunk)
        src=source['X'];stored=0;candidate_row=0
        # Only one row is accessed at a time; reads of a pathological single row
        # are split into coordinate_chunk pieces without a dense gene vector.
        for row in selected:
            begin,end=map(int,src['indptr'][int(row):int(row)+2])
            for a in range(begin,end,coordinate_chunk):
                b=min(end,a+coordinate_chunk)
                _append(target['data'],src['data'][a:b]);_append(target['indices'],src['indices'][a:b])
            stored+=end-begin;candidate_row+=1;target['indptr'][candidate_row]=stored


def build_prescreen_cache(paths,source_id,*,cache_root=None,table_axes=False,
        minimum_genes=500,minimum_umi=800,coordinate_chunk=1_000_000,stats_chunk=65536,max_candidates=2_000_000):
    """Return a minimal candidate H5AD and complete raw-barcode audit manifest."""
    import h5py
    import numpy as np
    import pandas as pd
    from prepare_non_geo_sources import open_text,read_mtx_header
    root=Path(cache_root)if cache_root else Path(__file__).resolve().parents[1]/'staging/mtx_prescreen'
    if min(minimum_genes,minimum_umi,coordinate_chunk,stats_chunk,max_candidates)<1:raise ValueError('Positive prescreen bounds required')
    if coordinate_chunk>1_000_000:raise ValueError('Coordinate chunks must not exceed one million')
    files={k:{'path':str(Path(v).resolve()),'bytes':Path(v).stat().st_size,'mtime_ns':Path(v).stat().st_mtime_ns}for k,v in paths.items()}
    identity={'schema_version':1,'source_id':source_id,'source_files':files,'table_axes':bool(table_axes),
        'minimum_genes':minimum_genes,'minimum_umi':minimum_umi,'RNA_features_only':True}
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    work=root/key;work.mkdir(parents=True,exist_ok=True);complete=work/'prescreen.json'
    if complete.exists():
        proof=json.loads(complete.read_text())
        if proof['identity']!=identity or not Path(proof['candidate_h5ad']).exists()or not Path(proof['all_barcode_audit']).exists():
            raise ValueError('Incomplete or changed prescreen cache')
        if _upgrade_candidate_index_storage(proof['candidate_h5ad'],coordinate_chunk):
            _atomic_json(work/'candidate_storage_upgrade.json',{'candidate_h5ad':proof['candidate_h5ad'],
                'indices_and_indptr_dtype':'int64','index_values_verified_equal':True,
                'RNA_counts_and_original_row_mapping_unchanged':True,
                'normalized_cache_identity_unchanged':True})
        return proof
    raw_path=work/'temporary_raw_CSR.h5';candidate=work/'candidates.h5ad';audit=work/'all_barcode_lower_qc.tsv.gz'
    with open_text(paths['matrix'])as f:source_genes,source_barcodes,declared_nnz=read_mtx_header(f)
    if source_barcodes<1 or source_genes<1:raise ValueError('Nonempty source axes required')
    var,projection=_feature_frame(paths['features'],table_axes)
    if len(projection)!=source_genes:raise ValueError('Feature axis length disagrees with MTX')
    raw_temp=work/'temporary_raw_CSR.partial.h5'
    totals=_stream_raw(paths['matrix'],raw_temp,projection,rows=source_barcodes,genes=len(var),coordinate_chunk=coordinate_chunk,stats_chunk=stats_chunk)
    if totals['source_coordinate_entries']!=declared_nnz:raise RuntimeError('Declared source coordinate count mismatch')
    os.replace(raw_temp,raw_path)
    keep_rows=[];keep_ids=[];keep_umi=[];keep_detected=[]
    iterator=iter(_axis(paths['barcodes'],table_axes));audit_tmp=work/'all_barcode_lower_qc.partial.tsv.gz'
    with h5py.File(raw_path,'r')as raw,gzip.open(audit_tmp,'wt',compresslevel=1,newline='')as f:
        writer=csv.writer(f,delimiter='\t');writer.writerow(['source_original_row','source_cell_id','RNA_UMI','positive_RNA_entries_upper_bound','pass_approved_lower_filters','source_axis_unit'])
        for start in range(0,source_barcodes,stats_chunk):
            stop=min(source_barcodes,start+stats_chunk);umi=raw['rna_umi'][start:stop];ng=raw['positive_RNA_entries_upper_bound'][start:stop]
            mask=(umi>=minimum_umi)&(ng>=minimum_genes)
            for j in range(stop-start):
                try:barcode=next(iterator)
                except StopIteration:raise ValueError('Barcode axis shorter than declared MTX')from None
                passed=bool(mask[j]);writer.writerow([start+j,barcode,int(umi[j]),int(ng[j]),passed,'raw_barcode_not_asserted_biological_cell'])
                if passed:
                    if len(keep_rows)>=max_candidates:raise RuntimeError('Candidate metadata exceeds bounded max_candidates')
                    keep_rows.append(start+j);keep_ids.append(barcode);keep_umi.append(int(umi[j]));keep_detected.append(int(ng[j]))
        try:next(iterator)
        except StopIteration:pass
        else:raise ValueError('Barcode axis longer than declared MTX')
    if len(set(keep_ids))!=len(keep_ids):raise ValueError('Duplicate retained source barcodes')
    os.replace(audit_tmp,audit)
    obs=pd.DataFrame({'source_original_row':np.array(keep_rows,dtype=np.int64),
        'prescreen_RNA_UMI':np.array(keep_umi,dtype=np.int64),
        'prescreen_positive_entries_upper_bound':np.array(keep_detected,dtype=np.int64),
        'prescreen_status':'only_approved_lower_filters; canonical_gene_QC_pending'},index=pd.Index(keep_ids,name='source_cell_id'))
    candidate_tmp=work/'candidates.partial.h5ad'
    _copy_candidate_counts(raw_path,candidate_tmp,keep_rows,obs,var,coordinate_chunk=coordinate_chunk)
    os.replace(candidate_tmp,candidate)
    proof={'status':'complete_lower_prescreen_only','identity':identity,
        'source_shape_genes_by_barcodes':[source_genes,source_barcodes],'declared_source_nnz':declared_nnz,
        'RNA_features':len(var),'candidate_barcodes':len(keep_rows),'lower_filter_rejected_barcodes':source_barcodes-len(keep_rows),
        'source_axis_semantics':'raw barcodes may be empty droplets; not a biological cell count',
        'candidate_h5ad':str(candidate),'matrix_key':'X','all_barcode_audit':str(audit),'temporary_CSR':str(raw_path),
        'original_row_column':'source_original_row','candidate_count_row':'row index in candidates.h5ad',
        'no_mito_MAD_doublet_celltype_diagnosis_selection':True,'canonical_common_QC_still_required':True,
        'prescreen_gene_statistic_is_upper_bound_not_distinct_canonical_genes':True,**totals}
    _atomic_json(complete,proof);return proof
